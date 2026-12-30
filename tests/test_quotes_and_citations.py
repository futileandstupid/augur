"""Unit and Hypothesis property suite for Issue #24 (v0.3.0 quote spans & attribution seam)."""

import io
import json
import unicodedata
from pathlib import Path
from typing import Final, Literal

import httpx
import pytest
from bedrock.domain import (
    ArtifactLakePort,
    ArtifactWriteReceipt,
    HybridIndexPort,
    IndexedPassage,
    ProvenanceSpan,
    compute_sha256_hex,
    parse_credential_vault_uri,
)
from bedrock.index import LanceHybridIndex
from bedrock.local import LocalCasArtifactLake, LocalSqliteStateStore
from hypothesis import given, settings
from hypothesis import strategies as st
from jezz.guards import ContainedPath
from jezz.secrets import EnvVarSecretProvider
from pydantic import ValidationError
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

import augur
import augur.domain as domain_pkg
from augur.connectors import (
    CapacitiesConnectorConfig,
    CapacitiesDraftMode,
    build_draft_endpoint_and_payload,
    publish_dossier_to_capacities,
)
from augur.domain import (
    MAX_CITATION_HOP_DEPTH,
    MIN_CITATION_HOP_DEPTH,
    ArchivedSourceMetadata,
    AttributionKind,
    ClaimDisposition,
    EpistemicDossier,
    ExternalCitationRef,
    FalsificationVerdict,
    SearchQuery,
    SearchResultItem,
    SynthesizedClaim,
    UpstreamCitationStatus,
    UpstreamCitationVerifierPort,
    admits_claim_for_projection,
    claim_disposition_to_rank,
    clamp_citation_hop_depth,
)
from augur.gateway import run_augur_cli
from augur.kernel import (
    HybridWebSearchAdapter,
    ResearchRunConfig,
    canonicalize_quote_text,
    extract_canonical_identifiers,
    extract_inline_double_quotes,
    resolve_anchor_utf8_span,
    run_epistemic_research,
    verify_claim_identifier_closure,
    verify_claim_verbatim_quotes,
)

_ANCHOR_ALPHABET: Final[tuple[str, ...]] = (
    "a",
    "b",
    "é",
    "e\u0301",
    "Ω",
    "€",
    "漢",
    "🧪",
    "𐍈",
    "\u201c",
    "\u201d",
    "\u2018",
    "\u2019",
    '"',
    "'",
)


def _make_out_call(info: AgentInfo, payload: dict[str, object]) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(tool_name=info.output_tools[0].name, args=payload)])


class _StubCitationVerifier:
    """Cohesive READ_ONLY UpstreamCitationVerifierPort test double."""

    def __init__(self, mode: str, primary_text: str = "") -> None:
        self._mode = mode
        self._primary_text = primary_text
        self.calls: list[int] = []

    async def verify_citations(
        self,
        citations: tuple[ExternalCitationRef, ...],
        artifact_lake: ArtifactLakePort,
        hybrid_index: HybridIndexPort,
        *,
        max_hop_depth: int = 1,
    ) -> tuple[
        tuple[ExternalCitationRef, ...],
        tuple[ArtifactWriteReceipt, ...],
        tuple[IndexedPassage, ...],
    ]:
        self.calls.append(max_hop_depth)
        if self._mode == "phantom":
            updated = tuple(
                ref.model_copy(update={"status": UpstreamCitationStatus.PHANTOM_OR_MISQUOTED})
                for ref in citations
            )
            return updated, (), ()
        raw = self._primary_text.encode("utf-8")
        receipt = artifact_lake.put_blob(raw, media_type="text/plain")
        span = ProvenanceSpan(
            artifact_uri=receipt.artifact_uri,
            artifact_sha256=receipt.sha256_hex,
            start_byte=0,
            end_byte=len(raw),
        )
        passage = IndexedPassage(
            passage_id="verified_primary_psg_001",
            corpus_namespace="augur_verified_citations",
            text=self._primary_text,
            provenance=span,
        )
        _ = hybrid_index.upsert_passages((passage,))
        status = (
            UpstreamCitationStatus.VERIFIED_ABSTRACT_ONLY
            if self._mode == "abstract"
            else UpstreamCitationStatus.VERIFIED_PRIMARY_TEXT
        )
        resolved = tuple(
            ref.model_copy(
                update={
                    "status": status,
                    "resolved_artifact_uri": receipt.artifact_uri,
                    "resolved_artifact_sha256": receipt.sha256_hex,
                }
            )
            for ref in citations
        )
        return resolved, (receipt,), (passage,)


@given(raw_depth=st.integers(min_value=-5_000, max_value=5_000))
def test_clamp_citation_hop_depth_property(raw_depth: int) -> None:
    """clamp_citation_hop_depth clamps integers into [0, 1] and is idempotent."""
    clamped = clamp_citation_hop_depth(raw_depth)
    assert MIN_CITATION_HOP_DEPTH <= clamped <= MAX_CITATION_HOP_DEPTH
    assert (MIN_CITATION_HOP_DEPTH, MAX_CITATION_HOP_DEPTH) == (0, 1)
    assert clamp_citation_hop_depth(clamped) == clamped
    if raw_depth <= 0:
        assert clamped == 0
    else:
        assert clamped == 1


@given(
    rank=st.integers(min_value=0, max_value=2),
    is_sec_quote=st.booleans(),
    has_primary_span=st.booleans(),
)
def test_admits_claim_for_projection_property(
    rank: int,
    is_sec_quote: bool,
    has_primary_span: bool,
) -> None:
    """admits_claim_for_projection holds iff SUPPORTED (2) and secondary quotes verified."""
    expected = (rank == 2) and (not is_sec_quote or has_primary_span)
    assert admits_claim_for_projection(rank, is_sec_quote, has_primary_span) is expected


def test_domain_seam_exports_and_backward_compatible_defaults() -> None:
    """augur and augur.domain export v0.3.0 attribution seam with defaulted additive fields."""
    assert augur.AttributionKind is AttributionKind
    assert domain_pkg.UpstreamCitationStatus is UpstreamCitationStatus
    assert augur.ExternalCitationRef is ExternalCitationRef
    assert augur.ArchivedSourceMetadata is ArchivedSourceMetadata
    assert augur.UpstreamCitationVerifierPort is UpstreamCitationVerifierPort
    assert claim_disposition_to_rank(ClaimDisposition.REFUTED) == 0
    assert claim_disposition_to_rank(ClaimDisposition.CONTESTED) == 1
    assert claim_disposition_to_rank(ClaimDisposition.SUPPORTED) == 2

    verifier = _StubCitationVerifier("phantom")
    assert isinstance(verifier, UpstreamCitationVerifierPort)

    blob = b"Primary observation body."
    sha = compute_sha256_hex(blob)
    uri = f"cas://sha256/{sha}"
    receipt = ArtifactWriteReceipt(artifact_uri=uri, sha256_hex=sha, size_bytes=len(blob))
    span = ProvenanceSpan(artifact_uri=uri, artifact_sha256=sha, start_byte=0, end_byte=len(blob))

    claim = SynthesizedClaim(
        claim_id="c1",
        statement="Primary observation.",
        provenance_spans=(span,),
    )
    assert claim.verbatim_quotes == ()
    assert claim.attribution_kind == AttributionKind.PRIMARY
    assert claim.cited_external_refs == ()

    verdict = FalsificationVerdict(
        claim_id="c1",
        reviewer_model="anthropic:claude-sonnet-4-6",
        outcome=ClaimDisposition.SUPPORTED,
        rationale="Supported.",
    )
    meta = ArchivedSourceMetadata(
        artifact_uri=uri,
        artifact_sha256=sha,
        source_url="https://docs.example.org/primary",
        canonical_identifiers=("https://docs.example.org/primary",),
    )
    dossier = EpistemicDossier(
        dossier_id="d1",
        query="q",
        synthesizer_model="google:gemini-3.8-flash",
        falsifier_model="anthropic:claude-sonnet-4-6",
        archived_artifacts=(receipt,),
        claims=(claim,),
        verdicts=(verdict,),
        source_metadata=(meta,),
    )
    assert len(dossier.source_metadata) == 1

    bad_meta = meta.model_copy(update={"artifact_sha256": "f" * 64})
    with pytest.raises(ValidationError, match="SHA-256"):
        EpistemicDossier(
            dossier_id="d2",
            query="q",
            synthesizer_model="google:gemini-3.8-flash",
            falsifier_model="anthropic:claude-sonnet-4-6",
            archived_artifacts=(receipt,),
            claims=(claim,),
            verdicts=(verdict,),
            source_metadata=(bad_meta,),
        )


@settings(deadline=None, max_examples=50)
@given(
    prefix_tokens=st.lists(st.sampled_from(_ANCHOR_ALPHABET), min_size=1, max_size=10),
    anchor_words=st.lists(
        st.lists(st.sampled_from(_ANCHOR_ALPHABET), min_size=2, max_size=8).map("".join),
        min_size=2,
        max_size=6,
    ),
    ws_seps=st.lists(
        st.sampled_from((" ", "   ", "\n", "\r\n", "\t \n")),
        min_size=6,
        max_size=6,
    ),
    suffix_tokens=st.lists(st.sampled_from(_ANCHOR_ALPHABET), min_size=1, max_size=10),
    use_nfc_query=st.booleans(),
)
def test_utf8_nfc_quote_whitespace_anchor_bijective_property(
    prefix_tokens: list[str],
    anchor_words: list[str],
    ws_seps: list[str],
    suffix_tokens: list[str],
    use_nfc_query: bool,
) -> None:
    """INV-QUOTE-001: Anchor byte spans decode cleanly and round-trip under NFC/quote/ws."""
    raw_anchor = "".join(
        f"{word}{ws_seps[idx]}" if idx < len(anchor_words) - 1 else word
        for idx, word in enumerate(anchor_words)
    )
    prefix = "".join(prefix_tokens) + "\n\t"
    suffix = "\r\n  " + "".join(suffix_tokens)
    full_text = f"{prefix}UNIQUE_START_{raw_anchor}_UNIQUE_END{suffix}"
    stored_blob = full_text.encode("utf-8")

    target_phrase = f"UNIQUE_START_{raw_anchor}_UNIQUE_END"
    norm_form: Literal["NFC", "NFD"] = "NFC" if use_nfc_query else "NFD"
    query_anchor = (
        unicodedata.normalize(norm_form, target_phrase)
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
    )
    collapsed_query = " ".join(query_anchor.split())

    start_byte, end_byte = resolve_anchor_utf8_span(stored_blob, collapsed_query)
    assert 0 <= start_byte < end_byte <= len(stored_blob)
    sliced_text = stored_blob[start_byte:end_byte].decode("utf-8")
    assert canonicalize_quote_text(sliced_text) == canonicalize_quote_text(collapsed_query)


def test_anchor_ellipsis_rejection_and_direct_quote_and_identifier_gates() -> None:
    """INV-QUOTE-001/002 & INV-CITE-003 reject ellipsis, altered quotes, and escaped IDs."""
    source_text = (
        " Café   “épistémique   Ω€🧪”\r\n"
        "confirms DOI 10.1145/3442188.3445922 and arXiv:2305.14314 at "
        "https://docs.example.org/spec."
    )
    blob = source_text.encode("utf-8")
    sha = compute_sha256_hex(blob)
    uri = f"cas://sha256/{sha}"

    for bad_anchor in ("Café ... confirms", "Café … confirms", "Café [...] confirms"):
        with pytest.raises(ValueError, match="ellipsis"):
            resolve_anchor_utf8_span(blob, bad_anchor)

    s1, e1 = resolve_anchor_utf8_span(blob, 'Cafe\u0301 "épistémique Ω€🧪"')
    s2, e2 = resolve_anchor_utf8_span(blob, "DOI 10.1145/3442188.3445922 and arXiv:2305.14314")
    span1 = ProvenanceSpan(artifact_uri=uri, artifact_sha256=sha, start_byte=s1, end_byte=e1)
    span2 = ProvenanceSpan(artifact_uri=uri, artifact_sha256=sha, start_byte=s2, end_byte=e2)

    valid_claim = SynthesizedClaim(
        claim_id="CLM-Q1",
        statement=(
            "The paper states “épistémique Ω€🧪” under 10.1145/3442188.3445922 "
            "and arXiv:2305.14314 (https://docs.example.org/spec)."
        ),
        provenance_spans=(span1, span2),
        verbatim_quotes=("épistémique Ω€🧪",),
    )
    assert extract_inline_double_quotes(valid_claim.statement) == ("épistémique Ω€🧪",)
    verify_claim_verbatim_quotes(valid_claim, {uri: blob})

    altered_claim = valid_claim.model_copy(
        update={"statement": 'The paper states "épistémique DRIFTED Ω€🧪" in section 1.'}
    )
    with pytest.raises(ValueError, match="quotation"):
        verify_claim_verbatim_quotes(altered_claim, {uri: blob})

    meta = ArchivedSourceMetadata(
        artifact_uri=uri,
        artifact_sha256=sha,
        source_url="https://docs.example.org/spec",
        canonical_identifiers=extract_canonical_identifiers(
            source_text,
            source_url="https://docs.example.org/spec",
        ),
    )
    verify_claim_identifier_closure(valid_claim, (meta,), {uri: blob})

    for escaped_stmt in (
        "Escaped URL https://attacker.example.org/unarchived.",
        "Escaped DOI 10.9999/hallucinated-ref.",
        "Escaped preprint arXiv:2499.99999.",
    ):
        escaped_claim = valid_claim.model_copy(
            update={"statement": escaped_stmt, "verbatim_quotes": ()}
        )
        with pytest.raises(ValueError, match="identifier"):
            verify_claim_identifier_closure(escaped_claim, (meta,), {uri: blob})


def _build_single_source_adapter(
    url: str,
    body: str,
) -> tuple[HybridWebSearchAdapter, httpx.AsyncClient]:
    async def _search_fn(_q: SearchQuery) -> tuple[SearchResultItem, ...]:
        return (SearchResultItem(url=url, title="Doc", snippet="s"),)

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=body))
    )
    return HybridWebSearchAdapter(search_backend=_search_fn, http_client=client), client


async def test_orchestrator_anchor_retry_and_fail_closed(tmp_path: Path) -> None:
    """INV-QUOTE-001: synth_agent retries once on bad anchor and fails closed if still bad."""
    body = (
        "Deterministic anchor resolution eliminates UTF-8 byte-counting drift (DOI 10.1000/xyz1)."
    )
    adapter, client = _build_single_source_adapter("https://docs.example.org/anchors", body)
    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "retry_lake"))
    index = LanceHybridIndex(ContainedPath.from_parts(tmp_path, "retry_lance"), artifact_lake=lake)
    attempts = 0

    def _recovering_synth(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        psg_id = index.search_hybrid("retry_ns", "anchor", top_k=2)[0].passage.passage_id
        anchor = (
            "nonexistent hallucinated anchor"
            if attempts == 1
            else "eliminates UTF-8 byte-counting drift"
        )
        return _make_out_call(
            info,
            {
                "claims": [
                    {
                        "claim_id": "CLM-RET-1",
                        "statement": (
                            'Anchor resolution "eliminates UTF-8 byte-counting drift" '
                            "(10.1000/xyz1)."
                        ),
                        "passage_id": psg_id,
                        "verbatim_anchors": [anchor],
                    }
                ]
            },
        )

    rev_model = FunctionModel(
        lambda _m, info: _make_out_call(info, {"outcome": "supported", "rationale": "ok"})
    )
    cfg = ResearchRunConfig(
        dossier_id="DOS-RETRY-OK",
        query="anchor resolution",
        synthesizer_model="google:gemini-3.8-flash",
        falsifier_model="anthropic:claude-sonnet-4-6",
        corpus_namespace="retry_ns",
        max_sources=1,
    )
    async with client:
        dossier = await run_epistemic_research(
            cfg,
            search_provider=adapter,
            artifact_lake=lake,
            hybrid_index=index,
            synthesizer_runtime_model=FunctionModel(_recovering_synth),
            falsifier_runtime_model=rev_model,
        )
    assert attempts == 2
    assert len(dossier.source_metadata) == 1
    assert dossier.source_metadata[0].source_url == "https://docs.example.org/anchors"

    fail_calls = 0

    def _always_bad_synth(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal fail_calls
        fail_calls += 1
        psg_id = index.search_hybrid("retry_ns", "anchor", top_k=2)[0].passage.passage_id
        return _make_out_call(
            info,
            {
                "claims": [
                    {
                        "claim_id": "CLM-RET-FAIL",
                        "statement": "Unresolvable claim.",
                        "passage_id": psg_id,
                        "verbatim_anchors": ["never present anywhere in document"],
                    }
                ]
            },
        )

    adapter2, client2 = _build_single_source_adapter("https://docs.example.org/anchors", body)
    async with client2:
        with pytest.raises(ValueError, match="anchor"):
            await run_epistemic_research(
                cfg.model_copy(update={"dossier_id": "DOS-RETRY-FAIL"}),
                search_provider=adapter2,
                artifact_lake=lake,
                hybrid_index=index,
                synthesizer_runtime_model=FunctionModel(_always_bad_synth),
                falsifier_runtime_model=rev_model,
            )
    assert fail_calls == 2


def _make_hearsay_synth(index: LanceHybridIndex) -> FunctionModel:
    def _fn(_m: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        psg_id = index.search_hybrid("hearsay_ns", "machines", top_k=2)[0].passage.passage_id
        return _make_out_call(
            info,
            {
                "claims": [
                    {
                        "claim_id": "CLM-HRS-1",
                        "statement": (
                            'According to Turing (1950), "machines can think sequentially".'
                        ),
                        "passage_id": psg_id,
                        "verbatim_anchors": ['"machines can think sequentially"'],
                        "attribution_kind": "secondary_hearsay",
                        "cited_external_refs": [
                            {
                                "ref_id": "ref-turing-1950",
                                "raw_citation_text": "Turing (1950)",
                                "doi": "10.1093/mind/LIX.236.433",
                            }
                        ],
                    }
                ]
            },
        )

    return FunctionModel(_fn)


async def _run_hearsay_case(
    tmp_path: Path,
    tag: str,
    verifier: _StubCitationVerifier | None,
) -> EpistemicDossier:
    blog_body = (
        'A commentary blog writes: According to Turing (1950), "machines can think sequentially" '
        "in computing machinery."
    )
    cfg = ResearchRunConfig(
        dossier_id=f"DOS-{tag}",
        query="machines can think sequentially",
        synthesizer_model="google:gemini-3.8-flash",
        falsifier_model="anthropic:claude-sonnet-4-6",
        corpus_namespace="hearsay_ns",
        max_sources=1,
    )
    rev_supported = FunctionModel(
        lambda _m, info: _make_out_call(info, {"outcome": "supported", "rationale": "matches blog"})
    )
    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, f"lake_{tag}"))
    idx = LanceHybridIndex(ContainedPath.from_parts(tmp_path, f"idx_{tag}"), artifact_lake=lake)
    adapter, cli = _build_single_source_adapter("https://blog.example.org/post", blog_body)
    async with cli:
        return await run_epistemic_research(
            cfg,
            search_provider=adapter,
            artifact_lake=lake,
            hybrid_index=idx,
            synthesizer_runtime_model=_make_hearsay_synth(idx),
            falsifier_runtime_model=rev_supported,
            citation_verifier=verifier,
        )


async def test_secondary_hearsay_downgrade_and_optional_citation_verifier(tmp_path: Path) -> None:
    """INV-CITE-004: Hearsay direct quotes clamp to CONTESTED/REFUTED unless primary verified."""
    unverified_dossier = await _run_hearsay_case(tmp_path, "HEARSAY", None)
    assert unverified_dossier.verdicts[0].outcome == ClaimDisposition.CONTESTED

    phantom_verifier = _StubCitationVerifier("phantom")
    phantom_dossier = await _run_hearsay_case(tmp_path, "PHANTOM", phantom_verifier)
    assert phantom_verifier.calls == [1]
    assert phantom_dossier.verdicts[0].outcome == ClaimDisposition.REFUTED

    primary_verifier = _StubCitationVerifier(
        "primary",
        primary_text="Original primary text proving that machines can think sequentially.",
    )
    verified_dossier = await _run_hearsay_case(tmp_path, "VERIFIED", primary_verifier)
    assert verified_dossier.verdicts[0].outcome == ClaimDisposition.SUPPORTED
    assert len(verified_dossier.archived_artifacts) == 2

    misquote_verifier = _StubCitationVerifier(
        "abstract",
        primary_text="Official abstract stating machines execute instructions deterministically.",
    )
    misquoted_dossier = await _run_hearsay_case(tmp_path, "MISQUOTED", misquote_verifier)
    assert misquoted_dossier.verdicts[0].outcome == ClaimDisposition.REFUTED


def test_verified_external_ref_identifier_closure_and_arxiv_url_equivalents() -> None:
    """INV-CITE-003: VERIFIED_* cited_external_refs and arxiv/doi URLs satisfy closure."""
    blob = b"Summary note referencing https://arxiv.org/abs/2305.14314v2 in prose."
    sha = compute_sha256_hex(blob)
    uri = f"cas://sha256/{sha}"
    span = ProvenanceSpan(artifact_uri=uri, artifact_sha256=sha, start_byte=0, end_byte=len(blob))
    meta = ArchivedSourceMetadata(
        artifact_uri=uri,
        artifact_sha256=sha,
        source_url="https://arxiv.org/pdf/2103.00020.pdf",
        canonical_identifiers=extract_canonical_identifiers(
            blob.decode("utf-8"),
            source_url="https://arxiv.org/pdf/2103.00020.pdf",
        ),
    )
    ext_ref = ExternalCitationRef(
        ref_id="ref-meta-1",
        raw_citation_text="Author (2025)",
        doi="https://doi.org/10.1038/NATURE12373",
        arxiv_id="2501.01234",
        url="https://proceedings.example.org/paper",
        status=UpstreamCitationStatus.VERIFIED_METADATA_ONLY,
    )
    claim = SynthesizedClaim(
        claim_id="CLM-CLOSURE-EXT",
        statement=(
            "Verified closure covers arXiv:2103.00020, arXiv:2305.14314, "
            "https://doi.org/10.1038/nature12373, arXiv:2501.01234, and "
            "https://proceedings.example.org/paper."
        ),
        provenance_spans=(span,),
        cited_external_refs=(ext_ref,),
    )
    verify_claim_identifier_closure(claim, (meta,), {uri: blob})


def _make_mixed_disposition_dossier(
    *,
    include_supported: bool,
) -> EpistemicDossier:
    raw = b"Verified primary storage evidence and contested claim context."
    sha = compute_sha256_hex(raw)
    uri = f"cas://sha256/{sha}"
    receipt = ArtifactWriteReceipt(artifact_uri=uri, sha256_hex=sha, size_bytes=len(raw))
    span = ProvenanceSpan(artifact_uri=uri, artifact_sha256=sha, start_byte=0, end_byte=len(raw))

    claims: list[SynthesizedClaim] = [
        SynthesizedClaim(
            claim_id="CLM-CONTESTED",
            statement="CONTAMINATED_CONTESTED_TEXT",
            provenance_spans=(span,),
        ),
        SynthesizedClaim(
            claim_id="CLM-REFUTED",
            statement="CONTAMINATED_REFUTED_TEXT",
            provenance_spans=(span,),
        ),
    ]
    verdicts: list[FalsificationVerdict] = [
        FalsificationVerdict(
            claim_id="CLM-CONTESTED",
            reviewer_model="anthropic:claude-sonnet-4-6",
            outcome=ClaimDisposition.CONTESTED,
            rationale="Contested.",
        ),
        FalsificationVerdict(
            claim_id="CLM-REFUTED",
            reviewer_model="anthropic:claude-sonnet-4-6",
            outcome=ClaimDisposition.REFUTED,
            rationale="Refuted.",
        ),
    ]
    if include_supported:
        claims.insert(
            0,
            SynthesizedClaim(
                claim_id="CLM-SUPPORTED",
                statement="CLEAN_SUPPORTED_FACT",
                provenance_spans=(span,),
            ),
        )
        verdicts.insert(
            0,
            FalsificationVerdict(
                claim_id="CLM-SUPPORTED",
                reviewer_model="anthropic:claude-sonnet-4-6",
                outcome=ClaimDisposition.SUPPORTED,
                rationale="Supported.",
            ),
        )
    return EpistemicDossier(
        dossier_id="DOS-PUB-FILTER",
        query="Capacities supported-only publication gate",
        synthesizer_model="google:gemini-3.8-flash",
        falsifier_model="anthropic:claude-sonnet-4-6",
        archived_artifacts=(receipt,),
        claims=tuple(claims),
        verdicts=tuple(verdicts),
    )


async def test_capacities_publish_filters_supported_and_rejects_empty(tmp_path: Path) -> None:
    """INV-PUB-005: Capacities draft rendering & CLI preview filter SUPPORTED and fail closed."""
    mixed = _make_mixed_disposition_dossier(include_supported=True)
    endpoint, payload = build_draft_endpoint_and_payload(
        mixed,
        CapacitiesDraftMode.DAILY_NOTE_APPEND,
        target_date="2026-12-30",
    )
    assert endpoint == "/blocks/daily-note/append"
    rendered_md = str(payload["markdown"])
    assert "CLM-SUPPORTED" in rendered_md
    assert "CLEAN_SUPPORTED_FACT" in rendered_md
    assert "CONTAMINATED_CONTESTED_TEXT" not in rendered_md
    assert "CONTAMINATED_REFUTED_TEXT" not in rendered_md

    dossier_path = tmp_path / "mixed.json"
    dossier_path.write_text(mixed.model_dump_json(indent=2), encoding="utf-8")
    out_buf, err_buf = io.StringIO(), io.StringIO()
    rc = run_augur_cli(
        ("publish", "--dossier", "mixed.json", "--space-id", "sp-1"),
        stdout=out_buf,
        stderr=err_buf,
        workspace_root=tmp_path,
    )
    assert rc == 0
    preview = json.loads(out_buf.getvalue())
    assert preview["claim_count"] == 1

    empty_supported = _make_mixed_disposition_dossier(include_supported=False)
    with pytest.raises(ValueError, match="SUPPORTED"):
        build_draft_endpoint_and_payload(empty_supported, CapacitiesDraftMode.DAILY_NOTE_APPEND)

    dispatched: list[str] = []

    def _record_req(req: httpx.Request) -> httpx.Response:
        dispatched.append(str(req.url))
        return httpx.Response(200, json={})

    client = httpx.AsyncClient(transport=httpx.MockTransport(_record_req))
    state_store = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "pub_empty.db"))
    secrets = EnvVarSecretProvider(environ={"CAPACITIES_API_TOKEN": "tok"})
    cfg = CapacitiesConnectorConfig(
        space_id="sp-1",
        credential_ref=parse_credential_vault_uri("env://CAPACITIES_API_TOKEN"),
    )
    async with client:
        with pytest.raises(ValueError, match="SUPPORTED"):
            await publish_dossier_to_capacities(
                empty_supported,
                cfg,
                state_store=state_store,
                secret_provider=secrets,
                http_client=client,
            )
    assert dispatched == []
    assert state_store.list_namespace_keys("capacities_v2_draft_watermarks") == ()
