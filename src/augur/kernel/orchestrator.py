"""General Research Agent orchestrator with atomic bedrock archival and fail-closed sealing."""

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Final, Self, TypedDict, Unpack

import httpx
from bedrock.domain import (
    ArtifactLakePort,
    ArtifactWriteReceipt,
    HybridIndexPort,
    IndexedPassage,
    ProvenanceSpan,
    is_valid_byte_span,
    verify_content_sha256,
)
from jezz.agents.providers import GuardedProviderModel
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    WIRE_TUPLE_VALIDATOR,
    BoundedInt,
    IdentifierStr,
    InstanceGuard,
    LoopBudget,
    NonEmptyStr,
    ShortText,
    jezz_callable,
)
from pydantic import BaseModel, ConfigDict, Field, model_validator, with_config
from pydantic_ai import Agent, ModelRetry, RunContext, UnexpectedModelBehavior

from augur.domain import (
    ArchivedSourceMetadata,
    AttributionKind,
    BoundedAgentTurnTimeoutSec,
    BoundedHttpTimeoutSec,
    ConfidenceScore,
    EpistemicDossier,
    ExternalCitationRef,
    FetchedDocument,
    SearchProviderPort,
    SearchQuery,
    SearchResultItem,
    SynthesizedClaim,
    UpstreamCitationStatus,
    UpstreamCitationVerifierPort,
    WireAttributionKind,
    are_distinct_model_families,
    clamp_agent_turn_timeout_sec,
    clamp_citation_hop_depth,
    clamp_http_timeout_sec,
    classify_model_family,
)
from augur.kernel.falsifier import BoundedAuditSteps, verify_dossier_claims
from augur.kernel.providers import resolve_runtime_research_model
from augur.kernel.quotes import (
    extract_canonical_identifiers,
    extract_inline_double_quotes,
    resolve_anchor_utf8_span,
    verify_claim_identifier_closure,
    verify_claim_verbatim_quotes,
)

type GuardedSearchProvider = Annotated[SearchProviderPort, InstanceGuard(SearchProviderPort)]
type GuardedArtifactLake = Annotated[ArtifactLakePort, InstanceGuard(ArtifactLakePort)]
type GuardedHybridIndex = Annotated[HybridIndexPort, InstanceGuard(HybridIndexPort)]
type GuardedCitationVerifier = Annotated[
    UpstreamCitationVerifierPort,
    InstanceGuard(UpstreamCitationVerifierPort),
]
type BoundedMaxSources = Annotated[int, Field(ge=1, le=25)]

_MAX_SEARCH_CANDIDATE_POOL: Final[int] = 50
_MAX_HYBRID_PREFETCH_K: Final[int] = 200
_MAX_SYNTHESIS_PASSAGES: Final[int] = 20
_PASSAGE_CHUNK_TARGET_BYTES: Final[int] = 4_000
_MAX_CHUNKS_PER_DOCUMENT: Final[int] = 24
_CHUNK_BREAK_LOOKBACK_BYTES: Final[int] = 600
_RUNTIME_OPTIONS_CONFIG: Final[ConfigDict] = ConfigDict(
    extra="forbid",
    strict=True,
    allow_inf_nan=False,
    arbitrary_types_allowed=True,
)
_SYNTHESIZER_INSTRUCTIONS: Final[str] = (
    "You are the Augur primary research synthesizer. Formulate falsifiable, evidence-backed "
    "claims strictly grounded in the archived passages below. Cite exact passage_id and copy "
    "verbatim_anchors directly from the passage text without '...' or '…' ellipsis splicing "
    "(emit separate anchors for non-contiguous excerpts). Every inline double-quoted substring "
    "and inline URL, DOI, or arXiv identifier must appear verbatim in the cited passage."
)


@with_config(_RUNTIME_OPTIONS_CONFIG)
class ResearchRuntimeOptions(TypedDict, total=False):
    """Optional runtime model overrides and READ_ONLY citation verifier port (INV-CITE-004)."""

    synthesizer_runtime_model: GuardedProviderModel | None
    falsifier_runtime_model: GuardedProviderModel | None
    citation_verifier: GuardedCitationVerifier | None
    max_citation_hop_depth: BoundedInt


class ResearchRunConfig(BaseModel):
    """Execution parameters for ``run_epistemic_research`` enforcing cross-family routing."""

    model_config = STRICT_FROZEN_CONFIG

    dossier_id: IdentifierStr
    query: ShortText
    synthesizer_model: IdentifierStr = "google:gemini-3.8-flash"
    falsifier_model: IdentifierStr = "anthropic:claude-sonnet-4-6"
    corpus_namespace: IdentifierStr = "augur_research"
    max_sources: BoundedMaxSources = 5
    max_audit_steps: BoundedAuditSteps = 32
    timeout_sec: BoundedHttpTimeoutSec = 30
    agent_timeout_sec: BoundedAgentTurnTimeoutSec = 120

    @model_validator(mode="after")
    def _enforce_distinct_families(self) -> Self:
        if not are_distinct_model_families(self.synthesizer_model, self.falsifier_model):
            s_fam = classify_model_family(self.synthesizer_model)
            f_fam = classify_model_family(self.falsifier_model)
            msg = (
                "ResearchRunConfig requires distinct synthesizer and falsifier model families "
                f"(got '{s_fam}' vs '{f_fam}') (INV-003, INV-009)."
            )
            raise ValueError(msg)
        return self


class DraftCandidateClaim(BaseModel):
    """Draft claim citing ``passage_id`` and ``verbatim_anchors`` instead of byte offsets."""

    model_config = STRICT_FROZEN_CONFIG

    claim_id: IdentifierStr
    statement: NonEmptyStr
    confidence: ConfidenceScore = 1.0
    passage_id: IdentifierStr
    verbatim_anchors: Annotated[
        tuple[NonEmptyStr, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(min_length=1, max_length=64),
    ]
    verbatim_quotes: Annotated[
        tuple[NonEmptyStr, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=128),
    ] = ()
    attribution_kind: WireAttributionKind = AttributionKind.PRIMARY
    cited_external_refs: Annotated[
        tuple[ExternalCitationRef, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=64),
    ] = ()


class DraftSynthesisOutput(BaseModel):
    """Structured draft claim batch emitted prior to deterministic UTF-8 span resolution."""

    model_config = STRICT_FROZEN_CONFIG

    claims: Annotated[
        tuple[DraftCandidateClaim, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(min_length=1, max_length=128),
    ]


@dataclass(frozen=True)
class _ArchivedCorpusBundle:
    """Cohesive snapshot of archived receipts, passages, source metadata, and raw UTF-8 blobs."""

    receipts: tuple[ArtifactWriteReceipt, ...]
    passages: tuple[IndexedPassage, ...]
    source_metadata: tuple[ArchivedSourceMetadata, ...]
    blobs_by_uri: Mapping[str, bytes]


async def _try_fetch_non_empty_document(
    search_provider: SearchProviderPort,
    url: str,
    clamped_timeout: int,
) -> tuple[FetchedDocument | None, str]:
    try:
        async with asyncio.timeout(float(clamped_timeout)):
            fetched = await search_provider.fetch(url, timeout_sec=clamped_timeout)
    except (httpx.HTTPError, TimeoutError, ValueError) as exc:
        detail = str(exc).strip()
        label = f"{type(exc).__name__}: {detail[:120]}" if detail else type(exc).__name__
        return None, f"{url} ({label})"
    if not fetched.content_text.strip():
        return None, f"{url} (empty document body)"
    return fetched, ""


async def _collect_distinct_fetched_documents(
    candidates: Sequence[SearchResultItem],
    search_provider: SearchProviderPort,
    query_text: str,
    max_sources: int,
    clamped_timeout: int,
) -> list[FetchedDocument]:
    budget = LoopBudget(max_steps=len(candidates))
    seen_candidates: set[str] = set()
    collected_urls: set[str] = set()
    docs: list[FetchedDocument] = []
    failures: list[str] = []
    idx = 0
    while idx < len(candidates) and len(docs) < max_sources:
        budget.tick()
        candidate_url = candidates[idx].url.strip()
        idx += 1
        if candidate_url in seen_candidates:
            continue
        seen_candidates.add(candidate_url)
        fetched, err_note = await _try_fetch_non_empty_document(
            search_provider,
            candidate_url,
            clamped_timeout,
        )
        if fetched is None:
            failures.append(err_note)
            continue
        if fetched.url in collected_urls:
            continue
        collected_urls.add(fetched.url)
        seen_candidates.add(fetched.url)
        docs.append(fetched)
    if not docs:
        summary = "; ".join(failures[:5])
        msg = (
            f"Zero of {len(candidates)} candidate URLs yielded a valid non-empty document "
            f"for query '{query_text}': {summary}"
        )
        raise ValueError(msg)
    return docs


async def _discover_and_fetch_documents(
    config: ResearchRunConfig,
    search_provider: SearchProviderPort,
) -> list[FetchedDocument]:
    clamped_timeout = clamp_http_timeout_sec(config.timeout_sec)
    pool_limit = min(
        _MAX_SEARCH_CANDIDATE_POOL,
        max(config.max_sources * 3, config.max_sources),
    )
    search_query = SearchQuery(
        query_text=config.query,
        max_results=pool_limit,
        timeout_sec=clamped_timeout,
    )
    async with asyncio.timeout(float(clamped_timeout)):
        hits: tuple[SearchResultItem, ...] = await search_provider.search(search_query)
    candidates = hits[:pool_limit]
    if not candidates:
        msg = f"SearchProviderPort returned zero candidate sources for query '{config.query}'."
        raise ValueError(msg)
    return await _collect_distinct_fetched_documents(
        candidates,
        search_provider,
        config.query,
        config.max_sources,
        clamped_timeout,
    )


def _select_utf8_chunk_end(encoded: bytes, start_byte: int, max_chunk_bytes: int) -> int:
    total_len = len(encoded)
    raw_end = min(total_len, start_byte + max_chunk_bytes)
    if raw_end >= total_len:
        return total_len
    utf8_end = raw_end
    for _ in range(4):
        if utf8_end <= start_byte or (encoded[utf8_end] & 0xC0) != 0x80:
            break
        utf8_end -= 1
    if utf8_end <= start_byte:
        utf8_end = raw_end
        for _ in range(4):
            if utf8_end >= total_len or (encoded[utf8_end] & 0xC0) != 0x80:
                break
            utf8_end += 1
        return utf8_end
    lookback_floor = max(
        start_byte + ((max_chunk_bytes * 3) // 4),
        utf8_end - _CHUNK_BREAK_LOOKBACK_BYTES,
    )
    window = encoded[lookback_floor:utf8_end]
    for sep in (b"\n\n", b"\n", b" "):
        rel = window.rfind(sep)
        if rel >= 0:
            return lookback_floor + rel + len(sep)
    return utf8_end


def _partition_document_passages(
    encoded: bytes,
    receipt: ArtifactWriteReceipt,
    passage_prefix: str,
    corpus_namespace: str,
) -> list[IndexedPassage]:
    total_len = len(encoded)
    scaled_floor = (total_len + _MAX_CHUNKS_PER_DOCUMENT - 1) // _MAX_CHUNKS_PER_DOCUMENT
    chunk_max = max(_PASSAGE_CHUNK_TARGET_BYTES, scaled_floor)
    chunk_budget = LoopBudget(max_steps=(_MAX_CHUNKS_PER_DOCUMENT * 2) + 8)
    chunks: list[IndexedPassage] = []
    start_byte = 0
    chunk_idx = 0
    while start_byte < total_len:
        chunk_budget.tick()
        end_byte = _select_utf8_chunk_end(encoded, start_byte, chunk_max)
        span = ProvenanceSpan(
            artifact_uri=receipt.artifact_uri,
            artifact_sha256=receipt.sha256_hex,
            start_byte=start_byte,
            end_byte=end_byte,
        )
        chunks.append(
            IndexedPassage(
                passage_id=f"{passage_prefix}_c{chunk_idx:03d}",
                corpus_namespace=corpus_namespace,
                text=encoded[start_byte:end_byte].decode("utf-8"),
                provenance=span,
            )
        )
        start_byte = end_byte
        chunk_idx += 1
    return chunks


def _build_source_metadata_entry(
    doc: FetchedDocument,
    receipt: ArtifactWriteReceipt,
) -> ArchivedSourceMetadata:
    return ArchivedSourceMetadata(
        artifact_uri=receipt.artifact_uri,
        artifact_sha256=receipt.sha256_hex,
        source_url=doc.url,
        canonical_identifiers=extract_canonical_identifiers(
            doc.content_text[:65_536],
            source_url=doc.url,
        ),
    )


def _archive_documents_atomically(
    docs: Sequence[FetchedDocument],
    dossier_id: str,
    corpus_namespace: str,
    artifact_lake: ArtifactLakePort,
    hybrid_index: HybridIndexPort,
) -> _ArchivedCorpusBundle:
    receipts_by_uri: dict[str, ArtifactWriteReceipt] = {}
    blobs_by_uri: dict[str, bytes] = {}
    metadata_list: list[ArchivedSourceMetadata] = []
    passages: list[IndexedPassage] = []
    for doc_idx, doc in enumerate(docs):
        encoded = doc.content_text.encode("utf-8")
        if not encoded:
            continue
        receipt = artifact_lake.put_blob(encoded, media_type=doc.media_type)
        receipts_by_uri[receipt.artifact_uri] = receipt
        blobs_by_uri[receipt.artifact_uri] = encoded
        metadata_list.append(_build_source_metadata_entry(doc, receipt))
        passages.extend(
            _partition_document_passages(
                encoded,
                receipt,
                f"{dossier_id}_src_{doc_idx}_{receipt.sha256_hex[:12]}",
                corpus_namespace,
            )
        )
    if not passages:
        msg = "Cannot synthesize EpistemicDossier: zero non-empty source documents archived."
        raise ValueError(msg)
    committed = hybrid_index.upsert_passages(tuple(passages))
    if committed < len(passages):
        msg = (
            f"HybridIndexPort committed {committed} of {len(passages)} passages; "
            "failing closed prior to synthesis (INV-008)."
        )
        raise ValueError(msg)
    return _ArchivedCorpusBundle(
        receipts=tuple(receipts_by_uri.values()),
        passages=tuple(passages),
        source_metadata=tuple(metadata_list),
        blobs_by_uri=blobs_by_uri,
    )


def _verify_single_span_against_lake(
    span: ProvenanceSpan,
    receipts_by_uri: Mapping[str, ArtifactWriteReceipt],
    artifact_lake: ArtifactLakePort,
    owner_label: str,
) -> bytes:
    receipt = receipts_by_uri.get(span.artifact_uri)
    if receipt is None:
        msg = f"{owner_label} cites unarchived artifact URI '{span.artifact_uri}' (INV-008)."
        raise ValueError(msg)
    if span.artifact_sha256 != receipt.sha256_hex:
        msg = (
            f"{owner_label} SHA-256 mismatch for '{span.artifact_uri}': "
            f"cited={span.artifact_sha256}, archived={receipt.sha256_hex} (INV-008)."
        )
        raise ValueError(msg)
    stored_blob = artifact_lake.get_blob(receipt.sha256_hex)
    if not verify_content_sha256(stored_blob, span.artifact_sha256):
        msg = f"ArtifactLakePort SHA-256 integrity verification failed for '{span.artifact_uri}'."
        raise ValueError(msg)
    if not is_valid_byte_span(span.start_byte, span.end_byte, len(stored_blob)):
        msg = (
            f"{owner_label} ProvenanceSpan [{span.start_byte}, {span.end_byte}) exceeds verified "
            f"blob byte range (0..{len(stored_blob)}) for '{span.artifact_uri}' (INV-008)."
        )
        raise ValueError(msg)
    return stored_blob


def _lexical_overlap_score(query_terms: frozenset[str], text: str) -> int:
    if not query_terms:
        return 0
    lowered = text.lower()
    return sum(1 for term in query_terms if term in lowered)


def _select_run_synthesis_passages(
    hybrid_index: HybridIndexPort,
    corpus_namespace: str,
    query: str,
    passages: tuple[IndexedPassage, ...],
) -> tuple[IndexedPassage, ...]:
    target_k = min(_MAX_SYNTHESIS_PASSAGES, len(passages))
    current_by_id = {p.passage_id: p for p in passages}
    ranked_hits = hybrid_index.search_hybrid(
        corpus_namespace,
        query,
        top_k=_MAX_HYBRID_PREFETCH_K,
    )
    selected: list[IndexedPassage] = []
    seen_ids: set[str] = set()
    for hit in ranked_hits:
        matched = current_by_id.get(hit.passage.passage_id)
        if matched is None or matched.passage_id in seen_ids:
            continue
        if hit.passage.provenance != matched.provenance:
            continue
        selected.append(matched)
        seen_ids.add(matched.passage_id)
        if len(selected) >= target_k:
            return tuple(selected)
    if len(selected) < target_k:
        q_terms = frozenset(t for t in query.lower().split() if t)
        remaining = [p for p in passages if p.passage_id not in seen_ids]
        remaining.sort(key=lambda p: -_lexical_overlap_score(q_terms, p.text))
        selected.extend(remaining[: target_k - len(selected)])
    return tuple(selected) or passages[:target_k]


def _format_synthesis_prompt(query: str, passages: Sequence[IndexedPassage]) -> str:
    blocks = [
        f"Research Query: {query}",
        "",
        "Archived Evidence Passages (cite exact passage_id and verbatim_anchors):",
    ]
    for passage in passages:
        sp = passage.provenance
        blocks.append(
            f"- passage_id={passage.passage_id} | artifact_uri={sp.artifact_uri} | "
            f"artifact_sha256={sp.artifact_sha256}\n"
            f"  content: {passage.text}"
        )
    return "\n".join(blocks)


def _resolve_single_passage_anchor(
    blob: bytes,
    passage: IndexedPassage,
    anchor: str,
) -> ProvenanceSpan:
    sp = passage.provenance
    try:
        start_byte, end_byte = resolve_anchor_utf8_span(
            blob,
            anchor,
            window_start_byte=sp.start_byte,
            window_end_byte=sp.end_byte,
        )
    except ValueError as exc:
        if "not found" not in str(exc):
            raise
        start_byte, end_byte = resolve_anchor_utf8_span(blob, anchor)
    return ProvenanceSpan(
        artifact_uri=sp.artifact_uri,
        artifact_sha256=sp.artifact_sha256,
        start_byte=start_byte,
        end_byte=end_byte,
    )


def _sanitize_draft_external_refs(
    refs: tuple[ExternalCitationRef, ...],
) -> tuple[ExternalCitationRef, ...]:
    return tuple(
        ref.model_copy(
            update={
                "status": UpstreamCitationStatus.UNVERIFIED_HEARSAY,
                "resolved_artifact_uri": None,
                "resolved_artifact_sha256": None,
            }
        )
        for ref in refs
    )


def _resolve_draft_claims(
    draft_output: DraftSynthesisOutput,
    passages_by_id: Mapping[str, IndexedPassage],
    bundle: _ArchivedCorpusBundle,
    *,
    check_identifier_closure: bool,
) -> tuple[SynthesizedClaim, ...]:
    resolved_claims: list[SynthesizedClaim] = []
    for draft in draft_output.claims:
        passage = passages_by_id.get(draft.passage_id)
        if passage is None:
            msg = (
                f"Draft claim '{draft.claim_id}' cites unknown passage_id "
                f"'{draft.passage_id}' across available anchor passages (INV-QUOTE-001)."
            )
            raise ValueError(msg)
        blob = bundle.blobs_by_uri.get(passage.provenance.artifact_uri)
        if blob is None:
            msg = f"Missing archived blob for '{passage.provenance.artifact_uri}'."
            raise ValueError(msg)
        spans = tuple(
            _resolve_single_passage_anchor(blob, passage, anchor)
            for anchor in draft.verbatim_anchors
        )
        claim = SynthesizedClaim(
            claim_id=draft.claim_id,
            statement=draft.statement,
            confidence=draft.confidence,
            provenance_spans=spans,
            verbatim_quotes=draft.verbatim_quotes,
            attribution_kind=draft.attribution_kind,
            cited_external_refs=_sanitize_draft_external_refs(draft.cited_external_refs),
        )
        verify_claim_verbatim_quotes(claim, bundle.blobs_by_uri)
        if check_identifier_closure:
            verify_claim_identifier_closure(claim, bundle.source_metadata, bundle.blobs_by_uri)
        resolved_claims.append(claim)
    return tuple(resolved_claims)


async def _run_bounded_synthesis(
    synth_model: GuardedProviderModel,
    prompt: str,
    passages_by_id: Mapping[str, IndexedPassage],
    bundle: _ArchivedCorpusBundle,
    clamped_agent_timeout: int,
    *,
    check_identifier_closure: bool,
) -> tuple[SynthesizedClaim, ...]:
    last_errors: list[ValueError] = []
    resolved_holder: list[tuple[SynthesizedClaim, ...]] = []
    synth_agent: Agent[None, DraftSynthesisOutput] = Agent(
        synth_model,
        output_type=DraftSynthesisOutput,
        instructions=_SYNTHESIZER_INSTRUCTIONS,
        retries=1,
    )

    @synth_agent.output_validator
    def _validate_anchors_and_quotes(
        ctx: RunContext[None],
        output: DraftSynthesisOutput,
    ) -> DraftSynthesisOutput:
        try:
            resolved = _resolve_draft_claims(
                output,
                passages_by_id,
                bundle,
                check_identifier_closure=check_identifier_closure,
            )
        except ValueError as exc:
            last_errors.append(exc)
            if ctx.retry < 1:
                raise ModelRetry(str(exc)) from exc
            raise
        resolved_holder.clear()
        resolved_holder.append(resolved)
        return output

    try:
        async with asyncio.timeout(float(clamped_agent_timeout)):
            _ = await synth_agent.run(prompt)
    except UnexpectedModelBehavior as exc:
        if last_errors:
            raise last_errors[-1] from exc
        msg = f"Synthesizer anchor output validation failed after 1 retry: {exc}"
        raise ValueError(msg) from exc
    return resolved_holder[-1]


def _bind_verified_ref_primary_spans(
    claim: SynthesizedClaim,
    resolved_by_id: Mapping[str, ExternalCitationRef],
    blobs_by_uri: Mapping[str, bytes],
) -> SynthesizedClaim:
    direct_quotes = (*extract_inline_double_quotes(claim.statement), *claim.verbatim_quotes)
    updated_refs: list[ExternalCitationRef] = []
    extra_spans: list[ProvenanceSpan] = []
    primary_statuses = {
        UpstreamCitationStatus.VERIFIED_PRIMARY_TEXT,
        UpstreamCitationStatus.VERIFIED_ABSTRACT_ONLY,
    }
    for raw_ref in claim.cited_external_refs:
        ref = resolved_by_id.get(raw_ref.ref_id, raw_ref)
        uri, sha = ref.resolved_artifact_uri, ref.resolved_artifact_sha256
        if ref.status in primary_statuses and uri is not None and sha is not None:
            p_blob = blobs_by_uri.get(uri)
            if p_blob is None:
                ref = ref.model_copy(update={"status": UpstreamCitationStatus.UNVERIFIED_HEARSAY})
            elif direct_quotes:
                try:
                    matched = [resolve_anchor_utf8_span(p_blob, q) for q in direct_quotes]
                except ValueError:
                    ref = ref.model_copy(
                        update={"status": UpstreamCitationStatus.PHANTOM_OR_MISQUOTED}
                    )
                else:
                    extra_spans.extend(
                        ProvenanceSpan(
                            artifact_uri=uri,
                            artifact_sha256=sha,
                            start_byte=s,
                            end_byte=e,
                        )
                        for s, e in matched
                    )
        updated_refs.append(ref)
    merged_spans = (*claim.provenance_spans, *extra_spans)[:128]
    return claim.model_copy(
        update={
            "provenance_spans": merged_spans,
            "cited_external_refs": tuple(updated_refs),
        }
    )


def _collect_unique_external_refs(
    claims: Sequence[SynthesizedClaim],
) -> tuple[ExternalCitationRef, ...]:
    seen_ids: set[str] = set()
    unique: list[ExternalCitationRef] = []
    for claim in claims:
        for ref in claim.cited_external_refs:
            if ref.ref_id not in seen_ids:
                seen_ids.add(ref.ref_id)
                unique.append(ref)
    return tuple(unique)


async def _verify_external_citations_if_configured(
    claims: tuple[SynthesizedClaim, ...],
    bundle: _ArchivedCorpusBundle,
    artifact_lake: ArtifactLakePort,
    hybrid_index: HybridIndexPort,
    verifier: UpstreamCitationVerifierPort | None,
    hop_depth: int,
) -> tuple[tuple[SynthesizedClaim, ...], _ArchivedCorpusBundle]:
    unique_refs = _collect_unique_external_refs(claims)
    if verifier is None or not unique_refs:
        return claims, bundle
    clamped_hops = clamp_citation_hop_depth(hop_depth)
    resolved_refs, new_receipts, new_passages = await verifier.verify_citations(
        unique_refs,
        artifact_lake,
        hybrid_index,
        max_hop_depth=clamped_hops,
    )
    receipts_by_uri = {r.artifact_uri: r for r in bundle.receipts}
    blobs_by_uri = dict(bundle.blobs_by_uri)
    for new_rec in new_receipts:
        stored = artifact_lake.get_blob(new_rec.sha256_hex)
        if not verify_content_sha256(stored, new_rec.sha256_hex):
            msg = f"Citation verifier blob SHA-256 mismatch for '{new_rec.artifact_uri}'."
            raise ValueError(msg)
        receipts_by_uri[new_rec.artifact_uri] = new_rec
        blobs_by_uri[new_rec.artifact_uri] = stored
    valid_extra_passages = tuple(
        p for p in new_passages if p.provenance.artifact_uri in receipts_by_uri
    )
    resolved_by_id = {r.ref_id: r for r in resolved_refs}
    enriched_claims = tuple(
        _bind_verified_ref_primary_spans(c, resolved_by_id, blobs_by_uri) for c in claims
    )
    updated_bundle = _ArchivedCorpusBundle(
        receipts=tuple(receipts_by_uri.values()),
        passages=(*bundle.passages, *valid_extra_passages),
        source_metadata=bundle.source_metadata,
        blobs_by_uri=blobs_by_uri,
    )
    return enriched_claims, updated_bundle


def _verify_all_claim_closures_and_spans(
    claims: Sequence[SynthesizedClaim],
    bundle: _ArchivedCorpusBundle,
    artifact_lake: ArtifactLakePort,
) -> dict[str, ArtifactWriteReceipt]:
    receipts_by_uri = {r.artifact_uri: r for r in bundle.receipts}
    for claim in claims:
        for span in claim.provenance_spans:
            _ = _verify_single_span_against_lake(
                span,
                receipts_by_uri,
                artifact_lake,
                f"Claim '{claim.claim_id}'",
            )
        verify_claim_verbatim_quotes(claim, bundle.blobs_by_uri)
        verify_claim_identifier_closure(claim, bundle.source_metadata, bundle.blobs_by_uri)
    return receipts_by_uri


@jezz_callable
async def run_epistemic_research(
    config: ResearchRunConfig,
    *,
    search_provider: GuardedSearchProvider,
    artifact_lake: GuardedArtifactLake,
    hybrid_index: GuardedHybridIndex,
    **options: Unpack[ResearchRuntimeOptions],
) -> EpistemicDossier:
    """Archive sources to bedrock lake + index, resolve verbatim anchors, and falsify claims."""
    synthesizer_runtime_model = options.get("synthesizer_runtime_model")
    falsifier_runtime_model = options.get("falsifier_runtime_model")
    citation_verifier = options.get("citation_verifier")
    max_citation_hop_depth = options.get("max_citation_hop_depth", 1)

    docs = await _discover_and_fetch_documents(config, search_provider)
    bundle = _archive_documents_atomically(
        docs,
        config.dossier_id,
        config.corpus_namespace,
        artifact_lake,
        hybrid_index,
    )
    synthesis_passages = _select_run_synthesis_passages(
        hybrid_index,
        config.corpus_namespace,
        config.query,
        bundle.passages,
    )
    clamped_agent_timeout = clamp_agent_turn_timeout_sec(config.agent_timeout_sec)
    synth_model = resolve_runtime_research_model(
        config.synthesizer_model,
        injected_model=synthesizer_runtime_model,
        timeout_sec=clamped_agent_timeout,
    )
    prompt = _format_synthesis_prompt(config.query, synthesis_passages)
    passages_by_id = {p.passage_id: p for p in bundle.passages}
    synthesized_claims = await _run_bounded_synthesis(
        synth_model,
        prompt,
        passages_by_id,
        bundle,
        clamped_agent_timeout,
        check_identifier_closure=(citation_verifier is None),
    )
    final_claims, final_bundle = await _verify_external_citations_if_configured(
        synthesized_claims,
        bundle,
        artifact_lake,
        hybrid_index,
        citation_verifier,
        max_citation_hop_depth,
    )
    receipts_by_uri = _verify_all_claim_closures_and_spans(
        final_claims,
        final_bundle,
        artifact_lake,
    )
    verdicts = await verify_dossier_claims(
        final_claims,
        final_bundle.passages,
        synthesizer_model=config.synthesizer_model,
        reviewer_model=config.falsifier_model,
        reviewer_runtime_model=falsifier_runtime_model,
        max_audit_steps=config.max_audit_steps,
        agent_timeout_sec=clamped_agent_timeout,
    )
    for verdict in verdicts:
        for c_span in verdict.contradicting_spans:
            _ = _verify_single_span_against_lake(
                c_span,
                receipts_by_uri,
                artifact_lake,
                f"Verdict '{verdict.claim_id}'",
            )
    return EpistemicDossier(
        dossier_id=config.dossier_id,
        query=config.query,
        synthesizer_model=config.synthesizer_model,
        falsifier_model=config.falsifier_model,
        archived_artifacts=final_bundle.receipts,
        claims=final_claims,
        verdicts=verdicts,
        source_metadata=final_bundle.source_metadata,
    )
