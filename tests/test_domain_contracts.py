"""Contract, routing, schema, and hexagonal port tests for ``augur.domain``."""

import ast
from pathlib import Path
from typing import ClassVar

import pytest
from alloy.domain import CoreRecord, ValidatedCoreEnvelope, frame_raw_wire, ingest_wire_with_model
from bedrock.domain import ArtifactWriteReceipt, ProvenanceSpan, compute_sha256_hex
from hypothesis import given
from hypothesis import strategies as st
from jezz.guards import IdentifierStr, ShortText
from pydantic import ValidationError

from augur.domain.bounds import MutationPosture
from augur.domain.ports import ConnectorPort, SearchProviderPort
from augur.domain.routing import (
    are_distinct_model_families,
    classify_model_family,
    is_antigravity_model_spec,
)
from augur.domain.schemas import (
    BoundConnectorCapability,
    ClaimDisposition,
    ConnectorCapabilitySpec,
    EpistemicDossier,
    FalsificationVerdict,
    FetchedDocument,
    MontyResourceEnvelope,
    SearchQuery,
    SearchResultItem,
    SynthesizedClaim,
)


class _SampleRecord(CoreRecord):
    """Minimal CoreRecord fixture for verifying ConnectorPort protocol conformance."""

    __event_source__: ClassVar[str] = "capacities"
    __event_discriminator__: ClassVar[str] = "space_summary"

    space_id: IdentifierStr
    title: ShortText


class _FakeConnector:
    """Cohesive fake ConnectorPort implementation sharing state across all methods."""

    def __init__(self, connector_id: str) -> None:
        self._connector_id = connector_id
        self._invocations: list[str] = []

    @property
    def connector_id(self) -> str:
        return self._connector_id

    def capability_specs(self) -> tuple[ConnectorCapabilitySpec, ...]:
        self._invocations.append("specs")
        return (
            ConnectorCapabilitySpec(
                connector_id=self._connector_id,
                name="fake_lookup",
                description="Read-only lookup capability.",
                posture=MutationPosture.READ_ONLY,
                posture_rank=0,
            ),
        )

    def bind_capabilities(self) -> tuple[BoundConnectorCapability, ...]:
        specs = self.capability_specs()
        return (
            BoundConnectorCapability(
                spec=specs[0],
                handler=lambda: self._connector_id,
            ),
        )

    async def ingest_batch(self, *, limit: int = 50) -> tuple[ValidatedCoreEnvelope, ...]:
        self._invocations.append(f"ingest:{limit}")
        frame = frame_raw_wire(
            "capacities",
            "space_summary",
            '{"source_event_at":"2026-12-14T12:00:00.000Z","space_id":"sp-1","title":"Notes"}',
            "2026-12-14T12:00:01.000Z",
        )
        disp = ingest_wire_with_model(frame, _SampleRecord, "2026-12-14T12:00:01.000Z")
        assert isinstance(disp, ValidatedCoreEnvelope)
        return (disp,)


class _FakeSearchProvider:
    """Cohesive fake SearchProviderPort implementation sharing state across methods."""

    def __init__(self, corpus_title: str) -> None:
        self._corpus_title = corpus_title

    async def search(self, query: SearchQuery) -> tuple[SearchResultItem, ...]:
        return (
            SearchResultItem(
                url="https://example.org/doc",
                title=f"{self._corpus_title}: {query.query_text}",
                snippet="Verified snippet.",
            ),
        )

    async def fetch(self, url: str, *, timeout_sec: int = 15) -> FetchedDocument:
        return FetchedDocument(
            url=url,
            title=f"{self._corpus_title} ({timeout_sec}s)",
            content_text="Empirical measurement payload.",
        )


def _sample_receipt_and_span() -> tuple[ArtifactWriteReceipt, ProvenanceSpan]:
    payload = b"Empirical evidence body for SHA-256 provenance verification."
    digest = compute_sha256_hex(payload)
    receipt = ArtifactWriteReceipt(
        artifact_uri=f"cas://sha256/{digest}",
        sha256_hex=digest,
        size_bytes=len(payload),
        media_type="text/plain",
    )
    span = ProvenanceSpan(
        artifact_uri=receipt.artifact_uri,
        artifact_sha256=digest,
        start_byte=0,
        end_byte=18,
    )
    return receipt, span


def test_classify_model_family_across_loopback_and_direct_providers() -> None:
    """Model family classification resolves underlying vendor families across routes."""
    assert classify_model_family("test") == "test"
    assert classify_model_family("google:gemini-3.8-flash") == "google"
    assert classify_model_family("google-cloud:gemini-3.8-pro") == "google"
    assert classify_model_family("antigravity:gemini-3.8-pro") == "google"
    assert classify_model_family("antigravity:helium") == "google"
    assert classify_model_family("antigravity:helium-low") == "google"
    assert classify_model_family("antigravity:neon") == "google"
    assert classify_model_family("antigravity:carbon-medium") == "google"
    assert classify_model_family("antigravity:hydrogen-high") == "google"
    assert classify_model_family("antigravity:argon") == "google"
    assert classify_model_family("antigravity:flash") == "google"
    assert classify_model_family("antigravity:pro") == "google"
    assert classify_model_family("antigravity:orchestrator-neon") == "google"
    assert classify_model_family("antigravity:claude-sonnet-4-6") == "anthropic"
    assert are_distinct_model_families(
        "antigravity:helium-low",
        "anthropic:claude-sonnet-4-6",
    )
    assert classify_model_family("antigravity:gpt-5") == "openai"
    assert classify_model_family("antigravity:local-router") == "unknown"
    assert classify_model_family("anthropic:claude-opus-4-6") == "anthropic"
    assert classify_model_family("openai:gpt-5") == "openai"
    assert classify_model_family("openai-responses:o3") == "openai"
    assert classify_model_family("openrouter:anthropic/claude-sonnet-4-6") == "anthropic"
    assert classify_model_family("gateway/openai:gpt-5") == "openai"
    assert classify_model_family("mistral:mistral-large-latest") == "mistral"
    assert classify_model_family("xai:grok-4") == "xai"
    assert classify_model_family("deepseek:deepseek-r1") == "deepseek"
    assert classify_model_family("cohere:command-a") == "cohere"
    assert classify_model_family("ollama:llama-3.3-70b") == "meta"
    assert classify_model_family("ollama:qwen-3-coder") == "qwen"
    assert classify_model_family("custom:proprietary-v1") == "unknown"
    assert is_antigravity_model_spec("antigravity:gemini-3.8-pro") is True
    assert is_antigravity_model_spec("google:gemini-3.8-pro") is False
    assert are_distinct_model_families("google:gemini-3.8-pro", "anthropic:claude-sonnet-4-6")
    assert not are_distinct_model_families(
        "antigravity:gemini-3.8-pro",
        "google:gemini-3.8-flash",
    )


def test_opaque_hosting_aliases_and_bedrock_vendor_slug_routing() -> None:
    """Dot-delimited Bedrock slugs resolve vendor families; opaque aliases fail closed (INV-016)."""
    assert classify_model_family("bedrock:anthropic.claude-sonnet-4-5") == "anthropic"
    assert classify_model_family("bedrock:us.anthropic.claude-sonnet-4-5") == "anthropic"
    assert classify_model_family("bedrock:meta.llama3-70b") == "meta"
    assert classify_model_family("bedrock:amazon.nova-pro") == "amazon"
    assert classify_model_family("bedrock:us.amazon.nova-pro-v1:0") == "amazon"
    assert classify_model_family("bedrock:us.deepseek.r1-v1:0") == "deepseek"

    for opaque_spec in (
        "azure:prod-chat",
        "bedrock:my-endpoint",
        "openrouter:custom-alias",
        "antigravity:local-router",
        "custom:proprietary-v1",
        "ollama:custom-gguf",
        "groq:prod-tier",
        "test:opaque-alias",
    ):
        assert classify_model_family(opaque_spec) == "unknown"

    assert are_distinct_model_families("openai:gpt-4o", "azure:prod-chat") is False
    assert are_distinct_model_families("azure:prod-chat", "openai:gpt-4o") is False
    assert are_distinct_model_families("azure:deploy-a", "bedrock:deploy-b") is False
    assert (
        are_distinct_model_families(
            "bedrock:anthropic.claude-sonnet-4-5",
            "anthropic:claude-sonnet-4-5",
        )
        is False
    )
    assert (
        are_distinct_model_families(
            "bedrock:us.anthropic.claude-sonnet-4-5",
            "bedrock:amazon.nova-pro",
        )
        is True
    )


def test_foreign_hosted_model_family_classification() -> None:
    """Foreign-hosted models classify under the underlying vendor family (INV-011)."""
    assert classify_model_family("google-vertex:claude-sonnet-4-5") == "anthropic"
    assert classify_model_family("google-cloud:claude-opus-4-6") == "anthropic"
    assert classify_model_family("openai-chat:deepseek-r1") == "deepseek"
    assert classify_model_family("antigravity:claude-sonnet-4-5") == "anthropic"
    assert classify_model_family("gateway/google-vertex:claude-sonnet-4-5") == "anthropic"
    assert classify_model_family("google-vertex:medlm-large") == "google"
    assert (
        are_distinct_model_families(
            "google-vertex:claude-sonnet-4-5",
            "anthropic:claude-sonnet-4-5",
        )
        is False
    )
    assert (
        are_distinct_model_families(
            "openai-chat:deepseek-r1",
            "deepseek:deepseek-chat",
        )
        is False
    )


@given(
    transport_prefix=st.sampled_from(
        (
            "google",
            "google-cloud",
            "google-vertex",
            "google-gla",
            "openai",
            "openai-chat",
            "openai-responses",
            "anthropic",
            "antigravity",
            "openrouter",
            "bedrock",
            "azure",
            "gateway/google-vertex",
            "gateway/openai",
        )
    ),
    vendor_case=st.sampled_from(
        (
            ("claude-sonnet-4-5", "anthropic"),
            ("anthropic/claude-opus-4-6", "anthropic"),
            ("anthropic.claude-sonnet-4-5", "anthropic"),
            ("us.anthropic.claude-sonnet-4-5", "anthropic"),
            ("meta.llama3-70b", "meta"),
            ("amazon.nova-pro", "amazon"),
            ("gemini-3.8-pro", "google"),
            ("gemma-3-27b", "google"),
            ("gpt-5", "openai"),
            ("o3-mini", "openai"),
            ("deepseek-r1", "deepseek"),
            ("mistral-large-latest", "mistral"),
            ("grok-4", "xai"),
            ("command-a", "cohere"),
            ("llama-3.3-70b", "meta"),
            ("qwen-3-coder", "qwen"),
        )
    ),
)
def test_foreign_hosted_vendor_slug_precedence_property(
    transport_prefix: str,
    vendor_case: tuple[str, str],
) -> None:
    """Slug vendor inference precedes hosting transport prefix across combinations (INV-011)."""
    slug, expected_family = vendor_case
    assert classify_model_family(f"{transport_prefix}:{slug}") == expected_family


def test_classify_model_family_rejects_malformed_or_secret_specs() -> None:
    """Whitespace, control characters, or credential URIs fail closed."""
    with pytest.raises(ValueError, match="whitespace"):
        classify_model_family("google: gemini")
    with pytest.raises(ValueError, match="credential"):
        classify_model_family("env://OPENAI_API_KEY")
    with pytest.raises(ValueError, match="identifier"):
        classify_model_family("google:")


@given(
    raw_mem=st.integers(min_value=0, max_value=536_870_912),
    raw_dur=st.integers(min_value=0, max_value=60_000),
    raw_rec=st.integers(min_value=0, max_value=512),
    raw_susp=st.integers(min_value=0, max_value=512),
)
def test_monty_resource_envelope_clamping_and_ty_invariant(
    raw_mem: int,
    raw_dur: int,
    raw_rec: int,
    raw_susp: int,
) -> None:
    """MontyResourceEnvelope.from_unclamped clamps bounds and enforces ty checks (INV-002)."""
    env = MontyResourceEnvelope.from_unclamped(
        max_memory_bytes=raw_mem,
        max_duration_ms=raw_dur,
        max_recursion_depth=raw_rec,
        max_suspensions=raw_susp,
    )
    assert 4_194_304 <= env.max_memory_bytes <= 268_435_456
    assert 50 <= env.max_duration_ms <= 30_000
    assert 16 <= env.max_recursion_depth <= 256
    assert 1 <= env.max_suspensions <= 128
    assert env.enforce_ty_typecheck is True


def test_monty_resource_envelope_rejects_disabled_ty_typecheck() -> None:
    """Disabling ty type-checking on MontyResourceEnvelope raises ValidationError."""
    with pytest.raises(ValidationError, match="enforce_ty_typecheck"):
        MontyResourceEnvelope(enforce_ty_typecheck=False)


def test_epistemic_dossier_provenance_and_cross_family_invariants() -> None:
    """EpistemicDossier enforces ProvenanceSpan closure and distinct model families (INV-003)."""
    receipt, span = _sample_receipt_and_span()
    claim = SynthesizedClaim(
        claim_id="CLM-001",
        statement="Verified empirical finding.",
        confidence=0.95,
        provenance_spans=(span,),
    )
    verdict = FalsificationVerdict(
        claim_id="CLM-001",
        reviewer_model="anthropic:claude-sonnet-4-6",
        outcome=ClaimDisposition.SUPPORTED,
        rationale="Byte-range provenance matches primary claim.",
    )
    dossier = EpistemicDossier(
        dossier_id="DOS-001",
        query="Evaluate empirical claim.",
        synthesizer_model="google:gemini-3.8-pro",
        falsifier_model="anthropic:claude-sonnet-4-6",
        archived_artifacts=(receipt,),
        claims=(claim,),
        verdicts=(verdict,),
    )
    assert dossier.synthesizer_family == "google"
    assert dossier.falsifier_family == "anthropic"
    assert verdict.passed is True

    with pytest.raises(ValidationError, match="distinct model families"):
        EpistemicDossier(
            dossier_id="DOS-002",
            query="Evaluate empirical claim.",
            synthesizer_model="antigravity:gemini-3.8-pro",
            falsifier_model="google:gemini-3.8-flash",
            archived_artifacts=(receipt,),
            claims=(claim,),
            verdicts=(
                FalsificationVerdict(
                    claim_id="CLM-001",
                    reviewer_model="google:gemini-3.8-flash",
                    outcome=ClaimDisposition.SUPPORTED,
                    rationale="Same family review.",
                ),
            ),
        )

    with pytest.raises(ValidationError, match="distinct model families"):
        EpistemicDossier(
            dossier_id="DOS-002B",
            query="Evaluate empirical claim.",
            synthesizer_model="openai:gpt-4o",
            falsifier_model="azure:prod-chat",
            archived_artifacts=(receipt,),
            claims=(claim,),
            verdicts=(
                FalsificationVerdict(
                    claim_id="CLM-001",
                    reviewer_model="azure:prod-chat",
                    outcome=ClaimDisposition.SUPPORTED,
                    rationale="Opaque router alias cannot satisfy cross-family check.",
                ),
            ),
        )

    empty_span = ProvenanceSpan(
        artifact_uri=receipt.artifact_uri,
        artifact_sha256=receipt.sha256_hex,
        start_byte=4,
        end_byte=4,
    )
    with pytest.raises(ValidationError, match="non-empty"):
        SynthesizedClaim(
            claim_id="CLM-EMPTY",
            statement="Vacuous span.",
            provenance_spans=(empty_span,),
        )

    bad_span = ProvenanceSpan(
        artifact_uri=receipt.artifact_uri,
        artifact_sha256=receipt.sha256_hex,
        start_byte=0,
        end_byte=receipt.size_bytes + 10,
    )
    bad_claim = SynthesizedClaim(
        claim_id="CLM-001",
        statement="Out-of-range span.",
        provenance_spans=(bad_span,),
    )
    with pytest.raises(ValidationError, match="exceeds archived artifact size"):
        EpistemicDossier(
            dossier_id="DOS-003",
            query="Evaluate empirical claim.",
            synthesizer_model="google:gemini-3.8-pro",
            falsifier_model="anthropic:claude-sonnet-4-6",
            archived_artifacts=(receipt,),
            claims=(bad_claim,),
            verdicts=(verdict,),
        )


def test_epistemic_dossier_rejects_missing_artifact_or_verdict_mismatch() -> None:
    """Unknown artifact URI, SHA-256 mismatch, or missing verdict fails closed."""
    receipt, span = _sample_receipt_and_span()
    other_digest = "a" * 64
    unknown_uri_claim = SynthesizedClaim(
        claim_id="CLM-001",
        statement="Unknown URI.",
        provenance_spans=(
            ProvenanceSpan(
                artifact_uri=f"cas://sha256/{other_digest}",
                artifact_sha256=other_digest,
                start_byte=0,
                end_byte=5,
            ),
        ),
    )
    verdict = FalsificationVerdict(
        claim_id="CLM-001",
        reviewer_model="anthropic:claude-sonnet-4-6",
        outcome=ClaimDisposition.CONTESTED,
        rationale="Contested evidence.",
    )
    with pytest.raises(ValidationError, match="unarchived artifact"):
        EpistemicDossier(
            dossier_id="DOS-004",
            query="Query.",
            synthesizer_model="google:gemini-3.8-pro",
            falsifier_model="anthropic:claude-sonnet-4-6",
            archived_artifacts=(receipt,),
            claims=(unknown_uri_claim,),
            verdicts=(verdict,),
        )

    mismatched_hash_claim = SynthesizedClaim(
        claim_id="CLM-001",
        statement="Bad digest.",
        provenance_spans=(
            ProvenanceSpan(
                artifact_uri=receipt.artifact_uri,
                artifact_sha256=other_digest,
                start_byte=0,
                end_byte=5,
            ),
        ),
    )
    with pytest.raises(ValidationError, match="SHA-256"):
        EpistemicDossier(
            dossier_id="DOS-005",
            query="Query.",
            synthesizer_model="google:gemini-3.8-pro",
            falsifier_model="anthropic:claude-sonnet-4-6",
            archived_artifacts=(receipt,),
            claims=(mismatched_hash_claim,),
            verdicts=(verdict,),
        )

    valid_claim = SynthesizedClaim(
        claim_id="CLM-001",
        statement="Valid claim.",
        provenance_spans=(span,),
    )
    wrong_verdict = FalsificationVerdict(
        claim_id="CLM-999",
        reviewer_model="anthropic:claude-sonnet-4-6",
        outcome=ClaimDisposition.SUPPORTED,
        rationale="Wrong claim id.",
    )
    with pytest.raises(ValidationError, match="verdict coverage"):
        EpistemicDossier(
            dossier_id="DOS-006",
            query="Query.",
            synthesizer_model="google:gemini-3.8-pro",
            falsifier_model="anthropic:claude-sonnet-4-6",
            archived_artifacts=(receipt,),
            claims=(valid_claim,),
            verdicts=(wrong_verdict,),
        )


async def test_connector_and_search_ports_and_domain_import_isolation() -> None:
    """ConnectorPort, SearchProviderPort, and zero forbidden domain imports hold."""
    with pytest.raises(ValidationError, match="posture_rank"):
        ConnectorCapabilitySpec(
            connector_id="capacities",
            name="bad_rank",
            description="Mismatched rank.",
            posture=MutationPosture.GATED_WRITE,
            posture_rank=0,
        )

    connector = _FakeConnector("capacities")
    assert isinstance(connector, ConnectorPort)
    bound = connector.bind_capabilities()
    assert len(bound) == 1
    assert bound[0].handler() == "capacities"
    envelopes = await connector.ingest_batch(limit=5)
    assert len(envelopes) == 1

    search_provider = _FakeSearchProvider("Corpus")
    assert isinstance(search_provider, SearchProviderPort)
    hits = await search_provider.search(SearchQuery(query_text="monty bounds"))
    assert len(hits) == 1
    fetched = await search_provider.fetch(hits[0].url, timeout_sec=10)
    assert "Empirical" in fetched.content_text

    domain_dir = Path(__file__).resolve().parents[1] / "src" / "augur" / "domain"
    forbidden = {"pydantic_ai_harness", "httpx", "mcp", "subprocess", "socket"}
    for py_file in sorted(domain_dir.glob("*.py")):
        source_text = py_file.read_text(encoding="utf-8")
        assert all(len(line) <= 100 for line in source_text.splitlines())
        tree = ast.parse(source_text, filename=py_file.name)
        imported_roots = {
            node.module.split(".", maxsplit=1)[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module
        } | {
            alias.name.split(".", maxsplit=1)[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        }
        assert not (imported_roots & forbidden)
