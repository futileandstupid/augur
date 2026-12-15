"""Verification suite for General Research Kernel, SearchProviderPort, and Falsification Lens."""

import os
from pathlib import Path

import httpx
import pytest
from bedrock.domain import (
    IndexedPassage,
    ProvenanceSpan,
    compute_sha256_hex,
    parse_credential_vault_uri,
)
from bedrock.index import LanceHybridIndex
from bedrock.local import LocalCasArtifactLake
from hypothesis import given, settings
from hypothesis import strategies as st
from jezz.agents.agy_model import AntigravityCliModel
from jezz.guards import BudgetExceededError, ContainedPath
from jezz.secrets import EnvVarSecretProvider
from pydantic_ai.capabilities import WebFetch, WebSearch
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from augur.domain import (
    ClaimDisposition,
    FetchedDocument,
    SearchProviderPort,
    SearchQuery,
    SearchResultItem,
    SynthesizedClaim,
)
from augur.kernel import (
    HybridWebSearchAdapter,
    ResearchRunConfig,
    resolve_runtime_research_model,
    run_epistemic_research,
    verify_dossier_claims,
)

_DOC_ALPHA_BODY = (
    "<html><head><title>Capacities Architecture</title></head><body>"
    "<p>Content-addressed provenance prevents unverified epistemic drift.</p></body></html>"
)
_DOC_BETA_BODY = "Cross-family claim falsification eliminates single-vendor blind spots."


def _build_search_and_http_fixture() -> tuple[HybridWebSearchAdapter, httpx.AsyncClient]:
    async def _search_backend(query: SearchQuery) -> tuple[SearchResultItem, ...]:
        items = (
            SearchResultItem(
                url="https://docs.example.org/provenance",
                title="Provenance Architecture",
                snippet="Content-addressed provenance overview.",
            ),
            SearchResultItem(
                url="https://docs.example.org/falsification",
                title="Cross-Family Falsification",
                snippet="Independent vendor family audit.",
            ),
        )
        return items[: query.max_results]

    def _http_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/provenance":
            return httpx.Response(
                200,
                text=_DOC_ALPHA_BODY,
                headers={"content-type": "text/html; charset=utf-8"},
            )
        if request.url.path == "/falsification":
            return httpx.Response(
                200,
                text=_DOC_BETA_BODY,
                headers={"content-type": "text/plain; charset=utf-8"},
            )
        return httpx.Response(404, text="not found")

    client = httpx.AsyncClient(transport=httpx.MockTransport(_http_handler))
    adapter = HybridWebSearchAdapter(
        search_backend=_search_backend,
        http_client=client,
        default_timeout_sec=12,
    )
    return adapter, client


def _make_structured_output_call(info: AgentInfo, payload: dict[str, object]) -> ModelResponse:
    tool_name = info.output_tools[0].name
    return ModelResponse(parts=[ToolCallPart(tool_name=tool_name, args=payload)])


async def test_research_orchestrator_provenance_and_falsification(tmp_path: Path) -> None:
    """Archives sources to lake + index prior to synthesis and seals cross-family dossier."""
    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "research_lake"))
    index = LanceHybridIndex(
        ContainedPath.from_parts(tmp_path, "research_lance"),
        artifact_lake=lake,
    )
    search_adapter, http_client = _build_search_and_http_fixture()
    assert isinstance(search_adapter, SearchProviderPort)
    saw_pre_synthesis_index = False

    def _synth_fn(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal saw_pre_synthesis_index
        hits = index.search_hybrid("augur_test_ns", "provenance falsification", top_k=5)
        assert len(hits) == 2
        saw_pre_synthesis_index = True
        first_span = hits[0].passage.provenance
        second_span = hits[1].passage.provenance
        return _make_structured_output_call(
            info,
            {
                "claims": [
                    {
                        "claim_id": "CLM-RES-01",
                        "statement": "Content-addressed provenance prevents epistemic drift.",
                        "confidence": 0.94,
                        "provenance_spans": [
                            {
                                "artifact_uri": first_span.artifact_uri,
                                "artifact_sha256": first_span.artifact_sha256,
                                "start_byte": 0,
                                "end_byte": min(24, first_span.end_byte),
                            }
                        ],
                    },
                    {
                        "claim_id": "CLM-RES-02",
                        "statement": "Cross-family review catches single-family blind spots.",
                        "confidence": 0.91,
                        "provenance_spans": [
                            {
                                "artifact_uri": second_span.artifact_uri,
                                "artifact_sha256": second_span.artifact_sha256,
                                "start_byte": 0,
                                "end_byte": min(24, second_span.end_byte),
                            }
                        ],
                    },
                ]
            },
        )

    def _falsifier_fn(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _make_structured_output_call(
            info,
            {
                "outcome": "supported",
                "rationale": "Verified directly against archived CAS byte slice.",
                "contradicting_spans": [],
            },
        )

    cfg = ResearchRunConfig(
        dossier_id="DOS-RES-01",
        query="provenance and cross-family falsification",
        synthesizer_model="antigravity:gemini-3.8-pro",
        falsifier_model="anthropic:claude-sonnet-4-6",
        corpus_namespace="augur_test_ns",
        max_sources=2,
        max_audit_steps=8,
    )
    async with http_client:
        dossier = await run_epistemic_research(
            cfg,
            search_provider=search_adapter,
            artifact_lake=lake,
            hybrid_index=index,
            synthesizer_runtime_model=FunctionModel(_synth_fn),
            falsifier_runtime_model=FunctionModel(_falsifier_fn),
        )

    assert saw_pre_synthesis_index is True
    assert dossier.synthesizer_family == "google"
    assert dossier.falsifier_family == "anthropic"
    assert len(dossier.archived_artifacts) == 2
    assert len(dossier.claims) == 2
    assert all(v.passed for v in dossier.verdicts)


async def test_research_orchestrator_fails_closed_on_invalid_provenance_span(
    tmp_path: Path,
) -> None:
    """Sealing fails closed if synthesizer cites out-of-range byte offsets (INV-008)."""
    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "bad_span_lake"))
    index = LanceHybridIndex(
        ContainedPath.from_parts(tmp_path, "bad_span_lance"),
        artifact_lake=lake,
    )
    search_adapter, http_client = _build_search_and_http_fixture()

    def _bad_synth_fn(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        hits = index.search_hybrid("bad_ns", "provenance", top_k=2)
        span = hits[0].passage.provenance
        return _make_structured_output_call(
            info,
            {
                "claims": [
                    {
                        "claim_id": "CLM-BAD-01",
                        "statement": "Hallucinated byte offset beyond blob ceiling.",
                        "confidence": 0.5,
                        "provenance_spans": [
                            {
                                "artifact_uri": span.artifact_uri,
                                "artifact_sha256": span.artifact_sha256,
                                "start_byte": 0,
                                "end_byte": span.end_byte + 500,
                            }
                        ],
                    }
                ]
            },
        )

    def _unused_falsifier(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _make_structured_output_call(
            info,
            {"outcome": "supported", "rationale": "ok", "contradicting_spans": []},
        )

    cfg = ResearchRunConfig(
        dossier_id="DOS-BAD-01",
        query="provenance",
        synthesizer_model="google:gemini-3.8-flash",
        falsifier_model="openai:gpt-5.5",
        corpus_namespace="bad_ns",
        max_sources=1,
    )
    async with http_client:
        with pytest.raises(ValueError, match="exceeds"):
            await run_epistemic_research(
                cfg,
                search_provider=search_adapter,
                artifact_lake=lake,
                hybrid_index=index,
                synthesizer_runtime_model=FunctionModel(_bad_synth_fn),
                falsifier_runtime_model=FunctionModel(_unused_falsifier),
            )


async def test_falsifier_enforces_distinct_family_and_loop_budget() -> None:
    """verify_dossier_claims rejects matching vendor families and enforces LoopBudget (INV-009)."""
    with pytest.raises(ValueError, match="distinct"):
        ResearchRunConfig(
            dossier_id="DOS-SAME",
            query="invalid same family",
            synthesizer_model="antigravity:gemini-3.8-pro",
            falsifier_model="google:gemini-3.8-flash",
        )

    raw = b"Verified source passage bytes."
    sha = compute_sha256_hex(raw)
    uri = f"cas://sha256/{sha}"
    span = ProvenanceSpan(artifact_uri=uri, artifact_sha256=sha, start_byte=0, end_byte=len(raw))
    passage = IndexedPassage(
        passage_id="psg-1",
        corpus_namespace="ns",
        text=raw.decode("utf-8"),
        provenance=span,
    )
    claims = (
        SynthesizedClaim(claim_id="c1", statement="Claim one.", provenance_spans=(span,)),
        SynthesizedClaim(claim_id="c2", statement="Claim two.", provenance_spans=(span,)),
    )

    def _reviewer_fn(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _make_structured_output_call(
            info,
            {"outcome": ClaimDisposition.CONTESTED.value, "rationale": "Needs narrower scope."},
        )

    with pytest.raises(ValueError, match="distinct model families"):
        await verify_dossier_claims(
            claims,
            (passage,),
            synthesizer_model="antigravity:gemini-3.8-pro",
            reviewer_model="google:gemini-3.8-flash",
            reviewer_runtime_model=FunctionModel(_reviewer_fn),
        )

    with pytest.raises(BudgetExceededError):
        await verify_dossier_claims(
            claims,
            (passage,),
            synthesizer_model="google:gemini-3.8-flash",
            reviewer_model="anthropic:claude-sonnet-4-6",
            reviewer_runtime_model=FunctionModel(_reviewer_fn),
            max_audit_steps=1,
        )


@settings(deadline=None, max_examples=12)
@given(raw_timeout=st.integers(min_value=1, max_value=30))
async def test_provider_resolution_and_web_capabilities(raw_timeout: int) -> None:
    """Model resolver avoids os.environ mutation; HybridWebSearchAdapter builds capabilities."""
    before_env = dict(os.environ)
    agy_model = resolve_runtime_research_model("antigravity:claude-opus-4-6")
    assert isinstance(agy_model, AntigravityCliModel)

    secret_prov = EnvVarSecretProvider(environ={"AUGUR_TEST_ANTHROPIC_KEY": "sk-ant-test-key"})
    direct_model = resolve_runtime_research_model(
        "anthropic:claude-sonnet-4-6",
        credential_ref=parse_credential_vault_uri("env://AUGUR_TEST_ANTHROPIC_KEY"),
        secret_provider=secret_prov,
    )
    assert direct_model.model_name == "claude-sonnet-4-6"
    assert dict(os.environ) == before_env

    empty_adapter = HybridWebSearchAdapter()
    assert await empty_adapter.search(SearchQuery(query_text="none")) == ()
    with pytest.raises(ValueError, match="http/https"):
        await empty_adapter.fetch("ftp://invalid.example.org/file")

    adapter, client = _build_search_and_http_fixture()
    web_search_cap, web_fetch_cap = adapter.build_agent_capabilities(prefer_native=False)
    assert isinstance(web_search_cap, WebSearch)
    assert isinstance(web_fetch_cap, WebFetch)
    async with client:
        doc: FetchedDocument = await adapter.fetch(
            "https://docs.example.org/provenance",
            timeout_sec=raw_timeout,
        )
    assert doc.title == "Capacities Architecture"
    assert "<html>" not in doc.content_text
    assert "Content-addressed provenance" in doc.content_text
