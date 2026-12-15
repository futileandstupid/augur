"""General Research Agent orchestrator with atomic bedrock archival and fail-closed sealing."""

import asyncio
from collections.abc import Mapping, Sequence
from typing import Annotated, Final, Self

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
    IdentifierStr,
    InstanceGuard,
    LoopBudget,
    ShortText,
    jezz_callable,
)
from pydantic import BaseModel, Field, model_validator
from pydantic_ai import Agent

from augur.domain import (
    BoundedHttpTimeoutSec,
    EpistemicDossier,
    FetchedDocument,
    SearchProviderPort,
    SearchQuery,
    SearchResultItem,
    SynthesizedClaim,
    are_distinct_model_families,
    clamp_http_timeout_sec,
    classify_model_family,
)
from augur.kernel.falsifier import BoundedAuditSteps, verify_dossier_claims
from augur.kernel.providers import resolve_runtime_research_model

type GuardedSearchProvider = Annotated[SearchProviderPort, InstanceGuard(SearchProviderPort)]
type GuardedArtifactLake = Annotated[ArtifactLakePort, InstanceGuard(ArtifactLakePort)]
type GuardedHybridIndex = Annotated[HybridIndexPort, InstanceGuard(HybridIndexPort)]
type BoundedMaxSources = Annotated[int, Field(ge=1, le=25)]

_SYNTHESIZER_INSTRUCTIONS: Final[str] = (
    "You are the Augur primary research synthesizer. Formulate falsifiable, evidence-backed "
    "SynthesizedClaim entries strictly grounded in the archived ArtifactLakePort passages below. "
    "Every ProvenanceSpan must cite an exact archived artifact_uri, artifact_sha256, and valid "
    "[start_byte, end_byte) range within that artifact."
)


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


class DraftSynthesisOutput(BaseModel):
    """Structured claim batch emitted by the primary synthesizer prior to span verification."""

    model_config = STRICT_FROZEN_CONFIG

    claims: Annotated[
        tuple[SynthesizedClaim, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(min_length=1, max_length=128),
    ]


async def _discover_and_fetch_documents(
    config: ResearchRunConfig,
    search_provider: SearchProviderPort,
) -> list[FetchedDocument]:
    clamped_timeout = clamp_http_timeout_sec(config.timeout_sec)
    search_query = SearchQuery(
        query_text=config.query,
        max_results=config.max_sources,
        timeout_sec=clamped_timeout,
    )
    async with asyncio.timeout(float(clamped_timeout)):
        hits: tuple[SearchResultItem, ...] = await search_provider.search(search_query)
    if not hits:
        msg = f"SearchProviderPort returned zero candidate sources for query '{config.query}'."
        raise ValueError(msg)

    selected = hits[: config.max_sources]
    budget = LoopBudget(max_steps=config.max_sources)
    docs: list[FetchedDocument] = []
    idx = 0
    while idx < len(selected):
        budget.tick()
        hit = selected[idx]
        async with asyncio.timeout(float(clamped_timeout)):
            fetched = await search_provider.fetch(hit.url, timeout_sec=clamped_timeout)
        docs.append(fetched)
        idx += 1
    return docs


def _archive_documents_atomically(
    docs: Sequence[FetchedDocument],
    dossier_id: str,
    corpus_namespace: str,
    artifact_lake: ArtifactLakePort,
    hybrid_index: HybridIndexPort,
) -> tuple[tuple[ArtifactWriteReceipt, ...], tuple[IndexedPassage, ...]]:
    receipts_by_uri: dict[str, ArtifactWriteReceipt] = {}
    passages: list[IndexedPassage] = []
    for doc_idx, doc in enumerate(docs):
        encoded = doc.content_text.encode("utf-8")
        if not encoded:
            continue
        receipt = artifact_lake.put_blob(encoded, media_type=doc.media_type)
        receipts_by_uri[receipt.artifact_uri] = receipt
        span = ProvenanceSpan(
            artifact_uri=receipt.artifact_uri,
            artifact_sha256=receipt.sha256_hex,
            start_byte=0,
            end_byte=len(encoded),
        )
        passages.append(
            IndexedPassage(
                passage_id=f"{dossier_id}_src_{doc_idx}",
                corpus_namespace=corpus_namespace,
                text=doc.content_text,
                provenance=span,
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
    return tuple(receipts_by_uri.values()), tuple(passages)


def _verify_single_span_against_lake(
    span: ProvenanceSpan,
    receipts_by_uri: Mapping[str, ArtifactWriteReceipt],
    artifact_lake: ArtifactLakePort,
    owner_label: str,
) -> None:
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


def _format_synthesis_prompt(query: str, passages: Sequence[IndexedPassage]) -> str:
    blocks = [
        f"Research Query: {query}",
        "",
        "Archived Evidence Passages (cite exact artifact_uri, artifact_sha256, and byte ranges):",
    ]
    for passage in passages:
        sp = passage.provenance
        blocks.append(
            f"- passage_id={passage.passage_id} | artifact_uri={sp.artifact_uri} | "
            f"artifact_sha256={sp.artifact_sha256} | valid_bytes=0..{sp.end_byte}\n"
            f"  content: {passage.text[:6000]}"
        )
    return "\n".join(blocks)


@jezz_callable
async def run_epistemic_research(
    config: ResearchRunConfig,
    *,
    search_provider: GuardedSearchProvider,
    artifact_lake: GuardedArtifactLake,
    hybrid_index: GuardedHybridIndex,
    synthesizer_runtime_model: GuardedProviderModel | None = None,
    falsifier_runtime_model: GuardedProviderModel | None = None,
) -> EpistemicDossier:
    """Archive sources to bedrock lake + index, synthesize, verify spans, and falsify claims."""
    docs = await _discover_and_fetch_documents(config, search_provider)
    receipts, passages = _archive_documents_atomically(
        docs,
        config.dossier_id,
        config.corpus_namespace,
        artifact_lake,
        hybrid_index,
    )
    ranked_hits = hybrid_index.search_hybrid(
        config.corpus_namespace,
        config.query,
        top_k=min(20, len(passages)),
    )
    synthesis_passages = tuple(h.passage for h in ranked_hits) or passages

    synth_model = resolve_runtime_research_model(
        config.synthesizer_model,
        injected_model=synthesizer_runtime_model,
    )
    synth_agent: Agent[None, DraftSynthesisOutput] = Agent(
        synth_model,
        output_type=DraftSynthesisOutput,
        instructions=_SYNTHESIZER_INSTRUCTIONS,
    )
    prompt = _format_synthesis_prompt(config.query, synthesis_passages)
    async with asyncio.timeout(float(config.timeout_sec)):
        synth_run = await synth_agent.run(prompt)
    draft_claims = synth_run.output.claims

    receipts_by_uri = {r.artifact_uri: r for r in receipts}
    for claim in draft_claims:
        for span in claim.provenance_spans:
            _verify_single_span_against_lake(
                span,
                receipts_by_uri,
                artifact_lake,
                f"Claim '{claim.claim_id}'",
            )

    verdicts = await verify_dossier_claims(
        draft_claims,
        passages,
        synthesizer_model=config.synthesizer_model,
        reviewer_model=config.falsifier_model,
        reviewer_runtime_model=falsifier_runtime_model,
        max_audit_steps=config.max_audit_steps,
    )
    for verdict in verdicts:
        for c_span in verdict.contradicting_spans:
            _verify_single_span_against_lake(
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
        archived_artifacts=receipts,
        claims=draft_claims,
        verdicts=verdicts,
    )
