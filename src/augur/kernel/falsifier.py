"""Cross-family claim falsification lens enforcing distinct vendor families and LoopBudget."""

import asyncio
from collections.abc import Sequence
from typing import Annotated, Final

from bedrock.domain import IndexedPassage, ProvenanceSpan
from jezz.agents.providers import GuardedProviderModel
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    WIRE_TUPLE_VALIDATOR,
    IdentifierStr,
    LoopBudget,
    NonEmptyStr,
    jezz_callable,
)
from pydantic import BaseModel, BeforeValidator, Field
from pydantic_ai import Agent

from augur.domain import (
    ClaimDisposition,
    FalsificationVerdict,
    SynthesizedClaim,
    are_distinct_model_families,
    classify_model_family,
)
from augur.kernel.providers import resolve_runtime_research_model

type ClaimBatchSeq = Annotated[Sequence[SynthesizedClaim], Field(min_length=1, max_length=128)]
type PassageBatchSeq = Annotated[Sequence[IndexedPassage], Field(min_length=1, max_length=512)]
type BoundedAuditSteps = Annotated[int, Field(ge=1, le=256)]


def _coerce_claim_disposition(raw: object) -> object:
    if isinstance(raw, ClaimDisposition):
        return raw
    if isinstance(raw, str):
        return ClaimDisposition(raw)
    return raw


type WireClaimDisposition = Annotated[
    ClaimDisposition,
    BeforeValidator(_coerce_claim_disposition),
]

_AUDIT_STEP_TIMEOUT_SEC: Final[float] = 30.0
_FALSIFIER_INSTRUCTIONS: Final[str] = (
    "You are an independent epistemic falsification auditor. Attempt to refute the candidate "
    "claim strictly against the archived source passages and byte spans. Classify the claim as "
    "'supported', 'contested', or 'refuted' with concise evidence-backed rationale."
)


class ClaimAuditDecision(BaseModel):
    """Structured single-claim review emitted by the cross-family falsifier agent."""

    model_config = STRICT_FROZEN_CONFIG

    outcome: WireClaimDisposition
    rationale: NonEmptyStr
    contradicting_spans: Annotated[
        tuple[ProvenanceSpan, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=64),
    ] = ()


def _format_audit_prompt(
    claim: SynthesizedClaim,
    passages: Sequence[IndexedPassage],
) -> str:
    cited_uris = {s.artifact_uri for s in claim.provenance_spans}
    relevant = [p for p in passages if p.provenance.artifact_uri in cited_uris] or list(
        passages[:8]
    )
    evidence_lines = [
        f"- [{p.provenance.artifact_uri} sha256={p.provenance.artifact_sha256} "
        f"bytes={p.provenance.start_byte}..{p.provenance.end_byte}]: {p.text[:4000]}"
        for p in relevant[:12]
    ]
    cited_summary = ", ".join(
        f"{s.artifact_uri}[{s.start_byte}:{s.end_byte}]" for s in claim.provenance_spans
    )
    return "\n".join(
        [
            f"Candidate Claim ({claim.claim_id}, confidence={claim.confidence:.2f}):",
            claim.statement,
            f"Cited ProvenanceSpans: {cited_summary}",
            "",
            "Archived Source Passages:",
            *evidence_lines,
        ]
    )


@jezz_callable
async def verify_dossier_claims(
    claims: ClaimBatchSeq,
    archived_passages: PassageBatchSeq,
    *,
    synthesizer_model: IdentifierStr,
    reviewer_model: IdentifierStr,
    reviewer_runtime_model: GuardedProviderModel | None = None,
    max_audit_steps: BoundedAuditSteps = 32,
) -> tuple[FalsificationVerdict, ...]:
    """Audit ``claims`` within a bounded ``LoopBudget`` on a distinct model family (INV-009)."""
    if not are_distinct_model_families(synthesizer_model, reviewer_model):
        synth_fam = classify_model_family(synthesizer_model)
        rev_fam = classify_model_family(reviewer_model)
        msg = (
            "Falsification requires distinct model families between synthesizer "
            f"('{synthesizer_model}' -> '{synth_fam}') and reviewer "
            f"('{reviewer_model}' -> '{rev_fam}') (INV-009)."
        )
        raise ValueError(msg)

    active_model = resolve_runtime_research_model(
        reviewer_model,
        injected_model=reviewer_runtime_model,
    )
    reviewer_agent: Agent[None, ClaimAuditDecision] = Agent(
        active_model,
        output_type=ClaimAuditDecision,
        instructions=_FALSIFIER_INSTRUCTIONS,
    )

    budget = LoopBudget(max_steps=max_audit_steps)
    verdicts: list[FalsificationVerdict] = []
    idx = 0
    total = len(claims)
    while idx < total:
        budget.tick()
        claim = claims[idx]
        prompt = _format_audit_prompt(claim, archived_passages)
        async with asyncio.timeout(_AUDIT_STEP_TIMEOUT_SEC):
            run_result = await reviewer_agent.run(prompt)
        decision = run_result.output
        verdicts.append(
            FalsificationVerdict(
                claim_id=claim.claim_id,
                reviewer_model=reviewer_model,
                outcome=decision.outcome,
                rationale=decision.rationale,
                contradicting_spans=decision.contradicting_spans,
            )
        )
        idx += 1
    return tuple(verdicts)
