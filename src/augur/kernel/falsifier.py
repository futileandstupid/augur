"""Cross-family claim falsification lens enforcing distinct vendor families and LoopBudget."""

import asyncio
from collections.abc import Sequence
from typing import Annotated, Final, TypedDict, Unpack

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
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, with_config
from pydantic_ai import Agent

from augur.domain import (
    BoundedAgentTurnTimeoutSec,
    ClaimDisposition,
    FalsificationVerdict,
    SynthesizedClaim,
    UpstreamCitationStatus,
    admits_claim_for_projection,
    are_distinct_model_families,
    claim_disposition_to_rank,
    clamp_agent_turn_timeout_sec,
    classify_model_family,
)
from augur.kernel.providers import resolve_runtime_research_model
from augur.kernel.quotes import (
    has_verified_primary_or_abstract_claim_span,
    is_secondary_direct_quote_claim,
)

type ClaimBatchSeq = Annotated[Sequence[SynthesizedClaim], Field(min_length=1, max_length=128)]
type PassageBatchSeq = Annotated[Sequence[IndexedPassage], Field(min_length=1, max_length=1_000)]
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

_DEFAULT_AGENT_TURN_TIMEOUT_SEC: Final[int] = 120
_SPAN_CONTEXT_PAD_BYTES: Final[int] = 512
_AUDIT_OPTIONS_CONFIG: Final[ConfigDict] = ConfigDict(
    extra="forbid",
    strict=True,
    allow_inf_nan=False,
    arbitrary_types_allowed=True,
)
_FALSIFIER_INSTRUCTIONS: Final[str] = (
    "You are an independent epistemic falsification auditor. Attempt to refute the candidate "
    "claim strictly against the archived source passages and byte spans. Classify the claim as "
    "'supported', 'contested', or 'refuted' with concise evidence-backed rationale."
)


@with_config(_AUDIT_OPTIONS_CONFIG)
class FalsificationAuditOptions(TypedDict, total=False):
    """Optional runtime model, step budget, and turn deadline for ``verify_dossier_claims``."""

    reviewer_runtime_model: GuardedProviderModel | None
    max_audit_steps: BoundedAuditSteps
    agent_timeout_sec: BoundedAgentTurnTimeoutSec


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


def _rewind_utf8_offset(buf: bytes, pos: int) -> int:
    idx = min(len(buf), max(0, pos))
    for _ in range(4):
        if idx <= 0 or idx >= len(buf) or (buf[idx] & 0xC0) != 0x80:
            break
        idx -= 1
    return idx


def _advance_utf8_offset(buf: bytes, pos: int) -> int:
    idx = min(len(buf), max(0, pos))
    for _ in range(4):
        if idx >= len(buf) or (buf[idx] & 0xC0) != 0x80:
            break
        idx += 1
    return idx


def _merge_artifact_segments(
    uri_passages: Sequence[IndexedPassage],
) -> list[tuple[int, bytes, str]]:
    ordered = sorted(
        uri_passages,
        key=lambda p: (p.provenance.start_byte, p.provenance.end_byte),
    )
    merged: list[tuple[int, bytearray, str]] = []
    for passage in ordered:
        p_start = passage.provenance.start_byte
        p_raw = passage.text.encode("utf-8")
        p_sha = passage.provenance.artifact_sha256
        if not merged or p_start > merged[-1][0] + len(merged[-1][1]):
            merged.append((p_start, bytearray(p_raw), p_sha))
            continue
        cur_start, cur_buf, _ = merged[-1]
        overlap = (cur_start + len(cur_buf)) - p_start
        if len(p_raw) > overlap:
            cur_buf.extend(p_raw[overlap:])
    return [(start, bytes(buf), sha) for start, buf, sha in merged]


def _extract_span_window_lines(
    span: ProvenanceSpan,
    segments: Sequence[tuple[int, bytes, str]],
) -> list[str]:
    lines: list[str] = []
    for seg_start, seg_bytes, seg_sha in segments:
        seg_end = seg_start + len(seg_bytes)
        if seg_end <= span.start_byte or seg_start >= span.end_byte:
            continue
        win_start = max(seg_start, span.start_byte - _SPAN_CONTEXT_PAD_BYTES)
        win_end = min(seg_end, span.end_byte + _SPAN_CONTEXT_PAD_BYTES)
        local_start = _rewind_utf8_offset(seg_bytes, win_start - seg_start)
        local_end = _advance_utf8_offset(seg_bytes, win_end - seg_start)
        excerpt = seg_bytes[local_start:local_end].decode("utf-8", errors="replace")
        actual_start = seg_start + local_start
        actual_end = seg_start + local_end
        lines.append(
            f"- [{span.artifact_uri} sha256={seg_sha} "
            f"cited_bytes={span.start_byte}..{span.end_byte} "
            f"bytes={actual_start}..{actual_end}]: {excerpt}"
        )
    return lines


def _format_audit_prompt(
    claim: SynthesizedClaim,
    passages: Sequence[IndexedPassage],
) -> str:
    by_artifact: dict[tuple[str, str], list[IndexedPassage]] = {}
    for passage in passages:
        key = (passage.provenance.artifact_uri, passage.provenance.artifact_sha256)
        by_artifact.setdefault(key, []).append(passage)

    evidence_lines: list[str] = []
    for span in claim.provenance_spans:
        key_passages = by_artifact.get((span.artifact_uri, span.artifact_sha256))
        if not key_passages:
            continue
        for line in _extract_span_window_lines(span, _merge_artifact_segments(key_passages)):
            if line not in evidence_lines:
                evidence_lines.append(line)

    if not evidence_lines:
        cited_keys = {(s.artifact_uri, s.artifact_sha256) for s in claim.provenance_spans}
        fallback = [
            p
            for p in passages
            if (p.provenance.artifact_uri, p.provenance.artifact_sha256) in cited_keys
        ] or list(passages[:8])
        evidence_lines = [
            f"- [{p.provenance.artifact_uri} sha256={p.provenance.artifact_sha256} "
            f"bytes={p.provenance.start_byte}..{p.provenance.end_byte}]: {p.text[:4000]}"
            for p in fallback[:12]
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
def apply_hearsay_disposition_guard(
    claim: SynthesizedClaim,
    verdict: FalsificationVerdict,
) -> FalsificationVerdict:
    """Clamp secondary direct-quote claims lacking verified primary/abstract spans."""
    is_sec_quote = is_secondary_direct_quote_claim(claim)
    has_phantom = any(
        r.status == UpstreamCitationStatus.PHANTOM_OR_MISQUOTED for r in claim.cited_external_refs
    )
    if has_phantom and (is_sec_quote or verdict.outcome == ClaimDisposition.SUPPORTED):
        if verdict.outcome == ClaimDisposition.REFUTED:
            return verdict
        return verdict.model_copy(
            update={
                "outcome": ClaimDisposition.REFUTED,
                "rationale": (
                    f"{verdict.rationale} [Clamped to refuted: upstream citation "
                    "flagged PHANTOM_OR_MISQUOTED (INV-CITE-004).]"
                )[:8192],
            }
        )
    has_primary_span = has_verified_primary_or_abstract_claim_span(claim)
    rank = claim_disposition_to_rank(verdict.outcome)
    if verdict.outcome == ClaimDisposition.SUPPORTED and not admits_claim_for_projection(
        rank,
        is_sec_quote,
        has_primary_span,
    ):
        return verdict.model_copy(
            update={
                "outcome": ClaimDisposition.CONTESTED,
                "rationale": (
                    f"{verdict.rationale} [Clamped to contested: secondary direct quotation "
                    "lacks VERIFIED_PRIMARY_TEXT or VERIFIED_ABSTRACT_ONLY span (INV-CITE-004).]"
                )[:8192],
            }
        )
    return verdict


@jezz_callable
async def verify_dossier_claims(
    claims: ClaimBatchSeq,
    archived_passages: PassageBatchSeq,
    *,
    synthesizer_model: IdentifierStr,
    reviewer_model: IdentifierStr,
    **options: Unpack[FalsificationAuditOptions],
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

    reviewer_runtime_model = options.get("reviewer_runtime_model")
    max_audit_steps = options.get("max_audit_steps", 32)
    clamped_turn_timeout = clamp_agent_turn_timeout_sec(
        options.get("agent_timeout_sec", _DEFAULT_AGENT_TURN_TIMEOUT_SEC)
    )
    active_model = resolve_runtime_research_model(
        reviewer_model,
        injected_model=reviewer_runtime_model,
        timeout_sec=clamped_turn_timeout,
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
        async with asyncio.timeout(float(clamped_turn_timeout)):
            run_result = await reviewer_agent.run(prompt)
        decision = run_result.output
        raw_verdict = FalsificationVerdict(
            claim_id=claim.claim_id,
            reviewer_model=reviewer_model,
            outcome=decision.outcome,
            rationale=decision.rationale,
            contradicting_spans=decision.contradicting_spans,
        )
        verdicts.append(apply_hearsay_disposition_guard(claim, raw_verdict))
        idx += 1
    return tuple(verdicts)
