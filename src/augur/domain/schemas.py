"""Frozen Pydantic v2 domain schemas for dossiers, Monty bounds, and connector capabilities."""

import re
from collections.abc import Callable, Mapping
from enum import StrEnum
from typing import Annotated, Final, Self

import icontract
from bedrock.domain import ArtifactWriteReceipt, ProvenanceSpan
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    WIRE_TUPLE_VALIDATOR,
    BoundedText,
    FiniteFloat,
    IdentifierStr,
    InstanceGuard,
    NonEmptyStr,
    NonNegativeInt,
    ShortText,
    jezz_callable,
)
from pydantic import BaseModel, Field, model_validator

from augur.domain.bounds import (
    BoundedHttpTimeoutSec,
    BoundedMontyDurationMs,
    BoundedMontyMemoryBytes,
    BoundedMontyRecursionDepth,
    BoundedMontySuspensions,
    MutationPosture,
    MutationPostureRank,
    clamp_monty_duration_ms,
    clamp_monty_memory_bytes,
    clamp_monty_recursion_depth,
    clamp_monty_suspensions,
    posture_to_rank,
)
from augur.domain.citations import (
    ArchivedSourceMetadata,
    AttributionKind,
    ClaimDispositionRank,
    ExternalCitationRef,
    HttpUrlStr,
    UpstreamCitationStatus,
    WireAttributionKind,
    admits_claim_for_projection,
)
from augur.domain.routing import are_distinct_model_families, classify_model_family

type CapabilityToolName = Annotated[
    str,
    Field(min_length=3, max_length=128, pattern=r"^[a-z][a-z0-9_]{2,127}$"),
]
type ConfidenceScore = Annotated[FiniteFloat, Field(ge=0.0, le=1.0)]

_INLINE_QUOTE_RE: Final[re.Pattern[str]] = re.compile(r'[\u201c"]([^\u201c\u201d"]+)[\u201d"]')
_SECONDARY_ATTRIBUTION_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:according to|as cited (?:in|by)|as quoted (?:in|by)|"
    r"as reported (?:in|by)|quoted in|cited in|second-?hand)\b",
    flags=re.IGNORECASE,
)


class ClaimDisposition(StrEnum):
    """Cross-family falsification audit outcome for a single synthesized claim."""

    SUPPORTED = "supported"
    CONTESTED = "contested"
    REFUTED = "refuted"


@jezz_callable
@icontract.ensure(lambda result: 0 <= result <= 2)
def claim_disposition_to_rank(disposition: ClaimDisposition) -> ClaimDispositionRank:
    """Map a ``ClaimDisposition`` onto its ordered projection rank in ``{0, 1, 2}``."""
    if disposition == ClaimDisposition.REFUTED:
        return 0
    if disposition == ClaimDisposition.CONTESTED:
        return 1
    return 2


class MontyResourceEnvelope(BaseModel):
    """Clamped Monty sandbox execution budget enforcing ty static type-checking (INV-002)."""

    model_config = STRICT_FROZEN_CONFIG

    max_memory_bytes: BoundedMontyMemoryBytes = 67_108_864
    max_duration_ms: BoundedMontyDurationMs = 5_000
    max_recursion_depth: BoundedMontyRecursionDepth = 64
    max_suspensions: BoundedMontySuspensions = 32
    enforce_ty_typecheck: bool = True

    @model_validator(mode="after")
    def _require_ty_typecheck(self) -> Self:
        if not self.enforce_ty_typecheck:
            msg = "MontyResourceEnvelope requires enforce_ty_typecheck=True (INV-002)."
            raise ValueError(msg)
        return self

    @classmethod
    @jezz_callable
    def from_unclamped(
        cls,
        *,
        max_memory_bytes: NonNegativeInt = 67_108_864,
        max_duration_ms: NonNegativeInt = 5_000,
        max_recursion_depth: NonNegativeInt = 64,
        max_suspensions: NonNegativeInt = 32,
        enforce_ty_typecheck: bool = True,
    ) -> MontyResourceEnvelope:
        """Clamp raw resource requests into statutory Monty bounds (INV-002)."""
        return cls(
            max_memory_bytes=clamp_monty_memory_bytes(max_memory_bytes),
            max_duration_ms=clamp_monty_duration_ms(max_duration_ms),
            max_recursion_depth=clamp_monty_recursion_depth(max_recursion_depth),
            max_suspensions=clamp_monty_suspensions(max_suspensions),
            enforce_ty_typecheck=enforce_ty_typecheck,
        )


class ConnectorCapabilitySpec(BaseModel):
    """JSON-serializable Plane B capability descriptor with validated mutation posture rank."""

    model_config = STRICT_FROZEN_CONFIG

    connector_id: IdentifierStr
    name: CapabilityToolName
    description: ShortText
    posture: MutationPosture
    posture_rank: MutationPostureRank
    idempotent: bool = True

    @model_validator(mode="after")
    def _verify_posture_rank_alignment(self) -> Self:
        expected_rank = posture_to_rank(self.posture)
        if self.posture_rank != expected_rank:
            msg = (
                f"ConnectorCapabilitySpec '{self.name}' posture_rank ({self.posture_rank}) "
                f"mismatches posture '{self.posture}' (expected {expected_rank})."
            )
            raise ValueError(msg)
        return self


class BoundConnectorCapability(BaseModel):
    """Runtime binding pairing a ``ConnectorCapabilitySpec`` with its host closure."""

    model_config = STRICT_FROZEN_CONFIG

    spec: ConnectorCapabilitySpec
    handler: Annotated[Callable[..., object], InstanceGuard(Callable)]


class FalsificationVerdict(BaseModel):
    """Independent cross-family falsification review of a ``SynthesizedClaim``."""

    model_config = STRICT_FROZEN_CONFIG

    claim_id: IdentifierStr
    reviewer_model: IdentifierStr
    outcome: ClaimDisposition
    rationale: NonEmptyStr
    contradicting_spans: Annotated[
        tuple[ProvenanceSpan, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=64),
    ] = ()

    @property
    def passed(self) -> bool:
        """Return True iff the reviewer confirmed ``ClaimDisposition.SUPPORTED``."""
        return self.outcome == ClaimDisposition.SUPPORTED


class SynthesizedClaim(BaseModel):
    """Evidence-backed epistemic claim linked to >= 1 non-empty ``ProvenanceSpan`` (INV-003)."""

    model_config = STRICT_FROZEN_CONFIG

    claim_id: IdentifierStr
    statement: NonEmptyStr
    confidence: ConfidenceScore = 1.0
    provenance_spans: Annotated[
        tuple[ProvenanceSpan, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(min_length=1, max_length=128),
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

    @model_validator(mode="after")
    def _enforce_non_empty_byte_spans(self) -> Self:
        for span in self.provenance_spans:
            if span.end_byte <= span.start_byte:
                msg = (
                    f"SynthesizedClaim '{self.claim_id}' requires non-empty ProvenanceSpan "
                    f"(got [{span.start_byte}, {span.end_byte}))."
                )
                raise ValueError(msg)
        return self


def _verify_span_against_archive(
    span: ProvenanceSpan,
    by_uri: Mapping[str, ArtifactWriteReceipt],
    owner_label: str,
) -> None:
    receipt = by_uri.get(span.artifact_uri)
    if receipt is None:
        msg = f"{owner_label} references unarchived artifact '{span.artifact_uri}'."
        raise ValueError(msg)
    if span.artifact_sha256 != receipt.sha256_hex:
        msg = (
            f"{owner_label} SHA-256 mismatch for '{span.artifact_uri}': "
            f"span={span.artifact_sha256}, archive={receipt.sha256_hex}."
        )
        raise ValueError(msg)
    if span.end_byte > receipt.size_bytes:
        msg = (
            f"{owner_label} ProvenanceSpan end_byte ({span.end_byte}) "
            f"exceeds archived artifact size ({receipt.size_bytes})."
        )
        raise ValueError(msg)


def _verify_dossier_verdict_alignment(
    claims: tuple[SynthesizedClaim, ...],
    verdicts: tuple[FalsificationVerdict, ...],
    falsifier_family: str,
    by_uri: Mapping[str, ArtifactWriteReceipt],
) -> None:
    claim_ids = [c.claim_id for c in claims]
    if len(set(claim_ids)) != len(claim_ids):
        msg = "EpistemicDossier contains duplicate SynthesizedClaim claim_id entries."
        raise ValueError(msg)
    verdict_ids = [v.claim_id for v in verdicts]
    if set(claim_ids) != set(verdict_ids) or len(verdict_ids) != len(claim_ids):
        msg = "EpistemicDossier requires bijective falsification verdict coverage across claims."
        raise ValueError(msg)
    for verdict in verdicts:
        if classify_model_family(verdict.reviewer_model) != falsifier_family:
            msg = (
                f"FalsificationVerdict '{verdict.claim_id}' reviewer_model "
                f"'{verdict.reviewer_model}' mismatches dossier falsifier family "
                f"'{falsifier_family}'."
            )
            raise ValueError(msg)
        for c_span in verdict.contradicting_spans:
            _verify_span_against_archive(c_span, by_uri, f"Verdict '{verdict.claim_id}'")


class EpistemicDossier(BaseModel):
    """Sealed research dossier with SHA-256 ProvenanceSpan closure & cross-family review."""

    model_config = STRICT_FROZEN_CONFIG

    dossier_id: IdentifierStr
    query: NonEmptyStr
    synthesizer_model: IdentifierStr
    falsifier_model: IdentifierStr
    archived_artifacts: Annotated[
        tuple[ArtifactWriteReceipt, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(min_length=1, max_length=256),
    ]
    claims: Annotated[
        tuple[SynthesizedClaim, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(min_length=1, max_length=128),
    ]
    verdicts: Annotated[
        tuple[FalsificationVerdict, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(min_length=1, max_length=128),
    ]
    source_metadata: Annotated[
        tuple[ArchivedSourceMetadata, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=256),
    ] = ()

    @property
    def synthesizer_family(self) -> IdentifierStr:
        """Canonical vendor family of ``synthesizer_model``."""
        return classify_model_family(self.synthesizer_model)

    @property
    def falsifier_family(self) -> IdentifierStr:
        """Canonical vendor family of ``falsifier_model``."""
        return classify_model_family(self.falsifier_model)

    @model_validator(mode="after")
    def _enforce_closure_and_cross_family_review(self) -> Self:
        synth_fam = classify_model_family(self.synthesizer_model)
        fals_fam = classify_model_family(self.falsifier_model)
        if not are_distinct_model_families(self.synthesizer_model, self.falsifier_model):
            msg = (
                "EpistemicDossier requires distinct model families between synthesizer "
                f"('{self.synthesizer_model}' -> '{synth_fam}') and falsifier "
                f"('{self.falsifier_model}' -> '{fals_fam}') (INV-003, INV-016)."
            )
            raise ValueError(msg)
        by_uri = {art.artifact_uri: art for art in self.archived_artifacts}
        for claim in self.claims:
            for span in claim.provenance_spans:
                _verify_span_against_archive(span, by_uri, f"Claim '{claim.claim_id}'")
        _verify_source_metadata_against_archive(self.source_metadata, by_uri)
        _verify_dossier_verdict_alignment(self.claims, self.verdicts, fals_fam, by_uri)
        return self


def _verify_source_metadata_against_archive(
    source_metadata: tuple[ArchivedSourceMetadata, ...],
    by_uri: Mapping[str, ArtifactWriteReceipt],
) -> None:
    for meta in source_metadata:
        receipt = by_uri.get(meta.artifact_uri)
        if receipt is None:
            msg = f"ArchivedSourceMetadata references unarchived artifact '{meta.artifact_uri}'."
            raise ValueError(msg)
        if meta.artifact_sha256 != receipt.sha256_hex:
            msg = (
                f"ArchivedSourceMetadata SHA-256 mismatch for '{meta.artifact_uri}': "
                f"meta={meta.artifact_sha256}, archive={receipt.sha256_hex}."
            )
            raise ValueError(msg)


def _claim_is_secondary_direct_quote(claim: SynthesizedClaim) -> bool:
    has_quote = bool(claim.verbatim_quotes or _INLINE_QUOTE_RE.search(claim.statement))
    if not has_quote:
        return False
    return (
        claim.attribution_kind == AttributionKind.SECONDARY_HEARSAY
        or bool(claim.cited_external_refs)
        or _SECONDARY_ATTRIBUTION_RE.search(claim.statement) is not None
    )


def _claim_has_verified_primary_or_abstract_span(claim: SynthesizedClaim) -> bool:
    if any(
        r.status == UpstreamCitationStatus.PHANTOM_OR_MISQUOTED for r in claim.cited_external_refs
    ):
        return False
    verified_shas = {
        ref.resolved_artifact_uri: ref.resolved_artifact_sha256
        for ref in claim.cited_external_refs
        if ref.status
        in {
            UpstreamCitationStatus.VERIFIED_PRIMARY_TEXT,
            UpstreamCitationStatus.VERIFIED_ABSTRACT_ONLY,
        }
        and ref.resolved_artifact_uri is not None
        and ref.resolved_artifact_sha256 is not None
    }
    return any(
        verified_shas.get(sp.artifact_uri) == sp.artifact_sha256 for sp in claim.provenance_spans
    )


@jezz_callable
def select_projectable_claims(dossier: EpistemicDossier) -> tuple[SynthesizedClaim, ...]:
    """Filter ``dossier.claims`` to SUPPORTED claims admitted by ``admits_claim_for_projection``."""
    verdict_by_id = {v.claim_id: v for v in dossier.verdicts}
    admitted = tuple(
        claim
        for claim in dossier.claims
        if admits_claim_for_projection(
            claim_disposition_to_rank(verdict_by_id[claim.claim_id].outcome),
            _claim_is_secondary_direct_quote(claim),
            _claim_has_verified_primary_or_abstract_span(claim),
        )
    )
    if not admitted:
        msg = (
            f"Cannot project EpistemicDossier '{dossier.dossier_id}': "
            "zero ClaimDisposition.SUPPORTED claims admitted (INV-PUB-005)."
        )
        raise ValueError(msg)
    return admitted


class SearchQuery(BaseModel):
    """Bounded search request dispatched through ``SearchProviderPort``."""

    model_config = STRICT_FROZEN_CONFIG

    query_text: ShortText
    max_results: Annotated[int, Field(ge=1, le=50)] = 5
    timeout_sec: BoundedHttpTimeoutSec = 15


class SearchResultItem(BaseModel):
    """Ranked candidate URL and snippet returned by ``SearchProviderPort.search``."""

    model_config = STRICT_FROZEN_CONFIG

    url: HttpUrlStr
    title: ShortText
    snippet: BoundedText = ""


class FetchedDocument(BaseModel):
    """Normalized document body retrieved prior to ``ArtifactLakePort`` archival."""

    model_config = STRICT_FROZEN_CONFIG

    url: HttpUrlStr
    title: ShortText
    content_text: BoundedText
    media_type: ShortText = "text/plain"
