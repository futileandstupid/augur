"""Zero-I/O upstream attribution seam schemas and deductive Z3 citation projection kernels."""

from enum import StrEnum
from typing import Annotated, Final

import icontract
from bedrock.domain import Sha256HexStr
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    WIRE_TUPLE_VALIDATOR,
    BoundedInt,
    IdentifierStr,
    ShortText,
    jezz_callable,
)
from pydantic import BaseModel, BeforeValidator, Field

type HttpUrlStr = Annotated[
    str,
    Field(min_length=8, max_length=2048, pattern=r"^https?://[^\s]+$"),
]
type BoundedPublicationYear = Annotated[int, Field(ge=1000, le=2100)]
type BoundedCitationHopDepth = Annotated[int, Field(ge=0, le=1)]
type ClaimDispositionRank = Annotated[int, Field(ge=0, le=2)]

MIN_CITATION_HOP_DEPTH: Final[int] = 0
MAX_CITATION_HOP_DEPTH: Final[int] = 1


class AttributionKind(StrEnum):
    """Distinguishes first-party primary observations from nested third-party attributions."""

    PRIMARY = "primary"
    SECONDARY_HEARSAY = "secondary_hearsay"


class UpstreamCitationStatus(StrEnum):
    """Verification status of an external bibliographic or upstream primary-source reference."""

    VERIFIED_PRIMARY_TEXT = "verified_primary_text"
    VERIFIED_ABSTRACT_ONLY = "verified_abstract_only"
    VERIFIED_METADATA_ONLY = "verified_metadata_only"
    UNVERIFIED_HEARSAY = "unverified_hearsay"
    PHANTOM_OR_MISQUOTED = "phantom_or_misquoted"


def _coerce_attribution_kind(raw: object) -> object:
    if isinstance(raw, AttributionKind):
        return raw
    if isinstance(raw, str):
        return AttributionKind(raw)
    return raw


def _coerce_upstream_citation_status(raw: object) -> object:
    if isinstance(raw, UpstreamCitationStatus):
        return raw
    if isinstance(raw, str):
        return UpstreamCitationStatus(raw)
    return raw


type WireAttributionKind = Annotated[
    AttributionKind,
    BeforeValidator(_coerce_attribution_kind),
]
type WireUpstreamCitationStatus = Annotated[
    UpstreamCitationStatus,
    BeforeValidator(_coerce_upstream_citation_status),
]


class ExternalCitationRef(BaseModel):
    """Structured upstream bibliographic reference attached to a ``SynthesizedClaim``."""

    model_config = STRICT_FROZEN_CONFIG

    ref_id: IdentifierStr
    raw_citation_text: ShortText
    doi: ShortText | None = None
    arxiv_id: ShortText | None = None
    url: HttpUrlStr | None = None
    attributed_authors: Annotated[
        tuple[ShortText, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=64),
    ] = ()
    published_year: BoundedPublicationYear | None = None
    venue: ShortText | None = None
    status: WireUpstreamCitationStatus = UpstreamCitationStatus.UNVERIFIED_HEARSAY
    resolved_artifact_uri: ShortText | None = None
    resolved_artifact_sha256: Sha256HexStr | None = None


class ArchivedSourceMetadata(BaseModel):
    """Verified source URL and canonical identifier closure for an archived bedrock artifact."""

    model_config = STRICT_FROZEN_CONFIG

    artifact_uri: ShortText
    artifact_sha256: Sha256HexStr
    source_url: HttpUrlStr
    canonical_identifiers: Annotated[
        tuple[ShortText, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=512),
    ] = ()


@jezz_callable
@icontract.require(lambda raw_depth: -1_000_000_000_000_000 <= raw_depth <= 1_000_000_000_000_000)
@icontract.ensure(
    lambda raw_depth, result: (
        0 <= result <= 1
        and (
            (raw_depth < 0 and result == 0)
            or (raw_depth > 1 and result == 1)
            or (0 <= raw_depth <= 1 and result == raw_depth)
        )
    )
)
def clamp_citation_hop_depth(raw_depth: BoundedInt) -> BoundedCitationHopDepth:
    """Clamp integer upstream citation hop depth into ``[0, 1]`` (INV-CITE-004)."""
    if raw_depth < 0:
        return 0
    if raw_depth > 1:
        return 1
    return raw_depth


@jezz_callable
@icontract.require(lambda disposition_rank: 0 <= disposition_rank <= 2)
@icontract.ensure(lambda disposition_rank, result: (not result) or disposition_rank == 2)
@icontract.ensure(
    lambda is_secondary_direct_quote, has_verified_primary_or_abstract_span, result: (
        (not result) or (not is_secondary_direct_quote) or has_verified_primary_or_abstract_span
    )
)
@icontract.ensure(
    lambda disposition_rank, is_secondary_direct_quote, result: (
        result or disposition_rank != 2 or is_secondary_direct_quote
    )
)
@icontract.ensure(
    lambda disposition_rank, has_verified_primary_or_abstract_span, result: (
        result or disposition_rank != 2 or (not has_verified_primary_or_abstract_span)
    )
)
def admits_claim_for_projection(
    disposition_rank: ClaimDispositionRank,
    is_secondary_direct_quote: bool,
    has_verified_primary_or_abstract_span: bool,
) -> bool:
    """Return True iff SUPPORTED (2) and any secondary direct quote has primary/abstract span."""
    return disposition_rank == 2 and (
        not is_secondary_direct_quote or has_verified_primary_or_abstract_span
    )
