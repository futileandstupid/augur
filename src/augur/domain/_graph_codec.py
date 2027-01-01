"""Internal structural validators and typed payload envelopes for ``augur.domain.graph_schema``."""

import re
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Annotated, Final, Literal

from bedrock.domain import ProvenanceSpan, Sha256HexStr
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    WIRE_TUPLE_VALIDATOR,
    BoundedText,
    IdentifierStr,
    InstanceGuard,
    LoopBudget,
    NonNegativeInt,
    PositiveInt,
    ShortText,
    jezz_callable,
)
from pydantic import BaseModel, Field

type _SpanSeq = Annotated[Sequence[ProvenanceSpan], Field(min_length=1, max_length=128)]
type _PairSeq = Annotated[
    Sequence[tuple[IdentifierStr, IdentifierStr]],
    Field(max_length=8192),
]
type _IdSet = Annotated[frozenset[IdentifierStr], Field(max_length=4096)]
type _SecBoundsMap = Annotated[
    Mapping[IdentifierStr, tuple[IdentifierStr, NonNegativeInt, NonNegativeInt, PositiveInt]],
    InstanceGuard(Mapping),
]

_ISO_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    ("year", re.compile(r"^\d{4}$")),
    ("month", re.compile(r"^\d{4}-\d{2}$")),
    ("day", re.compile(r"^\d{4}-\d{2}-\d{2}$")),
    ("utc_sec", re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")),
    ("utc_ms", re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")),
)

EDGE_ENDPOINT_MATRIX: Final[Mapping[str, tuple[frozenset[str], frozenset[str]]]] = MappingProxyType(
    {
        "contains_section": (frozenset({"section"}), frozenset({"section"})),
        "contains_item": (frozenset({"section"}), frozenset({"statement", "event"})),
        "asserted_by": (
            frozenset({"statement", "event", "section"}),
            frozenset({"actor"}),
        ),
        "participant": (frozenset({"event"}), frozenset({"actor", "referent"})),
        "about_referent": (
            frozenset({"statement", "event", "fact"}),
            frozenset({"referent"}),
        ),
        "at_time": (
            frozenset({"statement", "event", "fact", "section"}),
            frozenset({"temporal"}),
        ),
        "part_of": (
            frozenset({"referent", "actor", "event"}),
            frozenset({"referent", "actor", "event"}),
        ),
        "scoped_by": (
            frozenset({"statement", "event", "fact"}),
            frozenset({"scope"}),
        ),
        "grounds": (
            frozenset({"statement", "event", "referent", "fact"}),
            frozenset({"statement", "fact"}),
        ),
        "rebuts_claim": (
            frozenset({"statement", "fact"}),
            frozenset({"statement", "fact"}),
        ),
        "undercuts_warrant": (
            frozenset({"statement", "scope", "fact"}),
            frozenset({"statement", "scope", "fact"}),
        ),
        "undermines_premise": (
            frozenset({"statement", "event", "fact"}),
            frozenset({"statement", "fact"}),
        ),
        "same_entity_as": (
            frozenset({"actor", "referent", "temporal"}),
            frozenset({"actor", "referent", "temporal"}),
        ),
        "derives_from_or_cites": (
            frozenset({"statement", "section", "referent"}),
            frozenset({"statement", "referent", "section"}),
        ),
        "supersedes": (
            frozenset({"statement", "referent", "section", "fact"}),
            frozenset({"statement", "referent", "section", "fact"}),
        ),
        "vetted_from": (
            frozenset({"fact"}),
            frozenset({"statement", "event"}),
        ),
    }
)


class SectionWirePayload(BaseModel):
    """Typed payload_json envelope for SectionNode dehydration."""

    model_config = STRICT_FROZEN_CONFIG

    depth: Annotated[int, Field(ge=0, le=16)]
    ordinal: NonNegativeInt
    artifact_class: IdentifierStr


class ActorWirePayload(BaseModel):
    """Typed payload_json envelope for ActorNode dehydration."""

    model_config = STRICT_FROZEN_CONFIG

    aliases: Annotated[tuple[ShortText, ...], WIRE_TUPLE_VALIDATOR, Field(max_length=64)] = ()
    authorial_role: Literal["author", "sponsor", "quoted_subject", "third_party"] = "third_party"


class ReferentWirePayload(BaseModel):
    """Typed payload_json envelope for ReferentNode dehydration."""

    model_config = STRICT_FROZEN_CONFIG

    aliases: Annotated[tuple[ShortText, ...], WIRE_TUPLE_VALIDATOR, Field(max_length=64)] = ()
    quantity_value: ShortText | None = None
    quantity_unit: ShortText | None = None


class TemporalWirePayload(BaseModel):
    """Typed payload_json envelope for TemporalNode dehydration."""

    model_config = STRICT_FROZEN_CONFIG

    iso_start: ShortText | None = None
    iso_end: ShortText | None = None
    granularity: Literal["second", "day", "month", "year", "epoch_only"] = "year"


class EventWirePayload(BaseModel):
    """Typed payload_json envelope for EventNode dehydration."""

    model_config = STRICT_FROZEN_CONFIG

    polarity: Literal["occurred", "did_not_occur", "attempted"] = "occurred"


class StatementWirePayload(BaseModel):
    """Typed payload_json envelope for StatementNode dehydration."""

    model_config = STRICT_FROZEN_CONFIG

    polarity: Literal["affirmative", "negative"] = "affirmative"
    evidential_basis: Literal[
        "direct_trace",
        "deductive",
        "first_party",
        "reportative_citation",
        "unattributed",
    ] = "first_party"
    modality_bps: Annotated[int, Field(ge=0, le=10000)] = 10000
    verbatim_quote: ShortText | None = None


class FactWirePayload(BaseModel):
    """Typed payload_json envelope for FactNode dehydration."""

    model_config = STRICT_FROZEN_CONFIG

    independent_root_witness_count: NonNegativeInt
    supporting_artifact_count: NonNegativeInt
    vetting_rationale: ShortText


class EmptyWirePayload(BaseModel):
    """Typed empty payload_json envelope for ScopeNode and GraphEdge dehydration."""

    model_config = STRICT_FROZEN_CONFIG


@jezz_callable
def validate_empty_wire_payload(payload_json: BoundedText) -> EmptyWirePayload:
    """Validate an empty JSON object wire payload without untyped json.loads."""
    return EmptyWirePayload.model_validate_json(payload_json)


@jezz_callable
def normalize_unique_tokens(
    tokens: Annotated[tuple[ShortText, ...], Field(max_length=128)],
    field_label: IdentifierStr,
) -> tuple[ShortText, ...]:
    """Strip whitespace and enforce non-blank unique entries matching bedrock external_keys."""
    cleaned_list: list[str] = []
    seen: set[str] = set()
    for raw in tokens:
        cleaned = raw.strip()
        if not cleaned:
            msg = f"{field_label} entries must be non-blank."
            raise ValueError(msg)
        if cleaned in seen:
            msg = f"{field_label} contains duplicate entry '{cleaned}'."
            raise ValueError(msg)
        seen.add(cleaned)
        cleaned_list.append(cleaned)
    return tuple(cleaned_list)


@jezz_callable
def validate_doc_provenance_spans(
    node_id: IdentifierStr,
    doc_sha256: Sha256HexStr | None,
    spans: _SpanSeq,
) -> None:
    """Enforce non-empty byte spans and per-document SHA-256 alignment."""
    for span in spans:
        if span.end_byte <= span.start_byte:
            msg = (
                f"GraphNode '{node_id}' requires non-empty ProvenanceSpan "
                f"(got [{span.start_byte}, {span.end_byte}))."
            )
            raise ValueError(msg)
        if doc_sha256 is not None and span.artifact_sha256 != doc_sha256:
            msg = (
                f"GraphNode '{node_id}' span artifact_sha256 ('{span.artifact_sha256}') "
                f"mismatches doc_sha256 ('{doc_sha256}')."
            )
            raise ValueError(msg)


def _classify_iso_format(token: str) -> str | None:
    for fmt_name, pattern in _ISO_PATTERNS:
        if pattern.match(token) is not None:
            return fmt_name
    return None


@jezz_callable
def validate_temporal_iso_bounds(
    iso_start: ShortText | None,
    iso_end: ShortText | None,
) -> None:
    """Enforce iso_start <= iso_end whenever both are equal-format ISO tokens."""
    if iso_start is None or iso_end is None:
        return
    start_fmt = _classify_iso_format(iso_start)
    end_fmt = _classify_iso_format(iso_end)
    if start_fmt is not None and start_fmt == end_fmt and iso_start > iso_end:
        msg = (
            f"TemporalNode requires iso_start <= iso_end for equal-format ISO bounds "
            f"(got '{iso_start}' > '{iso_end}')."
        )
        raise ValueError(msg)


@jezz_callable
def check_edge_kind_endpoints(
    edge_kind: IdentifierStr,
    source_kind: IdentifierStr,
    target_kind: IdentifierStr,
) -> None:
    """Validate that (source_kind, target_kind) satisfies the 16-edge domain/range matrix."""
    allowed = EDGE_ENDPOINT_MATRIX.get(edge_kind)
    if allowed is None:
        msg = f"Unrecognized EdgeKind '{edge_kind}'."
        raise ValueError(msg)
    allowed_src, allowed_dst = allowed
    if source_kind not in allowed_src or target_kind not in allowed_dst:
        msg = f"EdgeKind '{edge_kind}' prohibits endpoint kinds '{source_kind}' -> '{target_kind}'."
        raise ValueError(msg)
    if edge_kind == "same_entity_as" and source_kind != target_kind:
        msg = (
            f"EdgeKind 'same_entity_as' requires matching kinds "
            f"(got '{source_kind}' vs '{target_kind}')."
        )
        raise ValueError(msg)


@jezz_callable
def span_outer_bounds(spans: _SpanSeq) -> tuple[NonNegativeInt, PositiveInt]:
    """Return ``(min_start_byte, max_end_byte)`` across ``spans``."""
    return min(s.start_byte for s in spans), max(s.end_byte for s in spans)


@jezz_callable
def verify_section_tree_and_reachability(
    section_bounds: _SecBoundsMap,
    contains_section_edges: _PairSeq,
    contains_item_edges: _PairSeq,
    scoped_by_edges: _PairSeq,
    item_ids: _IdSet,
    scope_ids: _IdSet,
) -> None:
    """Enforce single-rooted CONTAINS_SECTION tree, item reachability, and non-orphan scopes."""
    roots = [
        sid
        for sid, (sub, depth, _, _) in section_bounds.items()
        if sub == "document_root" and depth == 0
    ]
    if len(roots) != 1:
        msg = f"CompiledDocumentGraph requires 1 document_root section (found {len(roots)})."
        raise ValueError(msg)
    root_id = roots[0]
    children_by_sec = _validate_section_parent_links(
        root_id,
        section_bounds,
        contains_section_edges,
    )
    reachable_secs = _walk_acyclic_section_tree(root_id, len(section_bounds), children_by_sec)
    if len(reachable_secs) != len(section_bounds):
        msg = "All SectionNodes must be reachable from document_root without cycles."
        raise ValueError(msg)
    _verify_items_and_scopes(
        reachable_secs,
        contains_item_edges,
        scoped_by_edges,
        item_ids,
        scope_ids,
    )


def _validate_section_parent_links(
    root_id: str,
    section_bounds: _SecBoundsMap,
    contains_section_edges: _PairSeq,
) -> dict[str, list[str]]:
    parent_of: dict[str, str] = {}
    children_by_sec: dict[str, list[str]] = {sid: [] for sid in section_bounds}
    for parent_id, child_id in contains_section_edges:
        if child_id == root_id or child_id in parent_of:
            msg = f"CONTAINS_SECTION violates single-parent tree invariant at '{child_id}'."
            raise ValueError(msg)
        _, _, p_start, p_end = section_bounds[parent_id]
        _, _, c_start, c_end = section_bounds[child_id]
        if not (p_start <= c_start < c_end <= p_end):
            msg = (
                f"Child section '{child_id}' byte range [{c_start}, {c_end}) escapes parent "
                f"'{parent_id}' [{p_start}, {p_end}) (INV-GRAPH-002)."
            )
            raise ValueError(msg)
        parent_of[child_id] = parent_id
        children_by_sec[parent_id].append(child_id)
    return children_by_sec


def _walk_acyclic_section_tree(
    root_id: str,
    total_sections: int,
    children_by_sec: Mapping[str, Sequence[str]],
) -> set[str]:
    visited: set[str] = set()
    queue: list[str] = [root_id]
    budget = LoopBudget(max_steps=(total_sections * 2) + 8)
    while queue:
        budget.tick()
        cur = queue.pop()
        if cur in visited:
            msg = f"Cycle detected in CONTAINS_SECTION at '{cur}'."
            raise ValueError(msg)
        visited.add(cur)
        queue.extend(children_by_sec.get(cur, ()))
    return visited


def _verify_items_and_scopes(
    reachable_secs: set[str],
    contains_item_edges: _PairSeq,
    scoped_by_edges: _PairSeq,
    item_ids: frozenset[str],
    scope_ids: frozenset[str],
) -> None:
    reachable_items = {
        dst for src, dst in contains_item_edges if src in reachable_secs and dst in item_ids
    }
    missing_items = item_ids - reachable_items
    if missing_items:
        msg = (
            f"100% of StatementNode and EventNode vertices must be reachable from "
            f"document_root; unreachable={sorted(missing_items)[:4]} (INV-GRAPH-002)."
        )
        raise ValueError(msg)
    attached_scopes = {
        dst for src, dst in scoped_by_edges if src in reachable_items and dst in scope_ids
    }
    orphan_scopes = scope_ids - attached_scopes
    if orphan_scopes:
        msg = f"CompiledDocumentGraph prohibits orphan ScopeNodes: {sorted(orphan_scopes)[:4]}."
        raise ValueError(msg)
