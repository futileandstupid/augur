"""Closed 8-node / 16-edge epistemic graph ontology, bedrock bijection, and Z3 FactSubtype."""

from enum import StrEnum
from typing import Annotated, Final, Literal, Self

import icontract
from alloy.domain import (
    UuidV5Str,
    derive_core_uuid_v5,
    encode_jcs_arbitrary,
    sha256_wire_digest,
)
from bedrock.domain import (
    GraphEdgeRecord,
    GraphVertexRecord,
    OptionalShortText,
    ProvenanceSpan,
    Sha256HexStr,
    StoredDocumentSubgraph,
)
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    WIRE_TUPLE_VALIDATOR,
    BoundedInt,
    IdentifierStr,
    NonNegativeInt,
    ShortText,
    jezz_callable,
)
from pydantic import BaseModel, BeforeValidator, Field, field_validator, model_validator

from augur.domain._graph_codec import (
    ActorWirePayload,
    EmptyWirePayload,
    EventWirePayload,
    FactWirePayload,
    ReferentWirePayload,
    SectionWirePayload,
    StatementWirePayload,
    TemporalWirePayload,
    check_edge_kind_endpoints,
    normalize_unique_tokens,
    span_outer_bounds,
    validate_doc_provenance_spans,
    validate_empty_wire_payload,
    validate_temporal_iso_bounds,
    verify_section_tree_and_reachability,
)

type FactSubtypeRank = Annotated[int, Field(ge=0, le=4)]
type OutlineVerbPhraseStr = Annotated[str, Field(min_length=3, max_length=200)]
type OutlineClauseStr = Annotated[str, Field(min_length=3, max_length=240)]
type ConstraintOutlineStr = Annotated[str, Field(min_length=3, max_length=200)]
type ModalityBpsInt = Annotated[int, Field(ge=0, le=10000)]
type SectionDepthInt = Annotated[int, Field(ge=0, le=16)]
type ProvenanceSpanTuple = Annotated[
    tuple[ProvenanceSpan, ...],
    WIRE_TUPLE_VALIDATOR,
    Field(min_length=1, max_length=128),
]
type ShortTextTuple64 = Annotated[
    tuple[ShortText, ...],
    WIRE_TUPLE_VALIDATOR,
    Field(max_length=64),
]

type SectionSubtypeLiteral = Literal[
    "document_root",
    "frontmatter",
    "abstract",
    "background",
    "methodology",
    "findings",
    "normative_spec",
    "discussion",
    "limitations",
    "bibliography",
    "appendix",
]
type ActorSubtypeLiteral = Literal[
    "person",
    "corporation",
    "nonprofit_ngo",
    "political_committee",
    "government_body",
    "research_group",
    "software_system",
    "unnamed_source",
]
type ReferentSubtypeLiteral = Literal[
    "external_work",
    "vehicle_or_machine",
    "mechanical_or_hw_component",
    "software_or_protocol",
    "dataset",
    "metric_quantity",
    "financial_sum",
    "concept",
    "location",
]
type TemporalSubtypeLiteral = Literal[
    "instant",
    "bounded_interval",
    "open_interval",
    "recurring_cadence",
    "version_or_model_epoch",
    "relative_anchor",
]
type EventSubtypeLiteral = Literal[
    "measurement",
    "financial_transfer",
    "regulatory_or_legal_filing",
    "system_fault_or_incident",
    "release_or_publication",
    "org_action",
    "communication",
]
type StatementSubtypeLiteral = Literal[
    "empirical_assertion",
    "formal_derivation",
    "normative_requirement",
    "causal_hypothesis",
    "evaluative_judgment",
    "definition",
    "direct_quote",
]
type ScopeSubtypeLiteral = Literal[
    "precondition_if",
    "exception_unless",
    "environment_or_load_bound",
    "methodological_warrant",
    "statistical_bound",
    "concession",
    "limitation",
]


class NodeKind(StrEnum):
    """Closed 8-kind vertex taxonomy across G_d and G_Sigma (INV-GRAPH-001)."""

    SECTION = "section"
    ACTOR = "actor"
    REFERENT = "referent"
    TEMPORAL = "temporal"
    EVENT = "event"
    STATEMENT = "statement"
    SCOPE = "scope"
    FACT = "fact"


class ArtifactSourceClass(StrEnum):
    """Epistemic provenance class assigned to compiled source artifacts."""

    OPERATIONAL_TRACE = "operational_trace"
    NORMATIVE_STANDARD = "normative_standard"
    PEER_REVIEWED_STUDY = "peer_reviewed_study"
    INVESTIGATIVE_REPORT = "investigative_report"
    EDITORIAL = "editorial"
    VENDOR_CLAIM = "vendor_claim"


class FactSubtype(StrEnum):
    """Ordered epistemic vetting outcome for a corpus-overlay FactNode (INV-GRAPH-004)."""

    REFUTED_OR_RETRACTED = "refuted_or_retracted"
    CONTESTED_DISPUTE = "contested_dispute"
    SINGLE_SOURCE_UNCORROBORATED = "single_source_uncorroborated"
    PRIMARY_TRACE_VERIFIED = "primary_trace_verified"
    VETTED_CONSENSUS = "vetted_consensus"


class EdgeKind(StrEnum):
    """Closed 16-kind directed edge algebra across G_d and G_Sigma (INV-GRAPH-001)."""

    CONTAINS_SECTION = "contains_section"
    CONTAINS_ITEM = "contains_item"
    ASSERTED_BY = "asserted_by"
    PARTICIPANT = "participant"
    ABOUT_REFERENT = "about_referent"
    AT_TIME = "at_time"
    PART_OF = "part_of"
    SCOPED_BY = "scoped_by"
    GROUNDS = "grounds"
    REBUTS_CLAIM = "rebuts_claim"
    UNDERCUTS_WARRANT = "undercuts_warrant"
    UNDERMINES_PREMISE = "undermines_premise"
    SAME_ENTITY_AS = "same_entity_as"
    DERIVES_FROM_OR_CITES = "derives_from_or_cites"
    SUPERSEDES = "supersedes"
    VETTED_FROM = "vetted_from"


def _coerce_artifact_source_class(raw: object) -> object:
    if isinstance(raw, ArtifactSourceClass):
        return raw
    return ArtifactSourceClass(raw) if isinstance(raw, str) else raw


def _coerce_fact_subtype(raw: object) -> object:
    if isinstance(raw, FactSubtype):
        return raw
    return FactSubtype(raw) if isinstance(raw, str) else raw


def _coerce_edge_kind(raw: object) -> object:
    if isinstance(raw, EdgeKind):
        return raw
    return EdgeKind(raw) if isinstance(raw, str) else raw


type WireArtifactSourceClass = Annotated[
    ArtifactSourceClass,
    BeforeValidator(_coerce_artifact_source_class),
]
type WireFactSubtype = Annotated[
    FactSubtype,
    BeforeValidator(_coerce_fact_subtype),
]
type WireEdgeKind = Annotated[
    EdgeKind,
    BeforeValidator(_coerce_edge_kind),
]


class SectionNode(BaseModel):
    """Diplomatic or structural document section vertex in G_d."""

    model_config = STRICT_FROZEN_CONFIG

    kind: Literal["section"] = "section"
    node_id: UuidV5Str
    doc_sha256: Sha256HexStr
    subtype: SectionSubtypeLiteral
    heading: ShortText
    depth: SectionDepthInt
    ordinal: NonNegativeInt
    artifact_class: WireArtifactSourceClass
    provenance_spans: ProvenanceSpanTuple

    @model_validator(mode="after")
    def _verify_spans(self) -> Self:
        validate_doc_provenance_spans(self.node_id, self.doc_sha256, self.provenance_spans)
        return self


class ActorNode(BaseModel):
    """Person, organization, agency, research group, or software actor vertex in G_d."""

    model_config = STRICT_FROZEN_CONFIG

    kind: Literal["actor"] = "actor"
    node_id: UuidV5Str
    doc_sha256: Sha256HexStr
    subtype: ActorSubtypeLiteral
    canonical_name: ShortText
    aliases: ShortTextTuple64 = ()
    external_ids: ShortTextTuple64 = ()
    authorial_role: Literal["author", "sponsor", "quoted_subject", "third_party"] = "third_party"
    provenance_spans: ProvenanceSpanTuple

    @field_validator("external_ids", mode="after")
    @classmethod
    def _clean_external_ids(cls, vals: tuple[str, ...]) -> tuple[str, ...]:
        return normalize_unique_tokens(vals, "ActorNode.external_ids")

    @model_validator(mode="after")
    def _verify_spans(self) -> Self:
        validate_doc_provenance_spans(self.node_id, self.doc_sha256, self.provenance_spans)
        return self


class ReferentNode(BaseModel):
    """Referenced work, machine, hardware component, protocol, dataset, or metric in G_d."""

    model_config = STRICT_FROZEN_CONFIG

    kind: Literal["referent"] = "referent"
    node_id: UuidV5Str
    doc_sha256: Sha256HexStr
    subtype: ReferentSubtypeLiteral
    canonical_name: ShortText
    aliases: ShortTextTuple64 = ()
    identifiers: ShortTextTuple64 = ()
    quantity_value: ShortText | None = None
    quantity_unit: ShortText | None = None
    provenance_spans: ProvenanceSpanTuple

    @field_validator("identifiers", mode="after")
    @classmethod
    def _clean_identifiers(cls, vals: tuple[str, ...]) -> tuple[str, ...]:
        return normalize_unique_tokens(vals, "ReferentNode.identifiers")

    @model_validator(mode="after")
    def _verify_spans(self) -> Self:
        validate_doc_provenance_spans(self.node_id, self.doc_sha256, self.provenance_spans)
        return self


class TemporalNode(BaseModel):
    """Instant, bounded interval, cadence, or version epoch vertex in G_d."""

    model_config = STRICT_FROZEN_CONFIG

    kind: Literal["temporal"] = "temporal"
    node_id: UuidV5Str
    doc_sha256: Sha256HexStr
    subtype: TemporalSubtypeLiteral
    iso_start: ShortText | None = None
    iso_end: ShortText | None = None
    granularity: Literal["second", "day", "month", "year", "epoch_only"] = "year"
    raw_token: ShortText
    provenance_spans: ProvenanceSpanTuple

    @model_validator(mode="after")
    def _verify_temporal_and_spans(self) -> Self:
        validate_doc_provenance_spans(self.node_id, self.doc_sha256, self.provenance_spans)
        validate_temporal_iso_bounds(self.iso_start, self.iso_end)
        return self


class EventNode(BaseModel):
    """Telegraphic observed measurement, transfer, filing, fault, or action vertex in G_d."""

    model_config = STRICT_FROZEN_CONFIG

    kind: Literal["event"] = "event"
    node_id: UuidV5Str
    doc_sha256: Sha256HexStr
    subtype: EventSubtypeLiteral
    outline_verb_phrase: OutlineVerbPhraseStr
    polarity: Literal["occurred", "did_not_occur", "attempted"] = "occurred"
    provenance_spans: ProvenanceSpanTuple

    @model_validator(mode="after")
    def _verify_spans(self) -> Self:
        validate_doc_provenance_spans(self.node_id, self.doc_sha256, self.provenance_spans)
        return self


class StatementNode(BaseModel):
    """Prose-stripped speech-act assertion, normative rule, or direct quote vertex in G_d."""

    model_config = STRICT_FROZEN_CONFIG

    kind: Literal["statement"] = "statement"
    node_id: UuidV5Str
    doc_sha256: Sha256HexStr
    subtype: StatementSubtypeLiteral
    outline_clause: OutlineClauseStr
    polarity: Literal["affirmative", "negative"] = "affirmative"
    evidential_basis: Literal[
        "direct_trace",
        "deductive",
        "first_party",
        "reportative_citation",
        "unattributed",
    ] = "first_party"
    modality_bps: ModalityBpsInt = 10000
    verbatim_quote: ShortText | None = None
    provenance_spans: ProvenanceSpanTuple

    @model_validator(mode="after")
    def _verify_spans(self) -> Self:
        validate_doc_provenance_spans(self.node_id, self.doc_sha256, self.provenance_spans)
        return self


class ScopeNode(BaseModel):
    """Toulmin precondition, exception, operational bound, warrant, or limitation in G_d."""

    model_config = STRICT_FROZEN_CONFIG

    kind: Literal["scope"] = "scope"
    node_id: UuidV5Str
    doc_sha256: Sha256HexStr
    subtype: ScopeSubtypeLiteral
    constraint_outline: ConstraintOutlineStr
    provenance_spans: ProvenanceSpanTuple

    @model_validator(mode="after")
    def _verify_spans(self) -> Self:
        validate_doc_provenance_spans(self.node_id, self.doc_sha256, self.provenance_spans)
        return self


class FactNode(BaseModel):
    """Cross-document vetted epistemic fact vertex exclusively residing in G_Sigma."""

    model_config = STRICT_FROZEN_CONFIG

    kind: Literal["fact"] = "fact"
    node_id: UuidV5Str
    doc_sha256: None = None
    subtype: WireFactSubtype
    canonical_outline: OutlineClauseStr
    independent_root_witness_count: NonNegativeInt
    supporting_artifact_count: NonNegativeInt
    vetting_rationale: ShortText
    provenance_spans: ProvenanceSpanTuple

    @model_validator(mode="after")
    def _verify_spans(self) -> Self:
        validate_doc_provenance_spans(self.node_id, None, self.provenance_spans)
        return self


type GraphNode = Annotated[
    SectionNode
    | ActorNode
    | ReferentNode
    | TemporalNode
    | EventNode
    | StatementNode
    | ScopeNode
    | FactNode,
    Field(discriminator="kind"),
]


class GraphEdge(BaseModel):
    """Directed typed edge belonging to the closed 16-edge epistemic algebra."""

    model_config = STRICT_FROZEN_CONFIG

    edge_id: UuidV5Str
    source_id: UuidV5Str
    target_id: UuidV5Str
    edge_kind: WireEdgeKind
    edge_role: OptionalShortText = ""
    doc_sha256: Sha256HexStr | None = None

    @model_validator(mode="after")
    def _reject_self_loops(self) -> Self:
        if self.source_id == self.target_id:
            msg = f"GraphEdge '{self.edge_id}' ({self.edge_kind}) prohibits self-loop endpoints."
            raise ValueError(msg)
        return self


class CompiledDocumentGraph(BaseModel):
    """Validated per-document subgraph G_d enforcing tree, item, and scope closure."""

    model_config = STRICT_FROZEN_CONFIG

    graph_namespace: IdentifierStr
    doc_sha256: Sha256HexStr
    nodes: Annotated[
        tuple[GraphNode, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(min_length=1, max_length=4096),
    ]
    edges: Annotated[
        tuple[GraphEdge, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=8192),
    ] = ()

    @model_validator(mode="after")
    def _enforce_document_graph_invariants(self) -> Self:
        by_id = _index_and_verify_doc_nodes(self.nodes, self.doc_sha256)
        sec_edges, item_edges, scope_edges = _verify_doc_edges(self.edges, by_id, self.doc_sha256)
        sec_bounds = {
            n.node_id: (n.subtype, n.depth, *span_outer_bounds(n.provenance_spans))
            for n in self.nodes
            if isinstance(n, SectionNode)
        }
        item_ids = frozenset(
            n.node_id for n in self.nodes if isinstance(n, StatementNode | EventNode)
        )
        scope_ids = frozenset(n.node_id for n in self.nodes if isinstance(n, ScopeNode))
        verify_section_tree_and_reachability(
            sec_bounds,
            sec_edges,
            item_edges,
            scope_edges,
            item_ids,
            scope_ids,
        )
        return self


def _index_and_verify_doc_nodes(
    nodes: tuple[GraphNode, ...],
    doc_sha256: str,
) -> dict[str, GraphNode]:
    by_id: dict[str, GraphNode] = {}
    for node in nodes:
        if isinstance(node, FactNode) or node.doc_sha256 != doc_sha256:
            msg = (
                "CompiledDocumentGraph G_d prohibits FactNode or foreign doc_sha256 on "
                f"'{node.node_id}'."
            )
            raise ValueError(msg)
        if node.node_id in by_id:
            msg = f"CompiledDocumentGraph contains duplicate node_id '{node.node_id}'."
            raise ValueError(msg)
        by_id[node.node_id] = node
    return by_id


def _verify_doc_edges(
    edges: tuple[GraphEdge, ...],
    by_id: dict[str, GraphNode],
    doc_sha256: str,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]]:
    seen_eids: set[str] = set()
    sec_edges: list[tuple[str, str]] = []
    item_edges: list[tuple[str, str]] = []
    scope_edges: list[tuple[str, str]] = []
    for edge in edges:
        if edge.edge_id in seen_eids:
            msg = f"CompiledDocumentGraph contains duplicate edge_id '{edge.edge_id}'."
            raise ValueError(msg)
        seen_eids.add(edge.edge_id)
        if edge.doc_sha256 != doc_sha256:
            msg = f"Intra-document GraphEdge '{edge.edge_id}' mismatches doc_sha256."
            raise ValueError(msg)
        src_node = by_id.get(edge.source_id)
        dst_node = by_id.get(edge.target_id)
        if src_node is None or dst_node is None:
            msg = f"GraphEdge '{edge.edge_id}' references unknown endpoint inside G_d."
            raise ValueError(msg)
        check_edge_kind_endpoints(str(edge.edge_kind), src_node.kind, dst_node.kind)
        match edge.edge_kind:
            case EdgeKind.CONTAINS_SECTION:
                sec_edges.append((edge.source_id, edge.target_id))
            case EdgeKind.CONTAINS_ITEM:
                item_edges.append((edge.source_id, edge.target_id))
            case EdgeKind.SCOPED_BY:
                scope_edges.append((edge.source_id, edge.target_id))
            case _:
                pass
    return sec_edges, item_edges, scope_edges


@jezz_callable
def validate_edge_endpoints(
    edge_kind: WireEdgeKind,
    source_kind: IdentifierStr,
    target_kind: IdentifierStr,
) -> None:
    """Validate that ``(source_kind, target_kind)`` is permitted for ``edge_kind``."""
    check_edge_kind_endpoints(str(edge_kind), source_kind, target_kind)


@jezz_callable
def derive_graph_node_id(
    *,
    kind: IdentifierStr,
    subtype: ShortText,
    canonical_key: ShortText,
    doc_sha256: Sha256HexStr | None = None,
) -> UuidV5Str:
    """Derive deterministic UUIDv5 vertex ID via Alloy JCS + SHA-256 wire digest."""
    jcs = encode_jcs_arbitrary(
        {
            "doc_sha256": doc_sha256,
            "kind": str(kind),
            "subtype": subtype,
            "key": canonical_key,
        }
    )
    return derive_core_uuid_v5("augur_graph_node", str(kind), sha256_wire_digest(jcs))


@jezz_callable
def derive_graph_edge_id(
    *,
    source_id: UuidV5Str,
    target_id: UuidV5Str,
    edge_kind: WireEdgeKind,
    edge_role: OptionalShortText = "",
    doc_sha256: Sha256HexStr | None = None,
) -> UuidV5Str:
    """Derive deterministic UUIDv5 edge ID via Alloy JCS + SHA-256 wire digest."""
    jcs = encode_jcs_arbitrary(
        {
            "doc_sha256": doc_sha256,
            "source_id": source_id,
            "target_id": target_id,
            "edge_kind": str(edge_kind),
            "edge_role": edge_role,
        }
    )
    return derive_core_uuid_v5("augur_graph_edge", str(edge_kind), sha256_wire_digest(jcs))


def _extract_node_label_keys_and_payload(
    node: GraphNode,
) -> tuple[str, tuple[str, ...], BaseModel]:
    if isinstance(node, SectionNode):
        p_sec = SectionWirePayload(
            depth=node.depth,
            ordinal=node.ordinal,
            artifact_class=str(node.artifact_class),
        )
        return node.heading, (), p_sec
    if isinstance(node, ActorNode):
        p_act = ActorWirePayload(aliases=node.aliases, authorial_role=node.authorial_role)
        return node.canonical_name, node.external_ids, p_act
    if isinstance(node, ReferentNode):
        p_ref = ReferentWirePayload(
            aliases=node.aliases,
            quantity_value=node.quantity_value,
            quantity_unit=node.quantity_unit,
        )
        return node.canonical_name, node.identifiers, p_ref
    if isinstance(node, TemporalNode):
        p_tmp = TemporalWirePayload(
            iso_start=node.iso_start,
            iso_end=node.iso_end,
            granularity=node.granularity,
        )
        return node.raw_token, (), p_tmp
    if isinstance(node, EventNode):
        return node.outline_verb_phrase, (), EventWirePayload(polarity=node.polarity)
    if isinstance(node, StatementNode):
        p_stm = StatementWirePayload(
            polarity=node.polarity,
            evidential_basis=node.evidential_basis,
            modality_bps=node.modality_bps,
            verbatim_quote=node.verbatim_quote,
        )
        return node.outline_clause, (), p_stm
    if isinstance(node, ScopeNode):
        return node.constraint_outline, (), EmptyWirePayload()
    p_fct = FactWirePayload(
        independent_root_witness_count=node.independent_root_witness_count,
        supporting_artifact_count=node.supporting_artifact_count,
        vetting_rationale=node.vetting_rationale,
    )
    return node.canonical_outline, (), p_fct


def _require_doc_sha(record: GraphVertexRecord) -> str:
    if record.doc_sha256 is None:
        msg = f"Per-document GraphNode '{record.node_id}' ({record.node_kind}) requires doc_sha256."
        raise ValueError(msg)
    return record.doc_sha256


def _hydrate_doc_scoped_node(record: GraphVertexRecord, doc_sha: str) -> GraphNode:
    match record.node_kind:
        case "section":
            p_sec = SectionWirePayload.model_validate_json(record.payload_json)
            return SectionNode.model_validate(
                {
                    "node_id": record.node_id,
                    "doc_sha256": doc_sha,
                    "subtype": record.node_subtype,
                    "heading": record.canonical_label,
                    "depth": p_sec.depth,
                    "ordinal": p_sec.ordinal,
                    "artifact_class": p_sec.artifact_class,
                    "provenance_spans": record.provenance_spans,
                }
            )
        case "actor":
            p_act = ActorWirePayload.model_validate_json(record.payload_json)
            return ActorNode.model_validate(
                {
                    "node_id": record.node_id,
                    "doc_sha256": doc_sha,
                    "subtype": record.node_subtype,
                    "canonical_name": record.canonical_label,
                    "aliases": p_act.aliases,
                    "external_ids": record.external_keys,
                    "authorial_role": p_act.authorial_role,
                    "provenance_spans": record.provenance_spans,
                }
            )
        case "referent":
            p_ref = ReferentWirePayload.model_validate_json(record.payload_json)
            return ReferentNode.model_validate(
                {
                    "node_id": record.node_id,
                    "doc_sha256": doc_sha,
                    "subtype": record.node_subtype,
                    "canonical_name": record.canonical_label,
                    "aliases": p_ref.aliases,
                    "identifiers": record.external_keys,
                    "quantity_value": p_ref.quantity_value,
                    "quantity_unit": p_ref.quantity_unit,
                    "provenance_spans": record.provenance_spans,
                }
            )
        case "temporal":
            p_tmp = TemporalWirePayload.model_validate_json(record.payload_json)
            return TemporalNode.model_validate(
                {
                    "node_id": record.node_id,
                    "doc_sha256": doc_sha,
                    "subtype": record.node_subtype,
                    "iso_start": p_tmp.iso_start,
                    "iso_end": p_tmp.iso_end,
                    "granularity": p_tmp.granularity,
                    "raw_token": record.canonical_label,
                    "provenance_spans": record.provenance_spans,
                }
            )
        case _:
            return _hydrate_claim_or_scope_node(record, doc_sha)


def _hydrate_claim_or_scope_node(record: GraphVertexRecord, doc_sha: str) -> GraphNode:
    match record.node_kind:
        case "event":
            p_evt = EventWirePayload.model_validate_json(record.payload_json)
            return EventNode.model_validate(
                {
                    "node_id": record.node_id,
                    "doc_sha256": doc_sha,
                    "subtype": record.node_subtype,
                    "outline_verb_phrase": record.canonical_label,
                    "polarity": p_evt.polarity,
                    "provenance_spans": record.provenance_spans,
                }
            )
        case "statement":
            p_stm = StatementWirePayload.model_validate_json(record.payload_json)
            return StatementNode.model_validate(
                {
                    "node_id": record.node_id,
                    "doc_sha256": doc_sha,
                    "subtype": record.node_subtype,
                    "outline_clause": record.canonical_label,
                    "polarity": p_stm.polarity,
                    "evidential_basis": p_stm.evidential_basis,
                    "modality_bps": p_stm.modality_bps,
                    "verbatim_quote": p_stm.verbatim_quote,
                    "provenance_spans": record.provenance_spans,
                }
            )
        case "scope":
            _ = validate_empty_wire_payload(record.payload_json)
            return ScopeNode.model_validate(
                {
                    "node_id": record.node_id,
                    "doc_sha256": doc_sha,
                    "subtype": record.node_subtype,
                    "constraint_outline": record.canonical_label,
                    "provenance_spans": record.provenance_spans,
                }
            )
        case _:
            msg = f"Unsupported GraphVertexRecord node_kind '{record.node_kind}'."
            raise ValueError(msg)


@jezz_callable
def dehydrate_graph_node(
    node: GraphNode,
    graph_namespace: IdentifierStr,
) -> GraphVertexRecord:
    """Project a typed ``GraphNode`` losslessly into a ``bedrock.domain.GraphVertexRecord``."""
    label, ext_keys, extra_model = _extract_node_label_keys_and_payload(node)
    return GraphVertexRecord(
        node_id=node.node_id,
        graph_namespace=graph_namespace,
        doc_sha256=node.doc_sha256,
        node_kind=node.kind,
        node_subtype=str(node.subtype),
        canonical_label=label,
        external_keys=ext_keys,
        provenance_spans=node.provenance_spans,
        payload_json=encode_jcs_arbitrary(extra_model.model_dump(mode="json")),
    )


@jezz_callable
def hydrate_graph_node(record: GraphVertexRecord) -> GraphNode:
    """Reconstruct a validated ``GraphNode`` losslessly from a ``GraphVertexRecord``."""
    if record.node_kind == "fact":
        if record.doc_sha256 is not None:
            msg = f"FactNode '{record.node_id}' requires doc_sha256=None."
            raise ValueError(msg)
        p_fct = FactWirePayload.model_validate_json(record.payload_json)
        return FactNode(
            node_id=record.node_id,
            subtype=FactSubtype(record.node_subtype),
            canonical_outline=record.canonical_label,
            independent_root_witness_count=p_fct.independent_root_witness_count,
            supporting_artifact_count=p_fct.supporting_artifact_count,
            vetting_rationale=p_fct.vetting_rationale,
            provenance_spans=record.provenance_spans,
        )
    return _hydrate_doc_scoped_node(record, _require_doc_sha(record))


@jezz_callable
def dehydrate_graph_edge(
    edge: GraphEdge,
    graph_namespace: IdentifierStr,
) -> GraphEdgeRecord:
    """Project a typed ``GraphEdge`` losslessly into a ``bedrock.domain.GraphEdgeRecord``."""
    return GraphEdgeRecord(
        edge_id=edge.edge_id,
        graph_namespace=graph_namespace,
        source_id=edge.source_id,
        target_id=edge.target_id,
        edge_kind=str(edge.edge_kind),
        edge_role=edge.edge_role,
        doc_sha256=edge.doc_sha256,
        payload_json="{}",
    )


@jezz_callable
def hydrate_graph_edge(record: GraphEdgeRecord) -> GraphEdge:
    """Reconstruct a validated ``GraphEdge`` losslessly from a ``GraphEdgeRecord``."""
    _ = validate_empty_wire_payload(record.payload_json)
    return GraphEdge(
        edge_id=record.edge_id,
        source_id=record.source_id,
        target_id=record.target_id,
        edge_kind=EdgeKind(record.edge_kind),
        edge_role=record.edge_role,
        doc_sha256=record.doc_sha256,
    )


@jezz_callable
def dehydrate_document_graph(graph: CompiledDocumentGraph) -> StoredDocumentSubgraph:
    """Project ``CompiledDocumentGraph`` into a content-addressed ``StoredDocumentSubgraph``."""
    return StoredDocumentSubgraph(
        graph_namespace=graph.graph_namespace,
        doc_sha256=graph.doc_sha256,
        vertices=tuple(dehydrate_graph_node(n, graph.graph_namespace) for n in graph.nodes),
        edges=tuple(dehydrate_graph_edge(e, graph.graph_namespace) for e in graph.edges),
    )


@jezz_callable
def hydrate_document_graph(stored: StoredDocumentSubgraph) -> CompiledDocumentGraph:
    """Reconstruct and validate ``CompiledDocumentGraph`` from ``StoredDocumentSubgraph``."""
    return CompiledDocumentGraph(
        graph_namespace=stored.graph_namespace,
        doc_sha256=stored.doc_sha256,
        nodes=tuple(hydrate_graph_node(v) for v in stored.vertices),
        edges=tuple(hydrate_graph_edge(e) for e in stored.edges),
    )


@jezz_callable
@icontract.require(
    lambda root_witness_count: -1_000_000_000_000_000 <= root_witness_count <= 1_000_000_000_000_000
)
@icontract.ensure(lambda result: 0 <= result <= 4)
@icontract.ensure(lambda all_sources_retracted, result: (not all_sources_retracted) or result == 0)
@icontract.ensure(
    lambda all_sources_retracted, has_undefeated_rebuttal_or_undercut, result: (
        all_sources_retracted or (not has_undefeated_rebuttal_or_undercut) or result == 1
    )
)
@icontract.ensure(
    lambda root_witness_count, has_undefeated_rebuttal_or_undercut, all_sources_retracted, result: (
        (result != 4)
        or (
            (not all_sources_retracted)
            and (not has_undefeated_rebuttal_or_undercut)
            and root_witness_count >= 2
        )
    )
)
@icontract.ensure(
    lambda root_witness_count, has_undefeated_rebuttal_or_undercut, all_sources_retracted, result: (
        all_sources_retracted
        or has_undefeated_rebuttal_or_undercut
        or root_witness_count < 2
        or result == 4
    )
)
@icontract.ensure(
    lambda root_witness_count, has_primary_operational_trace, result: (
        (result != 3) or (root_witness_count == 1 and has_primary_operational_trace)
    )
)
@icontract.ensure(
    lambda root_witness_count, has_primary_operational_trace, result: (
        (result != 2) or (root_witness_count == 1 and (not has_primary_operational_trace))
    )
)
@icontract.ensure(
    lambda all_sources_retracted, has_undefeated_rebuttal_or_undercut, result: (
        (result != 2 and result != 3)
        or ((not all_sources_retracted) and (not has_undefeated_rebuttal_or_undercut))
    )
)
def classify_fact_subtype_rank(
    root_witness_count: BoundedInt,
    has_undefeated_rebuttal_or_undercut: bool,
    has_primary_operational_trace: bool,
    all_sources_retracted: bool,
) -> FactSubtypeRank:
    """Deductively classify G_Sigma FactNode vetting rank in ``0..4`` (INV-GRAPH-004)."""
    if all_sources_retracted:
        return 0
    if has_undefeated_rebuttal_or_undercut:
        return 1
    if root_witness_count >= 2:
        return 4
    if has_primary_operational_trace and root_witness_count >= 1:
        return 3
    if root_witness_count == 1:
        return 2
    return 0


_RANK_TO_FACT_SUBTYPE: Final[tuple[FactSubtype, ...]] = (
    FactSubtype.REFUTED_OR_RETRACTED,
    FactSubtype.CONTESTED_DISPUTE,
    FactSubtype.SINGLE_SOURCE_UNCORROBORATED,
    FactSubtype.PRIMARY_TRACE_VERIFIED,
    FactSubtype.VETTED_CONSENSUS,
)


@jezz_callable
@icontract.require(lambda rank: 0 <= rank <= 4)
def fact_subtype_from_rank(rank: FactSubtypeRank) -> FactSubtype:
    """Map an integer ``FactSubtypeRank`` in ``0..4`` bijectively onto ``FactSubtype``."""
    return _RANK_TO_FACT_SUBTYPE[rank]


@jezz_callable
@icontract.ensure(lambda result: 0 <= result <= 4)
def fact_subtype_to_rank(subtype: WireFactSubtype) -> FactSubtypeRank:
    """Map a ``FactSubtype`` bijectively onto its integer ``FactSubtypeRank`` in ``0..4``."""
    if subtype == FactSubtype.REFUTED_OR_RETRACTED:
        return 0
    if subtype == FactSubtype.CONTESTED_DISPUTE:
        return 1
    if subtype == FactSubtype.SINGLE_SOURCE_UNCORROBORATED:
        return 2
    if subtype == FactSubtype.PRIMARY_TRACE_VERIFIED:
        return 3
    return 4


@jezz_callable
def classify_fact_subtype(
    root_witness_count: BoundedInt,
    has_undefeated_rebuttal_or_undercut: bool,
    has_primary_operational_trace: bool,
    all_sources_retracted: bool,
) -> FactSubtype:
    """Classify ``FactSubtype`` via the Z3-proved ``classify_fact_subtype_rank`` kernel."""
    rank = classify_fact_subtype_rank(
        root_witness_count,
        has_undefeated_rebuttal_or_undercut,
        has_primary_operational_trace,
        all_sources_retracted,
    )
    return fact_subtype_from_rank(rank)
