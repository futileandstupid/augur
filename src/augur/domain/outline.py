"""Deterministic zero-LLM hierarchical outline renderer and tree/scope validators."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated

from bedrock.domain import Sha256HexStr, StoredDocumentSubgraph
from jezz.guards import BoundedText, LoopBudget, jezz_callable
from pydantic import Field

from augur.domain._graph_codec import span_outer_bounds, verify_section_tree_and_reachability
from augur.domain.graph_schema import (
    ActorNode,
    CompiledDocumentGraph,
    EdgeKind,
    EventNode,
    GraphEdge,
    GraphNode,
    ReferentNode,
    ScopeNode,
    SectionNode,
    StatementNode,
    TemporalNode,
    hydrate_document_graph,
)

type GraphNodeSeq = Annotated[Sequence[GraphNode], Field(min_length=1, max_length=4096)]
type GraphEdgeSeq = Annotated[Sequence[GraphEdge], Field(max_length=8192)]


@dataclass(frozen=True)
class _OutlineAdjacency:
    """Indexed lookup maps for deterministic single-pass outline rendering."""

    nodes_by_id: Mapping[str, GraphNode]
    child_sections: Mapping[str, tuple[SectionNode, ...]]
    section_items: Mapping[str, tuple[StatementNode | EventNode, ...]]
    outbound_by_kind: Mapping[tuple[str, EdgeKind], tuple[str, ...]]


@jezz_callable
def validate_document_outline_closure(
    nodes: GraphNodeSeq,
    edges: GraphEdgeSeq,
    doc_sha256: Sha256HexStr,
) -> None:
    """Verify single-rooted CONTAINS_SECTION tree, item reachability, and non-orphan scopes."""
    _ = doc_sha256
    sec_bounds = {
        n.node_id: (n.subtype, n.depth, *span_outer_bounds(n.provenance_spans))
        for n in nodes
        if isinstance(n, SectionNode)
    }
    sec_edges = [
        (e.source_id, e.target_id) for e in edges if e.edge_kind == EdgeKind.CONTAINS_SECTION
    ]
    item_edges = [
        (e.source_id, e.target_id) for e in edges if e.edge_kind == EdgeKind.CONTAINS_ITEM
    ]
    scope_edges = [(e.source_id, e.target_id) for e in edges if e.edge_kind == EdgeKind.SCOPED_BY]
    item_ids = frozenset(n.node_id for n in nodes if isinstance(n, StatementNode | EventNode))
    scope_ids = frozenset(n.node_id for n in nodes if isinstance(n, ScopeNode))
    verify_section_tree_and_reachability(
        sec_bounds,
        sec_edges,
        item_edges,
        scope_edges,
        item_ids,
        scope_ids,
    )


def _node_sort_key(node: GraphNode) -> tuple[int, int, str]:
    start, end = span_outer_bounds(node.provenance_spans)
    return start, end, node.node_id


def _build_outline_adjacency(graph: CompiledDocumentGraph) -> tuple[SectionNode, _OutlineAdjacency]:
    by_id = {n.node_id: n for n in graph.nodes}
    roots = [
        n
        for n in graph.nodes
        if isinstance(n, SectionNode) and n.subtype == "document_root" and n.depth == 0
    ]
    raw_children: dict[str, list[SectionNode]] = {}
    raw_items: dict[str, list[StatementNode | EventNode]] = {}
    raw_outbound: dict[tuple[str, EdgeKind], list[str]] = {}
    for edge in graph.edges:
        raw_outbound.setdefault((edge.source_id, edge.edge_kind), []).append(edge.target_id)
        dst = by_id.get(edge.target_id)
        if edge.edge_kind == EdgeKind.CONTAINS_SECTION and isinstance(dst, SectionNode):
            raw_children.setdefault(edge.source_id, []).append(dst)
        elif edge.edge_kind == EdgeKind.CONTAINS_ITEM and isinstance(
            dst, StatementNode | EventNode
        ):
            raw_items.setdefault(edge.source_id, []).append(dst)
    child_map = {
        sid: tuple(sorted(secs, key=lambda s: (s.ordinal, *_node_sort_key(s))))
        for sid, secs in raw_children.items()
    }
    item_map = {sid: tuple(sorted(items, key=_node_sort_key)) for sid, items in raw_items.items()}
    out_map = {k: tuple(sorted(dict.fromkeys(v))) for k, v in raw_outbound.items()}
    return roots[0], _OutlineAdjacency(by_id, child_map, item_map, out_map)


def _format_referent_tag(ref: ReferentNode, adj: _OutlineAdjacency) -> str:
    label = ref.canonical_name
    if ref.quantity_value is not None:
        unit_suffix = f" {ref.quantity_unit}" if ref.quantity_unit else ""
        if ref.quantity_value not in label:
            label = f"{label} ({ref.quantity_value}{unit_suffix})"
    parents = [
        p.canonical_name
        for pid in adj.outbound_by_kind.get((ref.node_id, EdgeKind.PART_OF), ())
        if isinstance(p := adj.nodes_by_id.get(pid), ReferentNode)
    ]
    if parents:
        return f"{label} part_of {parents[0]}"
    return label


def _format_item_inline_annotations(item_id: str, adj: _OutlineAdjacency) -> str:
    tags: list[str] = []
    actors = [
        a.canonical_name
        for aid in (
            *adj.outbound_by_kind.get((item_id, EdgeKind.ASSERTED_BY), ()),
            *adj.outbound_by_kind.get((item_id, EdgeKind.PARTICIPANT), ()),
        )
        if isinstance(a := adj.nodes_by_id.get(aid), ActorNode)
    ]
    if actors:
        tags.append(f"[actor: {', '.join(dict.fromkeys(actors))}]")
    referents = [
        _format_referent_tag(r, adj)
        for rid in (
            *adj.outbound_by_kind.get((item_id, EdgeKind.ABOUT_REFERENT), ()),
            *adj.outbound_by_kind.get((item_id, EdgeKind.PARTICIPANT), ()),
        )
        if isinstance(r := adj.nodes_by_id.get(rid), ReferentNode)
    ]
    if referents:
        tags.append(f"[referent: {', '.join(dict.fromkeys(referents))}]")
    temporals = [
        t.raw_token
        for tid in adj.outbound_by_kind.get((item_id, EdgeKind.AT_TIME), ())
        if isinstance(t := adj.nodes_by_id.get(tid), TemporalNode)
    ]
    if temporals:
        tags.append(f"[temporal: {', '.join(dict.fromkeys(temporals))}]")
    return f" {' '.join(tags)}" if tags else ""


def _render_single_item_lines(
    item: StatementNode | EventNode,
    adj: _OutlineAdjacency,
) -> list[str]:
    annotations = _format_item_inline_annotations(item.node_id, adj)
    if isinstance(item, StatementNode):
        pol = "[NOT] " if item.polarity == "negative" else ""
        head = f"- [statement:{item.subtype}] {pol}{item.outline_clause}{annotations}"
    else:
        pol = f"({item.polarity}) " if item.polarity != "occurred" else ""
        head = f"- [event:{item.subtype}] {pol}{item.outline_verb_phrase}{annotations}"
    lines = [head]
    scopes = [
        sc
        for sc_id in adj.outbound_by_kind.get((item.node_id, EdgeKind.SCOPED_BY), ())
        if isinstance(sc := adj.nodes_by_id.get(sc_id), ScopeNode)
    ]
    scopes.sort(key=_node_sort_key)
    for scope in scopes:
        lines.append(f"  * [scope:{scope.subtype}] {scope.constraint_outline}")
    return lines


@jezz_callable
def render_document_outline(
    graph: CompiledDocumentGraph | StoredDocumentSubgraph,
) -> BoundedText:
    """Render deterministic hierarchical prose-stripped outline in pure Python (0 LLM calls)."""
    compiled = hydrate_document_graph(graph) if isinstance(graph, StoredDocumentSubgraph) else graph
    root, adj = _build_outline_adjacency(compiled)
    lines: list[str] = []
    stack: list[SectionNode] = [root]
    budget = LoopBudget(max_steps=len(compiled.nodes) + 16)
    while stack:
        budget.tick()
        sec = stack.pop()
        hashes = "#" * min(6, sec.depth + 1)
        if lines:
            lines.append("")
        lines.append(f"{hashes} {sec.heading} [section:{sec.subtype}]")
        for item in adj.section_items.get(sec.node_id, ()):
            lines.extend(_render_single_item_lines(item, adj))
        children = adj.child_sections.get(sec.node_id, ())
        stack.extend(reversed(children))
    return "\n".join(lines)[:65_536]
