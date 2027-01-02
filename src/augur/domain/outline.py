"""Deterministic zero-LLM hierarchical outline renderer and tree/scope validators."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Final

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

_CLAUSE_TOK_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9]{3,}")


@dataclass(frozen=True)
class _OutlineAdjacency:
    """Indexed lookup maps for deterministic single-pass outline rendering."""

    nodes_by_id: Mapping[str, GraphNode]
    child_sections: Mapping[str, tuple[SectionNode, ...]]
    section_items: Mapping[str, tuple[StatementNode | EventNode, ...]]
    outbound_by_kind: Mapping[tuple[str, EdgeKind], tuple[str, ...]]
    scope_item_counts: Mapping[str, int]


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


def _count_scope_item_attachments(
    by_id: Mapping[str, GraphNode],
    out_map: Mapping[tuple[str, EdgeKind], tuple[str, ...]],
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for (src_id, kind), targets in out_map.items():
        if kind == EdgeKind.SCOPED_BY and isinstance(by_id.get(src_id), StatementNode | EventNode):
            for tid in targets:
                counts[tid] = counts.get(tid, 0) + 1
    return counts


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
    scope_counts = _count_scope_item_attachments(by_id, out_map)
    return roots[0], _OutlineAdjacency(by_id, child_map, item_map, out_map, scope_counts)


def _is_label_in_clause(label: str, aliases: Sequence[str], clause_low: str) -> bool:
    low = label.lower()
    if low in clause_low or any(al.lower() in clause_low for al in aliases if al):
        return True
    toks = _CLAUSE_TOK_RE.findall(low)
    return bool(toks) and all(t in clause_low for t in toks)


def _format_referent_base_label(ref: ReferentNode) -> str:
    label = ref.canonical_name
    if ref.quantity_value is not None and ref.quantity_value not in label:
        unit_suffix = f" {ref.quantity_unit}" if ref.quantity_unit else ""
        return f"{label} ({ref.quantity_value}{unit_suffix})"
    return label


def _format_novel_referent_tag(
    ref: ReferentNode,
    clause_low: str,
    adj: _OutlineAdjacency,
) -> str | None:
    label = _format_referent_base_label(ref)
    parents = [
        p
        for pid in adj.outbound_by_kind.get((ref.node_id, EdgeKind.PART_OF), ())
        if isinstance(p := adj.nodes_by_id.get(pid), ReferentNode)
    ]
    if parents and not _is_label_in_clause(
        parents[0].canonical_name,
        parents[0].aliases,
        clause_low,
    ):
        return f"{label} part_of {parents[0].canonical_name}"
    has_novel_qty = ref.quantity_value is not None and ref.quantity_value.lower() not in clause_low
    if has_novel_qty or not _is_label_in_clause(ref.canonical_name, ref.aliases, clause_low):
        return label
    return None


def _format_item_inline_annotations(
    item_id: str,
    clause_text: str,
    adj: _OutlineAdjacency,
    inline_scope_refs: Sequence[str],
) -> str:
    clause_low = clause_text.lower()
    tags: list[str] = []
    actors = [
        a.canonical_name
        for aid in (
            *adj.outbound_by_kind.get((item_id, EdgeKind.ASSERTED_BY), ()),
            *adj.outbound_by_kind.get((item_id, EdgeKind.PARTICIPANT), ()),
        )
        if isinstance(a := adj.nodes_by_id.get(aid), ActorNode)
        and not _is_label_in_clause(a.canonical_name, a.aliases, clause_low)
    ]
    if actors:
        tags.append(f"[actor: {', '.join(dict.fromkeys(actors))}]")
    referents = [
        tag
        for rid in (
            *adj.outbound_by_kind.get((item_id, EdgeKind.ABOUT_REFERENT), ()),
            *adj.outbound_by_kind.get((item_id, EdgeKind.PARTICIPANT), ()),
        )
        if isinstance(r := adj.nodes_by_id.get(rid), ReferentNode)
        and (tag := _format_novel_referent_tag(r, clause_low, adj)) is not None
    ]
    if referents:
        tags.append(f"[referent: {', '.join(dict.fromkeys(referents))}]")
    temporals = [
        t.raw_token
        for tid in adj.outbound_by_kind.get((item_id, EdgeKind.AT_TIME), ())
        if isinstance(t := adj.nodes_by_id.get(tid), TemporalNode)
        and t.raw_token.lower() not in clause_low
    ]
    if temporals:
        tags.append(f"[temporal: {', '.join(dict.fromkeys(temporals))}]")
    if inline_scope_refs:
        tags.append(f"[scope_ref: {', '.join(inline_scope_refs)}]")
    return f" {' '.join(tags)}" if tags else ""


def _partition_item_scopes(
    item_id: str,
    adj: _OutlineAdjacency,
    assigned_scope_labels: dict[str, str],
) -> tuple[list[str], list[str]]:
    scopes = sorted(
        (
            sc
            for sc_id in adj.outbound_by_kind.get((item_id, EdgeKind.SCOPED_BY), ())
            if isinstance(sc := adj.nodes_by_id.get(sc_id), ScopeNode)
        ),
        key=_node_sort_key,
    )
    inline_refs: list[str] = []
    bullet_lines: list[str] = []
    for scope in scopes:
        existing_lbl = assigned_scope_labels.get(scope.node_id)
        if existing_lbl is not None:
            inline_refs.append(existing_lbl)
        elif adj.scope_item_counts.get(scope.node_id, 0) >= 2:
            new_lbl = f"S{len(assigned_scope_labels) + 1}"
            assigned_scope_labels[scope.node_id] = new_lbl
            bullet_lines.append(
                f"  * [scope:{scope.subtype}] ({new_lbl}) {scope.constraint_outline}"
            )
        else:
            bullet_lines.append(f"  * [scope:{scope.subtype}] {scope.constraint_outline}")
    return inline_refs, bullet_lines


def _render_single_item_lines(
    item: StatementNode | EventNode,
    adj: _OutlineAdjacency,
    assigned_scope_labels: dict[str, str],
) -> list[str]:
    inline_refs, scope_lines = _partition_item_scopes(item.node_id, adj, assigned_scope_labels)
    clause_text = (
        item.outline_clause if isinstance(item, StatementNode) else item.outline_verb_phrase
    )
    annotations = _format_item_inline_annotations(item.node_id, clause_text, adj, inline_refs)
    if isinstance(item, StatementNode):
        pol = "[NOT] " if item.polarity == "negative" else ""
        head = f"- [statement:{item.subtype}] {pol}{item.outline_clause}{annotations}"
    else:
        pol = f"({item.polarity}) " if item.polarity != "occurred" else ""
        head = f"- [event:{item.subtype}] {pol}{item.outline_verb_phrase}{annotations}"
    return [head, *scope_lines]


@jezz_callable
def render_document_outline(
    graph: CompiledDocumentGraph | StoredDocumentSubgraph,
) -> BoundedText:
    """Render deterministic hierarchical prose-stripped outline in pure Python (0 LLM calls)."""
    compiled = hydrate_document_graph(graph) if isinstance(graph, StoredDocumentSubgraph) else graph
    root, adj = _build_outline_adjacency(compiled)
    assigned_scope_labels: dict[str, str] = {}
    lines: list[str] = []
    stack: list[SectionNode] = [root]
    budget = LoopBudget(max_steps=len(compiled.nodes) + 16)
    while stack:
        budget.tick()
        sec = stack.pop()
        children = adj.child_sections.get(sec.node_id, ())
        sec_items = adj.section_items.get(sec.node_id, ())
        if sec.subtype == "bibliography" and not sec_items and not children:
            continue
        hashes = "#" * min(6, sec.depth + 1)
        if lines:
            lines.append("")
        lines.append(f"{hashes} {sec.heading} [section:{sec.subtype}]")
        for item in sec_items:
            lines.extend(_render_single_item_lines(item, adj, assigned_scope_labels))
        stack.extend(reversed(children))
    return "\n".join(lines)[:65_536]
