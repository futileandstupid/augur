"""Pass 3 intra-document coreference linker, caveat back-patcher, and bedrock persistence."""

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Final, TypedDict, Unpack

from bedrock.domain import (
    ArtifactLakePort,
    ArtifactWriteReceipt,
    CorpusGraphPort,
    OperationalStatePort,
    ProvenanceSpan,
)
from jezz.guards import (
    IdentifierStr,
    InstanceGuard,
    LoopBudget,
    ShortText,
    jezz_callable,
)
from pydantic import ConfigDict, Field, with_config

from augur.compiler._extractors import WindowExtractionPort
from augur.compiler.spine import DefinedTermEntry, DocumentSpine, segment_document_spine
from augur.compiler.window_compiler import (
    BoundedWindowConcurrency,
    WindowCheckpointPayload,
    compile_document_windows,
)
from augur.domain import (
    ActorNode,
    CompiledDocumentGraph,
    EdgeKind,
    GraphEdge,
    GraphNode,
    ReferentNode,
    ScopeNode,
    SectionNode,
    StatementNode,
    TemporalNode,
    VertexBlockingIndexPort,
    WireArtifactSourceClass,
    dehydrate_document_graph,
    dehydrate_graph_node,
    derive_graph_edge_id,
    derive_graph_node_id,
    is_discriminative_backpatch_feature,
)
from augur.kernel import BoundedBlobBytes

type GuardedArtifactLake = Annotated[ArtifactLakePort, InstanceGuard(ArtifactLakePort)]
type GuardedStateStore = Annotated[OperationalStatePort, InstanceGuard(OperationalStatePort)]
type GuardedCorpusGraph = Annotated[CorpusGraphPort, InstanceGuard(CorpusGraphPort)]
type GuardedBlockingIndex = Annotated[
    VertexBlockingIndexPort,
    InstanceGuard(VertexBlockingIndexPort),
]
type GuardedWindowExtractor = Annotated[WindowExtractionPort, InstanceGuard(WindowExtractionPort)]
type WindowBatchSeq = Annotated[Sequence[WindowCheckpointPayload], Field(max_length=2048)]

_MAX_BACKPATCH_TARGETS_PER_CAVEAT: Final[int] = 2
_WORD_TOK_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9]{4,}")
_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        "that",
        "this",
        "with",
        "from",
        "have",
        "been",
        "were",
        "they",
        "their",
        "into",
        "when",
        "while",
        "under",
        "unless",
        "must",
        "shall",
        "than",
        "more",
        "only",
        "also",
        "such",
        "each",
        "across",
        "within",
        "during",
    }
)
_COMPILE_OPTIONS_CFG: Final[ConfigDict] = ConfigDict(
    extra="forbid",
    strict=True,
    allow_inf_nan=False,
    arbitrary_types_allowed=True,
)


@with_config(_COMPILE_OPTIONS_CFG)
class DocumentCompileOptions(TypedDict, total=False):
    """Optional blocking index, extractor, concurrency, class, and title hint."""

    blocking_index: GuardedBlockingIndex | None
    extractor: GuardedWindowExtractor | None
    max_concurrency: BoundedWindowConcurrency
    artifact_class: WireArtifactSourceClass | None
    title_hint: ShortText


def _norm_entity_key(raw: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", raw.lower()).strip()


def _merge_sorted_spans(spans: Sequence[ProvenanceSpan]) -> tuple[ProvenanceSpan, ...]:
    unique = sorted(
        set(spans),
        key=lambda s: (s.artifact_uri, s.start_byte, s.end_byte),
    )
    return tuple(unique[:128])


def _merge_unique_strings(groups: Sequence[Sequence[str]], *, cap: int = 64) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for grp in groups:
        for item in grp:
            cleaned = item.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                ordered.append(cleaned)
                if len(ordered) >= cap:
                    return tuple(ordered)
    return tuple(ordered)


def _build_acronym_map(terms: Sequence[DefinedTermEntry]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for entry in terms:
        mapping[_norm_entity_key(entry.term)] = _norm_entity_key(entry.expansion)
    return mapping


def _actor_bucket_key(actor: ActorNode, acronym_map: Mapping[str, str]) -> str:
    if actor.external_ids:
        return f"ext:{sorted(actor.external_ids)[0].lower()}"
    norm_name = _norm_entity_key(actor.canonical_name)
    expanded = acronym_map.get(norm_name, norm_name)
    return f"name:{actor.subtype}:{expanded}"


def _deduplicate_actors(
    actors: Sequence[ActorNode],
    doc_sha256: str,
    acronym_map: Mapping[str, str],
    id_remap: dict[str, str],
) -> list[ActorNode]:
    buckets: dict[str, list[ActorNode]] = {}
    for act in actors:
        buckets.setdefault(_actor_bucket_key(act, acronym_map), []).append(act)

    merged_list: list[ActorNode] = []
    for b_key in sorted(buckets):
        group = buckets[b_key]
        rep = max(group, key=lambda a: len(a.canonical_name))
        canon_id = derive_graph_node_id(
            kind="actor",
            subtype=rep.subtype,
            canonical_key=b_key,
            doc_sha256=doc_sha256,
        )
        all_names = [a.canonical_name for a in group if a.canonical_name != rep.canonical_name]
        aliases = _merge_unique_strings([all_names, *(a.aliases for a in group)])
        ext_ids = _merge_unique_strings([a.external_ids for a in group])
        spans = _merge_sorted_spans([sp for a in group for sp in a.provenance_spans])
        for member in group:
            id_remap[member.node_id] = canon_id
        merged_list.append(
            ActorNode(
                node_id=canon_id,
                doc_sha256=doc_sha256,
                subtype=rep.subtype,
                canonical_name=rep.canonical_name,
                aliases=aliases,
                external_ids=ext_ids,
                authorial_role=rep.authorial_role,
                provenance_spans=spans,
            )
        )
    return merged_list


def _referent_bucket_key(ref: ReferentNode, acronym_map: Mapping[str, str]) -> str:
    if ref.identifiers:
        return f"id:{sorted(ref.identifiers)[0].lower()}"
    norm_name = _norm_entity_key(ref.canonical_name)
    expanded = acronym_map.get(norm_name, norm_name)
    return f"ref:{ref.subtype}:{expanded}"


def _deduplicate_referents(
    referents: Sequence[ReferentNode],
    doc_sha256: str,
    acronym_map: Mapping[str, str],
    id_remap: dict[str, str],
) -> list[ReferentNode]:
    buckets: dict[str, list[ReferentNode]] = {}
    for ref in referents:
        buckets.setdefault(_referent_bucket_key(ref, acronym_map), []).append(ref)

    merged_list: list[ReferentNode] = []
    for b_key in sorted(buckets):
        group = buckets[b_key]
        rep = max(group, key=lambda r: len(r.canonical_name))
        canon_id = derive_graph_node_id(
            kind="referent",
            subtype=rep.subtype,
            canonical_key=b_key,
            doc_sha256=doc_sha256,
        )
        other_names = [r.canonical_name for r in group if r.canonical_name != rep.canonical_name]
        aliases = _merge_unique_strings([other_names, *(r.aliases for r in group)])
        idents = _merge_unique_strings([r.identifiers for r in group])
        spans = _merge_sorted_spans([sp for r in group for sp in r.provenance_spans])
        q_val = next((r.quantity_value for r in group if r.quantity_value is not None), None)
        q_unit = next((r.quantity_unit for r in group if r.quantity_unit is not None), None)
        for member in group:
            id_remap[member.node_id] = canon_id
        merged_list.append(
            ReferentNode(
                node_id=canon_id,
                doc_sha256=doc_sha256,
                subtype=rep.subtype,
                canonical_name=rep.canonical_name,
                aliases=aliases,
                identifiers=idents,
                quantity_value=q_val,
                quantity_unit=q_unit,
                provenance_spans=spans,
            )
        )
    return merged_list


def _deduplicate_temporals(
    temporals: Sequence[TemporalNode],
    doc_sha256: str,
    id_remap: dict[str, str],
) -> list[TemporalNode]:
    buckets: dict[str, list[TemporalNode]] = {}
    for tmp in temporals:
        t_key = f"{tmp.subtype}:{tmp.iso_start or ''}:{tmp.iso_end or ''}:{tmp.raw_token.lower()}"
        buckets.setdefault(t_key, []).append(tmp)

    merged_list: list[TemporalNode] = []
    for b_key in sorted(buckets):
        group = buckets[b_key]
        rep = group[0]
        canon_id = derive_graph_node_id(
            kind="temporal",
            subtype=rep.subtype,
            canonical_key=b_key,
            doc_sha256=doc_sha256,
        )
        spans = _merge_sorted_spans([sp for t in group for sp in t.provenance_spans])
        for member in group:
            id_remap[member.node_id] = canon_id
        merged_list.append(
            TemporalNode(
                node_id=canon_id,
                doc_sha256=doc_sha256,
                subtype=rep.subtype,
                iso_start=rep.iso_start,
                iso_end=rep.iso_end,
                granularity=rep.granularity,
                raw_token=rep.raw_token,
                provenance_spans=spans,
            )
        )
    return merged_list


def _rewire_and_deduplicate_edges(
    raw_edges: Sequence[GraphEdge],
    id_remap: Mapping[str, str],
    valid_node_ids: frozenset[str],
    doc_sha256: str,
) -> dict[str, GraphEdge]:
    by_eid: dict[str, GraphEdge] = {}
    for edge in raw_edges:
        src = id_remap.get(edge.source_id, edge.source_id)
        dst = id_remap.get(edge.target_id, edge.target_id)
        if src == dst or src not in valid_node_ids or dst not in valid_node_ids:
            continue
        eid = derive_graph_edge_id(
            source_id=src,
            target_id=dst,
            edge_kind=edge.edge_kind,
            edge_role=edge.edge_role,
            doc_sha256=doc_sha256,
        )
        by_eid[eid] = GraphEdge(
            edge_id=eid,
            source_id=src,
            target_id=dst,
            edge_kind=edge.edge_kind,
            edge_role=edge.edge_role,
            doc_sha256=doc_sha256,
        )
    return by_eid


def _content_tokens(text: str) -> frozenset[str]:
    return frozenset(t for t in _WORD_TOK_RE.findall(text.lower()) if t not in _STOPWORDS)


@dataclass(frozen=True)
class _StatementBackpatchIndex:
    """Pre-indexed statement sections, referent/token sets, and discriminative features."""

    stmt_sec: Mapping[str, SectionNode]
    stmt_refs: Mapping[str, set[str]]
    stmt_tokens: Mapping[str, frozenset[str]]
    stmt_scopes: Mapping[str, set[str]]
    discriminative_refs: frozenset[str]
    discriminative_tokens: frozenset[str]


def _select_discriminative_features(
    feature_sets: Sequence[Iterable[str]],
    total_statements: int,
) -> frozenset[str]:
    if total_statements <= 0:
        return frozenset()
    capped_total = min(100_000, total_statements)
    counts: dict[str, int] = {}
    for fset in feature_sets:
        for feat in set(fset):
            counts[feat] = counts.get(feat, 0) + 1
    return frozenset(
        feat
        for feat, freq in counts.items()
        if is_discriminative_backpatch_feature(min(freq, capped_total), capped_total)
    )


def _index_statements_for_backpatch(
    sections: Sequence[SectionNode],
    statements: Sequence[StatementNode],
    edges_by_id: Mapping[str, GraphEdge],
) -> _StatementBackpatchIndex:
    sec_by_id = {s.node_id: s for s in sections}
    stmt_sec: dict[str, SectionNode] = {}
    stmt_refs: dict[str, set[str]] = {st.node_id: set() for st in statements}
    stmt_tokens: dict[str, frozenset[str]] = {
        st.node_id: _content_tokens(st.outline_clause) for st in statements
    }
    stmt_scopes: dict[str, set[str]] = {st.node_id: set() for st in statements}
    for edge in edges_by_id.values():
        match edge.edge_kind:
            case EdgeKind.CONTAINS_ITEM:
                sec = sec_by_id.get(edge.source_id)
                if edge.target_id in stmt_refs and sec is not None:
                    stmt_sec[edge.target_id] = sec
            case EdgeKind.ABOUT_REFERENT:
                if edge.source_id in stmt_refs:
                    stmt_refs[edge.source_id].add(edge.target_id)
            case EdgeKind.SCOPED_BY:
                if edge.source_id in stmt_scopes:
                    stmt_scopes[edge.source_id].add(edge.target_id)
            case _:
                pass
    total = len(statements)
    disc_refs = _select_discriminative_features(list(stmt_refs.values()), total)
    disc_toks = _select_discriminative_features(list(stmt_tokens.values()), total)
    return _StatementBackpatchIndex(
        stmt_sec=stmt_sec,
        stmt_refs=stmt_refs,
        stmt_tokens=stmt_tokens,
        stmt_scopes=stmt_scopes,
        discriminative_refs=disc_refs,
        discriminative_tokens=disc_toks,
    )


def _attach_caveat_scopes_to_headline(
    head_st: StatementNode,
    candidate_scopes: Sequence[ScopeNode],
    stmt_scopes: Mapping[str, set[str]],
    edges_by_id: dict[str, GraphEdge],
    doc_sha256: str,
) -> None:
    attached = stmt_scopes[head_st.node_id]
    for scope in candidate_scopes:
        if scope.node_id in attached:
            continue
        bp_eid = derive_graph_edge_id(
            source_id=head_st.node_id,
            target_id=scope.node_id,
            edge_kind=EdgeKind.SCOPED_BY,
            edge_role="backpatched_caveat",
            doc_sha256=doc_sha256,
        )
        edges_by_id[bp_eid] = GraphEdge(
            edge_id=bp_eid,
            source_id=head_st.node_id,
            target_id=scope.node_id,
            edge_kind=EdgeKind.SCOPED_BY,
            edge_role="backpatched_caveat",
            doc_sha256=doc_sha256,
        )
        attached.add(scope.node_id)


def _score_headline_for_late_caveat(
    head_st: StatementNode,
    late_st: StatementNode,
    idx: _StatementBackpatchIndex,
    *,
    is_lim_sec: bool,
) -> int:
    if idx.stmt_sec[head_st.node_id].ordinal >= idx.stmt_sec[late_st.node_id].ordinal:
        return 0
    shared_refs = (
        idx.stmt_refs[late_st.node_id] & idx.stmt_refs[head_st.node_id]
    ) & idx.discriminative_refs
    shared_toks = (
        idx.stmt_tokens[late_st.node_id] & idx.stmt_tokens[head_st.node_id]
    ) & idx.discriminative_tokens
    if not shared_refs and not (is_lim_sec and len(shared_toks) >= 2):
        return 0
    return (len(shared_refs) * 4) + len(shared_toks)


def _rank_backpatch_headlines(
    headlines: Sequence[StatementNode],
    late_st: StatementNode,
    idx: _StatementBackpatchIndex,
    *,
    is_lim_sec: bool,
) -> list[StatementNode]:
    scored = [
        (score, head_st)
        for head_st in headlines
        if (score := _score_headline_for_late_caveat(head_st, late_st, idx, is_lim_sec=is_lim_sec))
        > 0
    ]
    scored.sort(key=lambda pair: (-pair[0], idx.stmt_sec[pair[1].node_id].ordinal, pair[1].node_id))
    return [pair[1] for pair in scored[:_MAX_BACKPATCH_TARGETS_PER_CAVEAT]]


def _select_late_caveat_scopes(
    late_st: StatementNode,
    idx: _StatementBackpatchIndex,
    scopes_by_id: Mapping[str, ScopeNode],
    *,
    is_lim_sec: bool,
) -> list[ScopeNode]:
    return [
        sc
        for sc_id in idx.stmt_scopes.get(late_st.node_id, set())
        if (sc := scopes_by_id.get(sc_id)) is not None
        and (is_lim_sec or sc.subtype in {"limitation", "exception_unless"})
    ]


def _backpatch_late_section_caveats(
    sections: Sequence[SectionNode],
    statements: Sequence[StatementNode],
    scopes_by_id: Mapping[str, ScopeNode],
    edges_by_id: dict[str, GraphEdge],
    doc_sha256: str,
) -> None:
    idx = _index_statements_for_backpatch(sections, statements, edges_by_id)
    headline_subs = {"abstract", "findings", "normative_spec", "background"}
    headlines = [
        st
        for st in statements
        if (sec := idx.stmt_sec.get(st.node_id)) is not None and sec.subtype in headline_subs
    ]
    for late_st in statements:
        late_sec = idx.stmt_sec.get(late_st.node_id)
        if late_sec is None:
            continue
        is_lim = late_sec.subtype == "limitations"
        cand_scopes = _select_late_caveat_scopes(late_st, idx, scopes_by_id, is_lim_sec=is_lim)
        if not cand_scopes:
            continue
        for head_st in _rank_backpatch_headlines(headlines, late_st, idx, is_lim_sec=is_lim):
            _attach_caveat_scopes_to_headline(
                head_st,
                cand_scopes,
                idx.stmt_scopes,
                edges_by_id,
                doc_sha256,
            )


def _partition_batch_node(
    node: GraphNode,
    actors: list[ActorNode],
    referents: list[ReferentNode],
    temporals: list[TemporalNode],
    other_nodes: dict[str, GraphNode],
) -> None:
    if isinstance(node, ActorNode):
        actors.append(node)
        return
    if isinstance(node, ReferentNode):
        referents.append(node)
        return
    if isinstance(node, TemporalNode):
        temporals.append(node)
        return
    other_nodes[node.node_id] = node


@jezz_callable
def link_document_graph(
    spine: DocumentSpine,
    window_batches: WindowBatchSeq,
    *,
    graph_namespace: IdentifierStr = "augur_corpus",
) -> CompiledDocumentGraph:
    """Execute Pass 3 coreference deduplication, caveat back-patching, and closure validation."""
    doc_sha = spine.doc_sha256
    actors: list[ActorNode] = []
    referents: list[ReferentNode] = [
        b.referent_node for b in spine.symbol_table.bibliography_entries
    ]
    temporals: list[TemporalNode] = []
    other_nodes: dict[str, GraphNode] = {}
    raw_edges: list[GraphEdge] = list(spine.section_edges)

    budget = LoopBudget(max_steps=len(window_batches) + 4)
    for batch in window_batches:
        budget.tick()
        raw_edges.extend(batch.edges)
        for node in batch.nodes:
            _partition_batch_node(node, actors, referents, temporals, other_nodes)

    acronym_map = _build_acronym_map(spine.symbol_table.defined_terms)
    id_remap: dict[str, str] = {}
    merged_actors = _deduplicate_actors(actors, doc_sha, acronym_map, id_remap)
    merged_refs = _deduplicate_referents(referents, doc_sha, acronym_map, id_remap)
    merged_temps = _deduplicate_temporals(temporals, doc_sha, id_remap)

    all_nodes_by_id: dict[str, GraphNode] = {s.node_id: s for s in spine.sections}
    for item in (*merged_actors, *merged_refs, *merged_temps, *other_nodes.values()):
        all_nodes_by_id[item.node_id] = item

    edges_by_id = _rewire_and_deduplicate_edges(
        raw_edges,
        id_remap,
        frozenset(all_nodes_by_id),
        doc_sha,
    )
    statements = [n for n in all_nodes_by_id.values() if isinstance(n, StatementNode)]
    scopes_by_id = {n.node_id: n for n in all_nodes_by_id.values() if isinstance(n, ScopeNode)}
    _backpatch_late_section_caveats(
        spine.sections,
        statements,
        scopes_by_id,
        edges_by_id,
        doc_sha,
    )

    ordered_nodes = tuple(
        sorted(
            all_nodes_by_id.values(),
            key=lambda n: (0 if isinstance(n, SectionNode) else 1, n.node_id),
        )
    )
    ordered_edges = tuple(edges_by_id[eid] for eid in sorted(edges_by_id))
    return CompiledDocumentGraph(
        graph_namespace=graph_namespace,
        doc_sha256=doc_sha,
        nodes=ordered_nodes,
        edges=ordered_edges,
    )


@jezz_callable
async def compile_and_persist_document(
    content_bytes: BoundedBlobBytes,
    *,
    graph_namespace: IdentifierStr,
    artifact_lake: GuardedArtifactLake,
    state_store: GuardedStateStore,
    corpus_graph: GuardedCorpusGraph,
    **options: Unpack[DocumentCompileOptions],
) -> tuple[CompiledDocumentGraph, ArtifactWriteReceipt]:
    """Archive UTF-8 document, run 3-pass compiler, seal subgraph, and index vertices."""
    blocking_index = options.get("blocking_index")
    extractor = options.get("extractor")
    max_concurrency = options.get("max_concurrency", 1)
    artifact_class = options.get("artifact_class")
    title_hint = options.get("title_hint", "Document Root")

    blob_receipt = artifact_lake.put_blob(content_bytes, media_type="text/plain; charset=utf-8")
    spine = segment_document_spine(
        content_bytes,
        artifact_uri=blob_receipt.artifact_uri,
        doc_sha256=blob_receipt.sha256_hex,
        artifact_class=artifact_class,
        title_hint=title_hint,
    )
    batches = await compile_document_windows(
        spine,
        content_bytes,
        state_store=state_store,
        extractor=extractor,
        max_concurrency=max_concurrency,
    )
    compiled = link_document_graph(spine, batches, graph_namespace=graph_namespace)
    stored = dehydrate_document_graph(compiled)
    subgraph_receipt = corpus_graph.put_document_subgraph(stored)
    if blocking_index is not None:
        indexable = tuple(
            dehydrate_graph_node(n, graph_namespace)
            for n in compiled.nodes
            if n.kind in {"actor", "referent", "event", "statement"}
        )
        if indexable:
            _ = blocking_index.upsert_graph_vertices(indexable[:1000])
    return compiled, subgraph_receipt
