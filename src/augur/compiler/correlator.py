"""Cross-document corpus correlator, FactNode promotion, and G_Sigma CAS commit (INV-GRAPH-004)."""

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Annotated, Final, Self, TypedDict, Unpack

from bedrock.domain import CorpusGraphPort, Sha256HexStr
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    IdentifierStr,
    InstanceGuard,
    LoopBudget,
    NonNegativeInt,
    ShortText,
    jezz_callable,
)
from pydantic import BaseModel, ConfigDict, Field, model_validator, with_config

from augur.compiler._adjudication import (
    ClusterAdjudicatorPort,
    DeterministicRuleClusterAdjudicator,
    contract_root_witnesses,
    fuse_cross_document_entities,
)
from augur.domain import (
    ActorNode,
    ArtifactSourceClass,
    BoundedAgentTurnTimeoutSec,
    CompiledDocumentGraph,
    EdgeKind,
    FactNode,
    GraphEdge,
    ReferentNode,
    ScopeNode,
    SectionNode,
    StatementNode,
    VertexBlockingIndexPort,
    are_distinct_model_families,
    classify_fact_subtype,
    classify_model_family,
    dehydrate_graph_edge,
    dehydrate_graph_node,
    derive_graph_edge_id,
    derive_graph_node_id,
    hydrate_document_graph,
)
from augur.domain import CorpusCorrelationReport as CorpusCorrelationReport

type BoundedBlockingTopK = Annotated[int, Field(ge=1, le=25)]
type DocSha256Seq = Annotated[Sequence[Sha256HexStr], Field(min_length=1, max_length=256)]
type GuardedCorpusGraph = Annotated[CorpusGraphPort, InstanceGuard(CorpusGraphPort)]
type GuardedBlockingIndex = Annotated[
    VertexBlockingIndexPort,
    InstanceGuard(VertexBlockingIndexPort),
]
type GuardedClusterAdjudicator = Annotated[
    ClusterAdjudicatorPort,
    InstanceGuard(ClusterAdjudicatorPort),
]
type StatementBatchSeq = Annotated[Sequence[StatementNode], Field(min_length=1, max_length=256)]
type ScopeBatchSeq = Annotated[Sequence[ScopeNode], Field(max_length=256)]

_PROMOTE_OPTIONS_CFG: Final[ConfigDict] = ConfigDict(
    extra="forbid",
    strict=True,
    allow_inf_nan=False,
    arbitrary_types_allowed=True,
)
_RELATION_TO_EDGE_KIND: Final[Mapping[str, EdgeKind]] = MappingProxyType(
    {
        "corroborates": EdgeKind.GROUNDS,
        "rebuts_claim": EdgeKind.REBUTS_CLAIM,
        "undercuts_warrant": EdgeKind.UNDERCUTS_WARRANT,
        "undermines_premise": EdgeKind.UNDERMINES_PREMISE,
    }
)


@with_config(_PROMOTE_OPTIONS_CFG)
class FactPromotionOptions(TypedDict, total=False):
    """Epistemic status flags and contesting statements for ``promote_cluster_to_fact``."""

    has_undefeated_rebuttal_or_undercut: bool
    has_primary_operational_trace: bool
    all_sources_retracted: bool
    contesting_statements: Annotated[Sequence[StatementNode], Field(max_length=128)]


class CorpusCorrelatorConfig(BaseModel):
    """Configuration for cross-document correlation enforcing distinct model families."""

    model_config = STRICT_FROZEN_CONFIG

    graph_namespace: IdentifierStr = "augur_corpus"
    compiler_model: IdentifierStr = "google:gemini-3.8-flash"
    adjudicator_model: IdentifierStr = "anthropic:claude-sonnet-4-6"
    top_k_candidates: BoundedBlockingTopK = 10
    agent_timeout_sec: BoundedAgentTurnTimeoutSec = 120

    @model_validator(mode="after")
    def _enforce_distinct_families(self) -> Self:
        if not are_distinct_model_families(self.compiler_model, self.adjudicator_model):
            c_fam = classify_model_family(self.compiler_model)
            a_fam = classify_model_family(self.adjudicator_model)
            msg = (
                "CorpusCorrelatorConfig requires distinct compiler and adjudicator model "
                f"families (got '{c_fam}' vs '{a_fam}') (INV-GRAPH-004)."
            )
            raise ValueError(msg)
        return self


@dataclass(frozen=True)
class _CorpusContext:
    """Loaded subgraphs, statements, scopes, and citation graph for correlation."""

    graphs: tuple[CompiledDocumentGraph, ...]
    statements_by_id: Mapping[str, StatementNode]
    scopes_by_stmt: Mapping[str, tuple[ScopeNode, ...]]
    fused_refs_by_stmt: Mapping[str, frozenset[str]]
    citation_pairs: tuple[tuple[str, str], ...]
    doc_is_trace: Mapping[str, bool]


def _verify_mandatory_scope_inheritance(
    required_scopes: Sequence[ScopeNode],
    inherited_scopes: Sequence[ScopeNode],
) -> None:
    inherited_ids = {s.node_id for s in inherited_scopes}
    dropped = [
        s.node_id
        for s in required_scopes
        if s.subtype in {"precondition_if", "exception_unless"} and s.node_id not in inherited_ids
    ]
    if dropped:
        msg = (
            f"Active SCOPED_BY precondition_if/exception_unless ScopeNode(s) {dropped[:4]} "
            "cannot be stripped during FactNode promotion (INV-GRAPH-004)."
        )
        raise ValueError(msg)


@jezz_callable
def promote_cluster_to_fact(
    *,
    supporting_statements: StatementBatchSeq,
    required_scopes: ScopeBatchSeq = (),
    inherited_scopes: ScopeBatchSeq = (),
    root_witness_count: NonNegativeInt = 1,
    vetting_rationale: ShortText = "Vetted across corpus cluster.",
    **options: Unpack[FactPromotionOptions],
) -> tuple[FactNode, tuple[GraphEdge, ...]]:
    """Promote a statement cluster to a G_Sigma FactNode with mandatory SCOPED_BY inheritance."""
    _verify_mandatory_scope_inheritance(required_scopes, inherited_scopes)
    rebutted = options.get("has_undefeated_rebuttal_or_undercut", False)
    primary_trace = options.get("has_primary_operational_trace", False)
    retracted = options.get("all_sources_retracted", False)
    contesting = tuple(options.get("contesting_statements", ()))

    ordered_stmts = sorted(supporting_statements, key=lambda s: s.node_id)
    subtype = classify_fact_subtype(root_witness_count, rebutted, primary_trace, retracted)
    fact_key = "|".join(s.node_id for s in ordered_stmts)
    fact_id = derive_graph_node_id(
        kind="fact",
        subtype=str(subtype),
        canonical_key=fact_key,
        doc_sha256=None,
    )
    all_spans = tuple(
        dict.fromkeys(sp for st in (*ordered_stmts, *contesting) for sp in st.provenance_spans)
    )[:128]
    doc_count = len({st.doc_sha256 for st in ordered_stmts})
    fact = FactNode(
        node_id=fact_id,
        subtype=subtype,
        canonical_outline=ordered_stmts[0].outline_clause,
        independent_root_witness_count=root_witness_count,
        supporting_artifact_count=doc_count,
        vetting_rationale=vetting_rationale,
        provenance_spans=all_spans,
    )

    edges: list[GraphEdge] = []
    for st in ordered_stmts:
        eid = derive_graph_edge_id(
            source_id=fact_id,
            target_id=st.node_id,
            edge_kind=EdgeKind.VETTED_FROM,
            edge_role="supporting",
            doc_sha256=None,
        )
        edges.append(
            GraphEdge(
                edge_id=eid,
                source_id=fact_id,
                target_id=st.node_id,
                edge_kind=EdgeKind.VETTED_FROM,
                edge_role="supporting",
                doc_sha256=None,
            )
        )
    for cst in contesting:
        eid = derive_graph_edge_id(
            source_id=fact_id,
            target_id=cst.node_id,
            edge_kind=EdgeKind.VETTED_FROM,
            edge_role="contesting",
            doc_sha256=None,
        )
        edges.append(
            GraphEdge(
                edge_id=eid,
                source_id=fact_id,
                target_id=cst.node_id,
                edge_kind=EdgeKind.VETTED_FROM,
                edge_role="contesting",
                doc_sha256=None,
            )
        )
    for scope in dict.fromkeys(inherited_scopes):
        eid = derive_graph_edge_id(
            source_id=fact_id,
            target_id=scope.node_id,
            edge_kind=EdgeKind.SCOPED_BY,
            edge_role="inherited_scope",
            doc_sha256=None,
        )
        edges.append(
            GraphEdge(
                edge_id=eid,
                source_id=fact_id,
                target_id=scope.node_id,
                edge_kind=EdgeKind.SCOPED_BY,
                edge_role="inherited_scope",
                doc_sha256=None,
            )
        )
    return fact, tuple(sorted(edges, key=lambda e: e.edge_id))


def _hydrate_requested_subgraphs(
    graph_namespace: str,
    doc_sha256s: Sequence[str],
    corpus_graph: CorpusGraphPort,
) -> tuple[CompiledDocumentGraph, ...]:
    graphs: list[CompiledDocumentGraph] = []
    for sha in dict.fromkeys(doc_sha256s):
        stored = corpus_graph.get_document_subgraph(graph_namespace, sha)
        if stored is None:
            msg = f"Document subgraph '{sha}' not found in namespace '{graph_namespace}'."
            raise ValueError(msg)
        graphs.append(hydrate_document_graph(stored))
    return tuple(graphs)


def _index_subgraph_nodes(
    graphs: Sequence[CompiledDocumentGraph],
) -> tuple[dict[str, StatementNode], dict[str, ScopeNode], dict[str, bool]]:
    stmts_by_id: dict[str, StatementNode] = {}
    scopes_by_id: dict[str, ScopeNode] = {}
    doc_is_trace: dict[str, bool] = {}
    for g in graphs:
        roots = [n for n in g.nodes if isinstance(n, SectionNode) and n.subtype == "document_root"]
        doc_is_trace[g.doc_sha256] = bool(
            roots and roots[0].artifact_class == ArtifactSourceClass.OPERATIONAL_TRACE
        )
        for node in g.nodes:
            if isinstance(node, StatementNode):
                stmts_by_id[node.node_id] = node
            elif isinstance(node, ScopeNode):
                scopes_by_id[node.node_id] = node
    return stmts_by_id, scopes_by_id, doc_is_trace


def _index_subgraph_edges(
    graphs: Sequence[CompiledDocumentGraph],
    stmts_by_id: Mapping[str, StatementNode],
    scopes_by_id: Mapping[str, ScopeNode],
    rep_map: Mapping[str, str],
) -> tuple[
    dict[str, tuple[ScopeNode, ...]],
    dict[str, frozenset[str]],
    tuple[tuple[str, str], ...],
]:
    raw_scopes: dict[str, list[ScopeNode]] = {sid: [] for sid in stmts_by_id}
    raw_refs: dict[str, set[str]] = {sid: set() for sid in stmts_by_id}
    cites: list[tuple[str, str]] = []
    for edge in (e for g in graphs for e in g.edges):
        match edge.edge_kind:
            case EdgeKind.SCOPED_BY:
                sc = scopes_by_id.get(edge.target_id)
                if edge.source_id in raw_scopes and sc is not None:
                    raw_scopes[edge.source_id].append(sc)
            case EdgeKind.ABOUT_REFERENT | EdgeKind.ASSERTED_BY:
                if edge.source_id in raw_refs:
                    raw_refs[edge.source_id].add(rep_map.get(edge.target_id, edge.target_id))
            case EdgeKind.DERIVES_FROM_OR_CITES:
                cites.append((edge.source_id, rep_map.get(edge.target_id, edge.target_id)))
            case _:
                pass
    return (
        {k: tuple(v) for k, v in raw_scopes.items()},
        {k: frozenset(v) for k, v in raw_refs.items()},
        tuple(cites),
    )


def _probe_external_keys(
    graph_namespace: str,
    entities: Sequence[ActorNode | ReferentNode],
    corpus_graph: CorpusGraphPort,
) -> None:
    for ent in entities:
        ext_keys = ent.external_ids if isinstance(ent, ActorNode) else ent.identifiers
        for ext_k in ext_keys[:4]:
            _ = corpus_graph.query_vertices_by_external_key(graph_namespace, ext_k, limit=25)


def _load_corpus_context(
    graph_namespace: str,
    doc_sha256s: Sequence[str],
    corpus_graph: CorpusGraphPort,
) -> tuple[_CorpusContext, tuple[GraphEdge, ...]]:
    graphs = _hydrate_requested_subgraphs(graph_namespace, doc_sha256s, corpus_graph)
    entities: list[ActorNode | ReferentNode] = [
        n for g in graphs for n in g.nodes if isinstance(n, ActorNode | ReferentNode)
    ]
    _probe_external_keys(graph_namespace, entities, corpus_graph)
    same_entity_edges, rep_pairs = fuse_cross_document_entities(entities)
    rep_map = dict(rep_pairs)
    stmts_by_id, scopes_by_id, doc_is_trace = _index_subgraph_nodes(graphs)
    scopes_map, refs_map, cites = _index_subgraph_edges(graphs, stmts_by_id, scopes_by_id, rep_map)
    ctx = _CorpusContext(
        graphs=graphs,
        statements_by_id=stmts_by_id,
        scopes_by_stmt=scopes_map,
        fused_refs_by_stmt=refs_map,
        citation_pairs=cites,
        doc_is_trace=doc_is_trace,
    )
    return ctx, same_entity_edges


def _add_entity_blocked_pairs(
    ctx: _CorpusContext,
    pair_set: set[tuple[str, str]],
) -> None:
    by_rep_entity: dict[str, list[StatementNode]] = {}
    for sid, reps in ctx.fused_refs_by_stmt.items():
        st = ctx.statements_by_id[sid]
        for rep in reps:
            by_rep_entity.setdefault(rep, []).append(st)
    for group in by_rep_entity.values():
        for st_a in group:
            pair_set.update(
                (st_a.node_id, st_b.node_id)
                for st_b in group[:25]
                if st_a.doc_sha256 != st_b.doc_sha256
            )


def _add_index_blocked_pairs(
    ctx: _CorpusContext,
    graph_namespace: str,
    clamped_k: int,
    blocking_index: VertexBlockingIndexPort,
    pair_set: set[tuple[str, str]],
) -> None:
    for st_a in list(ctx.statements_by_id.values())[:64]:
        hits = blocking_index.search_graph_vertices(
            graph_namespace,
            st_a.outline_clause,
            node_kind="statement",
            top_k=clamped_k,
        )
        for hit in hits:
            st_b = ctx.statements_by_id.get(hit.vertex.node_id)
            if st_b is not None and st_b.doc_sha256 != st_a.doc_sha256:
                pair_set.add((st_a.node_id, st_b.node_id))
                pair_set.add((st_b.node_id, st_a.node_id))


def _block_cross_doc_statement_pairs(
    ctx: _CorpusContext,
    graph_namespace: str,
    top_k: int,
    blocking_index: VertexBlockingIndexPort | None,
) -> list[tuple[StatementNode, StatementNode]]:
    pair_set: set[tuple[str, str]] = set()
    _add_entity_blocked_pairs(ctx, pair_set)
    if blocking_index is not None:
        _add_index_blocked_pairs(
            ctx,
            graph_namespace,
            min(25, max(1, top_k)),
            blocking_index,
            pair_set,
        )
    ordered_pairs = [
        (ctx.statements_by_id[a], ctx.statements_by_id[b]) for a, b in sorted(pair_set)
    ]
    return ordered_pairs[:256]


def _discard_contested_pair_corroboration(
    corroborated: Mapping[str, set[str]],
    pair: frozenset[str],
) -> None:
    endpoints = tuple(pair)
    if len(endpoints) != 2:
        return
    left, right = endpoints[0], endpoints[1]
    left_peers = corroborated.get(left)
    if left_peers is not None:
        left_peers.discard(right)
    right_peers = corroborated.get(right)
    if right_peers is not None:
        right_peers.discard(left)


def _prune_contested_corroborations(
    cross_edges: Sequence[GraphEdge],
    corroborated: dict[str, set[str]],
    contested_pairs: set[frozenset[str]],
) -> list[GraphEdge]:
    if not contested_pairs:
        return list(cross_edges)
    for pair in contested_pairs:
        _discard_contested_pair_corroboration(corroborated, pair)
    return [
        edge
        for edge in cross_edges
        if not (
            edge.edge_kind == EdgeKind.GROUNDS
            and frozenset({edge.source_id, edge.target_id}) in contested_pairs
        )
    ]


async def _adjudicate_blocked_pairs(
    pairs: Sequence[tuple[StatementNode, StatementNode]],
    adjudicator: ClusterAdjudicatorPort,
) -> tuple[
    list[GraphEdge],
    dict[str, set[str]],
    dict[str, list[StatementNode]],
    dict[str, str],
]:
    cross_edges: list[GraphEdge] = []
    corroborated: dict[str, set[str]] = {}
    contesting_by_target: dict[str, list[StatementNode]] = {}
    rationale_by_target: dict[str, str] = {}
    contested_pairs: set[frozenset[str]] = set()

    budget = LoopBudget(max_steps=len(pairs) + 4)
    for st_a, st_b in pairs:
        budget.tick()
        decision = await adjudicator.adjudicate_pair(st_a, st_b)
        if decision.relation == "unrelated":
            continue
        edge_kind = _RELATION_TO_EDGE_KIND[decision.relation]
        role = "corroborates" if decision.relation == "corroborates" else ""
        eid = derive_graph_edge_id(
            source_id=st_a.node_id,
            target_id=st_b.node_id,
            edge_kind=edge_kind,
            edge_role=role,
            doc_sha256=None,
        )
        cross_edges.append(
            GraphEdge(
                edge_id=eid,
                source_id=st_a.node_id,
                target_id=st_b.node_id,
                edge_kind=edge_kind,
                edge_role=role,
                doc_sha256=None,
            )
        )
        if decision.relation == "corroborates":
            corroborated.setdefault(st_a.node_id, set()).add(st_b.node_id)
            corroborated.setdefault(st_b.node_id, set()).add(st_a.node_id)
        else:
            contested_pairs.add(frozenset({st_a.node_id, st_b.node_id}))
            contesting_by_target.setdefault(st_b.node_id, []).append(st_a)
            rationale_by_target[st_b.node_id] = decision.rationale[:512]
    pruned_edges = _prune_contested_corroborations(cross_edges, corroborated, contested_pairs)
    return pruned_edges, corroborated, contesting_by_target, rationale_by_target


def _promote_corpus_facts(
    ctx: _CorpusContext,
    corroborated: Mapping[str, set[str]],
    contesting_by_target: Mapping[str, Sequence[StatementNode]],
    rationale_by_target: Mapping[str, str],
) -> tuple[list[FactNode], list[GraphEdge]]:
    facts: list[FactNode] = []
    fact_edges: list[GraphEdge] = []
    consumed: set[str] = set()

    for sid in sorted(ctx.statements_by_id):
        if sid in consumed:
            continue
        st = ctx.statements_by_id[sid]
        peers = sorted({sid, *corroborated.get(sid, set())})
        contestors = list(contesting_by_target.get(sid, ()))
        is_trace = st.evidential_basis == "direct_trace" or ctx.doc_is_trace.get(
            st.doc_sha256, False
        )
        if len(peers) == 1 and not contestors and not is_trace and len(ctx.graphs) > 1:
            continue

        consumed.update(peers)
        cluster_stmts = tuple(ctx.statements_by_id[p] for p in peers)
        req_scopes = tuple(dict.fromkeys(sc for p in peers for sc in ctx.scopes_by_stmt.get(p, ())))
        extra_scopes = tuple(
            dict.fromkeys(sc for c in contestors for sc in ctx.scopes_by_stmt.get(c.node_id, ()))
        )
        all_scopes = tuple(dict.fromkeys((*req_scopes, *extra_scopes)))

        doc_Level_roots = {cs.doc_sha256 for cs in cluster_stmts}
        contracted = contract_root_witnesses(peers, ctx.citation_pairs)
        witness_count = min(len(doc_Level_roots), len(contracted))
        rationale = rationale_by_target.get(
            sid,
            f"Vetted across {witness_count} independent root witness(es).",
        )
        fact, f_edges = promote_cluster_to_fact(
            supporting_statements=cluster_stmts,
            required_scopes=req_scopes,
            inherited_scopes=all_scopes,
            root_witness_count=witness_count,
            vetting_rationale=rationale,
            has_undefeated_rebuttal_or_undercut=bool(contestors),
            has_primary_operational_trace=is_trace,
            all_sources_retracted=False,
            contesting_statements=tuple(contestors),
        )
        facts.append(fact)
        fact_edges.extend(f_edges)
    return facts, fact_edges


@jezz_callable
async def correlate_corpus_graphs(
    config: CorpusCorrelatorConfig,
    *,
    doc_sha256s: DocSha256Seq,
    corpus_graph: GuardedCorpusGraph,
    blocking_index: GuardedBlockingIndex | None = None,
    adjudicator: GuardedClusterAdjudicator | None = None,
) -> CorpusCorrelationReport:
    """Fuse entities, contract citation DAGs, adjudicate claims, and commit G_Sigma via CAS."""
    active_adj: ClusterAdjudicatorPort = (
        adjudicator if adjudicator is not None else DeterministicRuleClusterAdjudicator()
    )
    ns = config.graph_namespace
    ctx, same_entity_edges = _load_corpus_context(ns, doc_sha256s, corpus_graph)
    blocked_pairs = _block_cross_doc_statement_pairs(
        ctx,
        ns,
        config.top_k_candidates,
        blocking_index,
    )
    cross_edges, corroborated, contesting, rationales = await _adjudicate_blocked_pairs(
        blocked_pairs,
        active_adj,
    )
    facts, fact_edges = _promote_corpus_facts(ctx, corroborated, contesting, rationales)

    unique_edges_by_id = {e.edge_id: e for e in (*same_entity_edges, *cross_edges, *fact_edges)}
    ordered_overlay_edges = tuple(unique_edges_by_id[k] for k in sorted(unique_edges_by_id))
    ordered_facts = tuple(sorted(facts, key=lambda f: f.node_id))

    vertex_records = tuple(dehydrate_graph_node(f, ns) for f in ordered_facts)
    edge_records = tuple(dehydrate_graph_edge(e, ns) for e in ordered_overlay_edges)
    expected_ver = corpus_graph.get_overlay_version(ns)
    now_ms = max(0, int(time.time() * 1000))
    new_ver = corpus_graph.upsert_overlay_batch_cas(
        ns,
        vertex_records,
        edge_records,
        expected_version=expected_ver,
        updated_at_epoch_ms=now_ms,
    )
    return CorpusCorrelationReport(
        graph_namespace=ns,
        correlated_doc_count=len(ctx.graphs),
        overlay_version=new_ver,
        promoted_facts=ordered_facts,
        overlay_edges=ordered_overlay_edges,
    )
