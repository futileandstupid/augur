"""Unit and Hypothesis property tests for ``augur.domain`` graph algebra and outline renderer."""

import ast
from pathlib import Path
from typing import Final

import icontract
import pytest
from bedrock.domain import ProvenanceSpan
from bedrock.index import LanceHybridIndex
from bedrock.local import LocalCasArtifactLake
from hypothesis import given, settings
from hypothesis import strategies as st
from jezz.guards import ContainedPath
from pydantic import TypeAdapter, ValidationError

from augur.domain import (
    ActorNode,
    ArtifactSourceClass,
    BasisPointsInt,
    CompiledDocumentGraph,
    CorpusCorrelationReport,
    CrucibleBenchmarkReport,
    CrucibleDocumentMetrics,
    EdgeKind,
    EventNode,
    FactNode,
    FactSubtype,
    GraphEdge,
    GraphNode,
    NodeKind,
    ReferentNode,
    ScopeNode,
    SectionNode,
    StatementNode,
    TemporalNode,
    VertexBlockingIndexPort,
    classify_fact_subtype,
    classify_fact_subtype_rank,
    compute_outline_compression_bps,
    dehydrate_document_graph,
    dehydrate_graph_edge,
    dehydrate_graph_node,
    derive_graph_edge_id,
    derive_graph_node_id,
    fact_subtype_from_rank,
    fact_subtype_to_rank,
    hydrate_document_graph,
    hydrate_graph_edge,
    hydrate_graph_node,
    is_discriminative_backpatch_feature,
    render_crucible_benchmark_markdown,
    render_document_outline,
)

_DOC_A_SHA: Final[str] = "a" * 64
_DOC_B_SHA: Final[str] = "b" * 64
_DOC_A_URI: Final[str] = f"cas://sha256/{_DOC_A_SHA}"
_DOC_B_URI: Final[str] = f"cas://sha256/{_DOC_B_SHA}"
_BANNED_DOMAIN_ROOTS: Final[frozenset[str]] = frozenset(
    {"pydantic_ai", "pydantic_ai_harness", "httpx", "mcp"}
)

_SAFE_TOKEN_ST: Final[st.SearchStrategy[str]] = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _-.:/()",
    min_size=4,
    max_size=48,
).filter(lambda s: len(s.strip()) >= 3 and s == s.strip())


def _span(
    start: int = 0,
    end: int = 64,
    *,
    sha: str = _DOC_A_SHA,
    uri: str = _DOC_A_URI,
) -> ProvenanceSpan:
    return ProvenanceSpan(
        artifact_uri=uri,
        artifact_sha256=sha,
        start_byte=start,
        end_byte=end,
    )


def _imported_module_names(node: ast.AST) -> tuple[str, ...]:
    if isinstance(node, ast.Import):
        return tuple(alias.name for alias in node.names)
    if isinstance(node, ast.ImportFrom) and node.module is not None:
        return (node.module,)
    return ()


def _collect_forbidden_domain_imports(domain_dir: Path) -> list[str]:
    found: list[str] = []
    for py_file in sorted(domain_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=py_file.name)
        found.extend(
            f"{py_file.name}:{mod}"
            for node in ast.walk(tree)
            for mod in _imported_module_names(node)
            if mod.split(".", maxsplit=1)[0] in _BANNED_DOMAIN_ROOTS
        )
    return found


def test_domain_zero_agent_runtime_imports_and_closed_cardinalities() -> None:
    """augur.domain contains 0 agent-runtime imports and closed 8-node/16-edge enums."""
    repo_root = Path(__file__).resolve().parents[1]
    domain_dir = ContainedPath.from_parts(repo_root, "src/augur/domain").resolved_path
    assert _collect_forbidden_domain_imports(domain_dir) == []
    assert len(NodeKind) == 8
    assert len(EdgeKind) == 16
    assert len(ArtifactSourceClass) == 6
    assert len(FactSubtype) == 5


def test_vertex_blocking_index_port_satisfied_by_lance_hybrid_index(tmp_path: Path) -> None:
    """LanceHybridIndex structurally satisfies @runtime_checkable VertexBlockingIndexPort."""
    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "lake"))
    index = LanceHybridIndex(ContainedPath.from_parts(tmp_path, "lance"), artifact_lake=lake)
    assert isinstance(index, VertexBlockingIndexPort)


def test_temporal_and_fact_node_domain_invariants() -> None:
    """TemporalNode enforces ISO start <= end and FactNode enforces doc_sha256 is None."""
    tid = derive_graph_node_id(
        kind=NodeKind.TEMPORAL,
        subtype="bounded_interval",
        canonical_key="2025..2023",
        doc_sha256=_DOC_A_SHA,
    )
    with pytest.raises(ValidationError):
        TemporalNode(
            node_id=tid,
            doc_sha256=_DOC_A_SHA,
            subtype="bounded_interval",
            iso_start="2025-05-01",
            iso_end="2023-05-01",
            granularity="day",
            raw_token="May 2025 to May 2023",
            provenance_spans=(_span(),),
        )

    fid = derive_graph_node_id(
        kind=NodeKind.FACT,
        subtype="vetted_consensus",
        canonical_key="corroborated fact",
        doc_sha256=None,
    )
    fact = FactNode(
        node_id=fid,
        subtype=FactSubtype.VETTED_CONSENSUS,
        canonical_outline="Corroborated multi-witness empirical fact",
        independent_root_witness_count=2,
        supporting_artifact_count=2,
        vetting_rationale="Two independent primary witnesses.",
        provenance_spans=(
            _span(0, 32, sha=_DOC_A_SHA, uri=_DOC_A_URI),
            _span(0, 32, sha=_DOC_B_SHA, uri=_DOC_B_URI),
        ),
    )
    assert fact.doc_sha256 is None


def _build_node_variant(variant_idx: int, label: str, aux: str) -> GraphNode:
    sp = (_span(10, 90),)
    if variant_idx == 0:
        nid = derive_graph_node_id(
            kind="section",
            subtype="findings",
            canonical_key=label,
            doc_sha256=_DOC_A_SHA,
        )
        return SectionNode(
            node_id=nid,
            doc_sha256=_DOC_A_SHA,
            subtype="findings",
            heading=label,
            depth=1,
            ordinal=2,
            artifact_class=ArtifactSourceClass.PEER_REVIEWED_STUDY,
            provenance_spans=sp,
        )
    if variant_idx == 1:
        nid = derive_graph_node_id(
            kind="actor",
            subtype="government_body",
            canonical_key=label,
            doc_sha256=_DOC_A_SHA,
        )
        return ActorNode(
            node_id=nid,
            doc_sha256=_DOC_A_SHA,
            subtype="government_body",
            canonical_name=label,
            aliases=(aux,),
            external_ids=(f"ext:{aux.lower().replace(' ', '-')[:24]}",),
            authorial_role="quoted_subject",
            provenance_spans=sp,
        )
    if variant_idx == 2:
        nid = derive_graph_node_id(
            kind="referent",
            subtype="metric_quantity",
            canonical_key=label,
            doc_sha256=_DOC_A_SHA,
        )
        return ReferentNode(
            node_id=nid,
            doc_sha256=_DOC_A_SHA,
            subtype="metric_quantity",
            canonical_name=label,
            aliases=(aux,),
            identifiers=(f"id:{aux.lower().replace(' ', '-')[:24]}",),
            quantity_value="670",
            quantity_unit="hp",
            provenance_spans=sp,
        )
    if variant_idx == 3:
        nid = derive_graph_node_id(
            kind="temporal",
            subtype="bounded_interval",
            canonical_key=label,
            doc_sha256=_DOC_A_SHA,
        )
        return TemporalNode(
            node_id=nid,
            doc_sha256=_DOC_A_SHA,
            subtype="bounded_interval",
            iso_start="2020",
            iso_end="2024",
            granularity="year",
            raw_token=label,
            provenance_spans=sp,
        )
    return _build_claim_or_fact_variant(variant_idx, label, aux, sp)


def _build_claim_or_fact_variant(
    variant_idx: int,
    label: str,
    aux: str,
    sp: tuple[ProvenanceSpan, ...],
) -> GraphNode:
    if variant_idx == 4:
        nid = derive_graph_node_id(
            kind="event",
            subtype="measurement",
            canonical_key=label,
            doc_sha256=_DOC_A_SHA,
        )
        return EventNode(
            node_id=nid,
            doc_sha256=_DOC_A_SHA,
            subtype="measurement",
            outline_verb_phrase=label,
            polarity="occurred",
            provenance_spans=sp,
        )
    if variant_idx == 5:
        nid = derive_graph_node_id(
            kind="statement",
            subtype="normative_requirement",
            canonical_key=label,
            doc_sha256=_DOC_A_SHA,
        )
        return StatementNode(
            node_id=nid,
            doc_sha256=_DOC_A_SHA,
            subtype="normative_requirement",
            outline_clause=label,
            polarity="negative",
            evidential_basis="deductive",
            modality_bps=9500,
            verbatim_quote=aux,
            provenance_spans=sp,
        )
    if variant_idx == 6:
        nid = derive_graph_node_id(
            kind="scope",
            subtype="exception_unless",
            canonical_key=label,
            doc_sha256=_DOC_A_SHA,
        )
        return ScopeNode(
            node_id=nid,
            doc_sha256=_DOC_A_SHA,
            subtype="exception_unless",
            constraint_outline=label,
            provenance_spans=sp,
        )
    nid = derive_graph_node_id(
        kind="fact",
        subtype="contested_dispute",
        canonical_key=label,
        doc_sha256=None,
    )
    return FactNode(
        node_id=nid,
        subtype=FactSubtype.CONTESTED_DISPUTE,
        canonical_outline=label,
        independent_root_witness_count=2,
        supporting_artifact_count=2,
        vetting_rationale=aux,
        provenance_spans=(
            _span(0, 40, sha=_DOC_A_SHA, uri=_DOC_A_URI),
            _span(5, 45, sha=_DOC_B_SHA, uri=_DOC_B_URI),
        ),
    )


@settings(max_examples=60)
@given(
    variant_idx=st.integers(min_value=0, max_value=7),
    label=_SAFE_TOKEN_ST,
    aux=_SAFE_TOKEN_ST,
    edge_kind=st.sampled_from(tuple(EdgeKind)),
)
def test_graph_node_and_edge_bedrock_bijection_property(
    variant_idx: int,
    label: str,
    aux: str,
    edge_kind: EdgeKind,
) -> None:
    """Lossless round-trip bijection holds across all 8 GraphNodes and 16 EdgeKinds."""
    node = _build_node_variant(variant_idx, label, aux)
    vertex_rec = dehydrate_graph_node(node, "augur_prop_ns")
    restored_node = hydrate_graph_node(vertex_rec)
    assert restored_node == node

    other_id = derive_graph_node_id(
        kind="referent",
        subtype="concept",
        canonical_key=f"target:{aux}",
        doc_sha256=_DOC_A_SHA,
    )
    alt_id = derive_graph_node_id(
        kind="actor",
        subtype="person",
        canonical_key="alt",
        doc_sha256=_DOC_A_SHA,
    )
    src_id = node.node_id
    dst_id = other_id if other_id != src_id else alt_id
    doc_sha = None if variant_idx == 7 else _DOC_A_SHA
    eid = derive_graph_edge_id(
        source_id=src_id,
        target_id=dst_id,
        edge_kind=edge_kind,
        edge_role="primary_role",
        doc_sha256=doc_sha,
    )
    edge = GraphEdge(
        edge_id=eid,
        source_id=src_id,
        target_id=dst_id,
        edge_kind=edge_kind,
        edge_role="primary_role",
        doc_sha256=doc_sha,
    )
    edge_rec = dehydrate_graph_edge(edge, "augur_prop_ns")
    assert hydrate_graph_edge(edge_rec) == edge


def _expected_fact_subtype(
    witnesses: int,
    rebutted: bool,
    primary_trace: bool,
    retracted: bool,
) -> FactSubtype:
    if retracted:
        return FactSubtype.REFUTED_OR_RETRACTED
    if rebutted:
        return FactSubtype.CONTESTED_DISPUTE
    if witnesses >= 2:
        return FactSubtype.VETTED_CONSENSUS
    if primary_trace and witnesses == 1:
        return FactSubtype.PRIMARY_TRACE_VERIFIED
    if witnesses == 1:
        return FactSubtype.SINGLE_SOURCE_UNCORROBORATED
    return FactSubtype.REFUTED_OR_RETRACTED


@settings(max_examples=100)
@given(
    witnesses=st.integers(min_value=-5, max_value=25),
    rebutted=st.booleans(),
    primary_trace=st.booleans(),
    retracted=st.booleans(),
)
def test_classify_fact_subtype_rank_bounds_and_vetted_consensus_property(
    witnesses: int,
    rebutted: bool,
    primary_trace: bool,
    retracted: bool,
) -> None:
    """classify_fact_subtype_rank maps bijectively into 0..4 and guards vetted_consensus."""
    rank = classify_fact_subtype_rank(witnesses, rebutted, primary_trace, retracted)
    assert 0 <= rank <= 4
    subtype = fact_subtype_from_rank(rank)
    assert fact_subtype_to_rank(subtype) == rank
    assert classify_fact_subtype(witnesses, rebutted, primary_trace, retracted) == subtype
    if witnesses < 2 or rebutted or retracted:
        assert subtype != FactSubtype.VETTED_CONSENSUS
        assert rank != 4
    assert subtype == _expected_fact_subtype(witnesses, rebutted, primary_trace, retracted)


def _build_valid_minimal_document_graph() -> CompiledDocumentGraph:
    root_id = derive_graph_node_id(
        kind="section",
        subtype="document_root",
        canonical_key="root",
        doc_sha256=_DOC_A_SHA,
    )
    sec_id = derive_graph_node_id(
        kind="section",
        subtype="findings",
        canonical_key="sec1",
        doc_sha256=_DOC_A_SHA,
    )
    act_id = derive_graph_node_id(
        kind="actor",
        subtype="corporation",
        canonical_key="GM",
        doc_sha256=_DOC_A_SHA,
    )
    ref_id = derive_graph_node_id(
        kind="referent",
        subtype="vehicle_or_machine",
        canonical_key="LT6",
        doc_sha256=_DOC_A_SHA,
    )
    tmp_id = derive_graph_node_id(
        kind="temporal",
        subtype="instant",
        canonical_key="2023",
        doc_sha256=_DOC_A_SHA,
    )
    scp_id = derive_graph_node_id(
        kind="scope",
        subtype="precondition_if",
        canonical_key="if oil >= 68C",
        doc_sha256=_DOC_A_SHA,
    )
    stm_id = derive_graph_node_id(
        kind="statement",
        subtype="empirical_assertion",
        canonical_key="LT6 peaks at 670 hp",
        doc_sha256=_DOC_A_SHA,
    )

    nodes: tuple[GraphNode, ...] = (
        SectionNode(
            node_id=root_id,
            doc_sha256=_DOC_A_SHA,
            subtype="document_root",
            heading="LT6 Spec",
            depth=0,
            ordinal=0,
            artifact_class=ArtifactSourceClass.VENDOR_CLAIM,
            provenance_spans=(_span(0, 200),),
        ),
        SectionNode(
            node_id=sec_id,
            doc_sha256=_DOC_A_SHA,
            subtype="findings",
            heading="Dyno Output",
            depth=1,
            ordinal=1,
            artifact_class=ArtifactSourceClass.VENDOR_CLAIM,
            provenance_spans=(_span(20, 180),),
        ),
        ActorNode(
            node_id=act_id,
            doc_sha256=_DOC_A_SHA,
            subtype="corporation",
            canonical_name="General Motors",
            authorial_role="author",
            provenance_spans=(_span(25, 45),),
        ),
        ReferentNode(
            node_id=ref_id,
            doc_sha256=_DOC_A_SHA,
            subtype="vehicle_or_machine",
            canonical_name="LT6 5.5L V8",
            quantity_value="670",
            quantity_unit="hp",
            provenance_spans=(_span(50, 80),),
        ),
        TemporalNode(
            node_id=tmp_id,
            doc_sha256=_DOC_A_SHA,
            subtype="instant",
            iso_start="2023",
            iso_end="2023",
            granularity="year",
            raw_token="2023",
            provenance_spans=(_span(82, 86),),
        ),
        StatementNode(
            node_id=stm_id,
            doc_sha256=_DOC_A_SHA,
            subtype="empirical_assertion",
            outline_clause="LT6 5.5L V8 delivers 670 hp @ 8400 rpm",
            evidential_basis="first_party",
            provenance_spans=(_span(50, 140),),
        ),
        ScopeNode(
            node_id=scp_id,
            doc_sha256=_DOC_A_SHA,
            subtype="precondition_if",
            constraint_outline="if oil temperature >= 68 degrees Celsius",
            provenance_spans=(_span(141, 178),),
        ),
    )
    edge_specs = (
        (root_id, sec_id, EdgeKind.CONTAINS_SECTION),
        (sec_id, stm_id, EdgeKind.CONTAINS_ITEM),
        (stm_id, act_id, EdgeKind.ASSERTED_BY),
        (stm_id, ref_id, EdgeKind.ABOUT_REFERENT),
        (stm_id, tmp_id, EdgeKind.AT_TIME),
        (stm_id, scp_id, EdgeKind.SCOPED_BY),
    )
    built_edges = tuple(
        GraphEdge(
            edge_id=derive_graph_edge_id(
                source_id=src,
                target_id=dst,
                edge_kind=kind,
                doc_sha256=_DOC_A_SHA,
            ),
            source_id=src,
            target_id=dst,
            edge_kind=kind,
            doc_sha256=_DOC_A_SHA,
        )
        for src, dst, kind in edge_specs
    )
    return CompiledDocumentGraph(
        graph_namespace="augur_test",
        doc_sha256=_DOC_A_SHA,
        nodes=nodes,
        edges=built_edges,
    )


def test_compiled_document_graph_subgraph_roundtrip_and_outline_rendering() -> None:
    """CompiledDocumentGraph round-trips through StoredDocumentSubgraph and renders identically."""
    graph = _build_valid_minimal_document_graph()
    stored = dehydrate_document_graph(graph)
    rehydrated = hydrate_document_graph(stored)
    assert rehydrated == graph

    outline_from_compiled = render_document_outline(graph)
    outline_from_stored = render_document_outline(stored)
    assert outline_from_compiled == outline_from_stored
    assert "LT6 Spec" in outline_from_compiled
    assert "Dyno Output" in outline_from_compiled
    assert "[statement:empirical_assertion]" in outline_from_compiled
    assert "[scope:precondition_if]" in outline_from_compiled
    assert "General Motors" in outline_from_compiled
    assert "2023" in outline_from_compiled


def test_compiled_document_graph_rejects_orphan_scope_and_unreachable_statement() -> None:
    """CompiledDocumentGraph fails closed on orphan ScopeNodes or unreachable StatementNodes."""
    valid = _build_valid_minimal_document_graph()
    no_scope_edges = tuple(e for e in valid.edges if e.edge_kind != EdgeKind.SCOPED_BY)
    with pytest.raises(ValidationError, match="orphan"):
        CompiledDocumentGraph(
            graph_namespace=valid.graph_namespace,
            doc_sha256=valid.doc_sha256,
            nodes=valid.nodes,
            edges=no_scope_edges,
        )

    no_item_edges = tuple(e for e in valid.edges if e.edge_kind != EdgeKind.CONTAINS_ITEM)
    with pytest.raises(ValidationError, match="reachable"):
        CompiledDocumentGraph(
            graph_namespace=valid.graph_namespace,
            doc_sha256=valid.doc_sha256,
            nodes=valid.nodes,
            edges=no_item_edges,
        )


@settings(max_examples=120)
@given(
    raw_byte_len=st.integers(min_value=1, max_value=16_777_216),
    outline_byte_len=st.integers(min_value=0, max_value=16_777_216),
)
def test_compute_outline_compression_bps_bounds_and_parity_property(
    raw_byte_len: int,
    outline_byte_len: int,
) -> None:
    """compute_outline_compression_bps matches Z3 formula and clamps into [0, 10000]."""
    bps = compute_outline_compression_bps(raw_byte_len, outline_byte_len)
    expected = min(10_000, (outline_byte_len * 10_000) // raw_byte_len)
    assert 0 <= bps <= 10_000
    assert bps == expected
    if outline_byte_len == 0:
        assert bps == 0
    if outline_byte_len >= raw_byte_len:
        assert bps == 10_000
    if outline_byte_len < 16_777_216:
        assert compute_outline_compression_bps(raw_byte_len, outline_byte_len + 1) >= bps


def test_crucible_telemetry_schemas_frozen_and_markdown_rendering() -> None:
    """CrucibleDocumentMetrics and CrucibleBenchmarkReport round-trip and render Markdown."""
    bps_adapter: TypeAdapter[BasisPointsInt] = TypeAdapter(BasisPointsInt)
    assert bps_adapter.validate_python(compute_outline_compression_bps(1000, 250)) == 2500
    assert compute_outline_compression_bps(1000, 0) == 0
    assert compute_outline_compression_bps(1000, 1500) == 10_000
    with pytest.raises((ValidationError, icontract.ViolationError)):
        _ = compute_outline_compression_bps(0, 100)
    with pytest.raises((ValidationError, icontract.ViolationError)):
        _ = compute_outline_compression_bps(16_777_217, 100)

    fid = derive_graph_node_id(
        kind="fact",
        subtype="vetted_consensus",
        canonical_key="bench-fact",
        doc_sha256=None,
    )
    fact = FactNode(
        node_id=fid,
        subtype=FactSubtype.VETTED_CONSENSUS,
        canonical_outline="Corroborated Form 990 donor nondisclosure across witnesses",
        independent_root_witness_count=2,
        supporting_artifact_count=2,
        vetting_rationale="Independent documents corroborate Form 990 nondisclosure.",
        provenance_spans=(_span(0, 32),),
    )
    doc_m = CrucibleDocumentMetrics(
        doc_id="DOC-02",
        doc_sha256=_DOC_A_SHA,
        raw_bytes=19_717,
        outline_bytes=4_929,
        outline_compression_bps=compute_outline_compression_bps(19_717, 4_929),
        window_count=5,
        retry_count=1,
        node_counts_by_kind={"section": 6, "statement": 18},
        edge_counts_by_kind={"contains_item": 18, "scoped_by": 4},
        backpatched_scope_edges=2,
    )
    corr = CorpusCorrelationReport(
        graph_namespace="augur_crucible",
        correlated_doc_count=2,
        overlay_version=1,
        promoted_facts=(fact,),
        overlay_edges=(),
    )
    report = CrucibleBenchmarkReport(
        graph_namespace="augur_crucible",
        extractor_mode="pydantic_ai:google:gemini-3.8-flash",
        adjudicator_mode="pydantic_ai:anthropic:claude-sonnet-4-6",
        documents=(doc_m,),
        correlation_report=corr,
        mean_compression_bps=doc_m.outline_compression_bps,
        total_window_retries=1,
    )
    assert CrucibleBenchmarkReport.model_validate_json(report.model_dump_json()) == report
    md = render_crucible_benchmark_markdown(report)
    assert "DOC-02" in md
    assert str(doc_m.outline_compression_bps) in md
    assert "vetted_consensus" in md


@settings(max_examples=100)
@given(
    total_stmts=st.integers(min_value=1, max_value=100_000),
    freq_seed=st.integers(min_value=1, max_value=100_000),
)
def test_is_discriminative_backpatch_feature_property(
    total_stmts: int,
    freq_seed: int,
) -> None:
    """is_discriminative_backpatch_feature matches Z3 threshold over 1 <= freq <= total."""
    freq = min(total_stmts, freq_seed)
    expected = freq <= 2 or (freq * 100 <= total_stmts * 35)
    assert is_discriminative_backpatch_feature(freq, total_stmts) is expected


def _build_shared_scope_and_echo_graph() -> CompiledDocumentGraph:
    base = _build_valid_minimal_document_graph()
    sec = next(n for n in base.nodes if isinstance(n, SectionNode) and n.depth == 1)
    root = next(n for n in base.nodes if isinstance(n, SectionNode) and n.depth == 0)
    scp = next(n for n in base.nodes if isinstance(n, ScopeNode))
    stm2_id = derive_graph_node_id(
        kind="statement",
        subtype="empirical_assertion",
        canonical_key="stm2-shared-scope",
        doc_sha256=_DOC_A_SHA,
    )
    bib_id = derive_graph_node_id(
        kind="section",
        subtype="bibliography",
        canonical_key="empty-bib",
        doc_sha256=_DOC_A_SHA,
    )
    stm2 = StatementNode(
        node_id=stm2_id,
        doc_sha256=_DOC_A_SHA,
        subtype="empirical_assertion",
        outline_clause="General Motors LT6 5.5L V8 sustains 8600 rpm in 2023",
        provenance_spans=(_span(140, 179),),
    )
    bib_sec = SectionNode(
        node_id=bib_id,
        doc_sha256=_DOC_A_SHA,
        subtype="bibliography",
        heading="References",
        depth=1,
        ordinal=2,
        artifact_class=ArtifactSourceClass.VENDOR_CLAIM,
        provenance_spans=(_span(181, 199),),
    )
    extra_edges = tuple(
        GraphEdge(
            edge_id=derive_graph_edge_id(
                source_id=s_id,
                target_id=t_id,
                edge_kind=e_kind,
                doc_sha256=_DOC_A_SHA,
            ),
            source_id=s_id,
            target_id=t_id,
            edge_kind=e_kind,
            doc_sha256=_DOC_A_SHA,
        )
        for s_id, t_id, e_kind in (
            (root.node_id, bib_id, EdgeKind.CONTAINS_SECTION),
            (sec.node_id, stm2_id, EdgeKind.CONTAINS_ITEM),
            (stm2_id, scp.node_id, EdgeKind.SCOPED_BY),
        )
    )
    return CompiledDocumentGraph(
        graph_namespace="augur_test",
        doc_sha256=_DOC_A_SHA,
        nodes=(*base.nodes, stm2, bib_sec),
        edges=(*base.edges, *extra_edges),
    )


def test_is_discriminative_backpatch_feature_and_scope_ref_deduplication() -> None:
    """render_document_outline omits echoed entities, deduplicates (S1) scopes, and skips bib."""
    graph = _build_shared_scope_and_echo_graph()
    rendered = render_document_outline(graph)
    assert "LT6 5.5L V8 (670 hp)" not in rendered
    assert rendered.count("if oil temperature >= 68 degrees Celsius") == 1
    assert "(S1)" in rendered
    assert "[scope_ref: S1]" in rendered
    assert "[section:bibliography]" not in rendered
