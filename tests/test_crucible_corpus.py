"""Hermetic 5-document crucible suite verifying compilation, checkpoint resume, and correlation."""

import asyncio
from pathlib import Path

import pytest
from bedrock.domain import compute_sha256_hex, serialize_canonical_subgraph
from bedrock.index import LanceHybridIndex
from bedrock.local import LocalCasArtifactLake, LocalSqliteCorpusGraph, LocalSqliteStateStore
from jezz.guards import ContainedPath, read_bounded_text
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from augur.compiler import (
    CompilerWindowInput,
    CorpusCorrelatorConfig,
    CrucibleBenchmarkConfig,
    DeterministicRuleClusterAdjudicator,
    DeterministicRuleWindowExtractor,
    WindowExtractionDraft,
    compile_and_persist_document,
    compile_document_windows,
    correlate_corpus_graphs,
    link_document_graph,
    resolve_builtin_crucible_corpus_dir,
    run_crucible_benchmark,
    segment_document_spine,
)
from augur.domain import (
    EdgeKind,
    FactSubtype,
    ReferentNode,
    ScopeNode,
    StatementNode,
    dehydrate_document_graph,
    render_crucible_benchmark_markdown,
    render_document_outline,
)


def _load_crucible_bytes(filename: str) -> bytes:
    fixtures_dir = ContainedPath.from_parts(
        Path(__file__).resolve().parent,
        "fixtures/crucible",
    ).resolved_path
    file_cp = ContainedPath.from_parts(fixtures_dir, filename)
    return read_bounded_text(file_cp).encode("utf-8")


class _InterruptAfterTwoWindowsExtractor:
    """Test double simulating mid-Pass-2 crash after sealing 2 window checkpoints."""

    def __init__(self, inner: DeterministicRuleWindowExtractor) -> None:
        self._inner = inner
        self.calls: int = 0

    async def extract_window(self, window: CompilerWindowInput) -> WindowExtractionDraft:
        self.calls += 1
        if self.calls > 2:
            msg = "Simulated mid-Pass-2 interruption after 2 windows"
            raise RuntimeError(msg)
        return await self._inner.extract_window(window)


class _CountingExtractor:
    """Wrapper recording actual window extraction invocations on resume."""

    def __init__(self, inner: DeterministicRuleWindowExtractor) -> None:
        self._inner = inner
        self.calls: int = 0

    async def extract_window(self, window: CompilerWindowInput) -> WindowExtractionDraft:
        self.calls += 1
        return await self._inner.extract_window(window)


async def test_doc01_corvette_z06_lt6_part_of_hierarchy_and_scopes(tmp_path: Path) -> None:
    """DOC-01 compiles LT6 PART_OF components, power/redline/g-load metrics, and scopes."""
    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "lake"))
    index = LanceHybridIndex(ContainedPath.from_parts(tmp_path, "lance"), artifact_lake=lake)
    state = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "state.db"))
    graph_store = LocalSqliteCorpusGraph(ContainedPath.from_parts(tmp_path, "state.db"), lake)

    raw = _load_crucible_bytes("doc01_corvette_z06_lt6.md")
    graph, _ = await compile_and_persist_document(
        raw,
        graph_namespace="crucible",
        artifact_lake=lake,
        state_store=state,
        corpus_graph=graph_store,
        blocking_index=index,
    )
    part_of_edges = [e for e in graph.edges if e.edge_kind == EdgeKind.PART_OF]
    assert len(part_of_edges) >= 5
    ref_names = " | ".join(
        n.canonical_name.lower() for n in graph.nodes if isinstance(n, ReferentNode)
    )
    for expected_part in (
        "flat-plane crankshaft",
        "titanium connecting rods",
        "forged aluminum pistons",
        "finger followers",
        "87mm throttle bodies",
        "dry-sump",
    ):
        assert expected_part in ref_names

    outline = render_document_outline(graph)
    assert "670 hp" in outline
    assert "460 lb-ft" in outline
    assert "8600 rpm" in outline
    assert "1.2g" in outline
    assert "[scope:" in outline


async def test_doc02_rfc9000_checkpoint_resume_digest_identity_and_backpatching(
    tmp_path: Path,
) -> None:
    """DOC-02 (>15 KB) resumes mid-Pass-2 interruption to byte-identical subgraph SHA-256."""
    raw = _load_crucible_bytes("doc02_rfc9000_quic.txt")
    assert len(raw) > 15_360
    sha = compute_sha256_hex(raw)
    uri = f"cas://sha256/{sha}"
    spine = segment_document_spine(raw, artifact_uri=uri, doc_sha256=sha)
    base_extractor = DeterministicRuleWindowExtractor()

    clean_state = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "clean_state.db"))
    full_counter = _CountingExtractor(base_extractor)
    clean_batches = await compile_document_windows(
        spine,
        raw,
        state_store=clean_state,
        extractor=full_counter,
    )
    total_windows = full_counter.calls
    assert total_windows >= 4
    clean_graph = link_document_graph(spine, clean_batches, graph_namespace="crucible_rfc")
    clean_canonical = serialize_canonical_subgraph(dehydrate_document_graph(clean_graph))

    resumed_state = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "resume_state.db"))
    crashing = _InterruptAfterTwoWindowsExtractor(base_extractor)
    with pytest.raises(RuntimeError, match="Simulated mid-Pass-2 interruption"):
        await compile_document_windows(
            spine,
            raw,
            state_store=resumed_state,
            extractor=crashing,
        )

    resuming_counter = _CountingExtractor(base_extractor)
    resumed_batches = await compile_document_windows(
        spine,
        raw,
        state_store=resumed_state,
        extractor=resuming_counter,
    )
    assert resuming_counter.calls == total_windows - 2
    resumed_graph = link_document_graph(spine, resumed_batches, graph_namespace="crucible_rfc")
    resumed_canonical = serialize_canonical_subgraph(dehydrate_document_graph(resumed_graph))
    assert compute_sha256_hex(resumed_canonical) == compute_sha256_hex(clean_canonical)

    backpatched = [
        e
        for e in resumed_graph.edges
        if e.edge_kind == EdgeKind.SCOPED_BY and e.edge_role == "backpatched_caveat"
    ]
    assert len(backpatched) >= 1


async def test_doc04_arxiv_hallucinated_citations_warrant_and_metrics(tmp_path: Path) -> None:
    """DOC-04 extracts arXiv/DOI metadata, typo-baseline warrant, 128,193 & 46% metrics."""
    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "lake"))
    index = LanceHybridIndex(ContainedPath.from_parts(tmp_path, "lance"), artifact_lake=lake)
    state = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "state.db"))
    graph_store = LocalSqliteCorpusGraph(ContainedPath.from_parts(tmp_path, "state.db"), lake)

    raw = _load_crucible_bytes("doc04_arxiv_2605_07723_hallucinated_citations.md")
    graph, _ = await compile_and_persist_document(
        raw,
        graph_namespace="crucible",
        artifact_lake=lake,
        state_store=state,
        corpus_graph=graph_store,
        blocking_index=index,
    )
    scopes = [n for n in graph.nodes if isinstance(n, ScopeNode)]
    assert any(s.subtype == "methodological_warrant" for s in scopes)
    assert any(s.subtype == "limitation" for s in scopes)
    outline = render_document_outline(graph)
    assert "128,193" in outline
    assert "46%" in outline


async def test_crucible_five_document_compilation_and_dark_money_correlation(
    tmp_path: Path,
) -> None:
    """DOC-03 <-> DOC-05 correlation fuses 501(c)(4)/IRS/FEC and undercuts <50% shorthand."""
    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "lake"))
    index = LanceHybridIndex(ContainedPath.from_parts(tmp_path, "lance"), artifact_lake=lake)
    state = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "state.db"))
    graph_store = LocalSqliteCorpusGraph(ContainedPath.from_parts(tmp_path, "state.db"), lake)

    doc3_graph, _ = await compile_and_persist_document(
        _load_crucible_bytes("doc03_propublica_501c4_dark_money.md"),
        graph_namespace="crucible_dark_money",
        artifact_lake=lake,
        state_store=state,
        corpus_graph=graph_store,
        blocking_index=index,
    )
    assert any(e.edge_kind == EdgeKind.UNDERMINES_PREMISE for e in doc3_graph.edges) or any(
        "no election spending" in n.outline_clause.lower()
        for n in doc3_graph.nodes
        if isinstance(n, StatementNode)
    )

    doc5_graph, _ = await compile_and_persist_document(
        _load_crucible_bytes("doc05_crs_r40183_501c4_campaign_activity.md"),
        graph_namespace="crucible_dark_money",
        artifact_lake=lake,
        state_store=state,
        corpus_graph=graph_store,
        blocking_index=index,
    )

    cfg = CorpusCorrelatorConfig(
        graph_namespace="crucible_dark_money",
        compiler_model="google:gemini-3.8-flash",
        adjudicator_model="anthropic:claude-sonnet-4-6",
    )
    report = await correlate_corpus_graphs(
        cfg,
        doc_sha256s=(doc3_graph.doc_sha256, doc5_graph.doc_sha256),
        corpus_graph=graph_store,
        blocking_index=index,
        adjudicator=DeterministicRuleClusterAdjudicator(),
    )
    assert report.overlay_version == 1
    assert any(e.edge_kind == EdgeKind.SAME_ENTITY_AS for e in report.overlay_edges)
    assert any(
        e.edge_kind in {EdgeKind.UNDERCUTS_WARRANT, EdgeKind.REBUTS_CLAIM}
        for e in report.overlay_edges
    )
    assert any(f.subtype == FactSubtype.CONTESTED_DISPUTE for f in report.promoted_facts)
    assert any(
        f.subtype in {FactSubtype.VETTED_CONSENSUS, FactSubtype.PRIMARY_TRACE_VERIFIED}
        for f in report.promoted_facts
    )
    persisted_facts = graph_store.query_vertices_by_kind("crucible_dark_money", "fact")
    assert len(persisted_facts) == len(report.promoted_facts)


async def test_run_crucible_benchmark_builtin_five_docs_and_custom_dir(tmp_path: Path) -> None:
    """run_crucible_benchmark compiles DOC-01..05, records metrics, and correlates DOC-03/05."""
    builtin_dir = resolve_builtin_crucible_corpus_dir()
    assert builtin_dir.is_dir()
    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "b_lake"))
    index = LanceHybridIndex(ContainedPath.from_parts(tmp_path, "b_lance"), artifact_lake=lake)
    state = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "b_state.db"))
    graph_store = LocalSqliteCorpusGraph(ContainedPath.from_parts(tmp_path, "b_state.db"), lake)

    cfg = CrucibleBenchmarkConfig(graph_namespace="bench_crucible_five")
    report = await run_crucible_benchmark(
        cfg,
        artifact_lake=lake,
        state_store=state,
        corpus_graph=graph_store,
        blocking_index=index,
    )
    assert [d.doc_id for d in report.documents] == [
        "DOC-01",
        "DOC-02",
        "DOC-03",
        "DOC-04",
        "DOC-05",
    ]
    doc2 = next(d for d in report.documents if d.doc_id == "DOC-02")
    assert doc2.window_count >= 4
    assert 1 <= doc2.backpatched_scope_edges <= 16
    assert 0 <= report.mean_compression_bps <= 10_000
    assert report.total_window_retries == 0
    assert report.correlation_report.correlated_doc_count == 2
    assert len(report.correlation_report.promoted_facts) >= 2
    md = render_crucible_benchmark_markdown(report)
    assert "DOC-01" in md and "DOC-05" in md

    custom_dir = ContainedPath.from_parts(tmp_path, "custom_corpus").resolved_path
    custom_dir.mkdir(parents=True, exist_ok=True)
    ContainedPath.from_parts(custom_dir, "alpha.md").resolved_path.write_text(
        "# Alpha\n\n## Findings\n\nProtocol K reduces packet loss by 28% across clusters.\n",
        encoding="utf-8",
    )
    ContainedPath.from_parts(custom_dir, "beta.md").resolved_path.write_text(
        "# Beta\n\n## Findings\n\nProtocol K reduces packet loss by 28% under peak load.\n",
        encoding="utf-8",
    )
    c_lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "c_lake"))
    c_state = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "c_state.db"))
    c_graph = LocalSqliteCorpusGraph(ContainedPath.from_parts(tmp_path, "c_state.db"), c_lake)
    custom_rep = await run_crucible_benchmark(
        CrucibleBenchmarkConfig(graph_namespace="bench_custom"),
        corpus_dir=custom_dir,
        artifact_lake=c_lake,
        state_store=c_state,
        corpus_graph=c_graph,
    )
    assert len(custom_rep.documents) == 2
    assert custom_rep.correlation_report.correlated_doc_count == 2


async def test_run_crucible_benchmark_llm_modes_and_error_guards(tmp_path: Path) -> None:
    """run_crucible_benchmark tracks LLM retries, modes, and fails closed on empty corpus dirs."""
    custom_dir = ContainedPath.from_parts(tmp_path, "llm_corpus").resolved_path
    custom_dir.mkdir(parents=True, exist_ok=True)
    ContainedPath.from_parts(custom_dir, "doc03_a.md").resolved_path.write_text(
        "# A\n\n## Findings\n\nMetric M reached 88% across region east.\n",
        encoding="utf-8",
    )
    ContainedPath.from_parts(custom_dir, "doc05_b.md").resolved_path.write_text(
        "# B\n\n## Findings\n\nMetric M reached 88% across region west.\n",
        encoding="utf-8",
    )
    calls = 0

    def _comp_fn(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        anchor = "missing anchor first pass" if calls == 1 else "Metric M reached 88%"
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "referents": [
                            {
                                "key": "ref-m",
                                "subtype": "concept",
                                "canonical_name": "Metric M",
                                "identifiers": ["metric:m"],
                                "verbatim_anchor": "Metric M",
                            }
                        ],
                        "statements": [
                            {
                                "key": "stmt-m",
                                "subtype": "empirical_assertion",
                                "outline_clause": "Metric M reached 88%",
                                "verbatim_anchor": anchor,
                                "referent_keys": ["ref-m"],
                            }
                        ],
                    },
                )
            ]
        )

    def _adj_fn(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={"relation": "corroborates", "rationale": "Shared Metric M 88%."},
                )
            ]
        )

    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "llm_lake"))
    state = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "llm_state.db"))
    graph_store = LocalSqliteCorpusGraph(ContainedPath.from_parts(tmp_path, "llm_state.db"), lake)
    rep = await run_crucible_benchmark(
        CrucibleBenchmarkConfig(
            graph_namespace="bench_llm",
            compiler_model="google:gemini-3.8-flash",
            adjudicator_model="anthropic:claude-sonnet-4-6",
            use_llm_adjudicator=True,
        ),
        corpus_dir=custom_dir,
        artifact_lake=lake,
        state_store=state,
        corpus_graph=graph_store,
        compiler_model_override=FunctionModel(_comp_fn),
        adjudicator_model_override=FunctionModel(_adj_fn),
    )
    assert rep.extractor_mode == "pydantic_ai:google:gemini-3.8-flash"
    assert rep.adjudicator_mode == "pydantic_ai:anthropic:claude-sonnet-4-6"
    assert rep.total_window_retries == 1

    empty_dir = ContainedPath.from_parts(tmp_path, "empty_corpus").resolved_path
    empty_dir.mkdir(parents=True, exist_ok=True)
    with pytest.raises(ValueError, match="No UTF-8 corpus documents"):
        await run_crucible_benchmark(
            CrucibleBenchmarkConfig(adjudicator_model="google:gemini-3.8-flash"),
            corpus_dir=empty_dir,
            artifact_lake=lake,
            state_store=state,
            corpus_graph=graph_store,
        )
    missing_dir = ContainedPath.from_parts(tmp_path, "missing_corpus").resolved_path
    with pytest.raises(FileNotFoundError):
        await run_crucible_benchmark(
            CrucibleBenchmarkConfig(),
            corpus_dir=missing_dir,
            artifact_lake=lake,
            state_store=state,
            corpus_graph=graph_store,
        )


class _ConcurrencyTrackingExtractor:
    """WindowExtractionPort double tracking peak concurrent in-flight window extractions."""

    def __init__(self, inner: DeterministicRuleWindowExtractor) -> None:
        self._inner = inner
        self._in_flight: int = 0
        self.peak_in_flight: int = 0

    async def extract_window(self, window: CompilerWindowInput) -> WindowExtractionDraft:
        self._in_flight += 1
        self.peak_in_flight = max(self.peak_in_flight, self._in_flight)
        try:
            await asyncio.sleep(0.01)
            return await self._inner.extract_window(window)
        finally:
            self._in_flight -= 1


async def test_concurrent_window_compilation_preserves_canonical_subgraph_digest(
    tmp_path: Path,
) -> None:
    """max_concurrency=4 executes windows in parallel and matches sequential SHA-256."""
    raw = _load_crucible_bytes("doc02_rfc9000_quic.txt")
    sha = compute_sha256_hex(raw)
    spine = segment_document_spine(raw, artifact_uri=f"cas://sha256/{sha}", doc_sha256=sha)
    base_ext = DeterministicRuleWindowExtractor()

    seq_state = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "seq_state.db"))
    seq_batches = await compile_document_windows(
        spine,
        raw,
        state_store=seq_state,
        extractor=base_ext,
        max_concurrency=1,
    )
    seq_graph = link_document_graph(spine, seq_batches, graph_namespace="conc_parity")
    seq_digest = compute_sha256_hex(
        serialize_canonical_subgraph(dehydrate_document_graph(seq_graph))
    )

    conc_tracker = _ConcurrencyTrackingExtractor(base_ext)
    conc_state = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "conc_state.db"))
    conc_batches = await compile_document_windows(
        spine,
        raw,
        state_store=conc_state,
        extractor=conc_tracker,
        max_concurrency=4,
    )
    assert 2 <= conc_tracker.peak_in_flight <= 4
    conc_graph = link_document_graph(spine, conc_batches, graph_namespace="conc_parity")
    conc_digest = compute_sha256_hex(
        serialize_canonical_subgraph(dehydrate_document_graph(conc_graph))
    )
    assert conc_digest == seq_digest
