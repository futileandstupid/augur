"""Unit and Hypothesis property tests for ``augur.compiler`` 3-pass compiler and correlator."""

from pathlib import Path

import pytest
from bedrock.domain import compute_sha256_hex
from bedrock.index import LanceHybridIndex
from bedrock.local import LocalCasArtifactLake, LocalSqliteCorpusGraph, LocalSqliteStateStore
from hypothesis import given, settings
from hypothesis import strategies as st
from jezz.guards import ContainedPath
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryFeedbackPart,
    RetryPromptPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from augur.compiler import (
    COMPILER_CHECKPOINT_NAMESPACE,
    CorpusCorrelatorConfig,
    DeterministicRuleClusterAdjudicator,
    DeterministicRuleWindowExtractor,
    DraftEventSpec,
    DraftStatementSpec,
    PairAdjudicationDecision,
    PydanticAiClusterAdjudicator,
    PydanticAiWindowExtractor,
    WindowCheckpointPayload,
    WindowExtractionDraft,
    compile_and_persist_document,
    compile_document_windows,
    compute_window_extraction_deadline_sec,
    contract_root_witnesses,
    correlate_corpus_graphs,
    link_document_graph,
    promote_cluster_to_fact,
    segment_document_spine,
    verify_draft_anchors_and_quotes,
)
from augur.domain import (
    ArtifactSourceClass,
    EdgeKind,
    FactSubtype,
    GraphEdge,
    ReferentNode,
    ScopeNode,
    StatementNode,
    derive_graph_edge_id,
    derive_graph_node_id,
)


def test_pass1_spine_supports_html_and_unheaded_fallback() -> None:
    """Pass 1 segments HTML h1..h3 hierarchies and falls back cleanly on unheaded prose."""
    html_text = (
        "<h1>System Spec</h1><p>Alpha Control Plane (ACP) governs nodes [1].</p>"
        "<h2>Methodology</h2><p>Measured in 2025 under load.</p>"
        "<h2>References</h2><p>[1] RFC 9000, doi:10.17487/RFC9000.</p>"
    )
    html_bytes = html_text.encode("utf-8")
    html_sha = compute_sha256_hex(html_bytes)
    spine = segment_document_spine(
        html_bytes,
        artifact_uri=f"cas://sha256/{html_sha}",
        doc_sha256=html_sha,
    )
    headings = [sec.heading for sec in spine.sections]
    assert any("System Spec" in h for h in headings)
    assert any("Methodology" in h for h in headings)
    assert any(entry.term == "ACP" for entry in spine.symbol_table.defined_terms)
    assert len(spine.symbol_table.bibliography_entries) >= 1

    plain_bytes = (
        b"Unheaded operational telemetry trace from router cluster alpha. "
        b"Packet drop rate remained below 0.02 percent across 48 hours."
    )
    plain_sha = compute_sha256_hex(plain_bytes)
    plain_spine = segment_document_spine(
        plain_bytes,
        artifact_uri=f"cas://sha256/{plain_sha}",
        doc_sha256=plain_sha,
    )
    assert len(plain_spine.sections) >= 2
    assert plain_spine.sections[0].subtype == "document_root"


async def test_pass2_pydantic_ai_extractor_rejects_fabricated_quote_and_checkpoints(
    tmp_path: Path,
) -> None:
    """PydanticAiWindowExtractor rejects fabricated verbatim quotes and checkpoints valid runs."""
    doc_text = (
        "# Thermal Report\n\n"
        "## Findings\n\n"
        'The reactor coolant loop maintained "sub-65 Celsius steady temperature" '
        "unless auxiliary pump B tripped offline.\n"
    )
    raw = doc_text.encode("utf-8")
    sha = compute_sha256_hex(raw)
    uri = f"cas://sha256/{sha}"
    spine = segment_document_spine(raw, artifact_uri=uri, doc_sha256=sha)
    state_store = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "state.db"))

    def _bad_quote_fn(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "statements": [
                            {
                                "key": "stmt-1",
                                "subtype": "direct_quote",
                                "outline_clause": "Coolant stayed sub-65 Celsius",
                                "verbatim_anchor": "The reactor coolant loop maintained",
                                "verbatim_quote": "fabricated non-existent quotation string",
                            }
                        ]
                    },
                )
            ]
        )

    bad_extractor = PydanticAiWindowExtractor(
        model_spec="google:gemini-3.8-flash",
        runtime_model=FunctionModel(_bad_quote_fn),
    )
    with pytest.raises(ValueError, match="verbatim"):
        await compile_document_windows(
            spine,
            raw,
            state_store=state_store,
            extractor=bad_extractor,
        )

    def _good_fn(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "statements": [
                            {
                                "key": "stmt-1",
                                "subtype": "direct_quote",
                                "outline_clause": "Reactor coolant loop maintained sub-65C",
                                "verbatim_anchor": 'maintained "sub-65 Celsius steady temperature"',
                                "verbatim_quote": "sub-65 Celsius steady temperature",
                                "scope_keys": ["scp-1"],
                            }
                        ],
                        "scopes": [
                            {
                                "key": "scp-1",
                                "subtype": "exception_unless",
                                "constraint_outline": "unless auxiliary pump B tripped offline",
                                "verbatim_anchor": "unless auxiliary pump B tripped offline",
                            }
                        ],
                    },
                )
            ]
        )

    good_extractor = PydanticAiWindowExtractor(
        model_spec="google:gemini-3.8-flash",
        runtime_model=FunctionModel(_good_fn),
    )
    batches = await compile_document_windows(
        spine,
        raw,
        state_store=state_store,
        extractor=good_extractor,
    )
    assert len(batches) >= 1
    keys = state_store.list_namespace_keys(COMPILER_CHECKPOINT_NAMESPACE)
    assert any(k.startswith(sha) for k in keys)
    compiled = link_document_graph(spine, batches, graph_namespace="augur_unit")
    stmts = [n for n in compiled.nodes if isinstance(n, StatementNode)]
    assert len(stmts) == 1
    assert stmts[0].verbatim_quote == "sub-65 Celsius steady temperature"


@settings(max_examples=60)
@given(
    root_count=st.integers(min_value=1, max_value=5),
    echo_copies=st.integers(min_value=0, max_value=8),
)
def test_root_witness_dag_contraction_idempotent_and_echo_resistant_property(
    root_count: int,
    echo_copies: int,
) -> None:
    """DERIVES_FROM_OR_CITES chains collapse M echo copies of K roots down to K roots."""
    roots = [f"root_stmt_{idx}" for idx in range(root_count)]
    all_members = list(roots)
    citation_edges: list[tuple[str, str]] = []
    for copy_idx in range(echo_copies):
        target_root = roots[copy_idx % root_count]
        echo_id = f"echo_stmt_{copy_idx}"
        all_members.append(echo_id)
        parent = target_root if copy_idx < root_count else f"echo_stmt_{copy_idx - root_count}"
        citation_edges.append((echo_id, parent))

    roots_fwd = contract_root_witnesses(tuple(all_members), tuple(citation_edges))
    roots_rev = contract_root_witnesses(
        tuple(reversed(all_members)),
        tuple(reversed(citation_edges)),
    )
    assert roots_fwd == roots_rev
    assert len(roots_fwd) == root_count
    assert set(roots_fwd) == set(roots)
    assert contract_root_witnesses(roots_fwd, tuple(citation_edges)) == roots_fwd


@settings(max_examples=40)
@given(
    scope_subtype=st.sampled_from(("precondition_if", "exception_unless", "limitation")),
    drop_active=st.booleans(),
)
def test_scope_non_stripping_enforcement_property(
    scope_subtype: str,
    drop_active: bool,
) -> None:
    """Promoting a statement cluster preserves SCOPED_BY and rejects dropped if/unless guards."""
    doc_sha = "c" * 64
    uri = f"cas://sha256/{doc_sha}"
    from bedrock.domain import ProvenanceSpan

    sp = (ProvenanceSpan(artifact_uri=uri, artifact_sha256=doc_sha, start_byte=0, end_byte=48),)
    stmt = StatementNode(
        node_id=derive_graph_node_id(
            kind="statement",
            subtype="empirical_assertion",
            canonical_key="s1",
            doc_sha256=doc_sha,
        ),
        doc_sha256=doc_sha,
        subtype="empirical_assertion",
        outline_clause="Throughput reaches 100 Gbps on validated NICs",
        provenance_spans=sp,
    )
    scope = ScopeNode(
        node_id=derive_graph_node_id(
            kind="scope",
            subtype=scope_subtype,
            canonical_key="sc1",
            doc_sha256=doc_sha,
        ),
        doc_sha256=doc_sha,
        subtype=scope_subtype,
        constraint_outline=f"{scope_subtype}: jumbo MTU 9000 enabled",
        provenance_spans=sp,
    )
    scoped_edge = GraphEdge(
        edge_id=derive_graph_edge_id(
            source_id=stmt.node_id,
            target_id=scope.node_id,
            edge_kind=EdgeKind.SCOPED_BY,
            doc_sha256=doc_sha,
        ),
        source_id=stmt.node_id,
        target_id=scope.node_id,
        edge_kind=EdgeKind.SCOPED_BY,
        doc_sha256=doc_sha,
    )
    supplied_scopes = () if drop_active else (scope,)
    if drop_active and scope_subtype in {"precondition_if", "exception_unless"}:
        with pytest.raises(ValueError, match=r"SCOPED_BY|scope"):
            promote_cluster_to_fact(
                supporting_statements=(stmt,),
                required_scopes=(scope,),
                inherited_scopes=supplied_scopes,
                root_witness_count=2,
                has_undefeated_rebuttal_or_undercut=False,
                has_primary_operational_trace=False,
                all_sources_retracted=False,
                vetting_rationale="Cross-checked.",
            )
    else:
        fact, edges = promote_cluster_to_fact(
            supporting_statements=(stmt,),
            required_scopes=(scope,) if not drop_active else (),
            inherited_scopes=supplied_scopes,
            root_witness_count=2,
            has_undefeated_rebuttal_or_undercut=False,
            has_primary_operational_trace=False,
            all_sources_retracted=False,
            vetting_rationale="Cross-checked.",
        )
        assert fact.subtype == FactSubtype.VETTED_CONSENSUS
        _ = scoped_edge
        if not drop_active:
            assert any(
                e.edge_kind == EdgeKind.SCOPED_BY and e.target_id == scope.node_id for e in edges
            )


async def test_correlator_enforces_distinct_model_families_and_pydantic_ai_adapter(
    tmp_path: Path,
) -> None:
    """CorpusCorrelatorConfig rejects same-family models and runs PydanticAI adapter."""
    with pytest.raises(ValueError, match="distinct"):
        CorpusCorrelatorConfig(
            graph_namespace="augur_corr",
            compiler_model="google:gemini-3.8-flash",
            adjudicator_model="google:gemini-3.8-pro",
        )

    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "lake"))
    index = LanceHybridIndex(ContainedPath.from_parts(tmp_path, "lance"), artifact_lake=lake)
    state = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "state.db"))
    graph_store = LocalSqliteCorpusGraph(ContainedPath.from_parts(tmp_path, "state.db"), lake)

    doc_a = (
        b"# Study A\n\n## Findings\n\n"
        b"Protocol X reduces tail latency by 35% in production clusters.\n"
    )
    doc_b = (
        b"# Study B\n\n## Findings\n\n"
        b"Protocol X reduces tail latency by 35% across independent racks.\n"
    )
    extractor = DeterministicRuleWindowExtractor()
    g_a, _ = await compile_and_persist_document(
        doc_a,
        graph_namespace="augur_corr",
        artifact_lake=lake,
        state_store=state,
        corpus_graph=graph_store,
        blocking_index=index,
        extractor=extractor,
        artifact_class=ArtifactSourceClass.PEER_REVIEWED_STUDY,
    )
    g_b, _ = await compile_and_persist_document(
        doc_b,
        graph_namespace="augur_corr",
        artifact_lake=lake,
        state_store=state,
        corpus_graph=graph_store,
        blocking_index=index,
        extractor=extractor,
        artifact_class=ArtifactSourceClass.PEER_REVIEWED_STUDY,
    )

    def _adj_fn(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "relation": "corroborates",
                        "rationale": (
                            "Both independent studies measure 35% tail latency "
                            "reduction on Protocol X."
                        ),
                    },
                )
            ]
        )

    llm_adj = PydanticAiClusterAdjudicator(
        model_spec="anthropic:claude-sonnet-4-6",
        runtime_model=FunctionModel(_adj_fn),
    )
    cfg = CorpusCorrelatorConfig(
        graph_namespace="augur_corr",
        compiler_model="google:gemini-3.8-flash",
        adjudicator_model="anthropic:claude-sonnet-4-6",
    )
    report = await correlate_corpus_graphs(
        cfg,
        doc_sha256s=(g_a.doc_sha256, g_b.doc_sha256),
        corpus_graph=graph_store,
        blocking_index=index,
        adjudicator=llm_adj,
    )
    assert report.overlay_version >= 1
    assert len(report.promoted_facts) >= 1
    _ = DeterministicRuleClusterAdjudicator()


def test_verify_draft_anchors_and_quotes_attributes_exact_offending_keys() -> None:
    """Failing anchors and quotes identify the exact DraftStatementSpec or DraftEventSpec key."""
    win_bytes = b"Primary telemetry confirmed 99.4% packet delivery during the 2026 failover drill."
    bad_stmt_draft = WindowExtractionDraft(
        statements=(
            DraftStatementSpec(
                key="stmt-valid-01",
                subtype="empirical_assertion",
                outline_clause="Telemetry confirmed 99.4% packet delivery",
                verbatim_anchor="confirmed 99.4% packet delivery",
            ),
            DraftStatementSpec(
                key="stmt-bad-anchor-02",
                subtype="empirical_assertion",
                outline_clause="Unrelated fabricated metric",
                verbatim_anchor="hallucinated anchor absent from window",
            ),
        ),
    )
    with pytest.raises(ValueError, match="stmt-bad-anchor-02"):
        verify_draft_anchors_and_quotes(bad_stmt_draft, win_bytes)

    bad_evt_draft = WindowExtractionDraft(
        events=(
            DraftEventSpec(
                key="evt-offending-07",
                subtype="measurement",
                outline_verb_phrase="Executed 2026 failover drill",
                verbatim_anchor="missing event anchor token",
            ),
        ),
    )
    with pytest.raises(ValueError, match="evt-offending-07"):
        verify_draft_anchors_and_quotes(bad_evt_draft, win_bytes)

    bad_quote_draft = WindowExtractionDraft(
        statements=(
            DraftStatementSpec(
                key="stmt-bad-quote-09",
                subtype="direct_quote",
                outline_clause="Telemetry confirmed packet delivery",
                verbatim_anchor="confirmed 99.4% packet delivery",
                verbatim_quote="nonexistent verbatim quote slice",
            ),
        ),
    )
    with pytest.raises(ValueError, match="stmt-bad-quote-09"):
        verify_draft_anchors_and_quotes(bad_quote_draft, win_bytes)


def _extract_retry_prompts(messages: list[ModelMessage]) -> list[str]:
    found: list[str] = []
    for msg in messages:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, RetryPromptPart | RetryFeedbackPart) or (
                    isinstance(part, ToolReturnPart) and part.outcome == "retried"
                ):
                    found.append(str(part.content))
    return found


async def test_pydantic_ai_window_extractor_recovers_via_model_retry_with_key_feedback(
    tmp_path: Path,
) -> None:
    """PydanticAiWindowExtractor recovers on attempt 1 via ModelRetry and increments retry_count."""
    doc_text = (
        "# Network Audit\n\n## Findings\n\n"
        " Backbone link A sustained 400 Gbps throughput across 72 hours.\n"
        " Edge switch C dropped 0.01% of frames if burst buffers saturated.\n"
    )
    raw = doc_text.encode("utf-8")
    sha = compute_sha256_hex(raw)
    spine = segment_document_spine(raw, artifact_uri=f"cas://sha256/{sha}", doc_sha256=sha)
    attempts = 0
    retry_feedback: list[str] = []

    def _recovering_model(msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        retry_feedback.extend(_extract_retry_prompts(msgs))
        second_anchor = (
            "fabricated unresolvable switch anchor"
            if attempts == 1
            else "Edge switch C dropped 0.01% of frames"
        )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "statements": [
                            {
                                "key": "stmt-backbone-ok",
                                "subtype": "empirical_assertion",
                                "outline_clause": "Backbone link A sustained 400 Gbps",
                                "verbatim_anchor": "Backbone link A sustained 400 Gbps",
                            },
                            {
                                "key": "stmt-edge-offender",
                                "subtype": "empirical_assertion",
                                "outline_clause": "Edge switch C dropped 0.01% of frames",
                                "verbatim_anchor": second_anchor,
                            },
                        ]
                    },
                )
            ]
        )

    extractor = PydanticAiWindowExtractor(
        model_spec="google:gemini-3.8-flash",
        runtime_model=FunctionModel(_recovering_model),
        max_retries=2,
    )
    state_store = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "retry_state.db"))
    batches = await compile_document_windows(
        spine,
        raw,
        state_store=state_store,
        extractor=extractor,
    )
    assert attempts == 2
    assert extractor.max_retries == 2
    assert extractor.retry_count == 1
    assert any("stmt-edge-offender" in prompt for prompt in retry_feedback)
    compiled = link_document_graph(spine, batches, graph_namespace="augur_retry_ns")
    stmts = [n for n in compiled.nodes if isinstance(n, StatementNode)]
    assert len(stmts) == 2

    zero_retry_state = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "zero_retry.db"))
    attempts = 0
    no_retry_extractor = PydanticAiWindowExtractor(
        model_spec="google:gemini-3.8-flash",
        runtime_model=FunctionModel(_recovering_model),
        max_retries=0,
    )
    with pytest.raises(ValueError, match="stmt-edge-offender"):
        await compile_document_windows(
            spine,
            raw,
            state_store=zero_retry_state,
            extractor=no_retry_extractor,
        )
    assert no_retry_extractor.retry_count == 0


@given(
    turn_sec=st.integers(min_value=5, max_value=300),
    retries=st.integers(min_value=0, max_value=3),
)
def test_compute_window_extraction_deadline_sec_property(
    turn_sec: int,
    retries: int,
) -> None:
    """Multi-attempt window deadline scales single-turn timeout by (1 + max_retries)."""
    deadline = compute_window_extraction_deadline_sec(turn_sec, retries)
    assert deadline == turn_sec * (1 + retries)
    assert 5 <= deadline <= 1200


def _build_relation_retry_and_dedup_model(calls: list[int]) -> FunctionModel:
    def _model_fn(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append(1)
        rel_list = (
            [{"source_key": "stmt-1", "target_key": "ref-1", "edge_kind": "part_of"}]
            if len(calls) == 1
            else []
        )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "actors": [
                            {
                                "key": "act-1",
                                "subtype": "corporation",
                                "canonical_name": "Acme Dynamics",
                                "aliases": ["Acme", "Acme", "  "],
                                "external_ids": ["corp:acme", "corp:acme"],
                                "verbatim_anchor": "Acme Dynamics",
                            }
                        ],
                        "referents": [
                            {
                                "key": "ref-1",
                                "subtype": "software_or_protocol",
                                "canonical_name": "Protocol V",
                                "identifiers": ["proto:v", "proto:v"],
                                "verbatim_anchor": "Protocol V",
                            }
                        ],
                        "statements": [
                            {
                                "key": "stmt-1",
                                "subtype": "empirical_assertion",
                                "outline_clause": "Acme Dynamics verified Protocol V",
                                "verbatim_anchor": "Acme Dynamics verified Protocol V",
                                "actor_keys": ["act-1"],
                                "referent_keys": ["ref-1"],
                            }
                        ],
                        "relations": rel_list,
                    },
                )
            ]
        )

    return FunctionModel(_model_fn)


async def test_window_deadline_scaling_bibliography_skip_and_relation_retry(
    tmp_path: Path,
) -> None:
    """Short-circuits bibliography, retries invalid relation kinds, and enriches TimeoutError."""
    doc_text = (
        "# Spec\n\n## Findings\n\nAcme Dynamics verified Protocol V [1].\n\n"
        "## References\n\n[1] Normative Reference Entry, 2026.\n"
    )
    raw = doc_text.encode("utf-8")
    sha = compute_sha256_hex(raw)
    spine = segment_document_spine(raw, artifact_uri=f"cas://sha256/{sha}", doc_sha256=sha)
    calls: list[int] = []
    extractor = PydanticAiWindowExtractor(
        model_spec="google:gemini-3.8-flash",
        runtime_model=_build_relation_retry_and_dedup_model(calls),
        agent_timeout_sec=5,
        max_retries=2,
    )
    state = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "rel_retry.db"))
    batches = await compile_document_windows(spine, raw, state_store=state, extractor=extractor)
    assert len(calls) == 2
    assert extractor.retry_count == 1
    compiled = link_document_graph(spine, batches, graph_namespace="rel_retry_ns")
    assert any(isinstance(n, StatementNode) for n in compiled.nodes)

    def _timeout_fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        blank_detail = "   "
        raise TimeoutError(blank_detail)

    t_ext = PydanticAiWindowExtractor(
        model_spec="google:gemini-3.8-flash",
        runtime_model=FunctionModel(_timeout_fn),
        agent_timeout_sec=5,
        max_retries=2,
    )
    t_state = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "timeout.db"))
    with pytest.raises(TimeoutError, match=r"15\.0s.*Findings"):
        await compile_document_windows(spine, raw, state_store=t_state, extractor=t_ext)


def _make_test_stmt(
    doc_sha: str,
    key: str,
    clause: str,
    polarity: str = "affirmative",
) -> StatementNode:
    from bedrock.domain import ProvenanceSpan

    pol_lit = "negative" if polarity == "negative" else "affirmative"
    return StatementNode(
        node_id=derive_graph_node_id(
            kind="statement",
            subtype="empirical_assertion",
            canonical_key=key,
            doc_sha256=doc_sha,
        ),
        doc_sha256=doc_sha,
        subtype="empirical_assertion",
        outline_clause=clause,
        polarity=pol_lit,
        provenance_spans=(
            ProvenanceSpan(
                artifact_uri=f"cas://sha256/{doc_sha}",
                artifact_sha256=doc_sha,
                start_byte=0,
                end_byte=32,
            ),
        ),
    )


def _make_test_edge(src_id: str, dst_id: str, kind: EdgeKind, doc_sha: str) -> GraphEdge:
    return GraphEdge(
        edge_id=derive_graph_edge_id(
            source_id=src_id,
            target_id=dst_id,
            edge_kind=kind,
            doc_sha256=doc_sha,
        ),
        source_id=src_id,
        target_id=dst_id,
        edge_kind=kind,
        doc_sha256=doc_sha,
    )


def _build_umbrella_backpatch_batches(
    spine_sec_ids: tuple[str, str],
    doc_sha: str,
) -> tuple[WindowCheckpointPayload, WindowCheckpointPayload]:
    from bedrock.domain import ProvenanceSpan

    sp = (
        ProvenanceSpan(
            artifact_uri=f"cas://sha256/{doc_sha}",
            artifact_sha256=doc_sha,
            start_byte=0,
            end_byte=24,
        ),
    )
    umb_ref = ReferentNode(
        node_id=derive_graph_node_id(
            kind="referent",
            subtype="software_or_protocol",
            canonical_key="umb",
            doc_sha256=doc_sha,
        ),
        doc_sha256=doc_sha,
        subtype="software_or_protocol",
        canonical_name="QUIC connection",
        identifiers=("rfc9000:quic-connection",),
        provenance_spans=sp,
    )
    spec_ref = ReferentNode(
        node_id=derive_graph_node_id(
            kind="referent",
            subtype="concept",
            canonical_key="amp",
            doc_sha256=doc_sha,
        ),
        doc_sha256=doc_sha,
        subtype="concept",
        canonical_name="3x anti-amplification limit",
        identifiers=("rfc9000:3x-amp",),
        provenance_spans=sp,
    )
    head_stmts = [
        _make_test_stmt(doc_sha, f"h-{i}", f"General transport clause number {i} alpha beta")
        for i in range(7)
    ]
    amp_stmt = _make_test_stmt(doc_sha, "h-amp", "Server enforces 3x anti-amplification limit")
    lim_stmt = _make_test_stmt(doc_sha, "l-1", "Enforce 3x anti-amplification limit on loss timers")
    lim_scp = ScopeNode(
        node_id=derive_graph_node_id(
            kind="scope",
            subtype="exception_unless",
            canonical_key="sc-amp",
            doc_sha256=doc_sha,
        ),
        doc_sha256=doc_sha,
        subtype="exception_unless",
        constraint_outline="unless client address ownership is confirmed",
        provenance_spans=sp,
    )
    h_edges = [
        edge
        for st in (*head_stmts, amp_stmt)
        for edge in (
            _make_test_edge(spine_sec_ids[0], st.node_id, EdgeKind.CONTAINS_ITEM, doc_sha),
            _make_test_edge(st.node_id, umb_ref.node_id, EdgeKind.ABOUT_REFERENT, doc_sha),
        )
    ]
    h_edges.append(
        _make_test_edge(amp_stmt.node_id, spec_ref.node_id, EdgeKind.ABOUT_REFERENT, doc_sha)
    )
    l_edges = (
        _make_test_edge(spine_sec_ids[1], lim_stmt.node_id, EdgeKind.CONTAINS_ITEM, doc_sha),
        _make_test_edge(lim_stmt.node_id, umb_ref.node_id, EdgeKind.ABOUT_REFERENT, doc_sha),
        _make_test_edge(lim_stmt.node_id, spec_ref.node_id, EdgeKind.ABOUT_REFERENT, doc_sha),
        _make_test_edge(lim_stmt.node_id, lim_scp.node_id, EdgeKind.SCOPED_BY, doc_sha),
    )
    b1 = WindowCheckpointPayload(
        doc_sha256=doc_sha,
        section_id=spine_sec_ids[0],
        window_index=0,
        window_start_byte=1,
        window_end_byte=40,
        nodes=(umb_ref, spec_ref, *head_stmts, amp_stmt),
        edges=tuple(h_edges),
    )
    b2 = WindowCheckpointPayload(
        doc_sha256=doc_sha,
        section_id=spine_sec_ids[1],
        window_index=0,
        window_start_byte=41,
        window_end_byte=80,
        nodes=(umb_ref, spec_ref, lim_stmt, lim_scp),
        edges=l_edges,
    )
    return b1, b2


async def _assert_deterministic_adjudicator_hygiene() -> None:
    adj = DeterministicRuleClusterAdjudicator()
    sha_a, sha_b = "1" * 64, "2" * 64
    stat_no_line = _make_test_stmt(
        sha_a,
        "crs-1",
        "Treating 49% political campaign spending as an automatic safe harbor under "
        "IRC Section 501(c)(4) lacks statutory warrant",
    )
    shorthand_49 = _make_test_stmt(
        sha_b,
        "pp-1",
        "501(c)(4) organizations can spend up to 49% of annual expenditures on "
        "political campaign intervention as a safe harbor",
    )
    assert (await adj.adjudicate_pair(stat_no_line, shorthand_49)).relation == "undercuts_warrant"
    assert (await adj.adjudicate_pair(shorthand_49, stat_no_line)).relation == "unrelated"

    super_pac = _make_test_stmt(
        sha_a,
        "pac-1",
        "Super PACs must publicly disclose donor names and contribution amounts to FEC",
        "affirmative",
    )
    c4_no_disc = _make_test_stmt(
        sha_b,
        "c4-1",
        "501(c)(4) orgs do not publicly disclose donor names on public IRS Form 990 filings",
        "negative",
    )
    sched_b_elim = _make_test_stmt(
        sha_a,
        "sb-1",
        "Treasury and IRS eliminated requirement for 501(c)(4) orgs to confidentially "
        "report $5,000+ donors on IRS Form 990 Schedule B",
        "affirmative",
    )
    assert (await adj.adjudicate_pair(super_pac, c4_no_disc)).relation == "unrelated"
    assert (await adj.adjudicate_pair(c4_no_disc, super_pac)).relation == "unrelated"
    assert (await adj.adjudicate_pair(sched_b_elim, c4_no_disc)).relation != "rebuts_claim"
    assert (await adj.adjudicate_pair(c4_no_disc, sched_b_elim)).relation != "rebuts_claim"


async def test_umbrella_referent_backpatch_suppression_and_contestation_hygiene(
    tmp_path: Path,
) -> None:
    """Suppresses umbrella referent back-patch fan-out and false deterministic polarity contests."""
    raw = (
        b"# Spec\n\n## Findings\n\nBody findings paragraph text.\n\n"
        b"## Limitations\n\nBody limitation text.\n"
    )
    sha = compute_sha256_hex(raw)
    spine = segment_document_spine(raw, artifact_uri=f"cas://sha256/{sha}", doc_sha256=sha)
    find_sec = next(s for s in spine.sections if s.subtype == "findings")
    lim_sec = next(s for s in spine.sections if s.subtype == "limitations")
    b1, b2 = _build_umbrella_backpatch_batches((find_sec.node_id, lim_sec.node_id), sha)
    linked = link_document_graph(spine, (b1, b2), graph_namespace="umb_test")
    bp_edges = [
        e
        for e in linked.edges
        if e.edge_kind == EdgeKind.SCOPED_BY and e.edge_role == "backpatched_caveat"
    ]
    assert len(bp_edges) == 1
    await _assert_deterministic_adjudicator_hygiene()

    class _AsymmetricContradictingAdjudicator:
        def __init__(self) -> None:
            self.calls: int = 0

        async def adjudicate_pair(
            self,
            statement_a: StatementNode,
            statement_b: StatementNode,
        ) -> PairAdjudicationDecision:
            self.calls += 1
            rel = (
                "undercuts_warrant"
                if statement_a.doc_sha256 < statement_b.doc_sha256
                else "corroborates"
            )
            return PairAdjudicationDecision(relation=rel, rationale="Asymmetric test decision.")

    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "asym_lake"))
    state = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "asym_state.db"))
    g_store = LocalSqliteCorpusGraph(ContainedPath.from_parts(tmp_path, "asym_state.db"), lake)
    doc_a = b"# A\n\n## Findings\n\nProtocol M achieves 70% throughput gain.\n"
    doc_b = b"# B\n\n## Findings\n\nProtocol M achieves 70% throughput gain.\n"
    ga, _ = await compile_and_persist_document(
        doc_a,
        graph_namespace="asym_ns",
        artifact_lake=lake,
        state_store=state,
        corpus_graph=g_store,
    )
    gb, _ = await compile_and_persist_document(
        doc_b,
        graph_namespace="asym_ns",
        artifact_lake=lake,
        state_store=state,
        corpus_graph=g_store,
    )
    asym_adj = _AsymmetricContradictingAdjudicator()
    rep = await correlate_corpus_graphs(
        CorpusCorrelatorConfig(
            graph_namespace="asym_ns",
            compiler_model="google:gemini-3.8-flash",
            adjudicator_model="anthropic:claude-sonnet-4-6",
        ),
        doc_sha256s=(ga.doc_sha256, gb.doc_sha256),
        corpus_graph=g_store,
        adjudicator=asym_adj,
    )
    assert asym_adj.calls >= 2
    assert all(
        f.supporting_artifact_count == 1
        for f in rep.promoted_facts
        if f.subtype == FactSubtype.CONTESTED_DISPUTE
    )
