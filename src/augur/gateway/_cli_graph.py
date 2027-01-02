"""CLI subparsers and handlers for ``compile-doc``, ``outline``, ``correlate``, & crucible."""

import argparse
import io
from collections.abc import Coroutine
from pathlib import Path
from typing import Annotated, Protocol, runtime_checkable

from bedrock.domain import Sha256HexStr
from jezz.agents.providers import GuardedProviderModel
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    BoundedText,
    ContainedPath,
    IdentifierStr,
    InstanceGuard,
    NonNegativeInt,
    PositiveInt,
    ShortText,
    jezz_callable,
    read_bounded_text,
)
from pydantic import BaseModel

from augur.compiler import (
    ClusterAdjudicatorPort,
    CorpusCorrelationReport,
    CorpusCorrelatorConfig,
    CrucibleBenchmarkConfig,
    DeterministicRuleClusterAdjudicator,
    DeterministicRuleWindowExtractor,
    PydanticAiClusterAdjudicator,
    PydanticAiWindowExtractor,
    WindowExtractionPort,
    compile_and_persist_document,
    correlate_corpus_graphs,
    run_crucible_benchmark,
)
from augur.domain import (
    ArtifactSourceClass,
    BasisPointsInt,
    VertexBlockingIndexPort,
    compute_outline_compression_bps,
    render_crucible_benchmark_markdown,
    render_document_outline,
)
from augur.gateway.bedrock_runtime import BedrockRuntimePorts
from augur.gateway.sealer import atomic_write_contained_text

type GuardedArgParser = Annotated[
    argparse.ArgumentParser,
    InstanceGuard(argparse.ArgumentParser),
]
type GuardedNamespace = Annotated[argparse.Namespace, InstanceGuard(argparse.Namespace)]
type GuardedTextStream = Annotated[io.TextIOBase, InstanceGuard(io.TextIOBase)]


@runtime_checkable
class SyncCoroRunnerProto(Protocol):
    """Typed synchronous coroutine runner preserving generic return types."""

    def __call__[T](self, coro: Coroutine[object, object, T]) -> T:
        """Await ``coro`` synchronously under the active CLI deadline."""
        ...


type GuardedSyncRunner = Annotated[SyncCoroRunnerProto, InstanceGuard(SyncCoroRunnerProto)]


class GraphCliOverrides(BaseModel):
    """Optional extractor, adjudicator, and runtime model overrides for graph CLI handlers."""

    model_config = STRICT_FROZEN_CONFIG

    window_extractor: (
        Annotated[WindowExtractionPort, InstanceGuard(WindowExtractionPort)] | None
    ) = None
    cluster_adjudicator: (
        Annotated[ClusterAdjudicatorPort, InstanceGuard(ClusterAdjudicatorPort)] | None
    ) = None
    compiler_model: GuardedProviderModel | None = None
    adjudicator_model: GuardedProviderModel | None = None


class CliCompileDocReport(BaseModel):
    """Typed CLI JSON report for 3-pass document graph compilation."""

    model_config = STRICT_FROZEN_CONFIG

    graph_namespace: IdentifierStr
    doc_sha256: Sha256HexStr
    artifact_uri: ShortText
    subgraph_artifact_uri: ShortText
    node_count: PositiveInt
    edge_count: NonNegativeInt
    outline_compression_bps: BasisPointsInt
    outline: BoundedText


class CliOutlineReport(BaseModel):
    """Typed CLI JSON report for zero-LLM outline rendering."""

    model_config = STRICT_FROZEN_CONFIG

    graph_namespace: IdentifierStr
    doc_sha256: Sha256HexStr
    outline: BoundedText


@jezz_callable
def configure_compile_doc_parser(p_cmp: GuardedArgParser) -> None:
    """Configure CLI arguments on the ``compile-doc`` subparser."""
    p_cmp.add_argument("--input", dest="input_rel", required=True)
    p_cmp.add_argument("--namespace", dest="graph_namespace", default="augur_corpus")
    p_cmp.add_argument(
        "--artifact-class",
        dest="artifact_class",
        choices=tuple(c.value for c in ArtifactSourceClass),
        default=None,
    )
    p_cmp.add_argument("--compiler-model", dest="compiler_model", default=None)
    p_cmp.add_argument("--concurrency", dest="max_concurrency", type=int, default=4)
    p_cmp.add_argument("--agent-timeout-sec", dest="agent_timeout_sec", type=int, default=120)
    p_cmp.add_argument("--output", dest="output_rel", default=None)
    p_cmp.add_argument("--bedrock-manifest", dest="bedrock_manifest", default=None)


@jezz_callable
def configure_outline_parser(p_out: GuardedArgParser) -> None:
    """Configure CLI arguments on the ``outline`` subparser."""
    p_out.add_argument("--doc-sha256", dest="doc_sha256", required=True)
    p_out.add_argument("--namespace", dest="graph_namespace", default="augur_corpus")
    p_out.add_argument(
        "--format",
        dest="output_format",
        choices=("json", "markdown"),
        default="json",
    )
    p_out.add_argument("--output", dest="output_rel", default=None)
    p_out.add_argument("--bedrock-manifest", dest="bedrock_manifest", default=None)


@jezz_callable
def configure_correlate_parser(p_cor: GuardedArgParser) -> None:
    """Configure CLI arguments on the ``correlate`` subparser."""
    p_cor.add_argument("--doc-sha256", dest="doc_sha256s", action="append", required=True)
    p_cor.add_argument("--namespace", dest="graph_namespace", default="augur_corpus")
    p_cor.add_argument(
        "--compiler-model",
        dest="compiler_model",
        default="google:gemini-3.8-flash",
    )
    p_cor.add_argument(
        "--adjudicator-model",
        dest="adjudicator_model",
        default="anthropic:claude-sonnet-4-6",
    )
    p_cor.add_argument(
        "--use-llm-adjudicator",
        dest="use_llm_adjudicator",
        action="store_true",
        default=False,
    )
    p_cor.add_argument("--top-k", dest="top_k", type=int, default=10)
    p_cor.add_argument("--agent-timeout-sec", dest="agent_timeout_sec", type=int, default=120)
    p_cor.add_argument("--output", dest="output_rel", default=None)
    p_cor.add_argument("--bedrock-manifest", dest="bedrock_manifest", default=None)


@jezz_callable
def configure_benchmark_crucible_parser(p_bmk: GuardedArgParser) -> None:
    """Configure CLI arguments on the ``benchmark-crucible`` subparser."""
    p_bmk.add_argument("--corpus-dir", dest="corpus_dir_rel", default=None)
    p_bmk.add_argument("--namespace", dest="graph_namespace", default="augur_crucible")
    p_bmk.add_argument("--compiler-model", dest="compiler_model", default=None)
    p_bmk.add_argument(
        "--adjudicator-model",
        dest="adjudicator_model",
        default="anthropic:claude-sonnet-4-6",
    )
    p_bmk.add_argument(
        "--use-llm-adjudicator",
        dest="use_llm_adjudicator",
        action="store_true",
        default=False,
    )
    p_bmk.add_argument("--top-k", dest="top_k", type=int, default=10)
    p_bmk.add_argument("--max-retries", dest="max_window_retries", type=int, default=2)
    p_bmk.add_argument("--concurrency", dest="max_concurrency", type=int, default=4)
    p_bmk.add_argument("--agent-timeout-sec", dest="agent_timeout_sec", type=int, default=180)
    p_bmk.add_argument(
        "--format",
        dest="output_format",
        choices=("json", "markdown"),
        default="json",
    )
    p_bmk.add_argument("--output", dest="output_rel", default=None)
    p_bmk.add_argument("--bedrock-manifest", dest="bedrock_manifest", default=None)


def _write_and_emit_cli_text(
    root: Path,
    output_rel: str | None,
    rendered: str,
    stdout: io.TextIOBase,
) -> None:
    payload = rendered if rendered.endswith("\n") else f"{rendered}\n"
    if output_rel is not None:
        out_cp = ContainedPath.from_parts(root, output_rel)
        atomic_write_contained_text(out_cp, payload)
    stdout.write(payload)
    stdout.flush()


@jezz_callable
def handle_compile_doc_cli(
    args: GuardedNamespace,
    root: Path,
    ports: BedrockRuntimePorts,
    overrides: GraphCliOverrides,
    run_sync: GuardedSyncRunner,
    stdout: GuardedTextStream,
) -> NonNegativeInt:
    """Execute ``augur compile-doc`` and emit a ``CliCompileDocReport`` JSON payload."""
    in_cp = ContainedPath.from_parts(root, str(args.input_rel))
    raw_bytes = read_bounded_text(in_cp).encode("utf-8")
    extractor: WindowExtractionPort = (
        overrides.window_extractor
        if overrides.window_extractor is not None
        else (
            PydanticAiWindowExtractor(
                str(args.compiler_model),
                runtime_model=overrides.compiler_model,
                agent_timeout_sec=int(args.agent_timeout_sec),
            )
            if args.compiler_model is not None
            else DeterministicRuleWindowExtractor()
        )
    )
    blocking = (
        ports.hybrid_index if isinstance(ports.hybrid_index, VertexBlockingIndexPort) else None
    )
    art_cls = ArtifactSourceClass(str(args.artifact_class)) if args.artifact_class else None
    compiled, sub_rec = run_sync(
        compile_and_persist_document(
            raw_bytes,
            graph_namespace=str(args.graph_namespace),
            artifact_lake=ports.artifact_lake,
            state_store=ports.state_store,
            corpus_graph=ports.corpus_graph,
            blocking_index=blocking,
            extractor=extractor,
            max_concurrency=int(args.max_concurrency),
            artifact_class=art_cls,
            title_hint=in_cp.resolved_path.name[:200],
        )
    )
    doc_uri = compiled.nodes[0].provenance_spans[0].artifact_uri
    outline_txt = render_document_outline(compiled)
    comp_bps = compute_outline_compression_bps(
        len(raw_bytes),
        len(outline_txt.encode("utf-8")),
    )
    report = CliCompileDocReport(
        graph_namespace=compiled.graph_namespace,
        doc_sha256=compiled.doc_sha256,
        artifact_uri=doc_uri,
        subgraph_artifact_uri=sub_rec.artifact_uri,
        node_count=len(compiled.nodes),
        edge_count=len(compiled.edges),
        outline_compression_bps=comp_bps,
        outline=outline_txt,
    )
    out_rel = str(args.output_rel) if args.output_rel is not None else None
    _write_and_emit_cli_text(root, out_rel, report.model_dump_json(indent=2), stdout)
    return 0


@jezz_callable
def handle_outline_cli(
    args: GuardedNamespace,
    root: Path,
    ports: BedrockRuntimePorts,
    stdout: GuardedTextStream,
) -> NonNegativeInt:
    """Execute ``augur outline`` in pure Python without LLM calls."""
    ns = str(args.graph_namespace)
    sha = str(args.doc_sha256)
    stored = ports.corpus_graph.get_document_subgraph(ns, sha)
    if stored is None:
        msg = f"Document subgraph '{sha}' not found in namespace '{ns}'."
        raise ValueError(msg)
    outline_txt = render_document_outline(stored)
    out_rel = str(args.output_rel) if args.output_rel is not None else None
    if str(args.output_format) == "markdown":
        _write_and_emit_cli_text(root, out_rel, outline_txt, stdout)
        return 0
    report = CliOutlineReport(graph_namespace=ns, doc_sha256=sha, outline=outline_txt)
    _write_and_emit_cli_text(root, out_rel, report.model_dump_json(indent=2), stdout)
    return 0


@jezz_callable
def handle_correlate_cli(
    args: GuardedNamespace,
    root: Path,
    ports: BedrockRuntimePorts,
    overrides: GraphCliOverrides,
    run_sync: GuardedSyncRunner,
    stdout: GuardedTextStream,
) -> NonNegativeInt:
    """Execute ``augur correlate`` across compiled subgraphs and commit G_Sigma via CAS."""
    cfg = CorpusCorrelatorConfig(
        graph_namespace=str(args.graph_namespace),
        compiler_model=str(args.compiler_model),
        adjudicator_model=str(args.adjudicator_model),
        top_k_candidates=int(args.top_k),
        agent_timeout_sec=int(args.agent_timeout_sec),
    )
    adjudicator: ClusterAdjudicatorPort = (
        overrides.cluster_adjudicator
        if overrides.cluster_adjudicator is not None
        else (
            PydanticAiClusterAdjudicator(
                cfg.adjudicator_model,
                runtime_model=overrides.adjudicator_model,
                agent_timeout_sec=cfg.agent_timeout_sec,
            )
            if bool(args.use_llm_adjudicator)
            else DeterministicRuleClusterAdjudicator()
        )
    )
    blocking = (
        ports.hybrid_index if isinstance(ports.hybrid_index, VertexBlockingIndexPort) else None
    )
    shas = tuple(str(s) for s in args.doc_sha256s)
    report: CorpusCorrelationReport = run_sync(
        correlate_corpus_graphs(
            cfg,
            doc_sha256s=shas,
            corpus_graph=ports.corpus_graph,
            blocking_index=blocking,
            adjudicator=adjudicator,
        )
    )
    out_rel = str(args.output_rel) if args.output_rel is not None else None
    _write_and_emit_cli_text(root, out_rel, report.model_dump_json(indent=2), stdout)
    return 0


@jezz_callable
def handle_benchmark_crucible_cli(
    args: GuardedNamespace,
    root: Path,
    ports: BedrockRuntimePorts,
    overrides: GraphCliOverrides,
    run_sync: GuardedSyncRunner,
    stdout: GuardedTextStream,
) -> NonNegativeInt:
    """Execute ``augur benchmark-crucible`` over DOC-01..05 or ``--corpus-dir``."""
    corpus_dir = (
        ContainedPath.from_parts(root, str(args.corpus_dir_rel)).resolved_path
        if args.corpus_dir_rel is not None
        else None
    )
    compiler_arg = str(args.compiler_model) if args.compiler_model is not None else None
    cfg = CrucibleBenchmarkConfig(
        graph_namespace=str(args.graph_namespace),
        compiler_model=compiler_arg,
        adjudicator_model=str(args.adjudicator_model),
        use_llm_adjudicator=bool(args.use_llm_adjudicator),
        top_k_candidates=int(args.top_k),
        agent_timeout_sec=int(args.agent_timeout_sec),
        max_window_retries=int(args.max_window_retries),
        max_concurrency=int(args.max_concurrency),
    )
    blocking = (
        ports.hybrid_index if isinstance(ports.hybrid_index, VertexBlockingIndexPort) else None
    )
    report = run_sync(
        run_crucible_benchmark(
            cfg,
            corpus_dir=corpus_dir,
            artifact_lake=ports.artifact_lake,
            state_store=ports.state_store,
            corpus_graph=ports.corpus_graph,
            blocking_index=blocking,
            extractor=overrides.window_extractor,
            adjudicator=overrides.cluster_adjudicator,
            compiler_model_override=overrides.compiler_model,
            adjudicator_model_override=overrides.adjudicator_model,
        )
    )
    rendered = (
        render_crucible_benchmark_markdown(report)
        if str(args.output_format) == "markdown"
        else report.model_dump_json(indent=2)
    )
    out_rel = str(args.output_rel) if args.output_rel is not None else None
    _write_and_emit_cli_text(root, out_rel, rendered, stdout)
    return 0
