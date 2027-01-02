"""Empirical multi-document crucible benchmark runner over DOC-01..05 (INV-AUG-BENCH-003)."""

import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Final, Protocol, TypedDict, Unpack, runtime_checkable

from bedrock.domain import OperationalStatePort
from jezz.agents.providers import GuardedProviderModel
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    ContainedPath,
    IdentifierStr,
    LoopBudget,
    NonNegativeInt,
    jezz_callable,
    read_bounded_text,
)
from pydantic import BaseModel, ConfigDict, with_config

from augur.compiler._adjudication import (
    ClusterAdjudicatorPort,
    DeterministicRuleClusterAdjudicator,
    PydanticAiClusterAdjudicator,
)
from augur.compiler._extractors import (
    BoundedWindowMaxRetries,
    DeterministicRuleWindowExtractor,
    PydanticAiWindowExtractor,
    WindowExtractionPort,
)
from augur.compiler.correlator import (
    BoundedBlockingTopK,
    CorpusCorrelatorConfig,
    GuardedBlockingIndex,
    GuardedClusterAdjudicator,
    GuardedCorpusGraph,
    correlate_corpus_graphs,
)
from augur.compiler.linker import (
    GuardedArtifactLake,
    compile_and_persist_document,
)
from augur.compiler.window_compiler import (
    COMPILER_CHECKPOINT_NAMESPACE,
    BoundedWindowConcurrency,
    GuardedStateStore,
    GuardedWindowExtractor,
)
from augur.domain import (
    BoundedAgentTurnTimeoutSec,
    CompiledDocumentGraph,
    CrucibleBenchmarkReport,
    CrucibleDocumentMetrics,
    EdgeKind,
    classify_model_family,
    compute_outline_compression_bps,
    render_document_outline,
)

_DOC_NUMBER_RE: Final[re.Pattern[str]] = re.compile(
    r"^doc[-_]?0*([1-9]\d*)(?:$|[-_.])",
    flags=re.IGNORECASE,
)
_SUPPORTED_CORPUS_SUFFIXES: Final[frozenset[str]] = frozenset(
    {".md", ".txt", ".html", ".htm", ".rst"}
)
_BENCHMARK_OPTIONS_CFG: Final[ConfigDict] = ConfigDict(
    extra="forbid",
    strict=True,
    allow_inf_nan=False,
    arbitrary_types_allowed=True,
)


@runtime_checkable
class RetryTelemetryExtractorPort(Protocol):
    """Structural protocol for extractors exposing monotonic window retry counts."""

    @property
    def retry_count(self) -> NonNegativeInt:
        """Return cumulative ModelRetry recoveries executed so far."""
        ...


class CrucibleBenchmarkConfig(BaseModel):
    """Configuration for empirical multi-document crucible compilation and correlation."""

    model_config = STRICT_FROZEN_CONFIG

    graph_namespace: IdentifierStr = "augur_crucible"
    compiler_model: IdentifierStr | None = None
    adjudicator_model: IdentifierStr = "anthropic:claude-sonnet-4-6"
    use_llm_adjudicator: bool = False
    top_k_candidates: BoundedBlockingTopK = 10
    agent_timeout_sec: BoundedAgentTurnTimeoutSec = 180
    max_window_retries: BoundedWindowMaxRetries = 2
    max_concurrency: BoundedWindowConcurrency = 4


@with_config(_BENCHMARK_OPTIONS_CFG)
class CrucibleBenchmarkPorts(TypedDict, total=False):
    """Optional index, extractor/adjudicator, and model overrides for crucible runs."""

    blocking_index: GuardedBlockingIndex | None
    extractor: GuardedWindowExtractor | None
    adjudicator: GuardedClusterAdjudicator | None
    compiler_model_override: GuardedProviderModel | None
    adjudicator_model_override: GuardedProviderModel | None


@jezz_callable
def resolve_builtin_crucible_corpus_dir() -> Path:
    """Resolve the packaged built-in DOC-01..05 crucible directory via ``__file__`` anchor."""
    return ContainedPath.from_parts(
        Path(__file__).resolve().parent,
        "_crucible_corpus",
    ).resolved_path


def _derive_crucible_doc_id(filename: str, fallback_idx: int) -> IdentifierStr:
    stem = Path(filename).stem
    match = _DOC_NUMBER_RE.match(stem)
    if match is not None:
        num = int(match.group(1))
        return f"DOC-{num:02d}"
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("_")
    return cleaned[:128] if cleaned else f"DOC-{fallback_idx:02d}"


def _discover_corpus_files(corpus_root: Path) -> tuple[ContainedPath, ...]:
    resolved_dir = corpus_root.resolve()
    if not resolved_dir.is_dir():
        msg = f"Crucible corpus directory does not exist: '{resolved_dir.name}'."
        raise FileNotFoundError(msg)
    entries = sorted(
        entry.name
        for entry in resolved_dir.iterdir()
        if entry.is_file()
        and not entry.name.startswith(".")
        and entry.suffix.lower() in _SUPPORTED_CORPUS_SUFFIXES
    )
    if not entries:
        msg = f"No UTF-8 corpus documents (.md/.txt/.html/.rst) found in '{resolved_dir.name}'."
        raise ValueError(msg)
    return tuple(ContainedPath.from_parts(resolved_dir, name) for name in entries[:256])


def _build_correlator_config(config: CrucibleBenchmarkConfig) -> CorpusCorrelatorConfig:
    if config.compiler_model is not None:
        eff_compiler = config.compiler_model
    else:
        adj_family = classify_model_family(config.adjudicator_model)
        eff_compiler = (
            "anthropic:claude-sonnet-4-6" if adj_family == "google" else "google:gemini-3.8-flash"
        )
    return CorpusCorrelatorConfig(
        graph_namespace=config.graph_namespace,
        compiler_model=eff_compiler,
        adjudicator_model=config.adjudicator_model,
        top_k_candidates=config.top_k_candidates,
        agent_timeout_sec=config.agent_timeout_sec,
    )


def _resolve_benchmark_extractor(
    config: CrucibleBenchmarkConfig,
    options: CrucibleBenchmarkPorts,
) -> tuple[WindowExtractionPort, IdentifierStr]:
    override = options.get("extractor")
    if override is not None:
        mode = (
            "deterministic"
            if isinstance(override, DeterministicRuleWindowExtractor)
            else f"override:{type(override).__name__}"[:256]
        )
        return override, mode
    if config.compiler_model is not None:
        ext = PydanticAiWindowExtractor(
            config.compiler_model,
            runtime_model=options.get("compiler_model_override"),
            agent_timeout_sec=config.agent_timeout_sec,
            max_retries=config.max_window_retries,
        )
        return ext, f"pydantic_ai:{config.compiler_model}"[:256]
    return DeterministicRuleWindowExtractor(), "deterministic"


def _resolve_benchmark_adjudicator(
    config: CrucibleBenchmarkConfig,
    corr_cfg: CorpusCorrelatorConfig,
    options: CrucibleBenchmarkPorts,
) -> tuple[ClusterAdjudicatorPort, IdentifierStr]:
    override = options.get("adjudicator")
    if override is not None:
        mode = (
            "deterministic"
            if isinstance(override, DeterministicRuleClusterAdjudicator)
            else f"override:{type(override).__name__}"[:256]
        )
        return override, mode
    if config.use_llm_adjudicator:
        adj = PydanticAiClusterAdjudicator(
            corr_cfg.adjudicator_model,
            runtime_model=options.get("adjudicator_model_override"),
            agent_timeout_sec=corr_cfg.agent_timeout_sec,
        )
        return adj, f"pydantic_ai:{corr_cfg.adjudicator_model}"[:256]
    return DeterministicRuleClusterAdjudicator(), "deterministic"


def _read_extractor_retries(extractor: WindowExtractionPort) -> int:
    if isinstance(extractor, RetryTelemetryExtractorPort):
        return int(extractor.retry_count)
    return 0


def _build_document_metrics(
    doc_id: str,
    raw_bytes: bytes,
    compiled: CompiledDocumentGraph,
    state_store: OperationalStatePort,
    retry_delta: int,
) -> CrucibleDocumentMetrics:
    outline_txt = render_document_outline(compiled)
    outline_len = len(outline_txt.encode("utf-8"))
    raw_len = len(raw_bytes)
    comp_bps = compute_outline_compression_bps(raw_len, outline_len)
    prefix = f"{compiled.doc_sha256}:"
    win_count = sum(
        1
        for key in state_store.list_namespace_keys(COMPILER_CHECKPOINT_NAMESPACE)
        if key.startswith(prefix)
    )
    node_counts = Counter(str(n.kind) for n in compiled.nodes)
    edge_counts = Counter(str(e.edge_kind) for e in compiled.edges)
    backpatched = sum(
        1
        for e in compiled.edges
        if e.edge_kind == EdgeKind.SCOPED_BY and e.edge_role == "backpatched_caveat"
    )
    return CrucibleDocumentMetrics(
        doc_id=doc_id,
        doc_sha256=compiled.doc_sha256,
        raw_bytes=raw_len,
        outline_bytes=outline_len,
        outline_compression_bps=comp_bps,
        window_count=win_count,
        retry_count=max(0, retry_delta),
        node_counts_by_kind={k: node_counts[k] for k in sorted(node_counts)},
        edge_counts_by_kind={k: edge_counts[k] for k in sorted(edge_counts)},
        backpatched_scope_edges=backpatched,
    )


def _select_correlation_shas(
    metrics: Sequence[CrucibleDocumentMetrics],
) -> tuple[str, ...]:
    by_id = {m.doc_id: m.doc_sha256 for m in metrics}
    if "DOC-03" in by_id and "DOC-05" in by_id:
        return (by_id["DOC-03"], by_id["DOC-05"])
    return tuple(dict.fromkeys(m.doc_sha256 for m in metrics))


@jezz_callable
async def run_crucible_benchmark(
    config: CrucibleBenchmarkConfig,
    *,
    corpus_dir: Path | None = None,
    artifact_lake: GuardedArtifactLake,
    state_store: GuardedStateStore,
    corpus_graph: GuardedCorpusGraph,
    **options: Unpack[CrucibleBenchmarkPorts],
) -> CrucibleBenchmarkReport:
    """Compile a crucible corpus directory, record telemetry, and correlate G_Sigma facts."""
    corr_cfg = _build_correlator_config(config)
    active_dir = corpus_dir if corpus_dir is not None else resolve_builtin_crucible_corpus_dir()
    doc_paths = _discover_corpus_files(active_dir)
    extractor, ext_mode = _resolve_benchmark_extractor(config, options)
    adjudicator, adj_mode = _resolve_benchmark_adjudicator(config, corr_cfg, options)
    blocking = options.get("blocking_index")

    metrics_list: list[CrucibleDocumentMetrics] = []
    budget = LoopBudget(max_steps=len(doc_paths) + 4)
    for idx, doc_cp in enumerate(doc_paths, start=1):
        budget.tick()
        raw_bytes = read_bounded_text(doc_cp).encode("utf-8")
        doc_id = _derive_crucible_doc_id(doc_cp.resolved_path.name, idx)
        retries_before = _read_extractor_retries(extractor)
        compiled, _ = await compile_and_persist_document(
            raw_bytes,
            graph_namespace=config.graph_namespace,
            artifact_lake=artifact_lake,
            state_store=state_store,
            corpus_graph=corpus_graph,
            blocking_index=blocking,
            extractor=extractor,
            max_concurrency=config.max_concurrency,
            title_hint=doc_cp.resolved_path.name[:200],
        )
        retry_delta = _read_extractor_retries(extractor) - retries_before
        metrics_list.append(
            _build_document_metrics(doc_id, raw_bytes, compiled, state_store, retry_delta)
        )

    corr_report = await correlate_corpus_graphs(
        corr_cfg,
        doc_sha256s=_select_correlation_shas(metrics_list),
        corpus_graph=corpus_graph,
        blocking_index=blocking,
        adjudicator=adjudicator,
    )
    mean_bps = sum(m.outline_compression_bps for m in metrics_list) // len(metrics_list)
    total_retries = sum(m.retry_count for m in metrics_list)
    return CrucibleBenchmarkReport(
        graph_namespace=config.graph_namespace,
        extractor_mode=ext_mode,
        adjudicator_mode=adj_mode,
        documents=tuple(metrics_list),
        correlation_report=corr_report,
        mean_compression_bps=min(10_000, max(0, mean_bps)),
        total_window_retries=total_retries,
    )
