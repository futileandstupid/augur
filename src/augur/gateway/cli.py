"""Stream-injected Augur CLI for research, connector ingest, dry-run publish, MCP, and seal."""

import argparse
import asyncio
import concurrent.futures
import io
import sys
import time
from collections.abc import Coroutine, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Final

import httpx
from alloy.domain import UtcIsoTimestampStr, ValidatedCoreEnvelope, encode_jcs_arbitrary
from bedrock.domain import (
    ArtifactLakePort,
    CasConflictError,
    CorpusGraphPort,
    HybridIndexPort,
    OperationalStatePort,
    parse_credential_vault_uri,
)
from jezz.agents.providers import GuardedProviderModel
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    WIRE_TUPLE_VALIDATOR,
    ContainedPath,
    FiniteFloat,
    IdentifierStr,
    InstanceGuard,
    NonNegativeInt,
    PositiveInt,
    ShortText,
    jezz_callable,
    read_bounded_text,
)
from jezz.secrets import GuardedSecretProvider
from pydantic import BaseModel, Field, ValidationError

from augur.compiler import ClusterAdjudicatorPort, WindowExtractionPort
from augur.connectors import (
    DEFAULT_CAPACITIES_API_VERSION,
    INGEST_WATERMARK_NAMESPACE,
    CapacitiesConnector,
    CapacitiesConnectorConfig,
    CapacitiesDraftMode,
    CapacitiesDraftPublishReceipt,
    publish_dossier_to_capacities,
)
from augur.domain import (
    ConnectorPort,
    EpistemicDossier,
    MutationPosture,
    SearchProviderPort,
    select_projectable_claims,
)
from augur.gateway._cli_graph import (
    GraphCliOverrides,
    configure_benchmark_crucible_parser,
    configure_compile_doc_parser,
    configure_correlate_parser,
    configure_outline_parser,
    handle_benchmark_crucible_cli,
    handle_compile_doc_cli,
    handle_correlate_cli,
    handle_outline_cli,
)
from augur.gateway.bedrock_runtime import (
    BedrockPortOverrides,
    BedrockRuntimePorts,
    resolve_bedrock_runtime_ports,
    resolve_contained_manifest_path,
)
from augur.gateway.mcp_server import AugurMcpDependencies, run_augur_mcp_stdio
from augur.gateway.sealer import (
    GuardedGateRunner,
    atomic_write_contained_text,
    seal_augur_workspace,
)
from augur.kernel import HybridWebSearchAdapter, ResearchRunConfig, run_epistemic_research

type CliExitCode = Annotated[int, Field(ge=0, le=2)]
type GuardedStream = Annotated[io.TextIOBase, InstanceGuard(io.TextIOBase)]
type CliArgvSeq = Annotated[Sequence[str], Field(max_length=64)]
type GuardedSearchPort = Annotated[SearchProviderPort, InstanceGuard(SearchProviderPort)]
type GuardedLakePort = Annotated[ArtifactLakePort, InstanceGuard(ArtifactLakePort)]
type GuardedIndexPort = Annotated[HybridIndexPort, InstanceGuard(HybridIndexPort)]
type GuardedStatePort = Annotated[OperationalStatePort, InstanceGuard(OperationalStatePort)]
type GuardedGraphPort = Annotated[CorpusGraphPort, InstanceGuard(CorpusGraphPort)]
type GuardedWindowExtractor = Annotated[WindowExtractionPort, InstanceGuard(WindowExtractionPort)]
type GuardedClusterAdjudicator = Annotated[
    ClusterAdjudicatorPort,
    InstanceGuard(ClusterAdjudicatorPort),
]
type GuardedConnector = Annotated[ConnectorPort, InstanceGuard(ConnectorPort)]
type GuardedHttpClient = Annotated[httpx.AsyncClient, InstanceGuard(httpx.AsyncClient)]
type BoundedCliTimeoutSec = Annotated[FiniteFloat, Field(gt=0.0, le=3600.0)]

_CLI_CORO_TIMEOUT_SEC: Final[float] = 3600.0


class AugurCliDependencies(BaseModel):
    """Injectable runtime ports and clients for hermetic ``run_augur_cli`` execution."""

    model_config = STRICT_FROZEN_CONFIG

    search_provider: GuardedSearchPort | None = None
    artifact_lake: GuardedLakePort | None = None
    hybrid_index: GuardedIndexPort | None = None
    state_store: GuardedStatePort | None = None
    corpus_graph: GuardedGraphPort | None = None
    window_extractor_override: GuardedWindowExtractor | None = None
    cluster_adjudicator_override: GuardedClusterAdjudicator | None = None
    compiler_model_override: GuardedProviderModel | None = None
    adjudicator_model_override: GuardedProviderModel | None = None
    connectors: Annotated[
        tuple[GuardedConnector, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=32),
    ] = ()
    secret_provider: GuardedSecretProvider | None = Field(default=None, repr=False)
    http_client: GuardedHttpClient | None = None
    synthesizer_model_override: GuardedProviderModel | None = None
    falsifier_model_override: GuardedProviderModel | None = None
    gate_runner_override: GuardedGateRunner | None = None
    cli_timeout_sec: BoundedCliTimeoutSec = _CLI_CORO_TIMEOUT_SEC


class CliIngestReport(BaseModel):
    """Typed CLI JSON report for Plane A connector ingestion."""

    model_config = STRICT_FROZEN_CONFIG

    connector_id: IdentifierStr
    envelopes_ingested: NonNegativeInt
    envelopes: Annotated[
        tuple[ValidatedCoreEnvelope, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=500),
    ] = ()
    persisted_artifact_uri: ShortText | None = None


class _PersistedIngestWatermark(BaseModel):
    """Typed operational watermark record for Plane A ``--persist`` lake archival."""

    model_config = STRICT_FROZEN_CONFIG

    connector_id: IdentifierStr
    envelopes_ingested: NonNegativeInt
    last_updated_from: UtcIsoTimestampStr


class CliPublishReport(BaseModel):
    """Typed CLI JSON report for dry-run preview or applied Capacities draft publication."""

    model_config = STRICT_FROZEN_CONFIG

    dry_run: bool
    dossier_id: IdentifierStr
    space_id: IdentifierStr
    target_mode: CapacitiesDraftMode
    preview_title: ShortText
    claim_count: PositiveInt
    receipt: CapacitiesDraftPublishReceipt | None = None


def _emit(stream: io.TextIOBase, text: str) -> None:
    stream.write(text if text.endswith("\n") else f"{text}\n")
    stream.flush()


async def _await_with_deadline[T](
    coro: Coroutine[object, object, T],
    timeout_sec: float,
) -> T:
    return await asyncio.wait_for(coro, timeout=timeout_sec)


def _run_coro_sync[T](
    coro: Coroutine[object, object, T],
    *,
    timeout_sec: float = _CLI_CORO_TIMEOUT_SEC,
) -> T:
    effective_timeout = min(_CLI_CORO_TIMEOUT_SEC, max(0.001, float(timeout_sec)))
    bounded = _await_with_deadline(coro, effective_timeout)
    try:
        _ = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(bounded)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        future = pool.submit(asyncio.run, bounded)
        return future.result(timeout=effective_timeout)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _add_research_and_ingest_parsers(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    p_res = sub.add_parser("research", help="Synthesize and falsify an EpistemicDossier.")
    p_res.add_argument("--query", required=True)
    p_res.add_argument("--dossier-id", dest="dossier_id", default="DOS-CLI-01")
    p_res.add_argument(
        "--synthesizer-model",
        dest="synthesizer_model",
        default="google:gemini-3.8-flash",
    )
    p_res.add_argument(
        "--falsifier-model",
        dest="falsifier_model",
        default="anthropic:claude-sonnet-4-6",
    )
    p_res.add_argument("--max-sources", dest="max_sources", type=int, default=5)
    p_res.add_argument("--agent-timeout-sec", dest="agent_timeout_sec", type=int, default=120)
    p_res.add_argument("--output", dest="output_rel", default=None)
    p_res.add_argument("--bedrock-manifest", dest="bedrock_manifest", default=None)

    p_ing = sub.add_parser("ingest", help="Execute Plane A connector ingestion into Alloy Core.")
    p_ing.add_argument("--connector", dest="connector_id", default="capacities")
    p_ing.add_argument("--limit", dest="limit", type=int, default=25)
    p_ing.add_argument("--space-id", dest="space_id", default=None)
    p_ing.add_argument(
        "--credential-uri",
        dest="credential_uri",
        default="env://CAPACITIES_API_TOKEN",
    )
    p_ing.add_argument("--structure-id", dest="structure_id", default=None)
    p_ing.add_argument("--api-version", dest="api_version", default=DEFAULT_CAPACITIES_API_VERSION)
    p_ing.add_argument("--bedrock-manifest", dest="bedrock_manifest", default=None)
    p_ing.add_argument("--persist", action="store_true", default=False)


def _add_publish_mcp_seal_parsers(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    p_pub = sub.add_parser("publish", help="Publish EpistemicDossier draft (dry-run default).")
    p_pub.add_argument("--dossier", dest="dossier_rel", required=True)
    p_pub.add_argument("--space-id", dest="space_id", required=True)
    p_pub.add_argument(
        "--credential-uri",
        dest="credential_uri",
        default="env://CAPACITIES_API_TOKEN",
    )
    p_pub.add_argument(
        "--mode",
        dest="target_mode",
        choices=("markdown_object", "daily_note_append"),
        default="daily_note_append",
    )
    p_pub.add_argument("--structure-id", dest="structure_id", default=None)
    p_pub.add_argument("--date", dest="target_date", default=None)
    p_pub.add_argument("--api-version", dest="api_version", default=DEFAULT_CAPACITIES_API_VERSION)
    p_pub.add_argument("--bedrock-manifest", dest="bedrock_manifest", default=None)
    p_pub.add_argument("--apply", action="store_true", default=False)

    p_mcp = sub.add_parser("mcp", help="Run stdio MCP server (Antigravity & Proton Lumo).")
    p_mcp.add_argument("--root", dest="mcp_root", type=Path, default=None)
    p_mcp.add_argument(
        "--posture",
        dest="posture",
        choices=("read_only", "draft_only"),
        default="draft_only",
    )
    p_mcp.add_argument("--space-id", dest="space_id", default=None)
    p_mcp.add_argument(
        "--credential-uri",
        dest="credential_uri",
        default="env://CAPACITIES_API_TOKEN",
    )
    p_mcp.add_argument("--structure-id", dest="structure_id", default=None)
    p_mcp.add_argument("--api-version", dest="api_version", default=DEFAULT_CAPACITIES_API_VERSION)
    p_mcp.add_argument("--bedrock-manifest", dest="bedrock_manifest", default=None)

    p_seal = sub.add_parser("seal", help="Atomically extract blueprint.json and seal dossier.json.")
    p_seal.add_argument("--charter", default=".jezz/charter.json")
    p_seal.add_argument("--dossier", default="dossier.json")
    p_seal.add_argument("--blueprint", default="blueprint.json")
    p_seal.add_argument("--output-dir", dest="output_dir", type=Path, default=None)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="augur",
        description="General research agent kernel, dual-plane MCP hub, and Capacities v2 gateway.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    _add_research_and_ingest_parsers(sub)
    _add_publish_mcp_seal_parsers(sub)
    configure_compile_doc_parser(
        sub.add_parser("compile-doc", help="Compile a UTF-8 document into a G_d subgraph.")
    )
    configure_outline_parser(
        sub.add_parser("outline", help="Render zero-LLM hierarchical outline for doc_sha256.")
    )
    configure_correlate_parser(
        sub.add_parser("correlate", help="Correlate compiled G_d subgraphs into G_Sigma.")
    )
    configure_benchmark_crucible_parser(
        sub.add_parser(
            "benchmark-crucible",
            help="Run DOC-01..05 or custom corpus crucible benchmark and correlation.",
        )
    )
    return parser


def _resolve_coro_timeout(deps: AugurCliDependencies | None) -> float:
    return deps.cli_timeout_sec if deps is not None else _CLI_CORO_TIMEOUT_SEC


def _resolve_ports_for_cli(
    args: argparse.Namespace,
    root: Path,
    deps: AugurCliDependencies | None,
) -> BedrockRuntimePorts:
    overrides = BedrockPortOverrides(
        artifact_lake=(deps.artifact_lake if deps is not None else None),
        hybrid_index=(deps.hybrid_index if deps is not None else None),
        state_store=(deps.state_store if deps is not None else None),
        corpus_graph=(deps.corpus_graph if deps is not None else None),
    )
    raw_manifest = getattr(args, "bedrock_manifest", None)
    manifest_arg = str(raw_manifest) if raw_manifest is not None else None
    return resolve_bedrock_runtime_ports(root, manifest_path=manifest_arg, overrides=overrides)


def _build_capacities_connector(
    args: argparse.Namespace,
    state_store: OperationalStatePort,
    deps: AugurCliDependencies | None,
) -> CapacitiesConnector:
    cfg = CapacitiesConnectorConfig(
        space_id=str(args.space_id),
        credential_ref=parse_credential_vault_uri(str(args.credential_uri)),
        api_version=str(args.api_version),
        default_structure_id=(str(args.structure_id) if args.structure_id is not None else None),
    )
    return CapacitiesConnector(
        cfg,
        state_store=state_store,
        secret_provider=(deps.secret_provider if deps is not None else None),
        http_client=(deps.http_client if deps is not None else None),
    )


def _handle_research(
    args: argparse.Namespace,
    root: Path,
    deps: AugurCliDependencies | None,
    stdout: io.TextIOBase,
) -> int:
    ports = _resolve_ports_for_cli(args, root, deps)
    search: SearchProviderPort = (
        deps.search_provider
        if (deps is not None and deps.search_provider is not None)
        else HybridWebSearchAdapter(http_client=(deps.http_client if deps is not None else None))
    )
    cfg = ResearchRunConfig(
        dossier_id=str(args.dossier_id),
        query=str(args.query),
        synthesizer_model=str(args.synthesizer_model),
        falsifier_model=str(args.falsifier_model),
        max_sources=int(args.max_sources),
        agent_timeout_sec=int(args.agent_timeout_sec),
    )
    dossier = _run_coro_sync(
        run_epistemic_research(
            cfg,
            search_provider=search,
            artifact_lake=ports.artifact_lake,
            hybrid_index=ports.hybrid_index,
            synthesizer_runtime_model=(
                deps.synthesizer_model_override if deps is not None else None
            ),
            falsifier_runtime_model=(deps.falsifier_model_override if deps is not None else None),
        ),
        timeout_sec=_resolve_coro_timeout(deps),
    )
    rendered = dossier.model_dump_json(indent=2)
    if args.output_rel is not None:
        out_cp = ContainedPath.from_parts(root, str(args.output_rel))
        atomic_write_contained_text(out_cp, rendered + "\n")
    _emit(stdout, rendered)
    return 0


def _resolve_cli_connector(
    args: argparse.Namespace,
    root: Path,
    deps: AugurCliDependencies | None,
    ports: BedrockRuntimePorts | None,
) -> ConnectorPort:
    target_id = str(args.connector_id)
    if deps is not None:
        for candidate in deps.connectors:
            if candidate.connector_id == target_id:
                return candidate
    if target_id == "capacities" and args.space_id is not None:
        active_ports = ports if ports is not None else _resolve_ports_for_cli(args, root, deps)
        return _build_capacities_connector(args, active_ports.state_store, deps)
    msg = f"Connector '{target_id}' is not registered (supply --space-id for capacities)."
    raise ValueError(msg)


def _extract_prior_cursor(raw_bytes: bytes) -> str | None:
    try:
        parsed = _PersistedIngestWatermark.model_validate_json(raw_bytes)
    except ValidationError:
        return None
    return parsed.last_updated_from


def _persist_ingest_batch(
    envelopes: tuple[ValidatedCoreEnvelope, ...],
    connector: ConnectorPort,
    space_id_arg: str | None,
    ports: BedrockRuntimePorts,
) -> ShortText:
    batch_jcs = encode_jcs_arbitrary([env.model_dump(mode="json") for env in envelopes])
    receipt = ports.artifact_lake.put_blob(
        batch_jcs.encode("utf-8"),
        media_type="application/json",
    )
    watermark_key = (
        space_id_arg.strip()
        if (space_id_arg is not None and space_id_arg.strip())
        else connector.connector_id
    )
    existing = ports.state_store.get_state(INGEST_WATERMARK_NAMESPACE, watermark_key)
    expected_version = existing.version if existing is not None else 0
    candidate_cursor = (
        max(env.core_event.source_event_at for env in envelopes)
        if envelopes
        else datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    )
    prior_cursor = _extract_prior_cursor(existing.payload_bytes) if existing is not None else None
    next_cursor = (
        max(prior_cursor, candidate_cursor) if prior_cursor is not None else candidate_cursor
    )
    wm = _PersistedIngestWatermark(
        connector_id=connector.connector_id,
        envelopes_ingested=len(envelopes),
        last_updated_from=next_cursor,
    )
    wm_jcs = encode_jcs_arbitrary(wm.model_dump(mode="json"))
    now_ms = max(0, int(time.time() * 1000))
    ports.state_store.put_state_cas(
        INGEST_WATERMARK_NAMESPACE,
        watermark_key,
        wm_jcs.encode("utf-8"),
        expected_version=expected_version,
        updated_at_epoch_ms=now_ms,
        spill_artifact_uri=receipt.artifact_uri,
    )
    return receipt.artifact_uri


def _handle_ingest(
    args: argparse.Namespace,
    root: Path,
    deps: AugurCliDependencies | None,
    stdout: io.TextIOBase,
) -> int:
    should_persist = bool(args.persist)
    ports = _resolve_ports_for_cli(args, root, deps) if should_persist else None
    connector = _resolve_cli_connector(args, root, deps, ports)
    envelopes = _run_coro_sync(
        connector.ingest_batch(limit=int(args.limit)),
        timeout_sec=_resolve_coro_timeout(deps),
    )
    persisted_uri: ShortText | None = None
    if should_persist:
        active_ports = ports if ports is not None else _resolve_ports_for_cli(args, root, deps)
        raw_space = str(args.space_id) if args.space_id is not None else None
        persisted_uri = _persist_ingest_batch(envelopes, connector, raw_space, active_ports)
    report = CliIngestReport(
        connector_id=connector.connector_id,
        envelopes_ingested=len(envelopes),
        envelopes=envelopes,
        persisted_artifact_uri=persisted_uri,
    )
    _emit(stdout, report.model_dump_json(indent=2))
    return 0


def _handle_publish(
    args: argparse.Namespace,
    root: Path,
    deps: AugurCliDependencies | None,
    stdout: io.TextIOBase,
) -> int:
    dossier_cp = ContainedPath.from_parts(root, str(args.dossier_rel))
    dossier = EpistemicDossier.model_validate_json(read_bounded_text(dossier_cp))
    admitted_claims = select_projectable_claims(dossier)
    structure_arg = str(args.structure_id) if args.structure_id is not None else None
    target_date_arg = str(args.target_date) if args.target_date is not None else None
    cfg = CapacitiesConnectorConfig(
        space_id=str(args.space_id),
        credential_ref=parse_credential_vault_uri(str(args.credential_uri)),
        api_version=str(args.api_version),
        default_structure_id=structure_arg,
    )
    mode = CapacitiesDraftMode(str(args.target_mode))
    preview_title = f"[Augur Draft] {dossier.query[:96]}"
    if not bool(args.apply):
        if args.bedrock_manifest is not None:
            _ = resolve_contained_manifest_path(root, str(args.bedrock_manifest))
        dry_report = CliPublishReport(
            dry_run=True,
            dossier_id=dossier.dossier_id,
            space_id=cfg.space_id,
            target_mode=mode,
            preview_title=preview_title,
            claim_count=len(admitted_claims),
            receipt=None,
        )
        _emit(stdout, dry_report.model_dump_json(indent=2))
        return 0

    ports = _resolve_ports_for_cli(args, root, deps)
    receipt = _run_coro_sync(
        publish_dossier_to_capacities(
            dossier,
            cfg,
            state_store=ports.state_store,
            secret_provider=(deps.secret_provider if deps is not None else None),
            target_mode=mode,
            structure_id=structure_arg,
            target_date=target_date_arg,
            http_client=(deps.http_client if deps is not None else None),
        ),
        timeout_sec=_resolve_coro_timeout(deps),
    )
    applied_report = CliPublishReport(
        dry_run=False,
        dossier_id=dossier.dossier_id,
        space_id=cfg.space_id,
        target_mode=mode,
        preview_title=preview_title,
        claim_count=len(admitted_claims),
        receipt=receipt,
    )
    _emit(stdout, applied_report.model_dump_json(indent=2))
    return 0


def _handle_mcp(
    args: argparse.Namespace,
    root: Path,
    deps: AugurCliDependencies | None,
) -> int:
    mcp_root = (
        ContainedPath.from_parts(root, args.mcp_root).resolved_path
        if args.mcp_root is not None
        else root
    )
    mcp_deps = (
        AugurMcpDependencies(
            search_provider=deps.search_provider,
            artifact_lake=deps.artifact_lake,
            hybrid_index=deps.hybrid_index,
            state_store=deps.state_store,
            corpus_graph=deps.corpus_graph,
            window_extractor_override=deps.window_extractor_override,
            cluster_adjudicator_override=deps.cluster_adjudicator_override,
            compiler_model_override=deps.compiler_model_override,
            adjudicator_model_override=deps.adjudicator_model_override,
            synthesizer_model_override=deps.synthesizer_model_override,
            falsifier_model_override=deps.falsifier_model_override,
        )
        if deps is not None
        else None
    )
    connectors: list[ConnectorPort] = list(deps.connectors) if deps is not None else []
    if args.space_id is not None and not any(c.connector_id == "capacities" for c in connectors):
        ports = _resolve_ports_for_cli(args, mcp_root, deps)
        connectors.append(_build_capacities_connector(args, ports.state_store, deps))
    manifest_arg = str(args.bedrock_manifest) if args.bedrock_manifest is not None else None
    run_augur_mcp_stdio(
        workspace_root=mcp_root,
        connectors=tuple(connectors),
        session_ceiling=MutationPosture(str(args.posture)),
        runtime_deps=mcp_deps,
        bedrock_manifest=manifest_arg,
    )
    return 0


def _build_graph_cli_overrides(deps: AugurCliDependencies | None) -> GraphCliOverrides:
    if deps is None:
        return GraphCliOverrides()
    return GraphCliOverrides(
        window_extractor=deps.window_extractor_override,
        cluster_adjudicator=deps.cluster_adjudicator_override,
        compiler_model=deps.compiler_model_override,
        adjudicator_model=deps.adjudicator_model_override,
    )


def _dispatch_graph_cli(
    args: argparse.Namespace,
    root: Path,
    deps: AugurCliDependencies | None,
    stdout: io.TextIOBase,
) -> int | None:
    timeout = _resolve_coro_timeout(deps)

    def _sync[T](coro: Coroutine[object, object, T]) -> T:
        return _run_coro_sync(coro, timeout_sec=timeout)

    overrides = _build_graph_cli_overrides(deps)
    if args.command == "compile-doc":
        ports = _resolve_ports_for_cli(args, root, deps)
        return handle_compile_doc_cli(args, root, ports, overrides, _sync, stdout)
    if args.command == "outline":
        ports = _resolve_ports_for_cli(args, root, deps)
        return handle_outline_cli(args, root, ports, stdout)
    if args.command == "correlate":
        ports = _resolve_ports_for_cli(args, root, deps)
        return handle_correlate_cli(args, root, ports, overrides, _sync, stdout)
    if args.command == "benchmark-crucible":
        ports = _resolve_ports_for_cli(args, root, deps)
        return handle_benchmark_crucible_cli(args, root, ports, overrides, _sync, stdout)
    return None


def _dispatch_cli(
    args: argparse.Namespace,
    root: Path,
    deps: AugurCliDependencies | None,
    stdout: io.TextIOBase,
) -> int:
    graph_rc = _dispatch_graph_cli(args, root, deps, stdout)
    if graph_rc is not None:
        return graph_rc
    if args.command == "research":
        return _handle_research(args, root, deps, stdout)
    if args.command == "ingest":
        return _handle_ingest(args, root, deps, stdout)
    if args.command == "publish":
        return _handle_publish(args, root, deps, stdout)
    if args.command == "mcp":
        return _handle_mcp(args, root, deps)
    audit = seal_augur_workspace(
        root,
        output_dir=args.output_dir,
        charter_rel=str(args.charter),
        dossier_rel=str(args.dossier),
        blueprint_rel=str(args.blueprint),
        gate_runner=(deps.gate_runner_override if deps is not None else None),
    )
    _emit(stdout, audit.to_markdown())
    return 0


def _format_cli_exception(exc: BaseException) -> str:
    cls_name = type(exc).__name__
    msg = str(exc).strip()
    return f"{cls_name}: {msg}" if msg else cls_name


@jezz_callable
def run_augur_cli(
    argv: CliArgvSeq,
    *,
    stdout: GuardedStream,
    stderr: GuardedStream,
    workspace_root: Path | None = None,
    deps: AugurCliDependencies | None = None,
) -> CliExitCode:
    """Execute an Augur CLI subcommand with stream injection and dry-run gating (INV-010)."""
    root = workspace_root.resolve() if workspace_root is not None else Path.cwd().resolve()
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv))
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 2
        return 0 if code == 0 else 2

    try:
        rc = _dispatch_cli(args, root, deps, stdout)
    except (
        CasConflictError,
        FileNotFoundError,
        ImportError,
        ValidationError,
        ValueError,
        TypeError,
        RuntimeError,
        TimeoutError,
        OSError,
        httpx.HTTPError,
    ) as exc:
        _emit(stderr, f"augur error: {_format_cli_exception(exc)}")
        return 1
    return 0 if rc == 0 else 1


@jezz_callable
def main() -> None:
    """Console script entrypoint for the ``augur`` CLI."""
    out_stream = sys.stdout if isinstance(sys.stdout, io.TextIOBase) else io.StringIO()
    err_stream = sys.stderr if isinstance(sys.stderr, io.TextIOBase) else io.StringIO()
    rc = run_augur_cli(tuple(sys.argv[1:64]), stdout=out_stream, stderr=err_stream)
    raise SystemExit(rc)
