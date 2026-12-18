"""Stream-injected Augur CLI for research, connector ingest, dry-run publish, MCP, and seal."""

import argparse
import asyncio
import concurrent.futures
import io
import sys
from collections.abc import Coroutine, Sequence
from pathlib import Path
from typing import Annotated, Final

import httpx
from alloy.domain import ValidatedCoreEnvelope
from bedrock.domain import (
    ArtifactLakePort,
    CasConflictError,
    HybridIndexPort,
    OperationalStatePort,
    parse_credential_vault_uri,
)
from bedrock.index import LanceHybridIndex
from bedrock.local import LocalCasArtifactLake, LocalSqliteStateStore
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

from augur.connectors import (
    CapacitiesConnector,
    CapacitiesConnectorConfig,
    CapacitiesDraftMode,
    CapacitiesDraftPublishReceipt,
    publish_dossier_to_capacities,
)
from augur.domain import ConnectorPort, EpistemicDossier, MutationPosture, SearchProviderPort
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
type GuardedConnector = Annotated[ConnectorPort, InstanceGuard(ConnectorPort)]
type GuardedHttpClient = Annotated[httpx.AsyncClient, InstanceGuard(httpx.AsyncClient)]
type BoundedCliTimeoutSec = Annotated[FiniteFloat, Field(gt=0.0, le=600.0)]

_CLI_CORO_TIMEOUT_SEC: Final[float] = 600.0


class AugurCliDependencies(BaseModel):
    """Injectable runtime ports and clients for hermetic ``run_augur_cli`` execution."""

    model_config = STRICT_FROZEN_CONFIG

    search_provider: GuardedSearchPort | None = None
    artifact_lake: GuardedLakePort | None = None
    hybrid_index: GuardedIndexPort | None = None
    state_store: GuardedStatePort | None = None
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

    p_ing = sub.add_parser("ingest", help="Execute Plane A connector ingestion into Alloy Core.")
    p_ing.add_argument("--connector", dest="connector_id", default="capacities")
    p_ing.add_argument("--limit", dest="limit", type=int, default=25)
    p_ing.add_argument("--space-id", dest="space_id", default=None)
    p_ing.add_argument(
        "--credential-uri",
        dest="credential_uri",
        default="env://CAPACITIES_API_TOKEN",
    )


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
        default="markdown_object",
    )
    p_pub.add_argument("--apply", action="store_true", default=False)

    p_mcp = sub.add_parser("mcp", help="Run stdio MCP server (Antigravity & Proton Lumo).")
    p_mcp.add_argument("--root", dest="mcp_root", type=Path, default=None)
    p_mcp.add_argument(
        "--posture",
        dest="posture",
        choices=("read_only", "draft_only"),
        default="draft_only",
    )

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
    return parser


def _resolve_coro_timeout(deps: AugurCliDependencies | None) -> float:
    return deps.cli_timeout_sec if deps is not None else _CLI_CORO_TIMEOUT_SEC


def _handle_research(
    args: argparse.Namespace,
    root: Path,
    deps: AugurCliDependencies | None,
    stdout: io.TextIOBase,
) -> int:
    lake: ArtifactLakePort = (
        deps.artifact_lake
        if (deps is not None and deps.artifact_lake is not None)
        else LocalCasArtifactLake(ContainedPath.from_parts(root, ".augur/lake"))
    )
    index: HybridIndexPort = (
        deps.hybrid_index
        if (deps is not None and deps.hybrid_index is not None)
        else LanceHybridIndex(ContainedPath.from_parts(root, ".augur/lance"), artifact_lake=lake)
    )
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
            artifact_lake=lake,
            hybrid_index=index,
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
) -> ConnectorPort:
    target_id = str(args.connector_id)
    if deps is not None:
        for candidate in deps.connectors:
            if candidate.connector_id == target_id:
                return candidate
    if target_id == "capacities" and args.space_id is not None:
        store: OperationalStatePort = (
            deps.state_store
            if (deps is not None and deps.state_store is not None)
            else LocalSqliteStateStore(ContainedPath.from_parts(root, ".augur/state.db"))
        )
        cfg = CapacitiesConnectorConfig(
            space_id=str(args.space_id),
            credential_ref=parse_credential_vault_uri(str(args.credential_uri)),
        )
        return CapacitiesConnector(
            cfg,
            state_store=store,
            secret_provider=(deps.secret_provider if deps is not None else None),
            http_client=(deps.http_client if deps is not None else None),
        )
    msg = f"Connector '{target_id}' is not registered (supply --space-id for capacities)."
    raise ValueError(msg)


def _handle_ingest(
    args: argparse.Namespace,
    root: Path,
    deps: AugurCliDependencies | None,
    stdout: io.TextIOBase,
) -> int:
    connector = _resolve_cli_connector(args, root, deps)
    envelopes = _run_coro_sync(
        connector.ingest_batch(limit=int(args.limit)),
        timeout_sec=_resolve_coro_timeout(deps),
    )
    report = CliIngestReport(
        connector_id=connector.connector_id,
        envelopes_ingested=len(envelopes),
        envelopes=envelopes,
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
    cfg = CapacitiesConnectorConfig(
        space_id=str(args.space_id),
        credential_ref=parse_credential_vault_uri(str(args.credential_uri)),
    )
    mode = CapacitiesDraftMode(str(args.target_mode))
    preview_title = f"[Augur Draft] {dossier.query[:96]}"
    if not bool(args.apply):
        dry_report = CliPublishReport(
            dry_run=True,
            dossier_id=dossier.dossier_id,
            space_id=cfg.space_id,
            target_mode=mode,
            preview_title=preview_title,
            claim_count=len(dossier.claims),
            receipt=None,
        )
        _emit(stdout, dry_report.model_dump_json(indent=2))
        return 0

    store: OperationalStatePort = (
        deps.state_store
        if (deps is not None and deps.state_store is not None)
        else LocalSqliteStateStore(ContainedPath.from_parts(root, ".augur/state.db"))
    )
    receipt = _run_coro_sync(
        publish_dossier_to_capacities(
            dossier,
            cfg,
            state_store=store,
            secret_provider=(deps.secret_provider if deps is not None else None),
            target_mode=mode,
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
        claim_count=len(dossier.claims),
        receipt=receipt,
    )
    _emit(stdout, applied_report.model_dump_json(indent=2))
    return 0


def _dispatch_cli(
    args: argparse.Namespace,
    root: Path,
    deps: AugurCliDependencies | None,
    stdout: io.TextIOBase,
) -> int:
    if args.command == "research":
        return _handle_research(args, root, deps, stdout)
    if args.command == "ingest":
        return _handle_ingest(args, root, deps, stdout)
    if args.command == "publish":
        return _handle_publish(args, root, deps, stdout)
    if args.command == "mcp":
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
                synthesizer_model_override=deps.synthesizer_model_override,
                falsifier_model_override=deps.falsifier_model_override,
            )
            if deps is not None
            else None
        )
        run_augur_mcp_stdio(
            workspace_root=mcp_root,
            connectors=(deps.connectors if deps is not None else ()),
            session_ceiling=MutationPosture(str(args.posture)),
            runtime_deps=mcp_deps,
        )
        return 0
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
