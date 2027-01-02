"""Stdio MCP server compatible with Antigravity and Proton Lumo Desktop (INV-010)."""

import asyncio
import functools
import inspect
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Annotated, Final

import httpx
from alloy.domain import ValidatedCoreEnvelope
from bedrock.domain import (
    ArtifactLakePort,
    CasConflictError,
    CorpusGraphPort,
    HybridIndexPort,
    OperationalStatePort,
)
from jezz.agents.providers import GuardedProviderModel
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    WIRE_TUPLE_VALIDATOR,
    IdentifierStr,
    InstanceGuard,
    NonNegativeInt,
    ShortText,
    jezz_callable,
)
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field, ValidationError

from augur.compiler import ClusterAdjudicatorPort, WindowExtractionPort
from augur.domain import (
    BoundedAgentTurnTimeoutSec,
    BoundedIngestBatchLimit,
    ConnectorCapabilitySpec,
    ConnectorPort,
    EpistemicDossier,
    MutationPosture,
    MutationPostureRank,
    SearchProviderPort,
    admits_callable_posture,
)
from augur.gateway._mcp_graph import (
    GraphMcpPortBundle,
    register_graph_mcp_tools,
)
from augur.gateway.bedrock_runtime import (
    BedrockPortOverrides,
    resolve_bedrock_runtime_ports,
    resolve_contained_manifest_path,
)
from augur.kernel import (
    BoundedMaxSources,
    HybridWebSearchAdapter,
    ResearchRunConfig,
    run_epistemic_research,
)

type GuardedMcpServer = Annotated[MCPServer[object], InstanceGuard(MCPServer)]
type GuardedConnector = Annotated[ConnectorPort, InstanceGuard(ConnectorPort)]
type ConnectorSeq = Annotated[Sequence[GuardedConnector], Field(max_length=32)]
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

_SERVER_VERSION: Final[str] = "0.5.1"
_MCP_TOOL_BOUNDARY_ERRORS: Final[tuple[type[BaseException], ...]] = (
    CasConflictError,
    ValidationError,
    ValueError,
    TypeError,
    RuntimeError,
    OSError,
    httpx.HTTPError,
)
_INSTRUCTIONS: Final[str] = (
    "Augur Epistemic Research & Dual-Plane Capability Hub (compatible with Antigravity and "
    "Proton Lumo Desktop). Surfaces verified ProvenanceSpan research, Plane A Alloy ingestion, "
    "and posture-clamped READ_ONLY / DRAFT_ONLY Plane B connector tools."
)
_READ_ONLY_ANNOTATIONS: Final[ToolAnnotations] = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=True,
)


class AugurMcpDependencies(BaseModel):
    """Optional runtime port overrides injected into ``build_augur_mcp_server``."""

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
    synthesizer_model_override: GuardedProviderModel | None = None
    falsifier_model_override: GuardedProviderModel | None = None


class McpCapabilitiesReport(BaseModel):
    """Structured MCP listing of Plane B connector tools admitted by session posture."""

    model_config = STRICT_FROZEN_CONFIG

    session_ceiling: MutationPosture
    effective_ceiling_rank: MutationPostureRank
    admitted_capabilities: Annotated[
        tuple[ConnectorCapabilitySpec, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=128),
    ] = ()


class McpConnectorIngestReport(BaseModel):
    """Structured MCP report for Plane A connector ingestion into Alloy CoreEvent envelopes."""

    model_config = STRICT_FROZEN_CONFIG

    connector_id: IdentifierStr
    envelopes_ingested: NonNegativeInt
    envelopes: Annotated[
        tuple[ValidatedCoreEnvelope, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=500),
    ] = ()


def _clamp_mcp_ceiling_rank(session_ceiling: MutationPosture) -> MutationPostureRank:
    if session_ceiling == MutationPosture.READ_ONLY:
        return 0
    return 1


def _annotations_for_spec(spec: ConnectorCapabilitySpec) -> ToolAnnotations:
    return ToolAnnotations(
        read_only_hint=(spec.posture_rank == 0),
        destructive_hint=False,
        idempotent_hint=spec.idempotent,
        open_world_hint=True,
    )


def _resolve_mcp_research_ports(
    anchor: Path,
    deps: AugurMcpDependencies | None,
    bedrock_manifest: ShortText | None = None,
) -> tuple[SearchProviderPort, ArtifactLakePort, HybridIndexPort]:
    overrides = BedrockPortOverrides(
        artifact_lake=(deps.artifact_lake if deps is not None else None),
        hybrid_index=(deps.hybrid_index if deps is not None else None),
    )
    ports = resolve_bedrock_runtime_ports(
        anchor,
        manifest_path=bedrock_manifest,
        overrides=overrides,
    )
    search: SearchProviderPort = (
        deps.search_provider
        if (deps is not None and deps.search_provider is not None)
        else HybridWebSearchAdapter()
    )
    return search, ports.artifact_lake, ports.hybrid_index


def _format_mcp_tool_error(exc: BaseException) -> str:
    cls_name = type(exc).__name__
    msg = str(exc).strip()
    return f"{cls_name}: {msg}" if msg else cls_name


async def _execute_mcp_research(
    anchor: Path,
    deps: AugurMcpDependencies | None,
    config: ResearchRunConfig,
    bedrock_manifest: ShortText | None = None,
) -> EpistemicDossier:
    try:
        search, lake, index = _resolve_mcp_research_ports(
            anchor,
            deps,
            bedrock_manifest=bedrock_manifest,
        )
        return await run_epistemic_research(
            config,
            search_provider=search,
            artifact_lake=lake,
            hybrid_index=index,
            synthesizer_runtime_model=(
                deps.synthesizer_model_override if deps is not None else None
            ),
            falsifier_runtime_model=(deps.falsifier_model_override if deps is not None else None),
        )
    except _MCP_TOOL_BOUNDARY_ERRORS as exc:
        raise ToolError(_format_mcp_tool_error(exc)) from exc


async def _execute_mcp_connector_ingest(
    connector_by_id: Mapping[str, ConnectorPort],
    connector_id: str,
    limit: BoundedIngestBatchLimit,
) -> McpConnectorIngestReport:
    connector = connector_by_id.get(connector_id)
    if connector is None:
        known = sorted(connector_by_id)
        msg = f"Unknown connector_id '{connector_id}'. Registered connectors: {known}."
        raise ToolError(msg)
    try:
        envelopes = await connector.ingest_batch(limit=limit)
    except _MCP_TOOL_BOUNDARY_ERRORS as exc:
        raise ToolError(_format_mcp_tool_error(exc)) from exc
    return McpConnectorIngestReport(
        connector_id=connector.connector_id,
        envelopes_ingested=len(envelopes),
        envelopes=envelopes,
    )


def _build_async_connector_wrapper(
    handler: Callable[..., Awaitable[object]],
) -> Callable[..., Awaitable[object]]:
    @functools.wraps(handler)
    async def _wrapped_async(*args: object, **kwargs: object) -> object:
        try:
            return await handler(*args, **kwargs)
        except ToolError:
            raise
        except _MCP_TOOL_BOUNDARY_ERRORS as exc:
            raise ToolError(_format_mcp_tool_error(exc)) from exc

    return _wrapped_async


def _build_sync_connector_wrapper(handler: Callable[..., object]) -> Callable[..., object]:
    @functools.wraps(handler)
    def _wrapped_sync(*args: object, **kwargs: object) -> object:
        try:
            return handler(*args, **kwargs)
        except ToolError:
            raise
        except _MCP_TOOL_BOUNDARY_ERRORS as exc:
            raise ToolError(_format_mcp_tool_error(exc)) from exc

    return _wrapped_sync


def _wrap_connector_tool_handler(handler: Callable[..., object]) -> Callable[..., object]:
    if inspect.iscoroutinefunction(handler):
        return _build_async_connector_wrapper(handler)
    return _build_sync_connector_wrapper(handler)


def _register_posture_filtered_connectors(
    server: MCPServer[object],
    connectors: Sequence[ConnectorPort],
    effective_rank: MutationPostureRank,
) -> tuple[ConnectorCapabilitySpec, ...]:
    admitted_specs: list[ConnectorCapabilitySpec] = []
    for connector in connectors:
        for bound in connector.bind_capabilities():
            if not admits_callable_posture(effective_rank, bound.spec.posture_rank):
                continue
            admitted_specs.append(bound.spec)
            server.add_tool(
                _wrap_connector_tool_handler(bound.handler),
                name=bound.spec.name,
                title=bound.spec.name,
                description=bound.spec.description,
                annotations=_annotations_for_spec(bound.spec),
            )
    return tuple(admitted_specs)


@jezz_callable
def build_augur_mcp_server(
    workspace_root: Path | None = None,
    *,
    connectors: ConnectorSeq = (),
    session_ceiling: MutationPosture = MutationPosture.DRAFT_ONLY,
    runtime_deps: AugurMcpDependencies | None = None,
    bedrock_manifest: ShortText | None = None,
) -> GuardedMcpServer:
    """Build stdio MCP server exposing READ_ONLY and DRAFT_ONLY tools (INV-010, INV-026)."""
    anchor = workspace_root.resolve() if workspace_root is not None else Path.cwd().resolve()
    if bedrock_manifest is not None:
        _ = resolve_contained_manifest_path(anchor, bedrock_manifest)
    effective_rank = _clamp_mcp_ceiling_rank(session_ceiling)
    effective_posture = (
        MutationPosture.READ_ONLY if effective_rank == 0 else MutationPosture.DRAFT_ONLY
    )
    connector_by_id = {c.connector_id: c for c in connectors}
    server: MCPServer[object] = MCPServer(
        name="augur",
        title="Augur Epistemic Research & Dual-Plane Capability Hub",
        instructions=_INSTRUCTIONS,
        version=_SERVER_VERSION,
        log_level="WARNING",
    )
    admitted_specs = _register_posture_filtered_connectors(server, connectors, effective_rank)

    def _list_capabilities() -> McpCapabilitiesReport:
        return McpCapabilitiesReport(
            session_ceiling=effective_posture,
            effective_ceiling_rank=effective_rank,
            admitted_capabilities=admitted_specs,
        )

    async def _research_tool(
        query: ShortText,
        dossier_id: IdentifierStr = "DOS-MCP-01",
        synthesizer_model: IdentifierStr = "google:gemini-3.8-flash",
        falsifier_model: IdentifierStr = "anthropic:claude-sonnet-4-6",
        max_sources: BoundedMaxSources = 5,
        agent_timeout_sec: BoundedAgentTurnTimeoutSec = 120,
    ) -> EpistemicDossier:
        cfg = ResearchRunConfig(
            dossier_id=dossier_id,
            query=query,
            synthesizer_model=synthesizer_model,
            falsifier_model=falsifier_model,
            max_sources=max_sources,
            agent_timeout_sec=agent_timeout_sec,
        )
        return await _execute_mcp_research(
            anchor,
            runtime_deps,
            cfg,
            bedrock_manifest=bedrock_manifest,
        )

    async def _ingest_connector_tool(
        connector_id: IdentifierStr,
        limit: BoundedIngestBatchLimit = 25,
    ) -> McpConnectorIngestReport:
        return await _execute_mcp_connector_ingest(connector_by_id, connector_id, limit)

    server.add_tool(
        _list_capabilities,
        name="augur_list_capabilities",
        title="List Posture-Admitted Plane B Capabilities",
        description="Return effective MCP session posture and admitted connector capability specs.",
        annotations=_READ_ONLY_ANNOTATIONS,
        structured_output=True,
    )
    server.add_tool(
        _research_tool,
        name="augur_research",
        title="Execute Provenance-Verified Cross-Family Research",
        description="Archive sources to bedrock, synthesize claims, and audit via distinct family.",
        annotations=_READ_ONLY_ANNOTATIONS,
        structured_output=True,
    )
    server.add_tool(
        _ingest_connector_tool,
        name="augur_ingest_connector",
        title="Ingest Plane A Connector Batch Into Alloy Envelopes",
        description="Normalize upstream connector records into Alloy ValidatedCoreEnvelopes.",
        annotations=_READ_ONLY_ANNOTATIONS,
        structured_output=True,
    )
    graph_bundle = GraphMcpPortBundle(
        overrides=BedrockPortOverrides(
            artifact_lake=(runtime_deps.artifact_lake if runtime_deps is not None else None),
            hybrid_index=(runtime_deps.hybrid_index if runtime_deps is not None else None),
            state_store=(runtime_deps.state_store if runtime_deps is not None else None),
            corpus_graph=(runtime_deps.corpus_graph if runtime_deps is not None else None),
        ),
        window_extractor=(
            runtime_deps.window_extractor_override if runtime_deps is not None else None
        ),
        cluster_adjudicator=(
            runtime_deps.cluster_adjudicator_override if runtime_deps is not None else None
        ),
        compiler_model_override=(
            runtime_deps.compiler_model_override if runtime_deps is not None else None
        ),
        adjudicator_model_override=(
            runtime_deps.adjudicator_model_override if runtime_deps is not None else None
        ),
    )
    register_graph_mcp_tools(
        server,
        anchor=anchor,
        bundle=graph_bundle,
        bedrock_manifest=bedrock_manifest,
    )
    return server


@jezz_callable
def run_augur_mcp_stdio(
    workspace_root: Path | None = None,
    *,
    connectors: ConnectorSeq = (),
    session_ceiling: MutationPosture = MutationPosture.DRAFT_ONLY,
    runtime_deps: AugurMcpDependencies | None = None,
    bedrock_manifest: ShortText | None = None,
) -> None:
    """Run the Augur stdio MCP server for Antigravity or Proton Lumo Desktop."""
    server = build_augur_mcp_server(
        workspace_root=workspace_root,
        connectors=connectors,
        session_ceiling=session_ceiling,
        runtime_deps=runtime_deps,
        bedrock_manifest=bedrock_manifest,
    )
    asyncio.run(server.run_stdio_async())
