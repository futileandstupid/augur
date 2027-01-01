"""Public perimeter exports for ``augur.gateway`` CLI, stdio MCP server, and atomic sealer."""

from augur.gateway._cli_graph import CliCompileDocReport, CliOutlineReport
from augur.gateway._mcp_graph import McpCompileDocumentReport, McpOutlineReport
from augur.gateway.bedrock_runtime import (
    BedrockPortOverrides,
    BedrockRuntimePorts,
    GuardedGraphPort,
    resolve_bedrock_runtime_ports,
    resolve_contained_manifest_path,
)
from augur.gateway.cli import (
    AugurCliDependencies,
    CliExitCode,
    CliIngestReport,
    CliPublishReport,
    main,
    run_augur_cli,
)
from augur.gateway.mcp_server import (
    AugurMcpDependencies,
    GuardedMcpServer,
    McpCapabilitiesReport,
    McpConnectorIngestReport,
    build_augur_mcp_server,
    run_augur_mcp_stdio,
)
from augur.gateway.sealer import (
    GuardedGateRunner,
    SealedArtifactText,
    atomic_write_contained_text,
    seal_augur_workspace,
)

__all__ = (
    "AugurCliDependencies",
    "AugurMcpDependencies",
    "BedrockPortOverrides",
    "BedrockRuntimePorts",
    "CliCompileDocReport",
    "CliExitCode",
    "CliIngestReport",
    "CliOutlineReport",
    "CliPublishReport",
    "GuardedGateRunner",
    "GuardedGraphPort",
    "GuardedMcpServer",
    "McpCapabilitiesReport",
    "McpCompileDocumentReport",
    "McpConnectorIngestReport",
    "McpOutlineReport",
    "SealedArtifactText",
    "atomic_write_contained_text",
    "build_augur_mcp_server",
    "main",
    "resolve_bedrock_runtime_ports",
    "resolve_contained_manifest_path",
    "run_augur_cli",
    "run_augur_mcp_stdio",
    "seal_augur_workspace",
)
