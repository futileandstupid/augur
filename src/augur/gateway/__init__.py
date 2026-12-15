"""Public perimeter exports for ``augur.gateway`` CLI, stdio MCP server, and atomic sealer."""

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
    "CliExitCode",
    "CliIngestReport",
    "CliPublishReport",
    "GuardedGateRunner",
    "GuardedMcpServer",
    "McpCapabilitiesReport",
    "McpConnectorIngestReport",
    "SealedArtifactText",
    "atomic_write_contained_text",
    "build_augur_mcp_server",
    "main",
    "run_augur_cli",
    "run_augur_mcp_stdio",
    "seal_augur_workspace",
)
