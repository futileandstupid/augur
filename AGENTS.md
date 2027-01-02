# `augur` — Statutory Workspace Instructions

## Role & Topological Dependencies
`futileandstupid/augur` depends downward on `jezz@v0.9.4`, `bedrock@v0.2.0`, and `alloy@v0.2.0` under **Permit-and-Contract Engineering (`PCE`)** and **Jezz Software Building Code (`JBC` Edition 1.3)**:
- Zero hardcoded filesystem paths (`JBC-SEC-006`), personal Capacities `space_id`s, or API secrets (`JBC-SEC-002`). All host paths derive from `ContainedPath` anchors; all tokens resolve via `CredentialVaultUriRef` (`pass://`, `keychain://`, `op://`, `env://`).
- `pydantic-ai-harness[codemode]` (`CodeMode` over `pydantic-monty`) is isolated strictly inside `augur/sandbox` (`0` `pydantic_ai_harness` imports in `augur/domain`), and oversized tool outputs spill directly to `bedrock`'s content-addressed `ArtifactLakePort` (`WrapToolExecuteHandler`), never `.pydantic-ai-harness/tool-output/`.
- Capacities REST API 2.0 (`https://api.capacities.io`) structurally omits `DEL /object` and `DEL /block` endpoints and enforces correlation-key deduplication via `bedrock`'s `OperationalStatePort`.

## Compartment Topology (`src/augur/`)
- `augur/domain` — Frozen Pydantic v2 schemas (`EpistemicDossier`, `SynthesizedClaim`, `FalsificationVerdict`, `MontyResourceEnvelope`, `ConnectorCapabilitySpec`), Z3-proved Monty bounds, posture-rank admission, & cross-family routing kernels, and `ConnectorPort` / `SearchProviderPort` protocols.
- `augur/sandbox` — Monty `CodeMode` toolset firewall (`FilteredToolset`, `ApprovalRequiredToolset`, `ty` stubs) and `ArtifactLakeSpillCapability`.
- `augur/connectors` — Capacities REST API 2.0 Dual-Plane Connector (`alloy` `CoreEvent` ingest + Monty/MCP interactive callables).
- `augur/kernel` — General Research Agent orchestrator (`SearchProviderPort`, `bedrock` snapshot archiving, cross-family claim-falsification lens, `antigravity:*` / vault model resolver).
- `augur/compiler` — 3-Pass checkpointed document graph compiler (`spine`, `window_compiler`, `linker`) and cross-document `$G_\Sigma$` corpus correlator (`correlator`).
- `augur/gateway` — `augur` CLI (`research`, `ingest`, `publish [--apply]`, `compile-doc`, `outline`, `correlate`, `benchmark-crucible`, `mcp`, `seal`) and stdio MCP server (compatible with Antigravity and Proton Lumo Desktop).
