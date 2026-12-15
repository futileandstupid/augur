"""Verification suite for Augur CLI dry-run gate, stdio MCP posture filter, and atomic sealer."""

import io
import json
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import httpx
import pytest
from bedrock.domain import parse_credential_vault_uri
from bedrock.index import LanceHybridIndex
from bedrock.local import LocalCasArtifactLake, LocalSqliteStateStore
from hypothesis import given, settings
from hypothesis import strategies as st
from jezz.agents import WorkspaceSandbox
from jezz.codes import GateAttestation, GateKind
from jezz.codes.polyglot_ir import InspectedUnit
from jezz.guards import ContainedPath
from jezz.secrets import EnvVarSecretProvider
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from augur.connectors import CapacitiesConnector, CapacitiesConnectorConfig
from augur.domain import MutationPosture, SearchQuery, SearchResultItem
from augur.gateway import (
    AugurCliDependencies,
    AugurMcpDependencies,
    atomic_write_contained_text,
    build_augur_mcp_server,
    run_augur_cli,
    seal_augur_workspace,
)
from augur.kernel import HybridWebSearchAdapter

_GW_ROUTES: Final[dict[tuple[str, str], dict[str, object]]] = {
    ("GET", "/spaces"): {"spaces": [{"id": "space-gw", "title": "Gateway"}]},
    ("POST", "/search"): {
        "results": [
            {
                "id": "obj-gw-1",
                "spaceId": "space-gw",
                "structureId": "page",
                "title": "Gateway Research Note",
                "snippet": "MCP posture notes.",
            }
        ]
    },
    ("GET", "/objects"): {
        "objects": [
            {
                "id": "obj-gw-1",
                "spaceId": "space-gw",
                "structureId": "page",
                "title": "Gateway Research Note",
                "markdown": "MCP posture body.",
                "lastUpdated": "2026-12-15T01:00:00.000Z",
            }
        ]
    },
    ("POST", "/object/markdown"): {"id": "draft-gw-500", "status": "created"},
}


def _build_gateway_http_transport(recorded: list[tuple[str, str]]) -> httpx.MockTransport:
    def _handler(request: httpx.Request) -> httpx.Response:
        recorded.append((request.method, request.url.path))
        if request.url.path == "/doc":
            return httpx.Response(
                200,
                text="Atomic sibling os.replace guarantees crash-consistent dossier sealing.",
                headers={"content-type": "text/plain; charset=utf-8"},
            )
        payload = _GW_ROUTES.get((request.method, request.url.path))
        if payload is not None:
            return httpx.Response(200, json=payload)
        return httpx.Response(404, json={"error": "not found"})

    return httpx.MockTransport(_handler)


def _build_synth_and_falsifier(
    index: LanceHybridIndex,
) -> tuple[FunctionModel, FunctionModel]:
    def _synth_fn(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        hits = index.search_hybrid("augur_research", "quantum provenance", top_k=2)
        sp = hits[0].passage.provenance
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "claims": [
                            {
                                "claim_id": "CLM-GW-01",
                                "statement": "Atomic replacement prevents partial JSON reads.",
                                "confidence": 0.96,
                                "provenance_spans": [
                                    {
                                        "artifact_uri": sp.artifact_uri,
                                        "artifact_sha256": sp.artifact_sha256,
                                        "start_byte": 0,
                                        "end_byte": min(20, sp.end_byte),
                                    }
                                ],
                            }
                        ]
                    },
                )
            ]
        )

    def _falsifier_fn(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "outcome": "supported",
                        "rationale": "Corroborated by archived source bytes.",
                        "contradicting_spans": [],
                    },
                )
            ]
        )

    return FunctionModel(_synth_fn), FunctionModel(_falsifier_fn)


def _assemble_cli_deps(
    tmp_path: Path,
    http_client: httpx.AsyncClient,
) -> tuple[AugurCliDependencies, CapacitiesConnector]:
    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "lake"))
    index = LanceHybridIndex(ContainedPath.from_parts(tmp_path, "lance"), artifact_lake=lake)
    state_store = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "state.db"))
    secrets = EnvVarSecretProvider(environ={"CAPACITIES_API_TOKEN": "gw-secret-token"})

    async def _search_fn(_query: SearchQuery) -> tuple[SearchResultItem, ...]:
        return (
            SearchResultItem(
                url="https://docs.example.org/doc",
                title="Atomic Sealing",
                snippet="Crash-consistent writes.",
            ),
        )

    search_adapter = HybridWebSearchAdapter(search_backend=_search_fn, http_client=http_client)
    cap_cfg = CapacitiesConnectorConfig(
        space_id="space-gw",
        credential_ref=parse_credential_vault_uri("env://CAPACITIES_API_TOKEN"),
    )
    connector = CapacitiesConnector(
        cap_cfg,
        state_store=state_store,
        secret_provider=secrets,
        http_client=http_client,
    )
    synth_model, fals_model = _build_synth_and_falsifier(index)
    deps = AugurCliDependencies(
        search_provider=search_adapter,
        artifact_lake=lake,
        hybrid_index=index,
        state_store=state_store,
        connectors=(connector,),
        secret_provider=secrets,
        http_client=http_client,
        synthesizer_model_override=synth_model,
        falsifier_model_override=fals_model,
    )
    return deps, connector


def _invoke_cli_json(
    argv: tuple[str, ...],
    tmp_path: Path,
    deps: AugurCliDependencies,
) -> dict[str, object]:
    out_buf, err_buf = io.StringIO(), io.StringIO()
    rc = run_augur_cli(
        argv,
        stdout=out_buf,
        stderr=err_buf,
        workspace_root=tmp_path,
        deps=deps,
    )
    assert rc == 0
    assert err_buf.getvalue() == ""
    parsed: object = json.loads(out_buf.getvalue())
    assert isinstance(parsed, dict)
    return parsed


async def _verify_mcp_posture_filtering(
    tmp_path: Path,
    connector: CapacitiesConnector,
    deps: AugurCliDependencies,
) -> None:
    mcp_deps = AugurMcpDependencies(
        search_provider=deps.search_provider,
        artifact_lake=deps.artifact_lake,
        hybrid_index=deps.hybrid_index,
        synthesizer_model_override=deps.synthesizer_model_override,
        falsifier_model_override=deps.falsifier_model_override,
    )
    default_mcp = build_augur_mcp_server(
        tmp_path,
        connectors=(connector,),
        runtime_deps=mcp_deps,
    )
    default_tools = {t.name for t in await default_mcp.list_tools()}
    assert "augur_list_capabilities" in default_tools
    assert "augur_research" in default_tools
    assert "capacities_list_spaces" in default_tools
    assert "capacities_publish_draft" in default_tools
    assert "capacities_patch_object" not in default_tools

    cap_call = await default_mcp.call_tool("augur_list_capabilities", {})
    assert isinstance(cap_call, CallToolResult)
    assert not cap_call.is_error

    res_call = await default_mcp.call_tool("augur_research", {"query": "quantum provenance"})
    assert isinstance(res_call, CallToolResult)
    assert not res_call.is_error

    ing_call = await default_mcp.call_tool(
        "augur_ingest_connector",
        {"connector_id": "capacities", "limit": 3},
    )
    assert isinstance(ing_call, CallToolResult)
    assert not ing_call.is_error

    with pytest.raises(ToolError, match="Unknown connector_id"):
        _ = await default_mcp.call_tool(
            "augur_ingest_connector",
            {"connector_id": "nonexistent"},
        )

    ro_mcp = build_augur_mcp_server(
        tmp_path,
        connectors=(connector,),
        session_ceiling=MutationPosture.READ_ONLY,
    )
    ro_tools = {t.name for t in await ro_mcp.list_tools()}
    assert "capacities_list_spaces" in ro_tools
    assert "capacities_publish_draft" not in ro_tools
    assert "capacities_patch_object" not in ro_tools


async def test_augur_cli_dry_run_and_mcp_posture(tmp_path: Path) -> None:
    """CLI defaults publish to dry-run without --apply; MCP exposes <= DRAFT_ONLY tools."""
    recorded: list[tuple[str, str]] = []
    async with httpx.AsyncClient(transport=_build_gateway_http_transport(recorded)) as client:
        deps, connector = _assemble_cli_deps(tmp_path, client)

        _ = _invoke_cli_json(
            ("research", "--query", "quantum provenance", "--output", "dossiers/res.json"),
            tmp_path,
            deps,
        )
        assert (tmp_path / "dossiers" / "res.json").is_file()

        dry_payload = _invoke_cli_json(
            (
                "publish",
                "--dossier",
                "dossiers/res.json",
                "--space-id",
                "space-gw",
                "--credential-uri",
                "env://CAPACITIES_API_TOKEN",
            ),
            tmp_path,
            deps,
        )
        assert dry_payload["dry_run"] is True
        assert dry_payload["receipt"] is None
        assert ("POST", "/object/markdown") not in recorded

        app_payload = _invoke_cli_json(
            (
                "publish",
                "--dossier",
                "dossiers/res.json",
                "--space-id",
                "space-gw",
                "--credential-uri",
                "env://CAPACITIES_API_TOKEN",
                "--apply",
            ),
            tmp_path,
            deps,
        )
        assert app_payload["dry_run"] is False
        receipt_map = app_payload["receipt"]
        assert isinstance(receipt_map, dict)
        assert receipt_map["remote_object_id"] == "draft-gw-500"
        assert ("POST", "/object/markdown") in recorded

        ing_payload = _invoke_cli_json(
            ("ingest", "--connector", "capacities", "--limit", "5"),
            tmp_path,
            deps,
        )
        assert ing_payload["envelopes_ingested"] == 1

        fallback_deps = deps.model_copy(update={"connectors": ()})
        dyn_ing = _invoke_cli_json(
            ("ingest", "--connector", "capacities", "--space-id", "space-gw", "--limit", "2"),
            tmp_path,
            fallback_deps,
        )
        assert dyn_ing["envelopes_ingested"] == 1

        await _verify_mcp_posture_filtering(tmp_path, connector, deps)


class _StubPassingGateRunner:
    """Deterministic DynamicGatePort stub avoiding recursive pytest invocation in unit tests."""

    def __init__(self) -> None:
        self._invocations = 0

    def run_gates(
        self,
        _sandbox: WorkspaceSandbox,
        _units: Sequence[InspectedUnit],
    ) -> tuple[GateAttestation, ...]:
        self._invocations += 1
        return (
            GateAttestation(
                gate_kind=GateKind.DYNAMIC_SUITE,
                tool_name="pytest",
                exit_code=0,
                passed=True,
                checks_executed=30,
                summary=f"stubbed pass #{self._invocations}",
            ),
            GateAttestation(
                gate_kind=GateKind.STATIC_TYPES,
                tool_name="mypy",
                exit_code=0,
                passed=True,
                checks_executed=26,
                summary="Success: no issues found",
            ),
        )


@settings(deadline=None, max_examples=15)
@given(body=st.text(min_size=1, max_size=256))
def test_atomic_write_and_cli_error_paths(body: str) -> None:
    """atomic_write_contained_text leaves zero .tmp files; CLI reports errors on stderr."""
    with tempfile.TemporaryDirectory() as raw_dir:
        sandbox_dir = Path(raw_dir).resolve()
        target = ContainedPath.from_parts(sandbox_dir, "nested/atomic.json")
        atomic_write_contained_text(target, body)
        assert target.resolved_path.read_bytes().decode("utf-8") == body
        leftovers = [p for p in target.resolved_path.parent.iterdir() if p.name.endswith(".tmp")]
        assert leftovers == []

        err_out, err_err = io.StringIO(), io.StringIO()
        rc_missing = run_augur_cli(
            ("publish", "--dossier", "missing.json", "--space-id", "sp"),
            stdout=err_out,
            stderr=err_err,
            workspace_root=sandbox_dir,
        )
        assert rc_missing == 1
        assert "augur error" in err_err.getvalue()

        help_out, help_err = io.StringIO(), io.StringIO()
        rc_help = run_augur_cli(
            ("--help",),
            stdout=help_out,
            stderr=help_err,
            workspace_root=sandbox_dir,
        )
        assert rc_help == 0


def test_seal_augur_workspace_writes_blueprint_and_dossier_atomically(tmp_path: Path) -> None:
    """seal_augur_workspace and CLI seal write OCCUPANCY_SEALED artifacts atomically."""
    repo_root = Path(__file__).resolve().parents[1]
    bp_rel = "blueprint.json"
    out_bp = ContainedPath.from_parts(tmp_path, bp_rel)
    out_dossier = ContainedPath.from_parts(tmp_path, "dossier.json")
    runner = _StubPassingGateRunner()
    audit = seal_augur_workspace(
        repo_root,
        output_dir=tmp_path,
        dossier_rel="dossier.json",
        blueprint_rel=bp_rel,
        gate_runner=runner,
    )
    assert audit.is_occupancy_sealed is True
    assert out_bp.resolved_path.is_file()
    assert out_dossier.resolved_path.is_file()

    cli_dir = tmp_path / "cli_out"
    cli_dir.mkdir()
    seal_out, seal_err = io.StringIO(), io.StringIO()
    rc_seal = run_augur_cli(
        ("seal", "--output-dir", str(cli_dir)),
        stdout=seal_out,
        stderr=seal_err,
        workspace_root=repo_root,
        deps=AugurCliDependencies(gate_runner_override=runner),
    )
    assert rc_seal == 0
    assert "OCCUPANCY_SEALED" in seal_out.getvalue()
    tmp_leftovers = [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    assert tmp_leftovers == []
