"""Verification suite for Augur CLI dry-run gate, stdio MCP posture filter, and atomic sealer."""

import asyncio
import io
import json
import os
import shutil
import tempfile
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import httpx
import pytest
from alloy.domain import ValidatedCoreEnvelope
from bedrock.domain import CasConflictError, parse_credential_vault_uri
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
from pydantic import ValidationError
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

import augur.gateway.sealer as sealer_mod
from augur.connectors import CapacitiesConnector, CapacitiesConnectorConfig
from augur.domain import (
    BoundConnectorCapability,
    ConnectorCapabilitySpec,
    MutationPosture,
    SearchQuery,
    SearchResultItem,
)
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
    ("GET", "/space"): {"id": "space-gw", "title": "Gateway"},
    ("GET", "/space/structures"): {"structures": []},
    ("POST", "/objects/search"): {
        "results": [
            {
                "id": "obj-gw-1",
                "structureId": "RootPage",
                "title": "Gateway Research Note",
            }
        ]
    },
    ("GET", "/objects/time"): {
        "results": [
            {
                "id": "obj-gw-1",
                "structureId": "RootPage",
                "title": "Gateway Research Note",
            }
        ],
        "nextCursor": None,
        "hasMore": False,
    },
    ("GET", "/object/markdown"): {
        "id": "obj-gw-1",
        "structureId": "RootPage",
        "markdown": "# Gateway Research Note\n\nMCP posture body.",
    },
    ("POST", "/blocks/daily-note/append"): {"id": "draft-gw-500", "status": "appended"},
    ("POST", "/object/markdown"): {"id": "draft-gw-500", "status": "created"},
}


class _SimulatedBaseAbort(BaseException):
    """Non-Exception BaseException double verifying cleanup on cancellation/interrupt."""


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
                "--mode",
                "daily_note_append",
                "--apply",
            ),
            tmp_path,
            deps,
        )
        assert app_payload["dry_run"] is False
        receipt_map = app_payload["receipt"]
        assert isinstance(receipt_map, dict)
        assert receipt_map["remote_object_id"] == "draft-gw-500"
        assert ("POST", "/blocks/daily-note/append") in recorded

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


def _stage_contained_workspace(tmp_path: Path) -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    shutil.copy2(repo_root / "pyproject.toml", ws_root / "pyproject.toml")
    shutil.copy2(repo_root / ".gitignore", ws_root / ".gitignore")
    jezz_dir = ws_root / ".jezz"
    jezz_dir.mkdir()
    shutil.copy2(repo_root / ".jezz" / "charter.json", jezz_dir / "charter.json")
    shutil.copytree(
        repo_root / "src",
        ws_root / "src",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    shutil.copytree(
        repo_root / "tests",
        ws_root / "tests",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    return ws_root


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
    """seal_augur_workspace and CLI seal write OCCUPANCY_SEALED artifacts inside workspace."""
    ws_root = _stage_contained_workspace(tmp_path)
    sealed_dir = ws_root / "sealed_out"
    sealed_dir.mkdir()
    bp_rel = "blueprint.json"
    out_bp = ContainedPath.from_parts(sealed_dir, bp_rel)
    out_dossier = ContainedPath.from_parts(sealed_dir, "dossier.json")
    runner = _StubPassingGateRunner()
    audit = seal_augur_workspace(
        ws_root,
        output_dir=sealed_dir,
        dossier_rel="dossier.json",
        blueprint_rel=bp_rel,
        gate_runner=runner,
    )
    assert audit.is_occupancy_sealed is True
    assert out_bp.resolved_path.is_file()
    assert out_dossier.resolved_path.is_file()

    cli_dir = ws_root / "cli_out"
    cli_dir.mkdir()
    seal_out, seal_err = io.StringIO(), io.StringIO()
    rc_seal = run_augur_cli(
        ("seal", "--output-dir", str(cli_dir)),
        stdout=seal_out,
        stderr=seal_err,
        workspace_root=ws_root,
        deps=AugurCliDependencies(gate_runner_override=runner),
    )
    assert rc_seal == 0
    assert "OCCUPANCY_SEALED" in seal_out.getvalue()
    tmp_leftovers = [p for p in sealed_dir.iterdir() if p.name.endswith(".tmp")]
    assert tmp_leftovers == []


def test_sealer_containment_rollback_and_base_exception_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rejects external output_dir/mcp_root, rolls back blueprint.json, and unlinks .tmp."""
    ws_root = _stage_contained_workspace(tmp_path)
    outside_dir = tmp_path / "external_escape"
    outside_dir.mkdir()
    runner = _StubPassingGateRunner()

    with pytest.raises(ValueError, match="escapes root"):
        seal_augur_workspace(ws_root, output_dir=outside_dir, gate_runner=runner)

    seal_out, seal_err = io.StringIO(), io.StringIO()
    rc_ext_seal = run_augur_cli(
        ("seal", "--output-dir", str(outside_dir)),
        stdout=seal_out,
        stderr=seal_err,
        workspace_root=ws_root,
        deps=AugurCliDependencies(gate_runner_override=runner),
    )
    assert rc_ext_seal == 1
    assert "augur error" in seal_err.getvalue()

    mcp_out, mcp_err = io.StringIO(), io.StringIO()
    rc_ext_mcp = run_augur_cli(
        ("mcp", "--root", str(outside_dir)),
        stdout=mcp_out,
        stderr=mcp_err,
        workspace_root=ws_root,
    )
    assert rc_ext_mcp == 1
    assert "augur error" in mcp_err.getvalue()

    blocker = ws_root / "file_blocker"
    blocker.write_text("not-a-directory", encoding="utf-8")
    new_bp = ws_root / "new_blueprint.json"
    with pytest.raises(OSError):
        seal_augur_workspace(
            ws_root,
            blueprint_rel="new_blueprint.json",
            dossier_rel="file_blocker/dossier.json",
            gate_runner=runner,
        )
    assert not new_bp.exists()

    existing_bp = ws_root / "existing_blueprint.json"
    prior_bytes = b'{"prior_blueprint_snapshot": true}\n'
    existing_bp.write_bytes(prior_bytes)
    with pytest.raises(OSError):
        seal_augur_workspace(
            ws_root,
            blueprint_rel="existing_blueprint.json",
            dossier_rel="file_blocker/dossier.json",
            gate_runner=runner,
        )
    assert existing_bp.read_bytes() == prior_bytes

    def _abort_fsync(_fd: int) -> None:
        raise _SimulatedBaseAbort("simulated non-OSError BaseException after .tmp open")

    monkeypatch.setattr(os, "fsync", _abort_fsync)
    bad_target = ContainedPath.from_parts(tmp_path, "abort_dir/out.json")
    with pytest.raises(_SimulatedBaseAbort):
        atomic_write_contained_text(bad_target, '{"ok": true}\n')
    abort_leftovers = [
        p for p in bad_target.resolved_path.parent.iterdir() if p.name.endswith(".tmp")
    ]
    assert abort_leftovers == []


class _SlowConnector:
    """ConnectorPort double simulating async hangs, blocked threads, or injected CLI faults."""

    def __init__(
        self,
        connector_id: str,
        *,
        release_event: threading.Event | None = None,
        injected_error: Exception | None = None,
    ) -> None:
        self._connector_id = connector_id
        self._release_event = release_event
        self._injected_error = injected_error

    @property
    def connector_id(self) -> str:
        return self._connector_id

    def capability_specs(self) -> tuple[ConnectorCapabilitySpec, ...]:
        return (
            ConnectorCapabilitySpec(
                connector_id=self._connector_id,
                name="slow_noop",
                description="No-op capability.",
                posture=MutationPosture.READ_ONLY,
                posture_rank=0,
            ),
        )

    def bind_capabilities(self) -> tuple[BoundConnectorCapability, ...]:
        specs = self.capability_specs()
        return (BoundConnectorCapability(spec=specs[0], handler=lambda: self._connector_id),)

    async def ingest_batch(self, *, limit: int = 50) -> tuple[ValidatedCoreEnvelope, ...]:
        _ = (limit, self._connector_id)
        if self._injected_error is not None:
            raise self._injected_error
        if self._release_event is not None:
            self._release_event.wait(timeout=5.0)
            return ()
        await asyncio.sleep(5.0)
        return ()


def test_cli_cas_runtime_errors_and_dual_sealer_rollback_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI catches CasConflictError/RuntimeError/TimeoutError; sealer surfaces rollback OSError."""
    for injected_exc in (
        CasConflictError("optimistic CAS watermark conflict"),
        RuntimeError("connector runtime state failure"),
        TimeoutError("connector deadline exceeded"),
    ):
        fault_deps = AugurCliDependencies(
            connectors=(_SlowConnector("faulty", injected_error=injected_exc),),
        )
        out_buf, err_buf = io.StringIO(), io.StringIO()
        rc = run_augur_cli(
            ("ingest", "--connector", "faulty", "--limit", "1"),
            stdout=out_buf,
            stderr=err_buf,
            workspace_root=tmp_path,
            deps=fault_deps,
        )
        assert rc == 1
        assert str(injected_exc) in err_buf.getvalue()

    ws_root = _stage_contained_workspace(tmp_path)
    blocker = ws_root / "file_blocker"
    blocker.write_text("not-a-directory", encoding="utf-8")
    existing_bp = ws_root / "dual_fail_blueprint.json"
    existing_bp.write_bytes(b'{"prior_snapshot": true}\n')

    def _fail_rollback_write(_target: ContainedPath, _payload: bytes) -> None:
        raise PermissionError("simulated blueprint rollback failure")

    monkeypatch.setattr(sealer_mod, "_atomic_write_contained_bytes", _fail_rollback_write)
    runner = _StubPassingGateRunner()
    with pytest.raises(PermissionError, match="simulated blueprint rollback failure"):
        seal_augur_workspace(
            ws_root,
            blueprint_rel="dual_fail_blueprint.json",
            dossier_rel="file_blocker/dossier.json",
            gate_runner=runner,
        )


def test_cli_sync_coro_deadline_enforces_wait_for(tmp_path: Path) -> None:
    """_run_coro_sync enforces asyncio.wait_for deadline on the direct asyncio.run path."""
    slow_deps = AugurCliDependencies(
        connectors=(_SlowConnector("slow_sync"),),
        cli_timeout_sec=0.05,
    )
    out_buf, err_buf = io.StringIO(), io.StringIO()
    started = time.monotonic()
    rc = run_augur_cli(
        ("ingest", "--connector", "slow_sync", "--limit", "1"),
        stdout=out_buf,
        stderr=err_buf,
        workspace_root=tmp_path,
        deps=slow_deps,
    )
    elapsed = time.monotonic() - started
    assert rc == 1
    assert elapsed < 1.5
    assert "augur error" in err_buf.getvalue()


async def test_cli_coro_deadline_and_nonblocking_pool_shutdown(tmp_path: Path) -> None:
    """Running-loop ThreadPoolExecutor path returns exit 1 immediately without waiting on pool."""
    release_event = threading.Event()
    blocking_deps = AugurCliDependencies(
        connectors=(_SlowConnector("slow_pool", release_event=release_event),),
        cli_timeout_sec=0.05,
    )
    out_buf, err_buf = io.StringIO(), io.StringIO()
    started = time.monotonic()
    try:
        rc = run_augur_cli(
            ("ingest", "--connector", "slow_pool", "--limit", "1"),
            stdout=out_buf,
            stderr=err_buf,
            workspace_root=tmp_path,
            deps=blocking_deps,
        )
        elapsed = time.monotonic() - started
    finally:
        release_event.set()
    assert rc == 1
    assert elapsed < 1.5
    assert "augur error" in err_buf.getvalue()


async def test_cli_and_mcp_agent_timeout_plumbing_and_600s_ceiling(tmp_path: Path) -> None:
    """BoundedCliTimeoutSec reaches 600s; CLI & MCP plumb agent_timeout_sec (INV-021)."""
    assert AugurCliDependencies().cli_timeout_sec == 600.0
    assert AugurCliDependencies(cli_timeout_sec=600.0).cli_timeout_sec == 600.0
    with pytest.raises(ValidationError):
        AugurCliDependencies(cli_timeout_sec=600.5)

    recorded: list[tuple[str, str]] = []
    async with httpx.AsyncClient(transport=_build_gateway_http_transport(recorded)) as client:
        deps, connector = _assemble_cli_deps(tmp_path, client)
        wide_deps = deps.model_copy(update={"cli_timeout_sec": 600.0})
        payload = _invoke_cli_json(
            (
                "research",
                "--query",
                "quantum provenance",
                "--agent-timeout-sec",
                "180",
            ),
            tmp_path,
            wide_deps,
        )
        assert payload["dossier_id"] == "DOS-CLI-01"

        bad_out, bad_err = io.StringIO(), io.StringIO()
        bad_rc = run_augur_cli(
            ("research", "--query", "quantum provenance", "--agent-timeout-sec", "3"),
            stdout=bad_out,
            stderr=bad_err,
            workspace_root=tmp_path,
            deps=wide_deps,
        )
        assert bad_rc == 1
        assert "ValidationError" in bad_err.getvalue()

        mcp_deps = AugurMcpDependencies(
            search_provider=deps.search_provider,
            artifact_lake=deps.artifact_lake,
            hybrid_index=deps.hybrid_index,
            synthesizer_model_override=deps.synthesizer_model_override,
            falsifier_model_override=deps.falsifier_model_override,
        )
        mcp_srv = build_augur_mcp_server(tmp_path, connectors=(connector,), runtime_deps=mcp_deps)
        tools_by_name = {t.name: t for t in await mcp_srv.list_tools()}
        res_schema = tools_by_name["augur_research"].input_schema
        props = res_schema.get("properties", {})
        assert isinstance(props, dict) and "agent_timeout_sec" in props

        mcp_res = await mcp_srv.call_tool(
            "augur_research",
            {"query": "quantum provenance", "agent_timeout_sec": 240},
        )
        assert isinstance(mcp_res, CallToolResult)
        assert not mcp_res.is_error

        faulty_mcp = build_augur_mcp_server(
            tmp_path,
            connectors=(_SlowConnector("empty_timeout", injected_error=TimeoutError()),),
        )
        with pytest.raises(ToolError, match="TimeoutError"):
            _ = await faulty_mcp.call_tool(
                "augur_ingest_connector",
                {"connector_id": "empty_timeout", "limit": 1},
            )


def test_cli_empty_exception_class_identity_and_gitignore_hygiene(tmp_path: Path) -> None:
    """Empty-message exceptions render class names; .gitignore ignores .augur/ (INV-023)."""
    cases: tuple[tuple[Exception, str], ...] = (
        (TimeoutError(), "augur error: TimeoutError"),
        (httpx.ReadTimeout(""), "augur error: ReadTimeout"),
        (httpx.ConnectTimeout("   "), "augur error: ConnectTimeout"),
        (RuntimeError("state store busy"), "augur error: RuntimeError: state store busy"),
    )
    for exc_obj, expected_line in cases:
        fault_deps = AugurCliDependencies(
            connectors=(_SlowConnector("faulty", injected_error=exc_obj),),
        )
        out_buf, err_buf = io.StringIO(), io.StringIO()
        rc = run_augur_cli(
            ("ingest", "--connector", "faulty", "--limit", "1"),
            stdout=out_buf,
            stderr=err_buf,
            workspace_root=tmp_path,
            deps=fault_deps,
        )
        assert rc == 1
        assert err_buf.getvalue().strip() == expected_line

    repo_root = Path(__file__).resolve().parents[1]
    gitignore_lines = {
        line.strip() for line in (repo_root / ".gitignore").read_text(encoding="utf-8").splitlines()
    }
    assert ".augur/" in gitignore_lines


@settings(deadline=None, max_examples=20)
@given(
    exc_cls=st.sampled_from(
        (TimeoutError, httpx.ReadTimeout, httpx.ConnectTimeout, ValueError, RuntimeError)
    ),
    raw_msg=st.text(max_size=96),
)
def test_cli_exception_diagnostic_never_blank_property(
    exc_cls: type[Exception],
    raw_msg: str,
) -> None:
    """CLI stderr diagnostics always carry non-empty class + trimmed message identity (INV-023)."""
    with tempfile.TemporaryDirectory() as raw_dir:
        ws_dir = Path(raw_dir).resolve()
        fault_deps = AugurCliDependencies(
            connectors=(_SlowConnector("prop_fault", injected_error=exc_cls(raw_msg)),),
        )
        out_buf, err_buf = io.StringIO(), io.StringIO()
        rc = run_augur_cli(
            ("ingest", "--connector", "prop_fault", "--limit", "1"),
            stdout=out_buf,
            stderr=err_buf,
            workspace_root=ws_dir,
            deps=fault_deps,
        )
        assert rc == 1
        rendered = err_buf.getvalue().strip()
        assert rendered.startswith("augur error: ")
        detail = rendered.removeprefix("augur error: ")
        trimmed = raw_msg.strip()
        expected = f"{exc_cls.__name__}: {trimmed}" if trimmed else exc_cls.__name__
        assert len(detail) >= 1
        assert detail == expected


async def test_mcp_empty_httpx_and_runtime_errors_render_class_names(tmp_path: Path) -> None:
    """MCP research and ingest tools format empty httpx.HTTPError and RuntimeError names."""
    for exc_obj, expected_cls in (
        (httpx.ReadTimeout(""), "ReadTimeout"),
        (httpx.ConnectTimeout("   "), "ConnectTimeout"),
        (RuntimeError(""), "RuntimeError"),
    ):
        faulty_ingest_mcp = build_augur_mcp_server(
            tmp_path,
            connectors=(_SlowConnector("http_fault", injected_error=exc_obj),),
        )
        with pytest.raises(ToolError, match=expected_cls):
            _ = await faulty_ingest_mcp.call_tool(
                "augur_ingest_connector",
                {"connector_id": "http_fault", "limit": 1},
            )

    def _timeout_transport(_req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_timeout_transport)) as cli:
        search_adapter = HybridWebSearchAdapter(http_client=cli)
        mcp_deps = AugurMcpDependencies(search_provider=search_adapter)
        faulty_research_mcp = build_augur_mcp_server(tmp_path, runtime_deps=mcp_deps)
        with pytest.raises(ToolError, match="ReadTimeout"):
            _ = await faulty_research_mcp.call_tool(
                "augur_research",
                {"query": "https://docs.example.org/timeout-target"},
            )
