"""Verification suite for Augur CLI dry-run gate, stdio MCP posture filter, and atomic sealer."""

import asyncio
import io
import json
import os
import re
import shutil
import tempfile
import threading
import time
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

import httpx
import pytest
from alloy.domain import ValidatedCoreEnvelope
from bedrock.aws import AwsDynamoS3CorpusGraph, DynamoOperationalStateStore, S3ArtifactLake
from bedrock.aws.dynamo_state import DynamoAttrValue, DynamoGetItemEnvelope, DynamoQueryEnvelope
from bedrock.aws.s3_lake import S3GetObjectEnvelope, S3HeadObjectEnvelope
from bedrock.domain import (
    ArtifactLakePort,
    ArtifactWriteReceipt,
    CasConflictError,
    ProvenanceSpan,
    SseAlgorithm,
    compute_sha256_hex,
    parse_credential_vault_uri,
)
from bedrock.index import LanceHybridIndex
from bedrock.local import LocalCasArtifactLake, LocalSqliteCorpusGraph, LocalSqliteStateStore
from hypothesis import given, settings
from hypothesis import strategies as st
from jezz.agents import WorkspaceSandbox
from jezz.codes import GateAttestation, GateKind
from jezz.codes.polyglot_ir import InspectedUnit
from jezz.guards import ContainedPath
from jezz.secrets import EnvVarSecretProvider
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult
from pydantic import ValidationError
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

import augur.gateway.bedrock_runtime as runtime_mod
import augur.gateway.cli as cli_mod
import augur.gateway.mcp_server as mcp_mod
import augur.gateway.sealer as sealer_mod
from augur.connectors import (
    CapacitiesConnector,
    CapacitiesConnectorConfig,
    CapacitiesDraftPublishReceipt,
)
from augur.domain import (
    BoundConnectorCapability,
    ClaimDisposition,
    ConnectorCapabilitySpec,
    ConnectorPort,
    CrucibleBenchmarkReport,
    EpistemicDossier,
    FalsificationVerdict,
    MutationPosture,
    SearchQuery,
    SearchResultItem,
    SynthesizedClaim,
)
from augur.gateway import (
    AugurCliDependencies,
    AugurMcpDependencies,
    atomic_write_contained_text,
    build_augur_mcp_server,
    resolve_bedrock_runtime_ports,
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
    def _synth_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        hits = index.search_hybrid("augur_research", "quantum provenance", top_k=2)
        assert hits
        prompt_text = " ".join(str(m) for m in messages)
        matched_ids = re.findall(r"passage_id=([A-Za-z0-9_.-]+)", prompt_text)
        psg_id = matched_ids[-1] if matched_ids else hits[0].passage.passage_id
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
                                "passage_id": psg_id,
                                "verbatim_anchors": ["Atomic sibling os.replace"],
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
        assert app_payload["target_mode"] == "daily_note_append"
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
    """BoundedCliTimeoutSec reaches 3600s; CLI & MCP plumb agent_timeout_sec (INV-021)."""
    assert AugurCliDependencies().cli_timeout_sec == 3600.0
    assert AugurCliDependencies(cli_timeout_sec=3600.0).cli_timeout_sec == 3600.0
    with pytest.raises(ValidationError):
        AugurCliDependencies(cli_timeout_sec=3600.5)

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


class _MockAwsClientError(RuntimeError):
    """Typed AWS ClientError double implementing ``response`` mapping without ignores."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.response: dict[str, dict[str, str]] = {"Error": {"Code": code}}


class _InMemoryS3Client:
    """Minimal boto3 S3 double satisfying S3ArtifactLake for hermetic s3:// tests."""

    def __init__(self) -> None:
        self._objects: dict[tuple[str, str], tuple[bytes, str, str, dict[str, str]]] = {}

    def put_object(self, **kwargs: object) -> dict[str, str]:
        bucket = str(kwargs["Bucket"])
        key = str(kwargs["Key"])
        body = kwargs["Body"]
        assert isinstance(body, bytes)
        ctype = str(kwargs.get("ContentType", "application/octet-stream"))
        chk = str(kwargs.get("ChecksumSHA256", ""))
        raw_meta = kwargs.get("Metadata")
        meta = {str(k): str(v) for k, v in raw_meta.items()} if isinstance(raw_meta, dict) else {}
        self._objects[(bucket, key)] = (body, ctype, chk, meta)
        return {"ETag": "mock-etag"}

    def head_object(self, *, Bucket: str, Key: str) -> S3HeadObjectEnvelope:
        entry = self._objects.get((Bucket, Key))
        if entry is None:
            raise _MockAwsClientError("NoSuchKey")
        body, ctype, chk, meta = entry
        return {
            "ContentLength": len(body),
            "ContentType": ctype,
            "ChecksumSHA256": chk,
            "Metadata": meta,
        }

    def get_object(self, *, Bucket: str, Key: str) -> S3GetObjectEnvelope:
        entry = self._objects.get((Bucket, Key))
        if entry is None:
            raise _MockAwsClientError("NoSuchKey")
        body, ctype, chk, meta = entry
        return {
            "Body": io.BytesIO(body),
            "ContentLength": len(body),
            "ContentType": ctype,
            "ChecksumSHA256": chk,
            "Metadata": meta,
        }


class _InMemoryDynamoClient:
    """Minimal boto3 DynamoDB double satisfying DynamoOperationalStateStore for CAS tests."""

    def __init__(self) -> None:
        self._items: dict[tuple[str, str, str], dict[str, DynamoAttrValue]] = {}

    def get_item(
        self,
        *,
        TableName: str,
        Key: Mapping[str, DynamoAttrValue],
        ConsistentRead: bool = True,
    ) -> DynamoGetItemEnvelope:
        _ = ConsistentRead
        pk = str(Key["pk"].get("S", ""))
        sk = str(Key["sk"].get("S", ""))
        item = self._items.get((TableName, pk, sk))
        return {"Item": item} if item is not None else {}

    def put_item(
        self,
        *,
        TableName: str,
        Item: Mapping[str, DynamoAttrValue],
        ConditionExpression: str,
        ExpressionAttributeNames: Mapping[str, str] | None = None,
        ExpressionAttributeValues: Mapping[str, DynamoAttrValue] | None = None,
    ) -> dict[str, str]:
        _ = ExpressionAttributeNames
        pk = str(Item["pk"].get("S", ""))
        sk = str(Item["sk"].get("S", ""))
        existing = self._items.get((TableName, pk, sk))
        if "attribute_not_exists" in ConditionExpression and existing is not None:
            raise _MockAwsClientError("ConditionalCheckFailedException")
        if "attribute_exists" in ConditionExpression:
            expected_n = (
                str(ExpressionAttributeValues[":expected_ver"].get("N", ""))
                if ExpressionAttributeValues is not None
                else ""
            )
            if existing is None or str(existing["version"].get("N", "")) != expected_n:
                raise _MockAwsClientError("ConditionalCheckFailedException")
        self._items[(TableName, pk, sk)] = dict(Item)
        return {"status": "ok"}

    def query(
        self,
        *,
        TableName: str,
        KeyConditionExpression: str,
        ExpressionAttributeValues: Mapping[str, DynamoAttrValue],
        ScanIndexForward: bool = True,
        Limit: int = 100,
    ) -> DynamoQueryEnvelope:
        _ = (KeyConditionExpression, ScanIndexForward)
        pk = str(ExpressionAttributeValues[":pk"].get("S", ""))
        sk_prefix = str(ExpressionAttributeValues[":sk_prefix"].get("S", ""))
        matched = [
            item
            for (t_name, row_pk, row_sk), item in sorted(self._items.items())
            if t_name == TableName and row_pk == pk and row_sk.startswith(sk_prefix)
        ]
        return {"Items": matched[:Limit]}


def _write_sample_bedrock_manifest(target_path: Path) -> Path:
    manifest_toml = "\n".join(
        (
            'schema_version = "1.0"',
            'aws_region = "us-west-2"',
            "timeout_sec = 20",
            "",
            "[lake]",
            'bucket_name = "augur-unit-test-lake"',
            'key_prefix = "augur-cas"',
            "enforce_public_access_block = true",
            "enforce_versioning = true",
            'sse_algorithm = "AES256"',
            "",
            "[state]",
            'table_name = "augur-unit-state"',
            'billing_mode = "PAY_PER_REQUEST"',
            "deletion_protection = true",
            "",
            "[index]",
            'storage_uri = "s3://augur-unit-test-lake/lancedb"',
            'table_name = "augur_passages"',
            "",
        )
    )
    target_path.write_text(manifest_toml, encoding="utf-8")
    return target_path


def _install_mock_aws_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[
    S3ArtifactLake,
    LanceHybridIndex,
    DynamoOperationalStateStore,
    list[tuple[object, str]],
]:
    s3_mock = _InMemoryS3Client()
    dyn_mock = _InMemoryDynamoClient()
    s3_lake = S3ArtifactLake(
        "augur-unit-test-lake",
        key_prefix="augur-cas",
        region_name="us-west-2",
        timeout_sec=20,
        client=s3_mock,
    )
    s3_index = LanceHybridIndex(
        ContainedPath.from_parts(tmp_path, "s3_lance"),
        table_name="augur_passages",
        artifact_lake=s3_lake,
    )
    dyn_store = DynamoOperationalStateStore(
        "augur-unit-state",
        region_name="us-west-2",
        timeout_sec=20,
        client=dyn_mock,
    )
    aws_graph = AwsDynamoS3CorpusGraph(
        "augur-unit-state",
        s3_lake,
        region_name="us-west-2",
        timeout_sec=20,
        client=dyn_mock,
    )
    recorded_lance: list[tuple[object, str]] = []

    def _s3_factory(
        bucket_name: str,
        *,
        key_prefix: str = "bedrock",
        region_name: str = "us-east-1",
        timeout_sec: int = 15,
        sse_algorithm: SseAlgorithm = "AES256",
    ) -> S3ArtifactLake:
        _ = (bucket_name, key_prefix, region_name, timeout_sec, sse_algorithm)
        return s3_lake

    def _dyn_factory(
        table_name: str,
        *,
        region_name: str = "us-east-1",
        timeout_sec: int = 15,
    ) -> DynamoOperationalStateStore:
        _ = (table_name, region_name, timeout_sec)
        return dyn_store

    def _aws_graph_factory(
        table_name: str,
        artifact_lake: ArtifactLakePort,
        *,
        region_name: str = "us-east-1",
        timeout_sec: int = 15,
    ) -> AwsDynamoS3CorpusGraph:
        _ = (table_name, artifact_lake, region_name, timeout_sec)
        return aws_graph

    def _lance_factory(
        storage_target: ContainedPath | str,
        *,
        table_name: str = "passages",
        artifact_lake: ArtifactLakePort | None = None,
    ) -> LanceHybridIndex:
        _ = artifact_lake
        recorded_lance.append((storage_target, table_name))
        return s3_index

    monkeypatch.setattr(runtime_mod, "S3ArtifactLake", _s3_factory)
    monkeypatch.setattr(runtime_mod, "DynamoOperationalStateStore", _dyn_factory)
    monkeypatch.setattr(runtime_mod, "AwsDynamoS3CorpusGraph", _aws_graph_factory)
    monkeypatch.setattr(runtime_mod, "LanceHybridIndex", _lance_factory)
    return s3_lake, s3_index, dyn_store, recorded_lance


def test_resolve_bedrock_runtime_ports_local_aws_and_containment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """resolve_bedrock_runtime_ports binds local defaults, AWS manifest ports, and rejects '..'."""
    local_ports = resolve_bedrock_runtime_ports(tmp_path)
    assert isinstance(local_ports.artifact_lake, LocalCasArtifactLake)
    assert isinstance(local_ports.hybrid_index, LanceHybridIndex)
    assert isinstance(local_ports.state_store, LocalSqliteStateStore)
    assert isinstance(local_ports.corpus_graph, LocalSqliteCorpusGraph)
    assert local_ports.is_aws_backed is False

    _write_sample_bedrock_manifest(tmp_path / "bedrock.toml")
    abs_dir = tmp_path / "operator_cfg"
    abs_dir.mkdir()
    manifest_abs = _write_sample_bedrock_manifest(abs_dir / "prod_bedrock.toml")
    _, _, _, recorded_lance = _install_mock_aws_runtime(tmp_path, monkeypatch)

    aws_rel_ports = resolve_bedrock_runtime_ports(tmp_path, manifest_path="bedrock.toml")
    assert isinstance(aws_rel_ports.artifact_lake, S3ArtifactLake)
    assert isinstance(aws_rel_ports.state_store, DynamoOperationalStateStore)
    assert isinstance(aws_rel_ports.corpus_graph, AwsDynamoS3CorpusGraph)
    assert aws_rel_ports.is_aws_backed is True
    assert recorded_lance[-1] == ("s3://augur-unit-test-lake/lancedb", "augur_passages")

    aws_abs_ports = resolve_bedrock_runtime_ports(tmp_path, manifest_path=str(manifest_abs))
    assert aws_abs_ports.is_aws_backed is True

    with pytest.raises(ValueError, match=r"traversal|escapes"):
        resolve_bedrock_runtime_ports(tmp_path, manifest_path="../escape.toml")
    with pytest.raises(ValueError, match="traversal"):
        resolve_bedrock_runtime_ports(tmp_path, manifest_path=f"{abs_dir}/../bedrock.toml")


async def test_aws_manifest_s3_provenance_closure_and_cli_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI supports --bedrock-manifest (s3:// closure), publish flags, and ingest --persist."""
    _write_sample_bedrock_manifest(tmp_path / "bedrock.toml")
    _, s3_index, dyn_store, _ = _install_mock_aws_runtime(tmp_path, monkeypatch)

    recorded: list[tuple[str, str]] = []
    async with httpx.AsyncClient(transport=_build_gateway_http_transport(recorded)) as client:
        base_deps, _ = _assemble_cli_deps(tmp_path, client)
        synth_model, fals_model = _build_synth_and_falsifier(s3_index)
        aws_deps = AugurCliDependencies(
            search_provider=base_deps.search_provider,
            secret_provider=base_deps.secret_provider,
            http_client=client,
            synthesizer_model_override=synth_model,
            falsifier_model_override=fals_model,
        )

        res_payload = _invoke_cli_json(
            (
                "research",
                "--query",
                "quantum provenance",
                "--bedrock-manifest",
                "bedrock.toml",
                "--output",
                "dossiers/s3_res.json",
            ),
            tmp_path,
            aws_deps,
        )
        artifacts = res_payload["archived_artifacts"]
        assert isinstance(artifacts, list) and len(artifacts) == 1
        assert str(artifacts[0]["artifact_uri"]).startswith("s3://augur-unit-test-lake/")

        bad_md_out, bad_md_err = io.StringIO(), io.StringIO()
        rc_missing_struct = run_augur_cli(
            (
                "publish",
                "--dossier",
                "dossiers/s3_res.json",
                "--space-id",
                "space-gw",
                "--mode",
                "markdown_object",
                "--bedrock-manifest",
                "bedrock.toml",
                "--apply",
            ),
            stdout=bad_md_out,
            stderr=bad_md_err,
            workspace_root=tmp_path,
            deps=aws_deps,
        )
        assert rc_missing_struct == 1
        assert "structure_id" in bad_md_err.getvalue()

        pub_daily = _invoke_cli_json(
            (
                "publish",
                "--dossier",
                "dossiers/s3_res.json",
                "--space-id",
                "space-gw",
                "--date",
                "2026-12-24",
                "--api-version",
                "1.0.0",
                "--bedrock-manifest",
                "bedrock.toml",
                "--apply",
            ),
            tmp_path,
            aws_deps,
        )
        assert pub_daily["target_mode"] == "daily_note_append"
        assert ("POST", "/blocks/daily-note/append") in recorded

        pub_md = _invoke_cli_json(
            (
                "publish",
                "--dossier",
                "dossiers/s3_res.json",
                "--space-id",
                "space-gw",
                "--mode",
                "markdown_object",
                "--structure-id",
                "RootPage",
                "--api-version",
                "1.0.0",
                "--bedrock-manifest",
                "bedrock.toml",
                "--apply",
            ),
            tmp_path,
            aws_deps,
        )
        assert pub_md["dry_run"] is False
        assert ("POST", "/object/markdown") in recorded
        assert len(dyn_store.list_namespace_keys("capacities_v2_draft_watermarks")) == 2

        ing_persist = _invoke_cli_json(
            (
                "ingest",
                "--connector",
                "capacities",
                "--space-id",
                "space-gw",
                "--bedrock-manifest",
                "bedrock.toml",
                "--persist",
            ),
            tmp_path,
            aws_deps,
        )
        persisted_uri = ing_persist.get("persisted_artifact_uri")
        assert isinstance(persisted_uri, str)
        assert persisted_uri.startswith("s3://augur-unit-test-lake/")
        wm = dyn_store.get_state("capacities_v2_ingest_watermarks", "space-gw")
        assert wm is not None and wm.spill_artifact_uri == persisted_uri


async def test_cli_mcp_capacities_flags_and_version_0_2_0(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """augur mcp wires --space-id/--bedrock-manifest under read_only|draft_only; version 0.2.0."""
    _write_sample_bedrock_manifest(tmp_path / "bedrock.toml")
    _ = _install_mock_aws_runtime(tmp_path, monkeypatch)
    captured_servers: list[MCPServer[object]] = []
    captured_manifests: list[str | None] = []

    def _capture_mcp_stdio(
        workspace_root: Path | None = None,
        *,
        connectors: Sequence[ConnectorPort] = (),
        session_ceiling: MutationPosture = MutationPosture.DRAFT_ONLY,
        runtime_deps: AugurMcpDependencies | None = None,
        bedrock_manifest: str | None = None,
    ) -> None:
        server = build_augur_mcp_server(
            workspace_root,
            connectors=connectors,
            session_ceiling=session_ceiling,
            runtime_deps=runtime_deps,
            bedrock_manifest=bedrock_manifest,
        )
        captured_manifests.append(bedrock_manifest)
        captured_servers.append(server)

    monkeypatch.setattr(cli_mod, "run_augur_mcp_stdio", _capture_mcp_stdio)
    recorded: list[tuple[str, str]] = []
    async with httpx.AsyncClient(transport=_build_gateway_http_transport(recorded)) as client:
        base_deps, _ = _assemble_cli_deps(tmp_path, client)
        mcp_cli_deps = AugurCliDependencies(
            search_provider=base_deps.search_provider,
            secret_provider=base_deps.secret_provider,
            http_client=client,
        )

        for posture, expect_draft in (("draft_only", True), ("read_only", False)):
            out_buf, err_buf = io.StringIO(), io.StringIO()
            rc = run_augur_cli(
                (
                    "mcp",
                    "--space-id",
                    "space-gw",
                    "--credential-uri",
                    "env://CAPACITIES_API_TOKEN",
                    "--structure-id",
                    "RootPage",
                    "--api-version",
                    "1.0.0",
                    "--bedrock-manifest",
                    "bedrock.toml",
                    "--posture",
                    posture,
                ),
                stdout=out_buf,
                stderr=err_buf,
                workspace_root=tmp_path,
                deps=mcp_cli_deps,
            )
            assert rc == 0 and err_buf.getvalue() == ""
            tools = {t.name for t in await captured_servers[-1].list_tools()}
            assert "capacities_list_spaces" in tools
            assert "capacities_list_structures" in tools
            assert ("capacities_publish_draft" in tools) is expect_draft
            assert "capacities_patch_object" not in tools

        bad_out, bad_err = io.StringIO(), io.StringIO()
        rc_escape = run_augur_cli(
            ("mcp", "--bedrock-manifest", "../escape.toml"),
            stdout=bad_out,
            stderr=bad_err,
            workspace_root=tmp_path,
            deps=mcp_cli_deps,
        )
        assert rc_escape == 1 and "traversal" in bad_err.getvalue()

    assert captured_manifests == ["bedrock.toml", "bedrock.toml"]
    assert mcp_mod._SERVER_VERSION == "0.5.2"
    repo_root = Path(__file__).resolve().parents[1]
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == "0.5.2"


def _make_gateway_dossier(
    dossier_id: str = "DOS-MCP-WIRE-01",
    *,
    claim_count: int = 1,
    statement_len: int = 64,
) -> EpistemicDossier:
    evidence_bytes = b"Polymorphic MCP wire boundary preserves CAS draft deduplication."
    sha = compute_sha256_hex(evidence_bytes)
    uri = f"cas://sha256/{sha}"
    receipt = ArtifactWriteReceipt(
        artifact_uri=uri,
        sha256_hex=sha,
        size_bytes=len(evidence_bytes),
        media_type="text/plain",
    )
    span = ProvenanceSpan(
        artifact_uri=uri,
        artifact_sha256=sha,
        start_byte=0,
        end_byte=len(evidence_bytes),
    )
    pad = "x" * max(1, statement_len - 16)
    claims = tuple(
        SynthesizedClaim(
            claim_id=f"CLM-MCP-{idx:03d}",
            statement=f"Claim #{idx:03d}: {pad}",
            confidence=0.95,
            provenance_spans=(span,),
        )
        for idx in range(1, claim_count + 1)
    )
    verdicts = tuple(
        FalsificationVerdict(
            claim_id=f"CLM-MCP-{idx:03d}",
            reviewer_model="anthropic:claude-sonnet-4-6",
            outcome=ClaimDisposition.SUPPORTED,
            rationale="Verified against archived CAS evidence.",
        )
        for idx in range(1, claim_count + 1)
    )
    return EpistemicDossier(
        dossier_id=dossier_id,
        query="MCP polymorphic capacities_publish_draft wire validation",
        synthesizer_model="google:gemini-3.8-flash",
        falsifier_model="anthropic:claude-sonnet-4-6",
        archived_artifacts=(receipt,),
        claims=claims,
        verdicts=verdicts,
    )


def _resolve_schema_ref(node: object, defs: dict[str, object]) -> dict[str, object]:
    assert isinstance(node, dict)
    ref = node.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/$defs/"):
        target = defs.get(ref.removeprefix("#/$defs/"))
        assert isinstance(target, dict)
        return target
    return node


def _assert_publish_draft_input_schema_polymorphic(input_schema: dict[str, object]) -> None:
    props = input_schema.get("properties")
    defs = input_schema.get("$defs")
    assert isinstance(props, dict) and isinstance(defs, dict)
    assert "EpistemicDossier" in defs
    dossier_def = defs["EpistemicDossier"]
    assert isinstance(dossier_def, dict) and dossier_def.get("type") == "object"

    resolved_prop = _resolve_schema_ref(props.get("dossier_json"), defs)
    any_of = resolved_prop.get("anyOf")
    assert isinstance(any_of, list) and len(any_of) == 2
    resolved_arms = [_resolve_schema_ref(arm, defs) for arm in any_of]
    has_obj = any(arm.get("type") == "object" and "dossier_id" in str(arm) for arm in resolved_arms)
    has_bounded_str = any(
        arm.get("type") == "string"
        and arm.get("minLength") == 2
        and arm.get("maxLength") == 262_144
        for arm in resolved_arms
    )
    assert has_obj and has_bounded_str


async def test_mcp_capacities_publish_draft_accepts_dict_and_json_str_with_cas_replay(
    tmp_path: Path,
) -> None:
    """MCP capacities_publish_draft accepts dict and JSON str with CAS replay (INV-028)."""
    recorded: list[tuple[str, str]] = []
    state_store = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "mcp_inv028.db"))
    secrets = EnvVarSecretProvider(environ={"CAPACITIES_API_TOKEN": "gw-secret-token"})
    cap_cfg = CapacitiesConnectorConfig(
        space_id="space-gw",
        credential_ref=parse_credential_vault_uri("env://CAPACITIES_API_TOKEN"),
    )
    async with httpx.AsyncClient(transport=_build_gateway_http_transport(recorded)) as client:
        connector = CapacitiesConnector(
            cap_cfg,
            state_store=state_store,
            secret_provider=secrets,
            http_client=client,
        )
        mcp_srv = build_augur_mcp_server(tmp_path, connectors=(connector,))
        tools_by_name = {t.name: t for t in await mcp_srv.list_tools()}
        _assert_publish_draft_input_schema_polymorphic(
            tools_by_name["capacities_publish_draft"].input_schema
        )

        dict_dossier = _make_gateway_dossier("DOS-MCP-DICT")
        res_d1 = await mcp_srv.call_tool(
            "capacities_publish_draft",
            {"dossier_json": dict_dossier.model_dump(mode="json")},
        )
        assert isinstance(res_d1, CallToolResult) and not res_d1.is_error
        r_d1 = CapacitiesDraftPublishReceipt.model_validate(res_d1.structured_content)
        assert r_d1.deduplicated is False and r_d1.cas_version == 2
        assert recorded.count(("POST", "/blocks/daily-note/append")) == 1

        res_d2 = await mcp_srv.call_tool(
            "capacities_publish_draft",
            {"dossier_json": dict_dossier.model_dump(mode="json")},
        )
        assert isinstance(res_d2, CallToolResult) and not res_d2.is_error
        r_d2 = CapacitiesDraftPublishReceipt.model_validate(res_d2.structured_content)
        assert r_d2.deduplicated is True and r_d2.cas_version == 2
        assert recorded.count(("POST", "/blocks/daily-note/append")) == 1

        str_dossier = _make_gateway_dossier("DOS-MCP-STR")
        res_s1 = await mcp_srv.call_tool(
            "capacities_publish_draft",
            {"dossier_json": str_dossier.model_dump_json()},
        )
        assert isinstance(res_s1, CallToolResult) and not res_s1.is_error
        r_s1 = CapacitiesDraftPublishReceipt.model_validate(res_s1.structured_content)
        assert r_s1.deduplicated is False and r_s1.cas_version == 2
        assert recorded.count(("POST", "/blocks/daily-note/append")) == 2

        res_s2 = await mcp_srv.call_tool(
            "capacities_publish_draft",
            {"dossier_json": str_dossier.model_dump_json()},
        )
        assert isinstance(res_s2, CallToolResult) and not res_s2.is_error
        r_s2 = CapacitiesDraftPublishReceipt.model_validate(res_s2.structured_content)
        assert r_s2.deduplicated is True and r_s2.cas_version == 2
        assert recorded.count(("POST", "/blocks/daily-note/append")) == 2


class _FaultyPlaneBConnector:
    """ConnectorPort double raising configured exceptions inside Plane B handlers."""

    def __init__(
        self,
        connector_id: str,
        exc_to_raise: Exception,
        *,
        use_sync: bool = False,
    ) -> None:
        self._connector_id = connector_id
        self._exc = exc_to_raise
        self._use_sync = use_sync

    @property
    def connector_id(self) -> str:
        return self._connector_id

    def capability_specs(self) -> tuple[ConnectorCapabilitySpec, ...]:
        return (
            ConnectorCapabilitySpec(
                connector_id=self._connector_id,
                name="faulty_plane_b_action",
                description="Plane B capability raising configured domain/transport fault.",
                posture=MutationPosture.DRAFT_ONLY,
                posture_rank=1,
            ),
        )

    def bind_capabilities(self) -> tuple[BoundConnectorCapability, ...]:
        spec = self.capability_specs()[0]
        if self._use_sync:

            def _sync_raise() -> dict[str, str]:
                _ = self._connector_id
                raise self._exc

            return (BoundConnectorCapability(spec=spec, handler=_sync_raise),)

        async def _async_raise() -> dict[str, str]:
            _ = self._connector_id
            raise self._exc

        return (BoundConnectorCapability(spec=spec, handler=_async_raise),)

    async def ingest_batch(self, *, limit: int = 50) -> tuple[ValidatedCoreEnvelope, ...]:
        _ = (limit, self._connector_id, self._exc, self._use_sync)
        return ()


async def _assert_invalid_mcp_publish_inputs_fail_closed(
    mcp_srv: MCPServer[object],
    state_store: LocalSqliteStateStore,
    recorded: list[tuple[str, str]],
) -> None:
    base = _make_gateway_dossier("DOS-MCP-BAD")
    no_verdicts = base.model_dump(mode="json")
    no_verdicts["verdicts"] = []

    broken_span = base.model_dump(mode="json")
    claims = broken_span["claims"]
    assert isinstance(claims, list) and isinstance(claims[0], dict)
    spans = claims[0]["provenance_spans"]
    assert isinstance(spans, list) and isinstance(spans[0], dict)
    spans[0]["artifact_sha256"] = "f" * 64

    oversized_dossier = _make_gateway_dossier("DOS-MCP-HUGE", claim_count=40, statement_len=7000)
    oversized_json = oversized_dossier.model_dump_json()
    assert len(oversized_json) > 262_144

    for bad_arg in (
        "x",
        "{malformed",
        "x" * 262_145,
        no_verdicts,
        json.dumps(no_verdicts),
        broken_span,
        json.dumps(broken_span),
        oversized_json,
        oversized_dossier.model_dump(mode="json"),
    ):
        with pytest.raises(ToolError):
            _ = await mcp_srv.call_tool("capacities_publish_draft", {"dossier_json": bad_arg})

    with pytest.raises(ToolError, match="ValueError"):
        _ = await mcp_srv.call_tool(
            "capacities_publish_draft",
            {
                "dossier_json": base.model_dump(mode="json"),
                "target_mode": "markdown_object",
            },
        )
    assert state_store.list_namespace_keys("capacities_v2_draft_watermarks") == ()
    assert recorded == []


async def test_mcp_plane_b_connector_errors_and_invalid_dossiers_fail_closed(
    tmp_path: Path,
) -> None:
    """Plane B ValidationError/ValueError/CasConflictError/HTTPError map to ToolError (INV-028)."""
    recorded: list[tuple[str, str]] = []
    state_store = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "mcp_fail_closed.db"))
    secrets = EnvVarSecretProvider(environ={"CAPACITIES_API_TOKEN": "gw-secret-token"})
    cap_cfg = CapacitiesConnectorConfig(
        space_id="space-gw",
        credential_ref=parse_credential_vault_uri("env://CAPACITIES_API_TOKEN"),
    )
    async with httpx.AsyncClient(transport=_build_gateway_http_transport(recorded)) as client:
        connector = CapacitiesConnector(
            cap_cfg,
            state_store=state_store,
            secret_provider=secrets,
            http_client=client,
        )
        mcp_srv = build_augur_mcp_server(tmp_path, connectors=(connector,))
        await _assert_invalid_mcp_publish_inputs_fail_closed(mcp_srv, state_store, recorded)

    inner_val_err: ValidationError | None = None
    try:
        EpistemicDossier.model_validate_json("{}")
    except ValidationError as exc:
        inner_val_err = exc
    assert inner_val_err is not None

    fault_cases: tuple[tuple[Exception, bool, str], ...] = (
        (inner_val_err, False, "ValidationError"),
        (ValueError("invalid structure target"), False, "ValueError: invalid structure target"),
        (CasConflictError("watermark in_flight"), False, "CasConflictError: watermark in_flight"),
        (httpx.ReadTimeout(""), False, "ReadTimeout"),
        (ToolError("preformatted async tool error"), False, "preformatted async tool error"),
        (ValueError("sync capability fault"), True, "ValueError: sync capability fault"),
        (ToolError("preformatted tool error"), True, "preformatted tool error"),
    )
    for exc_obj, is_sync, expected_substr in fault_cases:
        fault_srv = build_augur_mcp_server(
            tmp_path,
            connectors=(_FaultyPlaneBConnector("plane_b_fault", exc_obj, use_sync=is_sync),),
        )
        with pytest.raises(ToolError, match=expected_substr):
            _ = await fault_srv.call_tool("faulty_plane_b_action", {})


def test_cli_compile_doc_outline_and_correlate_commands(tmp_path: Path) -> None:
    """CLI compile-doc, outline, and correlate execute end-to-end against local bedrock ports."""
    doc_a = ContainedPath.from_parts(tmp_path, "docs/spec_a.md").resolved_path
    doc_b = ContainedPath.from_parts(tmp_path, "docs/spec_b.md").resolved_path
    doc_a.parent.mkdir(parents=True, exist_ok=True)
    doc_a.write_text(
        "# Spec A\n\n## Findings\n\nProtocol Z sustains 99% availability if quorum nodes >= 3.\n",
        encoding="utf-8",
    )
    doc_b.write_text(
        "# Spec B\n\n## Findings\n\nProtocol Z sustains 99% availability across regional zones.\n",
        encoding="utf-8",
    )
    deps = AugurCliDependencies()
    rep_a = _invoke_cli_json(
        (
            "compile-doc",
            "--input",
            "docs/spec_a.md",
            "--namespace",
            "cli_ns",
            "--output",
            "out/a.json",
        ),
        tmp_path,
        deps,
    )
    rep_b = _invoke_cli_json(
        ("compile-doc", "--input", "docs/spec_b.md", "--namespace", "cli_ns"),
        tmp_path,
        deps,
    )
    assert isinstance(rep_a["outline_compression_bps"], int)
    assert 0 <= rep_a["outline_compression_bps"] <= 10_000
    sha_a, sha_b = str(rep_a["doc_sha256"]), str(rep_b["doc_sha256"])
    out_json = _invoke_cli_json(
        ("outline", "--doc-sha256", sha_a, "--namespace", "cli_ns"),
        tmp_path,
        deps,
    )
    assert "Protocol Z" in str(out_json["outline"])

    md_out, md_err = io.StringIO(), io.StringIO()
    assert (
        run_augur_cli(
            ("outline", "--doc-sha256", sha_a, "--namespace", "cli_ns", "--format", "markdown"),
            stdout=md_out,
            stderr=md_err,
            workspace_root=tmp_path,
            deps=deps,
        )
        == 0
    )
    assert "[section:" in md_out.getvalue()

    corr = _invoke_cli_json(
        (
            "correlate",
            "--namespace",
            "cli_ns",
            "--doc-sha256",
            sha_a,
            "--doc-sha256",
            sha_b,
            "--output",
            "out/corr.json",
        ),
        tmp_path,
        deps,
    )
    assert corr["overlay_version"] == 1


async def test_mcp_compile_document_render_outline_and_correlate_tools(tmp_path: Path) -> None:
    """Stdio MCP exposes compile, outline, and correlate tools under READ_ONLY posture."""
    doc_file = ContainedPath.from_parts(tmp_path, "notes/item.md").resolved_path
    doc_file.parent.mkdir(parents=True, exist_ok=True)
    doc_file.write_text(
        "# Note B\n\n## Findings\n\nProtocol Q achieves 42% compression on telemetry logs.\n",
        encoding="utf-8",
    )
    srv = build_augur_mcp_server(tmp_path, session_ceiling=MutationPosture.READ_ONLY)
    tool_names = {t.name for t in await srv.list_tools()}
    assert {
        "augur_compile_document",
        "augur_render_outline",
        "augur_correlate_corpus",
    } <= tool_names

    r1 = await srv.call_tool(
        "augur_compile_document",
        {
            "content_text": (
                "# Note A\n\n## Findings\n\nProtocol Q achieves 42% compression on traces.\n"
            ),
            "graph_namespace": "mcp_ns",
        },
    )
    r2 = await srv.call_tool(
        "augur_compile_document",
        {"input_path": "notes/item.md", "graph_namespace": "mcp_ns"},
    )
    assert isinstance(r1, CallToolResult) and isinstance(r1.structured_content, dict)
    assert isinstance(r2, CallToolResult) and isinstance(r2.structured_content, dict)
    sha1 = str(r1.structured_content["doc_sha256"])
    sha2 = str(r2.structured_content["doc_sha256"])

    r_out = await srv.call_tool(
        "augur_render_outline",
        {"doc_sha256": sha1, "graph_namespace": "mcp_ns"},
    )
    assert isinstance(r_out, CallToolResult) and isinstance(r_out.structured_content, dict)
    assert "42%" in str(r_out.structured_content["outline"])

    r_cor = await srv.call_tool(
        "augur_correlate_corpus",
        {"doc_sha256s": [sha1, sha2], "graph_namespace": "mcp_ns"},
    )
    assert isinstance(r_cor, CallToolResult) and isinstance(r_cor.structured_content, dict)
    assert r_cor.structured_content["overlay_version"] == 1

    with pytest.raises(ToolError, match="traversal"):
        _ = await srv.call_tool("augur_compile_document", {"input_path": "../outside.md"})
    with pytest.raises(ToolError, match="not found"):
        _ = await srv.call_tool(
            "augur_render_outline",
            {"doc_sha256": "f" * 64, "graph_namespace": "mcp_ns"},
        )


def _build_mcp_llm_parity_models(
    counts: dict[str, int],
) -> tuple[FunctionModel, FunctionModel]:
    def _compiler_fn(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        counts["compiler"] += 1
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "referents": [
                            {
                                "key": "ref-proto-w",
                                "subtype": "software_or_protocol",
                                "canonical_name": "Protocol W",
                                "identifiers": ["proto:protocol-w"],
                                "verbatim_anchor": "Protocol W",
                            }
                        ],
                        "statements": [
                            {
                                "key": "stmt-1",
                                "subtype": "empirical_assertion",
                                "outline_clause": "Protocol W achieves 55% latency drop",
                                "verbatim_anchor": "Protocol W achieves 55%",
                                "referent_keys": ["ref-proto-w"],
                            }
                        ],
                    },
                )
            ]
        )

    def _adj_fn(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        counts["adjudicator"] += 1
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "relation": "corroborates",
                        "rationale": "Both documents corroborate Protocol W 55% latency drop.",
                    },
                )
            ]
        )

    return FunctionModel(_compiler_fn), FunctionModel(_adj_fn)


async def test_mcp_compile_and_correlate_llm_parity_and_family_rejection(
    tmp_path: Path,
) -> None:
    """MCP compile/correlate dispatch onto PydanticAI when requested and reject same family."""
    counts = {"compiler": 0, "adjudicator": 0}
    comp_model, adj_model = _build_mcp_llm_parity_models(counts)
    srv = build_augur_mcp_server(
        tmp_path,
        session_ceiling=MutationPosture.READ_ONLY,
        runtime_deps=AugurMcpDependencies(
            compiler_model_override=comp_model,
            adjudicator_model_override=adj_model,
        ),
    )
    det_res = await srv.call_tool(
        "augur_compile_document",
        {
            "content_text": "# Doc 1\n\n## Findings\n\nProtocol W achieves 55% latency drop.\n",
            "graph_namespace": "mcp_parity",
        },
    )
    assert isinstance(det_res, CallToolResult) and isinstance(det_res.structured_content, dict)
    assert counts["compiler"] == 0
    assert 0 <= int(str(det_res.structured_content["outline_compression_bps"])) <= 10_000

    llm_res = await srv.call_tool(
        "augur_compile_document",
        {
            "content_text": (
                "# Doc 2\n\n## Findings\n\nProtocol W achieves 55% drop across zones.\n"
            ),
            "graph_namespace": "mcp_parity",
            "compiler_model": "google:gemini-3.8-flash",
            "agent_timeout_sec": 90,
        },
    )
    assert isinstance(llm_res, CallToolResult) and isinstance(llm_res.structured_content, dict)
    assert counts["compiler"] >= 1
    sha1 = str(det_res.structured_content["doc_sha256"])
    sha2 = str(llm_res.structured_content["doc_sha256"])

    _ = await srv.call_tool(
        "augur_correlate_corpus",
        {"doc_sha256s": [sha1, sha2], "graph_namespace": "mcp_parity"},
    )
    assert counts["adjudicator"] == 0

    llm_cor = await srv.call_tool(
        "augur_correlate_corpus",
        {
            "doc_sha256s": [sha1, sha2],
            "graph_namespace": "mcp_parity",
            "compiler_model": "google:gemini-3.8-flash",
            "adjudicator_model": "anthropic:claude-sonnet-4-6",
            "use_llm_adjudicator": True,
            "agent_timeout_sec": 90,
        },
    )
    assert isinstance(llm_cor, CallToolResult) and isinstance(llm_cor.structured_content, dict)
    assert counts["adjudicator"] >= 1

    with pytest.raises(ToolError, match="distinct"):
        _ = await srv.call_tool(
            "augur_correlate_corpus",
            {
                "doc_sha256s": [sha1, sha2],
                "graph_namespace": "mcp_parity",
                "compiler_model": "google:gemini-3.8-flash",
                "adjudicator_model": "google:gemini-3.8-pro",
                "use_llm_adjudicator": True,
            },
        )


def test_cli_benchmark_crucible_json_and_markdown_modes(tmp_path: Path) -> None:
    """CLI augur benchmark-crucible executes DOC-01..05 in both JSON and Markdown formats."""
    deps = AugurCliDependencies()
    json_out, json_err = io.StringIO(), io.StringIO()
    rc_json = run_augur_cli(
        (
            "benchmark-crucible",
            "--namespace",
            "cli_crucible_json",
            "--format",
            "json",
            "--output",
            "reports/crucible.json",
        ),
        stdout=json_out,
        stderr=json_err,
        workspace_root=tmp_path,
        deps=deps,
    )
    assert rc_json == 0 and json_err.getvalue() == ""
    parsed = CrucibleBenchmarkReport.model_validate_json(json_out.getvalue())
    assert [d.doc_id for d in parsed.documents] == [
        "DOC-01",
        "DOC-02",
        "DOC-03",
        "DOC-04",
        "DOC-05",
    ]
    assert parsed.correlation_report.correlated_doc_count == 2
    saved_json = ContainedPath.from_parts(tmp_path, "reports/crucible.json").resolved_path
    assert saved_json.is_file()

    md_out, md_err = io.StringIO(), io.StringIO()
    rc_md = run_augur_cli(
        (
            "benchmark-crucible",
            "--namespace",
            "cli_crucible_md",
            "--concurrency",
            "4",
            "--format",
            "markdown",
            "--output",
            "reports/crucible.md",
        ),
        stdout=md_out,
        stderr=md_err,
        workspace_root=tmp_path,
        deps=deps,
    )
    assert rc_md == 0 and md_err.getvalue() == ""
    md_text = md_out.getvalue()
    assert "DOC-01" in md_text and "DOC-05" in md_text
    assert "|" in md_text
