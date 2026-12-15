"""Verification suite for Monty CodeMode posture firewall and ArtifactLakeSpillCapability."""

from pathlib import Path

import pytest
from bedrock.domain import (
    CredentialVaultUriRef,
    ToolOutputSpillReceipt,
    compute_sha256_hex,
    parse_credential_vault_uri,
)
from bedrock.local import LocalCasArtifactLake
from hypothesis import given
from hypothesis import strategies as st
from jezz.guards import STRICT_FROZEN_CONFIG, ContainedPath
from pydantic import BaseModel, SecretStr
from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from augur.domain import (
    BoundConnectorCapability,
    ConnectorCapabilitySpec,
    MontyResourceEnvelope,
    MutationPosture,
)
from augur.sandbox import (
    ArtifactLakeSpillCapability,
    build_monty_codemode,
    build_posture_scoped_toolset,
    sanitize_monty_boundary_value,
)


class _SamplePayload(BaseModel):
    """Sample Pydantic return value converted cleanly across Monty JSON boundary."""

    model_config = STRICT_FROZEN_CONFIG

    doc_id: str
    count: int


class _CarrierModel(BaseModel):
    """Model embedding nested dict/list fields for recursive credential audit coverage."""

    model_config = STRICT_FROZEN_CONFIG

    meta: dict[str, object]
    items: tuple[object, ...]


def _build_fixture_capabilities(
    vault_ref: CredentialVaultUriRef,
    resolved_secret: SecretStr,
    audit_log: list[str],
    oversized_body: str,
) -> tuple[BoundConnectorCapability, ...]:
    async def read_docs(query: str) -> str:
        """Read corpus documents using host-only credential closure."""
        assert len(resolved_secret.get_secret_value()) > 0
        audit_log.append(f"read:{vault_ref.scheme}:{query}")
        if query == "large":
            return oversized_body
        return f"hit:{query}"

    def create_draft(title: str) -> dict[str, str]:
        """Create an automated draft without destructive side effects."""
        audit_log.append(f"draft:{title}")
        return {"status": "drafted", "title": title}

    async def patch_existing(object_id: str, markdown: str) -> dict[str, str]:
        """Mutate an existing object (requires explicit GATED_WRITE approval)."""
        audit_log.append(f"patch:{object_id}:{len(markdown)}")
        return {"status": "patched", "object_id": object_id}

    return (
        BoundConnectorCapability(
            spec=ConnectorCapabilitySpec(
                connector_id="capacities",
                name="read_docs",
                description="Read-only search over corpus.",
                posture=MutationPosture.READ_ONLY,
                posture_rank=0,
            ),
            handler=read_docs,
        ),
        BoundConnectorCapability(
            spec=ConnectorCapabilitySpec(
                connector_id="capacities",
                name="create_draft",
                description="Draft-only markdown publication.",
                posture=MutationPosture.DRAFT_ONLY,
                posture_rank=1,
            ),
            handler=create_draft,
        ),
        BoundConnectorCapability(
            spec=ConnectorCapabilitySpec(
                connector_id="capacities",
                name="patch_existing",
                description="Gated mutation of an existing object.",
                posture=MutationPosture.GATED_WRITE,
                posture_rank=2,
            ),
            handler=patch_existing,
        ),
    )


async def test_posture_pruning_and_artifact_lake_spill(tmp_path: Path) -> None:
    """Prunes callables above ceiling, gates rank-2 writes, and spills to ArtifactLakePort."""
    vault_ref = parse_credential_vault_uri("env://CAPACITIES_API_TOKEN")
    host_secret = SecretStr("host-only-capacities-bearer")
    audit_log: list[str] = []
    oversized_body = "EVIDENCE-" * 900
    caps = _build_fixture_capabilities(vault_ref, host_secret, audit_log, oversized_body)

    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "cas_lake"))
    spill_cap = ArtifactLakeSpillCapability(
        lake,
        max_inline_chars=512,
        preview_bytes=256,
    )
    envelope = MontyResourceEnvelope.from_unclamped(
        max_memory_bytes=64 * 1024 * 1024,
        max_duration_ms=5_000,
        max_recursion_depth=64,
        max_suspensions=16,
    )

    draft_toolset = build_posture_scoped_toolset(
        caps,
        session_ceiling=MutationPosture.DRAFT_ONLY,
    )

    step = 0

    def draft_codemode_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="run_code",
                        args={"code": "await patch_existing(object_id='obj-1', markdown='hi')"},
                    )
                ]
            )
        if step == 2:
            code = (
                "spilled = await read_docs(query='large')\n"
                "draft = create_draft(title='summary')\n"
                "{'spilled': spilled, 'draft': draft}"
            )
            return ModelResponse(parts=[ToolCallPart(tool_name="run_code", args={"code": code})])
        last_req = messages[-1]
        assert isinstance(last_req, ModelRequest)
        return ModelResponse(parts=[TextPart(content="completed")])

    agent = Agent(
        FunctionModel(draft_codemode_model),
        toolsets=[draft_toolset],
        capabilities=[build_monty_codemode(envelope), spill_cap],
    )
    run_result = await agent.run("Execute draft workflow")
    assert run_result.output == "completed"
    assert "patch:obj-1:2" not in audit_log
    assert "read:env:large" in audit_log
    assert "draft:summary" in audit_log

    expected_sha = compute_sha256_hex(oversized_body.encode("utf-8"))
    stored_bytes = lake.get_blob(expected_sha)
    assert stored_bytes.decode("utf-8") == oversized_body
    assert not (tmp_path / ".pydantic-ai-harness").exists()

    gated_toolset = build_posture_scoped_toolset(
        caps,
        session_ceiling=MutationPosture.GATED_WRITE,
    )
    gate_step = 0

    def gated_direct_model(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal gate_step
        gate_step += 1
        if gate_step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="patch_existing",
                        args={"object_id": "obj-42", "markdown": "Updated body"},
                        tool_call_id="call-patch-42",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="patched-after-approval")])

    gated_agent = Agent(
        FunctionModel(gated_direct_model),
        toolsets=[gated_toolset],
        output_type=[str, DeferredToolRequests],
    )
    first_run = await gated_agent.run("Patch obj-42")
    assert isinstance(first_run.output, DeferredToolRequests)
    assert len(first_run.output.approvals) == 1
    assert "patch:obj-42:12" not in audit_log

    approved_run = await gated_agent.run(
        message_history=first_run.all_messages(),
        deferred_tool_results=DeferredToolResults(approvals={"call-patch-42": True}),
    )
    assert approved_run.output == "patched-after-approval"
    assert "patch:obj-42:12" in audit_log


async def test_monty_ty_typecheck_blocks_ill_typed_tool_invocation(tmp_path: Path) -> None:
    """Monty ty stub checking rejects ill-typed tool calls before host execution."""
    vault_ref = parse_credential_vault_uri("env://CAPACITIES_API_TOKEN")
    audit_log: list[str] = []
    caps = _build_fixture_capabilities(vault_ref, SecretStr("secret"), audit_log, "short")
    ro_toolset = build_posture_scoped_toolset(caps, session_ceiling=MutationPosture.READ_ONLY)
    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "cas_ty"))

    turn = 0
    saw_type_retry = False

    def ty_probe_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal turn, saw_type_retry
        turn += 1
        if turn == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="run_code",
                        args={"code": "await read_docs(query=12345)"},
                    )
                ]
            )
        last_msg = messages[-1]
        if isinstance(last_msg, ModelRequest):
            for part in last_msg.parts:
                if (
                    isinstance(part, ToolReturnPart)
                    and part.outcome == "retried"
                    and "Type error" in str(part.content)
                ):
                    saw_type_retry = True
        if turn == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="run_code",
                        args={"code": "await read_docs(query='typed')"},
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="ty-verified")])

    agent = Agent(
        FunctionModel(ty_probe_model),
        toolsets=[ro_toolset],
        capabilities=[
            build_monty_codemode(),
            ArtifactLakeSpillCapability(lake, max_inline_chars=512),
        ],
    )
    res = await agent.run("Verify ty stubs")
    assert res.output == "ty-verified"
    assert saw_type_retry is True
    assert audit_log == ["read:env:typed"]


async def test_credential_boundary_firewall_and_large_blob_spill(tmp_path: Path) -> None:
    """Secrets and vault refs never cross Monty boundaries; >64 KiB outputs spill cleanly."""
    codemode = build_monty_codemode()
    assert codemode.os_access is None
    assert codemode.mount is None
    assert codemode.external_modules is None

    cleaned = sanitize_monty_boundary_value(_SamplePayload(doc_id="d1", count=3))
    assert cleaned == {"doc_id": "d1", "count": 3}

    with pytest.raises(ValueError, match="credential"):
        sanitize_monty_boundary_value(SecretStr("top-secret"))

    with pytest.raises(ValueError, match="credential"):
        sanitize_monty_boundary_value(parse_credential_vault_uri("env://API_TOKEN"))

    with pytest.raises(ValueError, match="non-finite"):
        sanitize_monty_boundary_value(float("nan"))

    with pytest.raises(ValueError, match="JSON-clean"):
        sanitize_monty_boundary_value(object())

    def leaky_param_tool(token_ref: list[CredentialVaultUriRef]) -> str:
        return token_ref[0].uri

    bad_cap = BoundConnectorCapability(
        spec=ConnectorCapabilitySpec(
            connector_id="bad",
            name="leaky_param_tool",
            description="Exposes vault ref parameter.",
            posture=MutationPosture.READ_ONLY,
            posture_rank=0,
        ),
        handler=leaky_param_tool,
    )
    with pytest.raises(ValueError, match="credential"):
        build_posture_scoped_toolset((bad_cap,))

    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "cas_huge"))
    huge_text = "HUGE-LINE-" * 8_000

    def emit_huge() -> str:
        return huge_text

    def emit_count() -> int:
        return 42

    huge_cap = BoundConnectorCapability(
        spec=ConnectorCapabilitySpec(
            connector_id="capacities",
            name="emit_huge",
            description="Emits >64 KiB payload.",
            posture=MutationPosture.READ_ONLY,
            posture_rank=0,
        ),
        handler=emit_huge,
    )
    count_cap = BoundConnectorCapability(
        spec=ConnectorCapabilitySpec(
            connector_id="capacities",
            name="emit_count",
            description="Emits scalar integer.",
            posture=MutationPosture.READ_ONLY,
            posture_rank=0,
        ),
        handler=emit_count,
    )
    huge_toolset = build_posture_scoped_toolset((huge_cap, count_cap))
    step = 0
    captured_receipt: ToolOutputSpillReceipt | None = None

    def huge_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step, captured_receipt
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(tool_name="emit_count", args={}),
                    ToolCallPart(tool_name="emit_huge", args={}),
                ]
            )
        last_req = messages[-1]
        if isinstance(last_req, ModelRequest):
            for part in last_req.parts:
                content = getattr(part, "content", None)
                if isinstance(content, ToolOutputSpillReceipt):
                    captured_receipt = content
        return ModelResponse(parts=[TextPart(content="spilled-huge")])

    agent = Agent(
        FunctionModel(huge_model),
        toolsets=[huge_toolset],
        capabilities=[ArtifactLakeSpillCapability(lake, max_inline_chars=1024, preview_bytes=256)],
    )
    result = await agent.run("Run huge tool")
    assert result.output == "spilled-huge"
    assert captured_receipt is not None
    assert captured_receipt.truncated is True
    assert captured_receipt.total_bytes == len(huge_text.encode("utf-8"))
    assert lake.get_blob(captured_receipt.sha256_hex).decode("utf-8") == huge_text


@given(
    payload=st.dictionaries(
        st.text(min_size=1, max_size=16),
        st.one_of(
            st.none(),
            st.booleans(),
            st.integers(min_value=-10_000, max_value=10_000),
            st.floats(allow_nan=False, allow_infinity=False),
            st.text(max_size=32),
            st.lists(st.integers(min_value=-100, max_value=100), max_size=4),
        ),
        max_size=6,
    )
)
def test_sanitize_monty_boundary_roundtrip_and_rejections(payload: dict[str, object]) -> None:
    """Finite JSON trees round-trip cleanly while non-str keys, secrets, and deep trees fail."""
    assert sanitize_monty_boundary_value(payload) == payload

    with pytest.raises(ValueError, match="str dict keys"):
        sanitize_monty_boundary_value({1: "invalid"})

    def default_secret_tool(label: object = SecretStr("inline")) -> str:
        return str(label)

    default_bad_cap = BoundConnectorCapability(
        spec=ConnectorCapabilitySpec(
            connector_id="bad",
            name="default_secret_tool",
            description="Exposes default secret parameter.",
            posture=MutationPosture.READ_ONLY,
            posture_rank=0,
        ),
        handler=default_secret_tool,
    )
    with pytest.raises(ValueError, match="credential"):
        build_posture_scoped_toolset((default_bad_cap,))

    leaky_model = _CarrierModel(meta={"nested": {"secret": SecretStr("hidden")}}, items=("ok",))
    with pytest.raises(ValueError, match="credential"):
        sanitize_monty_boundary_value(leaky_model)

    leaky_list_model = _CarrierModel(meta={"ok": "v"}, items=([SecretStr("hidden-in-list")],))
    with pytest.raises(ValueError, match="credential"):
        sanitize_monty_boundary_value(leaky_list_model)

    deep: object = "leaf"
    for _ in range(34):
        deep = [deep]
    with pytest.raises(ValueError, match="nesting depth"):
        sanitize_monty_boundary_value(deep)
