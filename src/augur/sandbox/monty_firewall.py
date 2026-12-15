"""Posture-rank Monty CodeMode toolset firewall and JSON-clean host boundary guards."""

import asyncio
import functools
import inspect
import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Annotated, Final, get_args, get_type_hints

from bedrock.domain import CredentialVaultUriRef
from jezz.guards import InstanceGuard, RecursionBudget, jezz_callable
from pydantic import BaseModel, Field, SecretStr
from pydantic_ai.tools import RunContext, Tool, ToolDefinition
from pydantic_ai.toolsets import (
    AbstractToolset,
    ApprovalRequiredToolset,
    FilteredToolset,
    FunctionToolset,
)
from pydantic_ai_harness.code_mode import CodeMode, CodeModeResourceLimits

from augur.domain import (
    BoundConnectorCapability,
    BoundedHttpTimeoutSec,
    MontyResourceEnvelope,
    MutationPosture,
    MutationPostureRank,
    admits_callable_posture,
    posture_to_rank,
)

type JsonScalar = str | int | float | bool | None
type MontyJsonValue = JsonScalar | list[MontyJsonValue] | dict[str, MontyJsonValue]
type CapabilitySeq = Annotated[Sequence[BoundConnectorCapability], Field(max_length=128)]
type GuardedToolset = Annotated[AbstractToolset[object], InstanceGuard(AbstractToolset)]
type GuardedCodeMode = Annotated[CodeMode[object], InstanceGuard(CodeMode)]

_FORBIDDEN_CREDENTIAL_TYPES: Final[tuple[type[object], ...]] = (
    CredentialVaultUriRef,
    SecretStr,
)


def _annotation_contains_credential(annotation: object, *, remaining_depth: int = 8) -> bool:
    if remaining_depth <= 0 or annotation is None:
        return False
    if isinstance(annotation, type) and issubclass(annotation, _FORBIDDEN_CREDENTIAL_TYPES):
        return True
    return any(
        _annotation_contains_credential(arg, remaining_depth=remaining_depth - 1)
        for arg in get_args(annotation)
    )


def _assert_no_credential_in_signature(
    capability_name: str,
    handler: Callable[..., object],
) -> None:
    sig = inspect.signature(handler)
    try:
        hints = get_type_hints(handler, include_extras=True)
    except NameError, TypeError, ValueError:
        hints = {}
    for param_name, param in sig.parameters.items():
        if isinstance(param.default, _FORBIDDEN_CREDENTIAL_TYPES):
            msg = (
                f"Capability '{capability_name}' parameter '{param_name}' binds a default host "
                "credential object (INV-004)."
            )
            raise ValueError(msg)
        effective_ann = hints.get(param_name, param.annotation)
        if _annotation_contains_credential(effective_ann):
            msg = (
                f"Capability '{capability_name}' parameter '{param_name}' exposes a host "
                "credential type across the Monty sandbox boundary (INV-004)."
            )
            raise ValueError(msg)


def _audit_child_credentials(
    value: object,
    budget: RecursionBudget,
    next_depth: int,
) -> None:
    if isinstance(value, BaseModel):
        for field_name in type(value).model_fields:
            _assert_model_free_of_credentials(
                getattr(value, field_name),
                budget,
                remaining_depth=next_depth,
            )
        return
    if isinstance(value, Mapping):
        for raw_k, raw_v in value.items():
            _assert_model_free_of_credentials(raw_k, budget, remaining_depth=next_depth)
            _assert_model_free_of_credentials(raw_v, budget, remaining_depth=next_depth)
        return
    if isinstance(value, list | tuple | set | frozenset):
        for item in value:
            _assert_model_free_of_credentials(item, budget, remaining_depth=next_depth)


def _assert_model_free_of_credentials(
    value: object,
    budget: RecursionBudget,
    *,
    remaining_depth: int,
) -> None:
    if remaining_depth <= 0:
        msg = "Exceeded maximum nesting depth while auditing Monty boundary payload."
        raise ValueError(msg)
    with budget:
        if isinstance(value, _FORBIDDEN_CREDENTIAL_TYPES):
            msg = "Host credential object cannot cross Monty sandbox boundary (INV-004)."
            raise ValueError(msg)
        _audit_child_credentials(value, budget, remaining_depth - 1)


def _sanitize_float(value: float) -> float:
    if not math.isfinite(value):
        msg = "Monty boundary rejected non-finite float (NaN or Infinity)."
        raise ValueError(msg)
    return value


def _sanitize_mapping(
    mapping: Mapping[object, object],
    budget: RecursionBudget,
    next_depth: int,
) -> dict[str, MontyJsonValue]:
    clean_map: dict[str, MontyJsonValue] = {}
    for raw_k, raw_v in mapping.items():
        if not isinstance(raw_k, str):
            msg = f"Monty JSON boundary requires str dict keys, got {type(raw_k).__name__}."
            raise ValueError(msg)
        clean_map[raw_k] = _sanitize_recursive(raw_v, budget, remaining_depth=next_depth)
    return clean_map


def _sanitize_compound(
    value: object,
    budget: RecursionBudget,
    remaining_depth: int,
) -> MontyJsonValue:
    next_depth = remaining_depth - 1
    if isinstance(value, BaseModel):
        _assert_model_free_of_credentials(value, budget, remaining_depth=remaining_depth)
        dumped: object = value.model_dump(mode="json")
        return _sanitize_recursive(dumped, budget, remaining_depth=next_depth)
    if isinstance(value, list | tuple):
        return [_sanitize_recursive(item, budget, remaining_depth=next_depth) for item in value]
    if isinstance(value, Mapping):
        return _sanitize_mapping(value, budget, next_depth)
    msg = f"Value of type '{type(value).__name__}' is not JSON-clean for Monty sandbox."
    raise ValueError(msg)


def _sanitize_recursive(
    value: object,
    budget: RecursionBudget,
    *,
    remaining_depth: int,
) -> MontyJsonValue:
    if remaining_depth <= 0:
        msg = "Monty boundary value exceeded maximum JSON nesting depth of 32."
        raise ValueError(msg)
    with budget:
        if isinstance(value, _FORBIDDEN_CREDENTIAL_TYPES):
            msg = "Host credential object cannot cross Monty sandbox boundary (INV-004)."
            raise ValueError(msg)
        if value is None or isinstance(value, str | bool | int):
            return value
        if isinstance(value, float):
            return _sanitize_float(value)
        return _sanitize_compound(value, budget, remaining_depth)


@jezz_callable
def sanitize_monty_boundary_value(value: object) -> MontyJsonValue:
    """Validate that ``value`` is JSON-clean and free of host credential objects (INV-004)."""
    budget = RecursionBudget(max_depth=36)
    return _sanitize_recursive(value, budget, remaining_depth=32)


def _copy_resolved_annotations(
    source_fn: Callable[..., object],
    wrapper_fn: Callable[..., object],
) -> None:
    try:
        resolved: dict[str, object] = dict(get_type_hints(source_fn, include_extras=True))
    except NameError, TypeError, ValueError:
        resolved = {}
    wrapper_fn.__annotations__ = resolved


def _wrap_async_handler(
    coro_fn: Callable[..., Awaitable[object]],
    timeout_sec: int,
) -> Callable[..., Awaitable[MontyJsonValue]]:
    @functools.wraps(coro_fn)
    async def _guarded_async(*args: object, **kwargs: object) -> MontyJsonValue:
        async with asyncio.timeout(float(timeout_sec)):
            raw = await coro_fn(*args, **kwargs)
        return sanitize_monty_boundary_value(raw)

    _copy_resolved_annotations(coro_fn, _guarded_async)
    return _guarded_async


def _wrap_sync_handler(
    sync_fn: Callable[..., object],
) -> Callable[..., MontyJsonValue]:
    @functools.wraps(sync_fn)
    def _guarded_sync(*args: object, **kwargs: object) -> MontyJsonValue:
        raw = sync_fn(*args, **kwargs)
        return sanitize_monty_boundary_value(raw)

    _copy_resolved_annotations(sync_fn, _guarded_sync)
    return _guarded_sync


def _extract_rank_from_tool_def(tool_def: ToolDefinition) -> MutationPostureRank:
    meta = tool_def.metadata or {}
    raw_rank = meta.get("posture_rank", 2)
    if isinstance(raw_rank, int) and not isinstance(raw_rank, bool) and 0 <= raw_rank <= 2:
        return raw_rank
    return 2


@jezz_callable
def build_posture_scoped_toolset(
    capabilities: CapabilitySeq,
    *,
    session_ceiling: MutationPosture = MutationPosture.READ_ONLY,
    timeout_sec: BoundedHttpTimeoutSec = 30,
) -> GuardedToolset:
    """Build a posture-pruned, gated-write-approved toolset for Monty ``CodeMode`` (INV-004)."""
    ceiling_rank = posture_to_rank(session_ceiling)
    tools: list[Tool[object]] = []
    for bound in capabilities:
        spec = bound.spec
        _assert_no_credential_in_signature(spec.name, bound.handler)
        wrapped_fn: Callable[..., object] = (
            _wrap_async_handler(bound.handler, timeout_sec)
            if inspect.iscoroutinefunction(bound.handler)
            else _wrap_sync_handler(bound.handler)
        )
        tools.append(
            Tool(
                wrapped_fn,
                takes_ctx=False,
                name=spec.name,
                description=spec.description,
                metadata={
                    "connector_id": spec.connector_id,
                    "posture": spec.posture.value,
                    "posture_rank": spec.posture_rank,
                    "read_only": spec.posture_rank == 0,
                    "idempotent": spec.idempotent,
                },
            )
        )

    fn_toolset: FunctionToolset[object] = FunctionToolset(
        tools=tools,
        include_return_schema=True,
    )

    def _admits_tool(_ctx: RunContext[object], tool_def: ToolDefinition) -> bool:
        return admits_callable_posture(ceiling_rank, _extract_rank_from_tool_def(tool_def))

    filtered: FilteredToolset[object] = FilteredToolset(
        wrapped=fn_toolset,
        filter_func=_admits_tool,
    )

    def _requires_gated_approval(
        _ctx: RunContext[object],
        tool_def: ToolDefinition,
        _tool_args: dict[str, object],
    ) -> bool:
        return _extract_rank_from_tool_def(tool_def) == 2

    return ApprovalRequiredToolset(
        wrapped=filtered,
        approval_required_func=_requires_gated_approval,
    )


@jezz_callable
def build_monty_codemode(
    envelope: MontyResourceEnvelope | None = None,
) -> GuardedCodeMode:
    """Construct an isolated ``CodeMode`` capability enforcing Monty bounds and ty type-checks."""
    active_env = envelope if envelope is not None else MontyResourceEnvelope()
    limits = CodeModeResourceLimits(
        max_duration_seconds=active_env.max_duration_ms / 1000.0,
        max_memory=active_env.max_memory_bytes,
        max_suspensions=active_env.max_suspensions,
    )
    return CodeMode(
        max_tool_calls=active_env.max_suspensions,
        resource_limits=limits,
        os_access=None,
        mount=None,
        external_modules=None,
        dynamic_catalog=True,
    )
