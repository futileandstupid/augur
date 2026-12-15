"""Pydantic AI capability spilling oversized tool outputs directly to bedrock ArtifactLakePort."""

import asyncio
from collections.abc import Callable
from typing import Annotated, Final

from bedrock.domain import (
    ArtifactLakePort,
    BoundedSpillPreviewBytes,
    ToolOutputSpillReceipt,
    clamp_spill_preview_bytes,
)
from jezz.guards import InstanceGuard, jezz_callable
from pydantic import Field, TypeAdapter
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.capabilities.abstract import ValidatedToolArgs, WrapToolExecuteHandler
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.tools import RunContext, ToolDefinition

from augur.domain import BoundedHttpTimeoutSec

type GuardedArtifactLake = Annotated[ArtifactLakePort, InstanceGuard(ArtifactLakePort)]
type BoundedInlineChars = Annotated[int, Field(ge=64, le=65_536)]
type GuardedRunContext = Annotated[RunContext[object], InstanceGuard(RunContext)]
type GuardedToolCallPart = Annotated[ToolCallPart, InstanceGuard(ToolCallPart)]
type GuardedToolDefinition = Annotated[ToolDefinition, InstanceGuard(ToolDefinition)]
type GuardedValidatedArgs = Annotated[ValidatedToolArgs, InstanceGuard(dict)]
type GuardedExecuteHandler = Annotated[WrapToolExecuteHandler, InstanceGuard(Callable)]

_MAX_SPILL_TEXT_CHARS: Final[int] = 65_536
_GENERIC_JSON_ADAPTER: Final[TypeAdapter[object]] = TypeAdapter(object)


def _render_tool_output_text(raw_result: object) -> str:
    if isinstance(raw_result, str):
        return raw_result
    if isinstance(raw_result, bytes | bytearray):
        return bytes(raw_result).decode("utf-8", errors="replace")
    return _GENERIC_JSON_ADAPTER.dump_json(raw_result).decode("utf-8")


def _spill_rendered_text(
    lake: ArtifactLakePort,
    rendered_text: str,
    preview_bytes: BoundedSpillPreviewBytes,
) -> ToolOutputSpillReceipt:
    clamped_preview = clamp_spill_preview_bytes(preview_bytes)
    if len(rendered_text) <= _MAX_SPILL_TEXT_CHARS:
        return lake.spill_tool_output(rendered_text, preview_bytes=clamped_preview)
    raw_bytes = rendered_text.encode("utf-8")
    write_receipt = lake.put_blob(raw_bytes, media_type="text/plain; charset=utf-8")
    preview = raw_bytes[:clamped_preview].decode("utf-8", errors="ignore")
    return ToolOutputSpillReceipt(
        artifact_uri=write_receipt.artifact_uri,
        sha256_hex=write_receipt.sha256_hex,
        total_bytes=write_receipt.size_bytes,
        preview_text=preview,
        truncated=True,
    )


class ArtifactLakeSpillCapability(AbstractCapability[object]):
    """Intercept oversized tool outputs and spill atomically to ``ArtifactLakePort`` (INV-005)."""

    @jezz_callable
    def __init__(
        self,
        lake: GuardedArtifactLake,
        *,
        max_inline_chars: BoundedInlineChars = 4096,
        preview_bytes: BoundedSpillPreviewBytes = 1024,
        timeout_sec: BoundedHttpTimeoutSec = 30,
    ) -> None:
        self._lake: ArtifactLakePort = lake
        self._max_inline_chars: int = max_inline_chars
        self._preview_bytes: int = preview_bytes
        self._timeout_sec: int = timeout_sec

    @jezz_callable
    async def wrap_tool_execute(
        self,
        ctx: GuardedRunContext,
        *,
        call: GuardedToolCallPart,
        tool_def: GuardedToolDefinition,
        args: GuardedValidatedArgs,
        handler: GuardedExecuteHandler,
    ) -> object:
        """Execute ``handler`` and spill outputs exceeding ``max_inline_chars`` to CAS/S3."""
        _ = (ctx, call, tool_def)
        async with asyncio.timeout(float(self._timeout_sec)):
            raw_result: object = await handler(args)
        if raw_result is None or isinstance(
            raw_result,
            bool | int | float | ToolOutputSpillReceipt,
        ):
            return raw_result
        rendered = _render_tool_output_text(raw_result)
        if len(rendered) <= self._max_inline_chars:
            return raw_result
        return _spill_rendered_text(self._lake, rendered, self._preview_bytes)
