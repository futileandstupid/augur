"""Z3-proved Monty resource bounds, HTTP timeout clamps, and posture-rank admission kernels."""

from enum import StrEnum
from typing import Annotated, Final

import icontract
from jezz.guards import NonNegativeInt, jezz_callable
from pydantic import Field

type MutationPostureRank = Annotated[int, Field(ge=0, le=2)]
type BoundedHttpTimeoutSec = Annotated[int, Field(ge=1, le=30)]
type BoundedAgentTurnTimeoutSec = Annotated[int, Field(ge=5, le=300)]
type BoundedMontyMemoryBytes = Annotated[int, Field(ge=4_194_304, le=268_435_456)]
type BoundedMontyDurationMs = Annotated[int, Field(ge=50, le=30_000)]
type BoundedMontyRecursionDepth = Annotated[int, Field(ge=16, le=256)]
type BoundedMontySuspensions = Annotated[int, Field(ge=1, le=128)]

MIN_HTTP_TIMEOUT_SEC: Final[int] = 1
MAX_HTTP_TIMEOUT_SEC: Final[int] = 30
MIN_AGENT_TURN_TIMEOUT_SEC: Final[int] = 5
MAX_AGENT_TURN_TIMEOUT_SEC: Final[int] = 300
MIN_MONTY_MEMORY_BYTES: Final[int] = 4_194_304
MAX_MONTY_MEMORY_BYTES: Final[int] = 268_435_456
MIN_MONTY_DURATION_MS: Final[int] = 50
MAX_MONTY_DURATION_MS: Final[int] = 30_000
MIN_MONTY_RECURSION_DEPTH: Final[int] = 16
MAX_MONTY_RECURSION_DEPTH: Final[int] = 256
MIN_MONTY_SUSPENSIONS: Final[int] = 1
MAX_MONTY_SUSPENSIONS: Final[int] = 128


class MutationPosture(StrEnum):
    """Ordered capability mutation postures across Monty CodeMode and MCP surfaces."""

    READ_ONLY = "read_only"
    DRAFT_ONLY = "draft_only"
    GATED_WRITE = "gated_write"


@jezz_callable
@icontract.ensure(lambda result: 0 <= result <= 2)
def posture_to_rank(posture: MutationPosture) -> MutationPostureRank:
    """Map a symbolic ``MutationPosture`` onto its numeric order rank in ``{0, 1, 2}``."""
    if posture == MutationPosture.READ_ONLY:
        return 0
    if posture == MutationPosture.DRAFT_ONLY:
        return 1
    return 2


@jezz_callable
@icontract.require(lambda timeout_sec: timeout_sec >= 0)
@icontract.ensure(lambda result: 1 <= result <= 30)
def clamp_http_timeout_sec(timeout_sec: NonNegativeInt) -> BoundedHttpTimeoutSec:
    """Clamp outbound search and Capacities HTTP timeout seconds into ``[1, 30]``."""
    if timeout_sec < 1:
        return 1
    if timeout_sec > 30:
        return 30
    return timeout_sec


@jezz_callable
@icontract.require(lambda timeout_sec: timeout_sec >= 0)
@icontract.ensure(lambda result: 5 <= result <= 300)
def clamp_agent_turn_timeout_sec(timeout_sec: NonNegativeInt) -> BoundedAgentTurnTimeoutSec:
    """Clamp LLM synthesis and falsification turn timeout seconds into ``[5, 300]`` (INV-021)."""
    if timeout_sec < 5:
        return 5
    if timeout_sec > 300:
        return 300
    return timeout_sec


@jezz_callable
@icontract.require(lambda session_ceiling_rank: 0 <= session_ceiling_rank <= 2)
@icontract.require(lambda callable_rank: 0 <= callable_rank <= 2)
@icontract.ensure(
    lambda session_ceiling_rank, callable_rank, result: (
        result == (callable_rank <= session_ceiling_rank)
    )
)
def admits_callable_posture(
    session_ceiling_rank: MutationPostureRank,
    callable_rank: MutationPostureRank,
) -> bool:
    """Return True iff callable mutation rank does not exceed the active session ceiling."""
    return callable_rank <= session_ceiling_rank


@jezz_callable
@icontract.require(lambda memory_bytes: memory_bytes >= 0)
@icontract.ensure(lambda result: 4_194_304 <= result <= 268_435_456)
def clamp_monty_memory_bytes(memory_bytes: NonNegativeInt) -> BoundedMontyMemoryBytes:
    """Clamp Monty sandbox heap memory bytes into ``[4 MiB, 256 MiB]`` (INV-002)."""
    if memory_bytes < 4_194_304:
        return 4_194_304
    if memory_bytes > 268_435_456:
        return 268_435_456
    return memory_bytes


@jezz_callable
@icontract.require(lambda duration_ms: duration_ms >= 0)
@icontract.ensure(lambda result: 50 <= result <= 30_000)
def clamp_monty_duration_ms(duration_ms: NonNegativeInt) -> BoundedMontyDurationMs:
    """Clamp Monty per-feed execution timeout milliseconds into ``[50, 30000]`` (INV-002)."""
    if duration_ms < 50:
        return 50
    if duration_ms > 30_000:
        return 30_000
    return duration_ms


@jezz_callable
@icontract.require(lambda recursion_depth: recursion_depth >= 0)
@icontract.ensure(lambda result: 16 <= result <= 256)
def clamp_monty_recursion_depth(recursion_depth: NonNegativeInt) -> BoundedMontyRecursionDepth:
    """Clamp Monty call-stack recursion depth into ``[16, 256]`` (INV-002)."""
    if recursion_depth < 16:
        return 16
    if recursion_depth > 256:
        return 256
    return recursion_depth


@jezz_callable
@icontract.require(lambda max_suspensions: max_suspensions >= 0)
@icontract.ensure(lambda result: 1 <= result <= 128)
def clamp_monty_suspensions(max_suspensions: NonNegativeInt) -> BoundedMontySuspensions:
    """Clamp Monty cumulative host suspensions into ``[1, 128]`` (INV-002)."""
    if max_suspensions < 1:
        return 1
    if max_suspensions > 128:
        return 128
    return max_suspensions
