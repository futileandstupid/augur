"""Z3-proved Monty resource bounds, HTTP timeout clamps, and posture-rank admission kernels."""

from typing import Annotated, Final

import icontract
from jezz.guards import NonNegativeInt, jezz_callable
from pydantic import Field

type MutationPostureRank = Annotated[int, Field(ge=0, le=2)]
type BoundedHttpTimeoutSec = Annotated[int, Field(ge=1, le=30)]

MIN_HTTP_TIMEOUT_SEC: Final[int] = 1
MAX_HTTP_TIMEOUT_SEC: Final[int] = 30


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
