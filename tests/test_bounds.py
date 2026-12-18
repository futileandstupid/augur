"""Property-based and boundary tests for ``augur.domain.bounds``."""

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import TypeAdapter, ValidationError

import augur
import augur.domain as domain_pkg
from augur.domain.bounds import (
    MAX_AGENT_TURN_TIMEOUT_SEC,
    MAX_HTTP_TIMEOUT_SEC,
    MAX_MONTY_DURATION_MS,
    MAX_MONTY_MEMORY_BYTES,
    MAX_MONTY_RECURSION_DEPTH,
    MAX_MONTY_SUSPENSIONS,
    MIN_AGENT_TURN_TIMEOUT_SEC,
    MIN_HTTP_TIMEOUT_SEC,
    MIN_MONTY_DURATION_MS,
    MIN_MONTY_MEMORY_BYTES,
    MIN_MONTY_RECURSION_DEPTH,
    MIN_MONTY_SUSPENSIONS,
    BoundedAgentTurnTimeoutSec,
    BoundedHttpTimeoutSec,
    MutationPosture,
    admits_callable_posture,
    clamp_agent_turn_timeout_sec,
    clamp_http_timeout_sec,
    clamp_monty_duration_ms,
    clamp_monty_memory_bytes,
    clamp_monty_recursion_depth,
    clamp_monty_suspensions,
    posture_to_rank,
)


@given(raw_timeout=st.integers(min_value=0, max_value=5000))
def test_clamp_http_timeout_sec_bounded_and_idempotent(raw_timeout: int) -> None:
    """Clamped HTTP timeouts stay within [1, 30] and are idempotent."""
    clamped = clamp_http_timeout_sec(raw_timeout)
    assert MIN_HTTP_TIMEOUT_SEC <= clamped <= MAX_HTTP_TIMEOUT_SEC
    assert clamp_http_timeout_sec(clamped) == clamped


def test_clamp_http_timeout_sec_exact_edges() -> None:
    """Exact boundary values for HTTP timeout clamping."""
    assert clamp_http_timeout_sec(0) == 1
    assert clamp_http_timeout_sec(15) == 15
    assert clamp_http_timeout_sec(99) == 30


@given(raw_timeout=st.integers(min_value=0, max_value=10_000))
def test_clamp_agent_turn_timeout_sec_bounded_and_idempotent(raw_timeout: int) -> None:
    """Clamped LLM turn timeouts stay within [5, 300] and are idempotent (INV-021)."""
    clamped = clamp_agent_turn_timeout_sec(raw_timeout)
    assert MIN_AGENT_TURN_TIMEOUT_SEC <= clamped <= MAX_AGENT_TURN_TIMEOUT_SEC
    assert clamp_agent_turn_timeout_sec(clamped) == clamped
    if MIN_AGENT_TURN_TIMEOUT_SEC <= raw_timeout <= MAX_AGENT_TURN_TIMEOUT_SEC:
        assert clamped == raw_timeout


def test_clamp_agent_turn_timeout_sec_exact_edges_and_exports() -> None:
    """Agent turn timeout bounds [5, 300] remain decoupled from HTTP [1, 30] (INV-021)."""
    assert (MIN_HTTP_TIMEOUT_SEC, MAX_HTTP_TIMEOUT_SEC) == (1, 30)
    assert (MIN_AGENT_TURN_TIMEOUT_SEC, MAX_AGENT_TURN_TIMEOUT_SEC) == (5, 300)
    assert clamp_agent_turn_timeout_sec(0) == 5
    assert clamp_agent_turn_timeout_sec(4) == 5
    assert clamp_agent_turn_timeout_sec(5) == 5
    assert clamp_agent_turn_timeout_sec(120) == 120
    assert clamp_agent_turn_timeout_sec(300) == 300
    assert clamp_agent_turn_timeout_sec(301) == 300

    http_adapter: TypeAdapter[BoundedHttpTimeoutSec] = TypeAdapter(BoundedHttpTimeoutSec)
    agent_adapter: TypeAdapter[BoundedAgentTurnTimeoutSec] = TypeAdapter(BoundedAgentTurnTimeoutSec)
    assert http_adapter.validate_python(30) == 30
    with pytest.raises(ValidationError):
        http_adapter.validate_python(31)
    assert agent_adapter.validate_python(120) == 120
    assert agent_adapter.validate_python(300) == 300
    with pytest.raises(ValidationError):
        agent_adapter.validate_python(4)
    with pytest.raises(ValidationError):
        agent_adapter.validate_python(301)
    with pytest.raises(ValidationError):
        clamp_agent_turn_timeout_sec(-1)

    assert domain_pkg.clamp_agent_turn_timeout_sec is clamp_agent_turn_timeout_sec
    assert domain_pkg.BoundedAgentTurnTimeoutSec is BoundedAgentTurnTimeoutSec
    assert augur.clamp_agent_turn_timeout_sec is clamp_agent_turn_timeout_sec
    assert augur.BoundedAgentTurnTimeoutSec is BoundedAgentTurnTimeoutSec


@given(
    ceiling=st.integers(min_value=0, max_value=2),
    rank=st.integers(min_value=0, max_value=2),
)
def test_admits_callable_posture_rank_order(ceiling: int, rank: int) -> None:
    """Session posture ceiling admits callables iff rank <= ceiling (INV-001)."""
    assert admits_callable_posture(ceiling, rank) is (rank <= ceiling)


def test_mutation_posture_to_rank_mapping() -> None:
    """MutationPosture maps bijectively onto ordered ranks 0, 1, and 2."""
    assert posture_to_rank(MutationPosture.READ_ONLY) == 0
    assert posture_to_rank(MutationPosture.DRAFT_ONLY) == 1
    assert posture_to_rank(MutationPosture.GATED_WRITE) == 2


@given(raw_memory=st.integers(min_value=0, max_value=1_073_741_824))
def test_clamp_monty_memory_bytes_bounded_and_idempotent(raw_memory: int) -> None:
    """Monty heap memory clamps into [4 MiB, 256 MiB] and is idempotent (INV-002)."""
    clamped = clamp_monty_memory_bytes(raw_memory)
    assert MIN_MONTY_MEMORY_BYTES <= clamped <= MAX_MONTY_MEMORY_BYTES
    assert clamp_monty_memory_bytes(clamped) == clamped


@given(raw_duration=st.integers(min_value=0, max_value=120_000))
def test_clamp_monty_duration_ms_bounded_and_idempotent(raw_duration: int) -> None:
    """Monty feed timeout clamps into [50 ms, 30000 ms] and is idempotent (INV-002)."""
    clamped = clamp_monty_duration_ms(raw_duration)
    assert MIN_MONTY_DURATION_MS <= clamped <= MAX_MONTY_DURATION_MS
    assert clamp_monty_duration_ms(clamped) == clamped


@given(raw_depth=st.integers(min_value=0, max_value=2048))
def test_clamp_monty_recursion_depth_bounded_and_idempotent(raw_depth: int) -> None:
    """Monty recursion depth clamps into [16, 256] and is idempotent (INV-002)."""
    clamped = clamp_monty_recursion_depth(raw_depth)
    assert MIN_MONTY_RECURSION_DEPTH <= clamped <= MAX_MONTY_RECURSION_DEPTH
    assert clamp_monty_recursion_depth(clamped) == clamped


@given(raw_suspensions=st.integers(min_value=0, max_value=2048))
def test_clamp_monty_suspensions_bounded_and_idempotent(raw_suspensions: int) -> None:
    """Monty host suspensions clamp into [1, 128] and are idempotent (INV-002)."""
    clamped = clamp_monty_suspensions(raw_suspensions)
    assert MIN_MONTY_SUSPENSIONS <= clamped <= MAX_MONTY_SUSPENSIONS
    assert clamp_monty_suspensions(clamped) == clamped


def test_monty_clamp_exact_edges() -> None:
    """Exact below-min, in-range, and above-max branches for Monty clamps."""
    assert clamp_monty_memory_bytes(1024) == MIN_MONTY_MEMORY_BYTES
    assert clamp_monty_memory_bytes(16_777_216) == 16_777_216
    assert clamp_monty_memory_bytes(999_999_999) == MAX_MONTY_MEMORY_BYTES
    assert clamp_monty_duration_ms(5) == MIN_MONTY_DURATION_MS
    assert clamp_monty_duration_ms(2500) == 2500
    assert clamp_monty_duration_ms(90_000) == MAX_MONTY_DURATION_MS
    assert clamp_monty_recursion_depth(2) == MIN_MONTY_RECURSION_DEPTH
    assert clamp_monty_recursion_depth(64) == 64
    assert clamp_monty_recursion_depth(999) == MAX_MONTY_RECURSION_DEPTH
    assert clamp_monty_suspensions(0) == MIN_MONTY_SUSPENSIONS
    assert clamp_monty_suspensions(24) == 24
    assert clamp_monty_suspensions(500) == MAX_MONTY_SUSPENSIONS
