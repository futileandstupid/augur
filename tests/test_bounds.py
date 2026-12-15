"""Property-based and boundary tests for ``augur.domain.bounds``."""

from hypothesis import given
from hypothesis import strategies as st

from augur import admits_callable_posture, clamp_http_timeout_sec


@given(raw_timeout=st.integers(min_value=0, max_value=5000))
def test_clamp_http_timeout_sec_bounded_and_idempotent(raw_timeout: int) -> None:
    """Clamped HTTP timeouts stay within [1, 30] and are idempotent."""
    clamped = clamp_http_timeout_sec(raw_timeout)
    assert 1 <= clamped <= 30
    assert clamp_http_timeout_sec(clamped) == clamped


@given(
    ceiling=st.integers(min_value=0, max_value=2),
    rank=st.integers(min_value=0, max_value=2),
)
def test_admits_callable_posture_rank_order(ceiling: int, rank: int) -> None:
    """Session posture ceiling admits callables iff rank <= ceiling."""
    assert admits_callable_posture(ceiling, rank) is (rank <= ceiling)
