import time

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from fast_trigger import trigger_onsets


def _reference_trigger_onsets(cft, thr_on, thr_off, max_len, skip):
    """Sample-by-sample state machine used as the oracle for the property test"""
    n = len(cft)
    windows = []
    on = None
    last_off = -1
    for k in range(n):
        if on is None:
            if k >= skip and k > last_off and cft[k] > thr_on:
                on = k
        elif cft[k] < thr_off:
            windows.append([on, k])
            last_off = k
            on = None
        elif max_len is not None and k - on >= max_len:
            windows.append([on, k])
            last_off = k
            on = None
    if on is not None:
        windows.append([on, n - 1])
    return windows


def test_no_trigger_returns_empty_pairs():
    cft = np.array([0.1, 0.2, 0.3, 0.2])
    result = trigger_onsets(cft, 1.0, 0.5)
    assert result.shape == (0, 2)
    assert result.dtype == np.int64


def test_empty_input_returns_empty_pairs():
    result = trigger_onsets(np.array([]), 1.0, 0.5)
    assert result.shape == (0, 2)
    assert result.dtype == np.int64


def test_single_trigger_opens_above_thr_on_and_closes_below_thr_off():
    cft = [0.0, 2.0, 3.0, 0.8, 0.2, 0.0]
    result = trigger_onsets(cft, thr_on=1.5, thr_off=0.5)
    assert result.tolist() == [[1, 4]]


def test_trigger_still_open_at_end_closes_at_last_sample():
    cft = [0.0, 2.0, 3.0, 2.5]
    result = trigger_onsets(cft, thr_on=1.5, thr_off=0.5)
    assert result.tolist() == [[1, 3]]


def test_trigger_opening_on_last_sample_closes_on_itself():
    result = trigger_onsets([0.0, 0.0, 2.0], thr_on=1.5, thr_off=0.5)
    assert result.tolist() == [[2, 2]]


def test_values_between_thresholds_keep_trigger_open():
    cft = [0.0, 2.0, 1.0, 0.9, 1.2, 0.4]
    result = trigger_onsets(cft, thr_on=1.5, thr_off=0.5)
    assert result.tolist() == [[1, 5]]


def test_sample_equal_to_thr_on_does_not_open_trigger():
    result = trigger_onsets([0.0, 1.5, 0.0], thr_on=1.5, thr_off=0.5)
    assert result.shape == (0, 2)


def test_sample_equal_to_thr_off_does_not_close_trigger():
    cft = [0.0, 2.0, 0.5, 0.0]
    result = trigger_onsets(cft, thr_on=1.5, thr_off=0.5)
    assert result.tolist() == [[1, 3]]


def test_multiple_triggers_next_opens_after_previous_closes():
    cft = [2.0, 0.9, 0.0, 2.0, 2.0, 0.0, 0.0, 2.0]
    result = trigger_onsets(cft, thr_on=1.5, thr_off=0.5)
    assert result.tolist() == [[0, 2], [3, 5], [7, 7]]


def test_max_len_force_closes_long_trigger():
    cft = [0.0, 2.0, 2.0, 2.0, 2.0, 2.0, 0.0]
    result = trigger_onsets(cft, thr_on=1.5, thr_off=0.5, max_len=3)
    # Samples still above thr_on after the forced close start a new trigger
    assert result.tolist() == [[1, 4], [5, 6]]


def test_max_len_equal_to_duration_keeps_natural_close():
    cft = [0.0, 2.0, 2.0, 0.0]
    result = trigger_onsets(cft, thr_on=1.5, thr_off=0.5, max_len=2)
    assert result.tolist() == [[1, 3]]


def test_max_len_larger_than_trace_has_no_effect():
    cft = [0.0, 2.0, 2.0, 2.0]
    result = trigger_onsets(cft, thr_on=1.5, thr_off=0.5, max_len=10**30)
    assert result.tolist() == [[1, 3]]


def test_max_len_on_long_run_scans_each_sample_once():
    # Every window is force-closed and the signal never drops below thr_off. Each window must
    # close after max_len samples, not after a scan to the end of the trace, which is quadratic.
    cft = np.full(1_000_000, 2.0)
    start = time.perf_counter()
    windows = trigger_onsets(cft, thr_on=1.5, thr_off=0.5, max_len=10)
    elapsed = time.perf_counter() - start

    assert windows.shape == (90_910, 2)
    assert windows[0].tolist() == [0, 10]
    assert windows[1].tolist() == [11, 21]
    # The last window is cut short by the end of the trace
    assert windows[-1].tolist() == [999_999, 999_999]
    assert elapsed < 1.0


def test_skip_prevents_early_opening():
    cft = [2.0, 2.0, 0.0, 2.0, 0.0]
    result = trigger_onsets(cft, thr_on=1.5, thr_off=0.5, skip=2)
    assert result.tolist() == [[3, 4]]


def test_skip_beyond_trace_length_returns_empty_pairs():
    result = trigger_onsets([2.0, 2.0], thr_on=1.5, thr_off=0.5, skip=10)
    assert result.shape == (0, 2)


def test_thr_off_equal_to_thr_on_is_allowed():
    # A sample equal to thr_off does not close the trigger, the comparison is strict
    cft = [0.0, 2.0, 2.0, 1.0, 2.0, 0.0]
    result = trigger_onsets(cft, thr_on=1.0, thr_off=1.0)
    assert result.tolist() == [[1, 5]]


def test_rejects_non_1d_input():
    with pytest.raises(ValueError, match="Expected 1D array"):
        trigger_onsets(np.ones((2, 3)), 1.0, 0.5)


def test_rejects_thr_off_above_thr_on():
    with pytest.raises(ValueError, match="thr_off must be <= thr_on"):
        trigger_onsets([0.0, 2.0], thr_on=0.5, thr_off=1.5)


def test_rejects_nan_thresholds():
    with pytest.raises(ValueError, match="thr_off must be <= thr_on"):
        trigger_onsets([0.0, 2.0], thr_on=float("nan"), thr_off=0.5)
    with pytest.raises(ValueError, match="thr_off must be <= thr_on"):
        trigger_onsets([0.0, 2.0], thr_on=1.5, thr_off=float("nan"))


@pytest.mark.parametrize(
    "cft",
    [[np.nan, 0.0, 0.0], [0.0, 2.0, np.nan, 0.0], [np.nan, np.nan]],
)
def test_rejects_nan_in_cft(cft):
    # NaN is never above thr_on, so it must not open or extend a trigger
    with pytest.raises(ValueError, match="cft must not contain NaN"):
        trigger_onsets(cft, thr_on=1.5, thr_off=0.5)


def test_accepts_infinite_values_in_cft():
    cft = [0.0, np.inf, 2.0, 0.0, -np.inf, 2.0, 0.0]
    result = trigger_onsets(cft, thr_on=1.5, thr_off=0.5)
    assert result.tolist() == [[1, 3], [5, 6]]


def test_rejects_negative_skip():
    with pytest.raises(ValueError, match="skip must be >= 0"):
        trigger_onsets([0.0, 2.0], 1.5, 0.5, skip=-1)


@pytest.mark.parametrize("max_len", [0, -1])
def test_rejects_non_positive_max_len(max_len):
    with pytest.raises(ValueError, match="max_len must be > 0"):
        trigger_onsets([0.0, 2.0], 1.5, 0.5, max_len=max_len)


_SAMPLE_VALUES = st.one_of(
    st.sampled_from([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]),
    st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
)


@st.composite
def _trigger_case(draw):
    cft = draw(st.lists(_SAMPLE_VALUES, min_size=0, max_size=200))
    a = draw(_SAMPLE_VALUES)
    b = draw(_SAMPLE_VALUES)
    thr_on = max(a, b)
    thr_off = min(a, b)
    max_len = draw(st.one_of(st.none(), st.integers(min_value=1, max_value=250)))
    skip = draw(st.integers(min_value=0, max_value=250))
    return cft, thr_on, thr_off, max_len, skip


@settings(
    max_examples=300,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(_trigger_case())
def test_hypothesis_trigger_onsets_matches_reference(case):
    cft, thr_on, thr_off, max_len, skip = case
    expected = _reference_trigger_onsets(cft, thr_on, thr_off, max_len, skip)
    result = trigger_onsets(
        np.asarray(cft, dtype=np.float64),
        thr_on,
        thr_off,
        max_len=max_len,
        skip=skip,
    )
    assert result.dtype == np.int64
    assert result.tolist() == expected

    windows = result.tolist()
    for on, off in windows:
        assert skip <= on <= off < len(cft)
        if max_len is not None:
            assert off - on <= max_len
    for (_, prev_off), (next_on, _) in zip(windows, windows[1:], strict=False):
        assert next_on > prev_off


@pytest.mark.slow
def test_trigger_onsets_scans_1e7_samples_under_one_second():
    rng = np.random.default_rng(0)
    cft = rng.standard_normal(10_000_000)

    start = time.perf_counter()
    windows = trigger_onsets(cft, thr_on=2.0, thr_off=1.0)
    elapsed = time.perf_counter() - start

    assert windows.shape[1] == 2
    assert windows.shape[0] > 0
    assert elapsed < 1.0
