"""fast-trigger: High-performance seismic event detection"""

__version__ = "0.1.0"

import operator

import numpy as np
from numpy.typing import ArrayLike, NDArray

from fast_trigger._fast_trigger_impl import (
    compute_sta_lta as _compute_sta_lta_impl,
)
from fast_trigger._fast_trigger_impl import (
    compute_sta_lta_batch as _compute_sta_lta_batch_impl,
)
from fast_trigger._fast_trigger_impl import (
    trigger_onsets as _trigger_onsets_impl,
)


def compute_sta_lta(data, *, sta_len, lta_len):
    """STA/LTA ratio for a single trace. Inputs with NaN/Inf may produce non-finite output."""
    arr = np.asarray(data, dtype=np.float64, order="C")
    if arr.ndim != 1:
        raise ValueError("Expected 1D array")
    return _compute_sta_lta_impl(arr, sta_len=sta_len, lta_len=lta_len)


def compute_sta_lta_batch(data, *, sta_len, lta_len):
    """STA/LTA ratio for multiple traces. Uses OpenMP; calling from many threads may over-subscribe. Inputs with NaN/Inf may produce non-finite output."""
    arr = np.asarray(data, dtype=np.float64, order="C")
    if arr.ndim != 2:
        raise ValueError("Expected 2D array")
    return _compute_sta_lta_batch_impl(arr, sta_len=sta_len, lta_len=lta_len)


def trigger_onsets(
    cft: ArrayLike,
    thr_on: float,
    thr_off: float,
    *,
    max_len: int | None = None,
    skip: int = 0,
) -> NDArray[np.int64]:
    """Trigger windows as (n, 2) array of [on, off] sample indices, as ObsPy trigger_onset does.

    A trigger opens at the first sample above thr_on and closes at the first later sample below
    thr_off. A trigger still open at the end closes at the last sample. max_len (samples)
    force-closes longer triggers. Samples before skip never open a trigger.
    """
    arr = np.asarray(cft, dtype=np.float64, order="C")
    if arr.ndim != 1:
        raise ValueError("Expected 1D array")
    thr_on = float(thr_on)
    thr_off = float(thr_off)
    # Negated comparison so that NaN thresholds are rejected too
    if not thr_off <= thr_on:
        raise ValueError("thr_off must be <= thr_on")
    skip = operator.index(skip)
    if skip < 0:
        raise ValueError("skip must be >= 0")
    # 0 tells the core that triggers are unlimited
    if max_len is None:
        max_len_samples = 0
    else:
        max_len_samples = operator.index(max_len)
        if max_len_samples <= 0:
            raise ValueError("max_len must be > 0")
    # Limits at or above the trace length have no effect, so clamp to keep them in range
    n = arr.shape[0]
    return _trigger_onsets_impl(
        arr,
        thr_on,
        thr_off,
        min(max_len_samples, n),
        min(skip, n),
    )


__all__ = ["__version__", "compute_sta_lta", "compute_sta_lta_batch", "trigger_onsets"]
