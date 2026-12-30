"""fast-trigger: High-performance seismic event detection"""

__version__ = "0.1.0"

import json
import math
import operator
import os
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, TextIO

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
    out = np.empty(arr.shape)
    _compute_sta_lta_impl(arr, sta_len=sta_len, lta_len=lta_len, out=out)
    return out


def compute_sta_lta_batch(data, *, sta_len, lta_len):
    """STA/LTA ratio for multiple traces. Uses OpenMP; calling from many threads may over-subscribe. Inputs with NaN/Inf may produce non-finite output."""
    arr = np.asarray(data, dtype=np.float64, order="C")
    if arr.ndim != 2:
        raise ValueError("Expected 2D array")
    out = np.empty(arr.shape)
    _compute_sta_lta_batch_impl(arr, sta_len=sta_len, lta_len=lta_len, out=out)
    return out


def trigger_onsets(
    cft: ArrayLike,
    thr_on: float,
    thr_off: float,
    *,
    max_len: int | None = None,
    skip: int = 0,
) -> NDArray[np.int64]:
    """Trigger windows as (n, 2) array of [on, off] sample indices.

    A trigger opens at the first sample above thr_on and closes at the first later sample below
    thr_off. A trigger still open at the end closes at the last sample. max_len (samples)
    force-closes longer triggers, and the next trigger can open right after one. Samples before
    skip never open a trigger. NaN values in cft raise ValueError.

    This is not identical to ObsPy trigger_onset. ObsPy compares with >=, ends a trigger at the
    last sample at or above thr_off, and does not reopen after a max_len force-close while the
    signal stays above thr_on. Window ends can differ by one sample.
    """
    arr = np.asarray(cft, dtype=np.float64, order="C")
    if arr.ndim != 1:
        raise ValueError("Expected 1D array")
    # Comparisons with NaN are not reliable under -ffast-math, so reject NaN before the scan
    if np.isnan(arr).any():
        raise ValueError("cft must not contain NaN")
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


_PHASES = ("P", "S", "?")


def extract_picks(
    data: ArrayLike,
    *,
    stations: Sequence[str],
    starttime: float,
    sampling_rate: float,
    sta_len: int,
    lta_len: int,
    thr_on: float,
    thr_off: float,
    phase: str = "P",
    network: str | None = None,
    max_len: int | None = None,
) -> list[dict[str, Any]]:
    """Pick records for every STA/LTA trigger window in a gather of traces.

    data is (n_traces, n_samples) and stations names each trace. starttime is the epoch time
    (seconds, UTC) of sample 0. sta_len and lta_len are in samples. The first lta_len samples
    of each trace are skipped. Each record holds station, time (trigger on), end_time (trigger
    off), phase, snr (largest STA/LTA value inside the window) and trace_index, plus network
    when given. Records are sorted by time.
    """
    arr = np.asarray(data, dtype=np.float64, order="C")
    if arr.ndim != 2:
        raise ValueError("Expected 2D array")
    if not np.all(np.isfinite(arr)):
        raise ValueError("data must be finite")
    stations = list(stations)
    if len(stations) != arr.shape[0]:
        raise ValueError("stations must have one entry per trace")
    if not all(isinstance(station, str) for station in stations):
        raise TypeError("stations must be strings")
    starttime = float(starttime)
    if not math.isfinite(starttime):
        raise ValueError("starttime must be finite")
    sampling_rate = float(sampling_rate)
    # Negated comparison so that NaN is rejected too
    if not (math.isfinite(sampling_rate) and sampling_rate > 0):
        raise ValueError("sampling_rate must be > 0")
    thr_on = float(thr_on)
    # The STA/LTA ratio is never negative, so a negative threshold would give snr <= 0
    if not thr_on >= 0:
        raise ValueError("thr_on must be >= 0")
    if phase not in _PHASES:
        raise ValueError('phase must be "P", "S" or "?"')
    if network is not None and not isinstance(network, str):
        raise TypeError("network must be a string or None")
    if arr.shape[0] == 0:
        return []

    cft = compute_sta_lta_batch(arr, sta_len=sta_len, lta_len=lta_len)
    picks = []
    for trace_index in range(arr.shape[0]):
        windows = trigger_onsets(
            cft[trace_index],
            thr_on,
            thr_off,
            max_len=max_len,
            skip=lta_len,
        )
        for on, off in windows.tolist():
            pick: dict[str, Any] = {"station": stations[trace_index]}
            if network is not None:
                pick["network"] = network
            pick["time"] = starttime + on / sampling_rate
            pick["phase"] = phase
            pick["snr"] = float(np.max(cft[trace_index, on : off + 1]))
            pick["end_time"] = starttime + off / sampling_rate
            pick["trace_index"] = trace_index
            picks.append(pick)
    picks.sort(key=lambda pick: (pick["time"], pick["trace_index"]))
    return picks


def write_picks_jsonl(
    picks: Iterable[Mapping[str, Any]],
    dest: str | os.PathLike[str] | TextIO,
) -> int:
    """Write pick records as JSON Lines to a path or an open text file. Returns the record count.

    Values must be finite, since NaN and Infinity are not valid JSON.
    """
    if isinstance(dest, str | os.PathLike):
        with open(dest, "w", encoding="utf-8") as handle:
            return _write_json_lines(picks, handle)
    return _write_json_lines(picks, dest)


def _write_json_lines(picks: Iterable[Mapping[str, Any]], handle: TextIO) -> int:
    count = 0
    for pick in picks:
        handle.write(json.dumps(pick, allow_nan=False) + "\n")
        count += 1
    return count


__all__ = [
    "__version__",
    "compute_sta_lta",
    "compute_sta_lta_batch",
    "extract_picks",
    "trigger_onsets",
    "write_picks_jsonl",
]
