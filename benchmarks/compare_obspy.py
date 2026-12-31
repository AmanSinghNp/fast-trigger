"""
Time fast-trigger against ObsPy on the same data.

    pip install obspy
    python benchmarks/compare_obspy.py

ObsPy's recursive STA/LTA averages the squared signal and fast-trigger the absolute value, so
the ratios differ. The work per sample is the same.
"""

import os
import platform
import time

import numpy as np
from obspy.signal.trigger import classic_sta_lta, recursive_sta_lta, trigger_onset

import fast_trigger

RATE = 100
STA, LTA = 30, 1000
TRACES, SECONDS = 64, 3600


def best(function, repeats=7):
    """Shortest of several runs, in milliseconds."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return min(times) * 1000.0


def main():
    gather = np.random.default_rng(0).standard_normal((TRACES, SECONDS * RATE))
    gather[:, 50_000:52_000] *= 20.0
    trace = gather[0]
    ratio = fast_trigger.compute_sta_lta(trace, sta_len=STA, lta_len=LTA)

    rows = [
        (
            "Recursive STA/LTA, 1 trace",
            lambda: fast_trigger.compute_sta_lta(trace, sta_len=STA, lta_len=LTA),
            lambda: recursive_sta_lta(trace, STA, LTA),
        ),
        (
            f"Recursive STA/LTA, {TRACES} traces",
            lambda: fast_trigger.compute_sta_lta_batch(gather, sta_len=STA, lta_len=LTA),
            lambda: [recursive_sta_lta(row, STA, LTA) for row in gather],
        ),
        (
            f"The same against classic STA/LTA, {TRACES} traces",
            lambda: fast_trigger.compute_sta_lta_batch(gather, sta_len=STA, lta_len=LTA),
            lambda: [classic_sta_lta(row, STA, LTA) for row in gather],
        ),
        (
            "Trigger on and off times, 1 trace",
            lambda: fast_trigger.trigger_onsets(ratio, 1.2, 0.9),
            lambda: trigger_onset(ratio, 1.2, 0.9),
        ),
    ]
    print(f"{SECONDS} s at {RATE} Hz, {os.cpu_count()} cores, {platform.machine()}\n")
    print("| Task | fast-trigger | ObsPy | Ratio |")
    print("| :-- | --: | --: | --: |")
    for name, ours, theirs in rows:
        a, b = best(ours), best(theirs)
        print(f"| {name} | {a:.2f} ms | {b:.2f} ms | {b / a:.1f}x |")


if __name__ == "__main__":
    main()
