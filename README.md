# fast-trigger

Finds possible earthquake arrivals in recordings: STA/LTA, trigger windows and picks, with a C++23 core for Python.

An hour of 64 traces at 100 Hz, on 4 cores (Linux, x86-64):

| Task | fast-trigger | ObsPy 1.5.2 |
| :-- | --: | --: |
| Recursive STA/LTA, all 64 traces | 30 ms | 144 ms |
| Recursive STA/LTA, 1 trace | 0.7 ms | 0.8 ms |
| Trigger on and off times, 1 trace | 0.4 ms | 2.2 ms |

The gain on many traces comes mostly from using all cores and fewer memory pages. For one trace, ObsPy is as fast. `python benchmarks/compare_obspy.py` repeats this.

## Project Status

- **Maturity:** Alpha
- **Audience:** Science/Research
- **Python:** 3.12+
- **Platform support:** Linux, macOS and Windows are tested on every change

## Installation

```bash
pip install fast-trigger
```

To build it from a source checkout, you need a C++23 compiler such as GCC 13, recent Xcode or Visual Studio 2022:

```bash
pip install .
```

## Quickstart

```python
import numpy as np
import fast_trigger

data = np.random.randn(1000)
sta_lta = fast_trigger.compute_sta_lta(data, sta_len=10, lta_len=100)

batch = np.vstack([data, data * 0.5])
batch_sta_lta = fast_trigger.compute_sta_lta_batch(batch, sta_len=10, lta_len=100)

assert sta_lta.shape == data.shape
assert batch_sta_lta.shape == batch.shape
assert np.all(np.isfinite(sta_lta))
assert np.all(np.isfinite(batch_sta_lta))
```

## Pick Extraction

`extract_picks` runs STA/LTA on a gather and returns one pick per trigger window. `write_picks_jsonl` writes the picks as JSON Lines, to a path or an open text file.

```python
import numpy as np
import fast_trigger

gather = np.random.default_rng(0).standard_normal((3, 2000))
gather[1, 800:900] += 30.0  # synthetic arrival on the second trace

picks = fast_trigger.extract_picks(
    gather,
    stations=["ST01", "ST02", "ST03"],
    starttime=1_700_000_000.0,  # epoch seconds (UTC) of sample 0
    sampling_rate=100.0,
    sta_len=10,
    lta_len=100,
    thr_on=4.0,
    thr_off=2.0,
    network="XX",
)
n_written = fast_trigger.write_picks_jsonl(picks, "picks.jsonl")
```

Each record holds `station`, `time` (trigger on), `end_time` (trigger off), `phase`, `snr` (largest STA/LTA value inside the window) and `trace_index`. `network` is included when given. Records are sorted by `time`.

[Breccia](https://github.com/AmanSinghNp/breccia) reads this format and turns the picks into located earthquakes. To go from recordings to a catalog in one step, use `breccia detect`, which runs fast-trigger for you.

## Development

Install editable mode with development and test dependencies:

```bash
pip install -e ".[dev,test]"
```

Run local checks:

```bash
ruff check src tests
ruff format --check src tests
mypy
pytest -q tests
```

## API Behavior Notes

- `compute_sta_lta(data, sta_len=..., lta_len=...)` expects a **1D** numeric array.
- `compute_sta_lta_batch(data, sta_len=..., lta_len=...)` expects a **2D** numeric array with shape `(n_traces, n_samples)`.
- Window rules: `sta_len > 0`, `lta_len > 0`, and `sta_len < lta_len`.
- Invalid dimensions or invalid window lengths raise `ValueError` from the Python API.
- `trigger_onsets(cft, thr_on, thr_off, *, max_len=None, skip=0)` expects a **1D** array and returns an `(n, 2)` int64 array of `[on, off]` sample indices, with strict comparisons: a trigger opens above `thr_on` and closes below `thr_off`. This is close to ObsPy `trigger_onset` but not identical (ObsPy uses `>=`, so window ends can differ by one sample). Requires `thr_off <= thr_on`, `skip >= 0`, and `max_len > 0` when given. NaN values in `cft` raise `ValueError`.
- `extract_picks(data, *, stations, starttime, sampling_rate, sta_len, lta_len, thr_on, thr_off, phase="P", network=None, max_len=None)` expects a **2D** finite array with one station per row and returns a list of pick dicts. `phase` is `"P"`, `"S"` or `"?"`. Requires `thr_on >= 0` (the STA/LTA ratio is never negative), `thr_off <= thr_on`, and a positive `sampling_rate`. Empty input (no traces) returns an empty list.
- `write_picks_jsonl(picks, dest)` writes one JSON object per line to a path or a text file object and returns the number of records. Values must be finite, since NaN and Infinity are not valid JSON.

## Robustness Testing

Run property-based tests (Hypothesis):

```bash
pytest -q tests/test_hypothesis.py
```

Run the full local test suite:

```bash
pytest -q tests
```

## Build options

- **Strict floating-point:** On non-Windows builds, Release mode uses `-ffast-math` by default for speed. For strict IEEE behavior, set `-DFAST_TRIGGER_STRICT_FLOAT=ON` when configuring CMake.
- **Portable vs native CPU tuning:** Release builds are portable by default (no `-march=native`). For local, host-specific tuning, set `-DFAST_TRIGGER_ENABLE_NATIVE_OPT=ON`.
- **OpenMP and Python threads:** `compute_sta_lta_batch` uses OpenMP internally. Calling it from many Python threads at once can over-subscribe the CPU. Prefer limiting concurrency (e.g. one batch call at a time from a thread pool, or set `OMP_NUM_THREADS` in the environment).

## Sanitizer Build (Linux GCC/Clang)

The CMake option `FAST_TRIGGER_ENABLE_SANITIZERS=ON` enables AddressSanitizer and UndefinedBehaviorSanitizer instrumentation.

Note: The commands below use POSIX-style line continuation and environment variables.

```bash
cmake -S . -B build-sanitizers \
  -DFAST_TRIGGER_ENABLE_SANITIZERS=ON \
  -DBUILD_TESTING=ON \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build-sanitizers --parallel
ctest --test-dir build-sanitizers --output-on-failure
```

Recommended runtime options:

```bash
ASAN_OPTIONS=detect_leaks=1:abort_on_error=1:strict_string_checks=1 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
pytest -q tests
```

## Works with

| Tool | What it does |
| :-- | :-- |
| [Breccia](https://github.com/AmanSinghNp/breccia) | Turns recordings or arrivals into located earthquakes. Uses fast-trigger |
| [Basalt](https://github.com/AmanSinghNp/Basalt) | Removes noise from dense array recordings |
| [torch-friction](https://github.com/AmanSinghNp/torch-friction) | Fault friction laws you can train through in PyTorch |
| [seismic-linter](https://github.com/AmanSinghNp/seismic-linter) | Finds future data leaking into earthquake forecasting code |

## License

Apache-2.0. See [LICENSE](https://github.com/AmanSinghNp/fast-trigger/blob/main/LICENSE).

## Links

- [Changelog](https://github.com/AmanSinghNp/fast-trigger/blob/main/CHANGELOG.md)
- [Security policy](https://github.com/AmanSinghNp/fast-trigger/blob/main/SECURITY.md)
- [Repository](https://github.com/AmanSinghNp/fast-trigger)
- [Issues](https://github.com/AmanSinghNp/fast-trigger/issues)
