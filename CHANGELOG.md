# Changelog

All notable changes to this project are documented in this file.

The format is based on Keep a Changelog, and this project follows Semantic Versioning.

## [Unreleased]

## [0.2.0] - 2027-01-02

### Added
- `trigger_onsets` finds trigger windows in a characteristic function (strict thresholds, modelled on ObsPy `trigger_onset`, with `max_len` and `skip`). The scan runs in the C++ core and is bound via nanobind.
- `extract_picks` runs STA/LTA on a 2D gather and returns pick records (station, time, end_time, phase, snr, trace_index, and network when given), sorted by time.
- `write_picks_jsonl` writes pick records as JSON Lines to a path or an open text file and returns the record count.

### Changed
- fast-trigger is on PyPI, with one wheel per system that fits Python 3.12 and later.
- STA/LTA on many traces takes about half the time. Results go straight into a NumPy array instead of memory that was first filled with zeros.
- CI also runs on macOS and Windows.
- `compute_sta_lta_batch` no longer allocates memory inside its parallel loop. Running out of memory there would have ended the Python process instead of raising `MemoryError`.

### Removed
- The `benchmark` extra, which had no benchmarks behind it, and the old planning notes in `ROADMAP.md`.

### Documentation
- `LICENSE` is now the exact Apache-2.0 text, so that GitHub and other tools recognize it.
- The README compares the speed with ObsPy. `benchmarks/compare_obspy.py` repeats the measurement.
- The README no longer says the package is on PyPI, and shows how to install it from GitHub.
- Lists the related tools and how picks feed Breccia.

## [0.1.0] - 2026-02-15

### Added
- Initial release of `fast-trigger`.
- C++ STA/LTA core implementation with Python bindings via nanobind.
- Batch processing support for 2D seismic traces.
- CMake/scikit-build-core packaging baseline and initial tests.
- Property-based robustness tests with Hypothesis for 1D and 2D STA/LTA APIs.
- Sanitizer build option and Linux sanitizer workflow scaffolding.
- C++ regression tests for near-zero behavior, minimum valid windows, and overflow guards.
- Packaging improvements for stable ABI builds and source distribution inclusion rules.

### Changed
- Hardened core batch implementation against overflow and unsafe alignment assumptions.
- Added defensive argument validation in nanobind entry points while keeping API compatibility.
- Improved test discovery configuration to avoid collecting build/dependency trees.
