import io
import json

import numpy as np
import pytest

from fast_trigger import compute_sta_lta_batch, extract_picks, write_picks_jsonl

STARTTIME = 1_700_000_000.0
SAMPLING_RATE = 100.0
STA_LEN = 10
LTA_LEN = 100
THR_ON = 4.0
THR_OFF = 2.0
ONSETS = [500, 1200, 800, 1500]


def _synthetic_gather(onsets=ONSETS, n_samples=2000, amplitude=30.0, width=100):
    rng = np.random.default_rng(42)
    data = rng.standard_normal((len(onsets), n_samples))
    for row, onset in enumerate(onsets):
        data[row, onset : onset + width] += amplitude
    return data


def _extract(data, **overrides):
    kwargs = {
        "stations": [f"ST{i:02d}" for i in range(data.shape[0])],
        "starttime": STARTTIME,
        "sampling_rate": SAMPLING_RATE,
        "sta_len": STA_LEN,
        "lta_len": LTA_LEN,
        "thr_on": THR_ON,
        "thr_off": THR_OFF,
    }
    kwargs.update(overrides)
    return extract_picks(data, **kwargs)


def test_recovers_known_onset_on_each_trace():
    data = _synthetic_gather()
    picks = _extract(data)

    assert len(picks) == len(ONSETS)
    by_trace = {pick["trace_index"]: pick for pick in picks}
    for trace_index, onset in enumerate(ONSETS):
        pick = by_trace[trace_index]
        assert pick["station"] == f"ST{trace_index:02d}"
        expected = STARTTIME + onset / SAMPLING_RATE
        assert abs(pick["time"] - expected) <= 2 / SAMPLING_RATE


def test_picks_are_sorted_by_time():
    # Reverse the onset order so the trace order and the time order differ
    onsets = [1200, 1000, 800, 600]
    picks = _extract(_synthetic_gather(onsets=onsets))

    times = [pick["time"] for pick in picks]
    assert times == sorted(times)
    assert [pick["trace_index"] for pick in picks] == [3, 2, 1, 0]


def test_record_has_contract_keys_and_types():
    picks = _extract(_synthetic_gather())

    for pick in picks:
        assert set(pick) == {"station", "time", "phase", "snr", "end_time", "trace_index"}
        assert type(pick["station"]) is str
        assert type(pick["time"]) is float
        assert pick["phase"] in ("P", "S", "?")
        assert type(pick["snr"]) is float
        assert pick["snr"] > 0
        assert type(pick["end_time"]) is float
        assert pick["end_time"] >= pick["time"]
        assert type(pick["trace_index"]) is int
        assert pick["trace_index"] >= 0


def test_network_is_included_only_when_given():
    data = _synthetic_gather()
    without = _extract(data)
    with_network = _extract(data, network="XX")

    assert all("network" not in pick for pick in without)
    assert all(pick["network"] == "XX" for pick in with_network)
    assert [pick["time"] for pick in with_network] == [pick["time"] for pick in without]


def test_phase_is_passed_through():
    picks = _extract(_synthetic_gather(), phase="S")
    assert picks
    assert all(pick["phase"] == "S" for pick in picks)


def test_snr_is_max_of_sta_lta_inside_window():
    data = _synthetic_gather()
    cft = compute_sta_lta_batch(data, sta_len=STA_LEN, lta_len=LTA_LEN)
    picks = _extract(data)

    for pick in picks:
        on = round((pick["time"] - STARTTIME) * SAMPLING_RATE)
        off = round((pick["end_time"] - STARTTIME) * SAMPLING_RATE)
        window = cft[pick["trace_index"], on : off + 1]
        assert pick["snr"] == float(window.max())
        assert pick["snr"] > THR_ON


def test_samples_before_lta_len_never_open_a_pick():
    # The spike ends long before lta_len, so nothing after the warm-up should trigger
    data = _synthetic_gather(onsets=[20], width=10)
    assert _extract(data) == []


def test_no_traces_returns_empty_list():
    assert _extract(np.empty((0, 500)), stations=[]) == []


def test_no_trigger_returns_empty_list():
    rng = np.random.default_rng(1)
    data = rng.standard_normal((2, 1000)) * 0.01
    assert _extract(data, thr_on=1e6, thr_off=1e5) == []


@pytest.mark.parametrize("scale", [1e-6, 1e-11, 1e-12, 1e-15, 1e-30])
def test_picks_do_not_depend_on_amplitude_scale(scale):
    # STA/LTA is a ratio, so a gather in counts or in tiny units gives the same picks
    data = _synthetic_gather()
    reference = _extract(data)
    scaled = _extract(data * scale)

    assert len(reference) == len(ONSETS)
    assert [(pick["trace_index"], pick["time"], pick["end_time"]) for pick in scaled] == [
        (pick["trace_index"], pick["time"], pick["end_time"]) for pick in reference
    ]
    for scaled_pick, reference_pick in zip(scaled, reference, strict=True):
        assert scaled_pick["snr"] == pytest.approx(reference_pick["snr"], rel=1e-9)


def test_max_len_limits_window_length():
    data = _synthetic_gather(onsets=[500], width=300)
    picks = _extract(data, max_len=50)
    assert picks
    for pick in picks:
        assert round((pick["end_time"] - pick["time"]) * SAMPLING_RATE) <= 50


@pytest.mark.parametrize(
    ("data", "overrides", "error"),
    [
        (np.zeros(10), {"stations": ["A"]}, ValueError),
        (np.zeros((2, 10, 1)), {"stations": ["A", "B"]}, ValueError),
        (np.zeros((2, 500)), {"stations": ["A"]}, ValueError),
        (np.zeros((2, 500)), {"sampling_rate": 0.0}, ValueError),
        (np.zeros((2, 500)), {"sampling_rate": -100.0}, ValueError),
        (np.zeros((2, 500)), {"sampling_rate": float("nan")}, ValueError),
        (np.zeros((2, 500)), {"starttime": float("inf")}, ValueError),
        (np.zeros((2, 500)), {"thr_on": -1.0}, ValueError),
        (np.zeros((2, 500)), {"thr_on": float("nan")}, ValueError),
        (np.zeros((2, 500)), {"thr_on": 1.0, "thr_off": 2.0}, ValueError),
        (np.zeros((2, 500)), {"phase": "X"}, ValueError),
        (np.zeros((2, 500)), {"phase": "p"}, ValueError),
        (np.zeros((2, 500)), {"network": 7}, TypeError),
        (np.zeros((2, 500)), {"stations": ["A", 3]}, TypeError),
        (np.array([[0.0, np.nan], [0.0, 0.0]]), {}, ValueError),
        (np.array([[0.0, np.inf], [0.0, 0.0]]), {}, ValueError),
        (np.zeros((2, 500)), {"sta_len": 0}, ValueError),
        (np.zeros((2, 500)), {"sta_len": 100, "lta_len": 100}, ValueError),
        (np.zeros((2, 500)), {"lta_len": 600}, ValueError),
        (np.zeros((2, 500)), {"max_len": 0}, ValueError),
    ],
)
def test_rejects_invalid_input(data, overrides, error):
    with pytest.raises(error):
        _extract(data, **overrides)


def test_write_picks_jsonl_to_path_round_trips(tmp_path):
    picks = _extract(_synthetic_gather(), network="XX")
    dest = tmp_path / "picks.jsonl"

    count = write_picks_jsonl(picks, dest)

    assert count == len(picks)
    lines = dest.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(picks)
    assert [json.loads(line) for line in lines] == picks


def test_write_picks_jsonl_to_string_path(tmp_path):
    picks = _extract(_synthetic_gather())
    dest = str(tmp_path / "picks.jsonl")

    assert write_picks_jsonl(picks, dest) == len(picks)
    with open(dest, encoding="utf-8") as handle:
        assert [json.loads(line) for line in handle] == picks


def test_write_picks_jsonl_to_file_object_round_trips():
    picks = _extract(_synthetic_gather())
    buffer = io.StringIO()

    count = write_picks_jsonl(picks, buffer)

    assert count == len(picks)
    assert not buffer.closed
    lines = buffer.getvalue().splitlines()
    assert [json.loads(line) for line in lines] == picks


def test_write_picks_jsonl_empty_writes_nothing(tmp_path):
    dest = tmp_path / "empty.jsonl"
    assert write_picks_jsonl([], dest) == 0
    assert dest.read_text(encoding="utf-8") == ""


def test_write_picks_jsonl_rejects_non_finite_values(tmp_path):
    bad = {"station": "A", "time": 1.0, "phase": "P", "snr": float("nan"), "trace_index": 0}
    with pytest.raises(ValueError):
        write_picks_jsonl([bad], tmp_path / "bad.jsonl")
