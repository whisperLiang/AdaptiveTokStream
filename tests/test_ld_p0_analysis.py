"""The blocked design and inference are independent of CUDA and netem."""

import itertools
import json
from collections import defaultdict

import pytest

from adaptivetokstream.backends.registry import BackendConfig, capabilities
from adaptivetokstream.estimator import StagePriorEstimator
from benchmarks import analyze_ld_p0
from benchmarks.analyze_ld_p0 import exact_p, interval, matched, replay_budget
from benchmarks.run_ld_p0 import METHODS, competition_evidence, plan


def test_blocked_ld_design_has_all_conditions_and_a_randomized_order():
    traces = {
        f"N{k}": {"path": str(k), "rtt_ms": 50, "jitter_ms": 10, "mean_mbps": 10}
        for k in (2, 3, 4, 5, 6, 8)
    }
    jobs = list(plan(traces, 2, 6, 261212))
    assert len(jobs) == 210
    assert jobs == list(plan(traces, 2, 6, 261212))
    blocks = defaultdict(list)
    for job in jobs:
        blocks[job["group"]].append(job)
        if job["case"] == "competition":
            assert job["competing_iperf3"]["bitrate_mbps"] == 4.5
        else:
            assert (job["trace"], job["rtt_ms"], job["video"]) == ("N4", 35, "ReadySteadyGo")
            assert job["competing_iperf3"] is None
    assert len(blocks) == 42
    for group in blocks.values():
        assert {row["method"] for row in group} == set(METHODS)
        assert len({tuple(str(v) for k, v in row.items() if k != "method") for row in group}) == 1
    assert len({group[0]["method"] for group in blocks.values()}) == len(METHODS)


def test_competition_requires_sender_evidence_when_client_summary_is_missing(tmp_path):
    path = tmp_path / "net_ledger.iperf3.json"
    ledger = {"competing_iperf3_bytes": 0}
    intervals = [
        {"sum": {"sender": False, "bytes": 9}},
        {"sum": {"sender": True, "bytes": 10, "omitted": True}},
    ]
    path.write_text(json.dumps({"intervals": intervals, "end": {}}))
    with pytest.raises(ValueError, match="No evidence"):
        competition_evidence(tmp_path, ledger)
    intervals.extend({"sum": {"sender": True, "bytes": n}} for n in (101360, 131072))
    path.write_text(json.dumps({"intervals": intervals, "end": {}}))
    assert competition_evidence(tmp_path, ledger) == (232432, "missing sum_sent", "intervals")
    assert competition_evidence(tmp_path, {"competing_iperf3_bytes": 300000}) == (
        300000,
        "completed",
        "sum_sent",
    )


@pytest.mark.parametrize(
    "deltas", [[3, -2, 5, 0], [-1.2] * 6, [0, 0], [0.1, -0.3, 0.2, 0.001, 0.04]]
)
def test_exact_label_swaps_include_ties_and_match_brute_force(deltas):
    units = [round(d * 1000) for d in deltas]
    hits = [
        abs(sum(s * d for s, d in zip(signs, units, strict=True))) >= abs(sum(units))
        for signs in itertools.product([-1, 1], repeat=len(units))
    ]
    assert exact_p(deltas) == sum(hits) / len(hits)


def test_vmaf_decomposition_uses_all_frames_including_mutual_freezes():
    common = {
        "case": "loss3",
        "video": "sample",
        "trace": "N4",
        "rep": 1,
        "group": "g",
        "forward_application_bytes": 300,
        "reverse_application_bytes": 30,
    }
    rows = {
        "a": {
            **common,
            "mean_vmaf": 30,
            "on_time_frames": 150,
            "missed_per_frame": [False, False, True, True] * 75,
            "vmaf_per_frame": [40, 60, 10, 10] * 75,
        },
        "b": {
            **common,
            "mean_vmaf": 29,
            "on_time_frames": 150,
            "missed_per_frame": [False, True, False, True] * 75,
            "vmaf_per_frame": [44, 20, 50, 2] * 75,
        },
    }
    result = matched(rows, "a", "b")
    assert result["vmaf"] == sum(v for k, v in result.items() if k.endswith("_contribution"))
    assert result["neither_contribution"] == 2
    assert result["dmr_pp"] == 0


def test_crossed_interval_averages_repeats_before_resampling():
    data = [
        {"case": "competition", "video": v, "trace": t, "delta": d}
        for v, t, d in itertools.product("ab", "xy", (-2, 4))
    ]
    assert interval(data, "delta") == [1.0, 1.0]


def test_replay_preserves_sustained_rate_and_verifies_decisions(monkeypatch):
    from dataclasses import replace

    caps = replace(capabilities(BackendConfig("pht_ld", layers=8)), qp_candidates=(16, 32, 48, 63))
    rows = [
        {
            "intra": False,
            "qp": qp,
            "reference_stage": ref,
            "stage": ref,
            "wire_bytes_per_frame": size * qp / 16,
            "vmaf": qp + ref,
            "decode_ms": 10,
        }
        for qp in caps.qp_candidates
        for ref, size in [(1, 10), (2, 12), (5, 20)]
    ]
    estimator = StagePriorEstimator(rows, rows)
    monkeypatch.setattr(analyze_ld_p0, "ld_calibration", lambda: (estimator, caps))
    event = {
        "qp": 16,
        "reference_stage": 1,
        "complexity_scale": 1,
        "budget_bytes": 0,
        "effective_bytes_s": 450,
        "allocation_s": 1 / 30,
        "sustained_budget_bytes": 15,
    }
    second = {
        **event,
        "effective_bytes_s": 1500,
        "sustained_budget_bytes": 50,
        "reference_stage": 5,
    }
    assert replay_budget([event, second]) == {
        "qp_changes_without_subtraction": 1,
        "ref_changes_without_subtraction": 1,
        "low_to_ref5_without_subtraction": 0,
        "qp_changes_with_stage5_same_state": 0,
        "budget0_ref5": 1,
    }
    with pytest.raises(AssertionError):
        replay_budget([{**event, "reference_stage": 5}])
