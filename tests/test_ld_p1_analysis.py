"""LD P1 matched treatments, link changes and statistical unit."""

from collections import defaultdict
from statistics import mean

import pytest

from adaptivetokstream.network import BandwidthTrace
from benchmarks.analyze_ld_p1 import DIFFERENCES, PRIMARY, check_shaping, summarize
from benchmarks.run_ld_p0 import ROOT, config
from benchmarks.run_ld_p1 import CLIFF, CONDITIONS, plan


def test_p1_balanced_conditions_and_only_pht_uses_compact():
    traces = {
        k: {"path": k, "mean_mbps": 5, "rtt_ms": 40, "jitter_ms": 5} for k in ("N3", "N4", "N8")
    }
    jobs = list(plan(traces, 2, 261216))
    assert jobs == list(plan(traces, 2, 261216)) and len(jobs) == 72
    assert jobs != list(plan(traces, 2, 123))
    groups = defaultdict(list)
    for j in jobs:
        groups[j["group"]].append(j)
        cfg = config(j)
        assert cfg.streaming.delay_ms == (200 if j["case"] == "cliff200" else 400)
        assert cfg.streaming.joint_reference == (j["method"] in ("joint_ref", "p1"))
        assert cfg.streaming.compact_ld == (j["method"] in ("compact", "p1", "stage5"))
        assert (cfg.codec.backend == "native_ld") == (j["method"] == "native")
        assert j["bidirectional_outage"] == (j["case"] == "bidir1000")
    assert len(groups) == 2 * len(CONDITIONS)
    for trials in groups.values():
        treatments = {j["method"] for j in trials}
        assert {"p0", "p1", "stage5", "native"} <= treatments
        assert len(treatments) == len(trials)
        assert ("joint_ref" in treatments) == ("compact" in treatments)
        for k in ("trace_path", "delay_ms", "video", "rtt_ms", "loss_pct", "outage_window"):
            assert all(j[k] == trials[0][k] for j in trials)


def test_p1_bidir_must_be_observed_on_both_links_and_restored():
    job = {
        "case": "bidir1000",
        "loss_pct": 0,
        "outage_window": [4, 5],
        "bidirectional_outage": True,
    }
    changes = [
        {"elapsed_s": t, "loss_pct": loss, "reverse_loss_pct": loss}
        for t, loss in [(0, 0), (4.05, 100), (5.08, 0)]
    ]
    check_shaping(job, changes)
    with pytest.raises(AssertionError):
        check_shaping(job, changes[:-1])
    changes[1]["reverse_loss_pct"] = 0
    with pytest.raises(AssertionError):
        check_shaping(job, changes)
    check_shaping({**job, "bidirectional_outage": False}, changes)


def test_p1_cliff_trace_uses_right_endpoint_rates():
    tr = BandwidthTrace.from_swift(CLIFF, ROOT / "third_party/swift")
    for edge in (2, 5, 8):
        assert tr.rate_and_boundary(edge - 0.001)[0] == 24 * 125000
        assert tr.rate_and_boundary(edge + 0.001)[0] == 125000
        assert tr.rate_and_boundary(edge + 0.701)[0] == 24 * 125000


def test_p1_signs_and_holm_family_use_session_groups():
    values = [1, 1, 1, 1]
    pairs = [
        {**dict.fromkeys(DIFFERENCES, 0), "case": "loss3", "left": l, "right": r, "vmaf": v}
        for l, r in PRIMARY
        for v in values
    ]
    out = summarize(pairs)
    primary = [r for r in out if r["case"] == "panel"]
    assert len(primary) == 3
    for row in primary:
        assert row["n"] == len(values) and row["vmaf"] == mean(values)
        assert row["p_raw"] == 0.125 and row["p_holm"] == 0.375


def test_p1_shaping_audit_rejects_early_restoration_and_wrong_direction():
    job = {
        "case": "outage1000",
        "loss_pct": 0,
        "outage_window": [4, 5],
        "bidirectional_outage": False,
    }
    changes = [
        {"elapsed_s": t, "loss_pct": loss, "reverse_loss_pct": 0}
        for t, loss in [(0, 0), (4.04, 100), (4.14, 0)]
    ]
    with pytest.raises(AssertionError):
        check_shaping(job, changes)
    changes[-1]["elapsed_s"] = 5.01
    changes[1]["reverse_loss_pct"] = 1
    with pytest.raises(AssertionError):
        check_shaping(job, changes)


def test_p1_cliff_audit_checks_durations_as_well_as_rates():
    job = {"case": "cliff200", "loss_pct": 0, "outage_window": None, "bidirectional_outage": False}
    changes = [
        {"elapsed_s": t, "loss_pct": 0, "reverse_loss_pct": 0, "mbps": 1 if i % 2 else 24}
        for i, t in enumerate((0, 2.1, 2.72, 5.01, 5.73, 8.02, 8.75))
    ]
    check_shaping(job, changes)
    changes[2]["elapsed_s"] = 3.5
    with pytest.raises(AssertionError):
        check_shaping(job, changes)


def test_p1_example_config_does_not_change_default_protocol():
    from adaptivetokstream.config import load_config

    base = load_config(ROOT / "configs/default.yaml")
    assert not base.streaming.compact_ld and not base.streaming.joint_reference
    demo = load_config(ROOT / "configs/ld_p1.yaml")
    assert demo.streaming.compact_ld and demo.streaming.joint_reference
    assert demo.codec.checkpoint == (ROOT / "artifacts/weights/PHT-Tok").resolve()
