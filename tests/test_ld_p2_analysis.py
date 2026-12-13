"""LD P2 experimental design, matched switches, and statistical summary invariants."""

from collections import defaultdict
from statistics import mean

import pytest

from benchmarks.analyze_ld_p2 import ABLATIONS, DIFFERENCES, PRIMARY, summarize
from benchmarks.run_ld_p0 import ROOT, config
from benchmarks.run_ld_p2 import CONDITIONS, SMOKE_CASES, plan


def test_p2_balanced_panel_and_matched_common_switches():
    traces = {k: {"path": k, "mean_mbps": 5, "rtt_ms": 40, "jitter_ms": 5} for k in ("N3", "N4")}
    jobs = list(plan(traces, 6, 261218))
    assert jobs == list(plan(traces, 6, 261218)) and len(jobs) == 144
    assert jobs != list(plan(traces, 6, 123))
    groups = defaultdict(list)
    for j in jobs:
        groups[j["group"]].append(j)
        cfg = config(j)
        expected_delay = 150 if j["case"] == "cliff150" else (200 if j["case"] == "cliff200" else 400)
        assert cfg.streaming.delay_ms == expected_delay
        assert cfg.streaming.joint_reference == (j["method"] in ("p2", "p1_defer", "p1"))
        assert cfg.streaming.compact_ld == (j["method"] != "native")
        assert cfg.streaming.selective_prefix_split == (j["method"] == "p2")
        assert cfg.streaming.defer_periodic_intra == (
            j["method"] in ("p2", "p1_defer", "stage5", "native")
        )
        assert (cfg.codec.backend == "native_ld") == (j["method"] == "native")
        assert j["bidirectional_outage"] == (j["case"] == "bidir1000")
    assert len(groups) == 6 * len(CONDITIONS)
    for trials in groups.values():
        methods = {j["method"] for j in trials}
        assert {"p2", "p1_defer", "stage5", "native"} <= methods
        assert len(methods) == len(trials)
        assert ("p1" in methods) == ("stage5_nodefer" in methods)
        for k in ("trace_path", "delay_ms", "video", "rtt_ms", "loss_pct", "outage_window"):
            assert all(j[k] == trials[0][k] for j in trials)


def test_p2_smoke_subset_covers_both_cliff_deadlines():
    smoke_conditions = tuple(c for c in CONDITIONS if c[0] in SMOKE_CASES)
    jobs = list(plan({}, 1, 261218, conditions=smoke_conditions))
    assert len(jobs) == 12
    assert {j["case"] for j in jobs} == {"cliff150", "cliff200"}
    assert {j["method"] for j in jobs} == {
        "p2",
        "p1_defer",
        "stage5",
        "native",
        "p1",
        "stage5_nodefer",
    }


def test_p2_summarize_computes_panel_and_cliff_pooled_holm_families():
    pairs = []
    for case in ("cliff150", "cliff200"):
        for left, right in PRIMARY + ABLATIONS:
            for val in (1.0, 1.0, 1.0, 1.0):
                pairs.append(
                    {
                        **dict.fromkeys(DIFFERENCES, 0.0),
                        "case": case,
                        "left": left,
                        "right": right,
                        "vmaf": val,
                    }
                )
    out = summarize(pairs)
    for family_case, family_pairs in (("panel", PRIMARY), ("cliff_pooled", PRIMARY)):
        rows = [r for r in out if r["case"] == family_case and (r["left"], r["right"]) in family_pairs]
        assert len(rows) == 3
        for r in rows:
            assert r["n"] == 8 and r["vmaf"] == mean([1.0] * 8)
            assert r["p_raw"] == 2 / 256 and r["p_holm"] == pytest.approx(6 / 256, abs=1e-6)
            assert r["ci_low"] == 1.0 and r["ci_high"] == 1.0
    abl = [r for r in out if r["case"] == "cliff_pooled" and (r["left"], r["right"]) in ABLATIONS]
    assert len(abl) == 3
    for r in abl:
        assert r["p_raw"] == 2 / 256 and r["p_holm"] == pytest.approx(6 / 256, abs=1e-6)


def test_p2_example_config_preserves_default_protocol():
    from adaptivetokstream.config import load_config

    base = load_config(ROOT / "configs/default.yaml")
    assert not base.streaming.selective_prefix_split
    assert not base.streaming.defer_periodic_intra
    p2 = load_config(ROOT / "configs/ld_p2.yaml")
    assert p2.streaming.joint_reference
    assert p2.streaming.compact_ld
    assert p2.streaming.selective_prefix_split
    assert p2.streaming.defer_periodic_intra
