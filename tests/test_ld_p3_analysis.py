"""LD P3 balanced codec-by-transport plan and statistical family invariants."""

from collections import defaultdict

import pytest

from benchmarks.analyze_ld_p3 import ALL_CONTRASTS, DIFFERENCES, PRIMARY_UDP_CONTRASTS, summarize
from benchmarks.run_ld_p3 import CONDITIONS, METHOD_SPECS, SMOKE_CASES, config, plan


def test_p3_balanced_plan_and_matched_treatments():
    traces = {"N4": {"path": "N4"}}
    jobs = list(plan(traces, 6, 261220))
    assert jobs == list(plan(traces, 6, 261220)) and len(jobs) == 180
    assert jobs != list(plan(traces, 6, 123))
    groups = defaultdict(list)
    for j in jobs:
        groups[j["group"]].append(j)
        cfg = config(j)
        ms = METHOD_SPECS[j["method"]]
        assert cfg.network.transport == ms["transport"]
        assert cfg.network.udp_fec == ms["udp_fec"]
        assert cfg.streaming.defer_periodic_intra is True
        assert cfg.streaming.selective_prefix_split == ms["selective_prefix_split"]
    assert len(groups) == 6 * len(CONDITIONS)
    for trials in groups.values():
        assert {j["method"] for j in trials} == set(METHOD_SPECS)


def test_p3_smoke_subset_and_holm_families():
    smoke_conds = tuple(c for c in CONDITIONS if c[0] in SMOKE_CASES)
    jobs = list(plan({"N4": {"path": "N4"}}, 1, 261220, conditions=smoke_conds))
    assert len(jobs) == 24
    pairs = []
    for case in ("loss5_150", "loss10_200"):
        for left, right in ALL_CONTRASTS:
            for val in (2.0, 2.0, 2.0, 2.0):
                pairs.append({
                    **dict.fromkeys(DIFFERENCES, 0.0),
                    "case": case, "left": left, "right": right, "vmaf": val,
                })
    out = summarize(pairs)
    prim = [r for r in out if r["case"] == "loss_pooled" and (r["left"], r["right"]) in PRIMARY_UDP_CONTRASTS]
    assert len(prim) == 4
    for r in prim:
        assert r["n"] == 8 and r["p_raw"] == 2 / 256
        assert r["p_holm"] == pytest.approx(8 / 256, abs=1e-6)
