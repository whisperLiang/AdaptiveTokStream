"""Paired source-slot metrics. Skips count as missed slots, and never as P frames."""

from collections import Counter
from itertools import product

import numpy as np

from ..config import DROPS, FPS, METHODS, PULSE, REPEATS, VIDEOS
from ..experiment.design import nominal_slots
from ..records import require
from ..transport.network import decision
from ..transport.replay import counts

VERSION = {
    "WebRTC": "MAE 285bc20 mode 2, GCC port, x264 core 163",
    "MAE": "MAE 285bc20 mode 4, GCC port, x264 core 163",
    "GRACE": "Grace 14f1721, 11 models compiled, shared H100, primed grids, single reconstruction, UDP rANS port",
}

METRICS = {
    "mismatch": ("M", "N"),
    "window_timeout": ("window_misses", "window_slots"),
    "skip": ("skips", "slots"),
    "window_skip": ("window_skips", "window_slots"),
    "window_late_only": ("window_late", "window_slots"),
    "all_timeout": ("slot_misses", "slots"),
    "p_late": ("p_late_count", "N"),
    "actual_window_timeout": ("actual_misses", "actual_slots"),
    "before_timeout": ("before_misses", "window_slots"),
    "after_timeout": ("after_misses", "window_slots"),
}


def window_counts(rr, ids):
    sample = [rr[i] for i in ids]
    skipped = sum(f["kind"] == "skip" for f in sample)
    late = sum(f["kind"] != "skip" and not f["A"] for f in sample)
    missed = sum(not f["A"] for f in sample)
    require(skipped + late == missed, "skips cannot be marked ready")
    return len(ids), missed, skipped, late


def session_counts(raw, rr, job):
    frames = raw["frames"]
    actual = raw["link"]["effective"]
    t, u = actual[1][0], actual[2][0]
    ids = nominal_slots(job["steps"])
    win, miss, skip, late = window_counts(rr, ids)
    actual_ids = [f["fid"] for f in frames if t <= f["c"] < u]
    n, fail, omit, _ = window_counts(rr, actual_ids)
    out = counts(rr)
    p = [f for f in rr if f["kind"] == "P"]
    reasons = Counter(f["reason"] for f in frames if f["kind"] == "skip")
    if raw["method"] == "GRACE":
        for f in frames[1:]:
            code = decision(f["newer"], f["decision_ns"] - f["c"], f["pacer_B"], f["target_bps"])
            require(
                code == f["reason"] and bool(code) == (f["kind"] == "skip"),
                "skip classification",
            )
    feasible = [f for f in p if f["hold_B"] >= frames[f["fid"]]["S"]]
    before = [f for f in frames if f["kind"] == "P" and f["e"] < t]
    pre = [f for f in before if t - PULSE <= f["e"]]
    out.update(
        window_slots=win,
        window_misses=miss,
        window_skips=skip,
        window_late=late,
        actual_slots=n,
        actual_misses=fail,
        actual_skips=omit,
        changed_window=int(ids != actual_ids),
        before_misses=window_counts(rr, nominal_slots(job["steps"], -PULSE))[1],
        after_misses=window_counts(rr, nominal_slots(job["steps"], PULSE))[1],
        p_late_count=sum(not f["A"] for f in p),
        i_late_count=sum(f["kind"] == "I" and not f["A"] for f in rr),
        feasible=len(feasible),
        feasible_exposed=sum(r["exposed"] for r in feasible),
        newer=reasons["newer_capture"],
        age_limit=reasons["age_limit"],
        pacer_backlog=reasons["pacer_backlog"],
        outage_backlog=reasons["outage_backlog"],
        motion_recomputed=sum(f.get("motion_recomputed", 0) for f in frames),
        pre_leq_capacity=int(before[-1]["target_bps"] <= actual[1][1]) if before else 0,
        below_sustained_wire=int(sum(f["S"] for f in pre) * 16 <= actual[1][1]),
        has_pre_target=int(bool(before)),
    )
    require(
        out["skips"] + out["i_late_count"] + out["p_late_count"] == out["slot_misses"],
        "miss partition",
    )
    require(
        sum(out[k] for k in ("newer", "age_limit", "pacer_backlog", "outage_backlog"))
        == out["skips"],
        "unknown skip",
    )
    require(
        out["N"] + out["skips"] + out["intra"] == len(rr) and out["intra"] == 1,
        "unexpected coding outcomes",
    )
    require(out["M"] <= out["feasible_exposed"], "inconsistent exposure")
    meta = {
        "scheduled_ms": job["steps"][0][0] / 1e6,
        "actual_ms": (t - actual[0][0]) / 1e6,
        "pulse_duration_ms": (u - t) / 1e6,
        "first": ids[0],
        "last": ids[-1],
        "pre_target_Mbps": before[-1]["target_bps"] / 1e6 if before else None,
        "pre_wire_Mbps": sum(f["S"] for f in pre) * 16 / 1e6,
        "pre_backlog_B": raw["link"]["events"][0][2],
        "capture_fps": (len(frames) - 1) * 1e9 / (frames[-1]["c"] - frames[0]["c"]),
    }
    return out, meta


def paired_draws():
    """Share the same video-stratified draws across all frame and event metrics."""
    return np.random.default_rng(724).integers(REPEATS, size=(len(VIDEOS), 10000, REPEATS))


def summarize(stats, draws):
    require(
        len(stats) == len(VIDEOS) * len(METHODS) * REPEATS * len(DROPS),
        "need every paired job",
    )
    base = {}
    points, metrics = [], []
    for d, m in product(DROPS, METHODS):
        selected = [[stats[v, d, j, m] for j in range(REPEATS)] for v in VIDEOS]
        totals = {col: sum(r[col] for clip in selected for r in clip) for col in selected[0][0]}
        require(
            totals["slots"] == 9000 and totals["window_slots"] == 450,
            "wrong sample size",
        )
        result = dict(method=m, version=VERSION[m], drop_pct=d, sessions=len(VIDEOS) * REPEATS)
        for name, (num, den) in METRICS.items():
            array = np.array([[[r[num], r[den]] for r in group] for group in selected])
            sample = sum(clip[idx].sum(axis=1) for clip, idx in zip(array, draws, strict=True))
            require(np.all(sample[:, 1] > 0), "empty denominator")
            observed = 100 * totals[num] / totals[den]
            dist = 100 * sample[:, 0] / sample[:, 1]
            lo, hi = map(float, np.percentile(dist, [2.5, 97.5]))
            if d == 0:
                base[m, name] = observed, dist
            baseline, b_dist = base[m, name]
            dl, dh = map(float, np.percentile(dist - b_dist, [2.5, 97.5]))
            metrics.append(
                {
                    "method": m,
                    "drop_pct": d,
                    "metric": name,
                    "numerator": totals[num],
                    "denominator": totals[den],
                    "pct": observed,
                    "lo95_pct": lo,
                    "hi95_pct": hi,
                    "delta_vs_zero_pp": observed - baseline,
                    "delta_lo95_pp": dl,
                    "delta_hi95_pp": dh,
                }
            )
            if name == "mismatch":
                # Keep frame counts and their intervals in the published column order.
                result.update({k: totals[k] for k in counts([])})
                n = totals["N"]
                result.update(
                    ready_pct=100 * totals["M_ready"] / n,
                    late_pct=100 * totals["M_late"] / n,
                    total_pct=observed,
                    lo95_pct=lo,
                    hi95_pct=hi,
                    conditional_ready_pct=100 * totals["M_ready"] / totals["M"]
                    if totals["M"]
                    else "",
                    common_pct=100 * totals["common_M"] / n,
                    all_slot_misses_pct=100 * totals["slot_misses"] / totals["slots"],
                )
                result.update(totals)
            else:
                result[name + "_pct"] = observed
                result[name + "_lo95_pct"] = lo
                result[name + "_hi95_pct"] = hi
        result["encoded_per_s"] = FPS * (result["slots"] - result["skips"]) / result["slots"]
        result["ready_per_s"] = FPS * (result["slots"] - result["slot_misses"]) / result["slots"]
        result["conditional_M_pct"] = (
            100 * result["M"] / result["feasible_exposed"] if result["feasible_exposed"] else ""
        )
        require(result["M_ready"] + result["M_late"] == result["M"], "stack")
        points.append(result)
    return points, metrics
