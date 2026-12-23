"""Event and exposure denominators, byte bounds and paired session bootstrap."""

from itertools import product

import numpy as np

from ..config import DROPS, METHODS, REPEATS, VIDEOS
from ..records import require
from .opportunity import CUTS


def event_counts(rows):
    """An event with both late and on-time mismatch frames belongs to the late bin."""
    n = len(rows)
    require(n > 0, "no sessions")
    seen = sum(r["feasible_exposed"] > 0 for r in rows)
    hit = sum(r["M"] > 0 for r in rows)
    late = sum(r["M_late"] > 0 for r in rows)
    eligible = sum(r["feasible_exposed"] for r in rows)
    mismatch = sum(r["M"] for r in rows)
    for r in rows:
        require(
            0 <= r["M_late"] <= r["M"] <= r["feasible_exposed"],
            "invalid session mismatch count",
        )
    return {
        "sessions": n,
        "events": hit,
        "events_all_ready": hit - late,
        "events_any_late": late,
        "total_pct": 100 * hit / n,
        "ready_pct": 100 * (hit - late) / n,
        "late_pct": 100 * late / n,
        "sessions_exposed": seen,
        "sessions_without_exposure": n - seen,
        "multiple_M_events": sum(r["M"] >= 2 for r in rows),
        "feasible_exposed": eligible,
        "M": mismatch,
        "exposure_pct": 100 * mismatch / eligible if eligible else None,
    }


def paired_bounds(group, draws):
    # Same (video, seed) sampling indices as the earlier frame-level analysis.
    values = np.array(
        [[[int(r["M"] > 0), r["M"], r["feasible_exposed"]] for r in video] for video in group]
    )
    sample = sum(a[i].sum(axis=1) for a, i in zip(values, draws, strict=True))
    denom = len(VIDEOS) * REPEATS
    lo, hi = np.percentile(100 * sample[:, 0] / denom, [2.5, 97.5])
    valid = sample[:, 2] > 0
    low = high = None
    if valid.any():
        low, high = np.percentile(100 * sample[valid, 1] / sample[valid, 2], [2.5, 97.5])
    return {
        "lo95_pct": float(lo),
        "hi95_pct": float(hi),
        "exposure_lo95_pct": low,
        "exposure_hi95_pct": high,
        "exposure_valid_draws": int(valid.sum()),
    }


def quartiles(cases, column):
    vals = [r[column] for r in cases if r[column] is not None]
    qs = np.percentile(vals, [25, 50, 75]) if vals else (None, None, None)
    return {column + "_" + name: val for name, val in zip(("q1", "median", "q3"), qs, strict=True)}


def opportunities(cases):
    out = {"frames": len(cases), "in_window": sum(r["window"] for r in cases)}
    for column in (
        "rho_pct",
        "trim_B",
        "S_B",
        "largest_whole_prefix_B",
        "last_send_ms",
        "step_to_u_ms",
        "cutoff_limit_ms",
        "ack_margin_ms",
    ):
        out.update(quartiles(cases, column))
    for key in CUTS:
        seen = [r for r in cases if r[key + "_ms"] is not None]
        out[key + "_observed"] = len(seen)
        for measure in ("ms", "unsent_B", "not_entered_B"):
            out.update(quartiles(seen, key + "_" + measure))
        for measure in (
            "unsent_B",
            "not_entered_B",
            "before_u",
            "can_shrink",
            "prefix_fits",
        ):
            field = key + "_" + measure
            out[field + "_count"] = sum(r[field] > 0 for r in seen)
        if seen:
            require(
                out[key + "_prefix_fits_count"]
                <= out[key + "_can_shrink_count"]
                <= out[key + "_unsent_B_count"],
                "invalid adjustable subset",
            )
    return out


def summarize(records, points, cases, draws):
    index = {(r["video"], r["drop_pct"], r["seed"], r["method"]): r for r in records}
    require(
        len(index) == len(records) == len(VIDEOS) * REPEATS * len(DROPS) * len(METHODS),
        "missing paired session",
    )
    frames = {(r["drop_pct"], r["method"]): r for r in points}
    main, video, adjust = [], [], []
    for d, m in product(DROPS, METHODS):
        groups = [[index[v, d, i, m] for i in range(REPEATS)] for v in VIDEOS]
        all_rows = [r for clip in groups for r in clip]
        sample = [r for r in cases if r["method"] == m and r["drop_pct"] == d]
        meta = {"method": m, "drop_pct": d}
        for name, clip in zip(VIDEOS, groups, strict=True):
            video.append(meta | {"video": name} | event_counts(clip))
        f = frames[d, m]
        row = (
            meta | {"version": f["version"]} | event_counts(all_rows) | paired_bounds(groups, draws)
        )
        require(
            len(sample) == row["M"] == f["M"] and row["feasible_exposed"] == f["feasible_exposed"],
            "frame vs event totals",
        )
        require(sum(r["ready"] for r in sample) == f["M_ready"], "on-time count")
        require(
            row["exposure_pct"] == (f["conditional_M_pct"] if row["feasible_exposed"] else None),
            "conditional share",
        )
        require(d or not (row["events"] or row["sessions_exposed"]), "sham exposure")
        for key in (
            "N",
            "M_ready",
            "M_late",
            "window_misses",
            "window_slots",
            "window_timeout_pct",
            "window_skip_pct",
            "window_late_only_pct",
            "skips",
            "slots",
            "skip_pct",
            "all_timeout_pct",
        ):
            row[key] = f[key]
        row["budget_mismatch_pct"] = f["total_pct"]
        row["common_reserve_events"] = sum(r["common_M"] > 0 for r in all_rows)
        row["pacing_events"] = sum(r["pacing_M"] > 0 for r in all_rows)
        row["actual_decode_events"] = sum(r["observed_M"] > 0 for r in all_rows)
        row["pre_send_median_Mbps"] = float(np.median([r["pre_send_Mbps"] for r in all_rows]))
        row["pre_encode_median_Mbps"] = float(np.median([r["pre_wire_Mbps"] for r in all_rows]))
        row["step_window_overlap_M"] = sum(r["window"] for r in sample)
        opportunity = opportunities(sample)
        for key in (
            "rho_pct_median",
            "rho_pct_q1",
            "rho_pct_q3",
            "step_can_shrink_count",
            "ack_unsent_B_count",
            "ack_can_shrink_count",
            "update_can_shrink_count",
            "decrease_can_shrink_count",
        ):
            row[key] = opportunity[key]
        main.append(row)
        adjust.append(meta | opportunity)
    return main, video, adjust
