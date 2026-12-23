"""Reconstruct sender commitment times and verify event and frame denominators."""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..config import BASE_BPS, DEADLINE, DROP_TO_MBPS, DROPS, FPS, METHODS, PROTECTED, PULSE
from ..experiment.design import nominal_slots
from ..experiment.qualification import summarize as service_summary
from ..records import (
    EVENT_TABLE,
    FRAME_TABLE,
    THROUGHPUT_TABLE,
    digest,
    hashes,
    read,
    require,
    table,
    write,
)
from . import events, frames, ledger, opportunity, sessions


def crossing(raw, x, start):
    """Check the frozen byte condition via the first committed packet over budget."""
    total = 0
    for p in raw["packets"]:
        if p[1] != x["fid"]:
            continue
        total += p[3]
        if total > x["B_path_B"]:
            require(total - p[3] == x["largest_whole_prefix_B"], "prefix accounting")
            crossing_ms = (p[4] - start) / 1e6
            limit = min(crossing_ms, x["step_to_u_ms"])
            for k in opportunity.CUTS:
                when = x[k + "_ms"]
                require(
                    (when is not None and when < limit) == x[k + "_can_shrink"],
                    "byte bound vs first excess packet",
                )
            return {
                "excess_packet_send_ms": crossing_ms,
                "cutoff_limit_ms": limit,
                "ack_margin_ms": limit - x["ack_ms"] if x["ack_ms"] is not None else None,
            }
    raise ValueError("no excess packet for M")


def inspect_session(row, p, job, raw, rr):
    """Calculate true pre-drop sender load, event marks and original-slot sensitivity."""
    t0, start, _ = [time for time, _ in raw["link"]["effective"]]
    sent = sum(pkg[3] for pkg in raw["packets"] if start - PULSE <= pkg[4] < start)
    ids = set(nominal_slots(job["steps"]))
    late = window_late = delayed = delayed_in_window = 0
    for f in raw["frames"]:
        slot = t0 + round(f["fid"] * 1e9 / FPS)
        win = f["fid"] in ids
        if f["c"] - slot > 1e9 / FPS:
            delayed += 1
            delayed_in_window += win
        if f["kind"] == "skip" or not f["current"] or f["R"] > slot + DEADLINE:
            late += 1
            window_late += win
    row.update(
        event=int(row["M"] > 0),
        event_any_late=int(row["M_late"] > 0),
        event_exposed=int(row["feasible_exposed"] > 0),
        pacing_M=sum(int(r["gate_M"]) for r in p),
        observed_M=sum(int(r["observed_d_M"]) for r in p),
        pre_send_Mbps=sent * 8e3 / PULSE,
        delayed_callbacks=delayed,
        delayed_in_window=delayed_in_window,
        scheduled_misses=late,
        scheduled_window_misses=window_late,
    )
    require(
        sum(r["eligible"] and r["exposed"] for r in p) == row["feasible_exposed"],
        "exposure count",
    )
    cases = []
    if row["M"]:
        cases = opportunity.inspect(raw, rr, row["reserve_ns"], ids)
        require(len(cases) == row["M"], "lost case")
        by_id = {r["fid"]: r for r in p if r["mismatch"]}
        for x in cases:
            x.update(crossing(raw, x, start))
            other = by_id[x["fid"]]
            require(
                other["size_B"] == x["S_B"]
                and other["path_B"] == x["B_path_B"]
                and other["hold_B"] == x["B_hold_B"]
                and other["ready"] == x["ready"],
                "disagreeing byte ledger",
            )
            for k in opportunity.CUTS:
                if x[k + "_ms"] is not None:
                    require(
                        (x[k + "_before_u"] and x[k + "_unsent_B"] >= x["trim_B"])
                        == x[k + "_can_shrink"],
                        "committed vs unsent",
                    )
        require(sum(x["window"] for x in cases) <= row["window_slots"], "overlap")
    return cases


def clock_audit(records):
    for d in DROPS:
        for m in METHODS:
            group = [r for r in records if r["drop_pct"] == d and r["method"] == m]
            agg = {
                k: sum(r[k] for r in group)
                for k in (
                    "slots",
                    "window_slots",
                    "window_misses",
                    "slot_misses",
                    "delayed_callbacks",
                    "delayed_in_window",
                    "scheduled_misses",
                    "scheduled_window_misses",
                )
            }
            rate = DROP_TO_MBPS[d]
            yield {
                "drop_pct": d,
                "method": m,
                **agg,
                "post_capacity_Mbps": rate,
                "pre_send_leq_capacity": sum(r["pre_send_Mbps"] <= rate for r in group),
                "window_delta_pp": 100
                * (agg["scheduled_window_misses"] - agg["window_misses"])
                / agg["window_slots"],
                "all_delta_pp": 100 * (agg["scheduled_misses"] - agg["slot_misses"]) / agg["slots"],
            }


def main(root):
    require(
        root.name not in PROTECTED,
        "separate result directory required",
    )
    cfg, plan = sessions.configuration(root)
    records, offsets, zero, cases = [], [], [], []
    stats = {}
    groups = defaultdict(list)
    for i, job in enumerate(cfg["jobs"]):
        for m in job["order"]:
            row, c, p, phase, raw, rr = sessions.verify_session(root, job, m, cfg, plan)
            key = job["video"], job["drop"], job["seed"], m
            require(key not in stats, "duplicate")
            cases.extend(inspect_session(row, p, job, raw, rr))
            records.append(row)
            groups[job["drop"], m].extend(p)
            stats[key] = c
            offsets.append(phase)
            if job["drop"] == 0:
                require(c["M"] == c["exposed"] == 0, "sham event")
                zero.append({"method": m, "seed": job["seed"], **service_summary(raw)})
        if (i + 1) % 20 == 0:
            print("independent audit", i + 1, "/120 complete blocks", flush=True)
    draws = frames.paired_draws()
    points, paired = frames.summarize(stats, draws)
    timing, sensitivity = sessions.service_tables(records, groups)
    mismatches = [r for group in groups.values() for r in group if r["mismatch"]]
    event_rows, clips, bounds = events.summarize(records, points, cases, draws)
    tables = {
        "session_index.csv": records,
        EVENT_TABLE: event_rows,
        "event_by_video.csv": clips,
        "adjustability.csv": bounds,
        FRAME_TABLE: points,
        "paired_metrics.csv": paired,
        "timing.csv": timing,
        "sensitivity.csv": sensitivity,
        "capture-sensitivity.csv": list(clock_audit(records)),
        "zero_sessions.csv": zero,
    }
    if mismatches:
        tables["mismatch_cases.csv"] = mismatches
        tables["feedback_cases.csv"] = cases
    for path, rows in tables.items():
        for row in rows:
            d = row["drop_pct"] if "drop_pct" in row else row.get("drop", 0)
            row["initial_mbps"] = BASE_BPS // 1_000_000
            row["after_mbps"] = DROP_TO_MBPS[d]
        table(root / path, rows)
    # Carry (b) forward byte-for-byte. No encoder-throughput jobs belong in this trial.
    parent = root.parent / "step1"
    b = parent / THROUGHPUT_TABLE
    require(
        digest(b)
        == read(parent / "verified.json")["tables"][
            str(Path("artifacts/sumi_motivation/step1") / THROUGHPUT_TABLE)
        ],
        "old panel b changed",
    )
    if (root / THROUGHPUT_TABLE).exists():
        require(digest(root / THROUGHPUT_TABLE) == digest(b), "panel b changed")
    else:
        (root / THROUGHPUT_TABLE).write_bytes(b.read_bytes())
    q = np.concatenate(offsets)
    checklist = {
        "inputs": digest(root / "inputs.json"),
        "plan": plan,
        "paired_blocks": len(stats) // len(METHODS),
        "sessions": len(records),
        "total_slots": sum(r["slots"] for r in records),
        "total_P": sum(r["N"] for r in records),
        "total_M": sum(r["M"] for r in records),
        "total_events_with_M": sum(r["event"] for r in records),
        "total_eligible_exposed": sum(r["feasible_exposed"] for r in records),
        "total_with_unsent_at_ack": sum(r["ack_unsent_B_count"] for r in event_rows),
        "total_sufficient_at_ack": sum(r["ack_can_shrink_count"] for r in event_rows),
        "total_sufficient_at_step": sum(r["step_can_shrink_count"] for r in event_rows),
        "packets": sum(r["packets"] for r in records),
        "failures": sum(r["failures"] for r in records),
        "attempts": sum(r["attempts"] for r in records),
        "max_step_lag_ms": max(r["max_step_lag_ns"] for r in records) / 1e6,
        "capture_lag_p99_ms": float(np.percentile(q, 99)) / 1e6,
        "capture_lag_max_ms": float(q.max()) / 1e6,
        "capture_lag_over_period": int((q > 1e9 / 30).sum()),
        "min_capture_fps": min(r["capture_fps"] for r in records),
        "max_capture_fps": max(r["capture_fps"] for r in records),
        "actual_vs_nominal_windows": sum(r["changed_window"] for r in records),
        "peak_fifo_B": max(r["peak_fifo_B"] for r in records),
        "total_overflows": sum(r["overflow"] for r in records),
        "busy_switches": sum(r["steps_with_queue"] for r in records),
        "max_rx_extra_ms": max(r["rx_lag_max_ns"] for r in records) / 1e6,
        "max_rx_p95_ms": max(r["rx_lag_p95_ns"] for r in records) / 1e6,
        "step1_b": str(b),
        "tables": hashes(root / f for f in [*tables, THROUGHPUT_TABLE]),
        "analysis": hashes(
            [
                Path(__file__),
                Path(events.__file__),
                Path(opportunity.__file__),
                Path(frames.__file__),
                Path(ledger.__file__),
                Path(sessions.__file__),
            ]
        ),
    }
    if (root / "verified.json").exists():
        require(
            checklist["tables"] == read(root / "verified.json")["tables"],
            "derived tables changed on repeat",
        )
    write(root / "verified.json", checklist)
    print(
        "audited",
        checklist["sessions"],
        "sessions",
        checklist["total_P"],
        "P frames",
        len(mismatches),
        "M",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
