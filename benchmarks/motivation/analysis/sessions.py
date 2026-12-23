"""Verify logs, reconstruct budgets independently, and report denominators for Fig. 2(a)."""

import itertools

import numpy as np

from ..config import DEADLINE, DROPS, FPS, FRAME_COUNT, METHODS
from ..experiment.calibration import audit_calibration, reserves
from ..experiment.design import blocks, check_path, nominal_slots
from ..records import digest, dump, hashes, job_folder, load, read, require, success
from ..runtime import frozen
from ..transport.network import PROP
from ..transport.replay import cross_check, replay
from . import ledger
from .frames import session_counts


def configuration(root):
    folder = root / "rtc"
    pre = frozen(folder / "protocol.json", root)
    cfg = frozen(folder / "manifest.json", root)
    require(
        all(cfg[k] == v for k, v in pre.items()) and cfg["jobs"] == blocks(),
        "plan mismatch",
    )
    require(
        digest(root / "qualification/done.json") == cfg["qualification_sha256"],
        "initial check changed",
    )
    q = root / "qualification"
    require(
        hashes(q.glob("*.json.gz")) == read(q / "done.json")["files"],
        "qualification samples",
    )
    require(
        read(q / "grid.json") == read(folder / cfg["calibration"] / "grid.json"),
        "primed grids",
    )
    require(
        hashes((folder / cfg["calibration"]).glob("*")) == cfg["calibration_files"],
        "calibration files",
    )
    require(
        reserves(folder / cfg["calibration"]) == (cfg["decoder_p95_ns"], cfg["reserve_counts"]),
        "calibration P95",
    )
    audit_calibration(folder, cfg)
    require(
        digest(root / "inputs.json") == (root / "inputs.sha256").read_text().strip(),
        "input digest",
    )
    for p, sha in read(root / "inputs.json")["weights"].items():
        if "grace" in p:
            require(digest(p) == sha, "weight drift")
    return cfg, digest(folder / "manifest.json")


def verify_session(root, job, m, cfg, plan):
    directory = job_folder(root / "rtc", job, m)
    require(success(directory, plan), "incomplete " + str(directory))
    done = read(directory / "done.json")
    path = directory / done["file"]
    raw = load(path)
    require(
        raw["plan"] == plan
        and raw["method"] == m
        and raw["n"] == FRAME_COUNT
        and all(job[k] == raw[k] for k in ("seed", "video", "drop", "after_mbps")),
        "job mismatch",
    )
    check_path(raw, job)
    d = cfg["decoder_p95_ns"][m]
    median = int(np.median(list(cfg["decoder_p95_ns"].values())))
    rr = replay(raw, d, median)
    cross_check(raw, d, median, rr)
    c, meta = session_counts(raw, rr, job)
    require(
        done["slots"] == c["slots"]
        and done["n"] == c["N"]
        and done["packets"] == len(raw["packets"]),
        "index mismatch",
    )
    # A second implementation walks each FIFO head and recomputes the bit integral,
    # including packets awaiting sender pacing. It also checks actual feedback timing.
    p, skip = ledger.examine(raw, cfg["decoder_p95_ns"], rr, session=c)
    require(
        sum(r["eligible"] for r in p) == c["feasible"] and skip["I_late"] == c["i_late_count"],
        "independent counts",
    )
    ids = set(nominal_slots(job["steps"]))
    window = [f for f in raw["frames"] if f["fid"] in ids]
    missed = [f for f in window if f.get("R", float("inf")) - f["c"] > DEADLINE]
    require(
        len(missed) == c["window_misses"]
        and sum("e" not in f for f in missed) == c["window_skips"],
        "window cross-check",
    )
    actual = raw["link"]["effective"]
    frames = raw["frames"]
    replay_path = directory / "replay.json.gz"
    dump(replay_path, rr)
    late = np.array([pkg[9] - pkg[7] - PROP for pkg in raw["packets"]])
    phase = np.array([abs(f["c"] - actual[0][0] - round(f["fid"] * 1e9 / FPS)) for f in frames])
    item = dict(
        video=job["video"],
        drop_pct=job["drop"],
        seed=job["seed"],
        method=m,
        order=job["order"].index(m),
        raw=str(path),
        sha256=done["sha256"],
        replay=str(replay_path),
        replay_sha256=digest(replay_path),
        failures=len(list(directory.glob("*.failure"))),
        attempts=len(list(directory.glob("*.start"))),
        reserve_ns=d,
        common_ns=median,
        **c,
        **meta,
        packets=len(raw["packets"]),
        peak_fifo_B=raw["link"]["peak"],
        overflow=raw["link"]["overflow"],
        max_step_lag_ns=max(e[1] - e[0] for e in raw["link"]["events"]),
        steps_with_queue=sum(e[3] > 0 for e in raw["link"]["events"]),
        max_capture_lag_ns=int(phase.max()),
        rx_lag_p95_ns=float(np.percentile(late, 95)),
        rx_lag_max_ns=int(late.max()),
        vbv_tight=sum(f.get("x264", {}).get("mode") == 4 and f["score"] > 2 for f in frames),
        resync=len(raw["resync"]),
    )
    return item, c, p, phase, raw, rr


def service_tables(records, groups):
    result = []
    totals = []
    for d, m in itertools.product(DROPS, METHODS):
        group = groups[d, m]
        rows = [r for r in records if r["method"] == m and r["drop_pct"] == d]
        z = {"method": m, "drop_pct": d}
        result.append(z | ledger.timing(group))
        pre = [r["pre_target_Mbps"] for r in rows if r["pre_target_Mbps"] is not None]
        totals.append(
            z
            | {
                "sessions": len(rows),
                "pre_target_count": len(pre),
                "pre_target_median_Mbps": float(np.median(pre)) if pre else None,
                "pre_wire_median_Mbps": float(np.median([r["pre_wire_Mbps"] for r in rows])),
                "pre_fifo_median_B": float(np.median([r["pre_backlog_B"] for r in rows])),
                "pre_target_leq_capacity": sum(r["pre_leq_capacity"] for r in rows),
                "pre_wire_leq_capacity": sum(r["below_sustained_wire"] for r in rows),
                "actual_window_changes": sum(r["changed_window"] for r in rows),
                "slots_no_time": sum(r["ms_left"] <= 0 for r in group),
                "zero_hold": sum(r["hold_B"] == 0 for r in group),
                "observed_decode_M": sum(r["observed_d_M"] for r in group),
                "pacing_sensitivity_M": sum(r["gate_M"] for r in group),
                "missed_even_without_queue_service": sum(r["over_without_link"] for r in group),
                "model64": sum(r["model"] == "64" for r in group),
                "vbv_tight": sum(r["vbv_tight"] for r in rows),
                "x264_readback_disagreement": sum(r["bitrate_readback_mismatch"] for r in group),
            }
        )
    return result, totals
