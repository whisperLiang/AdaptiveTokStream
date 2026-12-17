"""Exp 3: Network Fluctuation Timescale Sensitivity 2D Heatmap (4 Amplitudes x 7 Periods x 2 Videos x 3 Methods)."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import random
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.run_rtc_phase2_verify import (
    COHORT_MANIFEST,
    CORE_NEURAL_METHODS,
    FROZEN_CAL_MANIFEST,
    METHOD_SPECS,
    ROOT,
    _mean_opt,
    run_one_session,
    score_session,
    start_neural_workers,
)

EXP3_VIDEOS = ("ReadySteadyGo", "Beauty")
AMPLITUDES_PCT = (25, 50, 75, 90)
PERIODS_MS = (20, 50, 100, 250, 500, 1000, 5000)
BASE_MBPS = 5.0


def _exp3_methods(suite_name: str) -> tuple[tuple[str, ...], str, str]:
    if suite_name == "v3":
        return (
            ("Native_Dynamic_QP_Plus", "PHT_v3_k5_Atomic", "PHT_v3_k5_Overlap"),
            "PHT_v3_k5_Atomic",
            "PHT_v3_k5_Overlap",
        )
    return CORE_NEURAL_METHODS, "PHT_v2_FullOnly", "SUMI_PHT_v2_kref1"


def build_exp3_grid(trace_dir: Path) -> list[dict[str, Any]]:
    trace_dir.mkdir(parents=True, exist_ok=True)
    cells: list[dict[str, Any]] = []
    for amp in AMPLITUDES_PCT:
        lo_mbps = round(BASE_MBPS * (1.0 - amp / 100.0), 4)
        for period_ms in PERIODS_MS:
            sc = f"amp{amp}_per{period_ms}ms"
            hp_s = (period_ms / 1000.0) / 2.0
            n_steps = max(2, int(np.ceil(15.0 / hp_s)) + 1)
            lines = [f"0.000000 {BASE_MBPS:.4f}"]
            for k in range(1, n_steps + 1):
                t_val = round(k * hp_s, 6)
                rate = BASE_MBPS if (k % 2 == 1) else lo_mbps
                lines.append(f"{t_val:.6f} {rate:.4f}")
            tp = trace_dir / f"{sc}.txt"
            tp.write_text("\n".join(lines) + "\n")

            rng = random.Random(20260300 + amp * 1000 + period_ms)
            phase = round(rng.uniform(0.0, min(period_ms / 1000.0, 0.033)), 6)
            cells.append({
                "scenario": sc,
                "amp_pct": amp,
                "period_ms": period_ms,
                "lo_mbps": lo_mbps,
                "trace_path": str(tp),
                "constant_mbps": BASE_MBPS,
                "initial_mbps": 4.0,
                "delay_ms": 150,
                "loss_pct": 0.0,
                "phase_offset_s": phase,
                "burst_cross_traffic": None,
            })
    return cells


def plan_exp3_jobs(
    cells: list[dict[str, Any]],
    video_map: dict[str, str],
    seed: int = 20261214,
    *,
    suite_name: str = "v2",
) -> list[dict[str, Any]]:
    methods_cfg, _, _ = _exp3_methods(suite_name)
    rng = random.Random(seed)
    blocks = [(cell, vname) for cell in cells for vname in EXP3_VIDEOS]
    rng.shuffle(blocks)
    jobs: list[dict[str, Any]] = []
    for cell, vname in blocks:
        methods = list(methods_cfg)
        rng.shuffle(methods)
        for m in methods:
            spec = METHOD_SPECS[m]
            jobs.append({
                "profile": "exp3",
                "scenario": cell["scenario"],
                "amp_pct": cell["amp_pct"],
                "period_ms": cell["period_ms"],
                "lo_mbps": cell["lo_mbps"],
                "video": vname,
                "video_path": video_map[vname],
                "method": m,
                "runner": spec["runner"],
                "codec_key": spec["codec_key"],
                "group": f"{cell['scenario']}/{vname}",
                "trace_path": cell["trace_path"],
                "constant_mbps": cell["constant_mbps"],
                "initial_mbps": cell["initial_mbps"],
                "delay_ms": cell["delay_ms"],
                "rtt_ms": 30.0,
                "jitter_ms": 5.0,
                "queue_ms": 80.0,
                "loss_pct": 0.0,
                "phase_offset_s": cell["phase_offset_s"],
                "burst_cross_traffic": None,
            })
    return jobs


def _plot_heatmap(
    grid: dict[tuple[int, int], dict[str, Any]],
    out_dir: Path,
    *,
    suite_name: str = "v2",
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, full_name, sumi_name = _exp3_methods(suite_name)
    amps = list(AMPLITUDES_PCT)
    pers = list(PERIODS_MS)

    def _mat(key: str) -> np.ndarray:
        arr = np.full((len(amps), len(pers)), np.nan, dtype=float)
        for i, a in enumerate(amps):
            for j, p in enumerate(pers):
                val = grid.get((a, p), {}).get(key)
                if val is not None:
                    arr[i, j] = float(val)
        return arr

    panels = [
        (_mat("dqoe_vs_native"), f"ΔQoE ({sumi_name} - Native Dynamic-QP+)", "RdBu", 0.0, "{:+.3f}"),
        (_mat("dage95_vs_native"), f"ΔAge P95 ms ({sumi_name} - Native; <0 better)", "RdBu_r", 0.0, "{:+.0f}"),
        (_mat("dqoe_vs_fullonly"), f"ΔQoE ({sumi_name} - {full_name})", "RdBu", 0.0, "{:+.3f}"),
        (_mat("sumi_cancelled_kb"), f"{sumi_name} Cancelled Optional Bytes (KB)", "YlGn", None, "{:.1f}"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))
    for ax, (mat, title, cmap, center, fmt) in zip(axes.flat, panels, strict=True):
        if center is not None:
            vmax = max(1e-6, float(np.nanmax(np.abs(mat))))
            im = ax.imshow(mat, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
        else:
            im = ax.imshow(mat, cmap=cmap, vmin=0.0, aspect="auto")
        ax.set_xticks(range(len(pers)))
        ax.set_xticklabels([f"{p}" for p in pers], fontsize=9)
        ax.set_yticks(range(len(amps)))
        ax.set_yticklabels([f"{a}%" for a in amps], fontsize=9)
        ax.set_xlabel("Fluctuation Period (ms)")
        ax.set_ylabel("Drop Amplitude (% of 5 Mbps)")
        ax.set_title(title, fontsize=10.5)
        for i in range(len(amps)):
            for j in range(len(pers)):
                val = mat[i, j]
                if np.isfinite(val):
                    ax.text(j, i, fmt.format(val), ha="center", va="center", fontsize=8, color="black")
        fig.colorbar(im, ax=ax, shrink=0.86)

    fig.suptitle("Exp 3: Network Fluctuation Timescale & Amplitude Sensitivity (ReadySteadyGo + Beauty mean)", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_exp3_timescale_heatmap.png", dpi=160)
    fig.savefig(out_dir / "fig_exp3_timescale_heatmap.pdf")
    plt.close(fig)


def aggregate_exp3(out_dir: Path, jobs: list[dict[str, Any]], *, suite_name: str = "v2") -> dict[str, Any]:
    methods_cfg, full_name, sumi_name = _exp3_methods(suite_name)
    rows: list[dict[str, Any]] = []
    meta_by_key = {(j["scenario"], j["video"], j["method"]): j for j in jobs}
    for j in jobs:
        sp = out_dir / j["group"] / j["method"] / "summary.json"
        if not sp.is_file():
            raise FileNotFoundError(f"Missing summary: {sp}")
        r = json.loads(sp.read_bytes())
        meta = meta_by_key[(r["scenario"], r["video"], r["method"])]
        r["amp_pct"] = meta["amp_pct"]
        r["period_ms"] = meta["period_ms"]
        r["lo_mbps"] = meta["lo_mbps"]
        r["phase_offset_s"] = meta["phase_offset_s"]
        rows.append(r)

    csv_cols = [
        "scenario", "amp_pct", "period_ms", "lo_mbps", "phase_offset_s", "video", "method",
        "mean_vmaf", "worst10_vmaf", "playback_fps", "deadline_miss_rate", "stall_ratio",
        "l_e2e_on_time_p95_ms", "l_e2e_age_p95_ms", "eta_useful", "cancelled_opt_bytes",
        "udp_retrans_bytes", "qoe", "audit_zero_reads", "tx_rc", "rx_rc",
    ]
    with (out_dir / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in csv_cols})

    grouped: dict[tuple[int, int, str], list[dict[str, Any]]] = {}
    for r in rows:
        grouped.setdefault((int(r["amp_pct"]), int(r["period_ms"]), r["method"]), []).append(r)

    grid: dict[tuple[int, int], dict[str, Any]] = {}
    grid_json: dict[str, Any] = {}
    for amp in AMPLITUDES_PCT:
        for per in PERIODS_MS:
            cell_methods: dict[str, dict[str, Any]] = {}
            for m in methods_cfg:
                items = grouped[(amp, per, m)]
                cell_methods[m] = {
                    "mean_vmaf": _mean_opt([x["mean_vmaf"] for x in items]),
                    "worst10_vmaf": _mean_opt([x["worst10_vmaf"] for x in items]),
                    "playback_fps": _mean_opt([x["playback_fps"] for x in items]),
                    "deadline_miss_rate": _mean_opt([x["deadline_miss_rate"] for x in items]),
                    "l_e2e_age_p95_ms": _mean_opt([x["l_e2e_age_p95_ms"] for x in items]),
                    "cancelled_opt_bytes": _mean_opt([x["cancelled_opt_bytes"] for x in items]),
                    "qoe": _mean_opt([x["qoe"] for x in items]),
                }
            nat = cell_methods["Native_Dynamic_QP_Plus"]
            full = cell_methods[full_name]
            sumi = cell_methods[sumi_name]
            cell_delta = {
                "dqoe_vs_native": round((sumi["qoe"] or 0.0) - (nat["qoe"] or 0.0), 4),
                "dage95_vs_native": round((sumi["l_e2e_age_p95_ms"] or 0.0) - (nat["l_e2e_age_p95_ms"] or 0.0), 2),
                "ddmr_vs_native": round((sumi["deadline_miss_rate"] or 0.0) - (nat["deadline_miss_rate"] or 0.0), 4),
                "dvmaf_vs_native": round((sumi["mean_vmaf"] or 0.0) - (nat["mean_vmaf"] or 0.0), 3),
                "dqoe_vs_fullonly": round((sumi["qoe"] or 0.0) - (full["qoe"] or 0.0), 4),
                "dage95_vs_fullonly": round((sumi["l_e2e_age_p95_ms"] or 0.0) - (full["l_e2e_age_p95_ms"] or 0.0), 2),
                "ddmr_vs_fullonly": round((sumi["deadline_miss_rate"] or 0.0) - (full["deadline_miss_rate"] or 0.0), 4),
                "dvmaf_vs_fullonly": round((sumi["mean_vmaf"] or 0.0) - (full["mean_vmaf"] or 0.0), 3),
                "sumi_cancelled_kb": round((sumi["cancelled_opt_bytes"] or 0.0) / 1024.0, 2),
            }
            grid[(amp, per)] = cell_delta
            grid_json[f"amp{amp}_per{per}ms"] = {"methods": cell_methods, "deltas": cell_delta}

    _plot_heatmap(grid, out_dir, suite_name=suite_name)
    summary_obj = {
        "suite": suite_name,
        "total_runs": len(rows),
        "all_audit_zero": all(r["audit_zero_reads"] for r in rows),
        "all_rc_zero": all(r["tx_rc"] == 0 and r["rx_rc"] == 0 for r in rows),
        "cells": grid_json,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary_obj, indent=2))

    md = [f"# Exp 3: Network Fluctuation Timescale & Amplitude Sensitivity (`{suite_name}`)\n"]
    md.append(f"- Total completed sessions: **{len(rows)}** | `all_audit_zero`: `{summary_obj['all_audit_zero']}` | `all_rc_zero`: `{summary_obj['all_rc_zero']}`\n")
    md.append(f"## ΔQoE (`{sumi_name} - Native_Dynamic_QP_Plus`)\n")
    header = "| Amp \\\\ Period | " + " | ".join(f"{p} ms" for p in PERIODS_MS) + " |"
    sep = "|---:|" + "---:|" * len(PERIODS_MS)
    md.extend([header, sep])
    for amp in AMPLITUDES_PCT:
        vals = " | ".join(f"{grid[(amp, p)]['dqoe_vs_native']:+.3f}" for p in PERIODS_MS)
        md.append(f"| {amp}% | {vals} |")

    md.append(f"\n## ΔAge P95 ms (`{sumi_name} - Native_Dynamic_QP_Plus`)\n")
    md.extend([header, sep])
    for amp in AMPLITUDES_PCT:
        vals = " | ".join(f"{grid[(amp, p)]['dage95_vs_native']:+.1f}" for p in PERIODS_MS)
        md.append(f"| {amp}% | {vals} |")

    md.append(f"\n## ΔQoE (`{sumi_name} - {full_name}`)\n")
    md.extend([header, sep])
    for amp in AMPLITUDES_PCT:
        vals = " | ".join(f"{grid[(amp, p)]['dqoe_vs_fullonly']:+.3f}" for p in PERIODS_MS)
        md.append(f"| {amp}% | {vals} |")

    (out_dir / "EXP3_REPORT.md").write_text("\n".join(md) + "\n")
    return summary_obj


def run_suite(out_dir: Path, *, resume: bool, suite_name: str = "v2") -> None:
    from benchmarks import dynamic_eval_common as common
    from benchmarks import run_level2_kernel_tcp_suite as suite

    cells = build_exp3_grid(out_dir / "traces")
    cohort = json.loads(COHORT_MANIFEST.read_bytes())["streaming_test"]
    video_map = {r["name"]: r["path"] for r in cohort if r["name"] in EXP3_VIDEOS}
    assert set(video_map) == set(EXP3_VIDEOS), f"Missing videos: {set(EXP3_VIDEOS) - set(video_map)}"

    jobs = plan_exp3_jobs(cells, video_map, suite_name=suite_name)
    sources = [
        Path(__file__),
        ROOT / "benchmarks/run_rtc_phase2_verify.py",
        ROOT / "benchmarks/kernel_tcp_emulator.py",
        *sorted((ROOT / "src/sumi").rglob("*.py")),
    ]
    manifest = json.dumps({
        "jobs": jobs,
        "hashes": {str(s.relative_to(ROOT)): hashlib.sha256(s.read_bytes()).hexdigest() for s in sources},
    }, indent=2)
    plan_file = out_dir / "plan.json"
    if plan_file.exists():
        if not resume and plan_file.read_text() != manifest:
            raise ValueError("Existing plan.json mismatch; pass --resume or pick a fresh --out dir.")
    else:
        plan_file.write_text(manifest)

    videos = {name: suite.read_prepared(Path(p)) for name, p in video_map.items()}
    cal_manifest = json.loads(FROZEN_CAL_MANIFEST.read_bytes())
    todo = [j for j in jobs if not (out_dir / j["group"] / j["method"] / "summary.json").is_file()]
    if todo:
        with ExitStack() as stack:
            scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="rtc-e3-", dir="/dev/shm")))
            common.REF_YUV_CACHE = scratch
            refs = {k: common.cached_ref_yuv(v, k) for k, v in videos.items()}
            active_codecs = {j["codec_key"] for j in todo if j["runner"] == "neural"}
            start_neural_workers(stack, scratch, active_codec_keys=active_codecs)
            pool = stack.enter_context(concurrent.futures.ThreadPoolExecutor(max_workers=2))
            pending = []
            for idx, job in enumerate(todo, 1):
                folder = out_dir / job["group"] / job["method"]
                print(time.strftime("%F %T"), idx, "/", len(todo), job["group"], job["method"], flush=True)
                if not (folder / "net_ledger.json").exists():
                    run_one_session(folder, job, scratch)
                pending.append(pool.submit(score_session, folder, videos[job["video"]], refs[job["video"]], cal_manifest))
                if len(pending) >= 3:
                    pending.pop(0).result()
            for fut in pending:
                fut.result()

    summary = aggregate_exp3(out_dir, jobs, suite_name=suite_name)
    print(f"EXP3 ({suite_name}) COMPLETE: {summary['total_runs']} runs, all_audit_zero={summary['all_audit_zero']}, all_rc_zero={summary['all_rc_zero']}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/rtc_eval/exp3_timescale")
    parser.add_argument("--suite", choices=("v2", "v3"), default="v2")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    run_suite(out, resume=args.resume, suite_name=args.suite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
