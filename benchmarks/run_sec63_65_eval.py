"""Unified no-FEC MAE-stack H100 Kernel-UDP suite for Paper Sections 6.3, 6.4, and 6.5.

Aligns Sections 6.3 (congestion shocks), 6.4 (component ablation), and 6.5 (loss,
deadline, and clean headroom sensitivity) with Section 6.2's exact no-FEC MAE-stack
evaluation (`Sumi` vs `Native-MAE`, `H264_MAE_Style`, and `H264_WebRTC_GCC`) on real
Linux `veth + tc/netem` Kernel-UDP over H100 GPU.

Stages:
  - cliffs       : 4 post-encode shock profiles x 3 clips (Jockey, Beauty, mae_lecture)
                   x 4 methods = 12 blocks (48 sessions: 24 neural + 24 CPU)
  - ablation     : 24 balanced two-regime blocks (N1, N2, N3, N5, N6, S2, S3, S5 x 3 clips)
                   x 5 methods (Native-MAE, Sumi-Full, Sumi-Wait, Sumi-NoOverlap, Sumi)
                   = 120 neural sessions
  - loss         : 6 wireless loss profiles (0.1%, 1%, 2%, 3%, 5% IID + GE(1%,30%) Mod Burst)
                   at 3.0 Mb/s, 48 ms RTT, 140 ms SLA x 3 clips x 2 seeds x 4 methods
                   = 36 blocks (144 sessions: 72 neural + 72 CPU)
  - deadline     : 4 interactive deadlines (100, 120, 150, 200 ms) x 3 profiles
                   (Wired 5M, S3 cloud-gaming sawtooth, S2 5G fading) x 3 clips x 4 methods
                   = 36 blocks (144 sessions: 72 neural + 72 CPU)
  - headroom_ext : 6 clips on 8 Mb/s clean link x 2 CPU external baselines = 12 CPU sessions
                   (complements existing Sumi & Native-MAE in artifacts/sumi_real_traces/high_headroom_8mbps)

Usage:
  SUMI_NATIVE_PYTHON=/home/whisperliang/CP-AdapTok/.venv-native/bin/python \
    .venv/bin/python -m benchmarks.run_sec63_65_eval --stages all
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from importlib.util import find_spec
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmarks import run_level2_kernel_tcp_suite as suite
from benchmarks import run_rtc_phase2_verify as p2v
from benchmarks import run_rtc_v3_overlap_eval as v3ov

OUT = ROOT / "artifacts/sec63_65_eval"
TRACES_DIR = OUT / "traces"
REAL_TRACES_ROOT = ROOT / "artifacts/sumi_real_traces"
FOUR_METHODS = ("Sumi", "Native-MAE", "H264_MAE_Style", "H264_WebRTC_GCC")
ABLATION_METHODS = ("Native-MAE", "Sumi-Full", "Sumi-Wait", "Sumi-NoOverlap", "Sumi")
STEADY_VIDEOS = ("Jockey", "Beauty", "mae_lecture")
PRIMARY_VIDEOS = ("ReadySteadyGo", "Beauty", "mae_lecture")
ALL_SIX_VIDEOS = ("ReadySteadyGo", "Beauty", "mae_lecture", "Jockey", "Bosphorus", "HoneyBee")
DEADLINES_MS = (100, 120, 150, 200)


def _video_map() -> dict[str, str]:
    cohort = json.loads(p2v.COHORT_MANIFEST.read_bytes())["streaming_test"]
    return {r["name"]: r["path"] for r in cohort}


def _write_trace(name: str, segments: list[tuple[float, float]]) -> str:
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    p = TRACES_DIR / f"{name}.txt"
    lines = [f"0.000 {segments[0][1]:.3f}"] + [f"{t:.3f} {r:.3f}" for t, r in segments]
    body = "\n".join(lines) + "\n"
    if not p.exists() or p.read_text() != body:
        p.write_text(body)
    return str(p)


def _enrich_job(base: dict[str, Any], method: str, *, split: str) -> dict[str, Any]:
    spec = p2v.METHOD_SPECS.get(method) or p2v.ABLATION_SPECS[method]
    j = dict(base)
    j.update(
        split=split,
        method=method,
        runner=spec["runner"],
        codec_key=spec.get("codec_key", spec.get("h264_kind")),
        profile=f"sec63_65_{split}",
    )
    return j


def _real_trace_template(split_dir: str, scenario_name: str) -> dict[str, Any]:
    """Load exact network metadata from an existing verified real-trace job."""
    job_p = REAL_TRACES_ROOT / split_dir / scenario_name / "ReadySteadyGo/Sumi/job.json"
    j = json.loads(job_p.read_bytes())
    return {
        "scenario": j["scenario"],
        "trace_path": j["trace_path"],
        "constant_mbps": float(j.get("constant_mbps", 3.0)),
        "initial_mbps": float(j.get("initial_mbps", 3.0)),
        "rtt_ms": float(j.get("rtt_ms", 30.0)),
        "jitter_ms": float(j.get("jitter_ms", 5.0)),
        "queue_ms": float(j.get("queue_ms", 80.0)),
        "loss_pct": float(j.get("loss_pct", 0.0)),
        "burst_loss": j.get("burst_loss"),
        "delay_ms": int(j.get("delay_ms", 150)),
        "phase_offset_s": float(j.get("phase_offset_s", 0.0)),
        "burst_cross_traffic": j.get("burst_cross_traffic"),
    }


def _s2_s3_s5_specs() -> dict[str, dict[str, Any]]:
    t_s2 = _write_trace(
        "s2_5g_cell_edge_fading",
        [(2.0, 3.80), (3.2, 0.90), (5.4, 3.80), (6.6, 0.90), (8.6, 3.80), (15.0, 0.90)],
    )
    t_s3 = _write_trace(
        "s3_cloud_gaming_sawtooth",
        [(2.0, 3.80), (3.0, 1.05), (5.0, 3.80), (6.0, 1.05), (8.0, 3.80), (9.0, 1.05), (15.0, 3.80)],
    )
    t_s5 = _write_trace(
        "s5_hsr_handover_cliff",
        [(2.4, 4.80), (3.5, 0.85), (6.0, 4.80), (7.1, 0.85), (15.0, 4.80)],
    )
    return {
        "S2": {
            "scenario": "S2_5g_cell_edge_fading_145ms",
            "trace_path": t_s2,
            "constant_mbps": 2.6,
            "initial_mbps": 3.8,
            "rtt_ms": 52.0,
            "jitter_ms": 5.0,
            "queue_ms": 80.0,
            "loss_pct": 3.5,
            "burst_loss": None,
            "delay_ms": 145,
            "phase_offset_s": 0.011,
            "burst_cross_traffic": None,
        },
        "S3": {
            "scenario": "S3_cloud_gaming_120ms",
            "trace_path": t_s3,
            "constant_mbps": 2.9,
            "initial_mbps": 3.8,
            "rtt_ms": 42.0,
            "jitter_ms": 4.0,
            "queue_ms": 60.0,
            "loss_pct": 4.0,
            "burst_loss": None,
            "delay_ms": 120,
            "phase_offset_s": 0.011,
            "burst_cross_traffic": None,
        },
        "S5": {
            "scenario": "S5_hsr_handover_cliff_155ms",
            "trace_path": t_s5,
            "constant_mbps": 3.8,
            "initial_mbps": 4.8,
            "rtt_ms": 62.0,
            "jitter_ms": 5.0,
            "queue_ms": 80.0,
            "loss_pct": 2.0,
            "burst_loss": None,
            "delay_ms": 155,
            "phase_offset_s": 0.017,
            "burst_cross_traffic": None,
        },
    }


def stage_jobs(stage: str) -> list[dict[str, Any]]:
    vmap = _video_map()
    rng = random.Random(20261229 + sum(ord(c) for c in stage))

    if stage == "cliffs":
        t_5p5 = _write_trace(
            "cliff_5p5to0p9", [(2.5, 5.5), (4.0, 0.9), (6.2, 5.5), (7.7, 0.9), (15.0, 5.5)]
        )
        t_4p5 = _write_trace(
            "cliff_4p5to0p9", [(2.4, 4.5), (3.7, 0.9), (6.0, 4.5), (7.3, 0.9), (15.0, 4.5)]
        )
        t_3p5 = _write_trace(
            "cliff_3p5to0p8", [(2.2, 3.5), (3.4, 0.8), (5.8, 3.5), (7.0, 0.8), (15.0, 3.5)]
        )
        scenarios = [
            {
                "scenario": "burst_udp_clean",
                "trace_path": None,
                "constant_mbps": 5.0,
                "initial_mbps": 4.5,
                "rtt_ms": 30.0,
                "jitter_ms": 2.0,
                "queue_ms": 60.0,
                "loss_pct": 0.0,
                "burst_loss": None,
                "delay_ms": 150,
                "phase_offset_s": 0.0,
                "burst_cross_traffic": [
                    {"start_s": 2.2, "duration_s": 0.7, "rate_mbps": 4.2},
                    {"start_s": 5.0, "duration_s": 0.7, "rate_mbps": 4.2},
                    {"start_s": 7.6, "duration_s": 0.7, "rate_mbps": 4.2},
                ],
            },
            {
                "scenario": "cliff_5p5to0p9",
                "trace_path": t_5p5,
                "constant_mbps": 3.8,
                "initial_mbps": 5.0,
                "rtt_ms": 50.0,
                "jitter_ms": 5.0,
                "queue_ms": 80.0,
                "loss_pct": 2.5,
                "burst_loss": None,
                "delay_ms": 150,
                "phase_offset_s": 0.013,
                "burst_cross_traffic": None,
            },
            {
                "scenario": "cliff_4p5to0p9",
                "trace_path": t_4p5,
                "constant_mbps": 3.4,
                "initial_mbps": 4.5,
                "rtt_ms": 50.0,
                "jitter_ms": 5.0,
                "queue_ms": 80.0,
                "loss_pct": 2.5,
                "burst_loss": None,
                "delay_ms": 150,
                "phase_offset_s": 0.011,
                "burst_cross_traffic": None,
            },
            {
                "scenario": "cliff_3p5to0p8",
                "trace_path": t_3p5,
                "constant_mbps": 2.6,
                "initial_mbps": 3.5,
                "rtt_ms": 52.0,
                "jitter_ms": 5.0,
                "queue_ms": 80.0,
                "loss_pct": 2.5,
                "burst_loss": None,
                "delay_ms": 140,
                "phase_offset_s": 0.017,
                "burst_cross_traffic": None,
            },
        ]
        blocks = [
            {**sc, "video": v, "video_path": vmap[v], "group": f"{sc['scenario']}/{v}"}
            for sc in scenarios
            for v in STEADY_VIDEOS
        ]
        rng.shuffle(blocks)
        jobs: list[dict[str, Any]] = []
        for b in blocks:
            ms = list(FOUR_METHODS)
            rng.shuffle(ms)
            for m in ms:
                jobs.append(_enrich_job(b, m, split="cliffs"))
        return jobs

    if stage == "ablation":
        # 24 balanced two-regime blocks:
        #   6 Cat. I (N1, N2 x primary3) + 9 Cat. IIa (N3, N5, N6 x primary3)
        #   + 9 Cat. IIb (S2, S3, S5 x steady3)
        real_specs = [
            ("cat1", _real_trace_template("main24", "N1_wired_office_oboe_trace_116")),
            ("cat1", _real_trace_template("holdout24", "N2_home_wifi_beyond_home_32")),
            ("cat2a", _real_trace_template("main24", "N3_congested_wifi_oboe_trace_108")),
            (
                "cat2a",
                _real_trace_template(
                    "holdout24",
                    "N5_walking_mobility_tram.ljabru-jernbanetorget-report.2011-01-05_0819CET.log",
                ),
            ),
            (
                "cat2a",
                _real_trace_template(
                    "main24",
                    "N6_driving_handover_car.snaroya-smestad-report.2011-02-14_2051CET.log",
                ),
            ),
        ]
        s_specs = _s2_s3_s5_specs()
        blocks = []
        for regime, sc in real_specs:
            for v in PRIMARY_VIDEOS:
                blocks.append({
                    **sc,
                    "regime": regime,
                    "video": v,
                    "video_path": vmap[v],
                    "group": f"{regime}__{sc['scenario']}/{v}",
                })
        for key in ("S2", "S3", "S5"):
            sc = s_specs[key]
            for v in STEADY_VIDEOS:
                blocks.append({
                    **sc,
                    "regime": "cat2b",
                    "video": v,
                    "video_path": vmap[v],
                    "group": f"cat2b__{sc['scenario']}/{v}",
                })
        assert len(blocks) == 24
        rng.shuffle(blocks)
        jobs = []
        for b in blocks:
            ms = list(ABLATION_METHODS)
            rng.shuffle(ms)
            for m in ms:
                jobs.append(_enrich_job(b, m, split="ablation"))
        return jobs

    if stage == "loss":
        # 6 wireless loss profiles at 3.0 Mb/s, 48 ms RTT, 4 ms jitter, 140 ms SLA
        loss_profiles = [
            ("loss_0p1pct", 0.1, None),
            ("loss_1pct", 1.0, None),
            ("loss_2pct", 2.0, None),
            ("loss_3pct", 3.0, None),
            ("loss_5pct", 5.0, None),
            ("ge_burst_mod", 0.0, [1.0, 30.0]),
        ]
        blocks = []
        for sc_name, lp, bl in loss_profiles:
            for v in STEADY_VIDEOS:
                for seed_idx, phase in ((0, 0.005), (1, 0.019)):
                    blocks.append({
                        "scenario": sc_name,
                        "trace_path": None,
                        "constant_mbps": 3.0,
                        "initial_mbps": 3.0,
                        "rtt_ms": 48.0,
                        "jitter_ms": 4.0,
                        "queue_ms": 80.0,
                        "loss_pct": lp,
                        "burst_loss": bl,
                        "delay_ms": 140,
                        "phase_offset_s": phase,
                        "burst_cross_traffic": None,
                        "seed_idx": seed_idx,
                        "video": v,
                        "video_path": vmap[v],
                        "group": f"{sc_name}/{v}_s{seed_idx}",
                    })
        rng.shuffle(blocks)
        jobs = []
        for b in blocks:
            ms = list(FOUR_METHODS)
            rng.shuffle(ms)
            for m in ms:
                jobs.append(_enrich_job(b, m, split="loss"))
        return jobs

    if stage == "deadline":
        # 4 deadlines (100, 120, 150, 200 ms) x 3 representative profiles x 3 clips = 36 blocks
        s_specs = _s2_s3_s5_specs()
        wired_clean = {
            "scenario": "wired_5mbps_15ms",
            "trace_path": None,
            "constant_mbps": 5.0,
            "initial_mbps": 4.0,
            "rtt_ms": 15.0,
            "jitter_ms": 1.0,
            "queue_ms": 80.0,
            "loss_pct": 0.0,
            "burst_loss": None,
            "phase_offset_s": 0.0,
            "burst_cross_traffic": None,
        }
        s3_prof = {**s_specs["S3"], "scenario": "s3_gaming_sawtooth", "loss_pct": 3.5}
        s2_prof = {**s_specs["S2"], "scenario": "s2_5g_fading", "loss_pct": 3.0}
        profiles = (wired_clean, s3_prof, s2_prof)
        blocks = []
        for d_ms in DEADLINES_MS:
            for prof in profiles:
                for v in STEADY_VIDEOS:
                    blocks.append({
                        **prof,
                        "delay_ms": int(d_ms),
                        "video": v,
                        "video_path": vmap[v],
                        "group": f"d{d_ms}ms/{prof['scenario']}/{v}",
                    })
        rng.shuffle(blocks)
        jobs = []
        for b in blocks:
            ms = list(FOUR_METHODS)
            rng.shuffle(ms)
            for m in ms:
                jobs.append(_enrich_job(b, m, split="deadline"))
        return jobs

    if stage == "headroom_ext":
        blocks = [
            {
                "scenario": "wired_8mbps_15ms",
                "trace_path": None,
                "constant_mbps": 8.0,
                "initial_mbps": 6.0,
                "rtt_ms": 15.0,
                "jitter_ms": 1.0,
                "queue_ms": 80.0,
                "loss_pct": 0.0,
                "burst_loss": None,
                "delay_ms": 150,
                "phase_offset_s": 0.0,
                "burst_cross_traffic": None,
                "video": v,
                "video_path": vmap[v],
                "group": f"wired_8mbps_15ms/{v}",
            }
            for v in ALL_SIX_VIDEOS
        ]
        jobs = []
        for b in blocks:
            for m in ("H264_MAE_Style", "H264_WebRTC_GCC"):
                jobs.append(_enrich_job(b, m, split="headroom_ext"))
        return jobs

    raise ValueError(f"Unknown stage: {stage}")


def output_dir(job: dict[str, Any]) -> Path:
    return OUT / job["split"] / job["group"] / job["method"]


def check_valid(folder: Path, job: dict[str, Any]) -> bool:
    if not (folder / "summary.json").is_file():
        return False
    s = json.loads((folder / "summary.json").read_bytes())
    return (
        s.get("method") == job["method"]
        and s.get("video") == job["video"]
        and s.get("frames") == 300
        and int(s.get("delay_ms", -1)) == int(job["delay_ms"])
        and s.get("tx_rc") == 0
        and s.get("rx_rc") == 0
        and bool(s.get("audit_zero_reads"))
        and s.get("mean_vmaf") is not None
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["all"],
        choices=["cliffs", "ablation", "loss", "deadline", "headroom_ext", "all"],
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--cpu-workers", type=int, default=4)
    parser.add_argument("--max-clean-enc-ms", type=float, default=30.0)
    args = parser.parse_args()

    stages = (
        ["cliffs", "ablation", "loss", "deadline", "headroom_ext"]
        if "all" in args.stages
        else args.stages
    )
    all_todo: list[dict[str, Any]] = []
    for st in stages:
        jobs = stage_jobs(st)
        todo_st = [j for j in jobs if not check_valid(output_dir(j), j)]
        cnt = Counter(j["method"] for j in todo_st)
        print(
            f"[stage={st:12s}] total={len(jobs):3d} done={len(jobs) - len(todo_st):3d} "
            f"todo={len(todo_st):3d} {dict(cnt)}",
            flush=True,
        )
        all_todo.extend(todo_st)

    print(f"TOTAL TODO SESSIONS: {len(all_todo)}", flush=True)
    if args.dry_run or not all_todo:
        return 0

    if find_spec("cv2") is not None:
        raise RuntimeError("Run with .venv/bin/python (PyAV scoring) and SUMI_NATIVE_PYTHON for workers.")

    OUT.mkdir(parents=True, exist_ok=True)
    paths = {j["video"]: Path(j["video_path"]) for j in all_todo}
    videos = {name: suite.read_prepared(path) for name, path in paths.items()}
    cal_manifest = json.loads(p2v.FROZEN_CAL_MANIFEST.read_bytes())

    v3ov.execute_todo_jobs(
        all_todo,
        folder_fn=output_dir,
        videos=videos,
        cal_manifest=cal_manifest,
        max_clean_enc_ms=args.max_clean_enc_ms,
        prefix="sec63_65-",
        cpu_workers=args.cpu_workers,
    )
    print("ALL STAGES COMPLETE.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
