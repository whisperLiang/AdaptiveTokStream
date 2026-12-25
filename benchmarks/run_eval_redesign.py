"""Unified Scheme-2 RTC Evaluation Harness (ACE/MAE-style Section 6 Redesign).

Runs strictly matched, zero-missing kernel-UDP evaluations at uniform RTC GOP
(`gop_frames=1500` with on-demand intra refresh on reference loss across all
systems, eliminating the periodic-I-frame handicap between Sumi/Native/H.264
and MAE/GRACE):

Stages:
  - cliffs    : 4 controlled post-encode bandwidth cliffs & cross-traffic bursts
                x 3 videos x 5 methods (60 sessions)
  - ablation  : 6-way same-batch component ablation (Native, Sumi-Full, Sumi-Wait,
                Sumi-Early, Sumi, Sumi-Seq (r=5)) on stratified24 (144 sessions)
  - deadline  : Live kernel-UDP deadline sweep (100/150/200 ms) across 12
                representative Wired/Wi-Fi/Mobile blocks x 4 methods (144 sessions)
  - loss      : Complete 54/54 controlled IID + Burst packet-loss matrix
  - headroom  : 6-video constant 8 Mb/s clean-link reference
  - blind24   : 24 deduplicated unseen traces x 3 unseen videos (72 blocks)
  - main24    : 24 initial traces x 3 videos (72 blocks)
  - holdout24 : 24 held-out traces x 3 videos (72 blocks)

Usage:
  SUMI_NATIVE_PYTHON=/path/to/native/python .venv/bin/python -m benchmarks.run_eval_redesign --stages cliffs ablation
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

from benchmarks import run_bi_matched_eval as matched
from benchmarks import run_bi_rtc_eval as bi_eval
from benchmarks import run_level2_kernel_tcp_suite as suite
from benchmarks import run_rtc_phase2_verify as p2v
from benchmarks import run_rtc_v3_overlap_eval as v3

OUT = ROOT / "artifacts/eval_redesign"
TRACES_DIR = OUT / "traces"
GOP_RTC = 1500

MAIN_METHODS = (
    "Sumi",
    "Native",
    "Sumi-Seq (r=5)",
    "H264_WebRTC_GCC",
    "H264_MAE_Style",
    "GRACE_WebRTC",
)
CLIFF_METHODS = (
    "Sumi",
    "Native",
    "Sumi-Seq (r=5)",
    "H264_MAE_Style",
    "H264_WebRTC_GCC",
)
ABLATION_METHODS = (
    "Native",
    "Sumi-Full",
    "Sumi-Wait",
    "Sumi-Early",
    "Sumi",
    "Sumi-Seq (r=5)",
)
DEADLINE_METHODS = (
    "Sumi",
    "Native",
    "H264_MAE_Style",
    "H264_WebRTC_GCC",
)
DEADLINES_MS = (100, 150, 200)
REUSABLE_KEYINT1500_METHODS = {"H264_MAE_Style", "GRACE_WebRTC"}


def _video_map() -> dict[str, str]:
    cohort = json.loads(p2v.COHORT_MANIFEST.read_bytes())["streaming_test"]
    return {r["name"]: r["path"] for r in cohort}


def _enrich_job(base: dict[str, Any], method: str, *, split: str, gop_frames: int = GOP_RTC) -> dict[str, Any]:
    spec = p2v.METHOD_SPECS[method]
    j = dict(base)
    j.update(
        split=split,
        method=method,
        runner=spec["runner"],
        codec_key=spec.get("codec_key", spec.get("h264_kind")),
        gop_frames=int(gop_frames),
        profile=f"redesign_{split}",
    )
    return j


def _ensure_cliff_traces() -> dict[str, Path]:
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    # 4.0 s steady 8 Mbps pre-drop so all encoders converge, 1.5 s drop window, then recovery to 8 Mbps.
    specs = {
        "cliff_8to4": "0.000 8.0\n4.000 8.0\n5.500 4.0\n15.000 8.0\n",
        "cliff_8to2": "0.000 8.0\n4.000 8.0\n5.500 2.0\n15.000 8.0\n",
        "cliff_8to1": "0.000 8.0\n4.000 8.0\n5.500 1.0\n15.000 8.0\n",
    }
    paths: dict[str, Path] = {}
    for name, body in specs.items():
        p = TRACES_DIR / f"{name}.txt"
        if not p.exists() or p.read_text() != body:
            p.write_text(body)
        paths[name] = p
    return paths


def stage_jobs(stage: str) -> list[dict[str, Any]]:
    vmap = _video_map()
    rng = random.Random(20261224 + sum(ord(c) for c in stage))

    if stage == "cliffs":
        tpaths = _ensure_cliff_traces()
        scenarios = [
            {
                "scenario": "cliff_8to4",
                "trace_path": str(tpaths["cliff_8to4"]),
                "constant_mbps": 8.0,
                "initial_mbps": 6.0,
                "rtt_ms": 25.0,
                "jitter_ms": 3.0,
                "delay_ms": 150,
                "queue_ms": 80.0,
                "loss_pct": 0.0,
                "burst_loss": None,
                "phase_offset_s": 0.0,
                "burst_cross_traffic": None,
            },
            {
                "scenario": "cliff_8to2",
                "trace_path": str(tpaths["cliff_8to2"]),
                "constant_mbps": 8.0,
                "initial_mbps": 6.0,
                "rtt_ms": 25.0,
                "jitter_ms": 3.0,
                "delay_ms": 150,
                "queue_ms": 80.0,
                "loss_pct": 0.0,
                "burst_loss": None,
                "phase_offset_s": 0.0,
                "burst_cross_traffic": None,
            },
            {
                "scenario": "cliff_8to1",
                "trace_path": str(tpaths["cliff_8to1"]),
                "constant_mbps": 8.0,
                "initial_mbps": 6.0,
                "rtt_ms": 25.0,
                "jitter_ms": 3.0,
                "delay_ms": 150,
                "queue_ms": 80.0,
                "loss_pct": 0.0,
                "burst_loss": None,
                "phase_offset_s": 0.0,
                "burst_cross_traffic": None,
            },
            {
                "scenario": "burst_cross_6mbps",
                "trace_path": None,
                "constant_mbps": 6.0,
                "initial_mbps": 5.0,
                "rtt_ms": 25.0,
                "jitter_ms": 3.0,
                "delay_ms": 150,
                "queue_ms": 80.0,
                "loss_pct": 0.0,
                "burst_loss": None,
                "phase_offset_s": 0.0,
                "burst_cross_traffic": [
                    {"start_s": 2.5, "duration_s": 0.5, "rate_mbps": 4.5},
                    {"start_s": 5.5, "duration_s": 0.5, "rate_mbps": 4.5},
                    {"start_s": 8.0, "duration_s": 0.4, "rate_mbps": 4.5},
                ],
            },
        ]
        blocks = [
            {**sc, "video": v, "video_path": vmap[v], "group": f"{sc['scenario']}/{v}"}
            for sc in scenarios
            for v in ("ReadySteadyGo", "Beauty", "mae_lecture")
        ]
        rng.shuffle(blocks)
        jobs: list[dict[str, Any]] = []
        for b in blocks:
            ms = list(CLIFF_METHODS)
            rng.shuffle(ms)
            for m in ms:
                jobs.append(_enrich_job(b, m, split="cliffs"))
        return jobs

    if stage == "ablation":
        blocks = bi_eval.select_blocks("stratified24")
        rng.shuffle(blocks)
        jobs = []
        for b in blocks:
            b_clean = dict(b)
            b_clean["group"] = f"{b['split']}__{b['group']}"
            ms = list(ABLATION_METHODS)
            rng.shuffle(ms)
            for m in ms:
                jobs.append(_enrich_job(b_clean, m, split="ablation"))
        return jobs

    if stage == "deadline":
        strat = bi_eval.select_blocks("stratified24")
        # 12 blocks spanning realistic RTC profiles: N1 (Wired), N2 (Home Wi-Fi), N3 (Congested Wi-Fi), N4 (Mobile) x 3 videos
        picked = [b for b in strat if bi_eval._family_prefix(b) in ("N1", "N2", "N3", "N4")]
        assert len(picked) == 12, f"Expected 12 deadline blocks, got {len(picked)}"
        blocks = []
        for d_ms in DEADLINES_MS:
            for b in picked:
                j = dict(b)
                j["delay_ms"] = int(d_ms)
                j["group"] = f"d{d_ms}ms/{b['group']}"
                blocks.append(j)
        rng.shuffle(blocks)
        jobs = []
        for b in blocks:
            ms = list(DEADLINE_METHODS)
            rng.shuffle(ms)
            for m in ms:
                jobs.append(_enrich_job(b, m, split="deadline"))
        return jobs

    if stage in ("main24", "holdout24", "blind24", "loss", "headroom"):
        msplit = {"loss": "exp5", "headroom": matched.HEAD}.get(stage, stage)
        blocks = matched.frozen_jobs(msplit)
        rng.shuffle(blocks)
        jobs = []
        for b in blocks:
            ms = list(MAIN_METHODS)
            rng.shuffle(ms)
            for m in ms:
                jobs.append(_enrich_job(b, m, split=msplit))
        return jobs

    raise ValueError(f"Unknown stage: {stage}")


def output_dir(job: dict[str, Any]) -> Path:
    return OUT / job["split"] / job["group"] / job["method"]


def session_dir(job: dict[str, Any]) -> Path:
    """Resolve session directory, reusing verified keyint=1500 MAE & GRACE archives where identical."""
    split = job["split"]
    method = job["method"]
    if (
        split in ("main24", "holdout24", "blind24", "exp5")
        and method in REUSABLE_KEYINT1500_METHODS
        and int(job.get("delay_ms", 150)) == 150
        and int(job.get("gop_frames", GOP_RTC)) == 1500
    ):
        orig = matched.baseline_root(split) / job["group"] / method
        if (orig / "summary.json").is_file():
            return orig
    return output_dir(job)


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
        default=["cliffs", "ablation"],
        choices=["cliffs", "ablation", "deadline", "loss", "headroom", "blind24", "main24", "holdout24", "all"],
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--cpu-workers", type=int, default=4)
    parser.add_argument("--max-clean-enc-ms", type=float, default=30.0)
    args = parser.parse_args()

    stages = (
        ["cliffs", "ablation", "deadline", "headroom", "loss", "blind24", "main24", "holdout24"]
        if "all" in args.stages
        else args.stages
    )
    all_todo: list[dict[str, Any]] = []
    for st in stages:
        jobs = stage_jobs(st)
        todo_st: list[dict[str, Any]] = []
        reused = 0
        done_local = 0
        for j in jobs:
            f = session_dir(j)
            if check_valid(f, j):
                if f != output_dir(j):
                    reused += 1
                else:
                    done_local += 1
            else:
                todo_st.append(j)
        cnt = Counter(j["method"] for j in todo_st)
        print(
            f"[stage={st:10s}] total={len(jobs):3d} reused={reused:3d} done={done_local:3d} "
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

    v3.execute_todo_jobs(
        all_todo,
        folder_fn=output_dir,
        videos=videos,
        cal_manifest=cal_manifest,
        max_clean_enc_ms=args.max_clean_enc_ms,
        prefix="redesign-",
        cpu_workers=args.cpu_workers,
    )
    print("STAGE RUN COMPLETE.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
