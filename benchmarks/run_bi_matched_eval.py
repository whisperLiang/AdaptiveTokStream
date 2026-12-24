"""Complete the six-method RTC matrix from the frozen replay jobs.

Run from the project root with python -m benchmarks.run_bi_matched_eval.
The default is a coverage check. With --run, only missing replays are run,
under a separate output root. Never select between repeats based on scores.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ART = ROOT / "artifacts"
OUT = ART / "bi_s1s5_experiment/rtc_eval_sumi_matched"
BI, MAE, H264, GRACE, NATIVE, SEQ = (
    "Sumi",
    "H264_MAE_Style",
    "H264_WebRTC_GCC",
    "GRACE_WebRTC",
    "Native",
    "PHT_v3_k5_AdaptiveSuffix",
)
SUMI = BI
METHODS = (BI, MAE, H264, GRACE, NATIVE, SEQ)
HEAD = "high_headroom_8mbps"
HEAD_VIDEOS = ("ReadySteadyGo", "Beauty", "mae_lecture", "Jockey", "Bosphorus", "HoneyBee")
SIZES = {"blind24": 72, "main24": 72, "holdout24": 72, "exp5": 54, HEAD: 6}
# Three Swift files have different names and raw formatting but duplicate
# standardized traces from the first two sets. Take the three distinct
# remaining train_b windows closest to the original N8 range (0.5--2.8 Mb/s)
# and match in ascending order of mean rate. The last one averages 2.838 Mb/s.
REPLACEMENTS = {"train_b180": "train_b108", "train_b63": "train_b159", "train_b40": "train_b0"}
CONDITIONS = (
    "split",
    "group",
    "scenario",
    "video",
    "video_path",
    "trace_path",
    "constant_mbps",
    "initial_mbps",
    "rtt_ms",
    "jitter_ms",
    "delay_ms",
    "queue_ms",
    "loss_pct",
    "burst_loss",
    "phase_offset_s",
    "burst_cross_traffic",
)


def read(path):
    return json.loads(path.read_bytes())


def baseline_root(split):
    if split == "blind24":
        return ART / "rtc_eval_v3_blind/runs"
    return ART / "rtc_eval_v3_overlap" / split


def repair_blind_jobs(jobs):
    """Retain all 21 unique traces and replace the full three-clip N8 groups."""
    from benchmarks.build_dynamic_network_suite import (
        SWIFT_ROOT,
        TEST_DIR,
        TRACES_DIR,
        BandwidthTrace,
        _audit_trace,
        _write_standard_trace,
    )

    prefix = "N8_shared_uplink_"
    for old, new in REPLACEMENTS.items():
        group = [j for j in jobs if j["scenario"] == prefix + old]
        if len(group) != 3:
            raise ValueError(f"Unexpected blind manifest for {old}")
        path = OUT / "traces" / (prefix + new)
        if path.exists():
            stats = _audit_trace(path)
        else:
            trace = BandwidthTrace.from_swift(TEST_DIR / new, SWIFT_ROOT)
            stats = _write_standard_trace(path, trace.times, trace.mbps, source=new)
        if not stats or not 0.5 <= stats["mean_mbps"] <= 2.84:
            raise ValueError(f"Invalid replacement for {old}")
        rate = stats["mean_mbps"]
        for j in group:
            j.update(
                scenario=path.name,
                group=f"{path.name}/{j['video']}",
                trace_path=str(path),
                trace_cv=stats["cv"],
                trace_mean_mbps=rate,
                constant_mbps=rate,
                initial_mbps=max(0.8, rate),
            )
    prior = [p for d in ("test", "calibration") for p in (TRACES_DIR / d).iterdir() if p.is_file()]
    blind = {Path(j["trace_path"]) for j in jobs}
    if len(blind) != 24:
        raise ValueError("Expected 24 blind traces")
    check_trace_windows(prior, blind, SWIFT_ROOT)


def check_trace_windows(prior, blind, swift_root):
    """Check what the rate controller replays, independently of file identity."""
    from sumi.network import BandwidthTrace

    seen = {}
    for path in [*prior, *sorted(blind)]:
        trace = BandwidthTrace.from_swift(path, swift_root)
        window = tuple(trace.rate_and_boundary(i / 100)[0] for i in range(1000))
        if window in seen and path in blind:
            raise ValueError(f"Repeated 10 s replay: {path} and {seen[window]}")
        seen[window] = path


def frozen_jobs(split):
    if split == HEAD:
        cohort = read(ART / "dynamic_streaming_eval/manifests/video_cohorts.json")["streaming_test"]
        vmap = {r["name"]: r["path"] for r in cohort if r["name"] in HEAD_VIDEOS}
        jobs = [
            {
                "split": HEAD,
                "group": f"wired_8mbps_15ms/{v}",
                "scenario": "wired_8mbps_15ms",
                "video": v,
                "video_path": vmap[v],
                "trace_path": None,
                "constant_mbps": 8.0,
                "initial_mbps": 6.0,
                "rtt_ms": 15.0,
                "jitter_ms": 1.0,
                "delay_ms": 150,
                "queue_ms": 80.0,
                "loss_pct": 0.0,
                "burst_loss": None,
                "phase_offset_s": 0.0,
                "burst_cross_traffic": None,
            }
            for v in HEAD_VIDEOS
        ]
    elif split == "blind24":
        manifest = read(baseline_root(split).parent / "v3_blind24_summary.json")
        jobs = [
            read(baseline_root(split) / b["group"] / MAE / "job.json") for b in manifest["blocks"]
        ]
        repair_blind_jobs(jobs)
    else:
        blocks = read(ART / "rtc_eval_v3_overlap/canonical_198_blocks.json")[split]
        jobs = [dict(b, split=split) for b in blocks]
    if (
        len({j["group"] for j in jobs}) != len(jobs)
        or len(jobs) != SIZES[split]
        or any(j["split"] != split for j in jobs)
    ):
        raise ValueError(f"Unexpected groups for {split}")
    return jobs


def output_dir(job):
    return OUT / job["split"] / job["group"] / job["method"]


def session_dir(job, method):
    """Use PyAV for RGB conversion throughout; run Sumi, Native (leaky-bucket), and Seq freshly.

    Verified external baseline archives (MAE, H.264/GCC, GRACE) may be reused across splits
    other than the 8 Mb/s high-headroom test; Sumi, Native, and Sumi-Seq always write to OUT.
    """
    split, group = job["split"], job["group"]
    if split != HEAD and method not in (BI, NATIVE, SEQ):
        original = baseline_root(split) / group / method
        if (original / "summary.json").is_file():
            return original
    return output_dir(dict(job, method=method))


def check_session(folder, job, method):
    actual = read(folder / "job.json")
    fields = (*CONDITIONS, "seed_idx") if job["split"] == "exp5" else CONDITIONS
    diff = [k for k in fields if actual[k] != job[k]]
    if diff or actual["method"] != method:
        raise ValueError(f"Mismatched job {folder}: {diff}")
    s = read(folder / "summary.json")
    valid = (
        s["method"] == method
        and s["video"] == job["video"]
        and s["scenario"] == job["scenario"]
        and s["frames"] == 300
        and s["delay_ms"] == job["delay_ms"] == 150
        and s["tx_rc"] == s["rx_rc"] == 0
        and s["audit_zero_reads"]
        and s["mean_vmaf"] is not None
        and s["qoe"] is not None
    )
    if not valid:
        raise ValueError(f"Invalid playback or receiver audit in {folder}")
    return s


def missing_jobs(splits):
    rng = random.Random(20261224)
    todo = []
    for split in splits:
        jobs = frozen_jobs(split)
        rng.shuffle(jobs)
        counts = Counter()
        for j in jobs:
            methods = list(METHODS)
            rng.shuffle(methods)
            for m in methods:
                folder = session_dir(j, m)
                if (folder / "summary.json").is_file():
                    check_session(folder, j, m)
                else:
                    counts[m] += 1
                    todo.append(dict(j, method=m, profile=f"bi_matched_{split}"))
        print(f"{split}: {len(jobs)} blocks, missing {dict(counts)}", flush=True)
    return todo


def run(todo):
    from importlib.util import find_spec

    from benchmarks import run_rtc_v3_overlap_eval as v3

    if find_spec("cv2") is not None:
        raise RuntimeError(
            "Use the project .venv for PyAV scoring and SUMI_NATIVE_PYTHON for workers."
        )
    for j in todo:
        spec = v3.p2v.METHOD_SPECS[j["method"]]
        j.update(runner=spec["runner"], codec_key=spec.get("codec_key", spec.get("h264_kind")))
    paths = {j["video"]: Path(j["video_path"]) for j in todo}
    v3.execute_todo_jobs(
        todo,
        folder_fn=output_dir,
        videos={name: v3.suite.read_prepared(path) for name, path in paths.items()},
        cal_manifest=read(v3.p2v.FROZEN_CAL_MANIFEST),
        max_clean_enc_ms=30.0,
        prefix="bi-matched-",
        cpu_workers=2,
    )
    for j in todo:
        check_session(output_dir(j), j, j["method"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="run missing sessions")
    parser.add_argument("--splits", nargs="+", choices=list(SIZES), default=list(SIZES))
    args = parser.parse_args()
    todo = missing_jobs(dict.fromkeys(args.splits))
    print(f"{len(todo)} sessions to complete.", flush=True)
    if todo and args.run:
        run(todo)
        print(f"Checked {len(todo)} new sessions.", flush=True)


if __name__ == "__main__":
    main()
