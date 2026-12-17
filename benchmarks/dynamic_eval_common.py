"""Shared fast VMAF/perceptual evaluation, replay helper, and metric summarization for E2-E5."""

from __future__ import annotations

import concurrent.futures
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from adaptivetokstream.evaluation import _qoe_metrics, _summarize_display
from adaptivetokstream.media import PreparedVideo
from adaptivetokstream.metrics import QualityMetrics, _resolve_vmaf_binary, _write_yuv420p

REF_YUV_CACHE = Path("/dev/shm/ats_vmaf_refs")
_VMAF_EXEC = concurrent.futures.ThreadPoolExecutor(max_workers=4)


def cached_ref_yuv(video: PreparedVideo, label: str | None = None) -> Path:
    REF_YUV_CACHE.mkdir(parents=True, exist_ok=True)
    name = label or video.path.name
    n = len(video.pts_us)
    ref_path = REF_YUV_CACHE / f"{name}_{n}_{video.width}x{video.height}.yuv"
    if not ref_path.is_file():
        tmp = ref_path.with_suffix(".tmp.yuv")
        _write_yuv420p(np.asarray(video.frames[:n]), tmp)
        tmp.replace(ref_path)
    return ref_path


def compute_vmaf_cached(ref_yuv: Path, rec_rgb: np.ndarray, *, threads: int = 8) -> list[float]:
    binary = _resolve_vmaf_binary()
    if binary is None:
        return []
    _, _, h, w = rec_rgb.shape
    shm_ok = Path("/dev/shm").is_dir() and shutil.disk_usage("/dev/shm").free >= 4 * 1024**3
    with tempfile.TemporaryDirectory(prefix="ats-vmaf-", dir="/dev/shm" if shm_ok else None) as scratch:
        dis = Path(scratch) / "dis.yuv"
        out_j = Path(scratch) / "out.json"
        _write_yuv420p(rec_rgb, dis)
        subprocess.run(
            [binary, "-r", str(ref_yuv), "-d", str(dis), "-w", str(w), "-h", str(h),
             "-p", "420", "-b", "8", "--threads", str(threads), "--json", "-o", str(out_j)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        frames = json.loads(out_j.read_bytes())["frames"]
        return [float(f["metrics"]["vmaf"]) for f in frames]


def score_displayed_timeline(
    video: PreparedVideo,
    displayed_frames: list[np.ndarray],
    report: dict[str, Any],
    metrics: QualityMetrics | None,
    *,
    ref_yuv: Path | None = None,
    compute_vmaf_flag: bool = True,
    vmaf_threads: int = 8,
    save_vmaf_series: bool = False,
) -> dict[str, Any]:
    """Compute exact playback VMAF, PSNR, MS-SSIM, LPIPS, latency percentiles, and byte ledger."""
    n = len(video.pts_us)
    assert len(displayed_frames) == n, f"expected {n} displayed frames, got {len(displayed_frames)}"
    rec_arr = np.stack([np.ascontiguousarray(f.transpose(2, 0, 1) if f.shape[-1] == 3 and f.shape[0] != 3 else f) for f in displayed_frames])
    ref_arr = np.asarray(video.frames[:n])

    # Overlap CPU VMAF calculation directly with GPU LPIPS + MS-SSIM computation
    ryuv = ref_yuv or cached_ref_yuv(video, f"{video.path.name}_{n}f")
    vmaf_fut = _VMAF_EXEC.submit(compute_vmaf_cached, ryuv, rec_arr, threads=vmaf_threads) if compute_vmaf_flag else None

    q_records: list[dict[str, Any]] = []
    display = report["playback"]
    if metrics is not None:
        q_all = metrics.frames(ref_arr, rec_arr)
        for idx, q in enumerate(q_all):
            q_records.append({
                "frame": idx,
                "pts_us": video.pts_us[idx],
                "on_time": bool(display[idx]["stage"] and not display[idx]["missed"]),
                "quality": q,
            })
    else:
        for idx in range(n):
            mse = float(np.mean((ref_arr[idx].astype(np.float64) / 255.0 - rec_arr[idx].astype(np.float64) / 255.0) ** 2))
            q_records.append({
                "frame": idx,
                "pts_us": video.pts_us[idx],
                "on_time": bool(display[idx]["stage"] and not display[idx]["missed"]),
                "quality": {"mse": mse, "psnr": -10.0 * np.log10(max(mse, 1e-12))},
            })

    vmaf_vals: list[float] = []
    if vmaf_fut is not None:
        vmaf_vals = vmaf_fut.result()
        for rec, vm in zip(q_records, vmaf_vals, strict=True):
            rec["quality"]["vmaf"] = vm

    disp_summary = _summarize_display(q_records)
    qoe_stats = _qoe_metrics(report, display, n)
    act_q = disp_summary["actual_displayed_quality"]

    source_start = display[0]["pts_us"]
    step_s = (display[1]["pts_us"] - source_start) / 1e6 if n > 1 else 1.0 / 30.0
    source_s = max(step_s, (display[-1]["pts_us"] - source_start) / 1e6 + step_s)
    delays_ms = np.array([(r["displayed_at"] - (r["pts_us"] - source_start) / 1e6) * 1000.0 for r in display], dtype=np.float64)
    psnrs = np.array([r["quality"]["psnr"] for r in q_records], dtype=np.float64)

    sender = report.get("sender", {})
    fwd_app_bytes = int(sender.get("forward_application_bytes", 0))
    used_bytes = int(report.get("used_for_playback_bytes", 0))
    unique_payload = int(report.get("unique_payload_bytes", 0))
    late_bytes = int(report.get("late_enhancement_bytes", 0))
    dup_bytes = int(report.get("duplicate_payload_bytes", 0))

    # Stall ratio: consecutive missed/freeze spans >= 200ms in live, or actual stall_seconds in vod
    if report.get("mode") == "vod":
        stall_ratio = float(qoe_stats["rebuffer_ratio"])
    else:
        stall_s = 0.0
        run_s = 0.0
        for row in display:
            fz = float(row.get("freeze_seconds", 0.0))
            if fz > 0:
                run_s += fz
            else:
                if run_s >= 0.2:
                    stall_s += run_s
                run_s = 0.0
        if run_s >= 0.2:
            stall_s += run_s
        stall_ratio = stall_s / source_s

    stages = [int(r["stage"]) for r in display if r["stage"] > 0]
    stage_hist = {str(s): stages.count(s) for s in sorted(set(stages))}

    out: dict[str, Any] = {
        "frames": n,
        "on_time_frames": int(disp_summary["on_time_frames"]),
        "playback_fps": round(float(qoe_stats["playback_fps"]), 3),
        "deadline_miss_rate": round(float(qoe_stats["deadline_miss_rate"]), 5),
        "freeze_ratio": round(float(qoe_stats["freeze_ratio"]), 5),
        "stall_ratio": round(float(stall_ratio), 5),
        "stall_events_200ms": int(qoe_stats["stall_events_200ms"]),
        "mean_psnr_db": round(float(act_q["mean_frame_psnr"]), 4),
        "pooled_psnr_db": round(float(act_q["pooled_psnr"]), 4),
        "ms_ssim": round(float(act_q.get("ms_ssim", 0.0)), 5),
        "lpips": round(float(act_q.get("lpips", 0.0)), 5),
        "mean_vmaf": round(float(np.mean(vmaf_vals)), 3) if vmaf_vals else None,
        "worst10_vmaf": round(float(np.percentile(vmaf_vals, 10)), 3) if vmaf_vals else None,
        "worst10_psnr": round(float(np.percentile(psnrs, 10)), 3),
        "mean_quality_change_db": round(float(disp_summary["mean_quality_change_db"]), 4),
        "latency_p50_ms": round(float(np.percentile(delays_ms, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(delays_ms, 95)), 2),
        "latency_p99_ms": round(float(np.percentile(delays_ms, 99)), 2),
        "forward_application_bytes": fwd_app_bytes,
        "reverse_application_bytes": int(sender.get("reverse_application_bytes", 0)),
        "codec_payload_bytes": int(sender.get("codec_payload_bytes", unique_payload)),
        "control_and_framing_bytes": int(sender.get("forward_control_bytes", 0)) + int(sender.get("data_framing_bytes", 0)),
        "used_for_playback_bytes": used_bytes,
        "wasted_bytes": int(late_bytes + dup_bytes + max(0, unique_payload - used_bytes)),
        "eta_useful": round(used_bytes / max(1, fwd_app_bytes), 5),
        "actual_sent_mbps": round(fwd_app_bytes * 8.0 / source_s / 1e6, 4),
        "scheduler": report.get("scheduler", {}),
        "stage_hist": stage_hist,
    }
    if save_vmaf_series:
        out["vmaf_per_frame"] = [round(float(x), 3) for x in vmaf_vals]
        out["psnr_per_frame"] = [round(float(x), 3) for x in psnrs]
        out["stage_per_frame"] = [int(r["stage"]) for r in display]
        out["delay_per_frame_ms"] = [round(float(x), 2) for x in delays_ms]
        out["missed_per_frame"] = [bool(r["missed"]) for r in display]
    return out


def frozen_auxiliary_qoe(row: dict[str, Any], cal: dict[str, Any]) -> float:
    """Compute frozen auxiliary linear QoE: q_norm - alpha * SR - beta * S - gamma * DMR."""
    w = cal["qoe_weights_frozen"]
    norm = cal["normalization_p10_p90"]
    if row.get("mean_vmaf") is not None:
        lo, hi = norm["vmaf"]
        q_norm = (float(row["mean_vmaf"]) - lo) / max(1e-6, hi - lo)
    else:
        lo, hi = norm["psnr"]
        q_norm = (float(row["mean_psnr_db"]) - lo) / max(1e-6, hi - lo)
    smooth = float(row.get("mean_quality_change_db", 0.0)) / 10.0
    sr = float(row.get("stall_ratio", 0.0))
    dmr = float(row.get("deadline_miss_rate", 0.0))
    return round(q_norm - w["alpha_stall"] * sr - w["beta_smooth"] * smooth - w["gamma_dmr"] * dmr, 5)
