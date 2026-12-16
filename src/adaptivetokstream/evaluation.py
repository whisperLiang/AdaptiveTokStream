"""Evaluate actual displayed pixels and retain the complete source timeline."""

from __future__ import annotations

import json
from itertools import pairwise
from math import isfinite
from pathlib import Path
from typing import Any

import av
import numpy as np

from .media import TIME_BASE, PreparedVideo, write_json
from .metrics import QualityMetrics, aggregate_quality
from .profiling import write_csv


def evaluate_reconstruction(video: PreparedVideo, reconstruction: Path, log: Path | None, output: Path,
                            *, device: str, perceptual: bool) -> dict[str, Any]:
    playback, display = _display_log(log, len(video.pts_us))
    metrics = QualityMetrics(device, perceptual)
    rows = _scan_video(video, reconstruction, metrics, display)
    summary = _summarize_display(rows)
    if display:
        summary.update(_qoe_metrics(playback, display, len(rows)))
    csv_rows = [{k: v for k, v in row.items() if k != "quality"} | row["quality"] for row in rows]
    write_csv(output / "display_metrics.csv", csv_rows)
    write_json(output / "evaluation.json", summary)
    return summary


def _display_log(log: Path | None, frames: int) -> tuple[dict, list[dict]]:
    playback = json.loads(log.read_bytes()) if log is not None else {}
    if "receiver" in playback and "playback" not in playback:
        playback = playback["receiver"]
    display = playback.get("playback", [])
    if display and len(display) != frames:
        raise ValueError("playback log does not cover the source PTS")
    return playback, display


def _summarize_display(rows):
    timely = [row["quality"] for row in rows if row["on_time"]]
    changes = [abs(a["quality"]["psnr"] - b["quality"]["psnr"]) for a, b in pairwise(rows)]
    return {
        "frames": len(rows), "on_time_frames": len(timely),
        "actual_displayed_quality": aggregate_quality(row["quality"] for row in rows),
        "conditional_on_time_quality": aggregate_quality(timely),
        "mean_quality_change_db": float(np.mean(changes)) if changes else 0.0,
    }


def _scan_video(video, reconstruction, metrics, display):
    rows = []
    with av.open(str(reconstruction)) as container:
        stream = container.streams.video[0]
        for i, frame in enumerate(container.decode(stream)):
            if i >= len(video.pts_us):
                raise ValueError("reconstruction contains extra real or padded frames")
            pts = round(frame.pts * frame.time_base / TIME_BASE)
            if pts != video.pts_us[i] or (frame.width, frame.height) != (video.width, video.height):
                raise ValueError(f"reconstruction geometry or PTS mismatch at source frame {i}")
            rgb = frame.to_ndarray(format="rgb24").transpose(2, 0, 1).copy()[None]
            quality = metrics.frames(video.frames[i:i + 1], rgb)[0]
            on_time = not display or bool(display[i]["stage"] and not display[i]["missed"])
            rows.append({"frame": i, "pts_us": pts, "on_time": on_time, "quality": quality})
    if len(rows) != len(video.pts_us):
        raise ValueError("reconstruction does not cover the full source timeline")
    return rows


def _stall_events(display: list[dict], threshold_s: float = 0.2) -> int:
    events = 0
    run_s = 0.0
    for row in display:
        freeze = float(row.get("freeze_seconds", 0.0))
        if freeze > 0:
            run_s += freeze
        elif run_s >= threshold_s:
            events += 1
            run_s = 0.0
        else:
            run_s = 0.0
    return events + int(run_s >= threshold_s)


def _qoe_metrics(playback, display, count):
    quality_steps = [abs(a["stage"] - b["stage"]) for a, b in pairwise(display)]
    source_start = display[0]["pts_us"]
    delays = [(r["displayed_at"] - (r["pts_us"] - source_start) / 1e6) * 1000 for r in display]
    step_s = (
        (display[1]["pts_us"] - source_start) / 1e6 if count > 1 else 1.0 / 30.0
    )
    source_s = max(step_s, (display[-1]["pts_us"] - source_start) / 1e6 + step_s)
    on_time_fresh = sum(bool(r["stage"] and not r["missed"]) for r in display)
    return {"deadline_miss_rate": playback["deadline_misses"] / count,
            "frame_drop_rate": playback["frame_drops"] / count,
            "stall_seconds": playback["stall_seconds"], "freeze_seconds": playback["freeze_seconds"],
            "rebuffer_ratio": playback["stall_seconds"] / source_s,
            "freeze_ratio": playback["freeze_seconds"] / source_s,
            "playback_fps": on_time_fresh / source_s,
            "stall_events_200ms": _stall_events(display),
            "mean_stage_change": float(np.mean(quality_steps)) if quality_steps else 0.0,
            "latency_ms_p50": float(np.percentile(delays, 50)),
            "latency_ms_p95": float(np.percentile(delays, 95))}


def diagnostic_telemetry(
    report: dict[str, Any],
    display: list[dict[str, Any]],
    *,
    trace_mean_mbps: float | None = None,
) -> dict[str, Any]:
    """Compute the 8 mandatory transport/decode diagnostic telemetry metrics."""
    count = max(1, len(display))
    source_start = display[0]["pts_us"] if display else 0
    step_s = (display[1]["pts_us"] - source_start) / 1e6 if len(display) > 1 else 1.0 / 30.0
    source_s = max(step_s, ((display[-1]["pts_us"] - source_start) / 1e6 + step_s) if display else step_s)

    sender = report.get("sender", {})
    fwd_bytes = int(sender.get("forward_application_bytes", 0))
    actual_sent_mbps = fwd_bytes * 8.0 / source_s / 1e6
    bw_util = (actual_sent_mbps / trace_mean_mbps) if (trace_mean_mbps and trace_mean_mbps > 0) else None

    unique_bytes = max(1, int(report.get("unique_payload_bytes", 0)))
    late_bytes = int(report.get("late_enhancement_bytes", 0))
    dup_bytes = int(report.get("duplicate_payload_bytes", 0))
    wasted_ratio = (late_bytes + dup_bytes) / unique_bytes

    # Approximate base/ref vs enhancement split from sender_events selected_stage
    base_bytes = 0
    enh_bytes = 0
    ref_stage_by_unit: dict[int, int] = {}
    for row in display:
        uid = row.get("unit_id")
        if uid is not None and uid not in ref_stage_by_unit:
            ref_stage_by_unit[uid] = max(1, int(row.get("reference_stage") or 1))
    for ev in report.get("sender_events", []):
        if ev.get("kind") == "PACKET_ENQUEUED":
            nbytes = max(0, int(ev.get("end", 0)) - int(ev.get("offset", 0)))
            uid = ev.get("unit")
            sel = int(ev.get("selected_stage", 1))
            ref_s = ref_stage_by_unit.get(uid, 1)
            if sel <= ref_s:
                base_bytes += nbytes
            else:
                enh_bytes += nbytes
    total_enq = max(1, base_bytes + enh_bytes)

    decode_starts = [ev for ev in report.get("events", []) if ev.get("kind") == "DECODE_START"]
    decode_queue_ms = [float(ev["decode_queue_ms"]) for ev in decode_starts if "decode_queue_ms" in ev]
    lazy_hold_ms = [float(ev["lazy_hold_ms"]) for ev in decode_starts if "lazy_hold_ms" in ev]
    gpu_busy_queue_ms = [
        float(ev["gpu_busy_queue_ms"]) for ev in decode_starts if "gpu_busy_queue_ms" in ev
    ]
    render_units = [ev.get("unit") for ev in decode_starts if ev.get("render")]
    commit_units = [ev.get("unit") for ev in decode_starts if not ev.get("render")]
    unique_rendered = len({u for u in render_units if u is not None})
    unique_committed = len({u for u in commit_units if u is not None})
    # Estimate reference wait from PACKET_ARRIVED -> DECODE_START on units with dependency
    first_ready: dict[int, float] = {}
    ref_waits_ms: list[float] = []
    for ev in report.get("events", []):
        if ev.get("kind") == "PACKET_ARRIVED" and ev.get("stage", 0) >= 1:
            uid = ev.get("unit")
            if uid is not None and uid not in first_ready:
                first_ready[uid] = float(ev["time"])
        elif ev.get("kind") == "DECODE_START":
            uid = ev.get("unit")
            if uid in first_ready:
                ref_waits_ms.append(max(0.0, (float(ev["time"]) - first_ready.pop(uid)) * 1000.0))

    hist: dict[str, int] = {}
    for row in display:
        key = str(int(row.get("stage", 0)))
        hist[key] = hist.get(key, 0) + 1
    hist_frac = {k: round(v / count, 4) for k, v in sorted(hist.items(), key=lambda kv: int(kv[0]))}

    return {
        "actual_sent_mbps": round(actual_sent_mbps, 4),
        "bandwidth_utilization": round(bw_util, 4) if bw_util is not None else None,
        "base_ref_bytes_ratio": round(base_bytes / total_enq, 4),
        "enhancement_bytes_ratio": round(enh_bytes / total_enq, 4),
        "wasted_bytes_ratio": round(wasted_ratio, 4),
        "late_enhancement_bytes": late_bytes,
        "reference_wait_ms_mean": round(float(np.mean(ref_waits_ms)), 2) if ref_waits_ms else 0.0,
        "reference_wait_ms_p95": round(float(np.percentile(ref_waits_ms, 95)), 2) if ref_waits_ms else 0.0,
        "gpu_decode_queue_ms_mean": round(float(np.mean(decode_queue_ms)), 2) if decode_queue_ms else 0.0,
        "gpu_decode_queue_ms_p95": round(float(np.percentile(decode_queue_ms, 95)), 2) if decode_queue_ms else 0.0,
        "lazy_hold_ms_mean": round(float(np.mean(lazy_hold_ms)), 2) if lazy_hold_ms else 0.0,
        "gpu_busy_queue_ms_mean": round(float(np.mean(gpu_busy_queue_ms)), 2) if gpu_busy_queue_ms else 0.0,
        "gpu_busy_queue_ms_p95": round(float(np.percentile(gpu_busy_queue_ms, 95)), 2) if gpu_busy_queue_ms else 0.0,
        "renders_per_unit_mean": round(len(render_units) / unique_rendered, 3) if unique_rendered else 0.0,
        "commits_per_unit_mean": round(len(commit_units) / unique_committed, 3) if unique_committed else 0.0,
        "displayed_stage_histogram": hist_frac,
    }


def _rate_frontier(samples: list[tuple[float, float]], lower_is_better: bool) -> list[tuple[float, float]]:
    best_rate: dict[float, float] = {}
    for rate, quality in samples:
        if rate > 0 and isfinite(rate) and isfinite(quality):
            q = -quality if lower_is_better else quality
            best_rate[q] = min(rate, best_rate.get(q, rate))
    non_dominated = []
    best = float("inf")
    for q, rate in sorted(best_rate.items(), reverse=True):
        if rate < best:
            non_dominated.append((q, rate))
            best = rate
    return list(reversed(non_dominated))

def bdrate(anchor: list[tuple[float, float]], candidate: list[tuple[float, float]],
           *, lower_is_better: bool = False) -> dict:
    """Log-rate integration over the overlapping observed quality range."""
    from scipy.interpolate import PchipInterpolator

    a = _rate_frontier(anchor, lower_is_better)
    b = _rate_frontier(candidate, lower_is_better)
    if min(len(a), len(b)) < 4:
        return {"status": "N/A", "reason": "fewer than four distinct non-dominated points"}
    low, high = max(a[0][0], b[0][0]), min(a[-1][0], b[-1][0])
    if low >= high:
        return {"status": "N/A", "reason": "no shared observed quality interval"}
    interpolants = [PchipInterpolator([q for q, _ in c], [np.log(r) for _, r in c])
                    for c in (a, b)]
    a_spline, b_spline = interpolants
    aa = float(a_spline.integrate(low, high))
    bb = float(b_spline.integrate(low, high))
    at = (low + high) / 2
    anchor_rate, candidate_rate = float(np.exp(a_spline(at))), float(np.exp(b_spline(at)))
    return {"status": "PASS", "overlap": [-high, -low] if lower_is_better else [low, high],
            "bd_rate_percent": float(100 * np.expm1((bb - aa) / (high - low))),
            "equal_quality": -at if lower_is_better else at,
            "anchor_rate": anchor_rate, "candidate_rate": candidate_rate,
            "equal_quality_rate_ratio": candidate_rate / anchor_rate}
