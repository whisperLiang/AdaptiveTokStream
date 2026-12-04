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
            "freeze_ratio": playback["freeze_seconds"] / source_s,
            "playback_fps": on_time_fresh / source_s,
            "stall_events_200ms": _stall_events(display),
            "mean_stage_change": float(np.mean(quality_steps)) if quality_steps else 0.0,
            "latency_ms_p50": float(np.percentile(delays, 50)),
            "latency_ms_p95": float(np.percentile(delays, 95))}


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
