"""Swift-style network responsiveness (R_ta / R_th) evaluator over 250s step traces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from adaptivetokstream.media import write_json


def compute_responsiveness(
    timestamps_s: list[float],
    bitrates_mbps: list[float],
    *,
    step_time_s: float,
    pre_window_s: float = 20.0,
    post_window_s: float = 40.0,
    tol_fraction: float = 0.15,
) -> dict[str, float]:
    """Compute time-to-adapt (R_ta, seconds) and post-step throughput efficiency (R_th).

    Measures how fast delivered bitrate converges within ``tol_fraction`` of its new
    steady-state level after a bandwidth step at ``step_time_s``.
    """
    t = np.asarray(timestamps_s, dtype=np.float64)
    b = np.asarray(bitrates_mbps, dtype=np.float64)
    post_mask = (t >= step_time_s) & (t <= step_time_s + post_window_s)
    steady_mask = (t >= step_time_s + post_window_s * 0.5) & (t <= step_time_s + post_window_s)
    if not np.any(post_mask) or not np.any(steady_mask):
        return {"r_ta_s": float("nan"), "r_th_mbps": float("nan"), "steady_mbps": float("nan")}
    steady = float(np.median(b[steady_mask]))
    lo, hi = steady * (1.0 - tol_fraction), steady * (1.0 + tol_fraction)
    post_t, post_b = t[post_mask], b[post_mask]
    r_ta = post_window_s
    for idx in range(len(post_t)):
        if lo <= post_b[idx] <= hi:
            r_ta = float(post_t[idx] - step_time_s)
            break
    return {
        "r_ta_s": round(r_ta, 3),
        "r_th_mbps": round(float(np.mean(post_b)), 3),
        "steady_mbps": round(steady, 3),
    }


def extract_bitrate_series(simulation_json: Path, bin_seconds: float = 1.0) -> tuple[list[float], list[float]]:
    """Aggregate per-second delivered codec payload Mbps from a simulation report."""
    report = json.loads(simulation_json.read_bytes())
    playback = report.get("playback", [])
    if not playback:
        return [], []
    max_t = max(float(row["displayed_at"]) for row in playback)
    n_bins = max(1, int(np.ceil(max_t / bin_seconds)))
    byte_bins = np.zeros(n_bins, dtype=np.float64)
    for row in playback:
        idx = min(n_bins - 1, max(0, int(float(row["displayed_at"]) / bin_seconds)))
        byte_bins[idx] += float(row.get("received_bytes", 0))
    times = [(i + 0.5) * bin_seconds for i in range(n_bins)]
    mbps = [(byte_bins[i] * 8.0 / bin_seconds / 1e6) for i in range(n_bins)]
    return times, mbps


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulation", type=Path, required=True)
    parser.add_argument("--steps", type=float, nargs="+", default=[50.0, 100.0, 150.0, 200.0])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    times, mbps = extract_bitrate_series(args.simulation)
    results: dict[str, Any] = {
        "simulation": str(args.simulation),
        "steps": {
            f"t={s:.0f}s": compute_responsiveness(times, mbps, step_time_s=s)
            for s in args.steps
        },
    }
    write_json(args.output, results)
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
