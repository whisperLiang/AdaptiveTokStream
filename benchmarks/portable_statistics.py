"""Fit the Train-only QoE scale and analyze complete matched video–trace panels."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import numpy as np
import yaml

from adaptivetokstream.backends.upstream import read_json, sha256
from adaptivetokstream.media import write_json

QUALITY = ("pooled_psnr", "lpips", "dists")
WEIGHTS = {"miss": 1.0, "drop": 0.0, "stall": 0.2, "variation": 0.05, "latency": 0.05}


def display_qoe(stats: dict, calibration: dict, weights: dict) -> float:
    display = stats["actual_displayed_quality"]
    ranges = calibration["ranges"]
    low, high = ranges["pooled_psnr"]
    scores = [(display[key] - ranges[key][0]) / (ranges[key][1] - ranges[key][0]) for key in QUALITY]
    variation = stats["mean_quality_change_db"] / (high - low)
    penalty = (weights["miss"] * stats["deadline_miss_rate"] + weights["drop"] * stats["frame_drop_rate"]
               + weights["stall"] * stats["stall_seconds"] + weights["variation"] * variation
               + weights["latency"] * stats["latency_ms_p50"] / 1000)
    return mean((scores[0], 1 - scores[1], 1 - scores[2])) - penalty


def swift_vod_qoe(
    stats: dict,
    *,
    quality_metric: str = "psnr",
    alpha: float | None = None,
    beta: float = 1.0,
    calibration: dict | None = None,
) -> float:
    """Swift NSDI'22 VOD QoE: Q_d - alpha * R - beta * S_d with dimensionless rebuffer ratio R.

    Parameters
    ----------
    quality_metric:
        - ``"psnr"``: Fidelity VOD QoE using arithmetic mean frame PSNR (dB) if available
          (falling back to ``pooled_psnr``), with ``alpha=40.0`` (10% rebuffer -> -4.0 dB) and ``beta=1.0``.
        - ``"ms_ssim"``: Structural VOD QoE using MS-SSIM in [0, 1], with ``alpha=1.0, beta=1.0``.
        - ``"perceptual"``: Perceptual VOD QoE using (1 - LPIPS) in [0, 1] (or normalized if
          ``calibration`` is given), with ``alpha=1.0, beta=0.5``.
    """
    display = stats["actual_displayed_quality"]
    rebuf_ratio = float(
        stats.get("rebuffer_ratio")
        if stats.get("rebuffer_ratio") is not None
        else stats.get("stall_seconds", 0.0) / max(1e-6, stats.get("frames", 1) / 30.0)
    )
    if quality_metric == "psnr":
        q_d = float(display.get("mean_frame_psnr", display["pooled_psnr"]))
        s_d = float(stats.get("mean_quality_change_db", 0.0))
        a = 40.0 if alpha is None else alpha
        return q_d - a * rebuf_ratio - beta * s_d
    if quality_metric == "ms_ssim":
        q_d = float(display.get("ms_ssim", 0.0))
        s_d = float(stats.get("mean_quality_change_db", 0.0)) / 40.0
        a = 1.0 if alpha is None else alpha
        return q_d - a * rebuf_ratio - beta * s_d
    if quality_metric == "perceptual":
        lpips = float(display.get("lpips", 0.5))
        if calibration is not None and "lpips" in calibration.get("ranges", {}):
            lo, hi = calibration["ranges"]["lpips"]
            q_d = 1.0 - (lpips - lo) / max(1e-6, hi - lo)
            p_lo, p_hi = calibration["ranges"]["pooled_psnr"]
            s_d = float(stats.get("mean_quality_change_db", 0.0)) / max(1e-6, p_hi - p_lo)
        else:
            q_d = 1.0 - lpips
            s_d = float(stats.get("mean_quality_change_db", 0.0)) / 40.0
        a = 1.0 if alpha is None else alpha
        return q_d - a * rebuf_ratio - (0.5 if beta == 1.0 else beta) * s_d
    raise ValueError(f"unsupported Swift VOD quality_metric: {quality_metric}")


def live_display_qoe(
    stats: dict,
    calibration: dict,
    *,
    target_sla_ms: float = 500.0,
    quality_mode: str = "perceptual",
    weights: dict[str, float] | None = None,
) -> float:
    """Duration-invariant Live QoE using dimensionless freeze_ratio and excess latency over SLA."""
    w = weights or {"miss": 1.0, "freeze": 1.0, "variation": 0.05, "latency": 0.15}
    display = stats["actual_displayed_quality"]
    ranges = calibration["ranges"]
    low, high = ranges["pooled_psnr"]
    psnr_norm = (display["pooled_psnr"] - low) / max(1e-6, high - low)
    if quality_mode == "fidelity":
        q_disp = 0.5 * psnr_norm + 0.5 * float(display.get("ms_ssim", 0.0))
    else:
        lpips_norm = (display["lpips"] - ranges["lpips"][0]) / max(1e-6, ranges["lpips"][1] - ranges["lpips"][0])
        dists_norm = (display["dists"] - ranges["dists"][0]) / max(1e-6, ranges["dists"][1] - ranges["dists"][0])
        q_disp = mean((psnr_norm, 1.0 - lpips_norm, 1.0 - dists_norm))
    variation = float(stats.get("mean_quality_change_db", 0.0)) / max(1e-6, high - low)
    lat_excess = max(0.0, (float(stats.get("latency_ms_p95", 0.0)) - target_sla_ms) / max(1.0, target_sla_ms))
    penalty = (
        w["miss"] * float(stats.get("deadline_miss_rate", 0.0))
        + w["freeze"] * float(stats.get("freeze_ratio", 0.0))
        + w["variation"] * variation
        + w["latency"] * lat_excess
    )
    return q_disp - penalty


def crossed_bootstrap(deltas: np.ndarray, *, samples: int = 10000, seed: int = 272026) -> dict:
    """Aggregate paired seeds, then resample the independent video and trace axes."""
    if deltas.ndim != 3 or min(deltas.shape[:2]) < 2 or not deltas.shape[2] or not np.isfinite(deltas).all():
        raise ValueError("crossed bootstrap requires complete crossed observations with two independent levels per axis")
    if samples < 1:
        raise ValueError("bootstrap sample count must be positive")
    grid = deltas.mean(axis=2)
    rng = np.random.default_rng(seed)
    v, t = grid.shape
    video_counts = rng.multinomial(v, np.full(v, 1 / v), size=samples) / v
    trace_counts = rng.multinomial(t, np.full(t, 1 / t), size=samples) / t
    sampled_means = ((video_counts @ grid) * trace_counts).sum(axis=1)
    return {"videos": v, "traces": t, "pairs": grid.size, "seeds_per_pair": deltas.shape[2],
            "mean": float(grid.mean()), "median": float(np.median(grid)), "std": float(grid.std(ddof=1)),
            "ci_95": np.percentile(sampled_means, [2.5, 97.5]).tolist(),
            "paired_win_fraction": float(np.mean(grid > 0)), "worst_case": float(np.min(grid)),
            "bootstrap_samples": samples, "seed": seed}


def _freeze(args):
    manifest = read_json(args.cohort)
    if manifest["cohort"] != "calibration":
        raise ValueError("QoE scale fitting requires the Train Calibration manifest")
    videos = set(manifest["videos"])
    with args.table.open(newline="") as source:
        rows = list(csv.DictReader(source))
    if not rows or any(row["video"] not in videos or not row["origin"].startswith("perceptual-calibration") for row in rows):
        raise ValueError("all QoE observations must have audited Train provenance")
    observations = np.array([[float(row[key]) for key in QUALITY] for row in rows])
    ranges = np.percentile(observations, [10, 90], axis=0).T
    if not np.isfinite(ranges).all() or np.any(ranges[:, 1] <= ranges[:, 0]):
        raise ValueError("QoE scales require finite and nonconstant Train observations")
    write_json(args.output, {"cohort": "train", "observations": len(rows), "videos": sorted({r["video"] for r in rows}),
                             "train_table_sha256": sha256(args.table), "cohort_manifest_sha256": sha256(args.cohort),
                             "normalization": "unclipped Train P10–P90", "ranges": dict(zip(QUALITY, ranges.tolist())),
                             "quality_component": "mean of the three normalized quality metrics",
                             "display_variation": "mean absolute PSNR step divided by Train PSNR span",
                             "weights": WEIGHTS, "sensitivity": [{**WEIGHTS, "miss": 0.5, "drop": 0.5},
                                                                    {**WEIGHTS, "miss": 2.0}],
                             "latency_unit": "seconds at P50", "validation_inputs": 0})


def _score(args):
    calibration = read_json(args.qoe)
    document = read_json(args.comparison)
    progressive, atomic = (document["display"][mode] for mode in ("progressive", "atomic"))
    weights = [calibration["weights"], *calibration["sensitivity"]]
    effects = [display_qoe(progressive, calibration, w) - display_qoe(atomic, calibration, w) for w in weights]
    write_json(args.output, {"scope": "fixed Live display replay on Train", "calibration_sha256": sha256(args.qoe),
                             "primary_qoe_difference": effects[0], "sensitivity_differences": effects[1:]})


def _paired(args):
    plan = yaml.safe_load(args.plan.read_bytes())["formal_statistical_plan"]
    with args.pairs.open(newline="") as source:
        rows = list(csv.DictReader(source))
    videos, traces, seeds = (sorted({row[key] for row in rows}) for key in ("video", "trace", "seed"))
    shape = len(videos), len(traces), len(seeds)
    counts = {"videos": shape[0], "traces": shape[1], "seeds_per_pair": shape[2], "rows": len(rows)}
    index = {(row["video"], row["trace"], row["seed"]): row for row in rows}
    sufficient = (shape[0] >= plan["minimum_independent_validation_videos"]
                  and shape[1] >= plan["minimum_independent_validation_traces"])
    complete = len(index) == len(rows) == shape[0] * shape[1] * shape[2]
    failures = sum(row["status"] != "PASS" for row in rows)
    if not sufficient or not complete or failures:
        write_json(args.output, {"status": "BLOCKED", **counts, "failed_rows": failures,
                                 "sufficient_independent_levels": sufficient, "complete_panel": complete})
        return
    deltas = np.array([[[float(index[v, t, s]["candidate_qoe"]) - float(index[v, t, s]["control_qoe"])
                        for s in seeds] for t in traces] for v in videos])
    write_json(args.output, {"status": "MEASURED", **crossed_bootstrap(deltas, samples=plan["paired_crossed_bootstrap_replicates"]),
                             "pairs_sha256": sha256(args.pairs), "plan_sha256": sha256(args.plan)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze")
    freeze.set_defaults(run=_freeze)
    for name in ("table", "cohort", "output"):
        freeze.add_argument(f"--{name}", type=Path, required=True)
    score = commands.add_parser("score-availability")
    score.set_defaults(run=_score)
    for name in ("qoe", "comparison", "output"):
        score.add_argument(f"--{name}", type=Path, required=True)
    analyze = commands.add_parser("paired")
    analyze.set_defaults(run=_paired)
    for name in ("pairs", "plan", "output"):
        analyze.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
