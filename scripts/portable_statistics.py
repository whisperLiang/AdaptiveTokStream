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
