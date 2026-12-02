"""Run the predeclared paired display-quality slice on both frozen long clips."""

import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path

from run_matrix import ROOT, Matrix

from adaptivetokstream.media import write_json


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--environment", type=Path, required=True)
    p.add_argument("--sources", type=Path, required=True)
    p.add_argument("--artifacts", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--plan", type=Path, default=ROOT / "configs/experiments/unified.yaml")
    p.add_argument("--warmup-train", type=Path)
    p.add_argument("--case", nargs="+")
    p.add_argument("--psnr-only", action="store_true")
    return p.parse_args()


def run(args):
    plan = json.loads(args.pairs.read_bytes())
    args.case = args.case or sorted({sample["case"] for sample in plan["conditions"]})
    args.video = None
    matrix = Matrix(args)
    for field in ("rtt_ms", "initial_estimate_mbps"):
        if field in plan and plan[field] != matrix.plan["dynamics"][field]:
            raise ValueError(f"frozen replay plan requires {field}={plan[field]}")
    grouped = defaultdict(list)
    for sample in plan["conditions"]:
        if sample["case"] in args.case:
            grouped[sample["case"], sample["video"], sample["mode"], sample.get("phase", "dynamic")].append(sample)
    failures = []
    for (case, video, mode, phase), samples in grouped.items():
        prior = matrix.priors / f"{case}.json"
        source = args.sources / "long" / video
        scenarios = [(mode, s["policy"], s["trace"], s["seed"], s["delay_ms"]) for s in samples]
        try:
            warmup = args.warmup_train if mode == "live" else None
            matrix._replay_batch(case, phase, source, prior, mode, scenarios, warmup_train=warmup)
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
            failures.append({"case": case, "source": video, "mode": mode, "phase": phase, "error": str(error)})
    write_json(args.artifacts / f"{args.pairs.stem}-failures.json", failures)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(run(arguments()))
