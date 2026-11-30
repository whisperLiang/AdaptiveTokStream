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
    return p.parse_args()


def run(args):
    plan = json.loads(args.pairs.read_bytes())
    args.case = sorted({sample["case"] for sample in plan["conditions"]})
    args.video = None
    args.psnr_only = False
    matrix = Matrix(args)
    grouped = defaultdict(list)
    for sample in plan["conditions"]:
        grouped[sample["case"], sample["video"], sample["mode"]].append(sample)
    failures = []
    for (case, video, mode), samples in grouped.items():
        prior = matrix.priors / f"{case}.json"
        source = args.sources / "long" / video
        scenarios = [(mode, s["policy"], s["trace"], s["seed"], s["delay_ms"]) for s in samples]
        try:
            matrix._replay_batch(case, "dynamic", source, prior, mode, scenarios)
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
            failures.append({"case": case, "source": video, "mode": mode, "error": str(error)})
    write_json(args.results / "manifests/formal_dynamic_failures.json", failures)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(run(arguments()))
