"""Count adjacent-stage quality reversals without removing individual samples."""

import argparse
import csv
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

from adaptivetokstream.profiling import write_csv

METRICS = {"psnr": 1, "lpips": -1, "dists": -1}


def audit(path):
    frames = defaultdict(list)
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            frames[row["unit_id"], row["frame_id"]].append(row)
    outcomes = {metric: {"pairs": 0, "reversals": 0, "worst_change": 0.0} for metric in METRICS}
    for subset in frames.values():
        subset.sort(key=lambda r: int(r["stage"]))
        for before, after in pairwise(subset):
            update(outcomes, before, after)
    return outcomes


def update(outcomes, before, after):
    for metric, direction in METRICS.items():
        if metric not in before or metric not in after:
            continue
        change = direction * (float(after[metric]) - float(before[metric]))
        result = outcomes[metric]
        result["pairs"] += 1
        if change < 0:
            result["reversals"] += 1
            result["worst_change"] = min(result["worst_change"], change)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--historical", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = []
    for path in sorted(args.historical.glob("*/*/*/rd/frames.csv")):
        case, video, qp = path.relative_to(args.historical).parts[:3]
        for metric, result in audit(path).items():
            if result["pairs"]:
                rows.append({"case": case, "video": video, "qp": qp, "metric": metric, **result})
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
