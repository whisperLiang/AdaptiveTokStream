"""Randomized LD reference, wire and delivery comparisons on kernel TCP."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from benchmarks import run_ld_p0 as ld

# Swift reads the rate at the right endpoint of each interval.
CLIFF = Path(__file__).with_name("ld_cliff.txt")
CONDITIONS = (
    # Case, video, trace, deadline in ms, include both single-switch ablations.
    ("competition_N3", "mae_lecture", "N3", 400, True),
    ("competition_N8", "mae_lecture", "N8", 400, False),
    ("loss3", "ReadySteadyGo", "N4", 400, True),
    ("loss5", "ReadySteadyGo", "N4", 400, True),
    ("outage1000", "ReadySteadyGo", "N4", 400, False),
    ("bidir1000", "ReadySteadyGo", "N4", 400, False),
    ("cliff200", "ReadySteadyGo", "cliff", 200, True),
)


def plan(traces, repeats, seed):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    rng = random.Random(seed)
    blocks = [(j, rep) for j in CONDITIONS for rep in range(1, repeats + 1)]
    rng.shuffle(blocks)
    for (case, video, trace, delay, ablate), rep in blocks:
        tr = traces[trace] if trace != "cliff" else {"path": str(CLIFF)}
        comp = case.startswith("competition")
        methods = ["p0", "p1", "stage5", "native"]
        if ablate:
            methods.extend(["joint_ref", "compact"])
        rng.shuffle(methods)
        for method in methods:
            yield {
                "case": case,
                "video": video,
                "trace": trace,
                "method": method,
                "rep": rep,
                "group": f"{case}/{video}_{trace}/r{rep:02d}",
                "trace_path": tr["path"],
                "delay_ms": delay,
                "rtt_ms": float(tr["rtt_ms"]) if comp else 35.0,
                "jitter_ms": float(tr["jitter_ms"]) if comp else 5.0,
                "joint_reference": method in ("p1", "joint_ref"),
                "compact_ld": method in ("p1", "compact", "stage5"),
                "loss_pct": float(case[4:]) if case.startswith("loss") else 0.0,
                "outage_window": [4.0, 5.0] if case in ("outage1000", "bidir1000") else None,
                "bidirectional_outage": case == "bidir1000",
                "competing_iperf3": {
                    "duration_s": 11,
                    "bitrate_mbps": round(0.45 * float(tr["mean_mbps"]), 2),
                }
                if comp
                else None,
            }


def main():
    from benchmarks import run_level2_kernel_tcp_suite as suite

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=261216)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    traces = json.loads(suite.TRACE_MANIFEST.read_bytes())["stratified_test_traces_16"][:8]
    jobs = list(plan({t["scenario"].split("_")[0]: t for t in traces}, args.repeats, args.seed))
    for job in jobs:
        ld.config(job)
    out = args.out.resolve()
    out.mkdir(exist_ok=args.resume, parents=True)
    ld.run_panel(out, jobs, args.seed, extra_sources=(Path(__file__), CLIFF))


if __name__ == "__main__":
    main()
