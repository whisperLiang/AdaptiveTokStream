"""Randomized LD P2 selective prefix split and periodic intra deferral benchmark on kernel TCP."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from benchmarks import run_ld_p0 as ld
from benchmarks.run_ld_p1 import CLIFF

CONDITIONS = (
    # Case, video, trace, deadline in ms, include defer_periodic_intra ablations.
    ("cliff150", "ReadySteadyGo", "cliff", 150, True),
    ("cliff200", "ReadySteadyGo", "cliff", 200, True),
    ("competition_N3", "mae_lecture", "N3", 400, False),
    ("loss5", "ReadySteadyGo", "N4", 400, False),
    ("bidir1000", "ReadySteadyGo", "N4", 400, False),
)
SMOKE_CASES = ("cliff150", "cliff200")


def plan(traces, repeats, seed, *, conditions=CONDITIONS):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    rng = random.Random(seed)
    blocks = [(spec, rep) for spec in conditions for rep in range(1, repeats + 1)]
    rng.shuffle(blocks)
    for (case, video, trace, delay, ablate), rep in blocks:
        tr = traces[trace] if trace != "cliff" else {"path": str(CLIFF)}
        comp = case.startswith("competition")
        methods = ["p2", "p1_defer", "stage5", "native"]
        if ablate:
            methods.extend(["p1", "stage5_nodefer"])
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
                "joint_reference": method in ("p2", "p1_defer", "p1"),
                "compact_ld": method != "native",
                "selective_prefix_split": method == "p2",
                "defer_periodic_intra": method in ("p2", "p1_defer", "stage5", "native"),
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
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--seed", type=int, default=261218)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    conditions = (
        tuple(c for c in CONDITIONS if c[0] in SMOKE_CASES) if args.smoke else CONDITIONS
    )
    repeats = 1 if args.smoke and args.repeats == 6 else args.repeats
    traces = json.loads(suite.TRACE_MANIFEST.read_bytes())["stratified_test_traces_16"][:8]
    jobs = list(
        plan(
            {t["scenario"].split("_")[0]: t for t in traces},
            repeats,
            args.seed,
            conditions=conditions,
        )
    )
    for job in jobs:
        ld.config(job)
    out = args.out.resolve()
    out.mkdir(exist_ok=args.resume, parents=True)
    ld.run_panel(out, jobs, args.seed, extra_sources=(Path(__file__), CLIFF))


if __name__ == "__main__":
    main()
