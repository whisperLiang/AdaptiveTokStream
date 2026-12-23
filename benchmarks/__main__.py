"""Unified command-line entrypoint for Sumi research and verification suites."""

from __future__ import annotations

import argparse
import importlib
import sys

SUITES = {
    "motivation": "benchmarks.motivation",
    "cohort": "benchmarks.freeze_cohort",
    "paper-panel": "benchmarks.freeze_paper_panel",
    "pilot-mechanism": "benchmarks.pilot_mechanism",
    "paper-eval": "benchmarks.run_paper_eval",
    "diagnostics": "benchmarks.run_diagnostics",
    "responsiveness": "benchmarks.responsiveness",
    "matrix": "benchmarks.run_matrix",
    "frozen-pairs": "benchmarks.run_frozen_pairs",
    "replay": "benchmarks.replay_batch",
    "atomic-replay": "benchmarks.replay_atomic_availability",
    "fixed-reference": "benchmarks.fixed_reference_study",
    "paired-runtime": "benchmarks.paired_runtime",
    "predictive-runtime": "benchmarks.measure_predictive_runtime",
    "token-packing": "benchmarks.measure_token_packing",
    "build-trace": "benchmarks.build_predictive_trace",
    "online-tcp": "benchmarks.verify_h100_online_tcp",
    "ld-p0": "benchmarks.run_ld_p0",
    "ld-p0-analysis": "benchmarks.analyze_ld_p0",
    "ld-p1": "benchmarks.run_ld_p1",
    "ld-p1-analysis": "benchmarks.analyze_ld_p1",
    "ld-p2": "benchmarks.run_ld_p2",
    "ld-p2-analysis": "benchmarks.analyze_ld_p2",
    "ld-p3": "benchmarks.run_ld_p3",
    "ld-p3-analysis": "benchmarks.analyze_ld_p3",
    "cross-host-tcp": "benchmarks.verify_cross_host_tcp",
    "socket-recovery": "benchmarks.socket_recovery_probe",
    "portable-gates": "benchmarks.verify_portable_gates",
    "probe": "benchmarks.probe_predictive",
    "retain-bitstreams": "benchmarks.retain_bitstreams",
    "collect": "benchmarks.collect_results",
    "audit-progression": "benchmarks.audit_progression",
    "statistics": "benchmarks.portable_statistics",
    "plot-unified": "benchmarks.plot_unified",
    "plot-portable": "benchmarks.plot_portable",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("args", nargs=argparse.REMAINDER, help="arguments forwarded to the selected suite")
    options = parser.parse_args()
    sys.argv = [f"{parser.prog} {options.suite}", *options.args]
    module = importlib.import_module(SUITES[options.suite])
    result = module.main()
    if isinstance(result, int) and result != 0:
        raise SystemExit(result)


if __name__ == "__main__":
    main()
