"""Sumi Figure 2. Run the bandwidth sweep or measure encoder throughput."""

import argparse
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=(
            "verify",
            "qualify",
            "measure",
            "rtc",
            "analyze",
            "plot",
            "report",
            "all",
            "audit",
            "smoke",
            "codec",
        ),
        default="verify",
    )
    parser.add_argument("--run-id", help="Defaults to step4 for bandwidth or step1 for codecs")
    parser.add_argument("--method", choices=["SHVC", "Swift", "Kvazaar"])
    parser.add_argument("--resume", action="store_true", help="Resume a codec measurement")
    args = parser.parse_args()
    if args.method and args.stage not in ("codec", "smoke"):
        parser.error("--method is for smoke or codec")
    if args.stage not in ("audit", "smoke", "codec"):
        stage = "measure" if args.stage == "rtc" else args.stage
        launcher = Path(__file__).resolve().parents[2] / "scripts/run_motivation_bandwidth.sh"
        return subprocess.call([str(launcher), args.run_id or "step4", stage])

    run_id = args.run_id or "step1"
    if Path(run_id).name != run_id or run_id in (".", "..", ""):
        parser.error("invalid run ID")
    root = Path("artifacts/sumi_motivation") / run_id
    if root.is_symlink() or (root / "runtime.json").exists():
        parser.error("choose a separate codec directory")
    root.mkdir(parents=True, exist_ok=True)
    from .records import audit

    data = audit(root)
    if args.stage == "audit":
        return
    from .codecs.run import SETTINGS, run
    from .codecs.throughput import completed

    smoke = args.stage == "smoke"
    for method in [args.method] if args.method else SETTINGS:
        if args.resume and completed(root, method, smoke):
            continue
        run(root, data, method, smoke, args.resume)
