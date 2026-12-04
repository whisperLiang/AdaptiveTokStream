"""Freeze stratified 20-trace formal panel, M0-M3 probes, and dataset audit for ATS-UE."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from adaptivetokstream.backends.upstream import ROOT, sha256
from adaptivetokstream.media import write_json
from adaptivetokstream.network import BandwidthTrace


def _trace_stats(path: Path, swift_root: Path) -> dict[str, Any]:
    trace = BandwidthTrace.from_swift(path, swift_root)
    rates = np.asarray(trace.mbps, dtype=np.float64)
    duration = float(trace.times[-1] - trace.times[0]) if len(trace.times) > 1 else 0.0
    mean_mbps = float(rates.mean())
    std_mbps = float(rates.std(ddof=0))
    return {
        "name": path.name,
        "path": str(path.relative_to(ROOT)),
        "sha256": sha256(path),
        "samples": len(trace.mbps),
        "duration_s": round(duration, 3),
        "mean_mbps": round(mean_mbps, 4),
        "std_mbps": round(std_mbps, 4),
        "cv": round(std_mbps / max(mean_mbps, 1e-6), 4),
        "min_mbps": round(float(rates.min()), 4),
        "max_mbps": round(float(rates.max()), 4),
    }


def select_stratified_traces(
    swift_test_dir: Path,
    swift_root: Path,
    *,
    count: int = 20,
    min_mbps: float = 1.0,
    seed: int = 272026,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidates = sorted(p for p in swift_test_dir.iterdir() if p.is_file() and not p.name.startswith("."))
    audited: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for path in candidates:
        try:
            audited.append(_trace_stats(path, swift_root))
        except (ValueError, OSError) as exc:
            skipped.append({"name": path.name, "reason": str(exc)})
    eligible = [r for r in audited if r["mean_mbps"] >= min_mbps and r["duration_s"] >= 30.0]
    eligible.sort(key=lambda r: (r["mean_mbps"], r["cv"], r["name"]))
    if len(eligible) < count:
        raise ValueError(f"only {len(eligible)} eligible traces found, need {count}")
    rng = np.random.default_rng(seed)
    strata = np.array_split(np.arange(len(eligible)), 4)
    per_stratum = count // 4
    chosen_idx: list[int] = []
    for group in strata:
        picks = rng.choice(group, size=per_stratum, replace=False)
        chosen_idx.extend(int(i) for i in sorted(picks))
    selected = [eligible[i] for i in sorted(chosen_idx)]
    summary = {
        "total_swift_test_files": len(candidates),
        "valid_swift_test_traces": len(audited),
        "skipped_malformed_traces": len(skipped),
        "eligible_traces": len(eligible),
        "min_mean_mbps_filter": min_mbps,
        "selected_count": len(selected),
        "selected_mean_mbps": round(float(np.mean([r["mean_mbps"] for r in selected])), 4),
        "selected_std_mbps": round(float(np.std([r["mean_mbps"] for r in selected])), 4),
        "seed": seed,
    }
    return selected, summary


def _write_step_trace(path: Path, knots: list[tuple[float, float]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{t:.6f} {rate:.6f}\n" for t, rate in knots]
    path.write_text("".join(lines))
    return {"name": path.stem, "path": str(path), "sha256": sha256(path), "knots": knots}


def generate_controlled_traces(output_dir: Path, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    generated: list[dict[str, Any]] = []
    # M0-M3 mutation probes around a 30fps live unit encoding/transmission window
    timings = {"m0_pre_encode": 0.02, "m1_post_encode": 0.14, "m2_mid_send": 0.28, "m3_post_unit": 0.52}
    for label, drop_at in timings.items():
        for pct, low in ((50, 4.0), (75, 2.0), (90, 0.8)):
            knots = [(0.0, 8.0), (drop_at, 8.0), (drop_at + 0.001, low),
                     (drop_at + 1.0, low), (drop_at + 1.001, 8.0), (60.0, 8.0)]
            generated.append(_write_step_trace(output_dir / f"{label}_drop{pct}.txt", knots))
    rta = cfg["network"]["rta_rth_trace"]
    rta_knots = [
        (0.0, rta["low_mbps"]),
        (rta["switch_up_s"], rta["low_mbps"]),
        (rta["switch_up_s"] + 0.001, rta["high_mbps"]),
        (rta["switch_down_s"], rta["high_mbps"]),
        (rta["switch_down_s"] + 0.001, rta["low_mbps"]),
        (rta["duration_s"], rta["low_mbps"]),
    ]
    generated.append(_write_step_trace(output_dir / "swift_rta_rth_250s.txt", rta_knots))
    return generated


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=ROOT / "configs/experiments/paper.yaml")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.plan.read_text())
    swift_root = ROOT / "third_party/swift"
    swift_test = ROOT / cfg["network"]["swift_test_dir"]
    selected, swift_summary = select_stratified_traces(
        swift_test, swift_root,
        count=cfg["network"]["formal_trace_panel_size"],
        min_mbps=cfg["network"]["swift_min_mbps"],
        seed=cfg["seed"],
    )
    probes = generate_controlled_traces(args.output / "traces", cfg)
    manifest = {
        "experiment_id": cfg["experiment_id"],
        "plan_sha256": sha256(args.plan),
        "swift_trace_audit": swift_summary,
        "formal_20_traces": selected,
        "controlled_probes": probes,
        "sealed_test_pixel_reads": 0,
    }
    write_json(args.output / "panel_manifest.json", manifest)
    print(f"Froze {len(selected)} Swift traces + {len(probes)} controlled probes -> {args.output / 'panel_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
