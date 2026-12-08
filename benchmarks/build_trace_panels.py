"""Build and freeze the three orthogonal trace panels (N1 Broadband, N2 Mobile, N3 Stress)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from adaptivetokstream.backends.upstream import sha256
from adaptivetokstream.media import write_json
from adaptivetokstream.network import BandwidthTrace


def _audit_trace(path: Path, swift_root: Path) -> dict[str, Any] | None:
    try:
        tr = BandwidthTrace.from_swift(path, swift_root)
        r = np.asarray(tr.mbps, dtype=np.float64)
        if len(r) < 10 or not np.isfinite(r).all():
            return None
        mean_m = float(r.mean())
        std_m = float(r.std())
        return {
            "name": path.name,
            "path": str(path),
            "sha256": sha256(path),
            "samples": int(len(r)),
            "mean_mbps": round(mean_m, 4),
            "std_mbps": round(std_m, 4),
            "cv": round(std_m / max(1e-6, mean_m), 4),
            "min_mbps": round(float(r.min()), 4),
            "max_mbps": round(float(r.max()), 4),
        }
    except Exception:
        return None


def _stratified_select(items: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    ordered = sorted(items, key=lambda x: (x["mean_mbps"], x["name"]))
    if len(ordered) <= k:
        return ordered
    idx = np.linspace(0, len(ordered) - 1, k, dtype=int)
    return [ordered[int(i)] for i in idx]


def _write_probe(path: Path, points: list[tuple[float, float]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(f"{t:.3f} {mbps:.4f}" for t, mbps in points) + "\n")
    rates = np.array([m for _, m in points], dtype=np.float64)
    return {
        "name": path.stem,
        "path": str(path),
        "sha256": sha256(path),
        "samples": len(points),
        "mean_mbps": round(float(rates.mean()), 4),
        "std_mbps": round(float(rates.std()), 4),
        "cv": round(float(rates.std() / max(1e-6, rates.mean())), 4),
        "min_mbps": round(float(rates.min()), 4),
        "max_mbps": round(float(rates.max()), 4),
    }


def main() -> int:
    swift_root = Path("third_party/swift")
    test_dir = swift_root / "streamer/datasets/test"
    out_dir = Path("artifacts/paper/panel_v2")
    probes_dir = out_dir / "probes"

    all_traces = [
        rec for p in sorted(test_dir.iterdir())
        if p.is_file() and (rec := _audit_trace(p, swift_root)) is not None
    ]

    # N1: Swift-compatible broadband (min >= 1.0 Mbps, mean in [2.5, 18.0] Mbps -> mean ~8 Mbps)
    n1_pool = [t for t in all_traces if 2.5 <= t["mean_mbps"] <= 18.0 and t["min_mbps"] >= 1.0]
    if len(n1_pool) < 20:
        n1_pool = [t for t in all_traces if 2.5 <= t["mean_mbps"] <= 18.0 and t["min_mbps"] >= 0.5]
    n1 = _stratified_select(n1_pool, 20)

    # N2: Mobile & fluctuating wireless (mean in [1.2, 4.0) Mbps)
    n2_pool = [t for t in all_traces if 1.2 <= t["mean_mbps"] < 4.0 and t["cv"] >= 0.25]
    n2 = _stratified_select(n2_pool, 20)

    # N3: Extreme low-bandwidth (< 1.0 Mbps) + controlled step-drop / blackout probes
    n3_real_pool = [t for t in all_traces if 0.25 <= t["mean_mbps"] < 1.0]
    n3_real = _stratified_select(n3_real_pool, 10)
    probes = [
        _write_probe(probes_dir / "probe_step_drop_8_0p3_8.txt", [(float(i), 8.0 if (i < 5 or i >= 12) else 0.3) for i in range(30)]),
        _write_probe(probes_dir / "probe_outage_2s.txt", [(float(i), 0.05 if 6 <= i < 8 else 6.0) for i in range(30)]),
        _write_probe(probes_dir / "probe_ultra_low_0p4.txt", [(float(i), 0.35 + 0.1 * (i % 3)) for i in range(30)]),
        _write_probe(probes_dir / "probe_sawtooth_0p5_6.txt", [(float(i), 0.5 + 1.1 * (i % 6)) for i in range(30)]),
    ]
    n3 = n3_real + probes

    manifest = {
        "schema": "ats-panel-v2-orthogonal",
        "source_dir": str(test_dir),
        "total_valid_traces": len(all_traces),
        "summary": {
            "N1_broadband": {"count": len(n1), "mean_mbps": round(float(np.mean([t["mean_mbps"] for t in n1])), 3)},
            "N2_mobile": {"count": len(n2), "mean_mbps": round(float(np.mean([t["mean_mbps"] for t in n2])), 3)},
            "N3_stress": {"count": len(n3), "mean_mbps": round(float(np.mean([t["mean_mbps"] for t in n3])), 3)},
        },
        "N1_broadband": n1,
        "N2_mobile": n2,
        "N3_stress": n3,
        "controlled_probes": probes,
    }
    write_json(out_dir / "panel_manifest.json", manifest)
    print(json.dumps(manifest["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
