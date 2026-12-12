"""Build multi-source real-world dynamic network trace suite (N1-N8, Calibration, Diagnostic)."""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from adaptivetokstream.backends.upstream import sha256
from adaptivetokstream.media import write_json
from adaptivetokstream.network import BandwidthTrace

ROOT = Path(__file__).resolve().parents[1]
SWIFT_ROOT = ROOT / "third_party/swift"
TEST_DIR = SWIFT_ROOT / "streamer/datasets/test"
TRAIN2_DIR = SWIFT_ROOT / "streamer/datasets/train2"
OUT_DIR = ROOT / "artifacts/dynamic_streaming_eval"
TRACES_DIR = OUT_DIR / "traces"
MANIFEST_PATH = OUT_DIR / "manifests/trace_manifest.json"

SCENARIO_RTT_MS = {
    "N1_wired_office": (12.0, 1.0),
    "N2_home_wifi": (24.0, 4.0),
    "N3_congested_wifi": (45.0, 10.0),
    "N4_stationary_4g5g": (36.0, 6.0),
    "N5_walking_mobility": (50.0, 12.0),
    "N6_driving_handover": (65.0, 18.0),
    "N7_short_outage": (60.0, 15.0),
    "N8_shared_uplink": (40.0, 10.0),
}


def _audit_trace(path: Path) -> dict[str, Any] | None:
    try:
        tr = BandwidthTrace.from_swift(path, SWIFT_ROOT)
        r = np.asarray(tr.mbps, dtype=np.float64)
        if len(r) < 12 or tr.period < 15.0 or not np.isfinite(r).all():
            return None
        mean_m = float(r.mean())
        std_m = float(r.std())
        return {
            "name": path.name,
            "path": str(path.resolve()),
            "sha256": sha256(path),
            "samples": int(len(r)),
            "duration_s": round(float(tr.period), 2),
            "mean_mbps": round(mean_m, 4),
            "std_mbps": round(std_m, 4),
            "cv": round(std_m / max(1e-6, mean_m), 4),
            "min_mbps": round(float(r.min()), 4),
            "p10_mbps": round(float(np.percentile(r, 10)), 4),
            "p90_mbps": round(float(np.percentile(r, 90)), 4),
            "max_mbps": round(float(r.max()), 4),
        }
    except Exception:
        return None


def _write_standard_trace(path: Path, times: list[float], mbps: list[float], *, source: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean_t: list[float] = []
    clean_m: list[float] = []
    t0 = times[0]
    for t, m in zip(times, mbps, strict=True):
        rel = max(0.0, float(t) - t0)
        val = max(0.02, float(m))
        if clean_t and rel <= clean_t[-1] + 1e-6:
            clean_m[-1] = val
        else:
            clean_t.append(rel)
            clean_m.append(val)
    if len(clean_t) < 2:
        raise ValueError(f"trace {path} too short after cleaning")
    path.write_text("".join(f"{t:.3f} {m:.4f}\n" for t, m in zip(clean_t, clean_m, strict=True)))
    rec = _audit_trace(path)
    if rec is None:
        raise RuntimeError(f"Failed to validate written trace {path}")
    rec["source"] = source
    if extra:
        rec.update(extra)
    return rec


def _stratified_select(items: list[dict[str, Any]], k: int, used: set[str]) -> list[dict[str, Any]]:
    avail = [x for x in items if x["name"] not in used and x["sha256"] not in used]
    avail.sort(key=lambda x: (x["mean_mbps"], x["cv"], x["name"]))
    if len(avail) <= k:
        picked = avail
    else:
        idx = np.linspace(0, len(avail) - 1, k, dtype=int)
        picked = [avail[int(i)] for i in idx]
    for x in picked:
        used.add(x["name"])
        used.add(x["sha256"])
    return picked


def _build_mae_trace(out_dir: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="ats_mae_tr_") as tmp:
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
             "https://github.com/hkust-spark/MAE-NSDI-26.git", tmp],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            ["git", "-C", tmp, "sparse-checkout", "set", "my_experiment/file/trace_logs"],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        log_path = Path(tmp) / "my_experiment/file/trace_logs/15s_10to2_until_300s.log"
        ms_vals = [int(line.strip()) for line in log_path.read_text().splitlines() if line.strip()]
    arr = np.array(ms_vals, dtype=np.float64) / 1000.0
    # Convert Mahimahi packet-delivery-opportunity timestamps (1500B MTU/pkt) to 0.5s throughput (Mbps)
    dur_s = min(60.0, float(arr[-1]))
    edges = np.arange(0.0, dur_s + 0.5, 0.5)
    counts, _ = np.histogram(arr[arr <= dur_s], bins=edges)
    mbps = (counts * 1500.0 * 8.0 / 0.5 / 1e6).tolist()
    times = edges[:-1].tolist()
    return _write_standard_trace(
        out_dir / "mae_cliff_10to2.txt",
        times,
        mbps,
        source="MAE-NSDI-26:15s_10to2_until_300s",
        extra={"rtt_ms": 30.0, "jitter_ms": 5.0},
    )


def _extract_pam2025_traces(out_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    dl_targets = [
        ("pam_atnt_dl", "datasets/processed_files/extracted_tput_data/atnt/DL/atnt_day_1_d2_dl.csv"),
        ("pam_tmobile_dl", "datasets/processed_files/extracted_tput_data/tmobile/DL/tmobile_day_1_d2_dl.csv"),
        ("pam_verizon_dl", "datasets/processed_files/extracted_tput_data/verizon/DL/verizon_day_1_d2_dl.csv"),
    ]
    ul_targets = [
        ("pam_atnt_ul", "datasets/processed_files/extracted_tput_data/atnt/UL/atnt_day_1_d2_ul.csv"),
        ("pam_tmobile_ul", "datasets/processed_files/extracted_tput_data/tmobile/UL/tmobile_day_1_d2_ul.csv"),
        ("pam_verizon_ul", "datasets/processed_files/extracted_tput_data/verizon/UL/verizon_day_1_d2_ul.csv"),
    ]
    dl_recs: list[dict[str, Any]] = []
    ul_recs: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="ats_pam_") as tmp:
        env = os.environ.copy()
        env["GIT_LFS_SKIP_SMUDGE"] = "1"
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/NUWiNS/pam2025-multi-carrier-dataset.git", tmp],
            env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        all_rel = [rel for _, rel in dl_targets + ul_targets]
        subprocess.run(
            ["git", "-C", tmp, "lfs", "pull", "--include", ",".join(all_rel)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        for label, rel in dl_targets + ul_targets:
            is_dl = label.endswith("_dl")
            col = (
                "Smart Phone Smart Throughput Mobile Network DL Throughput [Mbps]"
                if is_dl
                else "Smart Phone Smart Throughput Mobile Network UL Throughput [Mbps]"
            )
            pts_t: list[float] = []
            pts_m: list[float] = []
            with (Path(tmp) / rel).open(newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    ts = row.get("TIME_STAMP", "").strip()
                    val = row.get(col, "").strip()
                    if not ts or not val:
                        continue
                    try:
                        t_f, m_f = float(ts), float(val)
                    except ValueError:
                        continue
                    if np.isfinite(t_f) and np.isfinite(m_f):
                        pts_t.append(t_f)
                        pts_m.append(max(0.02, m_f))
            if len(pts_t) < 60:
                continue
            # Select a realistic 120s window (or longest available) with handover/dynamic variation
            arr_t = np.array(pts_t) - pts_t[0]
            arr_m = np.array(pts_m)
            best_slice = (0, min(len(arr_t), 120))
            best_score = -1e9
            for start in range(0, max(1, len(arr_t) - 60), 10):
                end = int(np.searchsorted(arr_t, arr_t[start] + 120.0))
                if end - start < 40:
                    continue
                seg = arr_m[start:end]
                mean_v = float(seg.mean())
                cv_v = float(seg.std() / max(1e-6, mean_v))
                target_mean = 3.5 if is_dl else 1.5
                if (0.5 <= mean_v <= 12.0 if is_dl else 0.3 <= mean_v <= 4.0):
                    score = cv_v - 0.15 * abs(mean_v - target_mean)
                    if score > best_score:
                        best_score = score
                        best_slice = (start, end)
            s, e = best_slice
            rec = _write_standard_trace(
                out_dir / f"{label}.txt",
                arr_t[s:e].tolist(),
                arr_m[s:e].tolist(),
                source=f"PAM2025:{rel}",
            )
            (dl_recs if is_dl else ul_recs).append(rec)
    return dl_recs, ul_recs


def _copy_swift_trace(rec: dict[str, Any], dest_dir: Path, scenario: str) -> dict[str, Any]:
    rtt_ms, jitter_ms = SCENARIO_RTT_MS[scenario]
    dst = dest_dir / f"{scenario}_{rec['name']}"
    tr = BandwidthTrace.from_swift(Path(rec["path"]), SWIFT_ROOT)
    return _write_standard_trace(
        dst,
        tr.times,
        tr.mbps,
        source=f"Swift:{rec['name']}",
        extra={"scenario": scenario, "rtt_ms": rtt_ms, "jitter_ms": jitter_ms},
    )


def main() -> int:
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    test_pool = [rec for p in sorted(TEST_DIR.iterdir()) if p.is_file() and (rec := _audit_trace(p)) is not None]
    train_pool = [rec for p in sorted(TRAIN2_DIR.iterdir()) if p.is_file() and (rec := _audit_trace(p)) is not None]
    test_hashes = {r["sha256"] for r in test_pool}
    test_names = {r["name"] for r in test_pool}
    train_pool = [r for r in train_pool if r["sha256"] not in test_hashes and r["name"] not in test_names]

    # Calibration traces (8 disjoint traces from train2 spanning 0.5-10 Mbps)
    cal_used: set[str] = set()
    cal_candidates = [r for r in train_pool if 0.5 <= r["mean_mbps"] <= 12.0]
    cal_picked = _stratified_select(cal_candidates, 8, cal_used)
    calibration_traces = [
        _write_standard_trace(
            TRACES_DIR / "calibration" / f"cal_{i:02d}_{r['name']}.txt",
            BandwidthTrace.from_swift(Path(r["path"]), SWIFT_ROOT).times,
            BandwidthTrace.from_swift(Path(r["path"]), SWIFT_ROOT).mbps,
            source=f"Swift-train2:{r['name']}",
            extra={"rtt_ms": 40.0, "jitter_ms": 6.0},
        )
        for i, r in enumerate(cal_picked)
    ]

    # Pull MAE & PAM2025 external traces
    mae_trace = _build_mae_trace(TRACES_DIR / "diagnostic")
    pam_dl, pam_ul = _extract_pam2025_traces(TRACES_DIR / "pam2025")

    used: set[str] = set()
    scenarios: dict[str, list[dict[str, Any]]] = {}

    # N1: Wired Office / Broadband (stable high capacity)
    n1_pool = [r for r in test_pool if r["mean_mbps"] >= 5.0 and r["min_mbps"] >= 2.0 and r["cv"] < 0.25]
    if len(n1_pool) < 6:
        n1_pool = [r for r in test_pool if r["mean_mbps"] >= 4.0 and r["min_mbps"] >= 1.5 and r["cv"] < 0.30]
    scenarios["N1_wired_office"] = [
        _copy_swift_trace(r, TRACES_DIR / "test", "N1_wired_office")
        for r in _stratified_select(n1_pool, 6, used)
    ]

    # N2: Home Wi-Fi (beyond_home_*)
    n2_pool = [r for r in test_pool if r["name"].startswith("beyond_home_") and 1.2 <= r["mean_mbps"] <= 8.0]
    if len(n2_pool) < 6:
        n2_pool = [r for r in test_pool if 1.5 <= r["mean_mbps"] <= 6.5 and 0.15 <= r["cv"] <= 0.35]
    scenarios["N2_home_wifi"] = [
        _copy_swift_trace(r, TRACES_DIR / "test", "N2_home_wifi")
        for r in _stratified_select(n2_pool, 6, used)
    ]

    # N3: Congested Wi-Fi (oboe_trace_*)
    n3_pool = [r for r in test_pool if r["name"].startswith("oboe_trace_") and 0.8 <= r["mean_mbps"] <= 5.0 and r["cv"] >= 0.25]
    if len(n3_pool) < 6:
        n3_pool = [r for r in test_pool if r["name"].startswith("oboe_trace_") and 0.8 <= r["mean_mbps"] <= 5.5]
    scenarios["N3_congested_wifi"] = [
        _copy_swift_trace(r, TRACES_DIR / "test", "N3_congested_wifi")
        for r in _stratified_select(n3_pool, 6, used)
    ]

    # N4: Stationary 4G/5G (hsdpa / beyond)
    n4_pool = [r for r in test_pool if (r["name"].startswith("hsdpa_") or r["name"].startswith("beyond_")) and 1.2 <= r["mean_mbps"] <= 5.5 and 0.15 <= r["cv"] < 0.45]
    scenarios["N4_stationary_4g5g"] = [
        _copy_swift_trace(r, TRACES_DIR / "test", "N4_stationary_4g5g")
        for r in _stratified_select(n4_pool, 6, used)
    ]

    # N5: Walking Mobility (tram.* / vehicular3G_*)
    n5_pool = [r for r in test_pool if (r["name"].startswith("tram.") or r["name"].startswith("vehicular3G_")) and 0.6 <= r["mean_mbps"] <= 4.0]
    scenarios["N5_walking_mobility"] = [
        _copy_swift_trace(r, TRACES_DIR / "test", "N5_walking_mobility")
        for r in _stratified_select(n5_pool, 6, used)
    ]

    # N6: Driving & Handover (3 PAM2025 5G DL + 3 Swift car/bus/train rapid swing traces)
    n6_list: list[dict[str, Any]] = []
    rtt6, jit6 = SCENARIO_RTT_MS["N6_driving_handover"]
    for p in pam_dl[:3]:
        tr = BandwidthTrace.from_swift(Path(p["path"]), SWIFT_ROOT)
        n6_list.append(_write_standard_trace(
            TRACES_DIR / "test" / f"N6_driving_handover_{p['name']}",
            tr.times, tr.mbps, source=p["source"],
            extra={"scenario": "N6_driving_handover", "rtt_ms": rtt6, "jitter_ms": jit6},
        ))
    n6_swift_pool = [r for r in test_pool if (r["name"].startswith("car.") or r["name"].startswith("bus.") or r["name"].startswith("beyond_train_")) and r["cv"] >= 0.40 and 0.7 <= r["mean_mbps"] <= 5.5]
    if len(n6_swift_pool) < 6 - len(n6_list):
        n6_swift_pool = [r for r in test_pool if r["cv"] >= 0.45 and 0.7 <= r["mean_mbps"] <= 5.5]
    for r in _stratified_select(n6_swift_pool, 6 - len(n6_list), used):
        n6_list.append(_copy_swift_trace(r, TRACES_DIR / "test", "N6_driving_handover"))
    scenarios["N6_driving_handover"] = n6_list

    # N7: Short Outage / Blind Spot (metro.* / ferry.* / traces with sub-0.25 Mbps dips)
    n7_pool = [r for r in test_pool if (r["name"].startswith("metro.") or r["name"].startswith("ferry.") or r["min_mbps"] <= 0.25) and 0.5 <= r["mean_mbps"] <= 4.0]
    scenarios["N7_short_outage"] = [
        _copy_swift_trace(r, TRACES_DIR / "test", "N7_short_outage")
        for r in _stratified_select(n7_pool, 6, used)
    ]

    # N8: Shared / Constrained Uplink (3 PAM2025 5G UL + 3 constrained uplink train_b* traces)
    n8_list: list[dict[str, Any]] = []
    rtt8, jit8 = SCENARIO_RTT_MS["N8_shared_uplink"]
    for p in pam_ul[:3]:
        tr = BandwidthTrace.from_swift(Path(p["path"]), SWIFT_ROOT)
        n8_list.append(_write_standard_trace(
            TRACES_DIR / "test" / f"N8_shared_uplink_{p['name']}",
            tr.times, tr.mbps, source=p["source"],
            extra={"scenario": "N8_shared_uplink", "rtt_ms": rtt8, "jitter_ms": jit8},
        ))
    n8_swift_pool = [r for r in test_pool if r["name"].startswith("train_b") and 0.5 <= r["mean_mbps"] <= 2.8]
    for r in _stratified_select(n8_swift_pool, 6 - len(n8_list), used):
        n8_list.append(_copy_swift_trace(r, TRACES_DIR / "test", "N8_shared_uplink"))
    scenarios["N8_shared_uplink"] = n8_list

    # Diagnostic step trace (for E3.1 RTA / RTH / Overshoot, normalized later or concrete 4->0.45->4->7->0.8->4 Mbps)
    step_pts = []
    for sec in range(30):
        if sec < 5:
            rate = 4.0
        elif sec < 11:
            rate = 0.45
        elif sec < 17:
            rate = 4.0
        elif sec < 22:
            rate = 7.0
        elif sec < 26:
            rate = 0.70
        else:
            rate = 4.0
        step_pts.append((float(sec), rate))
    step_trace = _write_standard_trace(
        TRACES_DIR / "diagnostic" / "step_profile_diagnostic.txt",
        [t for t, _ in step_pts],
        [m for _, m in step_pts],
        source="controlled_step_diagnostic",
        extra={"rtt_ms": 35.0, "jitter_ms": 5.0},
    )

    test_16_subset = [recs[1] for recs in scenarios.values()] + [recs[4] for recs in scenarios.values()]
    manifest = {
        "schema_version": 1,
        "calibration_traces": calibration_traces,
        "scenarios": scenarios,
        "all_test_traces_48": [r for recs in scenarios.values() for r in recs],
        "stratified_test_traces_16": test_16_subset,
        "diagnostic_traces": [mae_trace, step_trace],
        "summary": {
            sc: {
                "count": len(recs),
                "mean_mbps": round(float(np.mean([r["mean_mbps"] for r in recs])), 3),
                "min_mbps": round(float(np.min([r["min_mbps"] for r in recs])), 3),
                "max_mbps": round(float(np.max([r["max_mbps"] for r in recs])), 3),
                "cv_mean": round(float(np.mean([r["cv"] for r in recs])), 3),
            }
            for sc, recs in scenarios.items()
        },
    }
    write_json(MANIFEST_PATH, manifest)
    print(json.dumps(manifest["summary"], indent=2))
    print(f"Total test traces: {len(manifest['all_test_traces_48'])}, calibration: {len(calibration_traces)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
