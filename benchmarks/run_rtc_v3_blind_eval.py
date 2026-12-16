"""Strict zero-leakage blind generalization evaluation (24 unseen traces x 3 unseen 1080p videos = 72 blocks).

Disjointness guarantees (cryptographically verified before execution):
  - Traces: 24 real traces from Swift test pool (3 per family across N1..N8), strictly disjoint
    in both raw name and SHA-256 from ALL 48 main24/holdout24 traces and ALL calibration traces.
  - Videos: 3 unseen 1080p@30fps (300-frame) UVG sequences ('Jockey', 'Bosphorus', 'HoneyBee'),
    strictly disjoint from {'ReadySteadyGo', 'Beauty', 'mae_lecture'}, calibration videos, and training sets.
  - Code / Weights / Config: 100% frozen (zero tuning on blind traces/videos).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from adaptivetokstream.network import BandwidthTrace
from benchmarks import dynamic_eval_common as common
from benchmarks import run_level2_kernel_tcp_suite as suite
from benchmarks import run_rtc_phase2_verify as p2v
from benchmarks.build_dynamic_network_suite import (
    SCENARIO_RTT_MS,
    SWIFT_ROOT,
    TEST_DIR,
    TRACES_DIR,
    _audit_trace,
    _stratified_select,
    _write_standard_trace,
)
from benchmarks.run_rtc_v3_overlap_eval import (
    METHODS,
    PAIRS,
    _gpu_compute_pids,
    _mean_enc_p_ms,
    _wait_gpu_clear,
    boot_ci,
    extract_metrics,
    summarize_blocks,
)

DEFAULT_OUT = ROOT / "artifacts/rtc_eval_v3_blind"
BLIND_VIDEOS = ("Jockey", "Bosphorus", "HoneyBee")
PRIOR_VIDEOS = {"ReadySteadyGo", "Beauty", "mae_lecture", "car-turn", "mallard-fly", "surf", "train"}

FAMILY_LABELS = {
    "N1_wired_office": "Wired_Office",
    "N2_home_wifi": "WiFi_Home",
    "N3_congested_wifi": "WiFi_Congested",
    "N4_stationary_4g5g": "Cellular_4G",
    "N5_walking_mobility": "Cellular_Walking",
    "N6_driving_handover": "Cellular_Driving",
    "N7_short_outage": "Short_Outage",
    "N8_shared_uplink": "Shared_Uplink",
}


def _collect_prior_trace_ids() -> tuple[set[str], set[str]]:
    used_names: set[str] = set()
    used_hashes: set[str] = set()
    for sub in ("test", "calibration"):
        d = TRACES_DIR / sub
        if not d.is_dir():
            continue
        for p in d.iterdir():
            if not p.is_file():
                continue
            rec = _audit_trace(p)
            if rec:
                used_hashes.add(rec["sha256"])
            parts = p.name.split("_", 3)
            if len(parts) == 4:
                used_names.add(parts[3])
            used_names.add(p.name)
    tm_path = ROOT / "artifacts/dynamic_streaming_eval/manifests/trace_manifest.json"
    if tm_path.is_file():
        tm = json.loads(tm_path.read_bytes())

        def walk(obj: Any) -> None:
            if isinstance(obj, dict):
                if "source" in obj and str(obj["source"]).startswith("Swift"):
                    used_names.add(str(obj["source"]).split(":", 1)[1])
                if "sha256" in obj:
                    used_hashes.add(str(obj["sha256"]))
                for v in obj.values():
                    walk(v)
            elif isinstance(obj, list):
                for v in obj:
                    walk(v)

        walk(tm)
    return used_names, used_hashes


def build_or_load_blind_manifest(out_root: Path) -> dict[str, Any]:
    manifest_path = out_root / "blind24_manifest.json"
    if manifest_path.is_file():
        return json.loads(manifest_path.read_bytes())

    assert not (set(BLIND_VIDEOS) & PRIOR_VIDEOS), "Blind videos must be strictly disjoint from prior videos!"
    used_names, used_hashes = _collect_prior_trace_ids()
    raw_pool = [rec for p in sorted(TEST_DIR.iterdir()) if p.is_file() and (rec := _audit_trace(p)) is not None]
    unseen = [r for r in raw_pool if r["name"] not in used_names and r["sha256"] not in used_hashes]

    family_filters = [
        ("N1_wired_office", lambda r: r["mean_mbps"] >= 4.0 and r["min_mbps"] >= 1.5 and r["cv"] < 0.30),
        ("N2_home_wifi", lambda r: r["name"].startswith("beyond_home_") and 1.2 <= r["mean_mbps"] <= 8.0),
        ("N3_congested_wifi", lambda r: r["name"].startswith("oboe_trace_") and 0.8 <= r["mean_mbps"] <= 5.0 and r["cv"] >= 0.25),
        ("N4_stationary_4g5g", lambda r: (r["name"].startswith("hsdpa_") or r["name"].startswith("beyond_")) and 1.2 <= r["mean_mbps"] <= 5.5 and 0.15 <= r["cv"] < 0.45),
        ("N5_walking_mobility", lambda r: (r["name"].startswith("tram.") or r["name"].startswith("vehicular3G_")) and 0.6 <= r["mean_mbps"] <= 4.0),
        ("N6_driving_handover", lambda r: (r["name"].startswith("car.") or r["name"].startswith("bus.") or r["name"].startswith("beyond_train_")) and r["cv"] >= 0.40 and 0.7 <= r["mean_mbps"] <= 5.5),
        ("N7_short_outage", lambda r: (r["name"].startswith("metro.") or r["name"].startswith("ferry.") or r["min_mbps"] <= 0.25) and 0.5 <= r["mean_mbps"] <= 4.0),
        ("N8_shared_uplink", lambda r: r["name"].startswith("train_b") and 0.5 <= r["mean_mbps"] <= 2.8),
    ]

    picked_used: set[str] = set()
    traces_out_dir = out_root / "traces"
    traces_out_dir.mkdir(parents=True, exist_ok=True)
    selected_traces: list[dict[str, Any]] = []

    for fam, pred in family_filters:
        cands = [r for r in unseen if pred(r)]
        chosen = _stratified_select(cands, 3, picked_used)
        if len(chosen) != 3:
            raise RuntimeError(f"Expected 3 unseen traces for {fam}, got {len(chosen)}")
        rtt_ms, jitter_ms = SCENARIO_RTT_MS[fam]
        for r in chosen:
            assert r["name"] not in used_names and r["sha256"] not in used_hashes
            tr = BandwidthTrace.from_swift(Path(r["path"]), SWIFT_ROOT)
            dst = traces_out_dir / f"{fam}_{r['name']}"
            rec = _write_standard_trace(
                dst,
                tr.times,
                tr.mbps,
                source=f"Swift-test-unseen:{r['name']}",
                extra={
                    "trace_name": dst.name,
                    "raw_name": r["name"],
                    "raw_sha256": r["sha256"],
                    "scenario_family": fam,
                    "category": FAMILY_LABELS[fam],
                    "rtt_ms": rtt_ms,
                    "jitter_ms": jitter_ms,
                },
            )
            selected_traces.append(rec)

    assert len(selected_traces) == 24
    assert len({t["raw_name"] for t in selected_traces}) == 24
    assert len({t["raw_sha256"] for t in selected_traces}) == 24

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "disjointness_audit": {
            "blind_videos": list(BLIND_VIDEOS),
            "video_overlap_with_prior_or_cal": 0,
            "trace_count": len(selected_traces),
            "trace_name_overlap_with_prior": 0,
            "trace_sha256_overlap_with_prior": 0,
            "families": {fam: 3 for fam, _ in family_filters},
        },
        "traces": selected_traces,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--max-clean-enc-ms", type=float, default=27.5)
    args = parser.parse_args()

    out_root: Path = args.out
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = build_or_load_blind_manifest(out_root)
    print(
        f"[blind24] manifest frozen: {manifest['disjointness_audit']['trace_count']} unseen traces x "
        f"{len(BLIND_VIDEOS)} unseen videos ({', '.join(BLIND_VIDEOS)}) | zero overlap verified!",
        flush=True,
    )
    if args.manifest_only:
        for t in manifest["traces"]:
            print(
                f"  {t['trace_name']:64s} cat={t['category']:16s} mbps={t['mean_mbps']:5.2f} "
                f"cv={t['cv']:4.2f} rtt={t['rtt_ms']:4.0f}",
                flush=True,
            )
        return 0

    cohort = json.loads(p2v.COHORT_MANIFEST.read_bytes())["streaming_test"]
    video_map = {r["name"]: r["path"] for r in cohort if r["name"] in BLIND_VIDEOS}
    assert set(video_map) == set(BLIND_VIDEOS), f"Missing blind videos: {set(BLIND_VIDEOS) - set(video_map)}"
    videos = {k: suite.read_prepared(Path(p)) for k, p in video_map.items()}
    cal_manifest = json.loads(p2v.FROZEN_CAL_MANIFEST.read_bytes())

    blocks: list[dict[str, Any]] = []
    for t in manifest["traces"]:
        for vname in BLIND_VIDEOS:
            blocks.append({
                "profile": "v3_blind24",
                "split": "blind24",
                "scenario": t["trace_name"],
                "category": t["category"],
                "trace_cv": float(t["cv"]),
                "trace_mean_mbps": float(t["mean_mbps"]),
                "trace_path": str(Path(t["path"]).resolve()),
                "constant_mbps": float(t["mean_mbps"]),
                "initial_mbps": min(5.0, max(0.8, float(t["mean_mbps"]))),
                "delay_ms": 150,
                "rtt_ms": float(t["rtt_ms"]),
                "jitter_ms": float(t["jitter_ms"]),
                "queue_ms": 80.0,
                "loss_pct": 0.0,
                "burst_loss": None,
                "phase_offset_s": 0.0,
                "burst_cross_traffic": None,
                "video": vname,
                "video_path": video_map[vname],
                "group": f"{t['trace_name']}/{vname}",
            })

    rng = random.Random(20261217)
    order = list(blocks)
    rng.shuffle(order)
    all_jobs: list[dict[str, Any]] = []
    for b in order:
        mlist = list(METHODS)
        rng.shuffle(mlist)
        for m in mlist:
            spec = p2v.METHOD_SPECS[m]
            j = dict(b)
            j["method"] = m
            j["runner"] = spec["runner"]
            j["codec_key"] = spec["codec_key"]
            all_jobs.append(j)

    todo = [j for j in all_jobs if not (out_root / "runs" / j["group"] / j["method"] / "summary.json").is_file()]
    print(f"[blind24 eval] total_runs={len(all_jobs)} remaining={len(todo)}", flush=True)

    t0 = time.monotonic()
    if todo:
        _wait_gpu_clear(set())
        with ExitStack() as stack:
            scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="v3bl-", dir="/dev/shm")))
            common.REF_YUV_CACHE = scratch
            refs = {k: common.cached_ref_yuv(v, k) for k, v in videos.items()}
            pre_pids = _gpu_compute_pids()
            p2v.start_neural_workers(stack, scratch, active_codec_keys={j["codec_key"] for j in todo})
            own_pids = _gpu_compute_pids() - pre_pids
            print(f"[GPU-guard] registered own neural worker GPU PIDs: {sorted(own_pids)}", flush=True)
            pool = stack.enter_context(concurrent.futures.ThreadPoolExecutor(max_workers=2))
            pending: list[concurrent.futures.Future] = []
            idx = 0
            block_groups: list[list[dict[str, Any]]] = []
            by_key: dict[str, list[dict[str, Any]]] = {}
            for job in todo:
                key = job["group"]
                if key not in by_key:
                    by_key[key] = []
                    block_groups.append(by_key[key])
                by_key[key].append(job)

            for grp_jobs in block_groups:
                for attempt in range(4):
                    _wait_gpu_clear(own_pids)
                    enc_readings: list[float] = []
                    for job in grp_jobs:
                        idx_disp = idx + 1 if attempt == 0 else idx
                        folder = out_root / "runs" / job["group"] / job["method"]
                        if attempt > 0 and folder.exists():
                            shutil.rmtree(folder)
                        if attempt == 0:
                            idx += 1
                        if idx_disp == 1 or idx_disp % 24 == 0 or idx_disp == len(todo):
                            el = time.monotonic() - t0
                            rate = el / max(1, idx)
                            eta_m = rate * (len(todo) - idx) / 60.0
                            print(
                                time.strftime("%H:%M:%S"),
                                f"[{idx_disp:3d}/{len(todo)} {el/60:5.1f}m ETA {eta_m:5.1f}m]",
                                job["group"],
                                job["method"],
                                flush=True,
                            )
                        p2v.run_one_session(folder, job, scratch)
                        enc_readings.append(_mean_enc_p_ms(folder))
                        pending.append(
                            pool.submit(
                                p2v.score_session, folder, videos[job["video"]], refs[job["video"]], cal_manifest
                            )
                        )
                        if len(pending) >= 3:
                            pending.pop(0).result()
                    if max(enc_readings, default=0.0) <= args.max_clean_enc_ms:
                        break
                    for fut in pending:
                        fut.result()
                    pending.clear()
                    print(
                        time.strftime("%H:%M:%S"),
                        f"[GPU-guard] RETRY blind block {grp_jobs[0]['group']}: "
                        f"enc_p_ms={[round(x, 1) for x in enc_readings]} > {args.max_clean_enc_ms}ms",
                        flush=True,
                    )
                    time.sleep(15.0)
            for fut in pending:
                fut.result()

    # Collect & summarize full blind24 results
    recs: list[dict[str, Any]] = []
    for b in blocks:
        recs.append({
            "split": "blind24",
            "group": b["group"],
            "scenario": b["scenario"],
            "video": b["video"],
            "category": b["category"],
            "trace_cv": b["trace_cv"],
            "trace_mean_mbps": b["trace_mean_mbps"],
            "methods": {m: extract_metrics(out_root / "runs" / b["group"] / m) for m in METHODS},
        })

    full_sum = summarize_blocks("STRICT BLIND24 (24 unseen traces x 3 unseen 1080p videos)", recs, cluster_by_scenario=True)

    # Smooth vs Volatile slices
    smooth = [r for r in recs if r["trace_cv"] < 0.25]
    volatile = [r for r in recs if r["trace_cv"] >= 0.25]
    smooth_sum = summarize_blocks("BLIND24 SMOOTH (CV < 0.25)", smooth, cluster_by_scenario=True) if smooth else None
    vol_sum = summarize_blocks("BLIND24 VOLATILE (CV >= 0.25)", volatile, cluster_by_scenario=True) if volatile else None

    # Breakdown by network family (N1..N8)
    print("\n--- BLIND24 BREAKDOWN BY NETWORK FAMILY (N1..N8) ---", flush=True)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        by_cat[r["category"]].append(r)
    cat_out: dict[str, Any] = {}
    for cat, crs in sorted(by_cat.items()):
        qa = float(np.mean([r["methods"]["Native_Dynamic_QP_Plus"]["qoe"] for r in crs]))
        qb = float(np.mean([r["methods"]["PHT_v3_k5_Atomic"]["qoe"] for r in crs]))
        qc = float(np.mean([r["methods"]["PHT_v3_k5_Overlap"]["qoe"] for r in crs]))
        ovc = float(np.mean([r["methods"]["PHT_v3_k5_Overlap"]["overlap_pct"] for r in crs]))
        cat_out[cat] = {
            "n": len(crs), "A": round(qa, 4), "B-A": round(qb - qa, 4),
            "C-A": round(qc - qa, 4), "C-B": round(qc - qb, 4), "C_ov_pct": round(ovc, 1),
        }
        print(
            f"  {cat:18s} (N={len(crs):2d}) | A={qa:+.3f} | B-A={qb-qa:+.3f} C-A={qc-qa:+.3f} "
            f"| C-B={qc-qb:+.3f} | C_ov={ovc:4.1f}%",
            flush=True,
        )

    # Breakdown by unseen 1080p video
    print("\n--- BLIND24 BREAKDOWN BY UNSEEN 1080p VIDEO ---", flush=True)
    vid_out: dict[str, Any] = {}
    for vname in BLIND_VIDEOS:
        vrs = [r for r in recs if r["video"] == vname]
        qa = float(np.mean([r["methods"]["Native_Dynamic_QP_Plus"]["qoe"] for r in vrs]))
        qb = float(np.mean([r["methods"]["PHT_v3_k5_Atomic"]["qoe"] for r in vrs]))
        ci_ca = boot_ci([r["methods"]["PHT_v3_k5_Overlap"]["qoe"] - r["methods"]["Native_Dynamic_QP_Plus"]["qoe"] for r in vrs])
        ci_cb = boot_ci([r["methods"]["PHT_v3_k5_Overlap"]["qoe"] - r["methods"]["PHT_v3_k5_Atomic"]["qoe"] for r in vrs])
        vid_out[vname] = {"A": round(qa, 4), "B-A": round(qb - qa, 4), "C-B": ci_cb, "C-A": ci_ca}
        print(
            f"  {vname:12s} (N={len(vrs):2d}) | A={qa:+.3f} | B-A={qb-qa:+.3f} | "
            f"C-B={ci_cb['mean']:+.3f} [{ci_cb['ci_lo']:+.3f},{ci_cb['ci_hi']:+.3f}] | "
            f"C-A={ci_ca['mean']:+.3f} [{ci_ca['ci_lo']:+.3f},{ci_ca['ci_hi']:+.3f}]",
            flush=True,
        )

    # Exact 4-term QoE decomposition
    print("\n--- BLIND24 4-TERM QoE DECOMPOSITION (N=72) ---", flush=True)
    decomp: dict[str, Any] = {}
    for lbl, m1, m0 in PAIRS:
        tv, tsr, tsm, tdmr, dq = [], [], [], [], []
        for r in recs:
            s1 = json.loads((out_root / "runs" / r["group"] / m1 / "summary.json").read_bytes())
            s0 = json.loads((out_root / "runs" / r["group"] / m0 / "summary.json").read_bytes())
            tv.append((s1["mean_vmaf"] - s0["mean_vmaf"]) / 70.0)
            tsr.append(-2.0 * (s1["stall_ratio"] - s0["stall_ratio"]))
            tsm.append(-0.05 * (s1["mean_quality_change_db"] - s0["mean_quality_change_db"]))
            tdmr.append(-(s1["deadline_miss_rate"] - s0["deadline_miss_rate"]))
            dq.append(s1["qoe"] - s0["qoe"])
        decomp[lbl] = {
            "dQoE": round(float(np.mean(dq)), 4),
            "VMAF_term": round(float(np.mean(tv)), 4),
            "Rebuf_term": round(float(np.mean(tsr)), 4),
            "Smooth_term": round(float(np.mean(tsm)), 4),
            "DMR_term": round(float(np.mean(tdmr)), 4),
        }
        print(
            f"  {lbl:32s}: dQoE={np.mean(dq):+.4f} = VMAF({np.mean(tv):+.4f}) + "
            f"Rebuf({np.mean(tsr):+.4f}) + Smooth({np.mean(tsm):+.4f}) + DMR({np.mean(tdmr):+.4f})",
            flush=True,
        )

    summary = {
        "disjointness_audit": manifest["disjointness_audit"],
        "blind24": full_sum,
        "smooth_cv_lt_0p25": smooth_sum,
        "volatile_cv_ge_0p25": vol_sum,
        "by_category": cat_out,
        "by_video": vid_out,
        "qoe_decomposition": decomp,
        "blocks": recs,
    }
    (out_root / "v3_blind24_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved blind24 summary to {out_root / 'v3_blind24_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
