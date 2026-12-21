"""Full 198-block 6-method paired evaluation for converged PHT_v3_k5_Overlap and all baselines.

Evaluates on the canonical 198 blocks (artifacts/rtc_eval_v3_overlap/canonical_198_blocks.json):
  - main24    (24 traces x 3 videos = 72 blocks)
  - holdout24 (24 traces x 3 videos = 72 blocks)
  - exp5      (6 loss profiles x 3 videos x 3 seeds = 54 blocks)

Methods:
  - Native_Dynamic_QP_Plus  (strong Dense-QP 8..63 + symmetric XOR-FEC neural baseline)
  - PHT_v3_k5_Atomic        (k_ref=5, S5, compact_ld=True, w/o Overlap ablation)
  - PHT_v3_k5_Overlap       (converged main method: compact_ld + P0 single-shot overlap)
  - PHT_v3_FullOnly         (8-layer full progressive baseline, w/o truncation/overlap)
  - H264_WebRTC_GCC         (traditional WebRTC GCC + low-latency x264 baseline)
  - H264_MAE_Style          (MAE-NSDI-26 style real-time H.264 baseline)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmarks import dynamic_eval_common as common
from benchmarks import run_level2_kernel_tcp_suite as suite
from benchmarks import run_rtc_phase2_verify as p2v

DEFAULT_OUT = ROOT / "artifacts/rtc_eval_v3_overlap"
CANONICAL_MANIFEST = DEFAULT_OUT / "canonical_198_blocks.json"
VIDEOS = ("ReadySteadyGo", "Beauty", "mae_lecture")
METHODS = (
    "Native_Dynamic_QP_Plus",
    "PHT_v3_k5_Atomic",
    "PHT_v3_k5_Overlap",
    "PHT_v3_k5_AdaptiveSuffix",
    "PHT_v3_FullOnly",
    "H264_WebRTC_GCC",
    "H264_MAE_Style",
    "GRACE_WebRTC",
)
PAIRS = (
    ("AS-A (AdapSuf vs Native+)", "PHT_v3_k5_AdaptiveSuffix", "Native_Dynamic_QP_Plus"),
    ("AS-B (AdapSuf vs k5_Atomic)", "PHT_v3_k5_AdaptiveSuffix", "PHT_v3_k5_Atomic"),
    ("AS-S5 (AdapSuf vs Overlap_S5)", "PHT_v3_k5_AdaptiveSuffix", "PHT_v3_k5_Overlap"),
    ("AS-Full (AdapSuf vs FullOnly)", "PHT_v3_k5_AdaptiveSuffix", "PHT_v3_FullOnly"),
    ("AS-GCC (AdapSuf vs H264_GCC)", "PHT_v3_k5_AdaptiveSuffix", "H264_WebRTC_GCC"),
    ("AS-MAE (AdapSuf vs H264_MAE)", "PHT_v3_k5_AdaptiveSuffix", "H264_MAE_Style"),
    ("AS-GRACE (AdapSuf vs GRACE)", "PHT_v3_k5_AdaptiveSuffix", "GRACE_WebRTC"),
    ("C-A (Overlap vs Native+)", "PHT_v3_k5_Overlap", "Native_Dynamic_QP_Plus"),
    ("C-B (pure P0 vs k5_Atomic)", "PHT_v3_k5_Overlap", "PHT_v3_k5_Atomic"),
    ("C-Full (Overlap vs FullOnly)", "PHT_v3_k5_Overlap", "PHT_v3_FullOnly"),
    ("B-A (compact_ld vs Native+)", "PHT_v3_k5_Atomic", "Native_Dynamic_QP_Plus"),
)


def boot_ci(values: list[float], n_boot: int = 30_000, seed: int = 20261216) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "win_rate": 0.0, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": round(float(np.mean(arr)), 4),
        "ci_lo": round(float(lo), 4),
        "ci_hi": round(float(hi), 4),
        "win_rate": round(float(np.mean(arr > 0.0)), 4),
        "n": len(arr),
    }


def load_canonical_blocks(split: str) -> list[dict[str, Any]]:
    data = json.loads(CANONICAL_MANIFEST.read_bytes())
    return list(data[split])


def build_jobs_for_split(split: str, blocks: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    order = list(blocks)
    rng.shuffle(order)
    jobs: list[dict[str, Any]] = []
    for base_job in order:
        mlist = list(METHODS)
        rng.shuffle(mlist)
        for m in mlist:
            spec = p2v.METHOD_SPECS[m]
            j = dict(base_job)
            j["profile"] = f"v3_overlap_{split}"
            j["split"] = split
            j["method"] = m
            j["runner"] = spec["runner"]
            j["codec_key"] = spec.get("codec_key", spec.get("h264_kind"))
            jobs.append(j)
    return jobs


def extract_metrics(folder: Path) -> dict[str, Any]:
    s = json.loads((folder / "summary.json").read_bytes())
    tx = json.loads((folder / "sender/sender.json").read_bytes())
    rx = json.loads((folder / "receiver/receiver.json").read_bytes())
    ut = tx.get("unit_timings", [])
    enc_p = [
        (u["t_encode_end"] - u["t_encode_start"]) * 1000.0
        for u in ut
        if int(u.get("frame", u.get("fid", 0))) > 0
        and u.get("t_encode_end") is not None
        and u.get("t_encode_start") is not None
    ]
    qps = [
        float(u["qp"])
        for u in ut
        if int(u.get("frame", u.get("fid", 0))) > 0 and u.get("qp") is not None
    ]

    events = rx.get("events", [])
    pass1_units: set[int] = set()
    commit_units: set[int] = set()
    pass1_ms: list[float] = []
    pass2_ms: list[float] = []
    single_ms: list[float] = []
    recov_cnt = 0
    for ev in events:
        k = ev.get("kind")
        if k == "REFERENCE_RECOVERY":
            recov_cnt += 1
        elif k == "REFERENCE_COMMITTED":
            commit_units.add(int(ev["unit"]))
        elif k == "DECODE_DONE":
            uid = int(ev["unit"])
            if uid == 0:
                continue
            stage = int(ev.get("stage", 0))
            render = bool(ev.get("render", True))
            ms = float(ev.get("decode_ms", 0.0))
            if not render and stage < 5:
                pass1_units.add(uid)
                pass1_ms.append(ms)
            elif render:
                if uid in pass1_units:
                    pass2_ms.append(ms)
                else:
                    single_ms.append(ms)

    pb = rx.get("playback", [])
    # Exclude I-frames (stage==1 and periodic intra units with frame==0 or no dependency);
    # P-frames in playback have frame > 0 and reference_stage > 0; check unit_timings intra heuristic too.
    intra_frames = {0}
    for u in ut:
        fid = int(u.get("frame", u.get("fid", 0)))
        if fid > 0 and int(u.get("base_bytes", 0)) > 15_000 and int(u.get("opt_bytes", 0)) == 0:
            intra_frames.add(fid)
    pb_p = [
        r for r in pb
        if int(r.get("frame", -1)) not in intra_frames and int(r.get("reference_stage", 0)) > 0
    ]
    k1_cnt = sum(1 for r in pb_p if int(r["reference_stage"]) == 1)
    degraded_ontime = sum(
        1 for r in pb
        if int(r.get("frame", -1)) not in intra_frames and not r.get("missed") and 0 < int(r.get("stage", 0)) < 5
    )
    rendered_p = len(pass2_ms) + len(single_ms)
    enq_max_stage: dict[int, int] = {}
    for ev in tx.get("events", []):
        if ev.get("kind") == "PACKET_ENQUEUED":
            uid = int(ev["unit"])
            if uid == 0:
                continue
            stg = int(ev.get("selected_stage", 0))
            if stg > enq_max_stage.get(uid, 0):
                enq_max_stage[uid] = stg
    tx_stage_counts = Counter(enq_max_stage.values())
    n_tx_p = max(1, len(enq_max_stage))
    rx_stage_counts: Counter[int] = Counter()
    ontime_p = 0
    for r in pb:
        uid = r.get("unit_id")
        if uid is None or int(uid) == 0 or int(r.get("reference_stage", 0)) <= 0 or r.get("missed"):
            continue
        if int(r.get("reference_stage", 0)) == 1 and int(r.get("stage", 0)) == 1:
            continue
        ontime_p += 1
        rx_stage_counts[int(r.get("stage", 0))] += 1
    render_counts: Counter[int] = Counter()
    for ev in events:
        if ev.get("kind") == "DECODE_DONE" and bool(ev.get("render", True)) and int(ev["unit"]) > 0:
            render_counts[int(ev["unit"])] += 1
    pass3_rerenders = sum(max(0, c - 1) for c in render_counts.values())
    denom_rx = max(1, ontime_p)
    return {
        "qoe": float(s["qoe"]),
        "vmaf": float(s["mean_vmaf"]),
        "fps": float(s["playback_fps"]),
        "dmr": float(s["deadline_miss_rate"]),
        "sr": float(s["stall_ratio"]),
        "smooth_db": float(s.get("mean_quality_change_db", 0.0)),
        "age95": float(s["l_e2e_age_p95_ms"]) if s.get("l_e2e_age_p95_ms") is not None else None,
        "wire_kb": round(float(tx.get("udp_wire_bytes_sent", 0)) / 1000.0, 1),
        "rtx_pkts": int(tx.get("udp_retrans_packets", 0)),
        "fec_rec": int(rx.get("udp_fec_recovered_packets", 0)),
        "recov_cnt": recov_cnt,
        "cancelled_opt_kb": round(float(tx.get("udp_cancelled_opt_bytes", 0)) / 1000.0, 1),
        "mean_qp": round(float(np.mean(qps)), 2) if qps else None,
        "enc_p_ms": round(float(np.mean(enc_p)), 2) if enc_p else 0.0,
        "dec_single_ms": round(float(np.mean(single_ms)), 2) if single_ms else None,
        "dec_pass1_ms": round(float(np.mean(pass1_ms)), 2) if pass1_ms else None,
        "dec_pass2_ms": round(float(np.mean(pass2_ms)), 2) if pass2_ms else None,
        "overlap_pct": round(100.0 * len(pass2_ms) / max(1, rendered_p), 1),
        "wasted_p1": len(pass1_units - commit_units),
        "k1_pct": round(100.0 * k1_cnt / max(1, len(pb_p)), 1),
        "degraded_ontime": degraded_ontime,
        "partial_decoded_frames": int(rx.get("partial_decoded_frames", 0)),
        "fast_resync_count": int(tx.get("grace_telemetry", {}).get("fast_resync_count", 0)),
        "tx_suffix_pct": round(100.0 * sum(v for k, v in tx_stage_counts.items() if k > 5) / n_tx_p, 1),
        "rx_suffix_pct": round(100.0 * sum(v for k, v in rx_stage_counts.items() if k > 5) / denom_rx, 1),
        "rx_s5_pct": round(100.0 * rx_stage_counts.get(5, 0) / denom_rx, 1),
        "rx_s6_pct": round(100.0 * rx_stage_counts.get(6, 0) / denom_rx, 1),
        "rx_s7_pct": round(100.0 * rx_stage_counts.get(7, 0) / denom_rx, 1),
        "rx_s8_pct": round(100.0 * rx_stage_counts.get(8, 0) / denom_rx, 1),
        "pass3_rerenders": pass3_rerenders,
        "audit_ok": bool(s.get("audit_zero_reads")),
    }


def summarize_blocks(
    title: str,
    block_records: list[dict[str, Any]],
    *,
    cluster_by_scenario: bool = True,
) -> dict[str, Any]:
    print(f"\n================ {title} (N={len(block_records)} blocks) ================", flush=True)
    out_methods: dict[str, Any] = {}
    for m in METHODS:
        xs = [b["methods"][m] for b in block_records]
        p1s = [x["dec_pass1_ms"] for x in xs if x["dec_pass1_ms"] is not None]
        p2s = [x["dec_pass2_ms"] for x in xs if x["dec_pass2_ms"] is not None]
        sgs = [x["dec_single_ms"] for x in xs if x["dec_single_ms"] is not None]
        ages = [x["age95"] for x in xs if x["age95"] is not None]
        row = {
            "qoe": round(float(np.mean([x["qoe"] for x in xs])), 4),
            "vmaf": round(float(np.mean([x["vmaf"] for x in xs])), 2),
            "fps": round(float(np.mean([x["fps"] for x in xs])), 2),
            "dmr": round(float(np.mean([x["dmr"] for x in xs])), 4),
            "sr": round(float(np.mean([x["sr"] for x in xs])), 4),
            "age95": round(float(np.mean(ages)), 1) if ages else None,
            "enc_p_ms": round(float(np.mean([x["enc_p_ms"] for x in xs])), 2),
            "enc_p_max_ms": round(float(max(x["enc_p_ms"] for x in xs)), 2),
            "dec_single_ms": round(float(np.mean(sgs)), 2) if sgs else None,
            "dec_pass1_ms": round(float(np.mean(p1s)), 2) if p1s else None,
            "dec_pass2_ms": round(float(np.mean(p2s)), 2) if p2s else None,
            "overlap_pct": round(float(np.mean([x["overlap_pct"] for x in xs])), 1),
            "wasted_p1_total": int(sum(x["wasted_p1"] for x in xs)),
            "k1_pct": round(float(np.mean([x["k1_pct"] for x in xs])), 1),
            "cancelled_kb": round(float(np.mean([x["cancelled_opt_kb"] for x in xs])), 1),
            "audit_all_ok": all(x["audit_ok"] for x in xs),
        }
        out_methods[m] = row
        print(
            f"  {m:28s} | QoE={row['qoe']:+.4f} V={row['vmaf']:5.2f} DMR={row['dmr']:.4f} "
            f"SR={row['sr']:.4f} Age95={row['age95']!s:>5s}ms | enc={row['enc_p_ms']:4.1f}(max {row['enc_p_max_ms']:4.1f}) "
            f"ov={row['overlap_pct']:4.1f}% p1={row['dec_pass1_ms']!s:>5s} p2={row['dec_pass2_ms']!s:>5s} "
            f"wp1={row['wasted_p1_total']} k1={row['k1_pct']:4.1f}% audit={row['audit_all_ok']}",
            flush=True,
        )

    out_pairs: dict[str, Any] = {}
    print("  Paired Bootstrap 95% CIs (30,000 resamples):", flush=True)
    for label, m1, m0 in PAIRS:
        deltas = [b["methods"][m1]["qoe"] - b["methods"][m0]["qoe"] for b in block_records]
        blk_ci = boot_ci(deltas)
        dv = round(float(np.mean([b["methods"][m1]["vmaf"] - b["methods"][m0]["vmaf"] for b in block_records])), 2)
        ddmr = round(float(np.mean([b["methods"][m1]["dmr"] - b["methods"][m0]["dmr"] for b in block_records])), 4)
        dsr = round(float(np.mean([b["methods"][m1]["sr"] - b["methods"][m0]["sr"] for b in block_records])), 4)
        entry: dict[str, Any] = {"block_ci": blk_ci, "dVMAF": dv, "dDMR": ddmr, "dSR": dsr}
        msg = (
            f"    {label:32s}: blk={blk_ci['mean']:+.4f} [{blk_ci['ci_lo']:+.4f}, {blk_ci['ci_hi']:+.4f}] "
            f"win={blk_ci['win_rate']*100:4.1f}%"
        )
        if cluster_by_scenario:
            by_sc: dict[str, list[float]] = defaultdict(list)
            for b, d in zip(block_records, deltas, strict=True):
                by_sc[b["scenario"]].append(d)
            sc_means = [float(np.mean(vs)) for _, vs in sorted(by_sc.items())]
            cl_ci = boot_ci(sc_means)
            entry["cluster_ci"] = cl_ci
            msg += f" | traj_cluster(K={cl_ci['n']})=[{cl_ci['ci_lo']:+.4f}, {cl_ci['ci_hi']:+.4f}]"
        msg += f" | dV={dv:+.2f} dDMR={ddmr:+.4f} dSR={dsr:+.4f}"
        print(msg, flush=True)
        out_pairs[label] = entry

    return {"n_blocks": len(block_records), "methods": out_methods, "pairs": out_pairs}


def _gpu_compute_pids() -> set[int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return set()
    pids: set[int] = set()
    for line in out.splitlines():
        s = line.strip()
        if s.isdigit():
            pids.add(int(s))
    return pids


def _wait_gpu_clear(own_pids: set[int], poll_s: float = 15.0) -> None:
    waited = False
    while True:
        foreign = _gpu_compute_pids() - own_pids
        if not foreign:
            if waited:
                print(time.strftime("%H:%M:%S"), "[GPU-guard] external GPU processes exited; resuming!", flush=True)
            return
        if not waited:
            print(
                time.strftime("%H:%M:%S"),
                f"[GPU-guard] pausing: foreign GPU PIDs detected {sorted(foreign)}",
                flush=True,
            )
            waited = True
        time.sleep(poll_s)


def _mean_enc_p_ms(folder: Path) -> float:
    tx_path = folder / "sender/sender.json"
    if not tx_path.is_file():
        return 0.0
    tx = json.loads(tx_path.read_bytes())
    ep = [
        (u["t_encode_end"] - u["t_encode_start"]) * 1000.0
        for u in tx.get("unit_timings", [])
        if int(u.get("frame", u.get("fid", 0))) > 0
        and u.get("t_encode_end") is not None
        and u.get("t_encode_start") is not None
    ]
    return float(np.mean(ep)) if ep else 0.0


def execute_todo_jobs(
    todo: list[dict[str, Any]],
    *,
    folder_fn,
    videos: dict[str, Any],
    cal_manifest: dict[str, Any],
    max_clean_enc_ms: float = 27.5,
    grace_max_clean_enc_ms: float = 95.0,
    prefix: str = "v3ov-",
    cpu_workers: int = 1,
) -> None:
    """Run CPU-only baselines immediately (no GPU wait), then GPU neural jobs with GPU-contention guard."""
    if not todo:
        return
    cpu_todo = [j for j in todo if j["runner"] != "neural"]
    gpu_todo = [j for j in todo if j["runner"] == "neural"]
    t0 = time.monotonic()
    total = len(todo)
    done = 0

    with ExitStack() as stack:
        shm_ok = Path("/dev/shm").is_dir() and shutil.disk_usage("/dev/shm").free >= 8 * 1024**3
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=prefix, dir="/dev/shm" if shm_ok else None)))
        common.REF_YUV_CACHE = scratch
        refs = {k: common.cached_ref_yuv(v, k) for k, v in videos.items()}
        pool = stack.enter_context(concurrent.futures.ThreadPoolExecutor(max_workers=2))
        pending: list[concurrent.futures.Future] = []

        # Phase 1: CPU-only baselines (H.264 WebRTC GCC / MAE Style) — zero GPU dependency
        if cpu_todo:
            n_cpu = max(1, int(cpu_workers))
            print(
                f"[CPU-phase] running {len(cpu_todo)} H.264 baseline runs "
                f"(no GPU required, workers={n_cpu})",
                flush=True,
            )
            if n_cpu == 1:
                for job in cpu_todo:
                    done += 1
                    folder = folder_fn(job)
                    if done == 1 or done % 24 == 0 or done == len(cpu_todo):
                        el = time.monotonic() - t0
                        eta_m = (el / max(1, done)) * (total - done) / 60.0
                        print(
                            time.strftime("%H:%M:%S"),
                            f"[CPU {done:3d}/{total} {el/60:5.1f}m ETA {eta_m:5.1f}m]",
                            job["split"],
                            job["group"],
                            job["method"],
                            flush=True,
                        )
                    p2v.run_one_session(folder, job, scratch)
                    pending.append(
                        pool.submit(p2v.score_session, folder, videos[job["video"]], refs[job["video"]], cal_manifest)
                    )
                    if len(pending) >= 3:
                        pending.pop(0).result()
                for fut in pending:
                    fut.result()
                pending.clear()
            else:
                lock = threading.Lock()

                def _run_cpu_job(job: dict[str, Any]) -> dict[str, Any]:
                    folder = folder_fn(job)
                    p2v.run_one_session(folder, job, scratch)
                    p2v.score_session(folder, videos[job["video"]], refs[job["video"]], cal_manifest)
                    return job

                with concurrent.futures.ThreadPoolExecutor(max_workers=n_cpu) as cpu_pool:
                    futs = [cpu_pool.submit(_run_cpu_job, job) for job in cpu_todo]
                    for fut in concurrent.futures.as_completed(futs):
                        job = fut.result()
                        with lock:
                            done += 1
                            if done == 1 or done % 24 == 0 or done == len(cpu_todo):
                                el = time.monotonic() - t0
                                eta_m = (el / max(1, done)) * (total - done) / 60.0
                                print(
                                    time.strftime("%H:%M:%S"),
                                    f"[CPU {done:3d}/{total} {el/60:5.1f}m ETA {eta_m:5.1f}m]",
                                    job["split"],
                                    job["group"],
                                    job["method"],
                                    flush=True,
                                )

        # Phase 2: GPU neural runs with automatic foreign-PID pause + enc_p_ms contention guard
        if gpu_todo:
            print(f"[GPU-phase] waiting for idle GPU for {len(gpu_todo)} neural runs...", flush=True)
            _wait_gpu_clear(set())
            pre_pids = _gpu_compute_pids()
            p2v.start_neural_workers(stack, scratch, active_codec_keys={j["codec_key"] for j in gpu_todo})
            own_pids = _gpu_compute_pids() - pre_pids
            print(f"[GPU-guard] registered own neural worker GPU PIDs: {sorted(own_pids)}", flush=True)
            block_groups: list[list[dict[str, Any]]] = []
            by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
            for job in gpu_todo:
                key = (job["split"], job["group"])
                if key not in by_key:
                    by_key[key] = []
                    block_groups.append(by_key[key])
                by_key[key].append(job)

            for grp_jobs in block_groups:
                for attempt in range(4):
                    _wait_gpu_clear(own_pids)
                    enc_checks: list[tuple[float, float]] = []
                    for job in grp_jobs:
                        idx_disp = done + 1 if attempt == 0 else done
                        folder = folder_fn(job)
                        if attempt > 0 and folder.exists():
                            shutil.rmtree(folder)
                        if attempt == 0:
                            done += 1
                        if idx_disp == len(cpu_todo) + 1 or idx_disp % 24 == 0 or idx_disp == total:
                            el = time.monotonic() - t0
                            eta_m = (el / max(1, done)) * (total - done) / 60.0
                            print(
                                time.strftime("%H:%M:%S"),
                                f"[GPU {idx_disp:3d}/{total} {el/60:5.1f}m ETA {eta_m:5.1f}m]",
                                job["split"],
                                job["group"],
                                job["method"],
                                flush=True,
                            )
                        p2v.run_one_session(folder, job, scratch)
                        cap_ms = grace_max_clean_enc_ms if job["codec_key"] == "grace_webrtc" else max_clean_enc_ms
                        enc_checks.append((_mean_enc_p_ms(folder), cap_ms))
                        pending.append(
                            pool.submit(
                                p2v.score_session, folder, videos[job["video"]], refs[job["video"]], cal_manifest
                            )
                        )
                        if len(pending) >= 3:
                            pending.pop(0).result()
                    foreign_now = _gpu_compute_pids() - own_pids
                    if not foreign_now and all(enc <= cap for enc, cap in enc_checks):
                        break
                    for fut in pending:
                        fut.result()
                    pending.clear()
                    print(
                        time.strftime("%H:%M:%S"),
                        f"[GPU-guard] RETRY block {grp_jobs[0]['split']}/{grp_jobs[0]['group']}: "
                        f"enc_p_ms={[round(x, 1) for x, _ in enc_checks]} foreign={sorted(foreign_now)}",
                        flush=True,
                    )
                    time.sleep(15.0)
            for fut in pending:
                fut.result()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--splits", nargs="+", default=["main24", "holdout24", "exp5"])
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--max-clean-enc-ms", type=float, default=27.5)
    parser.add_argument("--grace-max-clean-enc-ms", type=float, default=95.0)
    parser.add_argument("--cpu-workers", type=int, default=1)
    args = parser.parse_args()

    out_root: Path = args.out
    out_root.mkdir(parents=True, exist_ok=True)
    cohort = json.loads(p2v.COHORT_MANIFEST.read_bytes())["streaming_test"]
    video_map = {r["name"]: r["path"] for r in cohort if r["name"] in VIDEOS}
    videos = {k: suite.read_prepared(Path(p)) for k, p in video_map.items()}
    cal_manifest = json.loads(p2v.FROZEN_CAL_MANIFEST.read_bytes())

    split_blocks: dict[str, list[dict[str, Any]]] = {}
    all_jobs: list[dict[str, Any]] = []
    allowed_methods = set(args.methods) if args.methods else set(METHODS)
    for idx_s, split in enumerate(args.splits):
        blocks = load_canonical_blocks(split)
        split_blocks[split] = blocks
        all_jobs.extend(j for j in build_jobs_for_split(split, blocks, seed=20261216 + idx_s) if j["method"] in allowed_methods)

    todo = [j for j in all_jobs if not (out_root / j["split"] / j["group"] / j["method"] / "summary.json").is_file()]
    print(f"[v3_overlap full eval] splits={args.splits} total_runs={len(all_jobs)} remaining={len(todo)}", flush=True)

    execute_todo_jobs(
        todo,
        folder_fn=lambda j: out_root / j["split"] / j["group"] / j["method"],
        videos=videos,
        cal_manifest=cal_manifest,
        max_clean_enc_ms=args.max_clean_enc_ms,
        grace_max_clean_enc_ms=args.grace_max_clean_enc_ms,
        prefix="v3ov-",
        cpu_workers=args.cpu_workers,
    )
    if args.methods and set(args.methods) != set(METHODS):
        print(f"[v3_overlap] partial --methods run complete; skipping full {len(METHODS)}-method summary.", flush=True)
        return 0

    # Collect and summarize each split + combined 48-trace real panel
    all_summaries: dict[str, Any] = {}
    records_by_split: dict[str, list[dict[str, Any]]] = {}
    for split in args.splits:
        recs: list[dict[str, Any]] = []
        for b in split_blocks[split]:
            rec = {
                "split": split,
                "group": b["group"],
                "scenario": b["scenario"],
                "video": b["video"],
                "category": b.get("category", ""),
                "trace_cv": b.get("trace_cv"),
                "trace_mean_mbps": b.get("trace_mean_mbps"),
                "methods": {
                    m: extract_metrics(out_root / split / b["group"] / m)
                    for m in METHODS
                },
            }
            recs.append(rec)
        records_by_split[split] = recs
        split_sum = summarize_blocks(
            f"SPLIT: {split}",
            recs,
            cluster_by_scenario=(split in ("main24", "holdout24")),
        )
        # Category / scenario breakdowns
        by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        key_field = "scenario" if split == "exp5" else "category"
        for r in recs:
            by_cat[str(r[key_field])].append(r)
        cat_out: dict[str, Any] = {}
        print(f"  --- Breakdown by {key_field} ({split}) ---", flush=True)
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
                f"    {cat:22s} (N={len(crs):2d}) | A={qa:+.3f} | B-A={qb-qa:+.3f} "
                f"C-A={qc-qa:+.3f} | C-B={qc-qb:+.3f} | C_ov={ovc:4.1f}%",
                flush=True,
            )
        split_sum["breakdown"] = cat_out
        split_sum["blocks"] = recs
        (out_root / split / f"v3_overlap_{split}_summary.json").write_text(json.dumps(split_sum, indent=2))
        all_summaries[split] = {k: v for k, v in split_sum.items() if k != "blocks"}

    if "main24" in records_by_split and "holdout24" in records_by_split:
        comb = [*records_by_split["main24"], *records_by_split["holdout24"]]
        all_summaries["real48_combined"] = summarize_blocks(
            "COMBINED 48 REAL TRACES (main24 + holdout24)",
            comb,
            cluster_by_scenario=True,
        )
        smooth = [r for r in comb if r.get("trace_cv") is not None and float(r["trace_cv"]) < 0.25]
        volatile = [r for r in comb if r.get("trace_cv") is not None and float(r["trace_cv"]) >= 0.25]
        if smooth:
            all_summaries["real48_smooth_cv_lt_0p25"] = summarize_blocks(
                "REAL48 SMOOTH (CV < 0.25)", smooth, cluster_by_scenario=True,
            )
        if volatile:
            all_summaries["real48_volatile_cv_ge_0p25"] = summarize_blocks(
                "REAL48 VOLATILE (CV >= 0.25)", volatile, cluster_by_scenario=True,
            )

    if "exp5" in records_by_split:
        e5 = records_by_split["exp5"]
        rand_recs = [r for r in e5 if r["scenario"].startswith("rand_loss_")]
        burst_recs = [r for r in e5 if r["scenario"].startswith("ge_burst_")]
        if rand_recs:
            all_summaries["exp5_random_loss"] = summarize_blocks("EXP5 RANDOM LOSS (0.1%-5%)", rand_recs, cluster_by_scenario=False)
        if burst_recs:
            all_summaries["exp5_burst_loss"] = summarize_blocks("EXP5 BURST LOSS (mod+heavy)", burst_recs, cluster_by_scenario=False)

    (out_root / "v3_overlap_master_summary.json").write_text(json.dumps(all_summaries, indent=2))
    print(f"\nSaved master summary to {out_root / 'v3_overlap_master_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
