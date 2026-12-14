"""Stage 1 kernel-UDP verification: ATS_PHT_v2_Adaptive vs Native_Dynamic_QP_Plus & ATS_PHT_v2_kref1."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from benchmarks.run_rtc_phase2_verify import (
    COHORT_MANIFEST,
    FROZEN_CAL_MANIFEST,
    METHOD_SPECS,
    ROOT,
    _mean_opt,
    build_scenarios,
    run_one_session,
    score_session,
    start_neural_workers,
)

TRACE_MANIFEST = ROOT / "artifacts/dynamic_streaming_eval/manifests/trace_manifest.json"
METHODS = ("Native_Dynamic_QP_Plus", "PHT_v2_FullOnly", "ATS_PHT_v2_kref1", "ATS_PHT_v2_Adaptive")
SYNTH_VIDEOS = ("ReadySteadyGo", "Beauty", "mae_lecture")
REAL_VIDEOS = ("ReadySteadyGo", "Beauty")
SYNTH_SCENARIOS = {
    "stable_5mbps_200ms",
    "cliff_10to2_150ms",
    "cliff_5to0p8_150ms",
    "osc_4to0p6_250ms_200ms",
    "loss5_150ms",
}
REAL_TRACE_SLICE = (
    "N4_stationary_4g5g_hsdpa_120",
    "N3_congested_wifi_oboe_trace_108",
    "N3_congested_wifi_oboe_trace_313",
    "N6_driving_handover_beyond_train_30",
    "N6_driving_handover_car.snaroya-smestad-report.2011-02-14_2051CET.log",
    "N8_shared_uplink_train_b62",
)


def _trace_lookup() -> dict[str, dict[str, Any]]:
    tm = json.loads(TRACE_MANIFEST.read_bytes())
    out: dict[str, dict[str, Any]] = {}
    for fam, items in tm["scenarios"].items():
        for it in items:
            out[it["name"]] = {"family": fam, **it}
    return out


def build_jobs(trace_dir: Path, video_map: dict[str, str], *, seed: int = 20261230) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    jobs: list[dict[str, Any]] = []

    # 1. Synthetic RTC suite (5 scenarios x 3 videos x 4 methods = 60 runs)
    synth_raw = [sc for sc in build_scenarios(trace_dir, profile="phase2c") if sc["scenario"] in SYNTH_SCENARIOS]
    synth_blocks = [(sc, v) for sc in synth_raw for v in SYNTH_VIDEOS]
    rng.shuffle(synth_blocks)
    for sc, vname in synth_blocks:
        sc_name = sc["scenario"]
        if sc_name == "cliff_10to2_150ms":
            sc_name = "cliff_10to2_150ms_p1"
        elif sc_name == "cliff_5to0p8_150ms":
            sc_name = "cliff_5to0p8_150ms_p1"
        m_list = list(METHODS)
        rng.shuffle(m_list)
        for m in m_list:
            spec = METHOD_SPECS[m]
            jobs.append({
                "suite": "synthetic",
                "profile": "stage1_synth",
                "scenario": sc_name,
                "video": vname,
                "video_path": video_map[vname],
                "method": m,
                "runner": spec["runner"],
                "codec_key": spec["codec_key"],
                "group": f"synthetic/{sc_name}/{vname}",
                "trace_path": sc["trace_path"],
                "constant_mbps": sc["constant_mbps"],
                "initial_mbps": sc["initial_mbps"],
                "delay_ms": sc["delay_ms"],
                "rtt_ms": 30.0,
                "jitter_ms": 5.0,
                "queue_ms": 80.0,
                "loss_pct": sc["loss_pct"],
                "phase_offset_s": sc["phase_offset_s"],
                "burst_cross_traffic": sc["burst_cross_traffic"],
                "timeout_s": 180.0,
            })

    # 2. Real-trace 6-regime slice (6 traces x 2 videos x 4 methods = 48 runs)
    tmap = _trace_lookup()
    real_blocks = [(tname, v) for tname in REAL_TRACE_SLICE for v in REAL_VIDEOS]
    rng.shuffle(real_blocks)
    for tname, vname in real_blocks:
        ent = tmap[tname]
        tpath = ROOT / "artifacts/dynamic_streaming_eval/traces/test" / tname
        assert tpath.is_file(), f"Missing trace: {tpath}"
        m_list = list(METHODS)
        rng.shuffle(m_list)
        for m in m_list:
            spec = METHOD_SPECS[m]
            jobs.append({
                "suite": "real6",
                "profile": "stage1_real6",
                "scenario": f"real_{tname}",
                "video": vname,
                "video_path": video_map[vname],
                "method": m,
                "runner": spec["runner"],
                "codec_key": spec["codec_key"],
                "group": f"real6/{tname}/{vname}",
                "trace_path": str(tpath),
                "constant_mbps": float(ent["mean_mbps"]),
                "initial_mbps": 3.0,
                "delay_ms": 150,
                "rtt_ms": float(ent["rtt_ms"]),
                "jitter_ms": float(ent["jitter_ms"]),
                "queue_ms": 80.0,
                "loss_pct": 0.0,
                "phase_offset_s": 0.0,
                "burst_cross_traffic": None,
                "timeout_s": 180.0,
            })
    return jobs


def _score_stage1(folder: Path, video: Any, ref_yuv: Path, cal_manifest: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
    row = score_session(folder, video, ref_yuv, cal_manifest)
    tx = json.loads((folder / "sender/sender.json").read_bytes())
    krefs = [
        int(e["reference_stage"])
        for e in tx.get("events", [])
        if e.get("kind") == "ENCODING_PLAN" and not e.get("intra")
    ]
    n_k = len(krefs)
    row["suite"] = job["suite"]
    row["k1_frac"] = round(sum(1 for k in krefs if k == 1) / n_k, 4) if n_k else None
    row["k5_frac"] = round(sum(1 for k in krefs if k == 5) / n_k, 4) if n_k else None
    tmp = folder / "summary.tmp"
    tmp.write_text(json.dumps(row))
    tmp.replace(folder / "summary.json")
    return row


def aggregate_stage1(out_dir: Path) -> dict[str, Any]:
    rows = [
        json.loads(sp.read_bytes())
        for sp in sorted(out_dir.rglob("summary.json"))
        if sp.parent != out_dir
    ]
    by_suite_method: dict[str, dict[str, dict[str, Any]]] = {}
    by_sc_method: dict[str, dict[str, dict[str, Any]]] = {}
    for suite_name in ("synthetic", "real6"):
        sub = [r for r in rows if r.get("suite") == suite_name]
        by_suite_method[suite_name] = {}
        for m in METHODS:
            items = [r for r in sub if r["method"] == m]
            if not items:
                continue
            by_suite_method[suite_name][m] = {
                "n": len(items),
                "mean_vmaf": _mean_opt([x["mean_vmaf"] for x in items]),
                "playback_fps": _mean_opt([x["playback_fps"] for x in items]),
                "deadline_miss_rate": _mean_opt([x["deadline_miss_rate"] for x in items]),
                "l_e2e_age_p95_ms": _mean_opt([x["l_e2e_age_p95_ms"] for x in items]),
                "eta_useful": _mean_opt([x["eta_useful"] for x in items]),
                "k1_frac": _mean_opt([x.get("k1_frac") for x in items]),
                "k5_frac": _mean_opt([x.get("k5_frac") for x in items]),
                "qoe": _mean_opt([x["qoe"] for x in items]),
            }
    for sc in sorted({r["scenario"] for r in rows}):
        by_sc_method[sc] = {}
        for m in METHODS:
            items = [r for r in rows if r["scenario"] == sc and r["method"] == m]
            if not items:
                continue
            by_sc_method[sc][m] = {
                "n": len(items),
                "mean_vmaf": _mean_opt([x["mean_vmaf"] for x in items]),
                "playback_fps": _mean_opt([x["playback_fps"] for x in items]),
                "deadline_miss_rate": _mean_opt([x["deadline_miss_rate"] for x in items]),
                "l_e2e_age_p95_ms": _mean_opt([x["l_e2e_age_p95_ms"] for x in items]),
                "eta_useful": _mean_opt([x["eta_useful"] for x in items]),
                "k1_frac": _mean_opt([x.get("k1_frac") for x in items]),
                "k5_frac": _mean_opt([x.get("k5_frac") for x in items]),
                "qoe": _mean_opt([x["qoe"] for x in items]),
            }

    summary = {
        "total_runs": len(rows),
        "all_audit_zero": all(r["audit_zero_reads"] for r in rows),
        "all_rc_zero": all(r["tx_rc"] == 0 and r["rx_rc"] == 0 for r in rows),
        "by_suite_method": by_suite_method,
        "by_scenario_method": by_sc_method,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    md = ["# Stage 1 Verification Report: Adaptive `k_ref` + Stage-Atomic Cancel + `delivery_bps` + Fused Render\n"]
    md.append(f"- Total runs: **{len(rows)}** | `all_audit_zero`: `{summary['all_audit_zero']}` | `all_rc_zero`: `{summary['all_rc_zero']}`\n")
    for sname in ("synthetic", "real6"):
        md.append(f"## Pooled Suite: `{sname}`\n")
        md.append("| Method | N | VMAF | FPS | DMR | Age95 (ms) | Eta | k1% | k5% | QoE |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m in METHODS:
            x = by_suite_method.get(sname, {}).get(m)
            if not x:
                continue
            k1s = f"{100 * x['k1_frac']:.1f}%" if x["k1_frac"] is not None else "—"
            k5s = f"{100 * x['k5_frac']:.1f}%" if x["k5_frac"] is not None else "—"
            md.append(
                f"| {m} | {x['n']} | {x['mean_vmaf']:.2f} | {x['playback_fps']:.2f} | "
                f"{x['deadline_miss_rate']:.4f} | {x['l_e2e_age_p95_ms']!s} | {x['eta_useful']:.3f} | "
                f"{k1s} | {k5s} | {x['qoe']:+.4f} |"
            )
        md.append("")
    md.append("## Per-Scenario Detail (`ATS_PHT_v2_Adaptive` vs `Native_Dynamic_QP_Plus` vs `ATS_PHT_v2_kref1`)\n")
    for sc, mmap in by_sc_method.items():
        md.append(f"### `{sc}`\n")
        md.append("| Method | VMAF | FPS | DMR | Age95 (ms) | Eta | k1% | QoE |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for m in METHODS:
            x = mmap.get(m)
            if not x:
                continue
            k1s = f"{100 * x['k1_frac']:.1f}%" if x["k1_frac"] is not None else "—"
            md.append(
                f"| {m} | {x['mean_vmaf']:.2f} | {x['playback_fps']:.2f} | {x['deadline_miss_rate']:.4f} | "
                f"{x['l_e2e_age_p95_ms']!s} | {x['eta_useful']:.3f} | {k1s} | {x['qoe']:+.4f} |"
            )
        md.append("")
    (out_dir / "STAGE1_REPORT.md").write_text("\n".join(md) + "\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/rtc_eval/stage1_verify")
    args = parser.parse_args()
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    from benchmarks import dynamic_eval_common as common
    from benchmarks import run_level2_kernel_tcp_suite as suite

    cohort = json.loads(COHORT_MANIFEST.read_bytes())["streaming_test"]
    video_map = {r["name"]: r["path"] for r in cohort if r["name"] in SYNTH_VIDEOS}
    videos = {k: suite.read_prepared(Path(vp)) for k, vp in video_map.items()}
    cal_manifest = json.loads(FROZEN_CAL_MANIFEST.read_bytes())

    with ExitStack() as stack:
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="rtc-st1-", dir="/dev/shm")))
        jobs = build_jobs(scratch / "traces", video_map)
        todo = [j for j in jobs if not (out_dir / j["group"] / j["method"] / "summary.json").is_file()]
        if todo:
            common.REF_YUV_CACHE = scratch
            refs = {k: common.cached_ref_yuv(v, k) for k, v in videos.items()}
            active_codecs = {j["codec_key"] for j in todo if j["runner"] == "neural"}
            if active_codecs:
                start_neural_workers(stack, scratch, active_codec_keys=active_codecs)
            pool = stack.enter_context(concurrent.futures.ThreadPoolExecutor(max_workers=2))
            pending = []
            for idx, job in enumerate(todo, 1):
                folder = out_dir / job["group"] / job["method"]
                print(time.strftime("%F %T"), idx, "/", len(todo), job["group"], job["method"], flush=True)
                if not (folder / "net_ledger.json").exists():
                    run_one_session(folder, job, scratch)
                pending.append(pool.submit(_score_stage1, folder, videos[job["video"]], refs[job["video"]], cal_manifest, job))
                if len(pending) >= 3:
                    pending.pop(0).result()
            for fut in pending:
                fut.result()

    summary = aggregate_stage1(out_dir)
    print(f"STAGE1 COMPLETE: {summary['total_runs']} runs, all_audit_zero={summary['all_audit_zero']}, all_rc_zero={summary['all_rc_zero']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
