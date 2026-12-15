"""Exp 5: Packet Loss, Gilbert-Elliott Burst Loss, Reference Recovery, and Prefix Loss-Position Diagnostic."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.run_rtc_phase2_verify import (
    COHORT_MANIFEST,
    EXT_DUAL,
    FROZEN_CAL_MANIFEST,
    METHOD_SPECS,
    NATIVE_WEIGHTS,
    PHASE2C_METHODS,
    PHT_V2_WEIGHTS,
    PHT_V3_WEIGHTS,
    PY_NATIVE,
    ROOT,
    _mean_opt,
    run_one_session,
    score_session,
    start_neural_workers,
)

EXP5_VIDEOS = ("ReadySteadyGo", "Beauty", "mae_lecture")
LOSS_SCENARIOS = [
    {"scenario": "rand_loss_0p1pct", "loss_pct": 0.1, "burst_loss": None},
    {"scenario": "rand_loss_1pct", "loss_pct": 1.0, "burst_loss": None},
    {"scenario": "rand_loss_3pct", "loss_pct": 3.0, "burst_loss": None},
    {"scenario": "rand_loss_5pct", "loss_pct": 5.0, "burst_loss": None},
    {"scenario": "ge_burst_mod", "loss_pct": 0.0, "burst_loss": (1.0, 30.0)},
    {"scenario": "ge_burst_heavy", "loss_pct": 0.0, "burst_loss": (2.0, 25.0)},
]


def _exp5_methods(suite_name: str) -> tuple[tuple[str, ...], str, str, Path]:
    if suite_name == "v3":
        methods = (
            "Native_Dynamic_QP_Plus",
            "PHT_v3_FullOnly",
            "ATS_PHT_v3_Adaptive",
            "H264_WebRTC_GCC",
            "H264_MAE_Style",
        )
        return methods, "PHT_v3_FullOnly", "ATS_PHT_v3_Adaptive", PHT_V3_WEIGHTS
    return PHASE2C_METHODS, "PHT_v2_FullOnly", "ATS_PHT_v2_kref1", PHT_V2_WEIGHTS


def _worker_env() -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "4"
    env["ATS_EXTENSION_DIR"] = EXT_DUAL
    env["PYTHONPATH"] = f"{EXT_DUAL}:{ROOT / 'src'}:{ROOT / 'artifacts/env/native'}:{ROOT}"
    return env


def run_case_abc_worker(out_json: Path, *, suite_name: str = "v2", device: str = "cuda:0") -> None:
    """Isolated Case A/B/C prefix loss-position benchmark on ReadySteadyGo (60 frames, QP=48)."""
    from adaptivetokstream.backends.contracts import FrameBatch
    from adaptivetokstream.backends.registry import BackendConfig, build_backend
    from adaptivetokstream.cli import _seed
    from adaptivetokstream.media import read_prepared, write_json
    from adaptivetokstream.metrics import QualityMetrics, aggregate_quality
    from benchmarks.run_e1_codec_bench import _slice_video, _to_u8_tchw, _vmaf_parallel_batch

    _seed(272026)
    cohorts = json.loads(COHORT_MANIFEST.read_bytes())["streaming_test"]
    r_ent = next(r for r in cohorts if r["name"] == "ReadySteadyGo")
    video = _slice_video(read_prepared(Path(r_ent["path"])), 60)
    arr_ref = np.asarray(video.frames[: len(video.pts_us)])
    nframes = len(arr_ref)
    drop_f = 15
    rec_f = 30  # Simulated receiver-requested I-frame / reference recovery after base drop at f=15
    qm = QualityMetrics(device, perceptual=True, batch_size=8, include_dists=True)

    _, _, _, pht_ckpt = _exp5_methods(suite_name)
    # 1. Encode PHT-Tok-LD (k_ref=1, L=8) with I-frame at 0 and recovery I-frame at rec_f
    pht_b = build_backend(
        BackendConfig("pht_ld", variant="drec", layers=8, reference_stage=1, checkpoint=pht_ckpt, device=device)
    )
    enc_p = pht_b.create_encoder()
    dec_p = pht_b.create_decoder(isolated=pht_b.capabilities.isolate_native_peers)
    pht_units_no_rec = []
    pht_units_with_rec = []
    try:
        enc_p.reset()
        for fi in range(nframes):
            u = enc_p.encode(FrameBatch(arr_ref[fi : fi + 1], (fi,), (int(video.pts_us[fi]),)), qp=48, force_intra=(fi == 0))
            pht_units_no_rec.append(u)
        enc_p.reset()
        for fi in range(nframes):
            u = enc_p.encode(
                FrameBatch(arr_ref[fi : fi + 1], (fi,), (int(video.pts_us[fi]),)),
                qp=48,
                force_intra=(fi in (0, rec_f)),
            )
            pht_units_with_rec.append(u)

        results: list[dict[str, Any]] = []

        def _eval_pht_case(case_name: str, drop_mode: str) -> dict[str, Any]:
            dec_p.reset()
            units_src = pht_units_with_rec if drop_mode == "base" else pht_units_no_rec
            rec = np.empty_like(arr_ref)
            dropped_frames = 0
            last_valid = np.zeros_like(arr_ref[0])
            usable_stage = 8
            # In Case C (base drop), sender switches cleanly upon RTCP/NACK and recovers with an I-frame at rec_f
            lost_active = False
            for fi, u in enumerate(units_src):
                d = u.descriptor
                if fi == drop_f:
                    if drop_mode == "tail":
                        # Case A: packet in stages 6..8 dropped -> usable legal prefix stage 5
                        stg = 5
                        usable_stage = 5
                        r = dec_p.decode_fragment(d, 0, u.prefix(stg), stg, render=True)
                        last_valid = _to_u8_tchw(r.frames)[0]
                        rec[fi] = last_valid
                    elif drop_mode == "mid":
                        # Case B: packet in stage 3 dropped -> usable legal prefix stage 2
                        stg = 2
                        usable_stage = 2
                        r = dec_p.decode_fragment(d, 0, u.prefix(stg), stg, render=True)
                        last_valid = _to_u8_tchw(r.frames)[0]
                        rec[fi] = last_valid
                    else:
                        # Case C: Stage-1 base layer lost -> freeze + error propagation until recovery I-frame at rec_f
                        usable_stage = 0
                        lost_active = True
                        dropped_frames += 1
                        rec[fi] = last_valid
                elif lost_active and not d.is_intra:
                    dropped_frames += 1
                    rec[fi] = last_valid
                else:
                    lost_active = False
                    r = dec_p.decode_fragment(d, 0, u.prefix(d.full_stage), d.full_stage, render=True)
                    last_valid = _to_u8_tchw(r.frames)[0]
                    rec[fi] = last_valid
                dec_p.retire(d.unit_id)

            q = aggregate_quality(qm.compare_prefixes(arr_ref, [rec])[0])
            vmaf_val = float(_vmaf_parallel_batch(f"case_abc_rsg_{nframes}", arr_ref, [rec])[0])
            return {
                "codec": "PHT_Tok_kref1",
                "case": case_name,
                "drop_frame": drop_f,
                "usable_stage_at_drop": usable_stage,
                "affected_frames": dropped_frames,
                "vmaf": round(vmaf_val, 3),
                "psnr_db": round(float(q["mean_frame_psnr"]), 3),
                "lpips": round(float(q["lpips"]), 5) if "lpips" in q else None,
                "dists": round(float(q["dists"]), 5) if "dists" in q else None,
            }

        results.append(_eval_pht_case("CaseA_TailEnh_Drop", "tail"))
        results.append(_eval_pht_case("CaseB_MidEnh_Drop", "mid"))
        results.append(_eval_pht_case("CaseC_BaseLayer_Drop", "base"))
    finally:
        enc_p.close()
        dec_p.close()
        del pht_b

    # 2. Encode Native DCVC-UF-LD: atomic packet loss anywhere within frame drop_f renders frame undecodable
    nat_b = build_backend(BackendConfig("native_ld", variant="drec", checkpoint=NATIVE_WEIGHTS, device=device))
    enc_n = nat_b.create_encoder()
    dec_n = nat_b.create_decoder(isolated=nat_b.capabilities.isolate_native_peers)
    try:
        enc_n.reset()
        nat_units = [
            enc_n.encode(
                FrameBatch(arr_ref[fi : fi + 1], (fi,), (int(video.pts_us[fi]),)),
                qp=48,
                force_intra=(fi in (0, rec_f)),
            )
            for fi in range(nframes)
        ]
        dec_n.reset()
        rec_n = np.empty_like(arr_ref)
        last_valid = np.zeros_like(arr_ref[0])
        lost_active = False
        dropped_n = 0
        for fi, u in enumerate(nat_units):
            d = u.descriptor
            if fi == drop_f:
                lost_active = True
                dropped_n += 1
                rec_n[fi] = last_valid
            elif lost_active and not d.is_intra:
                dropped_n += 1
                rec_n[fi] = last_valid
            else:
                lost_active = False
                r = dec_n.decode_fragment(d, 0, u.prefix(d.full_stage), d.full_stage, render=True)
                last_valid = _to_u8_tchw(r.frames)[0]
                rec_n[fi] = last_valid
            dec_n.retire(d.unit_id)
        qn = aggregate_quality(qm.compare_prefixes(arr_ref, [rec_n])[0])
        vmaf_n = float(_vmaf_parallel_batch(f"case_abc_rsg_{nframes}", arr_ref, [rec_n])[0])
        for cname in ("CaseA_TailEnh_Drop", "CaseB_MidEnh_Drop", "CaseC_BaseLayer_Drop"):
            results.append({
                "codec": "Native_DCVC_LD",
                "case": cname,
                "drop_frame": drop_f,
                "usable_stage_at_drop": 0,
                "affected_frames": dropped_n,
                "vmaf": round(vmaf_n, 3),
                "psnr_db": round(float(qn["mean_frame_psnr"]), 3),
                "lpips": round(float(qn["lpips"]), 5) if "lpips" in qn else None,
                "dists": round(float(qn["dists"]), 5) if "dists" in qn else None,
            })
    finally:
        enc_n.close()
        dec_n.close()
        del nat_b

    write_json(out_json, {"suite": suite_name, "video": "ReadySteadyGo", "frames": nframes, "qp": 48, "drop_frame": drop_f, "recovery_frame": rec_f, "rows": results})


def plan_exp5_jobs(video_map: dict[str, str], seed: int = 20261215, *, suite_name: str = "v2") -> list[dict[str, Any]]:
    methods_cfg, _, _, _ = _exp5_methods(suite_name)
    rng = random.Random(seed)
    blocks = [(sc, vname) for sc in LOSS_SCENARIOS for vname in EXP5_VIDEOS]
    rng.shuffle(blocks)
    jobs: list[dict[str, Any]] = []
    for sc, vname in blocks:
        methods = list(methods_cfg)
        rng.shuffle(methods)
        for m in methods:
            spec = METHOD_SPECS[m]
            jobs.append({
                "profile": "exp5",
                "scenario": sc["scenario"],
                "video": vname,
                "video_path": video_map[vname],
                "method": m,
                "runner": spec["runner"],
                "codec_key": spec.get("codec_key", spec.get("h264_kind")),
                "group": f"{sc['scenario']}/{vname}",
                "trace_path": None,
                "constant_mbps": 4.0,
                "initial_mbps": 4.0,
                "delay_ms": 150,
                "rtt_ms": 30.0,
                "jitter_ms": 5.0,
                "queue_ms": 80.0,
                "loss_pct": sc["loss_pct"],
                "burst_loss": list(sc["burst_loss"]) if sc["burst_loss"] is not None else None,
                "phase_offset_s": 0.0,
                "burst_cross_traffic": None,
            })
    return jobs


def enrich_and_score_exp5(folder: Path, video: Any, ref_yuv: Path, cal_manifest: dict[str, Any]) -> dict[str, Any]:
    row = score_session(folder, video, ref_yuv, cal_manifest)
    tx = json.loads((folder / "sender/sender.json").read_bytes())
    rx = json.loads((folder / "receiver/receiver.json").read_bytes())

    max_streak = 0
    cur = 0
    for p_row in rx.get("playback", []):
        if p_row.get("missed"):
            cur += 1
            max_streak = max(max_streak, cur)
        else:
            cur = 0
    wire_b = int(tx.get("udp_wire_bytes_sent", tx.get("forward_application_bytes", 0)))
    fec_b = int(tx.get("udp_fec_bytes_sent", 0))
    retx_b = int(row.get("udp_retrans_bytes", 0))
    stale_b = int(rx.get("late_enhancement_bytes", 0)) + int(rx.get("duplicate_payload_bytes", 0))

    row["max_miss_streak_frames"] = max_streak
    row["max_recovery_gap_ms"] = round(max_streak * 1000.0 / float(video.fps), 1)
    row["udp_fec_bytes_sent"] = fec_b
    row["fec_overhead_pct"] = round(100.0 * fec_b / max(1, wire_b), 2)
    row["retrans_overhead_pct"] = round(100.0 * retx_b / max(1, wire_b), 2)
    row["stale_wasted_bytes"] = stale_b

    tmp = folder / "summary.tmp"
    tmp.write_text(json.dumps(row))
    tmp.replace(folder / "summary.json")
    return row


def _plot_exp5(
    agg: dict[str, dict[str, dict[str, Any]]],
    case_abc: dict[str, Any],
    out_dir: Path,
    *,
    suite_name: str = "v2",
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, full_name, ats_name, _ = _exp5_methods(suite_name)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6))
    rand_scs = ["rand_loss_0p1pct", "rand_loss_1pct", "rand_loss_3pct", "rand_loss_5pct"]
    all_scs = [*rand_scs, "ge_burst_mod", "ge_burst_heavy"]
    short_lbl = ["0.1%", "1%", "3%", "5%", "GE-Mod", "GE-Hvy"]
    x_pos = np.arange(len(all_scs))
    styles = [
        ("Native_Dynamic_QP_Plus", "#444444", "--", "o"),
        (full_name, "#1f77b4", "-.", "s"),
        (ats_name, "#2ca02c", "-", "^"),
        ("H264_WebRTC_GCC", "#8c564b", ":", "d"),
        ("H264_MAE_Style", "#9467bd", ":", "x"),
    ]

    for m, col, ls, mk in styles:
        ys_qoe = [agg[sc][m]["qoe"] for sc in all_scs if m in agg.get(sc, {})]
        ys_age = [agg[sc][m]["l_e2e_age_p95_ms"] for sc in all_scs if m in agg.get(sc, {})]
        if len(ys_qoe) == len(all_scs):
            axes[0, 0].plot(x_pos, ys_qoe, color=col, ls=ls, marker=mk, lw=1.6, label=m)
            axes[0, 1].plot(x_pos, ys_age, color=col, ls=ls, marker=mk, lw=1.6, label=m)

    axes[0, 0].set_title("(a) End-to-End QoE vs Packet Loss & Burst Pattern")
    axes[0, 0].set_ylabel("QoE")
    axes[0, 1].set_title("(b) P95 Displayed Age (ms) vs Loss Pattern")
    axes[0, 1].set_ylabel("P95 Displayed Age (ms)")
    for ax in (axes[0, 0], axes[0, 1]):
        ax.set_xticks(x_pos)
        ax.set_xticklabels(short_lbl, fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5)

    # Panel (c): Recovery Streak (max miss gap ms) across random/GE loss
    for m, col, ls, mk in styles:
        ys_rec = [agg[sc][m]["max_recovery_gap_ms"] for sc in all_scs if m in agg.get(sc, {})]
        if len(ys_rec) == len(all_scs):
            axes[1, 0].plot(x_pos, ys_rec, color=col, ls=ls, marker=mk, lw=1.6, label=m)
    axes[1, 0].set_xticks(x_pos)
    axes[1, 0].set_xticklabels(short_lbl, fontsize=9)
    axes[1, 0].set_ylabel("Max Unrecovered Gap (ms)")
    axes[1, 0].set_title("(c) Longest Error / Freeze Gap Across Loss Conditions")
    axes[1, 0].grid(True, alpha=0.3)

    # Panel (d): Case A/B/C isolated single-packet loss diagnostic
    c_rows = case_abc.get("rows", [])
    cases = ["CaseA_TailEnh_Drop", "CaseB_MidEnh_Drop", "CaseC_BaseLayer_Drop"]
    c_lbls = ["Case A\n(Tail S6..8)", "Case B\n(Mid S3)", "Case C\n(Base S1)"]
    pht_v = [next((r["vmaf"] for r in c_rows if r["codec"] == "PHT_Tok_kref1" and r["case"] == c), 0.0) for c in cases]
    nat_v = [next((r["vmaf"] for r in c_rows if r["codec"] == "Native_DCVC_LD" and r["case"] == c), 0.0) for c in cases]
    xi = np.arange(len(cases))
    w = 0.35
    axes[1, 1].bar(xi - w / 2, pht_v, width=w, color="#2ca02c", label="PHT-Tok k_ref=1 (Legal Prefix)")
    axes[1, 1].bar(xi + w / 2, nat_v, width=w, color="#555555", label="Native DCVC-LD (Atomic)")
    axes[1, 1].set_xticks(xi)
    axes[1, 1].set_xticklabels(c_lbls, fontsize=9)
    axes[1, 1].set_ylabel("Clip Mean VMAF (60 frames)")
    axes[1, 1].set_title("(d) Controlled Single-Packet Drop Position (f=15)")
    axes[1, 1].grid(True, axis="y", alpha=0.3)
    axes[1, 1].legend(fontsize=8)

    fig.suptitle("Exp 5: Packet Loss, Burst Loss & Prefix Drop Position Robustness", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_exp5_loss_robustness.png", dpi=160)
    fig.savefig(out_dir / "fig_exp5_loss_robustness.pdf")
    plt.close(fig)


def aggregate_exp5(out_dir: Path, jobs: list[dict[str, Any]], case_abc_path: Path, *, suite_name: str = "v2") -> dict[str, Any]:
    methods_cfg, _, _, _ = _exp5_methods(suite_name)
    rows: list[dict[str, Any]] = []
    csv_cols = [
        "scenario", "video", "method", "runner", "codec_key", "mean_vmaf", "worst10_vmaf",
        "playback_fps", "deadline_miss_rate", "stall_ratio", "l_e2e_on_time_p95_ms", "l_e2e_age_p95_ms",
        "max_miss_streak_frames", "max_recovery_gap_ms", "fec_overhead_pct", "retrans_overhead_pct",
        "udp_fec_bytes_sent", "udp_retrans_bytes", "stale_wasted_bytes", "cancelled_opt_bytes",
        "eta_useful", "qoe", "audit_zero_reads", "tx_rc", "rx_rc",
    ]
    for j in jobs:
        sp = out_dir / j["group"] / j["method"] / "summary.json"
        if not sp.is_file():
            raise FileNotFoundError(f"Missing summary: {sp}")
        rows.append(json.loads(sp.read_bytes()))

    with (out_dir / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in csv_cols})

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        grouped.setdefault((r["scenario"], r["method"]), []).append(r)

    agg: dict[str, dict[str, dict[str, Any]]] = {}
    for (sc, m), items in sorted(grouped.items()):
        agg.setdefault(sc, {})[m] = {
            "mean_vmaf": _mean_opt([x["mean_vmaf"] for x in items]),
            "worst10_vmaf": _mean_opt([x["worst10_vmaf"] for x in items]),
            "playback_fps": _mean_opt([x["playback_fps"] for x in items]),
            "deadline_miss_rate": _mean_opt([x["deadline_miss_rate"] for x in items]),
            "l_e2e_age_p95_ms": _mean_opt([x["l_e2e_age_p95_ms"] for x in items]),
            "max_recovery_gap_ms": _mean_opt([x.get("max_recovery_gap_ms") for x in items]),
            "fec_overhead_pct": _mean_opt([x.get("fec_overhead_pct") for x in items]),
            "retrans_overhead_pct": _mean_opt([x.get("retrans_overhead_pct") for x in items]),
            "cancelled_opt_bytes": _mean_opt([x.get("cancelled_opt_bytes") for x in items]),
            "qoe": _mean_opt([x["qoe"] for x in items]),
        }

    case_abc = json.loads(case_abc_path.read_bytes()) if case_abc_path.is_file() else {}
    _plot_exp5(agg, case_abc, out_dir, suite_name=suite_name)

    def _pool_subset(sc_set: set[str]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for m in methods_cfg:
            items = [x for x in rows if x["scenario"] in sc_set and x["method"] == m]
            if not items:
                continue
            out[m] = {
                "n": len(items),
                "mean_vmaf": _mean_opt([x["mean_vmaf"] for x in items]),
                "worst10_vmaf": _mean_opt([x["worst10_vmaf"] for x in items]),
                "playback_fps": _mean_opt([x["playback_fps"] for x in items]),
                "deadline_miss_rate": _mean_opt([x["deadline_miss_rate"] for x in items]),
                "l_e2e_age_p95_ms": _mean_opt([x["l_e2e_age_p95_ms"] for x in items]),
                "max_recovery_gap_ms": _mean_opt([x.get("max_recovery_gap_ms") for x in items]),
                "fec_overhead_pct": _mean_opt([x.get("fec_overhead_pct") for x in items]),
                "retrans_overhead_pct": _mean_opt([x.get("retrans_overhead_pct") for x in items]),
                "cancelled_opt_bytes": _mean_opt([x.get("cancelled_opt_bytes") for x in items]),
                "qoe": _mean_opt([x["qoe"] for x in items]),
            }
        return out

    pooled = {
        "all_6_loss": _pool_subset({s["scenario"] for s in LOSS_SCENARIOS}),
        "random_loss_4": _pool_subset({"rand_loss_0p1pct", "rand_loss_1pct", "rand_loss_3pct", "rand_loss_5pct"}),
        "burst_loss_2": _pool_subset({"ge_burst_mod", "ge_burst_heavy"}),
    }

    summary_obj = {
        "suite": suite_name,
        "total_runs": len(rows),
        "all_audit_zero": all(r["audit_zero_reads"] for r in rows),
        "all_rc_zero": all(r["tx_rc"] == 0 and r["rx_rc"] == 0 for r in rows),
        "pooled": pooled,
        "by_scenario_method": agg,
        "case_abc": case_abc,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary_obj, indent=2))

    md = [f"# Exp 5: Packet Loss & Reference Recovery Report (`{suite_name}`)\n"]
    md.append(f"- Total live sessions: **{len(rows)}** | `all_audit_zero`: `{summary_obj['all_audit_zero']}` | `all_rc_zero`: `{summary_obj['all_rc_zero']}`\n")
    for pkey, title in (
        ("all_6_loss", "Pooled: All 6 Loss Scenarios (N=18)"),
        ("random_loss_4", "Pooled: Random Loss 0.1%–5% (N=12)"),
        ("burst_loss_2", "Pooled: Gilbert-Elliott Burst Loss (N=6)"),
    ):
        pm = pooled[pkey]
        nat_q = pm.get("Native_Dynamic_QP_Plus", {}).get("qoe", 0.0) or 0.0
        md.append(f"\n## {title}\n")
        md.append("| Method | VMAF | FPS | DMR | Age P95 (ms) | MaxGap (ms) | FEC% | Retx% | Cancel (B) | QoE | dQoE vs Native+ |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m in methods_cfg:
            if m not in pm:
                continue
            x = pm[m]
            md.append(
                f"| {m} | {x['mean_vmaf']:.2f} | {x['playback_fps']:.2f} | {x['deadline_miss_rate']:.4f} | "
                f"{x['l_e2e_age_p95_ms']:.1f} | {x['max_recovery_gap_ms']:.1f} | {x['fec_overhead_pct']:.2f} | "
                f"{x['retrans_overhead_pct']:.2f} | {int(x['cancelled_opt_bytes'] or 0)} | {x['qoe']:+.4f} | {x['qoe'] - nat_q:+.4f} |"
            )
    for sc in [s["scenario"] for s in LOSS_SCENARIOS]:
        m_map = agg.get(sc, {})
        md.append(f"\n## `{sc}`\n")
        md.append("| Method | VMAF | FPS | DMR | Age P95 (ms) | MaxGap (ms) | FEC% | Retx% | Cancel (B) | QoE |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m in methods_cfg:
            if m not in m_map:
                continue
            x = m_map[m]
            md.append(
                f"| {m} | {x['mean_vmaf']:.2f} | {x['playback_fps']:.2f} | {x['deadline_miss_rate']:.4f} | "
                f"{x['l_e2e_age_p95_ms']:.1f} | {x['max_recovery_gap_ms']:.1f} | {x['fec_overhead_pct']:.2f} | "
                f"{x['retrans_overhead_pct']:.2f} | {int(x['cancelled_opt_bytes'] or 0)} | {x['qoe']:+.4f} |"
            )
    if case_abc.get("rows"):
        md.append("\n## Controlled Single-Packet Drop Position (`ReadySteadyGo`, f=15, QP=48)\n")
        md.append("| Codec | Case | Usable Stage | Affected Frames | VMAF | PSNR (dB) | LPIPS | DISTS |")
        md.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for r in case_abc["rows"]:
            md.append(
                f"| {r['codec']} | {r['case']} | {r['usable_stage_at_drop']} | {r['affected_frames']} | "
                f"{r['vmaf']:.2f} | {r['psnr_db']:.2f} | {r['lpips']:.4f} | {r['dists']:.4f} |"
            )
    (out_dir / "EXP5_REPORT.md").write_text("\n".join(md) + "\n")
    return summary_obj


def run_suite(out_dir: Path, *, resume: bool, suite_name: str = "v2") -> None:
    from benchmarks import dynamic_eval_common as common
    from benchmarks import run_level2_kernel_tcp_suite as suite

    cohort = json.loads(COHORT_MANIFEST.read_bytes())["streaming_test"]
    video_map = {r["name"]: r["path"] for r in cohort if r["name"] in EXP5_VIDEOS}
    jobs = plan_exp5_jobs(video_map, suite_name=suite_name)
    sources = [
        Path(__file__),
        ROOT / "benchmarks/run_rtc_phase2_verify.py",
        ROOT / "benchmarks/kernel_tcp_emulator.py",
        *sorted((ROOT / "src/adaptivetokstream").rglob("*.py")),
    ]
    manifest = json.dumps({
        "jobs": jobs,
        "hashes": {str(s.relative_to(ROOT)): hashlib.sha256(s.read_bytes()).hexdigest() for s in sources},
    }, indent=2)
    plan_file = out_dir / "plan.json"
    if plan_file.exists():
        if not resume and plan_file.read_text() != manifest:
            raise ValueError("Existing plan.json mismatch; pass --resume or pick a fresh --out dir.")
    else:
        plan_file.write_text(manifest)

    videos = {name: suite.read_prepared(Path(p)) for name, p in video_map.items()}
    cal_manifest = json.loads(FROZEN_CAL_MANIFEST.read_bytes())
    todo = [j for j in jobs if not (out_dir / j["group"] / j["method"] / "summary.json").is_file() or "max_miss_streak_frames" not in json.loads((out_dir / j["group"] / j["method"] / "summary.json").read_bytes())]
    if todo:
        with ExitStack() as stack:
            scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="rtc-e5-", dir="/dev/shm")))
            common.REF_YUV_CACHE = scratch
            refs = {k: common.cached_ref_yuv(v, k) for k, v in videos.items()}
            active_codecs = {j["codec_key"] for j in todo if j["runner"] == "neural"}
            start_neural_workers(stack, scratch, active_codec_keys=active_codecs)
            pool = stack.enter_context(concurrent.futures.ThreadPoolExecutor(max_workers=2))
            pending = []
            for idx, job in enumerate(todo, 1):
                folder = out_dir / job["group"] / job["method"]
                print(time.strftime("%F %T"), idx, "/", len(todo), job["group"], job["method"], flush=True)
                if not (folder / "net_ledger.json").exists():
                    run_one_session(folder, job, scratch)
                pending.append(pool.submit(enrich_and_score_exp5, folder, videos[job["video"]], refs[job["video"]], cal_manifest))
                if len(pending) >= 3:
                    pending.pop(0).result()
            for fut in pending:
                fut.result()

    case_abc_path = out_dir / "case_abc_prefix_loss.json"
    if not (resume and case_abc_path.is_file()):
        subprocess.run([PY_NATIVE, __file__, "case_abc", str(case_abc_path), suite_name], env=_worker_env(), check=True, cwd=str(ROOT))

    summary = aggregate_exp5(out_dir, jobs, case_abc_path, suite_name=suite_name)
    print(f"EXP5 ({suite_name}) COMPLETE: {summary['total_runs']} runs, all_audit_zero={summary['all_audit_zero']}, all_rc_zero={summary['all_rc_zero']}", flush=True)


def main() -> int:
    if sys.argv[1:2] == ["case_abc"]:
        run_case_abc_worker(Path(sys.argv[2]), suite_name=sys.argv[3] if len(sys.argv) > 3 else "v2")
        return 0

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/rtc_eval/exp5_loss")
    parser.add_argument("--suite", choices=("v2", "v3"), default="v2")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    run_suite(out, resume=args.resume, suite_name=args.suite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
