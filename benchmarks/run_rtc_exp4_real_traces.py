"""Exp 4 (24 Real Network Traces + Pareto Deadline Sweep + 60s Continuous) & Exp 6 (5-Way Ablation + Bootstrap CIs)."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import random
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.run_rtc_phase2_verify import (
    COHORT_MANIFEST,
    FROZEN_CAL_MANIFEST,
    METHOD_SPECS,
    ROOT,
    _mean_opt,
    run_one_session,
    score_session,
    start_neural_workers,
)

TRACE_MANIFEST = ROOT / "artifacts/dynamic_streaming_eval/manifests/trace_manifest.json"
LONG60_VIDEO_DIR = ROOT / "artifacts/data/long_session/uvg_concat_60s"

EXP4_VIDEOS = ("ReadySteadyGo", "Beauty", "mae_lecture")
PARETO_VIDEOS = ("ReadySteadyGo", "Beauty")

CORE5_METHODS = (
    "Native_Dynamic_QP",
    "Native_Dynamic_QP_Plus",
    "PHT_v2_FullOnly",
    "PHT_v2_Progressive",
    "SUMI_PHT_v2_kref1",
)
MAIN24_METHODS = (*CORE5_METHODS, "H264_WebRTC_GCC", "H264_MAE_Style")
PARETO_METHODS = ("Native_Dynamic_QP_Plus", "PHT_v2_FullOnly", "SUMI_PHT_v2_kref1", "H264_MAE_Style")


def _suite_methods(suite_name: str) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], str, str, str]:
    if suite_name == "v3":
        core5 = (
            "Native_Dynamic_QP",
            "Native_Dynamic_QP_Plus",
            "PHT_v3_FullOnly",
            "PHT_v3_k5_Atomic",
            "PHT_v3_k5_Overlap",
        )
        main24 = (*core5, "H264_WebRTC_GCC", "H264_MAE_Style")
        pareto = ("Native_Dynamic_QP_Plus", "PHT_v3_k5_Atomic", "PHT_v3_k5_Overlap", "H264_MAE_Style")
        return core5, main24, pareto, "PHT_v3_k5_Overlap", "PHT_v3_FullOnly", "PHT_v3_k5_Atomic"
    return CORE5_METHODS, MAIN24_METHODS, PARETO_METHODS, "SUMI_PHT_v2_kref1", "PHT_v2_FullOnly", "PHT_v2_Progressive"

SELECTED_WIFI_TRACES = (
    "N2_home_wifi_beyond_home_6",
    "N2_home_wifi_beyond_home_55",
    "N2_home_wifi_beyond_home_49",
    "N3_congested_wifi_oboe_trace_313",
    "N3_congested_wifi_oboe_trace_399",
    "N3_congested_wifi_oboe_trace_108",
)
SELECTED_MIXED_TRACES = (
    "N1_wired_office_oboe_trace_256",
    "N1_wired_office_oboe_trace_116",
    "N7_short_outage_tram.jernbanetorget-ljabru-report.2011-01-06_0749CET.log",
    "N7_short_outage_train_b13",
    "N8_shared_uplink_pam_tmobile_ul.txt",
    "N8_shared_uplink_train_b62",
)
REPRESENTATIVE_4_TRACES = (
    "N4_stationary_4g5g_hsdpa_429",
    "N6_driving_handover_car.snaroya-smestad-report.2011-02-14_2051CET.log",
    "N2_home_wifi_beyond_home_55",
    "N7_short_outage_train_b13",
)


def select_24_real_traces(out_dir: Path | None = None) -> list[dict[str, Any]]:
    tm = json.loads(TRACE_MANIFEST.read_bytes())
    sc = tm["scenarios"]
    by_name: dict[str, tuple[str, dict[str, Any]]] = {}
    for fam_key, items in sc.items():
        for it in items:
            by_name[it["name"]] = (fam_key, it)

    panel: list[dict[str, Any]] = []
    specs = (
        ("4G", [x["name"] for x in sc["N4_stationary_4g5g"]]),
        ("5G_Mobile", [x["name"] for x in sc["N6_driving_handover"]]),
        ("WiFi", list(SELECTED_WIFI_TRACES)),
        ("Mixed_Shared", list(SELECTED_MIXED_TRACES)),
    )
    for net_family, names in specs:
        assert len(names) == 6, f"{net_family}: expected 6 traces, got {len(names)}"
        for name in names:
            orig_sc, ent = by_name[name]
            tpath = ROOT / "artifacts/dynamic_streaming_eval/traces/test" / name
            assert tpath.is_file(), f"Missing real trace: {tpath}"
            panel.append({
                "trace_name": name,
                "network_family": net_family,
                "source_scenario": orig_sc,
                "source": ent["source"],
                "trace_relpath": str(tpath.relative_to(ROOT)),
                "sha256": ent["sha256"],
                "mean_mbps": float(ent["mean_mbps"]),
                "cv": float(ent["cv"]),
                "rtt_ms": float(ent["rtt_ms"]),
                "jitter_ms": float(ent["jitter_ms"]),
                "duration_s": float(ent["duration_s"]),
            })
    if out_dir is not None:
        (out_dir / "exp4_trace_panel_24.json").write_text(json.dumps(panel, indent=2))
    return panel


def _make_jobs(
    traces: list[dict[str, Any]],
    video_map: dict[str, str],
    videos: tuple[str, ...],
    methods: tuple[str, ...],
    delays: tuple[int, ...],
    *,
    stage_tag: str,
    seed: int,
    timeout_s: float = 180.0,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    blocks = [(tr, d_ms, vname) for d_ms in delays for tr in traces for vname in videos]
    rng.shuffle(blocks)
    jobs: list[dict[str, Any]] = []
    for tr, d_ms, vname in blocks:
        m_list = list(methods)
        rng.shuffle(m_list)
        tname = tr["trace_name"]
        grp = f"{stage_tag}/d{d_ms}/{tr['network_family']}/{tname}/{vname}"
        for m in m_list:
            spec = METHOD_SPECS[m]
            jobs.append({
                "profile": f"exp4_{stage_tag}",
                "stage_tag": stage_tag,
                "scenario": f"{stage_tag}_d{d_ms}_{tname}",
                "trace_name": tname,
                "network_family": tr["network_family"],
                "video": vname,
                "video_path": video_map[vname],
                "method": m,
                "runner": spec["runner"],
                "codec_key": spec.get("codec_key", spec.get("h264_kind")),
                "group": grp,
                "trace_path": str(ROOT / tr["trace_relpath"]),
                "constant_mbps": tr["mean_mbps"],
                "initial_mbps": 3.0,
                "delay_ms": d_ms,
                "rtt_ms": tr["rtt_ms"],
                "jitter_ms": tr["jitter_ms"],
                "queue_ms": 80.0,
                "loss_pct": 0.0,
                "phase_offset_s": 0.0,
                "burst_cross_traffic": None,
                "timeout_s": timeout_s,
            })
    return jobs


def _score_with_meta(
    folder: Path,
    video: Any,
    ref_yuv: Path,
    cal_manifest: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    row = score_session(folder, video, ref_yuv, cal_manifest)
    row["stage_tag"] = job["stage_tag"]
    row["trace_name"] = job["trace_name"]
    row["network_family"] = job["network_family"]
    sender_path = folder / "sender/sender.json"
    if sender_path.is_file():
        tx = json.loads(sender_path.read_bytes())
        krefs = [
            int(e["reference_stage"])
            for e in tx.get("events", [])
            if e.get("kind") == "ENCODING_PLAN" and not e.get("intra")
        ]
        n_k = len(krefs)
        row["k1_frac"] = round(sum(1 for k in krefs if k == 1) / n_k, 4) if n_k else None
        row["k5_frac"] = round(sum(1 for k in krefs if k == 5) / n_k, 4) if n_k else None
    else:
        row["k1_frac"] = None
        row["k5_frac"] = None

    # For 60s continuous stream, also compute t >= 15s (post-warmup steady-state) metrics cleanly
    if job["stage_tag"] == "long60":
        rx = json.loads((folder / "receiver/receiver.json").read_bytes())
        pb = rx.get("playback", [])
        vmaf_s = row.get("vmaf_per_frame", [])
        if len(pb) > 450 and len(vmaf_s) == len(pb):
            pts0 = pb[0]["pts_us"]
            steady_idx = [i for i, r in enumerate(pb) if (r["pts_us"] - pts0) / 1e6 >= 15.0]
            if steady_idx:
                sv = [float(vmaf_s[i]) for i in steady_idx]
                spb = [pb[i] for i in steady_idx]
                missed = sum(1 for r in spb if r.get("missed"))
                ages = [
                    (r["displayed_at"] - (pb[r["displayed_from"]]["pts_us"] - pts0) / 1e6) * 1000.0
                    if r.get("displayed_from") is not None else 5000.0
                    for r in spb
                ]
                row["steady_mean_vmaf"] = round(float(np.mean(sv)), 3)
                row["steady_dmr"] = round(missed / len(spb), 5)
                row["steady_fps"] = round(float(video.fps) * (1.0 - missed / len(spb)), 3)
                row["steady_age95_ms"] = round(float(np.percentile(ages, 95)), 2)

    tmp = folder / "summary.tmp"
    tmp.write_text(json.dumps(row))
    tmp.replace(folder / "summary.json")
    return row


def paired_bootstrap_ci(
    a_vals: np.ndarray, b_vals: np.ndarray, *, n_boot: int = 10_000, seed: int = 20261215
) -> dict[str, float]:
    """Paired stratified bootstrap for mean(a - b) with 95% CI."""
    diff = np.asarray(a_vals, dtype=np.float64) - np.asarray(b_vals, dtype=np.float64)
    n = len(diff)
    if n == 0:
        return {"mean_diff": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean_diff": round(float(diff.mean()), 4),
        "ci_lo": round(float(lo), 4),
        "ci_hi": round(float(hi), 4),
        "n": int(n),
    }


def _reweight_qoe(row: dict[str, Any], cal: dict[str, Any], alpha: float, beta: float, gamma: float) -> float:
    norm = cal["normalization_p10_p90"]
    lo, hi = norm["vmaf"]
    qn = (float(row["mean_vmaf"]) - lo) / max(1e-6, hi - lo)
    smooth = float(row.get("mean_quality_change_db", 0.0)) / 10.0
    return qn - alpha * float(row.get("stall_ratio", 0.0)) - beta * smooth - gamma * float(row.get("deadline_miss_rate", 0.0))


def _plot_exp4_exp6(
    main_rows: list[dict[str, Any]],
    pareto_rows: list[dict[str, Any]],
    ablation_cis: dict[str, Any],
    by_family: dict[str, dict[str, dict[str, Any]]],
    out_dir: Path,
    *,
    suite_name: str = "v2",
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, _, _, sumi_name, full_name, _ = _suite_methods(suite_name)

    # 1. Pareto frontier + Latency CDF (fig_exp4_pareto_cdf)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    ax0, ax1 = axes
    styles = [
        (sumi_name, "#2ca02c", "-", "o"),
        ("Native_Dynamic_QP_Plus", "#333333", "--", "s"),
        (full_name, "#1f77b4", "-.", "^"),
        ("H264_MAE_Style", "#9467bd", ":", "d"),
    ]
    for m, col, ls, mk in styles:
        pts = []
        for d_ms in (100, 150, 200, 300, 500):
            sub = [r for r in pareto_rows if r["method"] == m and int(r["delay_ms"]) == d_ms and r.get("l_e2e_age_p95_ms") is not None]
            if sub:
                pts.append((float(np.mean([r["l_e2e_age_p95_ms"] for r in sub])), float(np.mean([r["mean_vmaf"] for r in sub]))))
        if pts:
            ax0.plot([p[0] for p in pts], [p[1] for p in pts], color=col, ls=ls, marker=mk, lw=1.8, ms=6, label=m)
    ax0.set_xlabel("Displayed Frame Age P95 (ms) ↓")
    ax0.set_ylabel("Actual Displayed VMAF ↑")
    ax0.set_title("(a) Quality–Latency Pareto (100–500 ms Deadlines)")
    ax0.grid(True, alpha=0.3)
    ax0.legend(fontsize=8)

    # Empirical CDF of per-session Age P95 across main24 (72 trace x video pairs per method)
    for m, col, ls, _ in (*styles, ("H264_WebRTC_GCC", "#8c564b", ":", None)):
        vals = sorted(float(r["l_e2e_age_p95_ms"]) for r in main_rows if r["method"] == m and r.get("l_e2e_age_p95_ms") is not None)
        if vals:
            cdf = np.linspace(1.0 / len(vals), 1.0, len(vals))
            ax1.plot(vals, cdf, color=col, ls=ls, lw=1.7, label=m)
    ax1.axvline(150.0, color="crimson", ls=":", lw=1.1, label="Target Deadline (150ms)")
    ax1.set_xlim(100, min(1500, max([float(r["l_e2e_age_p95_ms"]) for r in main_rows if r.get("l_e2e_age_p95_ms") is not None] or [500]) * 1.05))
    ax1.set_xlabel("Session Displayed Frame Age P95 (ms)")
    ax1.set_ylabel("Cumulative Fraction (24 Traces × 3 Videos)")
    ax1.set_title("(b) End-to-End Age P95 CDF (24 Real Traces)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_exp4_pareto_cdf.png", dpi=160)
    fig.savefig(out_dir / "fig_exp4_pareto_cdf.pdf")
    plt.close(fig)

    # 2. Per-network-family breakdown (fig_exp4_by_network)
    fams = ["4G", "5G_Mobile", "WiFi", "Mixed_Shared"]
    m_show = ["Native_Dynamic_QP", "Native_Dynamic_QP_Plus", full_name, sumi_name, "H264_MAE_Style"]
    m_cols = ["#888888", "#333333", "#1f77b4", "#2ca02c", "#9467bd"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    xf = np.arange(len(fams))
    w = 0.15
    for idx_m, (m, col) in enumerate(zip(m_show, m_cols, strict=True)):
        off = (idx_m - 2) * w
        vmafs = [by_family.get(f, {}).get(m, {}).get("mean_vmaf") or 0.0 for f in fams]
        dmrs = [100.0 * (by_family.get(f, {}).get(m, {}).get("deadline_miss_rate") or 0.0) for f in fams]
        qoes = [by_family.get(f, {}).get(m, {}).get("qoe") or 0.0 for f in fams]
        axes[0].bar(xf + off, vmafs, width=w, color=col, label=m)
        axes[1].bar(xf + off, dmrs, width=w, color=col, label=m)
        axes[2].bar(xf + off, qoes, width=w, color=col, label=m)
    axes[0].set_title("(a) Displayed VMAF ↑")
    axes[1].set_title("(b) Deadline Miss Rate (%) ↓")
    axes[2].set_title("(c) Composite QoE ↑")
    for ax in axes:
        ax.set_xticks(xf)
        ax.set_xticklabels(fams, fontsize=9)
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Exp 4: Real-Network Performance Breakdown (24 Independent Traces)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_exp4_by_network.png", dpi=160)
    fig.savefig(out_dir / "fig_exp4_by_network.pdf")
    plt.close(fig)

    # 3. Exp 6 paired ablation 95% CI plot (fig_exp6_ablation_ci)
    pair_order = [
        ("NativePlus_vs_Native", "Native+ − Native\n(Controller Gain)"),
        ("PHTFull_vs_NativePlus", "PHT Full − Native+\n(Static RD Cost)"),
        ("SUMI_vs_PHTFull", "Sumi − PHT Full\n(Post-Enc Trunc. G12)"),
        ("SUMI_vs_PHTProg", "Sumi − PHT Prog\n(Deadline Sched.)"),
        ("SUMI_vs_NativePlus", "Sumi − Native+\n(Overall Net Gain)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    yp = np.arange(len(pair_order))
    for ax, metric, title in (
        (axes[0], "qoe", "ΔQoE (Mean & 95% Paired Bootstrap CI)"),
        (axes[1], "l_e2e_age_p95_ms", "ΔAge P95 ms (Mean & 95% CI; <0 faster)"),
    ):
        means = [ablation_cis[k][metric]["mean_diff"] for k, _ in pair_order]
        err_lo = [max(0.0, ablation_cis[k][metric]["mean_diff"] - ablation_cis[k][metric]["ci_lo"]) for k, _ in pair_order]
        err_hi = [max(0.0, ablation_cis[k][metric]["ci_hi"] - ablation_cis[k][metric]["mean_diff"]) for k, _ in pair_order]
        ax.barh(yp, means, xerr=[err_lo, err_hi], capsize=4, color="#2ca02c", alpha=0.85, ecolor="black")
        ax.axvline(0.0, color="crimson", ls="--", lw=1.1)
        ax.set_yticks(yp)
        ax.set_yticklabels([lbl for _, lbl in pair_order], fontsize=8.5)
        ax.set_title(title)
        ax.grid(True, axis="x", alpha=0.3)
    fig.suptitle("Exp 6: Paired Incremental Ablations across 24 Real Traces × 3 Videos (N=72 pairs)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_exp6_ablation_ci.png", dpi=160)
    fig.savefig(out_dir / "fig_exp6_ablation_ci.pdf")
    plt.close(fig)


def aggregate_exp4_exp6(out_dir: Path, cal_manifest: dict[str, Any], *, suite_name: str = "v2") -> dict[str, Any]:
    _, main24_methods, pareto_methods, sumi_name, full_name, prog_name = _suite_methods(suite_name)
    rows: list[dict[str, Any]] = []
    for sp in sorted(out_dir.rglob("summary.json")):
        if sp.parent == out_dir:
            continue
        r = json.loads(sp.read_bytes())
        if "method" in r and "scenario" in r:
            rows.append(r)

    csv_cols = [
        "stage_tag", "network_family", "trace_name", "video", "method", "delay_ms",
        "mean_vmaf", "worst10_vmaf", "mean_psnr_db", "playback_fps", "deadline_miss_rate",
        "stall_ratio", "l_e2e_on_time_p95_ms", "l_e2e_age_p95_ms", "eta_useful",
        "cancelled_opt_bytes", "udp_retrans_bytes", "k1_frac", "k5_frac", "qoe",
        "steady_mean_vmaf", "steady_fps", "steady_dmr", "steady_age95_ms",
        "audit_zero_reads", "tx_rc", "rx_rc",
    ]
    with (out_dir / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in csv_cols})

    main_rows = [r for r in rows if r.get("stage_tag") == "main24"]
    pareto_rows = [r for r in rows if r.get("stage_tag") == "pareto"]
    long_rows = [r for r in rows if r.get("stage_tag") == "long60"]

    def _agg_subset(sub: list[dict[str, Any]], methods: tuple[str, ...]) -> dict[str, Any]:
        res: dict[str, Any] = {}
        for m in methods:
            items = [x for x in sub if x["method"] == m]
            if not items:
                continue
            res[m] = {
                "n": len(items),
                "mean_vmaf": _mean_opt([x["mean_vmaf"] for x in items]),
                "worst10_vmaf": _mean_opt([x["worst10_vmaf"] for x in items]),
                "playback_fps": _mean_opt([x["playback_fps"] for x in items]),
                "deadline_miss_rate": _mean_opt([x["deadline_miss_rate"] for x in items]),
                "stall_ratio": _mean_opt([x["stall_ratio"] for x in items]),
                "l_e2e_on_time_p95_ms": _mean_opt([x["l_e2e_on_time_p95_ms"] for x in items]),
                "l_e2e_age_p95_ms": _mean_opt([x["l_e2e_age_p95_ms"] for x in items]),
                "eta_useful": _mean_opt([x["eta_useful"] for x in items]),
                "cancelled_opt_bytes": _mean_opt([x["cancelled_opt_bytes"] for x in items]),
                "k1_frac": _mean_opt([x.get("k1_frac") for x in items]),
                "k5_frac": _mean_opt([x.get("k5_frac") for x in items]),
                "qoe": _mean_opt([x["qoe"] for x in items]),
            }
        return res

    overall_main24 = _agg_subset(main_rows, main24_methods)
    by_family: dict[str, dict[str, dict[str, Any]]] = {}
    for fam in ("4G", "5G_Mobile", "WiFi", "Mixed_Shared"):
        by_family[fam] = _agg_subset([r for r in main_rows if r["network_family"] == fam], main24_methods)

    # Exp 6 paired comparisons across main24 (paired by (trace_name, video))
    pairs = {
        "NativePlus_vs_Native": ("Native_Dynamic_QP_Plus", "Native_Dynamic_QP"),
        "PHTFull_vs_NativePlus": (full_name, "Native_Dynamic_QP_Plus"),
        "SUMI_vs_PHTFull": (sumi_name, full_name),
        "SUMI_vs_PHTProg": (sumi_name, prog_name),
        "SUMI_vs_NativePlus": (sumi_name, "Native_Dynamic_QP_Plus"),
    }
    indexed = {(r["trace_name"], r["video"], r["method"]): r for r in main_rows}
    all_keys = sorted({(r["trace_name"], r["video"]) for r in main_rows})
    ablation_cis: dict[str, Any] = {}
    metrics_list = ("mean_vmaf", "l_e2e_age_p95_ms", "deadline_miss_rate", "stall_ratio", "playback_fps", "qoe")
    for pname, (ma, mb) in pairs.items():
        paired_k = [k for k in all_keys if (*k, ma) in indexed and (*k, mb) in indexed]
        ablation_cis[pname] = {}
        for met in metrics_list:
            valid_k = [k for k in paired_k if indexed[(*k, ma)].get(met) is not None and indexed[(*k, mb)].get(met) is not None]
            va = np.array([float(indexed[(*k, ma)][met]) for k in valid_k])
            vb = np.array([float(indexed[(*k, mb)][met]) for k in valid_k])
            ablation_cis[pname][met] = paired_bootstrap_ci(va, vb)

    # QoE weight sensitivity analysis on main24
    weight_schemes = {
        "frozen_default": (cal_manifest["qoe_weights_frozen"]["alpha_stall"], cal_manifest["qoe_weights_frozen"]["beta_smooth"], cal_manifest["qoe_weights_frozen"]["gamma_dmr"]),
        "quality_heavy": (1.0, 0.25, 1.0),
        "latency_heavy": (2.0, 0.50, 2.5),
        "smoothness_heavy": (2.5, 1.00, 1.5),
    }
    qoe_sensitivity: dict[str, Any] = {}
    for sname, (al, be, ga) in weight_schemes.items():
        paired_k = [k for k in all_keys if (*k, sumi_name) in indexed and (*k, full_name) in indexed and (*k, "Native_Dynamic_QP_Plus") in indexed]
        sumi_q = np.array([_reweight_qoe(indexed[(*k, sumi_name)], cal_manifest, al, be, ga) for k in paired_k])
        full_q = np.array([_reweight_qoe(indexed[(*k, full_name)], cal_manifest, al, be, ga) for k in paired_k])
        nat_q = np.array([_reweight_qoe(indexed[(*k, "Native_Dynamic_QP_Plus")], cal_manifest, al, be, ga) for k in paired_k])
        qoe_sensitivity[sname] = {
            "sumi_minus_phtfull": paired_bootstrap_ci(sumi_q, full_q),
            "sumi_minus_nativeplus": paired_bootstrap_ci(sumi_q, nat_q),
        }

    # Formal Gate checks (G9/G10/G11/G12)
    nat_p = overall_main24.get("Native_Dynamic_QP_Plus", {})
    sumi_p = overall_main24.get(sumi_name, {})
    gates: dict[str, Any] = {}
    if nat_p and sumi_p and nat_p.get("l_e2e_age_p95_ms") and sumi_p.get("l_e2e_age_p95_ms"):
        age_rel = (sumi_p["l_e2e_age_p95_ms"] - nat_p["l_e2e_age_p95_ms"]) / nat_p["l_e2e_age_p95_ms"]
        dmr_rel = (sumi_p["deadline_miss_rate"] - nat_p["deadline_miss_rate"]) / max(1e-6, nat_p["deadline_miss_rate"])
        qoe_diff = (sumi_p["qoe"] or 0.0) - (nat_p["qoe"] or 0.0)
        g12_ci = ablation_cis.get("SUMI_vs_PHTFull", {}).get("qoe", {})
        gates = {
            "G9_age95_rel_change": round(age_rel, 4),
            "G9_pass_le_neg15pct": age_rel <= -0.15,
            "G10_dmr_rel_change": round(dmr_rel, 4),
            "G10_pass_le_neg20pct": dmr_rel <= -0.20,
            "G11_qoe_delta_vs_nativeplus": round(qoe_diff, 4),
            "G11_pass_ge_0p025": qoe_diff >= 0.025,
            "G12_sumi_vs_phtfull_qoe_ci_lo": g12_ci.get("ci_lo"),
            "G12_pass_ci_lo_gt_0": (g12_ci.get("ci_lo") or -1.0) > 0.0,
        }

    pareto_by_delay: dict[str, dict[str, Any]] = {}
    if pareto_rows:
        for d_ms in (100, 150, 200, 300, 500):
            d_sub = [r for r in pareto_rows if int(r["delay_ms"]) == d_ms]
            if d_sub:
                pareto_by_delay[str(d_ms)] = _agg_subset(d_sub, pareto_methods)

    long60_summary: dict[str, Any] = {}
    if long_rows:
        long60_summary = _agg_subset(long_rows, pareto_methods)
        for m, info in long60_summary.items():
            items = [x for x in long_rows if x["method"] == m]
            info["steady_mean_vmaf"] = _mean_opt([x.get("steady_mean_vmaf") for x in items])
            info["steady_fps"] = _mean_opt([x.get("steady_fps") for x in items])
            info["steady_dmr"] = _mean_opt([x.get("steady_dmr") for x in items])
            info["steady_age95_ms"] = _mean_opt([x.get("steady_age95_ms") for x in items])

    if main_rows:
        _plot_exp4_exp6(main_rows, pareto_rows, ablation_cis, by_family, out_dir, suite_name=suite_name)

    summary_obj = {
        "suite": suite_name,
        "total_runs": len(rows),
        "counts_by_stage": {
            "main24": len(main_rows),
            "pareto": len(pareto_rows),
            "long60": len(long_rows),
        },
        "all_audit_zero": all(r["audit_zero_reads"] for r in rows),
        "all_rc_zero": all(r["tx_rc"] == 0 and r["rx_rc"] == 0 for r in rows),
        "overall_main24": overall_main24,
        "by_network_family": by_family,
        "pareto_by_delay": pareto_by_delay,
        "long60_summary": long60_summary,
        "exp6_paired_bootstrap_ci": ablation_cis,
        "qoe_weight_sensitivity": qoe_sensitivity,
        "gates": gates,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary_obj, indent=2))

    md = [f"# Exp 4 (Real 24-Trace Network Evaluation) & Exp 6 (Paired Ablations) — suite `{suite_name}`\n"]
    md.append(f"- Total completed sessions: **{len(rows)}** (main24={len(main_rows)}, pareto={len(pareto_rows)}, long60={len(long_rows)})")
    md.append(f"- `all_audit_zero`: `{summary_obj['all_audit_zero']}` | `all_rc_zero`: `{summary_obj['all_rc_zero']}`\n")
    md.append("## Overall Main24 Results (24 Traces × 3 Videos = 72 paired blocks, 150 ms deadline)\n")
    md.append("| Method | VMAF | Worst10 | FPS | DMR | Stall | Age P95 (ms) | Eta | Cancel (B) | k5% | QoE |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in main24_methods:
        x = overall_main24.get(m)
        if not x:
            continue
        k5s = f"{100 * x['k5_frac']:.1f}%" if x.get("k5_frac") is not None else "—"
        md.append(
            f"| {m} | {x['mean_vmaf']:.2f} | {x['worst10_vmaf']:.2f} | {x['playback_fps']:.2f} | "
            f"{x['deadline_miss_rate']:.4f} | {x['stall_ratio']:.4f} | {x['l_e2e_age_p95_ms']:.1f} | "
            f"{x['eta_useful']:.3f} | {int(x['cancelled_opt_bytes'] or 0)} | {k5s} | {x['qoe']:+.4f} |"
        )
    md.append("\n## Exp 6 Paired Bootstrap 95% CIs (B=10,000)\n")
    md.append("| Comparison | dVMAF [95% CI] | dAge95 ms [95% CI] | dDMR [95% CI] | dQoE [95% CI] |")
    md.append("|---|---|---|---|---|")
    for pname, metrics in ablation_cis.items():
        if not metrics.get("qoe", {}).get("n"):
            continue
        v, a, d, q = metrics["mean_vmaf"], metrics["l_e2e_age_p95_ms"], metrics["deadline_miss_rate"], metrics["qoe"]
        md.append(
            f"| {pname} | {v['mean_diff']:+.2f} [{v['ci_lo']:+.2f}, {v['ci_hi']:+.2f}] | "
            f"{a['mean_diff']:+.1f} [{a['ci_lo']:+.1f}, {a['ci_hi']:+.1f}] | "
            f"{d['mean_diff']:+.4f} [{d['ci_lo']:+.4f}, {d['ci_hi']:+.4f}] | "
            f"{q['mean_diff']:+.4f} [{q['ci_lo']:+.4f}, {q['ci_hi']:+.4f}] |"
        )
    if pareto_by_delay:
        md.append("\n## Exp 4 Pareto Deadline Sweep (100–500 ms, 4 Rep Traces × 2 Videos)\n")
        md.append("| Delay (ms) | Method | VMAF | FPS | DMR | Age P95 (ms) | k5% | QoE |")
        md.append("|---:|---|---:|---:|---:|---:|---:|---:|")
        for d_key, m_map in pareto_by_delay.items():
            for m in pareto_methods:
                x = m_map.get(m)
                if not x:
                    continue
                k5s = f"{100 * x['k5_frac']:.1f}%" if x.get("k5_frac") is not None else "—"
                md.append(
                    f"| {d_key} | {m} | {x['mean_vmaf']:.2f} | {x['playback_fps']:.2f} | "
                    f"{x['deadline_miss_rate']:.4f} | {x['l_e2e_age_p95_ms']:.1f} | {k5s} | {x['qoe']:+.4f} |"
                )
    if long60_summary:
        md.append("\n## Exp 4 Long60 Continuous 60s Stream (t >= 15s Steady-State & Full Clip)\n")
        md.append("| Method | Full VMAF | Full FPS | Full Age95 | Full QoE | Steady VMAF | Steady FPS | Steady DMR | Steady Age95 | k5% |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m in pareto_methods:
            x = long60_summary.get(m)
            if not x:
                continue
            k5s = f"{100 * x['k5_frac']:.1f}%" if x.get("k5_frac") is not None else "—"
            md.append(
                f"| {m} | {x['mean_vmaf']:.2f} | {x['playback_fps']:.2f} | {x['l_e2e_age_p95_ms']:.1f} | {x['qoe']:+.4f} | "
                f"{x.get('steady_mean_vmaf') or 0:.2f} | {x.get('steady_fps') or 0:.2f} | {x.get('steady_dmr') or 0:.4f} | "
                f"{x.get('steady_age95_ms') or 0:.1f} | {k5s} |"
            )
    (out_dir / "EXP4_EXP6_REPORT.md").write_text("\n".join(md) + "\n")
    return summary_obj


def run_suite(out_dir: Path, *, stage: str, suite_name: str = "v2", resume: bool = False) -> None:
    from benchmarks import dynamic_eval_common as common
    from benchmarks import run_level2_kernel_tcp_suite as suite

    _, main24_methods, pareto_methods, _, _, _ = _suite_methods(suite_name)
    panel = select_24_real_traces(out_dir)
    rep4 = [tr for tr in panel if tr["trace_name"] in REPRESENTATIVE_4_TRACES]
    cohort = json.loads(COHORT_MANIFEST.read_bytes())["streaming_test"]
    video_map = {r["name"]: r["path"] for r in cohort if r["name"] in EXP4_VIDEOS}
    video_map["uvg_concat_60s"] = str(LONG60_VIDEO_DIR)

    jobs: list[dict[str, Any]] = []
    if stage in ("main24", "all"):
        jobs.extend(_make_jobs(panel, video_map, EXP4_VIDEOS, main24_methods, (150,), stage_tag="main24", seed=20261221))
    if stage in ("pareto", "all"):
        jobs.extend(_make_jobs(rep4, video_map, PARETO_VIDEOS, pareto_methods, (100, 150, 200, 300, 500), stage_tag="pareto", seed=20261222))
    if stage in ("long60", "all"):
        jobs.extend(_make_jobs(rep4, video_map, ("uvg_concat_60s",), pareto_methods, (150,), stage_tag="long60", seed=20261223, timeout_s=240.0))

    plan_file = out_dir / f"plan_{stage}_{suite_name}.json"
    sources = [
        Path(__file__),
        ROOT / "benchmarks/run_rtc_phase2_verify.py",
        ROOT / "benchmarks/kernel_tcp_emulator.py",
        *sorted((ROOT / "src/sumi").rglob("*.py")),
    ]
    manifest = json.dumps({
        "jobs": jobs,
        "hashes": {str(s.relative_to(ROOT)): hashlib.sha256(s.read_bytes()).hexdigest() for s in sources},
    }, indent=2)
    if plan_file.exists():
        if not resume and plan_file.read_text() != manifest:
            raise ValueError(f"Existing {plan_file.name} mismatch; pass --resume or pick a fresh --out dir.")
    else:
        plan_file.write_text(manifest)

    cal_manifest = json.loads(FROZEN_CAL_MANIFEST.read_bytes())
    todo = [j for j in jobs if not (out_dir / j["group"] / j["method"] / "summary.json").is_file()]
    if todo:
        needed_videos = {j["video"]: j["video_path"] for j in todo}
        videos = {k: suite.read_prepared(Path(vp)) for k, vp in needed_videos.items()}
        with ExitStack() as stack:
            scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="rtc-e4-", dir="/dev/shm")))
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
                pending.append(pool.submit(_score_with_meta, folder, videos[job["video"]], refs[job["video"]], cal_manifest, job))
                if len(pending) >= 3:
                    pending.pop(0).result()
            for fut in pending:
                fut.result()

    summary = aggregate_exp4_exp6(out_dir, cal_manifest, suite_name=suite_name)
    print(f"EXP4/6 COMPLETE: {summary['total_runs']} runs, all_audit_zero={summary['all_audit_zero']}, all_rc_zero={summary['all_rc_zero']}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/rtc_eval/exp4_exp6_real")
    parser.add_argument("--stage", choices=("main24", "pareto", "long60", "all", "aggregate"), default="main24")
    parser.add_argument("--suite", choices=("v2", "v3"), default="v2")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "aggregate":
        cal_manifest = json.loads(FROZEN_CAL_MANIFEST.read_bytes())
        aggregate_exp4_exp6(out, cal_manifest, suite_name=args.suite)
    else:
        run_suite(out, stage=args.stage, suite_name=args.suite, resume=args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
