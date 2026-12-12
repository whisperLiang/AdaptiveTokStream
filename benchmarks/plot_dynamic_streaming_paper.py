"""Generate all 6 publication-grade multi-panel figures (PDF/PNG/SVG @ 450 DPI) for AdaptiveTokStream."""

from __future__ import annotations

import ast
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = ROOT / "artifacts/dynamic_streaming_eval"
E1_DIR = EVAL_ROOT / "e1_codec"
L1_DIR = EVAL_ROOT / "level1_streaming"
L2_DIR = EVAL_ROOT / "level2_kernel_tcp"
AN_DIR = EVAL_ROOT / "analysis"
FIG_DIR = EVAL_ROOT / "figures"

# Colorblind-safe Okabe-Ito inspired publication palette
COLORS = {
    "ATS_PHT_LD": "#0072B2",
    "ATS_PHT_HTS": "#009E73",
    "PHT_LD_Full_Only": "#E69F00",
    "PHT_HTS_Full_Only": "#F0E442",
    "PHT_LD_Atomic_Stage": "#CC79A7",
    "Native_DCVC_LD": "#D55E00",
    "Native_DCVC_HTS": "#A63603",
    "H264_MAE_Style": "#56B4E9",
    "H265_LL_Dynamic": "#4D4D4D",
    "ATS_SF_Adaptive_1500": "#0072B2",
    "ATS_SF_Adaptive_VOD": "#0072B2",
    "SF_Full_Only_1500": "#E69F00",
    "SF_Full_Only_VOD": "#E69F00",
    "SF_Atomic_1500": "#CC79A7",
    "SF_Atomic_Stage_VOD": "#CC79A7",
    "SF_Uniform_1500": "#56B4E9",
    "OrigAdapTok_S128": "#D55E00",
}

LABELS = {
    "ATS_PHT_LD": "AdaptiveTokStream-PHT-LD",
    "ATS_PHT_HTS": "AdaptiveTokStream-PHT-HT-S",
    "PHT_LD_Full_Only": "PHT-LD Full-Only",
    "PHT_HTS_Full_Only": "PHT-HT-S Full-Only",
    "PHT_LD_Atomic_Stage": "PHT-LD Atomic-Stage",
    "Native_DCVC_LD": "Native DCVC-UF-LD",
    "Native_DCVC_HTS": "Native DCVC-UF-HT-S",
    "H264_MAE_Style": "H.264 (MAE-Style RC)",
    "H265_LL_Dynamic": "H.265-LL Dynamic",
}


def _apply_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.4,
        "figure.titlesize": 11.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def _save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", dpi=450, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def _read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    out: list[dict[str, Any]] = []
    for r in rows:
        nr: dict[str, Any] = {}
        for k, v in r.items():
            if v in ("", "None", None):
                nr[k] = None
            else:
                try:
                    nr[k] = float(v) if ("." in v or ("e" in v.lower() and not v.endswith("lecture"))) else int(v)
                except ValueError:
                    nr[k] = v
        out.append(nr)
    return out


def _read_json(path: Path) -> Any:
    return json.loads(path.read_bytes()) if path.is_file() else {}


def _parse_dict_field(val: Any) -> dict[str, Any]:
    if isinstance(val, dict):
        return val
    if isinstance(val, str) and val.startswith("{"):
        try:
            parsed = ast.literal_eval(val)
            return parsed if isinstance(parsed, dict) else {}
        except (ValueError, SyntaxError):
            return {}
    return {}


# ---------------------------------------------------------------------------
# Figure 1: E1 Codec Performance, Progressive Prefixes, Throughput & rANS
# ---------------------------------------------------------------------------
def plot_fig1() -> None:
    rd_rows = _read_csv(E1_DIR / "e1_all_rd.csv")
    e1_sum = _read_json(E1_DIR / "e1_summary.json")
    phase0 = _read_json(EVAL_ROOT / "phase0_gates.json")

    fig, axs = plt.subplots(2, 2, figsize=(11.6, 7.6))
    ax_a, ax_b, ax_c, ax_d = axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]

    # (a) Full-stream VMAF RD (12-video average)
    full_specs = [
        ("pht_ld_l8", "PHT-Tok-LD L=8 (Full)", "#0072B2", "o", "-"),
        ("native_ld", "Native DCVC-UF-LD", "#D55E00", "s", "--"),
        ("pht_hts_l8", "PHT-Tok-HT-S L=8 (Full)", "#009E73", "^", "-"),
        ("native_hts", "Native DCVC-UF-HT-S", "#A63603", "D", "--"),
        ("x265_fast", "x265 Fast (1080p)", "#7F7F7F", "v", ":"),
        ("x265_zerolatency", "x265 ZeroLatency", "#4D4D4D", "<", "-."),
        ("x264_zerolatency", "x264 ZeroLatency", "#56B4E9", ">", "-."),
    ]
    for tag, lbl, col, mk, ls in full_specs:
        sub = [r for r in rd_rows if r["tag"] == tag and str(r["is_full"]) == "True" or (r["tag"] == tag and r["is_full"] is True)]
        if not sub:
            sub = [r for r in rd_rows if r["tag"] == tag and str(r.get("is_full", "")).lower() == "true"]
        if not sub:
            continue
        qps = sorted({int(r["qp"]) for r in sub})
        xs = [np.mean([float(r["mbps"]) for r in sub if int(r["qp"]) == q]) for q in qps]
        ys = [np.mean([float(r["vmaf"]) for r in sub if int(r["qp"]) == q]) for q in qps]
        order = np.argsort(xs)
        ax_a.plot(np.array(xs)[order], np.array(ys)[order], marker=mk, linestyle=ls, color=col, lw=1.8, ms=5.5, label=lbl)

    bd_all = e1_sum.get("bd_rate_summary", {}).get("all12", {})
    bd_ld = bd_all.get("pht_ld_l8_vs_native_ld", {})
    bd_hts = bd_all.get("pht_hts_l8_vs_native_hts", {})
    bd_txt = (
        f"Full-Stream BD-Rate Overhead (12 videos):\n"
        f"• PHT-LD vs Native-LD: PSNR {bd_ld.get('bd_rate_psnr_pct', 0):+.2f}% | VMAF {bd_ld.get('bd_rate_vmaf_pct', 0):+.2f}%\n"
        f"• PHT-HT-S vs Native-HT-S: PSNR {bd_hts.get('bd_rate_psnr_pct', 0):+.2f}% | VMAF {bd_hts.get('bd_rate_vmaf_pct', 0):+.2f}%"
    )
    ax_a.text(0.32, 0.08, bd_txt, transform=ax_a.transAxes, fontsize=7.0,
              bbox=dict(boxstyle="round,pad=0.35", fc="#F7F9FB", ec="#B0C4DE", lw=0.8))
    ax_a.set_title("(a) Full-Stream Rate–Distortion (12 Test Videos, 1080p)")
    ax_a.set_xlabel("Bitrate (Mbps)")
    ax_a.set_ylabel("Netflix VMAF (0–100)")
    ax_a.set_xlim(0.0, 5.4)
    ax_a.set_ylim(38.0, 99.0)
    ax_a.legend(loc="lower right", ncol=1, frameon=True, framealpha=0.92, bbox_to_anchor=(0.99, 0.28))

    # (b) Single-encode Progressive Prefix RD (PHT-LD L=8 across QPs + SF-AdapTok)
    for qp, col, mk in [(16, "#56B4E9", "o"), (32, "#0072B2", "s"), (48, "#009E73", "^"), (63, "#CC79A7", "D")]:
        sub = [r for r in rd_rows if r["tag"] == "pht_ld_l8" and int(r["qp"]) == qp]
        if not sub:
            continue
        stgs = sorted({int(r["stage"]) for r in sub})
        xs = [np.mean([float(r["mbps"]) for r in sub if int(r["stage"]) == s]) for s in stgs]
        ys = [np.mean([float(r["vmaf"]) for r in sub if int(r["stage"]) == s]) for s in stgs]
        ax_b.plot(xs, ys, marker=mk, color=col, lw=1.7, ms=5.0, label=f"PHT-LD Prefix (QP={qp})")
        ax_b.annotate(f"S1", (xs[0], ys[0]), textcoords="offset points", xytext=(-6, -9), fontsize=6.5, color=col)
        ax_b.annotate(f"S5*", (xs[4], ys[4]), textcoords="offset points", xytext=(-4, 5), fontsize=6.5, color=col, fontweight="bold")
        ax_b.annotate(f"S8", (xs[-1], ys[-1]), textcoords="offset points", xytext=(3, -2), fontsize=6.5, color=col)

    for tag, lbl, col, ls in [("sf_adaptive", "SF-AdapTok Adaptive (7 prefixes)", "#D55E00", "--"), ("sf_uniform", "SF-AdapTok Uniform (7 prefixes)", "#7F7F7F", ":")]:
        sub = [r for r in rd_rows if r["tag"] == tag]
        if sub:
            stgs = sorted({int(r["stage"]) for r in sub})
            xs = [np.mean([float(r["mbps"]) for r in sub if int(r["stage"]) == s]) for s in stgs]
            ys = [np.mean([float(r["vmaf"]) for r in sub if int(r["stage"]) == s]) for s in stgs]
            ax_b.plot(xs, ys, marker="*", linestyle=ls, color=col, lw=1.5, ms=6.0, label=lbl)

    ax_b.set_title("(b) Single-Encode Progressive Prefix Trajectories (S5* = Ref)")
    ax_b.set_xlabel("Delivered Prefix Bitrate (Mbps)")
    ax_b.set_ylabel("Netflix VMAF (0–100)")
    ax_b.legend(loc="lower right", frameon=True, framealpha=0.92)

    # (c) 1080p Throughput (H100 + Cross-Host A6000 Online TCP Decode)
    tp = e1_sum.get("throughput_and_incremental", {})
    ch = phase0.get("cross_host_tcp", {})
    cats = ["PHT-LD\n(L=8)", "PHT-LD\n(L=16)", "PHT-HT-S\n(L=8)", "Native\nLD", "Native\nHT-S", "SF-\nAdapTok"]
    keys = ["pht_ld_l8", "pht_ld_l16", "pht_hts_l8", "native_ld", "native_hts", "sf_adaptok"]
    enc_fps = [tp.get(k, {}).get("encode_fps", 0.0) for k in keys]
    dec_fps = [tp.get(k, {}).get("decode_fps", 0.0) for k in keys]
    ser_fps = [tp.get(k, {}).get("serial_fps", 0.0) for k in keys]

    x = np.arange(len(cats))
    w = 0.25
    b1 = ax_c.bar(x - w, enc_fps, w, color="#0072B2", label="H100 Encode FPS")
    b2 = ax_c.bar(x, dec_fps, w, color="#009E73", label="H100 Decode FPS")
    b3 = ax_c.bar(x + w, ser_fps, w, color="#E69F00", label="H100 Serial FPS")
    ax_c.axhline(30.0, color="#C00000", linestyle="--", lw=1.2, label="30 FPS Real-Time Threshold")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax_c.text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"{h:.0f}", ha="center", va="bottom", fontsize=6.5)

    # Annotate cross-host A6000 online decode FPS cleanly above bar tops
    a6_ld = ch.get("h100_to_a6000_pht_ld", {}).get("receiver_online_decode_fps", 0.0)
    a6_hts = ch.get("h100_to_a6000_pht_hts", {}).get("receiver_online_decode_fps", 0.0)
    h1_ld = ch.get("a6000_to_h100_pht_ld", {}).get("receiver_online_decode_fps", 0.0)
    h1_hts = ch.get("a6000_to_h100_pht_hts", {}).get("receiver_online_decode_fps", 0.0)
    ax_c.text(
        0.59, 0.77,
        f"Cross-Host TCP (99f soapbox):\n"
        f"• H100→A6000: LD {a6_ld:.1f} | HT-S {a6_hts:.1f} FPS\n"
        f"• A6000→H100: LD {h1_ld:.1f} | HT-S {h1_hts:.1f} FPS",
        transform=ax_c.transAxes, fontsize=6.7,
        bbox=dict(boxstyle="round,pad=0.30", fc="#F7F9FB", ec="#999999", lw=0.8),
    )
    ax_c.set_title("(c) 1080p Compute Throughput & Cross-Host Online FPS")
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(cats)
    ax_c.set_ylabel("Frames Per Second (FPS)")
    ax_c.set_ylim(0, max(max(dec_fps), 135) * 1.40)
    ax_c.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.9, fontsize=6.2)

    # (d) Incremental rANS Decode vs Repeated Full Decode + Container Overhead
    inc_keys = [("pht_ld_l8", "PHT-LD\n(L=8)"), ("pht_ld_l16", "PHT-LD\n(L=16)"), ("pht_hts_l8", "PHT-HT-S\n(L=8)"), ("pht_hts_l16", "PHT-HT-S\n(L=16)")]
    xi = np.arange(len(inc_keys))
    inc_ms = [tp.get(k, {}).get("incremental_decode", {}).get("incremental_all_stages_ms", 0.0) for k, _ in inc_keys]
    rep_ms = [tp.get(k, {}).get("incremental_decode", {}).get("repeated_full_all_stages_ms", 0.0) for k, _ in inc_keys]
    spd = [tp.get(k, {}).get("incremental_decode", {}).get("speedup", 0.0) for k, _ in inc_keys]
    w2 = 0.34
    bi1 = ax_d.bar(xi - w2 / 2, rep_ms, w2, color="#D55E00", label="Repeated Full Decode (all K prefixes)")
    bi2 = ax_d.bar(xi + w2 / 2, inc_ms, w2, color="#0072B2", label="Incremental rANS Cursor (ours)")
    for i, (r_v, i_v, s_v) in enumerate(zip(rep_ms, inc_ms, spd, strict=True)):
        ax_d.text(xi[i] - w2 / 2, r_v + 8, f"{r_v:.0f}ms", ha="center", va="bottom", fontsize=6.8)
        ax_d.text(xi[i] + w2 / 2, i_v + 8, f"{i_v:.1f}ms\n({s_v:.1f}x)", ha="center", va="bottom", fontsize=6.8, color="#005580", fontweight="bold")
    ax_d.set_title("(d) Incremental rANS Decode vs. Repeated Prefix Decode")
    ax_d.set_xticks(xi)
    ax_d.set_xticklabels([lbl for _, lbl in inc_keys])
    ax_d.set_ylabel("All-Stages Decode Latency per P-Unit (ms)")
    ax_d.set_ylim(0, max(rep_ms + [100]) * 1.18)
    ax_d.legend(loc="upper left", frameon=True, framealpha=0.9)

    fig.suptitle("Figure 1: Progressive Codec Efficiency, Compute Throughput, and Incremental rANS Acceleration (E1)", fontweight="bold", y=1.01)
    fig.tight_layout()
    _save_fig(fig, "fig1_codec_progressive_rd")


# ---------------------------------------------------------------------------
# Figure 2: E2 Main Live Streaming Quality–Latency Pareto, CDF, N1-N8, CIs
# ---------------------------------------------------------------------------
def plot_fig2() -> None:
    p_rows = _read_csv(L1_DIR / "e2_pareto_ld.csv") + _read_csv(L1_DIR / "e2_pareto_hts.csv") + _read_csv(L1_DIR / "e2_pareto_trad.csv")
    e2_main = _read_csv(L1_DIR / "e2_400_pht.csv") + _read_csv(L1_DIR / "e2_400_trad.csv")
    an = _read_json(AN_DIR / "statistical_summary.json")

    fig, axs = plt.subplots(2, 2, figsize=(11.8, 8.0))
    ax_a, ax_b, ax_c, ax_d = axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]

    # (a) Quality-Latency Pareto across 100..800ms
    pareto_methods = [
        ("ATS_PHT_LD", "o", "-"),
        ("PHT_LD_Full_Only", "s", "--"),
        ("Native_DCVC_LD", "^", "--"),
        ("ATS_PHT_HTS", "D", "-"),
        ("Native_DCVC_HTS", "v", ":"),
        ("H264_MAE_Style", "<", "-."),
        ("H265_LL_Dynamic", ">", "-."),
    ]
    for m, mk, ls in pareto_methods:
        sub = [r for r in p_rows if r["method"] == m and r.get("mean_vmaf") is not None]
        if not sub:
            continue
        delays = sorted({int(r["delay_ms"]) for r in sub})
        xs, ys = [], []
        for d in delays:
            sd = [r for r in sub if int(r["delay_ms"]) == d]
            xs.append(float(np.mean([float(r["latency_p99_ms"]) for r in sd])))
            ys.append(float(np.mean([float(r["mean_vmaf"]) for r in sd])))
        ax_a.plot(xs, ys, marker=mk, linestyle=ls, color=COLORS.get(m, "#333333"), lw=1.8, ms=5.5, label=LABELS.get(m, m))
        # Annotate target budget anchors cleanly without stacking
        if m == "ATS_PHT_LD" and 400 in delays:
            idx_t = delays.index(400)
            ax_a.annotate("400 ms", (xs[idx_t], ys[idx_t]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=6.8, fontweight="bold", color=COLORS[m])
        elif m == "ATS_PHT_HTS" and 500 in delays:
            idx_t = delays.index(500)
            ax_a.annotate("500 ms", (xs[idx_t], ys[idx_t]), textcoords="offset points", xytext=(8, -11), ha="left", fontsize=6.8, fontweight="bold", color=COLORS[m])

    ax_a.axvline(233.3, color="#009E73", linestyle=":", lw=1.2)
    ax_a.text(238, 41.5, "HT-S 8f capture\nwait = 233.3 ms", fontsize=7.0, color="#007A59")
    ax_a.set_title("(a) Quality–Latency Pareto Frontier (100–800 ms Budgets)")
    ax_a.set_xlabel("P99 End-to-End Frame Latency (ms)")
    ax_a.set_ylabel("Actual Displayed VMAF")
    ax_a.legend(loc="lower right", frameon=True, framealpha=0.92, ncol=1)

    # (b) Session CDF of Displayed VMAF & Worst-10% Frame VMAF (400ms main)
    for m, ls in [("ATS_PHT_LD", "-"), ("PHT_LD_Full_Only", "--"), ("Native_DCVC_LD", "-."), ("H264_MAE_Style", ":"), ("H265_LL_Dynamic", ":")]:
        vals = sorted(float(r["mean_vmaf"]) for r in e2_main if r["method"] == m and r.get("mean_vmaf") is not None)
        if vals:
            cdf = np.linspace(0.0, 1.0, len(vals), endpoint=True)
            ax_b.plot(vals, cdf, linestyle=ls, color=COLORS.get(m, "#333333"), lw=1.8, label=f"{LABELS.get(m, m)} (Mean)")
        w10 = sorted(float(r["worst10_vmaf"]) for r in e2_main if r["method"] == m and r.get("worst10_vmaf") is not None)
        if w10 and m in ("ATS_PHT_LD", "Native_DCVC_LD"):
            cdfw = np.linspace(0.0, 1.0, len(w10), endpoint=True)
            ax_b.plot(w10, cdfw, linestyle=ls, color=COLORS.get(m, "#333333"), lw=1.2, alpha=0.55, label=f"{LABELS.get(m, m)} (Worst-10%)")

    ax_b.set_title("(b) Session Mean & Worst-10% VMAF CDF (E2 @ 400 ms)")
    ax_b.set_xlabel("Actual Displayed VMAF")
    ax_b.set_ylabel("Cumulative Fraction of Sessions")
    ax_b.set_ylim(0.0, 1.02)
    ax_b.legend(loc="upper left", fontsize=6.9, frameon=True, framealpha=0.92)

    # (c) N1..N8 Scenario Breakdown (Mean Displayed VMAF)
    scen_dict = an.get("e2_main_400ms", {}).get("per_scenario_N1_to_N8", {})
    scens = sorted(scen_dict.keys())
    scen_labels = {
        "N1_wired_office": "N1\nWired",
        "N2_home_wifi": "N2\nHome\nWi-Fi",
        "N3_congested_wifi": "N3\nCong.\nWi-Fi",
        "N4_stationary_4g5g": "N4\nStat.\n4G/5G",
        "N5_walking_mobility": "N5\nWalk\nMob.",
        "N6_driving_handover": "N6\nDrive\nHO",
        "N7_short_outage": "N7\nOutage",
        "N8_shared_uplink": "N8\nShared\nUL",
    }
    short_s = [scen_labels.get(s, s.split("_")[0]) for s in scens]
    bars_m = ["ATS_PHT_LD", "PHT_LD_Full_Only", "Native_DCVC_LD", "H264_MAE_Style", "H265_LL_Dynamic"]
    xs_s = np.arange(len(scens))
    bw = 0.15
    for idx_m, m in enumerate(bars_m):
        vals_m = [scen_dict[s]["summary"].get(m, {}).get("mean_vmaf", {}).get("mean", 0.0) for s in scens]
        offset = (idx_m - (len(bars_m) - 1) / 2.0) * bw
        ax_c.bar(xs_s + offset, vals_m, bw, color=COLORS[m], label=LABELS[m])
    ax_c.set_title("(c) Network Scenario Breakdown (N1–N8, 4×2 Complete Grid Each)")
    ax_c.set_xticks(xs_s)
    ax_c.set_xticklabels(short_s, fontsize=6.7)
    ax_c.set_ylabel("Displayed VMAF (400 ms)")
    ax_c.set_ylim(0.0, 102.0)
    ax_c.legend(loc="upper right", ncol=2, fontsize=6.6, frameon=True, framealpha=0.92)

    # (d) Paired 95% Crossed Bootstrap CI Forest Plot (Delta VMAF)
    boot_a = an.get("e2_main_400ms", {}).get("panel_a_content_12x8_bootstrap", {}).get("comparisons", {})
    boot_b = an.get("e2_main_400ms", {}).get("panel_b_network_4x16_bootstrap", {}).get("comparisons", {})
    comp_pairs = [
        ("ATS_PHT_LD_vs_PHT_LD_Full_Only", "vs. PHT-LD Full-Only"),
        ("ATS_PHT_LD_vs_PHT_LD_Atomic_Stage", "vs. PHT-LD Atomic-Stage"),
        ("ATS_PHT_LD_vs_Native_DCVC_LD", "vs. Native DCVC-UF-LD"),
        ("ATS_PHT_LD_vs_H265_LL_Dynamic", "vs. H.265-LL Dynamic"),
        ("ATS_PHT_LD_vs_H264_MAE_Style", "vs. H.264 (MAE-Style)"),
    ]
    y_pos = np.arange(len(comp_pairs))
    ax_d.axvline(0.0, color="#222222", linestyle="--", lw=1.1)
    for i, (ck, clabel) in enumerate(comp_pairs):
        for dy, bdict, col, taglbl in [(-0.14, boot_a, "#0072B2", "Panel A (12×8 Content)"), (0.14, boot_b, "#009E73", "Panel B (4×16 Stratified)")]:
            st = bdict.get(ck, {}).get("mean_vmaf")
            if not st:
                continue
            mu = float(st["delta_mean"])
            lo, hi = float(st["ci_95"][0]), float(st["ci_95"][1])
            ax_d.errorbar(mu, y_pos[i] + dy, xerr=[[mu - lo], [hi - mu]], fmt="o", color=col, ecolor=col, capsize=3.5, ms=5.0, lw=1.6, label=taglbl if i == 0 else None)
            x_txt = max(0.8, hi + 0.6)
            ax_d.text(x_txt, y_pos[i] + dy, f"{mu:+.2f} [{lo:+.2f}, {hi:+.2f}]", va="center", ha="left", fontsize=6.6, color=col)
    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels([lbl for _, lbl in comp_pairs])
    ax_d.invert_yaxis()
    ax_d.set_title("(d) Paired ΔVMAF (ATS-PHT-LD − Baseline) 95% Crossed Bootstrap CI")
    ax_d.set_xlabel("Paired Displayed VMAF Gain (+ favors AdaptiveTokStream)")
    ax_d.legend(loc="upper right", frameon=True, framealpha=0.92)
    xmin, xmax = ax_d.get_xlim()
    ax_d.set_xlim(min(-14.0, xmin), max(64.0, xmax + 8.5))

    fig.suptitle("Figure 2: Overall Low-Latency Live Streaming Quality–Latency Trade-Off and Statistical Gains (E2)", fontweight="bold", y=1.01)
    fig.tight_layout()
    _save_fig(fig, "fig2_live_quality_latency_pareto")


# ---------------------------------------------------------------------------
# Figure 3: E3.1 Bandwidth Cliff Dynamics & Group C Rho Sensitivity
# ---------------------------------------------------------------------------
def _binned_send_rate_and_queue(row: dict[str, Any], dt: float = 0.25, t_max: float = 10.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ts = np.arange(0.0, t_max + 1e-9, dt)
    if "sender_events" in row and row["sender_events"]:
        send_mbps = np.zeros_like(ts)
        evs = row["sender_events"]
        for ev in evs:
            if ev.get("kind") == "PACKET_ENQUEUED":
                b_idx = min(len(ts) - 1, max(0, int(float(ev["time"]) / dt)))
                nb = max(0, int(ev["end"]) - int(ev["offset"]))
                send_mbps[b_idx] += nb * 8.0 / dt / 1e6
        # Estimate backlog from predicted_finish - t
        q_kb = np.zeros_like(ts)
        for ev in evs:
            if ev.get("kind") == "PACKET_ENQUEUED" and ev.get("predicted_finish") is not None:
                t_e = float(ev["time"])
                b_idx = min(len(ts) - 1, max(0, int(t_e / dt)))
                backlog_s = max(0.0, float(ev["predicted_finish"]) - t_e)
                q_kb[b_idx] = max(q_kb[b_idx], backlog_s * 500.0)  # approx KB queued
        return ts, send_mbps, q_kb
    t_ser = row.get("time_series") or []
    if not t_ser:
        return ts, np.zeros_like(ts), np.zeros_like(ts)
    send_mbps = np.interp(ts, [float(x["t"]) for x in t_ser], [float(x["send_bps"]) / 1e6 for x in t_ser])
    q_kb = np.interp(ts, [float(x["t"]) for x in t_ser], [float(x.get("queue_bytes", 0.0)) / 1024.0 for x in t_ser])
    return ts, send_mbps, q_kb


def plot_fig3() -> None:
    e3_rows = (_read_json(L1_DIR / "e3_adaptation_pht.json") or []) + (_read_json(L1_DIR / "e3_adaptation_trad.json") or [])
    gc_rows = _read_csv(L1_DIR / "e3_group_c_pht.csv") + _read_csv(L1_DIR / "e3_group_c_trad.csv")

    fig, axs = plt.subplots(2, 2, figsize=(11.6, 7.6))
    ax_a, ax_b, ax_c, ax_d = axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]

    cliff_rows = {str(r.get("method") or r.get("policy")): r for r in e3_rows if str(r.get("video")) == "ReadySteadyGo" and "step_profile" in str(r.get("trace"))}

    # (a) Capacity vs Send Rate on ReadySteadyGo bandwidth cliff (4.0 -> 0.45 Mbps at t=5s)
    if cliff_rows:
        ref_r = next(iter(cliff_rows.values()))
        tr_samp = ref_r.get("trace_samples", [])
        if tr_samp:
            tx = [float(x["t"]) for x in tr_samp if float(x["t"]) <= 10.5]
            ty = [float(x["mbps"]) for x in tr_samp if float(x["t"]) <= 10.5]
            ax_a.step(tx, ty, where="post", color="#111111", lw=2.0, linestyle="-", label="Link Capacity (4.0 → 0.45 Mbps)")
            ax_a.fill_between(tx, 0, ty, step="post", color="#CCCCCC", alpha=0.25)

    for m, ls in [("ATS_PHT_LD", "-"), ("PHT_LD_Full_Only", "--"), ("Native_DCVC_LD", "-."), ("H264_MAE_Style", ":")]:
        if m not in cliff_rows:
            continue
        ts, sm, _ = _binned_send_rate_and_queue(cliff_rows[m])
        ax_a.plot(ts, sm, linestyle=ls, color=COLORS[m], lw=1.6, label=LABELS[m])
    ax_a.axvline(5.0, color="#C00000", linestyle="--", lw=1.1)
    ax_a.set_ylim(0, max(ax_a.get_ylim()[1], 21.5))
    ax_a.text(4.85, 16.5, "89% Cliff Drop\n(t = 5.0 s)", color="#C00000", fontsize=7.2, ha="right")
    ax_a.set_title("(a) Send-Rate Response Under 89% Bandwidth Cliff (ReadySteadyGo)")
    ax_a.set_xlabel("Session Time (s)")
    ax_a.set_ylabel("Bitrate (Mbps)")
    ax_a.set_xlim(0, 10.0)
    ax_a.legend(loc="upper right", fontsize=6.8, frameon=True, framealpha=0.92)

    # (b) Frame-by-Frame Displayed VMAF & Delivered Prefix Stage during Cliff
    for m, ls in [("ATS_PHT_LD", "-"), ("PHT_LD_Full_Only", "--"), ("Native_DCVC_LD", "-."), ("H265_LL_Dynamic", ":")]:
        if m not in cliff_rows:
            continue
        vm = cliff_rows[m].get("vmaf_per_frame", [])
        if vm:
            tf = np.arange(len(vm)) / 30.0
            ax_b.plot(tf, vm, linestyle=ls, color=COLORS[m], lw=1.5, label=LABELS[m])
    ax_b.axvline(5.0, color="#C00000", linestyle="--", lw=1.1)
    ax_b.axvspan(5.0, 10.0, color="#FFE5E5", alpha=0.25)
    ax_b.set_title("(b) Actual Displayed VMAF Timeline Across Bandwidth Cliff")
    ax_b.set_xlabel("Playback Time (s)")
    ax_b.set_ylabel("Displayed Frame VMAF")
    ax_b.set_xlim(0, 10.0)
    ax_b.set_ylim(20, 100)
    ax_b.legend(loc="lower left", fontsize=7.0, frameon=True, framealpha=0.92)

    # (c) Group C Normalized Capacity Regime (rho = C / R_ref) -> VMAF
    rhos = sorted({float(r["rho"]) for r in gc_rows if r.get("rho") is not None})
    for m, mk, ls in [("ATS_PHT_LD", "o", "-"), ("PHT_LD_Full_Only", "s", "--"), ("Native_DCVC_LD", "^", "-."), ("H264_MAE_Style", "<", ":"), ("H265_LL_Dynamic", ">", ":")]:
        ys = [np.mean([float(r["mean_vmaf"]) for r in gc_rows if r["method"] == m and abs(float(r["rho"]) - rv) < 1e-6 and r.get("mean_vmaf") is not None]) for rv in rhos]
        if any(np.isfinite(ys)):
            ax_c.plot(rhos, ys, marker=mk, linestyle=ls, color=COLORS[m], lw=1.7, ms=5.0, label=LABELS[m])
    ax_c.axvspan(0.25, 1.5, color="#E8F4FA", alpha=0.45, label="Active Progressive Regime (ρ ≤ 1.5)")
    ax_c.set_xscale("log", base=2)
    ax_c.set_xticks(rhos)
    ax_c.set_xticklabels([f"{r:g}×" for r in rhos])
    ax_c.set_title("(c) Group C Normalized Capacity Sweep (ρ = C / R_ref)")
    ax_c.set_xlabel("Normalized Link Capacity ρ (log2 scale)")
    ax_c.set_ylabel("Actual Displayed VMAF")
    ax_c.legend(loc="lower right", fontsize=6.9, frameon=True, framealpha=0.92)

    # (d) Useful Byte Ratio & Progressive Stage Utilization across rho (ATS_PHT_LD)
    eta_ats = [np.mean([float(r["eta_useful"]) for r in gc_rows if r["method"] == "ATS_PHT_LD" and abs(float(r["rho"]) - rv) < 1e-6]) for rv in rhos]
    eta_full = [np.mean([float(r["eta_useful"]) for r in gc_rows if r["method"] == "PHT_LD_Full_Only" and abs(float(r["rho"]) - rv) < 1e-6]) for rv in rhos]
    eta_nat = [np.mean([float(r["eta_useful"]) for r in gc_rows if r["method"] == "Native_DCVC_LD" and abs(float(r["rho"]) - rv) < 1e-6]) for rv in rhos]
    ax_d.plot(rhos, [100 * e for e in eta_ats], "o-", color=COLORS["ATS_PHT_LD"], lw=1.8, label="ATS-PHT-LD η_useful (%)")
    ax_d.plot(rhos, [100 * e for e in eta_full], "s--", color=COLORS["PHT_LD_Full_Only"], lw=1.6, label="PHT-LD Full-Only η_useful (%)")
    ax_d.plot(rhos, [100 * e for e in eta_nat], "^-.", color=COLORS["Native_DCVC_LD"], lw=1.6, label="Native DCVC-LD η_useful (%)")

    # Stacked bar background for prefix stage mix in ATS_PHT_LD
    s14, s56, s78 = [], [], []
    for rv in rhos:
        sub = [r for r in gc_rows if r["method"] == "ATS_PHT_LD" and abs(float(r["rho"]) - rv) < 1e-6]
        c_low = c_mid = c_hi = 0
        for r in sub:
            sh = _parse_dict_field(r.get("stage_hist"))
            for k, cnt in sh.items():
                si = int(k)
                if 1 <= si <= 4:
                    c_low += int(cnt)
                elif si in (5, 6):
                    c_mid += int(cnt)
                elif si >= 7:
                    c_hi += int(cnt)
        tot = max(1, c_low + c_mid + c_hi)
        s14.append(100.0 * c_low / tot)
        s56.append(100.0 * c_mid / tot)
        s78.append(100.0 * c_hi / tot)

    ax_d2 = ax_d.twinx()
    ax_d2.spines["top"].set_visible(False)
    xi = np.arange(len(rhos))
    ax_d.set_xticks(range(len(rhos)))
    # Keep numeric rho on ax_d by plotting bars carefully on x index vs using log scale: use index x for clean bars!
    ax_d.cla()
    ax_d2.cla()
    ax_d2.spines["top"].set_visible(False)
    ax_d2.bar(xi, s56, width=0.55, color="#F0E442", alpha=0.28, label="Delivered Stages 5–6 Share (%)")
    ax_d2.bar(xi, s78, width=0.55, bottom=s56, color="#009E73", alpha=0.22, label="Delivered Stages 7–8 Share (%)")
    ax_d2.set_ylabel("Prefix Tier Share (%)", color="#007A59")
    ax_d2.yaxis.set_label_position("right")
    ax_d2.yaxis.tick_right()
    ax_d2.set_ylim(0, 115)
    ax_d.plot(xi, [100 * e for e in eta_ats], "o-", color=COLORS["ATS_PHT_LD"], lw=1.9, label="ATS-PHT-LD η_useful (%)")
    ax_d.plot(xi, [100 * e for e in eta_full], "s--", color=COLORS["PHT_LD_Full_Only"], lw=1.7, label="PHT-LD Full-Only η_useful (%)")
    ax_d.plot(xi, [100 * e for e in eta_nat], "^-.", color=COLORS["Native_DCVC_LD"], lw=1.7, label="Native DCVC-LD η_useful (%)")
    ax_d.set_zorder(ax_d2.get_zorder() + 1)
    ax_d.patch.set_visible(False)
    ax_d.set_xticks(xi)
    ax_d.set_xticklabels([f"{r:g}×" for r in rhos])
    ax_d.set_ylim(0, 108)
    ax_d.set_title("(d) Useful Byte Efficiency (η_useful) & Prefix Truncation Mix")
    ax_d.set_xlabel("Normalized Link Capacity ρ = C / R_ref")
    ax_d.set_ylabel("Effective Byte Utilization η_useful (%)")
    h1, l1 = ax_d.get_legend_handles_labels()
    h2, l2 = ax_d2.get_legend_handles_labels()
    ax_d.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=6.5, frameon=True, framealpha=0.92)

    fig.suptitle("Figure 3: Dynamic Bandwidth-Cliff Adaptation and Capacity-Regime Efficiency (E3.1 & Group C)", fontweight="bold", y=1.01)
    fig.tight_layout()
    _save_fig(fig, "fig3_dynamic_adaptation_response")


# ---------------------------------------------------------------------------
# Figure 4: E3.3 Playback Status Timeline & Actual Rendered 1080p Crops
# ---------------------------------------------------------------------------
def _crop_patch(img_bgr: np.ndarray, box_norm: tuple[float, float, float, float]) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    x0, y0, x1, y1 = int(box_norm[0] * w), int(box_norm[1] * h), int(box_norm[2] * w), int(box_norm[3] * h)
    crop = img_bgr[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def plot_fig4() -> None:
    e3_rows = (_read_json(L1_DIR / "e3_adaptation_pht.json") or []) + (_read_json(L1_DIR / "e3_adaptation_trad.json") or [])
    fig = plt.figure(figsize=(11.8, 8.8))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.15, 1.0, 1.0], hspace=0.58, wspace=0.14)

    # Top wide panel: Frame-by-frame playback status bars on ReadySteadyGo step_profile_diagnostic
    ax_t = fig.add_subplot(gs[0, :])
    methods_top = [
        ("ATS_PHT_LD", "ATS-PHT-LD"),
        ("PHT_LD_Full_Only", "PHT-LD Full-Only"),
        ("Native_DCVC_LD", "Native DCVC-LD"),
        ("H264_MAE_Style", "H.264 MAE-Style"),
        ("H265_LL_Dynamic", "H.265-LL Dynamic"),
    ]
    rows_rsg = {str(r.get("method") or r.get("policy")): r for r in e3_rows if str(r.get("video")) == "ReadySteadyGo" and "step_profile" in str(r.get("trace"))}

    for yi, (mk, mlbl) in enumerate(methods_top):
        r = rows_rsg.get(mk, {})
        stgs = r.get("stage_per_frame")
        missed = r.get("missed_per_frame")
        n_f = len(stgs) if stgs else len(r.get("vmaf_per_frame", [])) or 300
        if not stgs and mk in rows_rsg:
            # Traditional methods: stage=1 when not missed if inferred from vmaf jumps or playback
            vm = r.get("vmaf_per_frame", [])
            for fi in range(n_f):
                col = "#D55E00" if (fi > 0 and fi < len(vm) and abs(vm[fi] - vm[fi - 1]) < 1e-3 and fi > 10) else "#0072B2"
                ax_t.broken_barh([(fi / 30.0, 1.0 / 30.0)], (yi - 0.36, 0.72), facecolors=col, edgecolors="none")
        else:
            for fi in range(n_f):
                is_m = missed[fi] if (missed and fi < len(missed)) else False
                st = int(stgs[fi]) if (stgs and fi < len(stgs)) else 0
                if is_m or st == 0:
                    col = "#D55E00"  # Freeze / Repeated Frame
                elif st >= 7:
                    col = "#009E73"  # High Stage (7-8)
                elif st >= 5:
                    col = "#56B4E9"  # Reference Mid Stage (5-6)
                else:
                    col = "#E69F00"  # Coarse Base Prefix (1-4)
                ax_t.broken_barh([(fi / 30.0, 1.0 / 30.0)], (yi - 0.36, 0.72), facecolors=col, edgecolors="none")

    ax_t.axvline(5.0, color="#111111", linestyle="--", lw=1.3)
    for fi in (170, 200, 230):
        ax_t.axvline(fi / 30.0, color="#444444", linestyle=":", lw=0.8)
    ax_t.set_yticks(range(len(methods_top)))
    ax_t.set_yticklabels([lbl for _, lbl in methods_top])
    ax_t.invert_yaxis()
    ax_t.set_xlim(0.0, 10.0)
    ax_t.set_xlabel("Playback Time (s) — Vertical dashed line @ 5.0 s: 89% Bandwidth Cliff (4.0 → 0.45 Mbps)", labelpad=5)
    ax_t.set_title("(a) Actual Frame Playback Status Timeline During Bandwidth Cliff (ReadySteadyGo @ 400 ms)", pad=26)
    legend_handles = [
        Patch(facecolor="#009E73", label="Full / High Stage (7–8)"),
        Patch(facecolor="#56B4E9", label="Reference Tier (Stage 5–6)"),
        Patch(facecolor="#E69F00", label="Coarse Prefix (Stage 1–4)"),
        Patch(facecolor="#D55E00", label="Deadline Miss / Freeze Repeat"),
    ]
    ax_t.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, fontsize=7.2, frameon=True, framealpha=0.95)

    # Bottom 2 rows: Congested frame visual crops on ReadySteadyGo (f=200) and mae_lecture (f=200)
    vis_specs = [
        ("ReadySteadyGo", 200, (0.28, 0.22, 0.70, 0.75), "(b) ReadySteadyGo Frame 200 (t=6.67s, post-cliff)"),
        ("mae_lecture", 200, (0.05, 0.10, 0.62, 0.78), "(c) MAE Lecture Frame 200 (t=6.67s, slide text ROI)"),
    ]
    col_methods = [
        ("ground_truth", "Ground Truth (1080p)", None),
        ("ATS_PHT_LD", "AdaptiveTokStream-PHT-LD", "ATS_PHT_LD"),
        ("Native_DCVC_LD", "Native DCVC-UF-LD", "Native_DCVC_LD"),
        ("H265_LL_Dynamic", "H.265-LL Dynamic", "H265_LL_Dynamic"),
    ]
    for row_idx, (vname, fi, crop_box, _) in enumerate(vis_specs, start=1):
        v_rows = {str(r.get("method") or r.get("policy")): r for r in e3_rows if str(r.get("video")) == vname and "step_profile" in str(r.get("trace"))}
        for col_idx, (dir_tag, title_lbl, rkey) in enumerate(col_methods):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            if dir_tag == "ground_truth":
                p_img = L1_DIR / f"e3_adaptation/ground_truth/{vname}/frame_{fi:04d}.png"
                cap = "Reference Original"
            else:
                p_img = L1_DIR / f"e3_adaptation/{dir_tag}/{vname}__step_profile_diagnostic.txt__d400/frame_dumps/frame_{fi:04d}.png"
                rr = v_rows.get(rkey or "", {})
                vm_l = rr.get("vmaf_per_frame", [])
                ps_l = rr.get("psnr_per_frame", [])
                vm_f = float(vm_l[fi]) if fi < len(vm_l) else float(rr.get("mean_vmaf") or 0.0)
                ps_f = float(ps_l[fi]) if fi < len(ps_l) else float(rr.get("mean_psnr_db") or 0.0)
                cap = f"VMAF={vm_f:.1f} | PSNR={ps_f:.1f} dB"

            if p_img.is_file():
                bgr = cv2.imread(str(p_img))
                rgb_crop = _crop_patch(bgr, crop_box)
                ax.imshow(rgb_crop)
            else:
                ax.text(0.5, 0.5, "Frame PNG\npending", ha="center", va="center", transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(0.8)
            ax.set_title(f"{title_lbl}\n{cap}", fontsize=7.5)
            if col_idx == 0:
                ax.set_ylabel("ReadySteadyGo\nf=200 (t=6.67s)" if vname == "ReadySteadyGo" else "MAE Lecture\nf=200 (t=6.67s)", fontsize=7.6, fontweight="bold")

    fig.suptitle("Figure 4: Actual Frame Playback Timeline and Rendered 1080p Visual Quality During Congestion (E3.3)", fontweight="bold", y=0.99)
    _save_fig(fig, "fig4_playback_timeline_visuals")


# ---------------------------------------------------------------------------
# Figure 5: Level 2 Authentic Kernel TCP, Competing iperf3, Stress & 120s Stability
# ---------------------------------------------------------------------------
def plot_fig5() -> None:
    ga = _read_csv(L2_DIR / "e4_group_a.csv")
    gb = _read_csv(L2_DIR / "e4_group_b.csv")
    st = _read_csv(L2_DIR / "e3_2_stress.csv")
    l120 = _read_json(L2_DIR / "e4_3_long120_summary.json")

    fig, axs = plt.subplots(2, 2, figsize=(11.8, 7.8))
    ax_a, ax_b, ax_c, ax_d = axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]

    # (a) Kernel TCP Group A vs Group B (competing iperf3) Displayed VMAF & P99 Latency
    ms = ["ATS_PHT_LD", "PHT_LD_Full_Only", "Native_DCVC_LD", "H264_MAE_Style", "H265_LL_Dynamic"]
    x = np.arange(len(ms))
    w = 0.34
    va = [np.mean([float(r["mean_vmaf"]) for r in ga if r["method"] == m]) if ga else 0 for m in ms]
    vb = [np.mean([float(r["mean_vmaf"]) for r in gb if r["method"] == m]) if gb else 0 for m in ms]
    ba = ax_a.bar(x - w / 2, va, w, color="#0072B2", label="Group A: Raw Traces (tc/netem + Kernel TCP)")
    bb = ax_a.bar(x + w / 2, vb, w, color="#E69F00", label="Group B: Shared Bottleneck (+ Competing iperf3 TCP)")
    for b in list(ba) + list(bb):
        h = b.get_height()
        if h > 0:
            ax_a.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=6.7)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([LABELS[m].replace("AdaptiveTokStream-", "ATS-") for m in ms], rotation=15, ha="right", fontsize=7.2)
    ax_a.set_ylabel("Actual Displayed VMAF")
    ax_a.set_ylim(0, 95)
    ax_a.set_title("(a) Level 2 Linux Kernel TCP: Standalone vs. Competing iperf3 Flow")
    ax_a.legend(loc="upper right", fontsize=6.9, frameon=True, framealpha=0.92)

    # (b) Multi-Layer Byte Ledger & Total IP Useful Efficiency (Group B)
    src_rows = gb if gb else ga
    used_mb = [np.mean([float(r["used_for_playback_bytes"]) / 1e6 for r in src_rows if r["method"] == m]) for m in ms]
    wasted_mb = [np.mean([float(r["wasted_bytes"]) / 1e6 for r in src_rows if r["method"] == m]) for m in ms]
    rtx_mb = [np.mean([float(r.get("b_rtx_bytes") or 0) / 1e6 for r in src_rows if r["method"] == m]) for m in ms]
    hdr_mb = [np.mean([float(r.get("b_l24_header_bytes") or 0) / 1e6 for r in src_rows if r["method"] == m]) for m in ms]
    eta_tot = [100.0 * np.mean([float(r.get("eta_useful_total") or r.get("eta_useful") or 0) for r in src_rows if r["method"] == m]) for m in ms]

    ax_b.bar(x, used_mb, 0.52, color="#009E73", label="Used for Playback")
    ax_b.bar(x, wasted_mb, 0.52, bottom=used_mb, color="#D55E00", label="Late / Unused App Bytes")
    b2 = np.array(used_mb) + np.array(wasted_mb)
    ax_b.bar(x, rtx_mb, 0.52, bottom=b2, color="#CC79A7", label="Kernel TCP Retrans (B_RTX)")
    b3 = b2 + np.array(rtx_mb)
    ax_b.bar(x, hdr_mb, 0.52, bottom=b3, color="#999999", label="L2–L4 Headers")
    for xi_v, top_v, ev in zip(x, b3 + np.array(hdr_mb), eta_tot, strict=True):
        ax_b.text(xi_v, top_v + 0.08, f"η={ev:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([LABELS[m].replace("AdaptiveTokStream-", "ATS-") for m in ms], rotation=15, ha="right", fontsize=7.2)
    ax_b.set_ylabel("Transmitted IP-Layer Volume (MB / Session)")
    ax_b.set_ylim(0, max(list(b3 + np.array(hdr_mb)) + [1.0]) * 1.24)
    ax_b.set_title("(b) Multi-Layer Byte Ledger & IP Useful Utilization (Group B)")
    ax_b.legend(loc="upper right", ncol=2, fontsize=6.6, frameon=True, framealpha=0.92)

    # (c) Weak-Network Stress under Real Kernel TCP (Loss 0-10% & Outage 100-2000ms)
    loss_cases = [("loss_0.0pct", "0%"), ("loss_0.5pct", "0.5%"), ("loss_1.0pct", "1%"), ("loss_3.0pct", "3%"), ("loss_5.0pct", "5%"), ("loss_10.0pct", "10%"), ("ge_burst_1p5_25", "GE\nBurst")]
    xl = np.arange(len(loss_cases))
    for m, mk, ls in [("ATS_PHT_LD", "o", "-"), ("PHT_LD_Full_Only", "s", "--"), ("Native_DCVC_LD", "^", "-."), ("H264_MAE_Style", "<", ":")]:
        yv = [np.mean([float(r["mean_vmaf"]) for r in st if r.get("stress_case") == ck and r["method"] == m]) if any(r.get("stress_case") == ck and r["method"] == m for r in st) else np.nan for ck, _ in loss_cases]
        ax_c.plot(xl, yv, marker=mk, linestyle=ls, color=COLORS[m], lw=1.7, ms=5.0, label=LABELS[m])
    ax_c.set_xticks(xl)
    ax_c.set_xticklabels([lbl for _, lbl in loss_cases])
    ax_c.set_title("(c) Weak-Network Kernel TCP Retransmission Stress (E3.2)")
    ax_c.set_xlabel("Random Packet Loss / Gilbert–Elliott Burst Condition")
    ax_c.set_ylabel("Actual Displayed VMAF (400 ms)")
    ax_c.legend(loc="lower left", fontsize=6.9, frameon=True, framealpha=0.92)

    # (d) 120s (3,600-frame, 6-scene-cut) Continuous Kernel TCP Timeline
    vm120 = l120.get("vmaf_per_frame", [])
    dl120 = l120.get("delay_per_frame_ms", [])
    if vm120:
        t120 = np.arange(len(vm120)) / 30.0
        # 15-frame moving visual smooth + raw light trace for readability
        win = 15
        vm_sm = np.convolve(vm120, np.ones(win) / win, mode="same")
        ax_d.plot(t120, vm120, color="#56B4E9", lw=0.45, alpha=0.45)
        ax_d.plot(t120, vm_sm, color="#0072B2", lw=1.5, label=f"VMAF (mean={l120.get('mean_vmaf', 0):.1f})")
        ax_d2 = ax_d.twinx()
        ax_d2.spines["top"].set_visible(False)
        if dl120:
            ax_d2.plot(t120, dl120, color="#D55E00", lw=0.75, alpha=0.65, label=f"E2E Latency (P99={l120.get('latency_p99_ms', 0):.0f}ms)")
        ax_d2.set_ylabel("E2E Latency (ms)", color="#D55E00")
        for cut_t in (20, 40, 60, 80, 100):
            ax_d.axvline(cut_t, color="#888888", linestyle=":", lw=0.8)
        ax_d.axvspan(60.0, 60.5, color="#C00000", alpha=0.25, label="500 ms Outage @ t=60s")
        ax_d.text(0.015, 0.91, "3,600 frames | 0 parse/ref errors | Audit reads=0",
                  transform=ax_d.transAxes, fontsize=7.0,
                  bbox=dict(boxstyle="round,pad=0.25", fc="#F7F9FB", ec="#AAAAAA"))
        h1, l1 = ax_d.get_legend_handles_labels()
        h2, l2 = ax_d2.get_legend_handles_labels()
        ax_d.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.6, frameon=True, framealpha=0.92)
    ax_d.set_xlim(0, 120)
    ax_d.set_ylim(18, 102)
    ax_d.set_title("(d) 120s Multi-Scene Continuous Kernel TCP + 500 ms Outage (E4.3)")
    ax_d.set_xlabel("Session Time (s) — 6 Scene Cuts Every 20 s")
    ax_d.set_ylabel("Displayed Frame VMAF")

    fig.suptitle("Figure 5: Authentic Linux Kernel TCP Validation, Competing Traffic, Loss Stress, and Long-Session Stability (E4)", fontweight="bold", y=1.01)
    fig.tight_layout()
    _save_fig(fig, "fig5_kernel_tcp_robustness")


# ---------------------------------------------------------------------------
# Figure 6: E5 Ablations, Prefix Granularity, Bias Sensitivity & Near-Live/VOD
# ---------------------------------------------------------------------------
def plot_fig6() -> None:
    ab_rows = _read_csv(L1_DIR / "e5_ablation.csv")
    pk_rows = _read_csv(L1_DIR / "e5_prefixes.csv")
    bs_rows = _read_csv(L1_DIR / "e5_bias.csv")
    sf_rows = _read_csv(L1_DIR / "ext_sf_streaming.csv")
    nl_hts = _read_csv(L1_DIR / "ext_near_live_hts.csv")
    ad_rows = _read_csv(L1_DIR / "ext_adaptok_streaming.csv")

    fig, axs = plt.subplots(2, 2, figsize=(11.8, 8.0))
    ax_a, ax_b, ax_c, ax_d = axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]

    # (a) E5.1 Component Ablation + Paired Fixed-QP Control
    ab_order = [
        ("A0_Native_FixedQP", "A0\nNat FixQP", "#999999"),
        ("A1_Native_DynQP_NoDL", "A1\nNat DynQP", "#E69F00"),
        ("A2_Native_DynQP_DL", "A2\nNat +DL", "#D55E00"),
        ("A3_PHT_Full_Only", "A3\nPHT Full", "#F0E442"),
        ("A3b_PHT_Atomic_Stage", "A3b\nAtomicStg", "#CC79A7"),
        ("A4b_PHT_FixedQP_FullOnly", "A4b\nFixQP Full", "#BBBBBB"),
        ("A4_PHT_FixedQP_Prog", "A4\nFixQP Prog", "#56B4E9"),
        ("A5_PHT_NoDeadline_Prog", "A5\nProg NoDL", "#66C2A5"),
        ("A6_Paired_LockedQP", "A6-Lock\n(Same QP)", "#3B8EC2"),
        ("A6_ATS_Full", "A6\nATS Full", "#0072B2"),
    ]
    xa = np.arange(len(ab_order))
    v_means = [np.mean([float(r["mean_vmaf"]) for r in ab_rows if r["method"] == m]) if any(r["method"] == m for r in ab_rows) else 0.0 for m, _, _ in ab_order]
    q_means = [np.mean([float(r["qoe_aux"]) for r in ab_rows if r["method"] == m]) if any(r["method"] == m for r in ab_rows) else 0.0 for m, _, _ in ab_order]
    bars = ax_a.bar(xa, v_means, 0.58, color=[c for _, _, c in ab_order], edgecolor="#333333", linewidth=0.5)
    for b, vm, qm in zip(bars, v_means, q_means, strict=True):
        ax_a.text(b.get_x() + b.get_width() / 2, vm + 0.8, f"{vm:.1f}\n({qm:.2f})", ha="center", va="bottom", fontsize=6.1)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([lbl for _, lbl, _ in ab_order], fontsize=6.5, rotation=14, ha="right")
    ax_a.set_ylim(0, max(v_means + [60]) * 1.18)
    ax_a.set_ylabel("Displayed VMAF (annot: QoE_aux)")
    ax_a.set_title("(a) Mechanism Ablation & Paired Fixed-QP Control (E5.1)")

    # (b) E5.2 Prefix Count K in {2, 4, 8, 16}
    ks = [2, 4, 8, 16]
    xk = np.arange(len(ks))
    kv = [np.mean([float(r["mean_vmaf"]) for r in pk_rows if int(r.get("prefix_count") or 0) == k]) if any(int(r.get("prefix_count") or 0) == k for r in pk_rows) else 0.0 for k in ks]
    ke = [100.0 * np.mean([float(r["eta_useful"]) for r in pk_rows if int(r.get("prefix_count") or 0) == k]) if any(int(r.get("prefix_count") or 0) == k for r in pk_rows) else 0.0 for k in ks]
    sched_us = []
    for k in ks:
        sub = [r for r in pk_rows if int(r.get("prefix_count") or 0) == k]
        vals = []
        for r in sub:
            sc = _parse_dict_field(r.get("scheduler"))
            if sc.get("prefix_calls"):
                vals.append(1000.0 * float(sc.get("prefix_ms", 0.0)) / float(sc["prefix_calls"]))
        sched_us.append(float(np.mean(vals)) if vals else 0.0)

    ax_b.plot(xk, kv, "o-", color="#0072B2", lw=2.0, ms=6.0, label="Displayed VMAF (left)")
    ax_b.set_ylabel("Displayed VMAF", color="#0072B2")
    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.plot(xk, ke, "s--", color="#009E73", lw=1.7, ms=5.5, label="Useful Bytes η_useful % (right)")
    ax_b2.set_ylabel("η_useful (%)", color="#009E73")
    for xi_v, vm, us in zip(xk, kv, sched_us, strict=True):
        ax_b.annotate(
            f"{vm:.2f}\n({us:.0f}µs/call)",
            (xi_v, vm),
            textcoords="offset points",
            xytext=(0, -10),
            ha="center",
            va="top",
            fontsize=6.6,
            color="#004C78",
        )
    ax_b.set_xticks(xk)
    ax_b.set_xticklabels([f"K = {k}" for k in ks])
    ax_b.set_xlim(-0.35, 3.35)
    ax_b.set_ylim(38.0, 72.0)
    ax_b2.set_ylim(55.0, 102.0)
    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=7.0, frameon=True)
    ax_b.set_title("(b) Progressive Prefix Granularity & Scheduler Overhead (E5.2)")

    # (c) E5.3 Bandwidth Estimation Error eps in [-30%, +30%] + Oracle
    eps_vals = [-0.30, -0.20, -0.10, 0.0, 0.10, 0.20, 0.30]
    xp = [int(round(e * 100)) for e in eps_vals]
    all_ys: list[float] = []
    for fam, mk, ls in [("ATS_PHT_LD", "o", "-"), ("PHT_LD_Full_Only", "s", "--"), ("Native_DCVC_LD", "^", "-.")]:
        ys = [np.mean([float(r["mean_vmaf"]) for r in bs_rows if r.get("family") == fam and str(r.get("eps")) != "oracle" and abs(float(r["eps"]) - ev) < 1e-6]) for ev in eps_vals]
        all_ys.extend(ys)
        ax_c.plot(xp, ys, marker=mk, linestyle=ls, color=COLORS[fam], lw=1.8, ms=5.2, label=LABELS[fam])
    orc = [float(r["mean_vmaf"]) for r in bs_rows if r.get("family") == "ATS_PHT_LD_Oracle"]
    if orc:
        orc_mean = float(np.mean(orc))
        all_ys.append(orc_mean)
        ax_c.axhline(orc_mean, color="#009E73", linestyle=":", lw=1.5, label=f"Fixed-QP Prefix Oracle ({orc_mean:.2f})")
    ax_c.axvline(0, color="#666666", linestyle=":", lw=0.9)
    ax_c.set_xticks(xp)
    ax_c.set_xticklabels([f"{p:+d}%" for p in xp])
    c_lo = min(42.5, float(min(all_ys)) - 2.5) if all_ys else 42.5
    c_hi = max(55.2, float(max(all_ys)) + 1.5) if all_ys else 58.0
    ax_c.set_ylim(c_lo, c_hi)
    ax_c.set_title("(c) Bandwidth Estimation Bias Sensitivity & Oracle Bound (E5.3)")
    ax_c.set_xlabel("Estimator Bias ε = (Ĉ − C) / C")
    ax_c.set_ylabel("Actual Displayed VMAF (400 ms)")
    ax_c.legend(loc="lower right", fontsize=6.7, frameon=True, framealpha=0.92)

    # (d) Extended 1.5s Near-Live & Buffered VOD Generalization (SF-AdapTok, AdapTok, PHT-HT-S)
    ext_all = sf_rows + nl_hts + ad_rows
    ext_specs = [
        ("ATS_SF_Adaptive_VOD", "ATS SF-Adap\n(VOD 2s)", "#0072B2"),
        ("SF_Full_Only_VOD", "SF Full-Only\n(VOD 2s)", "#E69F00"),
        ("SF_Atomic_Stage_VOD", "SF Atomic\n(VOD 2s)", "#CC79A7"),
        ("ATS_SF_Adaptive_1500", "ATS SF-Adap\n(1.5s Live)", "#0072B2"),
        ("SF_Full_Only_1500", "SF Full-Only\n(1.5s Live)", "#E69F00"),
        ("SF_Uniform_1500", "SF Uniform\n(1.5s Live)", "#56B4E9"),
        ("OrigAdapTok_S128", "Orig AdapTok\n(1.5s Live)", "#D55E00"),
        ("ATS_PHT_HTS", "ATS PHT-HT-S\n(1.5s Live)", "#009E73"),
    ]
    xe = np.arange(len(ext_specs))
    ev_m = [np.mean([float(r["mean_vmaf"]) for r in ext_all if r["method"] == m]) if any(r["method"] == m for r in ext_all) else 0.0 for m, _, _ in ext_specs]
    eq_m = [np.mean([float(r["qoe_aux"]) for r in ext_all if r["method"] == m]) if any(r["method"] == m for r in ext_all) else 0.0 for m, _, _ in ext_specs]
    be = ax_d.bar(xe, ev_m, 0.56, color=[c for _, _, c in ext_specs], edgecolor="#333333", linewidth=0.5)
    for b, vm, qm in zip(be, ev_m, eq_m, strict=True):
        if vm > 0:
            ax_d.text(b.get_x() + b.get_width() / 2, vm + 0.8, f"{vm:.1f}\n({qm:.2f})", ha="center", va="bottom", fontsize=6.1)
    ax_d.axvline(2.5, color="#444444", linestyle="--", lw=1.0)
    sf_500 = [r for r in sf_rows if "500ms_check" in str(r.get("method"))]
    if sf_500:
        r5 = sf_500[0]
        ax_d.text(0.55, 0.84, f"SF 500ms Compute Boundary Check:\nDMR={100*float(r5['deadline_miss_rate']):.1f}%, VMAF={float(r5.get('mean_vmaf') or 0):.1f} (excluded <1.5s)",
                  transform=ax_d.transAxes, fontsize=6.4, bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5EE", ec="#D55E00"))
    ax_d.set_xticks(xe)
    ax_d.set_xticklabels([lbl for _, lbl, _ in ext_specs], fontsize=6.4)
    ax_d.set_ylim(0, max(ev_m + [75]) * 1.24)
    ax_d.set_ylabel("Displayed VMAF (annot: QoE_aux)")
    ax_d.set_title("(d) Token-Based Generalization: 1.5s Near-Live & Buffered VOD")

    fig.suptitle("Figure 6: Component Ablations, Prefix Granularity, Prediction-Error Robustness, and VOD Generalization (E5)", fontweight="bold", y=1.01)
    fig.tight_layout()
    _save_fig(fig, "fig6_ablation_sensitivity_vod")


def main() -> int:
    _apply_pub_style()
    plot_fig1()
    plot_fig2()
    plot_fig3()
    plot_fig4()
    plot_fig5()
    plot_fig6()
    print(f"Generated all 6 publication figures in {FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
