"""Render scale experiment comparisons in the unified double-column publication style."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, NullFormatter

ROOT = Path(__file__).resolve().parents[1]

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "axes.grid": False,
    "legend.frameon": False,
    "legend.fontsize": 7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "figure.dpi": 120,
    "savefig.dpi": 450,
})

METHOD_ORDER = [
    "pht_hts_protected",
    "pht_ld_protected",
    "sf_opt_l12",
    "B4_grad_shvc_authentic",
    "B5_swift_restored_waterfill",
    "B2_robust_mpc_hevc_swift5",
    "B1_bola_hevc_swift5",
    "B3_bola_fs_hevc_swift5",
]

METHOD_STYLE: dict[str, dict[str, Any]] = {
    "pht_hts_protected": {
        "label": "PHT-Tok-HT-S",
        "short": "PHT-HT-S",
        "color": "#23658c",
        "marker": "o",
        "ls": "-",
        "lw": 1.35,
        "zorder": 6,
    },
    "pht_ld_protected": {
        "label": "PHT-Tok-LD",
        "short": "PHT-LD",
        "color": "#2a897e",
        "marker": "s",
        "ls": "-",
        "lw": 1.35,
        "zorder": 5,
    },
    "sf_opt_l12": {
        "label": "SF-AdapTok",
        "short": "SF-AdapTok",
        "color": "#766aa3",
        "marker": "D",
        "ls": "-",
        "lw": 1.3,
        "zorder": 5,
    },
    "sf_opt_l7": {
        "label": "SF-AdapTok (7t)",
        "short": "SF (7t)",
        "color": "#968bbf",
        "marker": "d",
        "ls": "-.",
        "lw": 1.1,
        "zorder": 4,
    },
    "sf_scale_7k": {
        "label": "SF-AdapTok (A0)",
        "short": "SF (A0)",
        "color": "#b4accf",
        "marker": "D",
        "ls": "--",
        "lw": 1.05,
        "zorder": 3,
    },
    "B4_grad_shvc_authentic": {
        "label": "Grad-SHVC (B4)",
        "short": "Grad-SHVC",
        "color": "#b67120",
        "marker": "^",
        "ls": "--",
        "lw": 1.15,
        "zorder": 3,
    },
    "B5_swift_restored_waterfill": {
        "label": "Swift (B5)",
        "short": "Swift",
        "color": "#ac5960",
        "marker": "v",
        "ls": "--",
        "lw": 1.15,
        "zorder": 3,
    },
    "B2_robust_mpc_hevc_swift5": {
        "label": "Robust-MPC (B2)",
        "short": "Robust-MPC",
        "color": "#53786f",
        "marker": "P",
        "ls": ":",
        "lw": 1.15,
        "zorder": 2,
    },
    "B1_bola_hevc_swift5": {
        "label": "BOLA (B1)",
        "short": "BOLA",
        "color": "#666971",
        "marker": "X",
        "ls": ":",
        "lw": 1.1,
        "zorder": 2,
    },
    "B3_bola_fs_hevc_swift5": {
        "label": "BOLA-FS (B3)",
        "short": "BOLA-FS",
        "color": "#57749d",
        "marker": "*",
        "ls": "-.",
        "lw": 1.0,
        "zorder": 1,
    },
}

PANEL_SHAKENDRY = [
    ("N1_broadband", "N1\nBroadband"),
    ("N2_mobile", "N2\nMobile"),
    ("N3_stress", "N3\nStress"),
]
PANEL_UVG7 = [
    ("N1_strat6", "N1\nStrat-6"),
    ("N2_strat6", "N2\nStrat-6"),
    ("N3_strat6", "N3\nStrat-6"),
]
UVG7_VIDEOS = [
    "Beauty",
    "Bosphorus",
    "HoneyBee",
    "Jockey",
    "ReadySteadyGo",
    "ShakeNDry",
    "YachtRide",
]


def _read_csv(path: Path, *, method_override: str | None = None, filter_policy: str | None = None) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if filter_policy and row.get("policy") and row["policy"] != filter_policy:
                continue
            r = dict(row)
            if method_override is not None:
                r["method"] = method_override
            for col in (
                "swift_qoe_psnr", "swift_qoe_perceptual", "live_qoe",
                "mean_psnr_db", "pooled_psnr_db", "ms_ssim", "lpips", "dists",
                "playback_fps", "miss_rate", "rebuffer_ratio", "freeze_ratio",
                "stall_s", "actual_sent_mbps", "bandwidth_utilization", "wasted_bytes_ratio",
                "qp", "stage", "videos", "mbps", "mean_frame_psnr", "pooled_psnr", "decode_ms",
            ):
                if col in r and r[col] not in ("", None):
                    r[col] = float(r[col])
            out.append(r)
    return out


def _panel_title(ax: plt.Axes, letter: str, subtitle: str = "", *, x_off: float = 0.075, y: float = 1.055) -> None:
    ax.text(0.0, y, letter, fontsize=9, fontweight="bold", transform=ax.transAxes, va="bottom", ha="left")
    if subtitle:
        ax.text(x_off, y, subtitle, fontsize=7.8, transform=ax.transAxes, va="bottom", ha="left")


def _top_legend(fig: plt.Figure, ax: plt.Axes, *, ncol: int = 4) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if labels:
        fig.legend(
            handles, labels, loc="upper center", ncol=min(ncol, len(labels)),
            bbox_to_anchor=(0.5, 0.995), borderaxespad=0, handlelength=1.8, columnspacing=1.2,
        )


def _save_fig(fig: plt.Figure, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ax in fig.axes:
        if ax.get_xscale() == "log":
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _pos: f"{x:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
        if ax.get_yscale() == "log":
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _pos: f"{y:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
    stem = out_dir / name
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    svg = stem.with_suffix(".svg")
    fig.savefig(svg, bbox_inches="tight")
    lines = svg.read_text(encoding="utf-8").splitlines()
    svg.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
    fig.savefig(stem.with_suffix(".png"), dpi=450, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name} (.pdf/.svg/.png)", flush=True)


def _load_shakendry_rows(scale_dir: Path, paper_v2: Path) -> dict[str, list[dict[str, Any]]]:
    by_panel: dict[str, list[dict[str, Any]]] = {}
    for panel, _ in PANEL_SHAKENDRY:
        rows: list[dict[str, Any]] = []
        rows.extend(_read_csv(paper_v2 / f"shvc_grad_{panel}/external_vod_summary.csv"))
        for tag in ("sf_scale_7k", "sf_opt_l7", "sf_opt_l12", "pht_hts_protected", "pht_ld_protected"):
            rows.extend(_read_csv(
                scale_dir / f"shakendry_{tag}_v3_{panel}/summary.csv",
                method_override=tag,
                filter_policy="vod_waterfill",
            ))
        rows.extend(_read_csv(scale_dir / f"swift_restored_track_a/shakendry_{panel}.csv"))
        by_panel[panel] = rows
    return by_panel


def _load_uvg7_rows(scale_dir: Path, paper_v2: Path, panel_manifest_path: Path) -> dict[str, list[dict[str, Any]]]:
    manifest = json.loads(panel_manifest_path.read_bytes())
    by_panel: dict[str, list[dict[str, Any]]] = {}
    for spanel, full_panel in (("N1_strat6", "N1_broadband"), ("N2_strat6", "N2_mobile"), ("N3_strat6", "N3_stress")):
        allowed = {item["name"] for item in manifest[spanel]}
        rows = [
            r for r in _read_csv(paper_v2 / f"uvg7_external_vod_{full_panel}/external_vod_summary.csv")
            if r["trace"] in allowed
        ]
        for tag in ("sf_scale_7k", "sf_opt_l12", "pht_hts_protected", "pht_ld_protected"):
            rows.extend(_read_csv(
                scale_dir / f"uvg7_{tag}_v3_{spanel}/summary.csv",
                method_override=tag,
                filter_policy="vod_waterfill",
            ))
        rows.extend(_read_csv(scale_dir / f"swift_restored_track_a/uvg7_{spanel}.csv"))
        by_panel[spanel] = rows
    return by_panel


def _ecdf(values: list[float]) -> tuple[np.ndarray, np.ndarray]:
    xs = np.sort(np.asarray(values, dtype=np.float64))
    ys = np.arange(1, len(xs) + 1, dtype=np.float64) / len(xs)
    return xs, ys


def _get_paired(paired: dict[str, Any], m_ours: str, m_base: str) -> dict[str, Any] | None:
    fwd = f"{m_ours}_minus_{m_base}"
    if fwd in paired:
        return paired[fwd]
    rev = f"{m_base}_minus_{m_ours}"
    if rev in paired:
        item = paired[rev]
        return {
            "mean": -float(item["mean"]),
            "median": -float(item["median"]),
            "ci_95": [-float(item["ci_95"][1]), -float(item["ci_95"][0])],
            "paired_win_fraction": round(1.0 - float(item["paired_win_fraction"]), 4),
        }
    return None


def _draw_regime_lines(
    ax: plt.Axes,
    panel_specs: list[tuple[str, str]],
    summary_dict: dict[str, dict[str, Any]],
    methods: list[str],
    metric_key: str,
    *,
    scale: float = 1.0,
    ylabel: str = "",
    letter: str = "a",
    subtitle: str = "",
    x_off: float = 0.075,
    symlog_linthresh: float | None = None,
    ylim: tuple[float, float] | None = None,
    zero_line: bool = False,
) -> None:
    x = np.arange(len(panel_specs), dtype=np.float64)
    for m in methods:
        st = METHOD_STYLE[m]
        ys = [float(summary_dict[p]["methods"][m][metric_key]) * scale for p, _ in panel_specs]
        ax.plot(
            x, ys, color=st["color"], marker=st["marker"], linestyle=st["ls"],
            linewidth=st["lw"], markersize=4.0, label=st["label"], zorder=st["zorder"],
        )
    if zero_line:
        ax.axhline(0.0, color="#80858c", linestyle="--", linewidth=0.7, zorder=0)
    if symlog_linthresh is not None:
        ax.set_yscale("symlog", linthresh=symlog_linthresh)
        ax.set_yticks([0, 1, 10, 100])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in panel_specs])
    ax.set_xlim(-0.22, len(panel_specs) - 0.78)
    ax.set_ylabel(ylabel)
    _panel_title(ax, letter, subtitle, x_off=x_off)


def plot_fig1_shakendry_vod_overview(streaming: dict[str, Any], out_dir: Path) -> None:
    sd = streaming["shakendry_20trace_vod"]
    methods = [m for m in METHOD_ORDER if m in sd["N1_broadband"]["methods"]]

    fig, axs = plt.subplots(2, 2, figsize=(7.08, 4.45))
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.11, top=0.83, hspace=0.40, wspace=0.28)

    _draw_regime_lines(
        axs[0, 0], PANEL_SHAKENDRY, sd, methods, "swift_qoe_psnr_mean",
        ylabel="Swift-QoE (PSNR scale)", letter="a", subtitle="Streaming QoE",
        ylim=(-28, 38), zero_line=True,
    )
    _draw_regime_lines(
        axs[0, 1], PANEL_SHAKENDRY, sd, methods, "rebuffer_ratio_mean",
        scale=100.0, ylabel="Rebuffer ratio (%)", letter="b", subtitle="Rebuffering",
        symlog_linthresh=1.0, ylim=(-0.2, 220),
    )
    _draw_regime_lines(
        axs[1, 0], PANEL_SHAKENDRY, sd, methods, "mean_psnr_db",
        ylabel="Displayed PSNR (dB)", letter="c", subtitle="Displayed fidelity",
        ylim=(22.5, 36.8),
    )
    _draw_regime_lines(
        axs[1, 1], PANEL_SHAKENDRY, sd, methods, "lpips_mean",
        ylabel="LPIPS-Alex", letter="d", subtitle="Perceptual distortion",
        ylim=(0.18, 0.41),
    )

    _top_legend(fig, axs[0, 0], ncol=4)
    _save_fig(fig, out_dir, "fig1_shakendry_vod_overview")


def plot_fig2_shakendry_cdf_pareto(
    sd_rows: dict[str, list[dict[str, Any]]],
    streaming: dict[str, Any],
    out_dir: Path,
) -> None:
    sd_sum = streaming["shakendry_20trace_vod"]
    methods = [m for m in METHOD_ORDER if m in sd_sum["N1_broadband"]["methods"]]

    fig, axs = plt.subplots(2, 3, figsize=(7.08, 4.35))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.11, top=0.82, hspace=0.44, wspace=0.27)

    cdf_xlims = {
        "N1_broadband": (20.0, 36.0),
        "N2_mobile": (-15.0, 36.0),
        "N3_stress": (-65.0, 35.0),
    }
    pareto_offsets = {
        "N1_broadband": {
            "pht_hts_protected": (5, 2),
            "pht_ld_protected": (5, -5),
            "sf_opt_l12": (5, -2),
            "sf_scale_7k": (5, -2),
            "B4_grad_shvc_authentic": (5, 3),
            "B5_swift_restored_waterfill": (5, -6),
            "B2_robust_mpc_hevc_swift5": (-18, 6),
            "B1_bola_hevc_swift5": (-12, -8),
        },
        "N2_mobile": {
            "pht_hts_protected": (5, 2),
            "pht_ld_protected": (5, -5),
            "sf_opt_l12": (5, -1),
            "sf_scale_7k": (5, -1),
            "B4_grad_shvc_authentic": (-14, -10),
            "B5_swift_restored_waterfill": (-10, -9),
            "B2_robust_mpc_hevc_swift5": (4, 6),
            "B1_bola_hevc_swift5": (-12, -9),
        },
        "N3_stress": {
            "pht_hts_protected": (5, 2),
            "pht_ld_protected": (5, -5),
            "sf_opt_l12": (5, -1),
            "sf_scale_7k": (5, -1),
            "B4_grad_shvc_authentic": (-18, -10),
            "B5_swift_restored_waterfill": (-18, 6),
            "B2_robust_mpc_hevc_swift5": (-10, 7),
            "B1_bola_hevc_swift5": (5, -9),
        },
    }

    for col, (panel, plabel) in enumerate(PANEL_SHAKENDRY):
        ax_cdf = axs[0, col]
        ax_par = axs[1, col]
        rows = sd_rows[panel]
        name_clean = plabel.replace("\n", " ")
        for m in methods:
            st = METHOD_STYLE[m]
            vals = [float(r["swift_qoe_psnr"]) for r in rows if r["method"] == m]
            xs, ys = _ecdf(vals)
            ax_cdf.step(
                xs, ys, where="post",
                color=st["color"], linestyle=st["ls"], linewidth=1.1,
                label=st["label"], zorder=st["zorder"],
            )
            mst = sd_sum[panel]["methods"][m]
            reb = float(mst["rebuffer_ratio_mean"]) * 100.0
            psnr = float(mst["mean_psnr_db"])
            ax_par.scatter(
                reb, psnr, s=22, color=st["color"], marker=st["marker"],
                edgecolor="white", linewidth=0.4, zorder=st["zorder"] + 2,
            )
            if m != "B3_bola_fs_hevc_swift5":
                dx, dy = pareto_offsets[panel][m]
                lbl = "B1/B3" if m == "B1_bola_hevc_swift5" else st["short"]
                ax_par.annotate(
                    lbl, (reb, psnr), xytext=(dx, dy), textcoords="offset points",
                    fontsize=5.8, color=st["color"],
                )

        ax_cdf.set_xlim(*cdf_xlims[panel])
        ax_cdf.set_ylim(0, 1.04)
        ax_cdf.set_xlabel("Swift-QoE")
        if col == 0:
            ax_cdf.set_ylabel("Empirical CDF")
        _panel_title(ax_cdf, chr(97 + col), name_clean, x_off=0.10)

        x_hi = {"N1_broadband": 1.05, "N2_mobile": 30.0, "N3_stress": 148.0}[panel]
        ax_par.set_xlim(-x_hi * 0.07, x_hi)
        ax_par.set_ylim(22.5, 36.8)
        ax_par.set_xlabel("Rebuffer ratio (%)")
        if col == 0:
            ax_par.set_ylabel("Mean PSNR (dB)")
        _panel_title(ax_par, chr(100 + col), name_clean, x_off=0.10)

    _top_legend(fig, axs[0, 0], ncol=4)
    _save_fig(fig, out_dir, "fig2_shakendry_vod_cdf_pareto")


def plot_fig3_uvg7_generalization(
    uvg_rows: dict[str, list[dict[str, Any]]],
    streaming: dict[str, Any],
    out_dir: Path,
) -> None:
    uvg_sum = streaming["uvg7_strat6_vod"]
    methods = [m for m in METHOD_ORDER if m in uvg_sum["N1_strat6"]["methods"]]

    fig = plt.figure(figsize=(7.08, 4.95))
    gs = fig.add_gridspec(2, 6, height_ratios=[0.95, 1.3], hspace=0.45, wspace=0.52,
                          left=0.11, right=0.96, bottom=0.12, top=0.84)
    ax_qoe = fig.add_subplot(gs[0, :3])
    ax_reb = fig.add_subplot(gs[0, 3:])
    ax_hmaps = [fig.add_subplot(gs[1, 0:2]), fig.add_subplot(gs[1, 2:4]), fig.add_subplot(gs[1, 4:6])]

    _draw_regime_lines(
        ax_qoe, PANEL_UVG7, uvg_sum, methods, "swift_qoe_psnr_mean",
        ylabel="Mean Swift-QoE", letter="a", subtitle="UVG-7 QoE (42 runs/regime)",
        ylim=(-28, 38), zero_line=True, x_off=0.09,
    )
    _draw_regime_lines(
        ax_reb, PANEL_UVG7, uvg_sum, methods, "rebuffer_ratio_mean",
        scale=100.0, ylabel="Rebuffer ratio (%)", letter="b", subtitle="UVG-7 Rebuffering",
        symlog_linthresh=1.0, ylim=(-0.2, 220), x_off=0.09,
    )

    muted_div = LinearSegmentedColormap.from_list("muted_div", ["#ac5960", "#f4f2ed", "#23658c"])
    short_cols = [METHOD_STYLE[m]["short"] for m in methods]
    for idx, (spanel, plabel) in enumerate(PANEL_UVG7):
        ax_h = ax_hmaps[idx]
        rows = uvg_rows[spanel]
        mat = np.zeros((len(UVG7_VIDEOS), len(methods)), dtype=np.float64)
        for r_i, vname in enumerate(UVG7_VIDEOS):
            for c_i, m in enumerate(methods):
                vals = [float(r["swift_qoe_psnr"]) for r in rows if r["video"] == vname and r["method"] == m]
                mat[r_i, c_i] = float(np.mean(vals)) if vals else float("nan")

        vmin, vmax = (16.0, 38.0) if idx < 2 else (-24.0, 35.0)
        im = ax_h.imshow(mat, cmap=muted_div, vmin=vmin, vmax=vmax, aspect="auto")
        ax_h.set_xticks(np.arange(len(methods)))
        ax_h.set_xticklabels(short_cols, rotation=36, ha="right", fontsize=6.0)
        ax_h.set_yticks(np.arange(len(UVG7_VIDEOS)))
        ax_h.set_yticklabels(UVG7_VIDEOS if idx == 0 else [""] * len(UVG7_VIDEOS), fontsize=6.5)
        ax_h.tick_params(length=0)
        _panel_title(ax_h, chr(99 + idx), plabel.replace("\n", " "), x_off=0.12, y=1.04)

        for r_i in range(len(UVG7_VIDEOS)):
            for c_i in range(len(methods)):
                val = mat[r_i, c_i]
                norm_v = (val - vmin) / max(1e-6, vmax - vmin)
                txt_col = "white" if (norm_v < 0.20 or norm_v > 0.82) else "#1f2933"
                ax_h.text(
                    c_i, r_i, f"{val:.1f}", ha="center", va="center",
                    fontsize=5.3, fontweight="bold" if c_i < 2 else "normal", color=txt_col,
                )
        cbar = fig.colorbar(im, ax=ax_h, fraction=0.055, pad=0.04)
        cbar.ax.tick_params(labelsize=5.8, length=2)

    _top_legend(fig, ax_qoe, ncol=4)
    _save_fig(fig, out_dir, "fig3_uvg7_vod_generalization")


def plot_fig4_track_b_60s(scale_dir: Path, track_b_doc: dict[str, Any], out_dir: Path) -> None:
    rows = _read_csv(scale_dir / "swift_restored_track_a/track_b_60s.csv")
    summary = track_b_doc["summary"]
    methods = [m for m in METHOD_ORDER if m in summary["methods"]]

    fig, axs = plt.subplots(2, 2, figsize=(7.08, 4.45))
    fig.subplots_adjust(left=0.095, right=0.98, bottom=0.11, top=0.82, hspace=0.44, wspace=0.33)

    # a: ECDF
    ax_cdf = axs[0, 0]
    for m in methods:
        st = METHOD_STYLE[m]
        vals = [float(r["swift_qoe_psnr"]) for r in rows if r["method"] == m]
        xs, ys = _ecdf(vals)
        ax_cdf.step(xs, ys, where="post", color=st["color"], ls=st["ls"], lw=1.1, label=st["label"])
    ax_cdf.set_xlim(23.5, 36.5)
    ax_cdf.set_ylim(0, 1.04)
    ax_cdf.set_xlabel("Swift-QoE (PSNR scale)")
    ax_cdf.set_ylabel("Empirical CDF")
    _panel_title(ax_cdf, "a", "60s VOD QoE CDF (20 FCC traces)")

    # b: Paired bootstrap ΔQoE forest plot
    ax_for = axs[0, 1]
    baselines = [m for m in methods if not m.startswith("pht_")]
    paired = summary["paired_comparisons"]
    y_pos = np.arange(len(baselines), dtype=np.float64)
    for dy, ours_key in ((0.14, "pht_hts_protected"), (-0.14, "pht_ld_protected")):
        st = METHOD_STYLE[ours_key]
        means, lo_err, hi_err, wins = [], [], [], []
        for bm in baselines:
            p = _get_paired(paired, ours_key, bm)
            assert p is not None
            mv = float(p["mean"])
            means.append(mv)
            lo_err.append(mv - float(p["ci_95"][0]))
            hi_err.append(float(p["ci_95"][1]) - mv)
            wins.append(float(p["paired_win_fraction"]) * 100.0)
        ax_for.errorbar(
            means, y_pos + dy, xerr=[lo_err, hi_err],
            fmt=st["marker"], color=st["color"], capsize=2.0, elinewidth=1.0, markersize=3.5,
        )
        for y_i, mv, hi, win in zip(y_pos + dy, means, hi_err, wins):
            ax_for.text(mv + hi + 0.12, y_i, f"+{mv:.2f} ({win:.0f}%)", va="center", ha="left", fontsize=5.8, color=st["color"])
    ax_for.axvline(0.0, color="#80858c", linestyle="--", linewidth=0.7)
    ax_for.set_yticks(y_pos)
    ax_for.set_yticklabels([METHOD_STYLE[b]["short"] for b in baselines])
    ax_for.invert_yaxis()
    ax_for.set_xlim(-0.3, 7.6)
    ax_for.set_xlabel("Paired ΔSwift-QoE (95% CI)")
    _panel_title(ax_for, "b", "Paired gain vs baselines")

    # c: Rate-PSNR Pareto
    ax_par = axs[1, 0]
    offsets_c = {
        "pht_hts_protected": (5, 2),
        "pht_ld_protected": (-26, -10),
        "B4_grad_shvc_authentic": (-12, -10),
        "B5_swift_restored_waterfill": (-26, 5),
        "B2_robust_mpc_hevc_swift5": (-40, -10),
        "B1_bola_hevc_swift5": (5, -4),
    }
    for m in methods:
        st = METHOD_STYLE[m]
        mst = summary["methods"][m]
        mbps, psnr = float(mst["sent_mbps_mean"]), float(mst["mean_psnr_db"])
        stall = float(mst["stall_mean_s"])
        ax_par.scatter(mbps, psnr, s=26, color=st["color"], marker=st["marker"], edgecolor="white", lw=0.4, zorder=st["zorder"] + 2)
        dx, dy = offsets_c[m]
        ax_par.annotate(f"{st['short']} ({stall:.2f}s)", (mbps, psnr), xytext=(dx, dy), textcoords="offset points", fontsize=5.8, color=st["color"])
    ax_par.set_xlim(2.2, 5.25)
    ax_par.set_ylim(31.4, 36.2)
    ax_par.set_xlabel("Sent rate (Mbit/s)")
    ax_par.set_ylabel("Mean PSNR (dB)")
    _panel_title(ax_par, "c", "Rate–quality–stall (60s)")

    # d: Minimalist horizontal QoE + stall comparison
    ax_d = axs[1, 1]
    y_m = np.arange(len(methods), dtype=np.float64)
    qoes = [float(summary["methods"][m]["swift_qoe_psnr_mean"]) for m in methods]
    stalls = [float(summary["methods"][m]["stall_mean_s"]) for m in methods]
    cols = [METHOD_STYLE[m]["color"] for m in methods]
    bars = ax_d.barh(y_m, qoes, height=0.58, color=cols, edgecolor="none")
    for b, q, s in zip(bars, qoes, stalls):
        ax_d.text(q + 0.25, b.get_y() + b.get_height() / 2, f"{q:.2f} ({s:.2f}s)", va="center", ha="left", fontsize=5.9, color="#222222")
    ax_d.set_yticks(y_m)
    ax_d.set_yticklabels([METHOD_STYLE[m]["short"] for m in methods])
    ax_d.invert_yaxis()
    ax_d.set_xlim(25.0, 38.5)
    ax_d.set_xlabel("Swift-QoE (stall s in parentheses)")
    _panel_title(ax_d, "d", "60s VOD QoE summary")

    _top_legend(fig, ax_cdf, ncol=3)
    _save_fig(fig, out_dir, "fig4_track_b_60s_fcc")


def plot_fig5_paired_qoe_gains(streaming: dict[str, Any], out_dir: Path) -> None:
    fig, axs = plt.subplots(1, 3, figsize=(7.08, 4.4))
    fig.subplots_adjust(left=0.145, right=0.985, bottom=0.11, top=0.87, wspace=0.62)

    def _draw_forest(ax: plt.Axes, groups_spec: list[tuple[str, dict[str, Any], list[str]]], letter: str, title: str, xlim: tuple[float, float]) -> None:
        yticks, ylabels = [], []
        y = 0.0
        for g_idx, (g_name, grp_dict, baselines) in enumerate(groups_spec):
            paired = grp_dict["paired_comparisons"]
            for b in baselines:
                for dy, ours_key in ((-0.16, "pht_hts_protected"), (0.16, "pht_ld_protected")):
                    st = METHOD_STYLE[ours_key]
                    p = _get_paired(paired, ours_key, b)
                    if p is None:
                        continue
                    mv = float(p["mean"])
                    lo, hi = float(p["ci_95"][0]), float(p["ci_95"][1])
                    ax.errorbar(
                        mv, y + dy, xerr=[[mv - lo], [hi - mv]],
                        fmt=st["marker"], color=st["color"], capsize=1.6, elinewidth=0.9, markersize=2.8,
                        label=st["label"] if (g_idx == 0 and b == baselines[0]) else None,
                    )
                    ax.text(
                        max(mv + (hi - mv), mv) + (xlim[1] - xlim[0]) * 0.02, y + dy,
                        f"{mv:+.1f}", va="center", ha="left", fontsize=5.3, color=st["color"],
                    )
                yticks.append(y)
                ylabels.append(f"{g_name}·{METHOD_STYLE[b]['short']}")
                y += 1.0
            if g_idx < len(groups_spec) - 1:
                ax.axhline(y - 0.5, color="#dce1e7", linewidth=0.55)
        ax.axvline(0.0, color="#80858c", linestyle="--", linewidth=0.7)
        ax.set_yticks(yticks)
        ax.set_yticklabels(ylabels, fontsize=6.0)
        ax.invert_yaxis()
        ax.set_xlim(*xlim)
        ax.set_xlabel("ΔSwift-QoE (95% CI)", fontsize=7.5)
        _panel_title(ax, letter, title, x_off=0.11, y=1.03)

    sd = streaming["shakendry_20trace_vod"]
    sd_bases = ["B1_bola_hevc_swift5", "B2_robust_mpc_hevc_swift5", "B4_grad_shvc_authentic", "B5_swift_restored_waterfill", "sf_opt_l12"]
    _draw_forest(axs[0], [("N1", sd["N1_broadband"], sd_bases), ("N2", sd["N2_mobile"], sd_bases), ("N3", sd["N3_stress"], sd_bases)],
                 "a", "ShakeNDry", (-4.0, 96.0))

    uvg = streaming["uvg7_strat6_vod"]
    uvg_bases = ["B1_bola_hevc_swift5", "B2_robust_mpc_hevc_swift5", "B5_swift_restored_waterfill", "sf_opt_l12"]
    _draw_forest(axs[1], [("N1", uvg["N1_strat6"], uvg_bases), ("N2", uvg["N2_strat6"], uvg_bases), ("N3", uvg["N3_strat6"], uvg_bases)],
                 "b", "UVG-7", (-4.0, 134.0))

    tb = streaming["swift_track_b_60s"]["summary"]
    tb_bases = ["B1_bola_hevc_swift5", "B2_robust_mpc_hevc_swift5", "B4_grad_shvc_authentic", "B5_swift_restored_waterfill"]
    _draw_forest(axs[2], [("60s", tb, tb_bases)],
                 "c", "Track B (60s)", (-0.4, 7.2))

    _top_legend(fig, axs[0], ncol=2)
    _save_fig(fig, out_dir, "fig5_paired_qoe_gains")


def plot_fig6_live_sla(streaming: dict[str, Any], out_dir: Path) -> None:
    sla_map = streaming["paper_live_sla"]
    uvg_live = streaming["uvg7_live_d500"]["methods"]
    slas = [150, 250, 500]

    fig, axs = plt.subplots(2, 2, figsize=(7.08, 4.55))
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.11, top=0.81, hspace=0.45, wspace=0.31)

    curves = [
        ("pht_hts_protected:deadline_mpc", "PHT-Tok-HT-S (deadline_mpc)", "#23658c", "o", "-"),
        ("pht_hts_protected:full_only", "PHT-Tok-HT-S (full_only)", "#23658c", "o", "--"),
        ("pht_ld_protected:deadline_mpc", "PHT-Tok-LD (deadline_mpc)", "#2a897e", "s", "-"),
        ("pht_ld_protected:full_only", "PHT-Tok-LD (full_only)", "#2a897e", "s", "--"),
        ("sf_opt_l12:prefix_only", "SF-AdapTok Opt (prefix_only)", "#766aa3", "D", "-"),
    ]

    ax_a, ax_b, ax_c, ax_d = axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]
    for key, lbl, col, mk, ls in curves:
        xs_valid = [s for s in slas if key in sla_map[f"d{s}"]["methods"]]
        ys_q = [float(sla_map[f"d{s}"]["methods"][key]["live_qoe_mean"]) for s in xs_valid]
        ax_a.plot(xs_valid, ys_q, marker=mk, color=col, ls=ls, lw=1.25, ms=3.8, label=lbl)
        ys_m = [float(sla_map[f"d{s}"]["methods"][key]["miss_rate_mean"]) * 100.0 for s in xs_valid]
        ax_b.plot(xs_valid, ys_m, marker=mk, color=col, ls=ls, lw=1.25, ms=3.8)

    ax_a.axhline(0.0, color="#80858c", ls=":", lw=0.7)
    ax_a.set_xticks(slas, [f"{s} ms" for s in slas])
    ax_a.set_xlim(125, 525)
    ax_a.set_ylim(-2.55, 0.32)
    ax_a.set_xlabel("Latency SLA")
    ax_a.set_ylabel("Live display QoE")
    _panel_title(ax_a, "a", "Live QoE vs SLA")

    ax_b.set_xticks(slas, [f"{s} ms" for s in slas])
    ax_b.set_xlim(125, 525)
    ax_b.set_ylim(0, 100)
    ax_b.set_xlabel("Latency SLA")
    ax_b.set_ylabel("Deadline miss rate (%)")
    _panel_title(ax_b, "b", "Miss rate vs SLA")

    x = np.arange(len(slas), dtype=np.float64)
    w = 0.16
    for idx, (key, _lbl, col, _mk, ls) in enumerate(curves):
        offs = (idx - 2.0) * w
        vals = [
            float(sla_map[f"d{s}"]["methods"][key]["wasted_bytes_ratio_mean"]) * 100.0
            if key in sla_map[f"d{s}"]["methods"] else 0.0
            for s in slas
        ]
        bars = ax_c.bar(
            x + offs, vals, width=w * 0.9,
            color=col if ls == "-" else "#d8dee4", edgecolor=col, linewidth=0.7,
            hatch=None if ls == "-" else "///",
        )
        for b, v in zip(bars, vals):
            if v >= 1.0:
                ax_c.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=5.3, color="#222222")
    ax_c.set_xticks(x, [f"{s} ms" for s in slas])
    ax_c.set_ylim(0, 18.5)
    ax_c.set_xlabel("Latency SLA")
    ax_c.set_ylabel("Wasted late bytes (%)")
    _panel_title(ax_c, "c", "Wasted bytes (progressive vs full)")

    # d: UVG 3-Video Live 500ms horizontal paired comparison (Opt vs PHT-HT-S vs A0)
    metrics_d = [
        ("PSNR (dB)", lambda r: float(r["mean_psnr_db"]), lambda r: f"{r['mean_psnr_db']:.1f}"),
        ("FPS", lambda r: float(r["fps_mean"]), lambda r: f"{r['fps_mean']:.2f}"),
        ("On-time (%)", lambda r: (1.0 - float(r["miss_rate_mean"])) * 100.0, lambda r: f"{(1.0 - float(r['miss_rate_mean'])) * 100.0:.1f}%"),
        ("1−LPIPS (×100)", lambda r: (1.0 - float(r["lpips_mean"])) * 100.0, lambda r: f"{r['lpips_mean']:.3f}"),
    ]
    ym = np.arange(len(metrics_d), dtype=np.float64)
    h = 0.25
    bar_specs = [
        ("sf_opt_l12", f"SF-AdapTok Opt ({uvg_live['sf_opt_l12']['live_qoe_mean']:+.2f})", "#766aa3"),
        ("pht_hts_protected", f"PHT-Tok-HT-S ({uvg_live['pht_hts_protected']['live_qoe_mean']:+.2f})", "#23658c"),
        ("sf_scale_7k", f"SF-AdapTok A0 ({uvg_live['sf_scale_7k']['live_qoe_mean']:+.2f})", "#c8c2dc"),
    ]
    for i_m, (mkey, mlbl, mcol) in enumerate(bar_specs):
        row = uvg_live[mkey]
        vals = [fn(row) for _, fn, _ in metrics_d]
        txts = [fmt(row) for _, _, fmt in metrics_d]
        bars = ax_d.barh(ym + (i_m - 1.0) * h, vals, height=h * 0.88, color=mcol, label=mlbl)
        for b, v, txt in zip(bars, vals, txts):
            ax_d.text(v + 1.4, b.get_y() + b.get_height() / 2, txt, va="center", ha="left", fontsize=5.4, color="#222222")
    ax_d.set_yticks(ym, [m[0] for m in metrics_d])
    ax_d.invert_yaxis()
    ax_d.set_xlim(0, 114)
    ax_d.set_xlabel("Metric value (LPIPS labeled raw)")
    ax_d.legend(loc="upper right", fontsize=5.6)
    _panel_title(ax_d, "d", "UVG Live 500 ms (A0 → Opt vs PHT)")

    _top_legend(fig, ax_a, ncol=3)
    _save_fig(fig, out_dir, "fig6_live_sla_streaming")


def plot_fig7_static_rd_decode(static_csv: Path, out_dir: Path, *, opt_prior_path: Path | None = None) -> None:
    rows = _read_csv(static_csv)
    units_per_pcu = {"pht_hts_protected": 8, "pht_ld_protected": 1, "sf_scale_7k": 4}
    codecs = ["pht_hts_protected", "pht_ld_protected", "sf_scale_7k"]

    fig, axs = plt.subplots(2, 2, figsize=(7.08, 4.45))
    fig.subplots_adjust(left=0.095, right=0.98, bottom=0.11, top=0.86, hspace=0.42, wspace=0.28)

    def _plot_rd(ax: plt.Axes, cohort: str, y_key: str, *, ylabel: str, letter: str, subtitle: str, add_legend: bool = False) -> None:
        for tag in codecs:
            st = METHOD_STYLE["sf_opt_l12"] if tag == "sf_scale_7k" else METHOD_STYLE[tag]
            sub = [r for r in rows if r["tag"] == tag and r["cohort"] == cohort]
            qps = sorted({int(r["qp"]) for r in sub})
            if len(qps) > 1:
                for qp in qps:
                    pts = sorted([r for r in sub if int(r["qp"]) == qp], key=lambda r: int(r["stage"]))
                    ax.plot([r["mbps"] for r in pts], [r[y_key] for r in pts], color=st["color"], alpha=0.28, lw=0.8)
                full_pts = sorted([r for r in sub if int(r["stage"]) == max(int(p["stage"]) for p in sub)], key=lambda r: float(r["mbps"]))
                ax.plot(
                    [r["mbps"] for r in full_pts], [r[y_key] for r in full_pts],
                    color=st["color"], marker=st["marker"], lw=1.25, ms=3.8,
                    label=f"{st['label']} (QP16–63)" if add_legend else None, zorder=st["zorder"],
                )
            else:
                pts = sorted(sub, key=lambda r: int(r["stage"]))
                ax.plot(
                    [r["mbps"] for r in pts], [r[y_key] for r in pts],
                    color=st["color"], marker=st["marker"], lw=1.25, ms=3.8,
                    label=f"{st['label']} (S1–7)" if add_legend else None, zorder=st["zorder"],
                )
        ax.set_xscale("log")
        ax.set_xlabel("Application rate (Mbit/s)")
        ax.set_ylabel(ylabel)
        _panel_title(ax, letter, subtitle)

    _plot_rd(axs[0, 0], "uvg7", "mean_frame_psnr", ylabel="Mean PSNR (dB)", letter="a", subtitle="UVG-7 static RD", add_legend=True)
    _plot_rd(axs[0, 1], "uvg7", "lpips", ylabel="LPIPS-Alex", letter="b", subtitle="UVG-7 perceptual RD")
    _plot_rd(axs[1, 0], "val3", "mean_frame_psnr", ylabel="Mean PSNR (dB)", letter="c", subtitle="Val-3 high-motion RD")

    ax_d = axs[1, 1]
    sf_rates: list[float] = []
    for tag in codecs:
        st = METHOD_STYLE[tag]
        fpu = units_per_pcu[tag]
        sub = [r for r in rows if r["tag"] == tag and r["cohort"] == "uvg7"]
        qps = sorted({int(r["qp"]) for r in sub})
        if len(qps) > 1:
            pts = sorted([r for r in sub if int(r["stage"]) == max(int(p["stage"]) for p in sub)], key=lambda r: float(r["mbps"]))
            ax_d.scatter([r["mbps"] for r in sub], [r["decode_ms"] / fpu for r in sub], color=st["color"], alpha=0.22, s=6)
            ax_d.plot([r["mbps"] for r in pts], [r["decode_ms"] / fpu for r in pts], color=st["color"], marker=st["marker"], lw=1.25, ms=3.8, zorder=st["zorder"])
        else:
            pts = sorted(sub, key=lambda r: int(r["stage"]))
            sf_rates = [float(r["mbps"]) for r in pts]
            ax_d.plot([r["mbps"] for r in pts], [r["decode_ms"] / fpu for r in pts], color="#b4accf", marker="D", ls="--", lw=1.05, ms=3.2, zorder=3)
    if opt_prior_path is not None and opt_prior_path.is_file() and sf_rates:
        prior_doc = json.loads(opt_prior_path.read_bytes())
        inter_rows = sorted([r for r in prior_doc["rows"] if not r["intra"]], key=lambda r: int(r["stage"]))
        if len(inter_rows) == len(sf_rates):
            opt_ms_f = [float(r["decode_ms"]) / 4.0 for r in inter_rows]
            ax_d.plot(sf_rates, opt_ms_f, color="#766aa3", marker="D", ls="-", lw=1.35, ms=3.8, zorder=5)
            ax_d.text(0.22, 9.4, f"SF-AdapTok Opt: {min(opt_ms_f):.1f}–{max(opt_ms_f):.1f} ms/f", color="#766aa3", fontsize=6.2, fontweight="bold")
    ax_d.axhline(33.33, color="#80858c", ls="--", lw=0.8)
    ax_d.text(0.11, 35.8, "30 FPS (33.3 ms/f)", color="#666971", fontsize=6.1)
    ax_d.text(0.22, 50.0, "SF A0 (eager): 27.7–40.8 ms/f", color="#8c83ad", fontsize=5.8)
    ax_d.text(0.7, 5.2, "PHT-LD: 2.6–4.7 ms/f", color="#2a897e", fontsize=6.2)
    ax_d.text(0.7, 1.35, "PHT-HT-S: 2.2–3.1 ms/f", color="#23658c", fontsize=6.2)
    ax_d.set_xscale("log")
    ax_d.set_yscale("log")
    ax_d.set_ylim(1.0, 72.0)
    ax_d.set_xlabel("Application rate (Mbit/s)")
    ax_d.set_ylabel("Decode latency (ms/frame)")
    _panel_title(ax_d, "d", "Per-frame decode latency")

    _top_legend(fig, axs[0, 0], ncol=3)
    _save_fig(fig, out_dir, "fig7_static_rd_decode")


def plot_fig8_sf_adaptok_before_after(scale_dir: Path, streaming: dict[str, Any], out_dir: Path) -> None:
    """Dedicated paired before/after (A0 -> Opt 12-tier) & perceptual leadership summary."""
    stream_dir = scale_dir / "streaming"
    fig, axs = plt.subplots(2, 2, figsize=(7.08, 4.65))
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.11, top=0.86, hspace=0.46, wspace=0.31)
    ax_a, ax_b, ax_c, ax_d = axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]

    # a: Paired ΔSwift-QoE (PSNR) with 95% CI across all 6 VOD regimes
    vod_regimes = [
        ("SD·N1", streaming["shakendry_20trace_vod"]["N1_broadband"]),
        ("SD·N2", streaming["shakendry_20trace_vod"]["N2_mobile"]),
        ("SD·N3", streaming["shakendry_20trace_vod"]["N3_stress"]),
        ("UVG·N1", streaming["uvg7_strat6_vod"]["N1_strat6"]),
        ("UVG·N2", streaming["uvg7_strat6_vod"]["N2_strat6"]),
        ("UVG·N3", streaming["uvg7_strat6_vod"]["N3_strat6"]),
    ]
    x = np.arange(len(vod_regimes), dtype=np.float64)
    w = 0.34
    a0_reb = [float(g["methods"]["sf_scale_7k"]["rebuffer_ratio_mean"]) * 100.0 for _, g in vod_regimes]
    opt_reb = [float(g["methods"]["sf_opt_l12"]["rebuffer_ratio_mean"]) * 100.0 for _, g in vod_regimes]
    d_qoe = [
        float(g["methods"]["sf_opt_l12"]["swift_qoe_psnr_mean"]) - float(g["methods"]["sf_scale_7k"]["swift_qoe_psnr_mean"])
        for _, g in vod_regimes
    ]
    bars_q = ax_a.bar(x, d_qoe, width=0.52, color="#766aa3", edgecolor="none")
    for b, dq, r0, r1 in zip(bars_q, d_qoe, a0_reb, opt_reb):
        ax_a.text(b.get_x() + b.get_width() / 2, dq + 0.08, f"+{dq:.2f}\n({r0:.1f}→{r1:.1f}%)",
                  ha="center", va="bottom", fontsize=5.3, color="#222222")
    ax_a.axhline(0.0, color="#80858c", ls="--", lw=0.7)
    ax_a.set_xticks(x, [lbl for lbl, _ in vod_regimes])
    ax_a.set_ylim(0, 2.85)
    ax_a.set_ylabel("ΔSwift-QoE (Opt − A0)")
    ax_a.set_xlabel("VOD regime (rebuffer % in parentheses)")
    _panel_title(ax_a, "a", "Paired VOD QoE & rebuffer gains")

    # b: Perceptual QoE leadership across UVG-7 N1/N2/N3 (all codecs)
    perc_methods = [
        ("sf_opt_l12", "SF-AdapTok Opt", "#766aa3", "D", "-"),
        ("sf_scale_7k", "SF-AdapTok A0", "#b4accf", "D", "--"),
        ("pht_hts_protected", "PHT-Tok-HT-S", "#23658c", "o", "-"),
        ("pht_ld_protected", "PHT-Tok-LD", "#2a897e", "s", "-"),
        ("B2_robust_mpc_hevc_swift5", "HEVC MPC (B2)", "#53786f", "P", ":"),
        ("B5_swift_restored_waterfill", "Swift (B5)", "#ac5960", "v", "--"),
    ]
    uvg = streaming["uvg7_strat6_vod"]
    xu = np.arange(3, dtype=np.float64)
    for mkey, mlbl, col, mk, ls in perc_methods:
        ys = [float(uvg[p]["methods"][mkey]["swift_qoe_perceptual_mean"]) for p, _ in PANEL_UVG7]
        ax_b.plot(xu, ys, color=col, marker=mk, ls=ls, lw=1.25, ms=3.8, label=mlbl)
    ax_b.axhline(0.0, color="#80858c", ls=":", lw=0.7)
    ax_b.set_xticks(xu, ["N1\nStrat-6", "N2\nStrat-6", "N3\nStrat-6"])
    ax_b.set_xlim(-0.22, 2.22)
    ax_b.set_ylim(-1.35, 1.02)
    ax_b.set_ylabel("Perceptual Swift-QoE")
    ax_b.set_xlabel("UVG-7 network regime")
    ax_b.legend(loc="lower left", fontsize=5.4, ncol=2, handlelength=1.4, columnspacing=0.8)
    _panel_title(ax_b, "b", "UVG-7 perceptual QoE comparison")

    # c: GPU busy queue reduction (A0 vs Opt 12-tier) across all 6 VOD regimes
    def _mean_gpu_q(panel_dir_name: str) -> float:
        sjs = sorted((stream_dir / panel_dir_name / "runs").rglob("summary.json"))
        vals = [
            float(json.loads(p.read_text())["stats"].get(
                "gpu_busy_queue_ms_mean",
                json.loads(p.read_text())["stats"].get("gpu_decode_queue_ms_mean", 0.0),
            ))
            for p in sjs
        ]
        return float(np.mean(vals)) if vals else 0.0

    q_pairs = [
        ("SD·N1", "shakendry_sf_scale_7k_v3_N1_broadband", "shakendry_sf_opt_l12_v3_N1_broadband"),
        ("SD·N2", "shakendry_sf_scale_7k_v3_N2_mobile", "shakendry_sf_opt_l12_v3_N2_mobile"),
        ("SD·N3", "shakendry_sf_scale_7k_v3_N3_stress", "shakendry_sf_opt_l12_v3_N3_stress"),
        ("UVG·N1", "uvg7_sf_scale_7k_v3_N1_strat6", "uvg7_sf_opt_l12_v3_N1_strat6"),
        ("UVG·N2", "uvg7_sf_scale_7k_v3_N2_strat6", "uvg7_sf_opt_l12_v3_N2_strat6"),
        ("UVG·N3", "uvg7_sf_scale_7k_v3_N3_strat6", "uvg7_sf_opt_l12_v3_N3_strat6"),
    ]
    qa0 = [_mean_gpu_q(a) for _, a, _ in q_pairs]
    qopt = [_mean_gpu_q(b) for _, _, b in q_pairs]
    b1 = ax_c.bar(x - w / 2, qa0, width=w * 0.9, color="#c8c2dc", label="SF-AdapTok A0")
    b2 = ax_c.bar(x + w / 2, qopt, width=w * 0.9, color="#766aa3", label="SF-AdapTok Opt (R/u=1.00)")
    for b, v in zip(b2, qopt):
        ax_c.text(b.get_x() + b.get_width() / 2, v * 1.18, f"{v:.0f}", ha="center", va="bottom", fontsize=5.3, color="#766aa3", fontweight="bold")
    ax_c.axhline(100.0, color="#ac5960", ls="--", lw=0.8, label="100 ms target")
    ax_c.set_yscale("log")
    ax_c.set_ylim(5.0, 14000.0)
    ax_c.set_xticks(x, [lbl for lbl, _, _ in q_pairs])
    ax_c.set_ylabel("GPU busy queue (ms)")
    ax_c.set_xlabel("VOD regime")
    ax_c.legend(loc="upper right", fontsize=5.3, ncol=2, handlelength=1.4, columnspacing=0.8)
    _panel_title(ax_c, "c", "GPU decode queue elimination")

    # d: Live 500 ms evolution (A0 -> Opt 7t -> Opt 12t vs PHT-HT-S)
    uvg_live = streaming["uvg7_live_d500"]["methods"]
    live_items = [
        ("SF A0\n(7t)", "sf_scale_7k", "#c8c2dc"),
        ("SF Opt\n(7t)", "sf_opt_l7", "#968bbf"),
        ("SF Opt\n(12t)", "sf_opt_l12", "#766aa3"),
        ("PHT-HT-S\n(MPC)", "pht_hts_protected", "#23658c"),
    ]
    xl = np.arange(len(live_items), dtype=np.float64)
    fps_v = [float(uvg_live[k]["fps_mean"]) for _, k, _ in live_items]
    qoe_v = [float(uvg_live[k]["live_qoe_mean"]) for _, k, _ in live_items]
    lpips_v = [float(uvg_live[k]["lpips_mean"]) for _, k, _ in live_items]
    bars_l = ax_d.bar(xl, fps_v, width=0.52, color=[c for _, _, c in live_items])
    for b, f, q, lp in zip(bars_l, fps_v, qoe_v, lpips_v):
        ax_d.text(b.get_x() + b.get_width() / 2, f + 0.9,
                  f"{f:.2f} FPS\nQoE {q:+.2f}\nLPIPS {lp:.3f}",
                  ha="center", va="bottom", fontsize=5.2, color="#222222")
    ax_d.axhline(27.0, color="#2a897e", ls="--", lw=0.8)
    ax_d.text(-0.42, 28.0, "27 FPS\ntarget", color="#2a897e", fontsize=5.6, va="bottom", ha="left")
    ax_d.set_xticks(xl, [lbl for lbl, _, _ in live_items])
    ax_d.set_ylim(0, 38.5)
    ax_d.set_ylabel("Live playback FPS (500 ms SLA)")
    ax_d.set_xlabel("Live 500 ms (3 UVG × 4 probes)")
    _panel_title(ax_d, "d", "Live 500 ms breakthrough")

    _save_fig(fig, out_dir, "fig8_sf_adaptok_before_after")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale-dir", type=Path, default=ROOT / "artifacts/scale_eval")
    parser.add_argument("--paper-v2", type=Path, default=ROOT / "artifacts/paper_v2")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/scale_eval/figures")
    args = parser.parse_args()

    streaming = json.loads((args.scale_dir / "streaming_summary.json").read_bytes())
    track_b_doc = json.loads((args.scale_dir / "swift_track_b_summary.json").read_bytes())
    sd_rows = _load_shakendry_rows(args.scale_dir / "streaming", args.paper_v2)
    uvg_rows = _load_uvg7_rows(
        args.scale_dir / "streaming", args.paper_v2,
        args.scale_dir / "panel_scale/panel_manifest.json",
    )

    plot_fig1_shakendry_vod_overview(streaming, args.output)
    plot_fig2_shakendry_cdf_pareto(sd_rows, streaming, args.output)
    plot_fig3_uvg7_generalization(uvg_rows, streaming, args.output)
    plot_fig4_track_b_60s(args.scale_dir / "streaming", track_b_doc, args.output)
    plot_fig5_paired_qoe_gains(streaming, args.output)
    plot_fig6_live_sla(streaming, args.output)
    plot_fig7_static_rd_decode(
        args.scale_dir / "static_summary.csv",
        args.output,
        opt_prior_path=args.scale_dir / "streaming/cal_sf_opt_l7/stage-prior.json",
    )
    plot_fig8_sf_adaptok_before_after(args.scale_dir, streaming, args.output)


if __name__ == "__main__":
    main()
