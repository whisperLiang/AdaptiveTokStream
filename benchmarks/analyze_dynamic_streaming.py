"""Statistical analysis, paired crossed bootstrap CIs (Holm-adjusted), and target scorecard."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from adaptivetokstream.media import write_json
from adaptivetokstream.profiling import write_csv
from benchmarks.portable_statistics import crossed_bootstrap

ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = ROOT / "artifacts/dynamic_streaming_eval"
L1_DIR = EVAL_ROOT / "level1_streaming"
L2_DIR = EVAL_ROOT / "level2_kernel_tcp"
OUT_DIR = EVAL_ROOT / "analysis"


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
                    nr[k] = float(v) if ("." in v or "e" in v.lower() and not v.endswith("lecture")) else int(v)
                except ValueError:
                    nr[k] = v
        out.append(nr)
    return out


def _read_json(path: Path) -> Any:
    if not path.is_file():
        return None
    return json.loads(path.read_bytes())


def _safe_mean(vals: list[float]) -> float:
    return float(np.mean(vals)) if vals else 0.0


def _summary_stats(rows: list[dict[str, Any]], group_key: str = "method") -> dict[str, dict[str, Any]]:
    by_g: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_g[str(r[group_key])].append(r)

    metrics = [
        "mean_vmaf", "worst10_vmaf", "mean_psnr_db", "ms_ssim", "lpips",
        "playback_fps", "deadline_miss_rate", "stall_ratio", "freeze_ratio",
        "latency_p50_ms", "latency_p95_ms", "latency_p99_ms",
        "forward_application_bytes", "used_for_playback_bytes", "wasted_bytes",
        "eta_useful", "qoe_aux",
    ]
    out: dict[str, dict[str, Any]] = {}
    for g, grp in sorted(by_g.items()):
        entry: dict[str, Any] = {"n": len(grp)}
        for m in metrics:
            vals = [float(x[m]) for x in grp if x.get(m) is not None and np.isfinite(float(x[m]))]
            if not vals:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            entry[m] = {
                "mean": round(float(arr.mean()), 4),
                "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
                "p5": round(float(np.percentile(arr, 5)), 4),
                "p50": round(float(np.percentile(arr, 50)), 4),
                "p95": round(float(np.percentile(arr, 95)), 4),
            }
        # Optional Level 2 byte ledger fields
        for m in ("b_ip_video_bytes", "b_rtx_bytes", "b_l24_header_bytes", "eta_useful_total", "competing_iperf3_bytes"):
            vals = [float(x[m]) for x in grp if x.get(m) is not None and np.isfinite(float(x[m]))]
            if vals:
                entry[m] = {"mean": round(float(np.mean(vals)), 4)}
        out[g] = entry
    return out


def _bootstrap_pval(grid: np.ndarray, *, samples: int = 10000, seed: int = 272026) -> float:
    """Two-sided crossed bootstrap / sign-flip style p-value using centered crossed resampling."""
    v, t = grid.shape
    if v < 2 or t < 2:
        return 1.0
    obs = float(grid.mean())
    if obs == 0.0:
        return 1.0
    rng = np.random.default_rng(seed)
    centered = grid - obs
    vc = rng.multinomial(v, np.full(v, 1.0 / v), size=samples) / v
    tc = rng.multinomial(t, np.full(t, 1.0 / t), size=samples) / t
    null_means = ((vc @ centered) * tc).sum(axis=1)
    p = float(np.mean(np.abs(null_means) >= abs(obs)))
    return max(1.0 / samples, p)


def _holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        cand = min(1.0, (m - rank) * pvals[idx])
        running = max(running, cand)
        adj[idx] = round(running, 6)
    return adj


def _paired_panel_bootstrap(
    rows: list[dict[str, Any]],
    comparisons: list[tuple[str, str]],
    *,
    videos: list[str] | None = None,
    traces: list[str] | None = None,
) -> dict[str, Any]:
    """Compute exact 10,000-replicate crossed bootstrap CIs across complete (video x trace) panels."""
    idx: dict[tuple[str, str, str], dict[str, Any]] = {}
    all_v: set[str] = set()
    all_t: set[str] = set()
    for r in rows:
        vn = str(r["video"])
        tn = str(r["trace"])
        mn = str(r["method"])
        idx[(mn, vn, tn)] = r
        all_v.add(vn)
        all_t.add(tn)

    v_list = videos if videos is not None else sorted(all_v)
    t_list = traces if traces is not None else sorted(all_t)

    metric_specs = [
        ("mean_vmaf", 0.5, True),
        ("worst10_vmaf", 0.5, True),
        ("latency_p99_ms", 5.0, False),
        ("deadline_miss_rate", 0.005, False),
        ("eta_useful", 0.01, True),
        ("qoe_aux", 0.005, True),
        ("used_for_playback_bytes", 1000.0, True),
    ]

    results: dict[str, Any] = {"videos": len(v_list), "traces": len(t_list), "pairs": len(v_list) * len(t_list), "comparisons": {}}
    raw_pvals_vmaf: list[tuple[str, float]] = []

    for cand, ref in comparisons:
        comp_key = f"{cand}_vs_{ref}"
        # Restrict to complete rectangular panel present for both cand and ref if subsetting auto
        v_use = [v for v in v_list if all((cand, v, t) in idx and (ref, v, t) in idx for t in t_list)]
        t_use = t_list
        if len(v_use) < 2:
            # Try intersecting traces first instead
            t_use = [t for t in t_list if all((cand, v, t) in idx and (ref, v, t) in idx for v in v_list)]
            v_use = v_list
        if len(v_use) < 2 or len(t_use) < 2:
            continue

        comp_res: dict[str, Any] = {"videos": len(v_use), "traces": len(t_use), "pairs": len(v_use) * len(t_use)}
        for m, tie_tol, higher_better in metric_specs:
            grid = np.zeros((len(v_use), len(t_use)), dtype=np.float64)
            rel_pct_num = 0.0
            rel_pct_den = 0.0
            valid = True
            for vi, vn in enumerate(v_use):
                for ti, tn in enumerate(t_use):
                    vc = idx[(cand, vn, tn)].get(m)
                    vr = idx[(ref, vn, tn)].get(m)
                    if vc is None or vr is None:
                        valid = False
                        break
                    grid[vi, ti] = float(vc) - float(vr)
                    rel_pct_num += float(vc) - float(vr)
                    rel_pct_den += float(vr)
                if not valid:
                    break
            if not valid:
                continue

            if len(v_use) >= 2 and len(t_use) >= 2:
                cb = crossed_bootstrap(grid[:, :, None], samples=10000, seed=272026)
                pval = _bootstrap_pval(grid)
                if m == "mean_vmaf":
                    raw_pvals_vmaf.append((comp_key, pval))
            else:
                cb = {
                    "mean": float(grid.mean()),
                    "median": float(np.median(grid)),
                    "ci_95": [float(grid.mean()), float(grid.mean())],
                }
                pval = 1.0

            signed = grid if higher_better else -grid
            win_frac = float(np.mean(signed > tie_tol))
            tie_frac = float(np.mean(np.abs(signed) <= tie_tol))
            loss_frac = float(np.mean(signed < -tie_tol))
            comp_res[m] = {
                "delta_mean": round(float(cb["mean"]), 4),
                "delta_median": round(float(cb["median"]), 4),
                "rel_pct": round(100.0 * rel_pct_num / max(1e-9, abs(rel_pct_den)), 2),
                "ci_95": [round(float(x), 4) for x in cb["ci_95"]],
                "ci_excludes_zero": bool(cb["ci_95"][0] > 0 or cb["ci_95"][1] < 0),
                "win_frac": round(win_frac, 4),
                "tie_frac": round(tie_frac, 4),
                "loss_frac": round(loss_frac, 4),
                "p_raw": round(pval, 6),
            }
        results["comparisons"][comp_key] = comp_res

    adj = _holm_adjust([p for _, p in raw_pvals_vmaf])
    for (ck, _), pa in zip(raw_pvals_vmaf, adj, strict=True):
        if "mean_vmaf" in results["comparisons"].get(ck, {}):
            results["comparisons"][ck]["mean_vmaf"]["p_holm"] = pa
    return results


def _analyze_e3_cliff(e3_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Extract overshoot bytes, peak queue, RTA/RTH, and pre/post-cliff VMAF on step_profile_diagnostic."""
    out: dict[str, Any] = {}
    for vn in sorted({str(r["video"]) for r in e3_rows}):
        sub = [r for r in e3_rows if str(r["video"]) == vn and "step_profile" in str(r["trace"])]
        if not sub:
            continue
        v_res: dict[str, Any] = {}
        for r in sub:
            m = str(r.get("method") or r.get("policy"))
            vmafs = r.get("vmaf_per_frame") or []
            delays = r.get("delay_per_frame_ms") or []
            missed = r.get("missed_per_frame") or []
            stages = r.get("stage_per_frame") or []
            ts_list = r.get("time_series") or []
            evs = r.get("sender_events") or []

            # Pre-cliff t in [1.0, 5.0) => frames 30..149; Post-cliff t in [5.0, 10.0) => frames 150..299
            pre_vmaf = float(np.mean(vmafs[30:150])) if len(vmafs) >= 150 else None
            post_vmaf = float(np.mean(vmafs[150:])) if len(vmafs) > 150 else None
            cliff_p99 = float(np.percentile(delays[150:], 99)) if len(delays) > 150 else float(r.get("latency_p99_ms", 0.0))

            # Overshoot & RTA/RTH from frame VMAFs in cliff [5.0s..10.0s]:
            # RTH = time until 3 consecutive frames achieve VMAF >= 45 and not missed;
            # RTA = time until recovered to stable within 10% below max post-cliff VMAF
            rth_s: float | None = None
            if len(vmafs) > 150:
                run = 0
                for fi in range(153, len(vmafs)):
                    is_miss = missed[fi] if fi < len(missed) else False
                    if float(vmafs[fi]) >= 45.0 and not is_miss:
                        run += 1
                        if run >= 3:
                            rth_s = round((fi - 150) / 30.0, 3)
                            break
                    else:
                        run = 0

            # Overshoot bytes sent over 0.45 Mbps bottleneck during [5.0s, 10.0s]
            overshoot_bytes = 0.0
            if evs:
                sent_post = sum(max(0, int(e["end"]) - int(e["offset"])) for e in evs if e.get("kind") == "PACKET_ENQUEUED" and 5.0 <= float(e["time"]) <= 10.0)
                cap_post = 0.45e6 / 8.0 * 5.0
                overshoot_bytes = float(max(0.0, sent_post - cap_post))
            elif ts_list:
                overshoot_bytes = float(max((float(x.get("overshoot_bytes", 0.0)) for x in ts_list if float(x["t"]) >= 5.0), default=0.0))

            # Prefix stage breakdown during cliff
            cliff_stages = stages[150:] if len(stages) > 150 else []
            prefix_util_pct = round(100.0 * sum(1 for s in cliff_stages if 0 < int(s) < 8) / max(1, len(cliff_stages)), 2) if cliff_stages else 0.0

            v_res[m] = {
                "overall_vmaf": r.get("mean_vmaf"),
                "pre_cliff_vmaf_1_5s": round(pre_vmaf, 3) if pre_vmaf is not None else None,
                "post_cliff_vmaf_5_10s": round(post_vmaf, 3) if post_vmaf is not None else None,
                "post_cliff_p99_ms": round(cliff_p99, 2),
                "overshoot_bytes": int(overshoot_bytes),
                "rth_vmaf45_s": rth_s,
                "post_cliff_prefix_trunc_pct": prefix_util_pct,
                "eta_useful": r.get("eta_useful"),
            }
        out[vn] = v_res
    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cohorts = _read_json(EVAL_ROOT / "manifests/video_cohorts.json") or {}
    traces = _read_json(EVAL_ROOT / "manifests/trace_manifest.json") or {}
    phase0 = _read_json(EVAL_ROOT / "phase0_gates.json") or {}
    e1_summary = _read_json(EVAL_ROOT / "e1_codec/e1_summary.json") or {}

    strat16_names = [t["name"] for t in traces.get("stratified_test_traces_16", [])]
    strat8_names = strat16_names[:8]
    all12_vids = [v["name"] for v in cohorts.get("streaming_test", [])]
    anchors4 = ["ReadySteadyGo", "mae_lecture", "soapbox", "dance-twirl"]
    vids_500 = ["ReadySteadyGo", "ShakeNDry", "mae_lecture", "soapbox"]

    # 1. E2 400ms Main
    e2_rows = _read_csv(L1_DIR / "e2_400_pht.csv") + _read_csv(L1_DIR / "e2_400_trad.csv")
    e2_panel_a = [r for r in e2_rows if str(r["trace"]) in strat8_names and str(r["video"]) in all12_vids]
    e2_panel_b = [r for r in e2_rows if str(r["video"]) in anchors4 and str(r["trace"]) in strat16_names]

    main_comps = [
        ("ATS_PHT_LD", "PHT_LD_Full_Only"),
        ("ATS_PHT_LD", "PHT_LD_Atomic_Stage"),
        ("ATS_PHT_LD", "Native_DCVC_LD"),
        ("ATS_PHT_LD", "H264_MAE_Style"),
        ("ATS_PHT_LD", "H265_LL_Dynamic"),
    ]
    e2_analysis = {
        "panel_a_content_12x8_summary": _summary_stats(e2_panel_a),
        "panel_a_content_12x8_bootstrap": _paired_panel_bootstrap(e2_panel_a, main_comps, videos=all12_vids, traces=strat8_names),
        "panel_b_network_4x16_summary": _summary_stats(e2_panel_b),
        "panel_b_network_4x16_bootstrap": _paired_panel_bootstrap(e2_panel_b, main_comps, videos=anchors4, traces=strat16_names),
        "per_scenario_N1_to_N8": {},
    }
    for scen in sorted({str(r["scenario"]) for r in e2_panel_b}):
        srows = [r for r in e2_panel_b if str(r["scenario"]) == scen]
        straces = sorted({str(r["trace"]) for r in srows})
        e2_analysis["per_scenario_N1_to_N8"][scen] = {
            "summary": _summary_stats(srows),
            "bootstrap": _paired_panel_bootstrap(srows, main_comps, videos=anchors4, traces=straces),
        }

    # 2. E2 500ms HT-S & Pareto
    e2_500 = _read_csv(L1_DIR / "e2_500_hts.csv") + _read_csv(L1_DIR / "e2_500_trad.csv")
    e2_500_comps = [
        ("ATS_PHT_HTS", "PHT_HTS_Full_Only"),
        ("ATS_PHT_HTS", "Native_DCVC_HTS"),
        ("ATS_PHT_HTS", "ATS_PHT_LD"),
        ("ATS_PHT_HTS", "H264_MAE_Style"),
        ("ATS_PHT_HTS", "H265_LL_Dynamic"),
    ]
    e2_500_analysis = {
        "summary": _summary_stats(e2_500),
        "bootstrap": _paired_panel_bootstrap(e2_500, e2_500_comps, videos=vids_500, traces=strat8_names),
    }

    e2_pareto = _read_csv(L1_DIR / "e2_pareto_ld.csv") + _read_csv(L1_DIR / "e2_pareto_hts.csv") + _read_csv(L1_DIR / "e2_pareto_trad.csv")
    pareto_by_delay: dict[str, Any] = {}
    for dms in sorted({int(r["delay_ms"]) for r in e2_pareto if r.get("delay_ms") is not None}):
        pareto_by_delay[str(dms)] = _summary_stats([r for r in e2_pareto if int(r["delay_ms"]) == dms])

    # 3. E3 Adaptation + Group C
    e3_rows = (_read_json(L1_DIR / "e3_adaptation_pht.json") or []) + (_read_json(L1_DIR / "e3_adaptation_trad.json") or [])
    e3_cliff_analysis = _analyze_e3_cliff(e3_rows)

    e3_group_c = _read_csv(L1_DIR / "e3_group_c_pht.csv") + _read_csv(L1_DIR / "e3_group_c_trad.csv")
    group_c_by_rho: dict[str, Any] = {}
    for rho_v in sorted({float(r["rho"]) for r in e3_group_c if r.get("rho") is not None}):
        group_c_by_rho[f"{rho_v:.2f}"] = _summary_stats([r for r in e3_group_c if abs(float(r["rho"]) - rho_v) < 1e-6])

    # 4. E4 Kernel TCP + Stress + Long120
    e4_a = _read_csv(L2_DIR / "e4_group_a.csv")
    e4_b = _read_csv(L2_DIR / "e4_group_b.csv")
    e3_2 = _read_csv(L2_DIR / "e3_2_stress.csv")
    e4_long = _read_json(L2_DIR / "e4_3_long120_summary.json") or {}
    e4_analysis = {
        "group_a_summary": _summary_stats(e4_a),
        "group_a_bootstrap": _paired_panel_bootstrap(e4_a, main_comps[:1] + main_comps[2:]),
        "group_b_summary": _summary_stats(e4_b),
        "group_b_bootstrap": _paired_panel_bootstrap(e4_b, main_comps[:1] + main_comps[2:]),
        "stress_by_case": {},
        "long120_stability": {k: v for k, v in e4_long.items() if not k.endswith("_per_frame") and k != "sender_events"},
    }
    for cname in sorted({str(r["stress_case"]) for r in e3_2 if r.get("stress_case")}):
        e4_analysis["stress_by_case"][cname] = _summary_stats([r for r in e3_2 if str(r["stress_case"]) == cname])

    # 5. E5 Ablation, Prefixes, & Bias
    e5_ab = _read_csv(L1_DIR / "e5_ablation.csv")
    ab_comps = [
        ("A1_Native_DynQP_NoDL", "A0_Native_FixedQP"),
        ("A2_Native_DynQP_DL", "A1_Native_DynQP_NoDL"),
        ("A3_PHT_Full_Only", "A2_Native_DynQP_DL"),
        ("A6_ATS_Full", "A3_PHT_Full_Only"),
        ("A6_Paired_LockedQP", "A3_PHT_Full_Only"),
        ("A4_PHT_FixedQP_Prog", "A4b_PHT_FixedQP_FullOnly"),
        ("A6_ATS_Full", "A4_PHT_FixedQP_Prog"),
        ("A6_ATS_Full", "A5_PHT_NoDeadline_Prog"),
        ("A6_ATS_Full", "A2_Native_DynQP_DL"),
    ]
    e5_analysis = {
        "ablation_summary": _summary_stats(e5_ab),
        "ablation_bootstrap": _paired_panel_bootstrap(e5_ab, ab_comps, videos=vids_500, traces=strat8_names),
        "prefix_granularity": _summary_stats(_read_csv(L1_DIR / "e5_prefixes.csv"), group_key="prefix_count"),
        "bandwidth_bias": _summary_stats(_read_csv(L1_DIR / "e5_bias.csv")),
    }

    # 6. Extended Near-Live 1500ms & VOD + External VOD Reference
    ext_sf = _read_csv(L1_DIR / "ext_sf_streaming.csv")
    ext_nl_hts = _read_csv(L1_DIR / "ext_near_live_hts.csv")
    ext_adaptok = _read_csv(L1_DIR / "ext_adaptok_streaming.csv")
    ext_vod_rows = [r for r in ext_sf if "_VOD" in str(r["method"])]
    ext_nl_rows = [r for r in ext_sf if "_1500" in str(r["method"])] + ext_nl_hts + ext_adaptok

    ext_ref_vod: dict[str, Any] = {}
    scale_csv = ROOT / "artifacts/scale_eval/streaming_summary.csv"
    if scale_csv.is_file():
        with scale_csv.open(newline="") as f:
            for row in csv.DictReader(f):
                if row.get("method", "").startswith("B") or "restored" in row.get("method", ""):
                    ext_ref_vod.setdefault(row["suite"], {})[row["method"]] = row

    ext_analysis = {
        "vod_summary": _summary_stats(ext_vod_rows),
        "vod_bootstrap": _paired_panel_bootstrap(ext_vod_rows, [("ATS_SF_Adaptive_VOD", "SF_Full_Only_VOD"), ("ATS_SF_Adaptive_VOD", "SF_Atomic_Stage_VOD")]),
        "near_live_1500_summary": _summary_stats(ext_nl_rows),
        "near_live_1500_bootstrap": _paired_panel_bootstrap(
            ext_nl_rows,
            [("ATS_SF_Adaptive_1500", "SF_Full_Only_1500"), ("ATS_SF_Adaptive_1500", "SF_Uniform_1500"), ("ATS_PHT_HTS", "OrigAdapTok_S128")],
        ),
        "sf_500ms_compute_check": [r for r in ext_sf if "500ms_check" in str(r["method"])],
        "reference_vod_baselines_scale_eval": ext_ref_vod,
    }

    # 7. Section 11 Internal Research Target Scorecard
    bd_all = e1_summary.get("bd_rate_summary", {}).get("all12", {})
    tp_h100 = e1_summary.get("throughput_and_incremental", {})
    pht_ld_tp = tp_h100.get("pht_ld_l8", {})
    p_vs_nat_b = e2_analysis["panel_b_network_4x16_bootstrap"]["comparisons"].get("ATS_PHT_LD_vs_Native_DCVC_LD", {})
    p_vs_full_b = e2_analysis["panel_b_network_4x16_bootstrap"]["comparisons"].get("ATS_PHT_LD_vs_PHT_LD_Full_Only", {})
    scorecard = {
        "bd_rate_pht_ld_vs_native_ld_psnr_pct": bd_all.get("pht_ld_l8_vs_native_ld", {}).get("bd_rate_psnr_pct"),
        "bd_rate_pht_ld_vs_native_ld_vmaf_pct": bd_all.get("pht_ld_l8_vs_native_ld", {}).get("bd_rate_vmaf_pct"),
        "target_bd_rate_lte_3pct": (bd_all.get("pht_ld_l8_vs_native_ld", {}).get("bd_rate_psnr_pct") or 99) <= 3.0,
        "h100_1080p_encode_fps": pht_ld_tp.get("encode_fps"),
        "h100_1080p_decode_fps": pht_ld_tp.get("decode_fps"),
        "target_fps_gte_30": min(pht_ld_tp.get("encode_fps", 0), pht_ld_tp.get("decode_fps", 0)) >= 30.0,
        "cross_gpu_decode_100pct": phase0.get("all_gates_pass"),
        "delta_vmaf_vs_native_ld_4x16": p_vs_nat_b.get("mean_vmaf"),
        "delta_p99_ms_vs_native_ld_4x16": p_vs_nat_b.get("latency_p99_ms"),
        "delta_dmr_vs_native_ld_4x16": p_vs_nat_b.get("deadline_miss_rate"),
        "delta_bytes_used_vs_native_ld_4x16": p_vs_nat_b.get("used_for_playback_bytes"),
        "delta_qoe_aux_vs_full_only_4x16": p_vs_full_b.get("qoe_aux"),
    }

    summary = {
        "phase0": phase0,
        "e1_summary": e1_summary,
        "e2_main_400ms": e2_analysis,
        "e2_chunked_500ms": e2_500_analysis,
        "e2_pareto_by_delay": pareto_by_delay,
        "e3_cliff": e3_cliff_analysis,
        "e3_group_c_rho": group_c_by_rho,
        "e4_kernel_tcp": e4_analysis,
        "e5_ablation_sensitivity": e5_analysis,
        "ext_near_live_and_vod": ext_analysis,
        "target_scorecard": scorecard,
    }
    write_json(OUT_DIR / "statistical_summary.json", summary)

    # Emit compact CSV tables for inspection & reporting
    flat_e2: list[dict[str, Any]] = []
    for panel, sdict in [("Content_12x8", e2_analysis["panel_a_content_12x8_summary"]), ("Network_4x16", e2_analysis["panel_b_network_4x16_summary"]), ("KernelTCP_GroupA", e4_analysis["group_a_summary"]), ("KernelTCP_GroupB_Competing", e4_analysis["group_b_summary"])]:
        for mname, md in sdict.items():
            flat_e2.append({
                "panel": panel, "method": mname, "n": md["n"],
                "vmaf_mean": md.get("mean_vmaf", {}).get("mean"),
                "worst10_vmaf": md.get("worst10_vmaf", {}).get("mean"),
                "psnr_mean": md.get("mean_psnr_db", {}).get("mean"),
                "lpips_mean": md.get("lpips", {}).get("mean"),
                "p99_ms": md.get("latency_p99_ms", {}).get("mean"),
                "fps_eff": md.get("playback_fps", {}).get("mean"),
                "dmr": md.get("deadline_miss_rate", {}).get("mean"),
                "stall_ratio": md.get("stall_ratio", {}).get("mean"),
                "eta_useful": md.get("eta_useful", {}).get("mean"),
                "qoe_aux": md.get("qoe_aux", {}).get("mean"),
            })
    write_csv(OUT_DIR / "main_comparison_table.csv", flat_e2)
    print(f"Wrote {OUT_DIR / 'statistical_summary.json'} and {OUT_DIR / 'main_comparison_table.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
