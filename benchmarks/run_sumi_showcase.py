"""Run 3-way high-stress interactive RTC comparison: Sumi vs Native-MAE vs Native-RiskAware.

Evaluates 6 realistic, physically distinct high-stress real-time streaming scenarios
using the 3 canonical configurations (`METHOD_SPECS['Sumi']`, `METHOD_SPECS['Native-MAE']`,
and `METHOD_SPECS['Native-RiskAware']`) across the standard 3-clip 1080p@30fps cohort
(`ReadySteadyGo`, `Beauty`, `mae_lecture`) on real Linux Kernel-UDP (`veth + tc/netem`)
over H100 GPU (24 paired blocks / 72 randomized sessions):

  S1_leo_sat_lossy_155ms          LEO satellite / cross-continent lossy RTC (3.8 Mbps, 60ms RTT, 5.5% loss, 155ms SLA)
  S2_lte_edge_burst_155ms         LTE/5G cell-edge fading + GE burst loss (3.8<->0.90 Mbps, 58ms RTT, GE(2.6,38), 155ms, 3x repeats)
  S3_cloud_gaming_120ms           Ultra-low-latency cloud gaming / teleop (3.8<->1.05 Mbps, 42ms RTT, 4.0% loss, 120ms SLA)
  S4_shared_wifi_microburst_150ms Shared Wi-Fi + 4x competing UDP bursts (4.2 Mbps + 4x3.2M, 55ms RTT, 4.5% loss, 150ms)
  S5_hsr_handover_cliff_155ms     High-speed rail periodic handover cliff (4.8<->0.85 Mbps, 62ms RTT, 2.0% loss, 155ms)
  S6_uav_rural_lowbw_160ms        UAV / rural low-bandwidth telemetry (2.2<->0.75 Mbps, 60ms RTT, 3.0% loss, 160ms)
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmarks import run_level2_kernel_tcp_suite as suite
from benchmarks import run_nofec_all_traces as all_tr
from benchmarks import run_rtc_phase2_verify as p2v
from benchmarks import run_rtc_v3_overlap_eval as v3ov

DEFAULT_OUT = ROOT / "artifacts/sumi_showcase"
METHODS = ("Sumi-MAE", "Sumi", "Native-MAE", "Native-RiskAware")
PAIR_SPECS = (
    ("Sumi-MAE", "Native-MAE"),
    ("Sumi-MAE", "Sumi"),
    ("Sumi", "Native-MAE"),
    ("Sumi", "Native-RiskAware"),
)
SHOWCASE_VIDEOS = ("ReadySteadyGo", "Beauty", "mae_lecture")

SCENARIO_LABELS = {
    "S1_leo_sat_lossy_155ms": "S1_LEO卫星高时延丢包 (3.8M, 60ms, 5.5%丢包, 155ms)",
    "S2_lte_edge_burst_155ms": "S2_蜂窝边缘衰落+突发丢包 (3.8↔0.90M, 58ms, GE突发, 155ms)",
    "S3_cloud_gaming_120ms": "S3_云游戏超紧截止期 (3.8↔1.05M, 42ms, 4%丢包, 120ms)",
    "S4_shared_wifi_microburst_150ms": "S4_共享WiFi+竞争UDP微突发 (4.2M+4×3.2M突发, 55ms, 4.5%丢包, 150ms)",
    "S5_hsr_handover_cliff_155ms": "S5_高铁基站切换断崖 (4.8↔0.85M, 62ms, 2%丢包, 155ms)",
    "S6_uav_rural_lowbw_160ms": "S6_无人机/野外窄带高时延 (2.2↔0.75M, 60ms, 3%丢包, 160ms)",
}

SCENARIO_ORDER = tuple(SCENARIO_LABELS.keys())


def _write_swift_trace(path: Path, segments: list[tuple[float, float]]) -> Path:
    """Write a Swift right-endpoint step trace: (t_end, mbps) applies on (t_prev, t_end]."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"0.000 {segments[0][1]:.3f}"]
    for t_end, mbps in segments:
        lines.append(f"{t_end:.3f} {mbps:.3f}")
    path.write_text("\n".join(lines) + "\n")
    return path


def build_showcase_scenarios(trace_dir: Path) -> list[dict[str, Any]]:
    lte_trace = _write_swift_trace(
        trace_dir / "s2_lte_edge_fading.txt",
        [(2.5, 3.80), (3.7, 0.90), (6.2, 3.80), (7.4, 0.90), (15.0, 3.80)],
    )
    gaming_trace = _write_swift_trace(
        trace_dir / "s3_cloud_gaming_sawtooth.txt",
        [(2.0, 3.80), (3.0, 1.05), (5.0, 3.80), (6.0, 1.05), (8.0, 3.80), (9.0, 1.05), (15.0, 3.80)],
    )
    hsr_trace = _write_swift_trace(
        trace_dir / "s5_hsr_handover_cliff.txt",
        [(2.4, 4.80), (3.5, 0.85), (6.0, 4.80), (7.1, 0.85), (15.0, 4.80)],
    )
    uav_trace = _write_swift_trace(
        trace_dir / "s6_uav_rural_lowbw.txt",
        [(2.5, 2.20), (3.8, 0.75), (6.5, 2.20), (7.8, 0.75), (15.0, 2.20)],
    )

    return [
        {
            "scenario": "S1_leo_sat_lossy_155ms",
            "trace_path": None,
            "constant_mbps": 3.8,
            "initial_mbps": 3.8,
            "rtt_ms": 60.0,
            "jitter_ms": 5.0,
            "queue_ms": 80.0,
            "loss_pct": 5.5,
            "burst_loss": None,
            "delay_ms": 155,
            "phase_offset_s": 0.0,
            "burst_cross_traffic": None,
        },
        {
            "scenario": "S2_lte_edge_burst_155ms",
            "trace_path": str(lte_trace),
            "constant_mbps": 3.0,
            "initial_mbps": 3.8,
            "rtt_ms": 58.0,
            "jitter_ms": 5.0,
            "queue_ms": 80.0,
            "loss_pct": 0.0,
            "burst_loss": [2.6, 38.0],
            "delay_ms": 155,
            "phase_offset_s": 0.013,
            "burst_cross_traffic": None,
            "repeats": 3,
        },
        {
            "scenario": "S3_cloud_gaming_120ms",
            "trace_path": str(gaming_trace),
            "constant_mbps": 2.9,
            "initial_mbps": 3.8,
            "rtt_ms": 42.0,
            "jitter_ms": 4.0,
            "queue_ms": 60.0,
            "loss_pct": 4.0,
            "burst_loss": None,
            "delay_ms": 120,
            "phase_offset_s": 0.011,
            "burst_cross_traffic": None,
        },
        {
            "scenario": "S4_shared_wifi_microburst_150ms",
            "trace_path": None,
            "constant_mbps": 4.2,
            "initial_mbps": 4.2,
            "rtt_ms": 55.0,
            "jitter_ms": 5.0,
            "queue_ms": 60.0,
            "loss_pct": 4.5,
            "burst_loss": None,
            "delay_ms": 150,
            "phase_offset_s": 0.0,
            "burst_cross_traffic": [
                {"start_s": 1.8, "duration_s": 0.8, "rate_mbps": 3.2},
                {"start_s": 4.0, "duration_s": 0.8, "rate_mbps": 3.2},
                {"start_s": 6.2, "duration_s": 0.8, "rate_mbps": 3.2},
                {"start_s": 8.2, "duration_s": 0.8, "rate_mbps": 3.2},
            ],
        },
        {
            "scenario": "S5_hsr_handover_cliff_155ms",
            "trace_path": str(hsr_trace),
            "constant_mbps": 3.8,
            "initial_mbps": 4.8,
            "rtt_ms": 62.0,
            "jitter_ms": 5.0,
            "queue_ms": 80.0,
            "loss_pct": 2.0,
            "burst_loss": None,
            "delay_ms": 155,
            "phase_offset_s": 0.017,
            "burst_cross_traffic": None,
        },
        {
            "scenario": "S6_uav_rural_lowbw_160ms",
            "trace_path": str(uav_trace),
            "constant_mbps": 1.8,
            "initial_mbps": 2.2,
            "rtt_ms": 60.0,
            "jitter_ms": 5.0,
            "queue_ms": 80.0,
            "loss_pct": 3.0,
            "burst_loss": None,
            "delay_ms": 160,
            "phase_offset_s": 0.019,
            "burst_cross_traffic": None,
        },
    ]


def build_blocks(out_root: Path, scenarios_filter: tuple[str, ...] | None = None) -> list[dict[str, Any]]:
    cohort = json.loads(p2v.COHORT_MANIFEST.read_bytes())["streaming_test"]
    vmap = {r["name"]: r["path"] for r in cohort if r["name"] in SHOWCASE_VIDEOS}
    missing_v = [v for v in SHOWCASE_VIDEOS if v not in vmap]
    if missing_v:
        raise RuntimeError(f"Missing prepared videos in cohort manifest: {missing_v}")

    scenarios = build_showcase_scenarios(out_root / "traces")
    if scenarios_filter is not None:
        scenarios = [s for s in scenarios if s["scenario"] in scenarios_filter]

    blocks: list[dict[str, Any]] = []
    for sc in scenarios:
        n_rep = int(sc.get("repeats", 1))
        for rep in range(n_rep):
            suffix = "" if rep == 0 else f"_r{rep}"
            for vname in SHOWCASE_VIDEOS:
                blocks.append({
                    "split": "showcase",
                    "group": f"{sc['scenario']}/{vname}{suffix}",
                    "video": vname,
                    "video_path": vmap[vname],
                    "repeat": rep,
                    **sc,
                })
    return blocks


def _pair_rows(
    records: list[dict[str, Any]],
    candidate: str,
    baseline: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rec in records:
        sm = rec["methods"][candidate]
        bm = rec["methods"][baseline]
        dq = sm["qoe"] - bm["qoe"]
        dage = (
            round(sm["age95"] - bm["age95"], 1)
            if sm["age95"] is not None and bm["age95"] is not None
            else None
        )
        rows.append({
            "scenario": rec["scenario"],
            "group": rec["group"],
            "video": rec["video"],
            "Sumi_QoE": round(sm["qoe"], 4),
            "Native_QoE": round(bm["qoe"], 4),
            "dQoE": round(dq, 4),
            "Sumi_VMAF": round(sm["vmaf"], 2),
            "Native_VMAF": round(bm["vmaf"], 2),
            "dVMAF": round(sm["vmaf"] - bm["vmaf"], 2),
            "Sumi_FPS": round(sm["fps"], 2),
            "Native_FPS": round(bm["fps"], 2),
            "dFPS": round(sm["fps"] - bm["fps"], 2),
            "Sumi_DMR_pct": round(100.0 * sm["dmr"], 2),
            "Native_DMR_pct": round(100.0 * bm["dmr"], 2),
            "dDMR_pp": round(100.0 * (sm["dmr"] - bm["dmr"]), 2),
            "dSR_pp": round(100.0 * (sm["sr"] - bm["sr"]), 2),
            "dAge95_ms": dage,
            "Sumi_base_B": sm["base_B"],
            "Native_base_B": bm["base_B"],
            "Sumi_wire_kB": sm["wire_kb"],
            "Native_wire_kB": bm["wire_kb"],
            "Sumi_rxSuf_pct": sm["rx_suffix_pct"],
            "Sumi_cancel_kB": sm["cancelled_opt_kb"],
            "Sumi_rtx_pkts": sm["rtx_pkts"],
            "Native_rtx_pkts": bm["rtx_pkts"],
        })
    return rows


def _summarize_pair(rows: list[dict[str, Any]]) -> dict[str, Any]:
    sg = all_tr.summarize_group(rows)
    sg["Sumi_FPS"] = round(float(np.mean([r["Sumi_FPS"] for r in rows])), 2)
    sg["Baseline_FPS"] = round(float(np.mean([r["Native_FPS"] for r in rows])), 2)
    sg["dFPS"] = round(float(np.mean([r["dFPS"] for r in rows])), 2)
    sg["Sumi_rtx_pkts"] = round(float(np.mean([r["Sumi_rtx_pkts"] for r in rows])), 1)
    sg["Baseline_rtx_pkts"] = round(float(np.mean([r["Native_rtx_pkts"] for r in rows])), 1)
    return sg


def analyze(out_root: Path, blocks: list[dict[str, Any]]) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    audit_all_ok = True
    max_r3 = 0
    any_fec = False
    max_skew = 0.0
    s4_burst_min = None
    missing = 0

    for b in blocks:
        m_data: dict[str, dict[str, Any]] = {}
        ok_block = True
        for m in METHODS:
            mdir = out_root / b["group"] / m
            if not (mdir / "summary.json").is_file():
                ok_block = False
                break
            ex = all_tr.extract_session(mdir, m)
            sm_raw = json.loads((mdir / "summary.json").read_bytes())
            audit_all_ok &= ex["audit_ok"]
            max_r3 = max(max_r3, ex["pass3_rerenders"])
            any_fec |= ex["has_fec_field"]
            if ex["clock_skew_ms"] is not None:
                max_skew = max(max_skew, ex["clock_skew_ms"])
            if b.get("burst_cross_traffic"):
                bb = int(sm_raw.get("competing_udp_burst_bytes", 0))
                s4_burst_min = bb if s4_burst_min is None else min(s4_burst_min, bb)
            m_data[m] = ex
        if not ok_block:
            missing += 1
            continue
        records.append({
            "scenario": b["scenario"],
            "group": b["group"],
            "video": b["video"],
            "delay_ms": int(b["delay_ms"]),
            "rtt_ms": float(b["rtt_ms"]),
            "methods": m_data,
        })

    if missing:
        raise RuntimeError(f"Missing {missing} incomplete 3-way blocks in {out_root}")

    ordered_scs = [s for s in SCENARIO_ORDER if any(r["scenario"] == s for r in records)]

    # 3-way absolute metrics per scenario + overall + macro mean
    abs_by_sc: dict[str, dict[str, dict[str, Any]]] = {}
    for sc in ordered_scs:
        recs_sc = [r for r in records if r["scenario"] == sc]
        abs_by_sc[sc] = {}
        for m in METHODS:
            xs = [r["methods"][m] for r in recs_sc]
            ages = [x["age95"] for x in xs if x["age95"] is not None]
            abs_by_sc[sc][m] = {
                "n": len(xs),
                "qoe": round(float(np.mean([x["qoe"] for x in xs])), 4),
                "vmaf": round(float(np.mean([x["vmaf"] for x in xs])), 2),
                "dmr_pct": round(100.0 * float(np.mean([x["dmr"] for x in xs])), 2),
                "fps": round(float(np.mean([x["fps"] for x in xs])), 2),
                "age95_ms": round(float(np.mean(ages)), 1) if ages else None,
                "base_B": round(float(np.mean([x["base_B"] for x in xs])), 0),
                "wire_kB": round(float(np.mean([x["wire_kb"] for x in xs])), 1),
                "rxSuf_pct": round(float(np.mean([x["rx_suffix_pct"] for x in xs])), 1),
                "cancel_kB": round(float(np.mean([x["cancelled_opt_kb"] for x in xs])), 1),
                "rtx_pkts": round(float(np.mean([x["rtx_pkts"] for x in xs])), 1),
            }

    abs_pooled: dict[str, dict[str, Any]] = {}
    abs_macro: dict[str, dict[str, Any]] = {}
    for m in METHODS:
        xs = [r["methods"][m] for r in records]
        ages = [x["age95"] for x in xs if x["age95"] is not None]
        abs_pooled[m] = {
            "n": len(xs),
            "qoe": round(float(np.mean([x["qoe"] for x in xs])), 4),
            "vmaf": round(float(np.mean([x["vmaf"] for x in xs])), 2),
            "dmr_pct": round(100.0 * float(np.mean([x["dmr"] for x in xs])), 2),
            "fps": round(float(np.mean([x["fps"] for x in xs])), 2),
            "age95_ms": round(float(np.mean(ages)), 1) if ages else None,
            "base_B": round(float(np.mean([x["base_B"] for x in xs])), 0),
            "wire_kB": round(float(np.mean([x["wire_kb"] for x in xs])), 1),
            "rxSuf_pct": round(float(np.mean([x["rx_suffix_pct"] for x in xs])), 1),
            "cancel_kB": round(float(np.mean([x["cancelled_opt_kb"] for x in xs])), 1),
            "rtx_pkts": round(float(np.mean([x["rtx_pkts"] for x in xs])), 1),
        }
        m_ages = [abs_by_sc[sc][m]["age95_ms"] for sc in ordered_scs if abs_by_sc[sc][m]["age95_ms"] is not None]
        abs_macro[m] = {
            "qoe": round(float(np.mean([abs_by_sc[sc][m]["qoe"] for sc in ordered_scs])), 4),
            "vmaf": round(float(np.mean([abs_by_sc[sc][m]["vmaf"] for sc in ordered_scs])), 2),
            "dmr_pct": round(float(np.mean([abs_by_sc[sc][m]["dmr_pct"] for sc in ordered_scs])), 2),
            "fps": round(float(np.mean([abs_by_sc[sc][m]["fps"] for sc in ordered_scs])), 2),
            "age95_ms": round(float(np.mean(m_ages)), 1) if m_ages else None,
            "base_B": round(float(np.mean([abs_by_sc[sc][m]["base_B"] for sc in ordered_scs])), 0),
            "wire_kB": round(float(np.mean([abs_by_sc[sc][m]["wire_kB"] for sc in ordered_scs])), 1),
            "rtx_pkts": round(float(np.mean([abs_by_sc[sc][m]["rtx_pkts"] for sc in ordered_scs])), 1),
        }

    paired_reports: dict[str, Any] = {}
    for cand_m, base_m in PAIR_SPECS:
        prows = _pair_rows(records, cand_m, base_m)
        by_sc: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in prows:
            by_sc[r["scenario"]].append(r)
        sc_sum = {sc: _summarize_pair(by_sc[sc]) for sc in ordered_scs}
        paired_reports[f"{cand_m} vs {base_m}"] = {
            "candidate": cand_m,
            "baseline": base_m,
            "overall_pooled": _summarize_pair(prows),
            "macro_dQoE": round(float(np.mean([sc_sum[sc]["dQoE"] for sc in ordered_scs])), 4),
            "by_scenario": sc_sum,
        }

    # Flat per-block 4-way CSV
    csv_rows: list[dict[str, Any]] = []
    for rec in records:
        smae = rec["methods"]["Sumi-MAE"]
        sm = rec["methods"]["Sumi"]
        mm = rec["methods"]["Native-MAE"]
        rm = rec["methods"]["Native-RiskAware"]
        csv_rows.append({
            "scenario": rec["scenario"],
            "group": rec["group"],
            "video": rec["video"],
            "SumiMAE_QoE": round(smae["qoe"], 4),
            "Sumi_QoE": round(sm["qoe"], 4),
            "NativeMAE_QoE": round(mm["qoe"], 4),
            "NativeRiskAware_QoE": round(rm["qoe"], 4),
            "dQoE_SumiMAE_vs_NatMAE": round(smae["qoe"] - mm["qoe"], 4),
            "dQoE_SumiMAE_vs_Sumi": round(smae["qoe"] - sm["qoe"], 4),
            "dQoE_Sumi_vs_RiskAware": round(sm["qoe"] - rm["qoe"], 4),
            "SumiMAE_VMAF": round(smae["vmaf"], 2),
            "Sumi_VMAF": round(sm["vmaf"], 2),
            "NativeMAE_VMAF": round(mm["vmaf"], 2),
            "NativeRiskAware_VMAF": round(rm["vmaf"], 2),
            "SumiMAE_DMR_pct": round(100.0 * smae["dmr"], 2),
            "Sumi_DMR_pct": round(100.0 * sm["dmr"], 2),
            "NativeMAE_DMR_pct": round(100.0 * mm["dmr"], 2),
            "NativeRiskAware_DMR_pct": round(100.0 * rm["dmr"], 2),
            "SumiMAE_base_B": smae["base_B"],
            "Sumi_base_B": sm["base_B"],
            "NativeMAE_base_B": mm["base_B"],
            "NativeRiskAware_base_B": rm["base_B"],
            "SumiMAE_rxSuf_pct": smae["rx_suffix_pct"],
            "SumiMAE_cancel_kB": smae["cancelled_opt_kb"],
            "Sumi_rxSuf_pct": sm["rx_suffix_pct"],
            "Sumi_cancel_kB": sm["cancelled_opt_kb"],
        })

    report_obj = {
        "audit": {
            "total_blocks": len(records),
            "total_sessions": len(METHODS) * len(records),
            "all_zero_reads": audit_all_ok,
            "max_pass3_rerenders": max_r3,
            "any_fec_field": any_fec,
            "max_clock_skew_ms": max_skew,
            "s4_min_competing_udp_burst_bytes": s4_burst_min,
        },
        "absolute_pooled": abs_pooled,
        "absolute_macro": abs_macro,
        "absolute_by_scenario": abs_by_sc,
        "paired": paired_reports,
        "blocks": csv_rows,
    }
    (out_root / "summary.json").write_text(json.dumps(report_obj, indent=2, ensure_ascii=False))
    with (out_root / "per_block.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    md_lines = [
        "# Sumi-MAE vs Sumi vs Native-MAE vs Native-RiskAware 四方对照实验报告（H100 真实 Kernel-UDP）",
        "",
        (
            f"- **实验规模**：{len(ordered_scs)} 类高压力交互场景 × {len(SHOWCASE_VIDEOS)} 段 1080p@30fps 视频 = "
            f"**{len(records)} 个配对 block（{len(METHODS) * len(records)} 次真实 H100 Linux `veth + tc/netem` UDP 会话）**。"
        ),
        "- **对比方案**：`Sumi-MAE`（基于 MAE 100ms Trendline + AIMD + 0-RTT TIER_OPT 抢占与空闲探测的渐进式 Sumi）、`Sumi`（风险感知 Cantelli + P帧链式 NACK）、`Native-MAE`（USENIX NSDI '26 MAE 单片基线）、`Native-RiskAware`（对称风险感知单片消融）；无 XOR-FEC。",
        f"- **审计状态**：`audit_zero_reads={audit_all_ok}`，`max_pass3_rerenders={max_r3}`，`any_fec_field={any_fec}`，`max_clock_skew={max_skew:.1f}ms`，`s4_min_burst_bytes={s4_burst_min}`。",
        "",
        "## 一、四方绝对指标总览",
        "",
        "| 方法 | 6场景宏平均 QoE | 24-block池化 QoE | VMAF (宏/池化) | DMR (宏/池化) | FPS (宏/池化) | Age95 (宏/池化) | Base B (池化) | Wire kB | RTX包 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in METHODS:
        am, ap = abs_macro[m], abs_pooled[m]
        md_lines.append(
            f"| **{m}** | **{am['qoe']:+.4f}** | **{ap['qoe']:+.4f}** | "
            f"{am['vmaf']:.2f} / {ap['vmaf']:.2f} | {am['dmr_pct']:.1f}% / {ap['dmr_pct']:.1f}% | "
            f"{am['fps']:.2f} / {ap['fps']:.2f} | {am['age95_ms']:.0f} / {ap['age95_ms']:.0f}ms | "
            f"{ap['base_B']:.0f} B | {ap['wire_kB']:.1f} | {ap['rtx_pkts']:.0f} |"
        )

    sec_nums = ["二", "三", "四", "五"]
    for idx_p, (cand_m, base_m) in enumerate(PAIR_SPECS):
        pr = paired_reports[f"{cand_m} vs {base_m}"]
        md_lines += [
            "",
            f"## {sec_nums[idx_p]}、{cand_m} vs {base_m} 分场景配对统计",
            "",
            f"| 场景 | dQoE [95% CI] | 胜率 | {cand_m} / {base_m} QoE | dVMAF (C/B) | dDMR (C/B) | dAge95 | 必传字节 | rxSuf | Cancel | RTX(C/B) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for sc in ordered_scs:
            s = pr["by_scenario"][sc]
            age_str = f"{s['dAge95_ms']:+.1f}ms" if s["dAge95_ms"] is not None else "n/a"
            md_lines.append(
                f"| {SCENARIO_LABELS[sc]} | **{s['dQoE']:+.4f}** [{s['ci_lo']:+.4f}, {s['ci_hi']:+.4f}] | "
                f"{s['win_pct']:.1f}% | {s['Sumi_QoE']:+.3f} / {s['Native_QoE']:+.3f} | "
                f"{s['dVMAF']:+.2f} ({s['Sumi_VMAF']:.1f}/{s['Native_VMAF']:.1f}) | "
                f"{s['dDMR_pp']:+.2f}pp ({s['Sumi_DMR_pct']:.1f}%/{s['Native_DMR_pct']:.1f}%) | "
                f"{age_str} | {s['base_pct']:+.1f}% | {s['rxSuf_pct']:.1f}% | "
                f"{s['cancel_kB']:.1f}kB | {s['Sumi_rtx_pkts']:.0f}/{s['Baseline_rtx_pkts']:.0f} |"
            )
        s = pr["overall_pooled"]
        age_str = f"{s['dAge95_ms']:+.1f}ms" if s["dAge95_ms"] is not None else "n/a"
        md_lines.append(
            f"| **ALL_POOLED (N={s['n']}, 宏均值={pr['macro_dQoE']:+.4f})** | "
            f"**{s['dQoE']:+.4f} [{s['ci_lo']:+.4f}, {s['ci_hi']:+.4f}]** | **{s['win_pct']:.1f}%** | "
            f"**{s['Sumi_QoE']:+.3f} / {s['Native_QoE']:+.3f}** | "
            f"**{s['dVMAF']:+.2f} ({s['Sumi_VMAF']:.1f}/{s['Native_VMAF']:.1f})** | "
            f"**{s['dDMR_pp']:+.2f}pp ({s['Sumi_DMR_pct']:.1f}%/{s['Native_DMR_pct']:.1f}%)** | "
            f"**{age_str}** | **{s['base_pct']:+.1f}%** | **{s['rxSuf_pct']:.1f}%** | "
            f"**{s['cancel_kB']:.1f}kB** | **{s['Sumi_rtx_pkts']:.0f}/{s['Baseline_rtx_pkts']:.0f}** |"
        )

    md_lines += [
        "",
        "## 六、逐 Block 四方明细",
        "",
        "| 场景 | 视频 | Sumi-MAE | Sumi | Nat-MAE | Nat-RA | Δ(S-MAE vs N-MAE) | Δ(S-MAE vs Sumi) | VMAF (SM/S/NM) | DMR% (SM/S/NM) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in csv_rows:
        md_lines.append(
            f"| {r['scenario']} | {r['video']} | {r['SumiMAE_QoE']:+.3f} | {r['Sumi_QoE']:+.3f} | "
            f"{r['NativeMAE_QoE']:+.3f} | {r['NativeRiskAware_QoE']:+.3f} | "
            f"{r['dQoE_SumiMAE_vs_NatMAE']:+.3f} | {r['dQoE_SumiMAE_vs_Sumi']:+.3f} | "
            f"{r['SumiMAE_VMAF']:.1f}/{r['Sumi_VMAF']:.1f}/{r['NativeMAE_VMAF']:.1f} | "
            f"{r['SumiMAE_DMR_pct']:.1f}/{r['Sumi_DMR_pct']:.1f}/{r['NativeMAE_DMR_pct']:.1f} |"
        )
    md_lines.append("")

    report_md = "\n".join(md_lines)
    (out_root / "report.md").write_text(report_md)
    print(report_md, flush=True)
    return report_obj


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--scenarios", nargs="+", default=None, choices=list(SCENARIO_ORDER))
    parser.add_argument("--max-clean-enc-ms", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    out_root: Path = args.out.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    sc_filter = tuple(args.scenarios) if args.scenarios else None
    blocks = build_blocks(out_root, sc_filter)

    if not args.analyze_only:
        rng = random.Random(args.seed)
        ordered_blocks = list(blocks)
        rng.shuffle(ordered_blocks)
        all_jobs: list[dict[str, Any]] = []
        for b in ordered_blocks:
            mlist = list(METHODS)
            rng.shuffle(mlist)
            for m in mlist:
                spec = p2v.METHOD_SPECS[m]
                j = dict(b)
                j["profile"] = "sumi_showcase"
                j["method"] = m
                j["runner"] = spec["runner"]
                j["codec_key"] = spec["codec_key"]
                all_jobs.append(j)

        def _folder(j: dict[str, Any]) -> Path:
            return out_root / j["group"] / j["method"]

        todo = [j for j in all_jobs if not (_folder(j) / "summary.json").is_file()]
        print(
            f"[sumi-showcase] methods={METHODS} blocks={len(blocks)} "
            f"total_sessions={len(all_jobs)} todo={len(todo)}",
            flush=True,
        )
        if args.dry_run:
            return 0
        if todo:
            needed_vids = {j["video"]: Path(j["video_path"]) for j in todo}
            videos = {k: suite.read_prepared(p) for k, p in needed_vids.items()}
            cal_manifest = json.loads(p2v.FROZEN_CAL_MANIFEST.read_bytes())
            v3ov.execute_todo_jobs(
                todo,
                folder_fn=_folder,
                videos=videos,
                cal_manifest=cal_manifest,
                max_clean_enc_ms=args.max_clean_enc_ms,
                prefix="sumi-showcase-",
                cpu_workers=2,
            )

    analyze(out_root, blocks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
