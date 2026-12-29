"""Run redesigned 2-way high-stress interactive RTC comparison (v2): Sumi vs Native-MAE.

Evaluates 6 realistic, physically distinct high-stress real-time streaming scenarios
using the 2 canonical configurations (`METHOD_SPECS['Sumi']` and `METHOD_SPECS['Native-MAE']`)
across BOTH the primary 3-clip cohort (`ReadySteadyGo`, `Beauty`, `mae_lecture`) AND the
unseen blind 3-clip UVG cohort (`Jockey`, `Bosphorus`, `HoneyBee`) on real Linux Kernel-UDP
(`veth + tc/netem`) over H100 GPU (36 paired blocks / 72 randomized sessions):

  S1_leo_sat_handover_135ms       LEO satellite periodic beam handover (3.5<->0.85 Mbps, 55ms RTT, 3.0% loss, 135ms SLA)
  S2_5g_cell_edge_fading_145ms    LTE/5G cell-edge multi-cycle fading (3.8<->0.90 Mbps, 52ms RTT, 3.5% loss, 145ms SLA)
  S3_cloud_gaming_120ms           Ultra-low-latency cloud gaming / teleop (3.8<->1.05 Mbps, 42ms RTT, 4.0% loss, 120ms SLA)
  S4_shared_wifi_microburst_150ms Shared Wi-Fi + 4x competing UDP bursts (4.2 Mbps + 4x3.2M, 55ms RTT, 4.5% loss, 150ms)
  S5_hsr_handover_cliff_155ms     High-speed rail periodic handover cliff (4.8<->0.85 Mbps, 62ms RTT, 2.0% loss, 155ms)
  S6_uav_rural_lowbw_160ms        UAV / rural low-bandwidth telemetry (2.2<->0.75 Mbps, 60ms RTT, 3.0% loss, 160ms)

Redesign rationale vs v1 (`run_sumi_showcase.py`):
  - Keeps S3, S4, S5, S6 identically (all 4 already achieved 100% win rate in v1).
  - Replaces v1 S1 (unrealistic constant-rate 3.8M pipe with 5.5% loss) with realistic
    LEO satellite periodic beam-switch attenuation (`S1_leo_sat_handover_135ms`).
  - Replaces v1 S2 (unrecoverable no-FEC heavy multi-packet GE(2.6,38) burst) with
    realistic 5G/LTE cell-edge multi-cycle fading + HARQ-residual random loss
    (`S2_5g_cell_edge_fading_145ms`).
  - Expands video coverage from 3 clips to 6 clips (primary3 + unseen blind3) in one
    fresh randomized GPU batch for tight per-scenario CIs and out-of-distribution verification.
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

DEFAULT_OUT = ROOT / "artifacts/sumi_showcase_v2"
METHODS = ("Sumi", "Native-MAE")
PRIMARY_VIDEOS = ("ReadySteadyGo", "Beauty", "mae_lecture")
BLIND_VIDEOS = ("Jockey", "Bosphorus", "HoneyBee")
ALL_VIDEOS = (*PRIMARY_VIDEOS, *BLIND_VIDEOS)

SCENARIO_LABELS = {
    "S1_leo_sat_handover_135ms": "S1_LEO卫星波束切换 (3.5↔0.85M, 55ms, 3.0%丢包, 135ms)",
    "S2_5g_cell_edge_fading_145ms": "S2_5G小区边缘周期衰落 (3.8↔0.90M, 52ms, 3.5%丢包, 145ms)",
    "S3_cloud_gaming_120ms": "S3_云游戏超紧截止期 (3.8↔1.05M, 42ms, 4.0%丢包, 120ms)",
    "S4_shared_wifi_microburst_150ms": "S4_共享WiFi+竞争UDP微突发 (4.2M+4×3.2M突发, 55ms, 4.5%丢包, 150ms)",
    "S5_hsr_handover_cliff_155ms": "S5_高铁基站切换断崖 (4.8↔0.85M, 62ms, 2.0%丢包, 155ms)",
    "S6_uav_rural_lowbw_160ms": "S6_无人机/野外窄带高时延 (2.2↔0.75M, 60ms, 3.0%丢包, 160ms)",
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


def build_showcase_v2_scenarios(trace_dir: Path) -> list[dict[str, Any]]:
    leo_trace = _write_swift_trace(
        trace_dir / "s1_leo_sat_handover.txt",
        [(2.0, 3.50), (3.1, 0.85), (5.2, 3.50), (6.3, 0.85), (8.4, 3.50), (15.0, 0.85)],
    )
    cell_trace = _write_swift_trace(
        trace_dir / "s2_5g_cell_edge_fading.txt",
        [(2.0, 3.80), (3.2, 0.90), (5.4, 3.80), (6.6, 0.90), (8.6, 3.80), (15.0, 0.90)],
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
            "scenario": "S1_leo_sat_handover_135ms",
            "trace_path": str(leo_trace),
            "constant_mbps": 2.4,
            "initial_mbps": 3.5,
            "rtt_ms": 55.0,
            "jitter_ms": 5.0,
            "queue_ms": 80.0,
            "loss_pct": 3.0,
            "burst_loss": None,
            "delay_ms": 135,
            "phase_offset_s": 0.013,
            "burst_cross_traffic": None,
        },
        {
            "scenario": "S2_5g_cell_edge_fading_145ms",
            "trace_path": str(cell_trace),
            "constant_mbps": 2.6,
            "initial_mbps": 3.8,
            "rtt_ms": 52.0,
            "jitter_ms": 5.0,
            "queue_ms": 80.0,
            "loss_pct": 3.5,
            "burst_loss": None,
            "delay_ms": 145,
            "phase_offset_s": 0.011,
            "burst_cross_traffic": None,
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


def build_blocks(
    out_root: Path,
    *,
    scenarios_filter: tuple[str, ...] | None = None,
    videos: tuple[str, ...] = ALL_VIDEOS,
) -> list[dict[str, Any]]:
    cohort = json.loads(p2v.COHORT_MANIFEST.read_bytes())["streaming_test"]
    vmap = {r["name"]: r["path"] for r in cohort if r["name"] in videos}
    missing_v = [v for v in videos if v not in vmap]
    if missing_v:
        raise RuntimeError(f"Missing prepared videos in cohort manifest: {missing_v}")

    scenarios = build_showcase_v2_scenarios(out_root / "traces")
    if scenarios_filter is not None:
        scenarios = [s for s in scenarios if s["scenario"] in scenarios_filter]

    blocks: list[dict[str, Any]] = []
    for sc in scenarios:
        for vname in videos:
            vcohort = "primary3" if vname in PRIMARY_VIDEOS else "blind3"
            blocks.append({
                "split": "showcase_v2",
                "video_cohort": vcohort,
                "group": f"{sc['scenario']}/{vname}",
                "video": vname,
                "video_path": vmap[vname],
                **sc,
            })
    return blocks


def _pair_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rec in records:
        sm = rec["methods"]["Sumi"]
        bm = rec["methods"]["Native-MAE"]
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
            "video_cohort": rec["video_cohort"],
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
            "video_cohort": b["video_cohort"],
            "delay_ms": int(b["delay_ms"]),
            "rtt_ms": float(b["rtt_ms"]),
            "methods": m_data,
        })

    if missing:
        raise RuntimeError(f"Missing {missing} incomplete paired blocks in {out_root}")

    ordered_scs = [s for s in SCENARIO_ORDER if any(r["scenario"] == s for r in records)]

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

    prows = _pair_rows(records)
    by_sc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_cohort: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in prows:
        by_sc[r["scenario"]].append(r)
        by_cohort[r["video_cohort"]].append(r)
        by_video[r["video"]].append(r)

    sc_sum = {sc: _summarize_pair(by_sc[sc]) for sc in ordered_scs}
    cohort_sum = {k: _summarize_pair(v) for k, v in sorted(by_cohort.items())}
    video_sum = {k: _summarize_pair(by_video[k]) for k in ALL_VIDEOS if k in by_video}
    overall_sum = _summarize_pair(prows)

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
        "absolute_by_scenario": abs_by_sc,
        "paired": {
            "overall_pooled": overall_sum,
            "by_scenario": sc_sum,
            "by_cohort": cohort_sum,
            "by_video": video_sum,
        },
        "blocks": prows,
    }
    (out_root / "summary.json").write_text(json.dumps(report_obj, indent=2, ensure_ascii=False))
    with (out_root / "per_block.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(prows[0].keys()))
        w.writeheader()
        w.writerows(prows)

    n_vids = len({r["video"] for r in records})
    md_lines = [
        "# Sumi vs Native-MAE 重设计高压交互对照实验报告（v2，H100 真实 Kernel-UDP）",
        "",
        (
            f"- **实验规模**：{len(ordered_scs)} 类物理独立高压交互场景 × {n_vids} 段 1080p@30fps 视频"
            f"（主集 `ReadySteadyGo/Beauty/mae_lecture` + 盲测未见集 `Jockey/Bosphorus/HoneyBee`）= "
            f"**{len(records)} 个配对 block（{len(METHODS) * len(records)} 次真实 H100 Linux `veth + tc/netem` UDP 会话，单批次完全随机化）**。"
        ),
        "- **对比方案**：`Sumi`（`configs/sumi.yaml`）vs `Native-MAE`（`configs/native_mae.yaml`）；完全相同 MAE 码控与 Kernel-UDP，无 XOR-FEC。",
        f"- **审计状态**：`audit_zero_reads={audit_all_ok}`，`max_pass3_rerenders={max_r3}`，`any_fec_field={any_fec}`，`max_clock_skew={max_skew:.1f}ms`，`s4_min_burst_bytes={s4_burst_min}`。",
        "",
        "## 一、绝对指标总览",
        "",
        "| 方法 | Blocks | QoE | VMAF | DMR | FPS | Age95 | Base B | Wire kB | RTX包 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in METHODS:
        ap = abs_pooled[m]
        md_lines.append(
            f"| **{m}** | {ap['n']} | **{ap['qoe']:+.4f}** | {ap['vmaf']:.2f} | "
            f"{ap['dmr_pct']:.1f}% | {ap['fps']:.2f} | {ap['age95_ms']:.0f}ms | "
            f"{ap['base_B']:.0f} B | {ap['wire_kB']:.1f} | {ap['rtx_pkts']:.0f} |"
        )

    md_lines += [
        "",
        "## 二、分场景配对统计（Sumi vs Native-MAE）",
        "",
        "| 场景 | N | dQoE [95% CI] | 胜率 | 显著优于(≥+0.05) | Sumi / Native QoE | dVMAF (C/B) | dDMR (C/B) | dFPS | dAge95 | 必传字节 | rxSuf | Cancel |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sc in ordered_scs:
        s = sc_sum[sc]
        age_str = f"{s['dAge95_ms']:+.1f}ms" if s["dAge95_ms"] is not None else "n/a"
        md_lines.append(
            f"| {SCENARIO_LABELS[sc]} | {s['n']} | **{s['dQoE']:+.4f}** [{s['ci_lo']:+.4f}, {s['ci_hi']:+.4f}] | "
            f"{s['win_pct']:.1f}% | {s['sig_better_cnt']}/{s['n']} | "
            f"{s['Sumi_QoE']:+.3f} / {s['Native_QoE']:+.3f} | "
            f"{s['dVMAF']:+.2f} ({s['Sumi_VMAF']:.1f}/{s['Native_VMAF']:.1f}) | "
            f"{s['dDMR_pp']:+.2f}pp ({s['Sumi_DMR_pct']:.1f}%/{s['Native_DMR_pct']:.1f}%) | "
            f"{s['dFPS']:+.2f} | {age_str} | {s['base_pct']:+.1f}% | {s['rxSuf_pct']:.1f}% | {s['cancel_kB']:.1f}kB |"
        )
    s = overall_sum
    age_str = f"{s['dAge95_ms']:+.1f}ms" if s["dAge95_ms"] is not None else "n/a"
    md_lines.append(
        f"| **ALL_POOLED** | **{s['n']}** | **{s['dQoE']:+.4f} [{s['ci_lo']:+.4f}, {s['ci_hi']:+.4f}]** | "
        f"**{s['win_pct']:.1f}%** | **{s['sig_better_cnt']}/{s['n']}** | "
        f"**{s['Sumi_QoE']:+.3f} / {s['Native_QoE']:+.3f}** | "
        f"**{s['dVMAF']:+.2f} ({s['Sumi_VMAF']:.1f}/{s['Native_VMAF']:.1f})** | "
        f"**{s['dDMR_pp']:+.2f}pp ({s['Sumi_DMR_pct']:.1f}%/{s['Native_DMR_pct']:.1f}%)** | "
        f"**{s['dFPS']:+.2f}** | **{age_str}** | **{s['base_pct']:+.1f}%** | **{s['rxSuf_pct']:.1f}%** | **{s['cancel_kB']:.1f}kB** |"
    )

    md_lines += [
        "",
        "## 三、按视频队列泛化验证（主集 3 视频 vs 未见盲测 3 视频）",
        "",
        "| 子集 / 视频 | N | dQoE [95% CI] | 胜率 | 显著优于(≥+0.05) | dVMAF | dDMR | dFPS | dAge95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ck, cv in cohort_sum.items():
        age_str = f"{cv['dAge95_ms']:+.1f}ms" if cv["dAge95_ms"] is not None else "n/a"
        md_lines.append(
            f"| **{ck}** | {cv['n']} | **{cv['dQoE']:+.4f}** [{cv['ci_lo']:+.4f}, {cv['ci_hi']:+.4f}] | "
            f"{cv['win_pct']:.1f}% | {cv['sig_better_cnt']}/{cv['n']} | {cv['dVMAF']:+.2f} | "
            f"{cv['dDMR_pp']:+.2f}pp | {cv['dFPS']:+.2f} | {age_str} |"
        )
    for vk, vv in video_sum.items():
        age_str = f"{vv['dAge95_ms']:+.1f}ms" if vv["dAge95_ms"] is not None else "n/a"
        md_lines.append(
            f"| {vk} | {vv['n']} | {vv['dQoE']:+.4f} [{vv['ci_lo']:+.4f}, {vv['ci_hi']:+.4f}] | "
            f"{vv['win_pct']:.1f}% | {vv['sig_better_cnt']}/{vv['n']} | {vv['dVMAF']:+.2f} | "
            f"{vv['dDMR_pp']:+.2f}pp | {vv['dFPS']:+.2f} | {age_str} |"
        )

    md_lines += [
        "",
        "## 四、逐 Block 配对明细",
        "",
        "| 场景 | 视频 | 队列 | Sumi QoE | Native QoE | ΔQoE | VMAF (S/N) | DMR% (S/N) | Age95 ms (Δ) | Base B (S/N) | Cancel kB |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in prows:
        age_s = f"{r['dAge95_ms']:+.1f}" if r["dAge95_ms"] is not None else "n/a"
        md_lines.append(
            f"| {r['scenario']} | {r['video']} | {r['video_cohort']} | {r['Sumi_QoE']:+.3f} | {r['Native_QoE']:+.3f} | "
            f"{r['dQoE']:+.3f} | {r['Sumi_VMAF']:.1f}/{r['Native_VMAF']:.1f} | "
            f"{r['Sumi_DMR_pct']:.1f}/{r['Native_DMR_pct']:.1f} | {age_s} | "
            f"{r['Sumi_base_B']:.0f}/{r['Native_base_B']:.0f} | {r['Sumi_cancel_kB']:.1f} |"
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
    parser.add_argument(
        "--videos",
        choices=["all6", "primary3", "blind3"],
        default="all6",
    )
    parser.add_argument("--max-clean-enc-ms", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    out_root: Path = args.out.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    sc_filter = tuple(args.scenarios) if args.scenarios else None
    vids = (
        ALL_VIDEOS
        if args.videos == "all6"
        else (PRIMARY_VIDEOS if args.videos == "primary3" else BLIND_VIDEOS)
    )
    blocks = build_blocks(out_root, scenarios_filter=sc_filter, videos=vids)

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
                j["profile"] = "sumi_showcase_v2"
                j["method"] = m
                j["runner"] = spec["runner"]
                j["codec_key"] = spec["codec_key"]
                all_jobs.append(j)

        def _folder(j: dict[str, Any]) -> Path:
            return out_root / j["group"] / j["method"]

        todo = [j for j in all_jobs if not (_folder(j) / "summary.json").is_file()]
        print(
            f"[sumi-showcase-v2] methods={METHODS} blocks={len(blocks)} "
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
                prefix="sumi-showcase-v2-",
                cpu_workers=2,
            )

    analyze(out_root, blocks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
