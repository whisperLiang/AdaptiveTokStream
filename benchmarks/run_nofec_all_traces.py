"""Run latest no-FEC Sumi vs Native across ALL canonical trace splits and report tiered scenario stats.

Covers all 276 canonical paired blocks (552 real Linux Kernel-UDP H100 sessions):
  - main24              (24 traces x 3 videos = 72 blocks; N1/N2/N3/N4/N6/N7/N8)
  - holdout24           (24 traces x 3 videos = 72 blocks; N1/N2/N3/N5/N7/N8)
  - blind24             (24 unseen dedup traces x 3 unseen videos = 72 blocks; N1..N8)
  - exp5                (6 loss profiles x 3 videos x 3 seeds = 54 blocks)
  - high_headroom_8mbps (wired 8 Mbps 15 ms x 6 videos = 6 blocks)

After execution (or with --analyze-only), stratifies results by scenario family, split,
individual trace (K=79), and performance tier:
  - Significantly better (显著优于): dQoE >= +0.05
  - Slightly better      (微弱优于): +0.01 <= dQoE < +0.05
  - Tie / Comparable     (持平):     -0.01 < dQoE < +0.01
  - Worse than Native    (劣于):     dQoE <= -0.01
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

from benchmarks import run_bi_matched_eval as bm
from benchmarks import run_bi_rtc_eval as bi_eval
from benchmarks import run_level2_kernel_tcp_suite as suite
from benchmarks import run_rtc_phase2_verify as p2v
from benchmarks import run_rtc_v3_overlap_eval as v3ov

DEFAULT_OUT = ROOT / "artifacts/sumi_real_traces"
ALL_SPLITS = ("main24", "holdout24", "blind24", "exp5", "high_headroom_8mbps")
VALID_CANDIDATES = ("Sumi-MAE", "Sumi")
VALID_BASELINES = ("Native-MAE", "Native-RiskAware", "Sumi")

FAMILY_LABELS = {
    "N1": "N1_有线办公 (Wired Office)",
    "N2": "N2_家庭WiFi (Home Wi-Fi)",
    "N3": "N3_拥塞WiFi (Congested Wi-Fi)",
    "N4": "N4_静止4G/5G (Stationary Cellular)",
    "N5": "N5_步行移动 (Walking Mobility)",
    "N6": "N6_车载切换 (Driving Handover)",
    "N7": "N7_短时断流 (Short Outage)",
    "N8": "N8_共享上行 (Shared Uplink)",
    "rand_loss_0p1pct": "丢包_0.1%随机 (Rand Loss 0.1%)",
    "rand_loss_1pct": "丢包_1%随机 (Rand Loss 1%)",
    "rand_loss_3pct": "丢包_3%随机 (Rand Loss 3%)",
    "rand_loss_5pct": "丢包_5%随机 (Rand Loss 5%)",
    "ge_burst_mod": "丢包_中度突发 (GE Burst Mod)",
    "ge_burst_heavy": "丢包_重度突发 (GE Burst Heavy)",
    "wired_8mbps_15ms": "高裕度8M有线 (Wired 8Mbps)",
}

FAMILY_ORDER = (
    "N1",
    "N2",
    "N3",
    "N4",
    "N5",
    "N6",
    "N7",
    "N8",
    "rand_loss_0p1pct",
    "rand_loss_1pct",
    "rand_loss_3pct",
    "rand_loss_5pct",
    "ge_burst_mod",
    "ge_burst_heavy",
    "wired_8mbps_15ms",
)


def family_of(scenario: str) -> str:
    if scenario.startswith("N") and len(scenario) >= 2 and scenario[1].isdigit():
        return scenario[:2]
    return scenario


def classify_dqoe(
    dqoe: float,
    *,
    sig_thresh: float = 0.05,
    tie_band: float = 0.01,
) -> str:
    if dqoe >= sig_thresh:
        return "sig_better"
    if dqoe >= tie_band:
        return "slight_better"
    if dqoe > -tie_band:
        return "tie"
    return "worse"


def boot_ci(values: list[float], n_boot: int = 10_000, seed: int = 20261226) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) <= 1:
        val = float(arr[0]) if len(arr) == 1 else 0.0
        return (round(val, 4), round(val, 4))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


def extract_session(folder: Path, method: str) -> dict[str, Any]:
    base = bi_eval.extract_bi_metrics(folder, method)
    tx = json.loads((folder / "sender/sender.json").read_bytes())
    ledger_p = folder / "net_ledger.json"
    ledger = json.loads(ledger_p.read_bytes()) if ledger_p.is_file() else {}
    ps = [u for u in tx.get("unit_timings", []) if int(u.get("frame", 0)) > 0]
    base_b = float(np.mean([u["base_bytes"] for u in ps])) if ps else 0.0
    full_b = float(np.mean([u["encoded_bytes"] for u in ps])) if ps else 0.0
    skew_ms = None
    if tx.get("mono_start") is not None and ledger.get("net_mono_start") is not None:
        skew_ms = round(abs(float(tx["mono_start"]) - float(ledger["net_mono_start"])) * 1000.0, 2)
    base["base_B"] = round(base_b, 1)
    base["full_B"] = round(full_b, 1)
    base["rtx_pkts"] = int(tx.get("udp_retrans_packets", 0))
    base["rtx_kb"] = round(float(tx.get("udp_retrans_bytes", 0)) / 1000.0, 1)
    base["clock_skew_ms"] = skew_ms
    base["has_fec_field"] = bool("udp_fec" in tx or "udp_fec_packets_sent" in tx)
    return base


def summarize_group(rows: list[dict[str, Any]], *, sig_thresh: float = 0.05, tie_band: float = 0.01) -> dict[str, Any]:
    n = len(rows)
    dqs = [r["dQoE"] for r in rows]
    dvs = [r["dVMAF"] for r in rows]
    dds = [r["dDMR_pp"] for r in rows]
    dsrs = [r["dSR_pp"] for r in rows]
    das = [r["dAge95_ms"] for r in rows if r["dAge95_ms"] is not None]
    s_qoe = float(np.mean([r["Sumi_QoE"] for r in rows]))
    n_qoe = float(np.mean([r["Native_QoE"] for r in rows]))
    s_vmaf = float(np.mean([r["Sumi_VMAF"] for r in rows]))
    n_vmaf = float(np.mean([r["Native_VMAF"] for r in rows]))
    s_dmr = float(np.mean([r["Sumi_DMR_pct"] for r in rows]))
    n_dmr = float(np.mean([r["Native_DMR_pct"] for r in rows]))
    s_base = float(np.mean([r["Sumi_base_B"] for r in rows]))
    n_base = float(np.mean([r["Native_base_B"] for r in rows]))
    s_wire = float(np.mean([r["Sumi_wire_kB"] for r in rows]))
    n_wire = float(np.mean([r["Native_wire_kB"] for r in rows]))
    rx_suf = float(np.mean([r["Sumi_rxSuf_pct"] for r in rows]))
    cancel_kb = float(np.mean([r["Sumi_cancel_kB"] for r in rows]))

    tiers = [classify_dqoe(x, sig_thresh=sig_thresh, tie_band=tie_band) for x in dqs]
    n_sig = sum(t == "sig_better" for t in tiers)
    n_slight = sum(t == "slight_better" for t in tiers)
    n_tie = sum(t == "tie" for t in tiers)
    n_worse = sum(t == "worse" for t in tiers)
    n_sig_worse = sum(x <= -sig_thresh for x in dqs)
    n_strong = sum(x >= 0.10 for x in dqs)
    n_ge_003 = sum(x >= 0.03 for x in dqs)
    ci_lo, ci_hi = boot_ci(dqs)
    mean_dq = round(float(np.mean(dqs)), 4)

    return {
        "n": n,
        "Sumi_QoE": round(s_qoe, 4),
        "Native_QoE": round(n_qoe, 4),
        "dQoE": mean_dq,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "tier": classify_dqoe(mean_dq, sig_thresh=sig_thresh, tie_band=tie_band),
        "win_cnt": sum(x > 0 for x in dqs),
        "win_pct": round(100.0 * sum(x > 0 for x in dqs) / max(1, n), 1),
        "sig_better_cnt": n_sig,
        "sig_better_pct": round(100.0 * n_sig / max(1, n), 1),
        "strong_better_0p10_cnt": n_strong,
        "ge_0p03_cnt": n_ge_003,
        "slight_better_cnt": n_slight,
        "tie_cnt": n_tie,
        "tie_or_slight_cnt": n_slight + n_tie,
        "tie_or_slight_pct": round(100.0 * (n_slight + n_tie) / max(1, n), 1),
        "worse_cnt": n_worse,
        "worse_pct": round(100.0 * n_worse / max(1, n), 1),
        "sig_worse_cnt": n_sig_worse,
        "Sumi_VMAF": round(s_vmaf, 2),
        "Native_VMAF": round(n_vmaf, 2),
        "dVMAF": round(float(np.mean(dvs)), 2),
        "Sumi_DMR_pct": round(s_dmr, 2),
        "Native_DMR_pct": round(n_dmr, 2),
        "dDMR_pp": round(float(np.mean(dds)), 2),
        "dSR_pp": round(float(np.mean(dsrs)), 2),
        "dAge95_ms": round(float(np.mean(das)), 1) if das else None,
        "base_pct": round(100.0 * (s_base / max(1.0, n_base) - 1.0), 1),
        "wire_pct": round(100.0 * (s_wire / max(1.0, n_wire) - 1.0), 1),
        "rxSuf_pct": round(rx_suf, 1),
        "cancel_kB": round(cancel_kb, 1),
    }


def analyze(
    out_root: Path,
    splits: tuple[str, ...],
    *,
    candidate: str = "Sumi-MAE",
    baseline: str = "Native-MAE",
) -> dict[str, Any]:
    block_rows: list[dict[str, Any]] = []
    audit_all_ok = True
    max_r3 = 0
    any_fec = False
    max_skew = 0.0
    missing = 0

    for split in splits:
        for b in bm.frozen_jobs(split):
            s_dir = out_root / split / b["group"] / candidate
            n_dir = out_root / split / b["group"] / baseline
            if not (s_dir / "summary.json").is_file() or not (n_dir / "summary.json").is_file():
                missing += 1
                continue
            sm = extract_session(s_dir, candidate)
            nm = extract_session(n_dir, baseline)
            audit_all_ok &= sm["audit_ok"] and nm["audit_ok"]
            max_r3 = max(max_r3, sm["pass3_rerenders"], nm["pass3_rerenders"])
            any_fec |= sm["has_fec_field"] or nm["has_fec_field"]
            for sk in (sm["clock_skew_ms"], nm["clock_skew_ms"]):
                if sk is not None:
                    max_skew = max(max_skew, sk)
            dq = sm["qoe"] - nm["qoe"]
            dage = (
                round(sm["age95"] - nm["age95"], 1)
                if sm["age95"] is not None and nm["age95"] is not None
                else None
            )
            fam = family_of(b["scenario"])
            mean_mbps = float(b.get("trace_mean_mbps") or b.get("constant_mbps") or 0.0)
            cv = b.get("trace_cv")
            block_rows.append({
                "split": split,
                "family": fam,
                "family_label": FAMILY_LABELS.get(fam, fam),
                "scenario": b["scenario"],
                "group": b["group"],
                "video": b["video"],
                "mean_mbps": round(mean_mbps, 3),
                "trace_cv": round(float(cv), 3) if cv is not None else None,
                "rtt_ms": float(b.get("rtt_ms", 0.0)),
                "Sumi_QoE": round(sm["qoe"], 4),
                "Native_QoE": round(nm["qoe"], 4),
                "dQoE": round(dq, 4),
                "tier": classify_dqoe(dq),
                "Sumi_VMAF": round(sm["vmaf"], 2),
                "Native_VMAF": round(nm["vmaf"], 2),
                "dVMAF": round(sm["vmaf"] - nm["vmaf"], 2),
                "Sumi_DMR_pct": round(100.0 * sm["dmr"], 2),
                "Native_DMR_pct": round(100.0 * nm["dmr"], 2),
                "dDMR_pp": round(100.0 * (sm["dmr"] - nm["dmr"]), 2),
                "dSR_pp": round(100.0 * (sm["sr"] - nm["sr"]), 2),
                "dAge95_ms": dage,
                "Sumi_base_B": sm["base_B"],
                "Native_base_B": nm["base_B"],
                "Sumi_wire_kB": sm["wire_kb"],
                "Native_wire_kB": nm["wire_kb"],
                "Sumi_rxSuf_pct": sm["rx_suffix_pct"],
                "Sumi_cancel_kB": sm["cancelled_opt_kb"],
                "Sumi_rtx_pkts": sm["rtx_pkts"],
                "Native_rtx_pkts": nm["rtx_pkts"],
                "Sumi_enc_ms": sm["enc_p_ms"],
                "Native_enc_ms": nm["enc_p_ms"],
            })

    if missing:
        raise RuntimeError(f"Missing {missing} blocks in {out_root}")

    # Aggregate to trace/scenario level (unique (split, scenario): 72 real traces + 6 loss profiles + 1 wired = 79)
    by_trace: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in block_rows:
        by_trace[(r["split"], r["scenario"])].append(r)

    trace_rows: list[dict[str, Any]] = []
    for (split, sc), rs in sorted(by_trace.items()):
        sg = summarize_group(rs)
        trace_rows.append({
            "split": split,
            "family": rs[0]["family"],
            "family_label": rs[0]["family_label"],
            "scenario": sc,
            "n_blocks": len(rs),
            "mean_mbps": rs[0]["mean_mbps"],
            "trace_cv": rs[0]["trace_cv"],
            "rtt_ms": rs[0]["rtt_ms"],
            "Sumi_QoE": sg["Sumi_QoE"],
            "Native_QoE": sg["Native_QoE"],
            "dQoE": sg["dQoE"],
            "tier": sg["tier"],
            "win_cnt": sg["win_cnt"],
            "dVMAF": sg["dVMAF"],
            "dDMR_pp": sg["dDMR_pp"],
            "dSR_pp": sg["dSR_pp"],
            "dAge95_ms": sg["dAge95_ms"],
            "base_pct": sg["base_pct"],
            "wire_pct": sg["wire_pct"],
            "rxSuf_pct": sg["rxSuf_pct"],
            "cancel_kB": sg["cancel_kB"],
        })

    # Per-family block & trace stats
    by_fam_blocks: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_fam_traces: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in block_rows:
        by_fam_blocks[r["family"]].append(r)
    for t in trace_rows:
        by_fam_traces[t["family"]].append(t)

    family_stats: dict[str, Any] = {}
    ordered_fams = [f for f in FAMILY_ORDER if f in by_fam_blocks] + [
        f for f in sorted(by_fam_blocks) if f not in FAMILY_ORDER
    ]
    for fam in ordered_fams:
        fb = summarize_group(by_fam_blocks[fam])
        trs = by_fam_traces[fam]
        tr_tiers = [t["tier"] for t in trs]
        family_stats[fam] = {
            "label": FAMILY_LABELS.get(fam, fam),
            "blocks": fb,
            "n_traces": len(trs),
            "trace_tiers": {
                "sig_better": sum(x == "sig_better" for x in tr_tiers),
                "slight_better": sum(x == "slight_better" for x in tr_tiers),
                "tie": sum(x == "tie" for x in tr_tiers),
                "tie_or_slight": sum(x in ("tie", "slight_better") for x in tr_tiers),
                "worse": sum(x == "worse" for x in tr_tiers),
            },
        }

    # Per-split stats
    split_stats: dict[str, Any] = {}
    for sp in splits:
        rs = [r for r in block_rows if r["split"] == sp]
        if rs:
            split_stats[sp] = summarize_group(rs)
    real72 = [r for r in block_rows if r["split"] in ("main24", "holdout24", "blind24")]
    if real72:
        split_stats["real72_all"] = summarize_group(real72)

    # Volatility & bandwidth regime stats (for real72)
    regime_stats: dict[str, Any] = {}
    if real72:
        smooth = [r for r in real72 if r["trace_cv"] is not None and r["trace_cv"] < 0.25]
        volatile = [r for r in real72 if r["trace_cv"] is not None and r["trace_cv"] >= 0.25]
        if smooth:
            regime_stats["real72_smooth_cv_lt_0p25"] = summarize_group(smooth)
        if volatile:
            regime_stats["real72_volatile_cv_ge_0p25"] = summarize_group(volatile)
        for label, lo_b, hi_b in (
            ("bw_lt_1p5_mbps", 0.0, 1.5),
            ("bw_1p5_to_3p0_mbps", 1.5, 3.0),
            ("bw_3p0_to_5p0_mbps", 3.0, 5.0),
            ("bw_ge_5p0_mbps", 5.0, 999.0),
        ):
            sub = [r for r in real72 if lo_b <= r["mean_mbps"] < hi_b]
            if sub:
                regime_stats[label] = summarize_group(sub)

    # Per-video stats
    video_stats: dict[str, Any] = {}
    for v in sorted({r["video"] for r in block_rows}):
        video_stats[v] = summarize_group([r for r in block_rows if r["video"] == v])

    # Tier buckets of families (by family mean dQoE) and of individual blocks/traces
    overall_blocks = summarize_group(block_rows)
    trace_tier_counts = {
        "n_traces": len(trace_rows),
        "sig_better": sum(t["tier"] == "sig_better" for t in trace_rows),
        "slight_better": sum(t["tier"] == "slight_better" for t in trace_rows),
        "tie": sum(t["tier"] == "tie" for t in trace_rows),
        "tie_or_slight": sum(t["tier"] in ("tie", "slight_better") for t in trace_rows),
        "worse": sum(t["tier"] == "worse" for t in trace_rows),
    }

    # Sensitivity check at +/-0.03 and +/-0.05 thresholds
    sensitivity = {
        "thresh_0p03": summarize_group(block_rows, sig_thresh=0.03, tie_band=0.01),
        "thresh_0p05": overall_blocks,
        "thresh_0p10": summarize_group(block_rows, sig_thresh=0.10, tie_band=0.01),
    }

    report_obj = {
        "audit": {
            "total_blocks": len(block_rows),
            "total_sessions": 2 * len(block_rows),
            "all_zero_reads": audit_all_ok,
            "max_pass3_rerenders": max_r3,
            "any_fec_field": any_fec,
            "max_clock_skew_ms": max_skew,
        },
        "overall_blocks": overall_blocks,
        "overall_traces": trace_tier_counts,
        "by_split": split_stats,
        "by_family": family_stats,
        "by_regime": regime_stats,
        "by_video": video_stats,
        "sensitivity": {
            k: {
                "sig_better_cnt": v["sig_better_cnt"],
                "sig_better_pct": v["sig_better_pct"],
                "tie_or_slight_cnt": v["tie_or_slight_cnt"],
                "tie_or_slight_pct": v["tie_or_slight_pct"],
                "worse_cnt": v["worse_cnt"],
                "worse_pct": v["worse_pct"],
            }
            for k, v in sensitivity.items()
        },
        "traces": trace_rows,
        "blocks": block_rows,
    }

    tag = f"{candidate.lower().replace('-', '_')}_vs_{baseline.lower().replace('-', '_')}"
    (out_root / f"summary_{tag}.json").write_text(json.dumps(report_obj, indent=2, ensure_ascii=False))
    with (out_root / f"per_block_{tag}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(block_rows[0].keys()))
        w.writeheader()
        w.writerows(block_rows)
    with (out_root / f"per_trace_{tag}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(trace_rows[0].keys()))
        w.writeheader()
        w.writerows(trace_rows)

    md_lines = [
        f"# {candidate} vs {baseline} 真实轨迹实验分场景统计报告",
        "",
        f"- **覆盖范围**：`{', '.join(splits)}` 共 **{len(block_rows)} 个配对 block（{2*len(block_rows)} 次真实 H100 Kernel-UDP 会话）**，包含 **{len(trace_rows)} 条独立轨迹/场景**。",
        f"- **审计状态**：`audit_zero_reads={audit_all_ok}`，`max_pass3_rerenders={max_r3}`，`any_fec_field={any_fec}`，`max_clock_skew={max_skew:.1f}ms`。",
        f"- **分档标准（ΔQoE = {candidate} - {baseline}）**：",
        f"  - **显著优于 {baseline}**：`ΔQoE ≥ +0.05`",
        f"  - **微弱优于 {baseline}**：`+0.01 ≤ ΔQoE < +0.05`",
        "  - **持平**：`-0.01 < ΔQoE < +0.01`（合并统计「持平及微弱优于」即 `-0.01 < ΔQoE < +0.05`）",
        f"  - **劣于 {baseline}**：`ΔQoE ≤ -0.01`",
        "",
        "## 一、全量总览（按 Split）",
        "",
        "| Split | Blocks | dQoE [95% CI] | 胜率 | 显著优于(≥+0.05) | 持平+微弱优于 | 劣于(≤-0.01) | dVMAF | dDMR | dAge95 | 必传字节 | rxSuf |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sp_key in (*splits, "real72_all"):
        if sp_key not in split_stats:
            continue
        s = split_stats[sp_key]
        age_str = f"{s['dAge95_ms']:+.1f}ms" if s["dAge95_ms"] is not None else "n/a"
        md_lines.append(
            f"| {sp_key} | {s['n']} | {s['dQoE']:+.4f} [{s['ci_lo']:+.4f}, {s['ci_hi']:+.4f}] | "
            f"{s['win_pct']:.1f}% | {s['sig_better_cnt']} ({s['sig_better_pct']:.1f}%) | "
            f"{s['tie_or_slight_cnt']} ({s['tie_or_slight_pct']:.1f}%) | "
            f"{s['worse_cnt']} ({s['worse_pct']:.1f}%) | {s['dVMAF']:+.2f} | "
            f"{s['dDMR_pp']:+.2f}pp | {age_str} | {s['base_pct']:+.1f}% | {s['rxSuf_pct']:.1f}% |"
        )
    s = overall_blocks
    age_str = f"{s['dAge95_ms']:+.1f}ms" if s["dAge95_ms"] is not None else "n/a"
    md_lines.append(
        f"| **ALL_POOLED** | **{s['n']}** | **{s['dQoE']:+.4f} [{s['ci_lo']:+.4f}, {s['ci_hi']:+.4f}]** | "
        f"**{s['win_pct']:.1f}%** | **{s['sig_better_cnt']} ({s['sig_better_pct']:.1f}%)** | "
        f"**{s['tie_or_slight_cnt']} ({s['tie_or_slight_pct']:.1f}%)** | "
        f"**{s['worse_cnt']} ({s['worse_pct']:.1f}%)** | **{s['dVMAF']:+.2f}** | "
        f"**{s['dDMR_pp']:+.2f}pp** | **{age_str}** | **{s['base_pct']:+.1f}%** | **{s['rxSuf_pct']:.1f}%** |"
    )

    md_lines += [
        "",
        "## 二、按场景家族分档统计（Block 粒度）",
        "",
        "| 场景家族 | Blocks | 均值分档 | dQoE [95% CI] | 胜率 | 显著优于(≥+0.05) | 微弱优于(+0.01~+0.05) | 持平(±0.01) | 持平+微弱优于 | 劣于(≤-0.01) | dVMAF | dDMR | dAge95 | 必传字节 | rxSuf |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    tier_cn = {"sig_better": "显著优于", "slight_better": "微弱优于", "tie": "持平", "worse": "劣于"}
    for fam in ordered_fams:
        fs = family_stats[fam]
        b = fs["blocks"]
        age_str = f"{b['dAge95_ms']:+.1f}ms" if b["dAge95_ms"] is not None else "n/a"
        md_lines.append(
            f"| {fs['label']} | {b['n']} | {tier_cn[b['tier']]} | "
            f"{b['dQoE']:+.4f} [{b['ci_lo']:+.4f}, {b['ci_hi']:+.4f}] | {b['win_pct']:.1f}% | "
            f"{b['sig_better_cnt']} ({b['sig_better_pct']:.1f}%) | {b['slight_better_cnt']} | {b['tie_cnt']} | "
            f"{b['tie_or_slight_cnt']} ({b['tie_or_slight_pct']:.1f}%) | "
            f"{b['worse_cnt']} ({b['worse_pct']:.1f}%) | {b['dVMAF']:+.2f} | "
            f"{b['dDMR_pp']:+.2f}pp | {age_str} | {b['base_pct']:+.1f}% | {b['rxSuf_pct']:.1f}% |"
        )

    md_lines += [
        "",
        "## 三、按场景家族归类汇总（按家族均值 ΔQoE）",
        "",
    ]
    for bucket_title, allowed in (
        ("1. 显著优于 Native 的场景家族（均值 ΔQoE ≥ +0.05）", ("sig_better",)),
        ("2. 持平或微弱优于 Native 的场景家族（-0.01 < 均值 ΔQoE < +0.05）", ("slight_better", "tie")),
        ("3. 劣于 Native 的场景家族（均值 ΔQoE ≤ -0.01）", ("worse",)),
    ):
        md_lines.append(f"### {bucket_title}")
        matched_fams = [f for f in ordered_fams if family_stats[f]["blocks"]["tier"] in allowed]
        if not matched_fams:
            md_lines.append("- （无）")
        else:
            sub_rows = [r for r in block_rows if r["family"] in matched_fams]
            sg = summarize_group(sub_rows)
            md_lines.append(
                f"- **合并统计**：{len(matched_fams)} 个家族 / {sg['n']} blocks，"
                f"`dQoE = {sg['dQoE']:+.4f} [{sg['ci_lo']:+.4f}, {sg['ci_hi']:+.4f}]`，"
                f"胜率 `{sg['win_pct']:.1f}%`，`dVMAF = {sg['dVMAF']:+.2f}`，`dDMR = {sg['dDMR_pp']:+.2f}pp`，"
                f"`dAge95 = {sg['dAge95_ms']:+.1f}ms`，`base = {sg['base_pct']:+.1f}%`，`rxSuf = {sg['rxSuf_pct']:.1f}%`。"
            )
            for fam in matched_fams:
                fs = family_stats[fam]
                b = fs["blocks"]
                md_lines.append(
                    f"  - **{fs['label']}**（N={b['n']}）：`dQoE={b['dQoE']:+.4f}`，"
                    f"胜率 `{b['win_pct']:.1f}%`，`dVMAF={b['dVMAF']:+.2f}`，`dDMR={b['dDMR_pp']:+.2f}pp`，"
                    f"显著优于 `{b['sig_better_cnt']}/{b['n']}`、持平+微弱优于 `{b['tie_or_slight_cnt']}/{b['n']}`、劣于 `{b['worse_cnt']}/{b['n']}`。"
                )
        md_lines.append("")

    md_lines += [
        "## 四、按网络动态性与带宽区间统计（72 条真实轨迹，N=216 blocks）",
        "",
        "| 子集 | Blocks | dQoE [95% CI] | 胜率 | 显著优于(≥+0.05) | 持平+微弱优于 | 劣于(≤-0.01) | dVMAF | dDMR | 必传字节 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rk, rv in regime_stats.items():
        md_lines.append(
            f"| {rk} | {rv['n']} | {rv['dQoE']:+.4f} [{rv['ci_lo']:+.4f}, {rv['ci_hi']:+.4f}] | "
            f"{rv['win_pct']:.1f}% | {rv['sig_better_cnt']} ({rv['sig_better_pct']:.1f}%) | "
            f"{rv['tie_or_slight_cnt']} ({rv['tie_or_slight_pct']:.1f}%) | "
            f"{rv['worse_cnt']} ({rv['worse_pct']:.1f}%) | {rv['dVMAF']:+.2f} | "
            f"{rv['dDMR_pp']:+.2f}pp | {rv['base_pct']:+.1f}% |"
        )

    n_tr = max(1, trace_tier_counts["n_traces"])
    md_lines += [
        "",
        f"## 五、独立轨迹粒度分档（K={trace_tier_counts['n_traces']} 条轨迹/场景，每条取跨视频/种子均值）",
        "",
        f"- **显著优于（≥+0.05）**：{trace_tier_counts['sig_better']} / {trace_tier_counts['n_traces']} ({100.0 * trace_tier_counts['sig_better'] / n_tr:.1f}%)",
        f"- **微弱优于（+0.01~+0.05）**：{trace_tier_counts['slight_better']} / {trace_tier_counts['n_traces']} ({100.0 * trace_tier_counts['slight_better'] / n_tr:.1f}%)",
        f"- **持平（±0.01）**：{trace_tier_counts['tie']} / {trace_tier_counts['n_traces']} ({100.0 * trace_tier_counts['tie'] / n_tr:.1f}%)",
        f"- **持平+微弱优于合计**：{trace_tier_counts['tie_or_slight']} / {trace_tier_counts['n_traces']} ({100.0 * trace_tier_counts['tie_or_slight'] / n_tr:.1f}%)",
        f"- **劣于（≤-0.01）**：{trace_tier_counts['worse']} / {trace_tier_counts['n_traces']} ({100.0 * trace_tier_counts['worse'] / n_tr:.1f}%)",
        "",
    ]
    report_md = "\n".join(md_lines)
    (out_root / f"report_{tag}.md").write_text(report_md)
    print(report_md, flush=True)
    return report_obj


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--splits", nargs="+", default=list(ALL_SPLITS), choices=list(ALL_SPLITS))
    parser.add_argument("--candidate", default="Sumi-MAE", choices=list(VALID_CANDIDATES))
    parser.add_argument("--baseline", default="Native-MAE", choices=list(VALID_BASELINES))
    parser.add_argument(
        "--extra-methods",
        nargs="*",
        default=[],
        choices=["Sumi-MAE", "Sumi", "Native-MAE", "Native-RiskAware"],
        help="Additional methods to execute in the same randomized GPU batch.",
    )
    parser.add_argument("--max-clean-enc-ms", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    out_root: Path = args.out.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    splits = tuple(args.splits)
    methods = tuple(dict.fromkeys([args.candidate, args.baseline, *args.extra_methods]))

    if not args.analyze_only:
        rng = random.Random(args.seed)
        all_jobs: list[dict[str, Any]] = []
        for sp in splits:
            blocks = bm.frozen_jobs(sp)
            rng.shuffle(blocks)
            for b in blocks:
                mlist = list(methods)
                rng.shuffle(mlist)
                for m in mlist:
                    spec = p2v.METHOD_SPECS[m]
                    j = dict(b)
                    j["profile"] = f"real_traces_{sp}"
                    j["method"] = m
                    j["runner"] = spec["runner"]
                    j["codec_key"] = spec["codec_key"]
                    all_jobs.append(j)

        def _folder(j: dict[str, Any]) -> Path:
            return out_root / j["split"] / j["group"] / j["method"]

        todo = [j for j in all_jobs if not (_folder(j) / "summary.json").is_file()]
        print(
            f"[real-traces] methods={methods} splits={splits} total_sessions={len(all_jobs)} todo={len(todo)}",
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
                prefix="real-traces-",
                cpu_workers=2,
            )

    analyze(out_root, splits, candidate=args.candidate, baseline=args.baseline)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
