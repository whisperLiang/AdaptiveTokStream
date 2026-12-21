"""Paired 150 ms live kernel-UDP comparison: PHT_v3_k5_AdaptiveSuffix vs PHT_v3_k5_Overlap (+ Native+).

Supports:
  - --panel smoke        (2 blocks: N1 wired + N3 congested, ~1-2 min live verification)
  - --panel stratified24 (24 blocks across all 8 trace families N1..N8 + exp5 random/GE loss)
  - --panel main24 / holdout24 / exp5 (canonical splits from canonical_198_blocks.json)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmarks import run_level2_kernel_tcp_suite as suite
from benchmarks import run_rtc_phase2_verify as p2v
from benchmarks import run_rtc_v3_overlap_eval as v3ov

DEFAULT_OUT = ROOT / "artifacts/rtc_eval_adaptive_suffix"
DEFAULT_METHODS = (
    "PHT_v3_k5_Overlap",
    "PHT_v3_k5_AdaptiveSuffix",
    "Native_Dynamic_QP_Plus",
)


def _family_prefix(block: dict[str, Any]) -> str:
    sc = str(block.get("scenario", ""))
    if sc.startswith("N") and len(sc) >= 2 and sc[1].isdigit():
        return sc[:2]
    return sc


def select_blocks(panel: str) -> list[dict[str, Any]]:
    manifest = json.loads(v3ov.CANONICAL_MANIFEST.read_bytes())
    if panel in ("main24", "holdout24", "exp5"):
        blocks = list(manifest[panel])
        for b in blocks:
            b["split"] = panel
        return blocks

    main_b = [{**b, "split": "main24"} for b in manifest["main24"]]
    hold_b = [{**b, "split": "holdout24"} for b in manifest["holdout24"]]
    exp5_b = [{**b, "split": "exp5"} for b in manifest["exp5"]]
    real_all = [*main_b, *hold_b]

    if panel == "smoke":
        # 1 clean wired N1 block + 1 congested wireless N3 block (ReadySteadyGo)
        n1 = next(b for b in main_b if _family_prefix(b) == "N1" and b["video"] == "ReadySteadyGo")
        n3 = next(b for b in main_b if _family_prefix(b) == "N3" and b["video"] == "ReadySteadyGo")
        return [n1, n3]

    if panel == "stratified24":
        # 24 strictly representative blocks covering:
        #   - Healthy/Clean links (9 blocks): N1 (3 vids), N2 (3 vids), N4 (3 vids)
        #   - Volatile/Congested links (11 blocks): N3 (3 vids), N5 (2 vids), N6 (2 vids), N7 (2 vids), N8 (2 vids)
        #   - Loss links exp5 (4 blocks): rand_loss_0p1pct (1), rand_loss_1pct (1), rand_loss_5pct (1), ge_burst_mod (1)
        picked: list[dict[str, Any]] = []
        fam_targets = {
            "N1": ("ReadySteadyGo", "Beauty", "mae_lecture"),
            "N2": ("ReadySteadyGo", "Beauty", "mae_lecture"),
            "N4": ("ReadySteadyGo", "Beauty", "mae_lecture"),
            "N3": ("ReadySteadyGo", "Beauty", "mae_lecture"),
            "N5": ("ReadySteadyGo", "Beauty"),
            "N6": ("ReadySteadyGo", "Beauty"),
            "N7": ("ReadySteadyGo", "mae_lecture"),
            "N8": ("ReadySteadyGo", "mae_lecture"),
        }
        for fam, vids in fam_targets.items():
            cand = [b for b in real_all if _family_prefix(b) == fam]
            # Pick distinct traces across videos when possible
            seen_sc: set[str] = set()
            for v in vids:
                hit = next((b for b in cand if b["video"] == v and b["scenario"] not in seen_sc), None)
                if hit is None:
                    hit = next(b for b in cand if b["video"] == v)
                seen_sc.add(hit["scenario"])
                picked.append(hit)
        for sc, v in (
            ("rand_loss_0p1pct", "ReadySteadyGo"),
            ("rand_loss_1pct", "Beauty"),
            ("rand_loss_5pct", "ReadySteadyGo"),
            ("ge_burst_mod", "mae_lecture"),
        ):
            picked.append(next(b for b in exp5_b if b["scenario"] == sc and b["video"] == v))
        return picked

    raise ValueError(f"Unknown panel: {panel}")


def extract_suffix_metrics(folder: Path) -> dict[str, Any]:
    base = v3ov.extract_metrics(folder)
    tx = json.loads((folder / "sender/sender.json").read_bytes())
    rx = json.loads((folder / "receiver/receiver.json").read_bytes())

    # Sender-side suffix admission stats from PACKET_ENQUEUED events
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

    # Receiver-side displayed stage distribution and Pass-3 re-render check
    pb = rx.get("playback", [])
    rx_stage_counts: Counter[int] = Counter()
    ontime_p = 0
    for r in pb:
        uid = r.get("unit_id")
        if uid is None or int(uid) == 0:
            continue
        if int(r.get("reference_stage", 0)) <= 0 or r.get("missed"):
            continue
        # Exclude periodic I-frames (stage==1 and reference_stage==1)
        if int(r.get("reference_stage", 0)) == 1 and int(r.get("stage", 0)) == 1:
            continue
        ontime_p += 1
        rx_stage_counts[int(r.get("stage", 0))] += 1

    render_counts_by_unit: Counter[int] = Counter()
    for ev in rx.get("events", []):
        if ev.get("kind") == "DECODE_DONE" and bool(ev.get("render", True)):
            uid = int(ev["unit"])
            if uid > 0:
                render_counts_by_unit[uid] += 1
    pass3_rerenders = sum(max(0, c - 1) for c in render_counts_by_unit.values())

    denom_rx = max(1, ontime_p)
    base.update({
        "tx_suffix_pct": round(100.0 * sum(v for k, v in tx_stage_counts.items() if k > 5) / n_tx_p, 1),
        "tx_s6_cnt": int(tx_stage_counts.get(6, 0)),
        "tx_s7_cnt": int(tx_stage_counts.get(7, 0)),
        "tx_s8_cnt": int(tx_stage_counts.get(8, 0)),
        "rx_ontime_p": ontime_p,
        "rx_s5_pct": round(100.0 * rx_stage_counts.get(5, 0) / denom_rx, 1),
        "rx_s6_pct": round(100.0 * rx_stage_counts.get(6, 0) / denom_rx, 1),
        "rx_s7_pct": round(100.0 * rx_stage_counts.get(7, 0) / denom_rx, 1),
        "rx_s8_pct": round(100.0 * rx_stage_counts.get(8, 0) / denom_rx, 1),
        "rx_suffix_pct": round(100.0 * sum(v for k, v in rx_stage_counts.items() if k > 5) / denom_rx, 1),
        "pass3_rerenders": pass3_rerenders,
    })
    return base


def _regime(block: dict[str, Any]) -> str:
    fam = _family_prefix(block)
    if fam in ("N1", "N2", "N4"):
        return "clean_headroom (N1/N2/N4)"
    if fam in ("N3", "N5", "N6", "N7", "N8"):
        return "stressed_volatile (N3/N5-N8)"
    return "loss_exp5"


def print_summary(title: str, records: list[dict[str, Any]], methods: tuple[str, ...]) -> dict[str, Any]:
    print(f"\n================ {title} (N={len(records)} blocks) ================", flush=True)
    summary_m: dict[str, Any] = {}
    for m in methods:
        xs = [r["methods"][m] for r in records]
        p2s = [x["dec_pass2_ms"] for x in xs if x["dec_pass2_ms"] is not None]
        ages = [x["age95"] for x in xs if x["age95"] is not None]
        row = {
            "qoe": round(float(np.mean([x["qoe"] for x in xs])), 4),
            "vmaf": round(float(np.mean([x["vmaf"] for x in xs])), 2),
            "fps": round(float(np.mean([x["fps"] for x in xs])), 2),
            "dmr": round(float(np.mean([x["dmr"] for x in xs])), 4),
            "sr": round(float(np.mean([x["sr"] for x in xs])), 4),
            "smooth_db": round(float(np.mean([x["smooth_db"] for x in xs])), 3),
            "age95": round(float(np.mean(ages)), 1) if ages else None,
            "wire_kb": round(float(np.mean([x["wire_kb"] for x in xs])), 1),
            "mean_qp": round(float(np.mean([x["mean_qp"] for x in xs if x["mean_qp"] is not None])), 2),
            "dec_pass2_ms": round(float(np.mean(p2s)), 2) if p2s else None,
            "overlap_pct": round(float(np.mean([x["overlap_pct"] for x in xs])), 1),
            "tx_suffix_pct": round(float(np.mean([x["tx_suffix_pct"] for x in xs])), 1),
            "rx_suffix_pct": round(float(np.mean([x["rx_suffix_pct"] for x in xs])), 1),
            "rx_s6_pct": round(float(np.mean([x["rx_s6_pct"] for x in xs])), 1),
            "rx_s7_pct": round(float(np.mean([x["rx_s7_pct"] for x in xs])), 1),
            "rx_s8_pct": round(float(np.mean([x["rx_s8_pct"] for x in xs])), 1),
            "cancelled_kb": round(float(np.mean([x["cancelled_opt_kb"] for x in xs])), 1),
            "pass3_rerenders_total": int(sum(x["pass3_rerenders"] for x in xs)),
            "wasted_p1_total": int(sum(x["wasted_p1"] for x in xs)),
            "audit_all_ok": all(x["audit_ok"] for x in xs),
        }
        summary_m[m] = row
        print(
            f"  {m:26s} | QoE={row['qoe']:+.4f} V={row['vmaf']:5.2f} DMR={100*row['dmr']:5.2f}% "
            f"SR={100*row['sr']:5.2f}% Age95={row['age95']!s:>5s}ms | "
            f"txS6+={row['tx_suffix_pct']:4.1f}% rxS6+={row['rx_suffix_pct']:4.1f}% "
            f"(S6={row['rx_s6_pct']:4.1f} S7={row['rx_s7_pct']:3.1f} S8={row['rx_s8_pct']:4.1f}) "
            f"p2={row['dec_pass2_ms']!s:>4s}ms r3={row['pass3_rerenders_total']} "
            f"canc={row['cancelled_kb']:4.1f}KB audit={row['audit_all_ok']}",
            flush=True,
        )

    pairs: dict[str, Any] = {}
    if "PHT_v3_k5_AdaptiveSuffix" in methods and "PHT_v3_k5_Overlap" in methods:
        pair_defs = [("AdaptiveSuffix - Overlap(S5)", "PHT_v3_k5_AdaptiveSuffix", "PHT_v3_k5_Overlap")]
        if "Native_Dynamic_QP_Plus" in methods:
            pair_defs.append(("AdaptiveSuffix - Native+", "PHT_v3_k5_AdaptiveSuffix", "Native_Dynamic_QP_Plus"))
            pair_defs.append(("Overlap(S5) - Native+", "PHT_v3_k5_Overlap", "Native_Dynamic_QP_Plus"))
        for lbl, m1, m0 in pair_defs:
            dq = [r["methods"][m1]["qoe"] - r["methods"][m0]["qoe"] for r in records]
            dv = [r["methods"][m1]["vmaf"] - r["methods"][m0]["vmaf"] for r in records]
            ddmr = [r["methods"][m1]["dmr"] - r["methods"][m0]["dmr"] for r in records]
            ci = v3ov.boot_ci(dq)
            pairs[lbl] = {
                "delta_qoe": ci,
                "delta_vmaf": round(float(np.mean(dv)), 3),
                "delta_dmr_pp": round(100.0 * float(np.mean(ddmr)), 3),
            }
            print(
                f"  PAIR {lbl:30s}: dQoE={ci['mean']:+.4f} [{ci['ci_lo']:+.4f}, {ci['ci_hi']:+.4f}] "
                f"win={100*ci['win_rate']:4.1f}% | dVMAF={np.mean(dv):+.3f} | dDMR={100*np.mean(ddmr):+.3f}pp",
                flush=True,
            )
    return {"methods": summary_m, "pairs": pairs}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", default="stratified24", choices=["smoke", "stratified24", "main24", "holdout24", "exp5"])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    parser.add_argument("--max-clean-enc-ms", type=float, default=27.5)
    parser.add_argument("--seed", type=int, default=20261221)
    args = parser.parse_args()

    out_root = args.out / args.panel
    out_root.mkdir(parents=True, exist_ok=True)
    methods = tuple(args.methods)

    blocks = select_blocks(args.panel)
    cohort = json.loads(p2v.COHORT_MANIFEST.read_bytes())["streaming_test"]
    video_map = {r["name"]: r["path"] for r in cohort if r["name"] in v3ov.VIDEOS}
    videos = {k: suite.read_prepared(Path(p)) for k, p in video_map.items()}
    cal_manifest = json.loads(p2v.FROZEN_CAL_MANIFEST.read_bytes())

    rng = random.Random(args.seed)
    order = list(blocks)
    rng.shuffle(order)
    all_jobs: list[dict[str, Any]] = []
    for base_job in order:
        mlist = list(methods)
        rng.shuffle(mlist)
        for m in mlist:
            spec = p2v.METHOD_SPECS[m]
            j = dict(base_job)
            j["profile"] = f"adaptive_suffix_{args.panel}"
            j["method"] = m
            j["runner"] = spec["runner"]
            j["codec_key"] = spec.get("codec_key", spec.get("h264_kind"))
            all_jobs.append(j)

    def _folder(j: dict[str, Any]) -> Path:
        return out_root / j["split"] / j["group"] / j["method"]

    todo = [j for j in all_jobs if not (_folder(j) / "summary.json").is_file()]
    print(f"[adaptive_suffix eval] panel={args.panel} blocks={len(blocks)} methods={methods} total={len(all_jobs)} todo={len(todo)}", flush=True)

    v3ov.execute_todo_jobs(
        todo,
        folder_fn=_folder,
        videos=videos,
        cal_manifest=cal_manifest,
        max_clean_enc_ms=args.max_clean_enc_ms,
        prefix="asuf-",
        cpu_workers=1,
    )

    records: list[dict[str, Any]] = []
    for b in blocks:
        rec = {
            "split": b["split"],
            "group": b["group"],
            "scenario": b["scenario"],
            "family": _family_prefix(b),
            "regime": _regime(b),
            "video": b["video"],
            "methods": {m: extract_suffix_metrics(out_root / b["split"] / b["group"] / m) for m in methods},
        }
        records.append(rec)

    report: dict[str, Any] = {
        "panel": args.panel,
        "methods": list(methods),
        "overall": print_summary(f"OVERALL ({args.panel})", records, methods),
        "by_regime": {},
        "by_family": {},
        "blocks": records,
    }
    by_reg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_reg[r["regime"]].append(r)
        by_fam[r["family"]].append(r)
    for reg, rs in sorted(by_reg.items()):
        report["by_regime"][reg] = print_summary(f"REGIME: {reg}", rs, methods)
    print("\n--- Per-Family Breakdown ---", flush=True)
    for fam, rs in sorted(by_fam.items()):
        ov_q = float(np.mean([r["methods"]["PHT_v3_k5_Overlap"]["qoe"] for r in rs]))
        as_q = float(np.mean([r["methods"]["PHT_v3_k5_AdaptiveSuffix"]["qoe"] for r in rs]))
        ov_v = float(np.mean([r["methods"]["PHT_v3_k5_Overlap"]["vmaf"] for r in rs]))
        as_v = float(np.mean([r["methods"]["PHT_v3_k5_AdaptiveSuffix"]["vmaf"] for r in rs]))
        tx_p = float(np.mean([r["methods"]["PHT_v3_k5_AdaptiveSuffix"]["tx_suffix_pct"] for r in rs]))
        rx_p = float(np.mean([r["methods"]["PHT_v3_k5_AdaptiveSuffix"]["rx_suffix_pct"] for r in rs]))
        as_dmr = 100.0 * float(np.mean([r["methods"]["PHT_v3_k5_AdaptiveSuffix"]["dmr"] for r in rs]))
        ov_dmr = 100.0 * float(np.mean([r["methods"]["PHT_v3_k5_Overlap"]["dmr"] for r in rs]))
        report["by_family"][fam] = {
            "n": len(rs), "dQoE": round(as_q - ov_q, 4), "dVMAF": round(as_v - ov_v, 3),
            "dDMR_pp": round(as_dmr - ov_dmr, 3), "tx_suffix_pct": round(tx_p, 1), "rx_suffix_pct": round(rx_p, 1),
        }
        print(
            f"  {fam:18s} (N={len(rs):2d}) | dQoE={as_q-ov_q:+.4f} dVMAF={as_v-ov_v:+.3f} "
            f"dDMR={as_dmr-ov_dmr:+.2f}pp | txS6+={tx_p:4.1f}% rxS6+={rx_p:4.1f}%",
            flush=True,
        )

    out_json = out_root / f"adaptive_suffix_{args.panel}_summary.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\nSaved summary to {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
