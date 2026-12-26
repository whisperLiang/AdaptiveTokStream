"""Paired 150 ms Live Kernel-UDP Evaluation of Sumi vs Native-MAE & Native-RiskAware.

Compares strictly matched configurations on live Linux veth + tc/netem UDP:
  1. Native-MAE                (Monolithic DCVC-UF LD + USENIX NSDI '26 MAE rate control)
  2. Native-RiskAware          (Monolithic DCVC-UF LD + symmetric Cantelli/chain-NACK QP planner)
  3. Sumi                      (Primary Band-Interleaved L8 method: leaky-bucket phase-aware rate
                                control, parameter-free Cantelli + stateful P-frame chain-NACK
                                joint (QP, k_ref) planner, Little's-Law zero-queue unreliable
                                TIER_OPT scavenger with mandatory-first cancellation, zero-sync
                                Pass-1 overlap, self-tuning suffix coalescing, and FP16 display suffix)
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

DEFAULT_OUT = ROOT / "artifacts/bi_s1s5_experiment/rtc_eval_sumi"
DEFAULT_METHODS = (
    "Native-MAE",
    "Native-RiskAware",
    "Sumi",
)

METHOD_REF_STAGE = {
    "Native-MAE": 1,
    "Native-RiskAware": 1,
    "Sumi": 2,
}


def _family_prefix(block: dict[str, Any]) -> str:
    sc = str(block.get("scenario", ""))
    if sc.startswith("N") and len(sc) >= 2 and sc[1].isdigit():
        return sc[:2]
    return sc


def _regime(block: dict[str, Any]) -> str:
    fam = _family_prefix(block)
    if fam in ("N1", "N2", "N4"):
        return "clean_headroom (N1/N2/N4)"
    if fam in ("N3", "N5", "N6", "N7", "N8"):
        return "stressed_volatile (N3/N5-N8)"
    if fam == "wired_8mbps_15ms":
        return "high_headroom_8mbps"
    return "loss_exp5"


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
        n1 = next(b for b in main_b if _family_prefix(b) == "N1" and b["video"] == "ReadySteadyGo")
        n3 = next(b for b in main_b if _family_prefix(b) == "N3" and b["video"] == "ReadySteadyGo")
        return [n1, n3]

    if panel == "stratified24":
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


def extract_bi_metrics(folder: Path, method: str) -> dict[str, Any]:
    ref_s = METHOD_REF_STAGE.get(method, 5)
    s = json.loads((folder / "summary.json").read_bytes())
    tx = json.loads((folder / "sender/sender.json").read_bytes())
    rx = json.loads((folder / "receiver/receiver.json").read_bytes())

    ut = tx.get("unit_timings", [])
    enc_p = [
        (u["t_encode_end"] - u["t_encode_start"]) * 1000.0
        for u in ut
        if int(u.get("frame", u.get("fid", 0))) > 0
        and u.get("t_encode_end") is not None
        and u.get("t_encode_start") is not None
    ]
    qps = [
        float(u["qp"])
        for u in ut
        if int(u.get("frame", u.get("fid", 0))) > 0 and u.get("qp") is not None
    ]

    events = rx.get("events", [])
    pass1_units: set[int] = set()
    commit_units: set[int] = set()
    pass1_ms: list[float] = []
    pass2_ms: list[float] = []
    single_ms: list[float] = []
    render_counts_by_unit: Counter[int] = Counter()
    rendered_p = 0
    for ev in events:
        k = ev.get("kind")
        if k == "REFERENCE_COMMITTED":
            commit_units.add(int(ev["unit"]))
        elif k == "DECODE_DONE":
            uid = int(ev["unit"])
            if uid == 0:
                continue
            render = bool(ev.get("render", True))
            ms = float(ev.get("decode_ms", 0.0))
            if not render:
                pass1_units.add(uid)
                pass1_ms.append(ms)
            elif render:
                rendered_p += 1
                render_counts_by_unit[uid] += 1
                if uid in pass1_units:
                    pass2_ms.append(ms)
                else:
                    single_ms.append(ms)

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

    pb = rx.get("playback", [])
    rx_stage_counts: Counter[int] = Counter()
    ontime_p = 0
    for r in pb:
        uid = r.get("unit_id")
        if uid is None or int(uid) == 0 or int(r.get("reference_stage", 0)) <= 0 or r.get("missed"):
            continue
        if int(r.get("reference_stage", 0)) == 1 and int(r.get("stage", 0)) == 1 and not method.startswith("Native"):
            continue
        ontime_p += 1
        rx_stage_counts[int(r.get("stage", 0))] += 1

    denom_rx = max(1, ontime_p)
    pass3_rerenders = sum(max(0, c - 1) for c in render_counts_by_unit.values())
    tx_suf = round(100.0 * sum(v for k, v in tx_stage_counts.items() if k > ref_s) / n_tx_p, 1) if ref_s > 1 else 0.0
    rx_suf = round(100.0 * sum(v for k, v in rx_stage_counts.items() if k > ref_s) / denom_rx, 1) if ref_s > 1 else 0.0

    return {
        "qoe": float(s["qoe"]),
        "vmaf": float(s["mean_vmaf"]),
        "fps": float(s["playback_fps"]),
        "dmr": float(s["deadline_miss_rate"]),
        "sr": float(s["stall_ratio"]),
        "smooth_db": float(s.get("mean_quality_change_db", 0.0)),
        "age95": float(s["l_e2e_age_p95_ms"]) if s.get("l_e2e_age_p95_ms") is not None else None,
        "wire_kb": round(float(tx.get("udp_wire_bytes_sent", 0)) / 1000.0, 1),
        "cancelled_opt_kb": round(float(tx.get("udp_cancelled_opt_bytes", 0)) / 1000.0, 1),
        "mean_qp": round(float(np.mean(qps)), 2) if qps else None,
        "enc_p_ms": round(float(np.mean(enc_p)), 2) if enc_p else 0.0,
        "dec_single_ms": round(float(np.mean(single_ms)), 2) if single_ms else None,
        "dec_pass1_ms": round(float(np.mean(pass1_ms)), 2) if pass1_ms else None,
        "dec_pass2_ms": round(float(np.mean(pass2_ms)), 2) if pass2_ms else None,
        "overlap_pct": round(100.0 * len(pass2_ms) / max(1, rendered_p), 1),
        "wasted_p1": len(pass1_units - commit_units),
        "tx_suffix_pct": tx_suf,
        "rx_suffix_pct": rx_suf,
        "rx_stage_dist": {str(k): round(100.0 * v / denom_rx, 1) for k, v in sorted(rx_stage_counts.items())},
        "pass3_rerenders": pass3_rerenders,
        "audit_ok": bool(s.get("audit_zero_reads")),
    }


def summarize(title: str, records: list[dict[str, Any]], methods: tuple[str, ...]) -> dict[str, Any]:
    print(f"\n================ {title} (N={len(records)} blocks) ================", flush=True)
    out_m: dict[str, Any] = {}
    for m in methods:
        xs = [r["methods"][m] for r in records]
        p1s = [x["dec_pass1_ms"] for x in xs if x["dec_pass1_ms"] is not None]
        p2s = [x["dec_pass2_ms"] for x in xs if x["dec_pass2_ms"] is not None]
        sgs = [x["dec_single_ms"] for x in xs if x["dec_single_ms"] is not None]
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
            "enc_p_ms": round(float(np.mean([x["enc_p_ms"] for x in xs])), 2),
            "dec_single_ms": round(float(np.mean(sgs)), 2) if sgs else None,
            "dec_pass1_ms": round(float(np.mean(p1s)), 2) if p1s else None,
            "dec_pass2_ms": round(float(np.mean(p2s)), 2) if p2s else None,
            "overlap_pct": round(float(np.mean([x["overlap_pct"] for x in xs])), 1),
            "tx_suffix_pct": round(float(np.mean([x["tx_suffix_pct"] for x in xs])), 1),
            "rx_suffix_pct": round(float(np.mean([x["rx_suffix_pct"] for x in xs])), 1),
            "cancelled_kb": round(float(np.mean([x["cancelled_opt_kb"] for x in xs])), 1),
            "pass3_rerenders_total": int(sum(x["pass3_rerenders"] for x in xs)),
            "wasted_p1_total": int(sum(x["wasted_p1"] for x in xs)),
            "audit_all_ok": all(x["audit_ok"] for x in xs),
        }
        out_m[m] = row
        print(
            f"  {m:26s} | QoE={row['qoe']:+.4f} V={row['vmaf']:5.2f} FPS={row['fps']:5.2f} "
            f"DMR={100*row['dmr']:5.2f}% SR={100*row['sr']:5.2f}% Age95={row['age95']!s:>5s}ms | "
            f"QP={row['mean_qp']:4.1f} wire={row['wire_kb']:6.1f}kB enc={row['enc_p_ms']:4.1f}ms "
            f"ov={row['overlap_pct']:4.1f}% p2={row['dec_pass2_ms']!s:>4s}ms "
            f"txSuf={row['tx_suffix_pct']:4.1f}% rxSuf={row['rx_suffix_pct']:4.1f}% r3={row['pass3_rerenders_total']}",
            flush=True,
        )

    pairs: dict[str, Any] = {}
    pair_candidates = [
        ("Sumi - Native-MAE", "Sumi", "Native-MAE"),
        ("Sumi - Native-RiskAware", "Sumi", "Native-RiskAware"),
        ("Native-RiskAware - Native-MAE", "Native-RiskAware", "Native-MAE"),
    ]
    for lbl, m1, m0 in pair_candidates:
        if m1 in methods and m0 in methods:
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
                f"  PAIR {lbl:32s}: dQoE={ci['mean']:+.4f} [{ci['ci_lo']:+.4f}, {ci['ci_hi']:+.4f}] "
                f"win={100*ci['win_rate']:4.1f}% | dVMAF={np.mean(dv):+.3f} | dDMR={100*np.mean(ddmr):+.3f}pp",
                flush=True,
            )
    return {"methods": out_m, "pairs": pairs}


def load_blind24_blocks(video_map: dict[str, str], *, dedup: bool = True) -> list[dict[str, Any]]:
    if dedup:
        from benchmarks import run_bi_matched_eval as matched

        jobs = matched.frozen_jobs("blind24")
        blind_videos = ("Jockey", "Bosphorus", "HoneyBee")
        by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
        seen_sc: set[str] = set()
        for j in jobs:
            if j["scenario"] in seen_sc:
                continue
            seen_sc.add(j["scenario"])
            by_fam[_family_prefix(j)].append(j)
        blocks: list[dict[str, Any]] = []
        for fam in sorted(by_fam):
            for idx, j in enumerate(by_fam[fam]):
                vname = blind_videos[idx % len(blind_videos)]
                b = dict(j)
                b["video"] = vname
                b["video_path"] = video_map[vname]
                b["group"] = f"{b['scenario']}/{vname}"
                blocks.append(b)
        return blocks

    manifest = json.loads((ROOT / "artifacts/rtc_eval_v3_blind/blind24_manifest.json").read_bytes())
    blind_videos = ("Jockey", "Bosphorus", "HoneyBee")
    by_fam_m: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in manifest["traces"]:
        by_fam_m[t["scenario_family"]].append(t)
    blocks_m: list[dict[str, Any]] = []
    for fam in sorted(by_fam_m):
        for idx, t in enumerate(by_fam_m[fam]):
            vname = blind_videos[idx % len(blind_videos)]
            blocks_m.append({
                "profile": "bi_rtc_blind24",
                "split": "blind24",
                "scenario": t["trace_name"],
                "trace_path": str(Path(t["path"]).resolve()),
                "constant_mbps": float(t["mean_mbps"]),
                "initial_mbps": min(5.0, max(0.8, float(t["mean_mbps"]))),
                "delay_ms": 150,
                "rtt_ms": float(t["rtt_ms"]),
                "jitter_ms": float(t["jitter_ms"]),
                "queue_ms": 80.0,
                "loss_pct": 0.0,
                "burst_loss": None,
                "phase_offset_s": 0.0,
                "burst_cross_traffic": None,
                "video": vname,
                "video_path": video_map[vname],
                "group": f"{t['trace_name']}/{vname}",
            })
    return blocks_m


def load_8mbps_blocks(video_map: dict[str, str]) -> list[dict[str, Any]]:
    order = ("ReadySteadyGo", "Beauty", "mae_lecture", "Jockey", "Bosphorus", "HoneyBee")
    return [
        {
            "profile": "bi_rtc_8mbps",
            "split": "high_headroom_8mbps",
            "scenario": "wired_8mbps_15ms",
            "trace_path": None,
            "constant_mbps": 8.0,
            "initial_mbps": 6.0,
            "delay_ms": 150,
            "rtt_ms": 15.0,
            "jitter_ms": 1.0,
            "queue_ms": 80.0,
            "loss_pct": 0.0,
            "burst_loss": None,
            "phase_offset_s": 0.0,
            "burst_cross_traffic": None,
            "video": vname,
            "video_path": video_map[vname],
            "group": f"wired_8mbps_15ms/{vname}",
        }
        for vname in order
        if vname in video_map
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--panel",
        default="stratified24",
        choices=["smoke", "stratified24", "blind24_dedup", "blind24", "high_headroom_8mbps", "main24", "holdout24", "exp5"],
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    parser.add_argument("--max-clean-enc-ms", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=20261224)
    args = parser.parse_args()

    out_root = args.out / args.panel
    out_root.mkdir(parents=True, exist_ok=True)
    methods = tuple(args.methods)

    cohort = json.loads(p2v.COHORT_MANIFEST.read_bytes())["streaming_test"]
    if args.panel in ("blind24", "blind24_dedup"):
        target_vids = ("Jockey", "Bosphorus", "HoneyBee")
        video_map = {r["name"]: r["path"] for r in cohort if r["name"] in target_vids}
        blocks = load_blind24_blocks(video_map, dedup=(args.panel == "blind24_dedup"))
    elif args.panel == "high_headroom_8mbps":
        target_vids = ("ReadySteadyGo", "Beauty", "mae_lecture", "Jockey", "Bosphorus", "HoneyBee")
        video_map = {r["name"]: r["path"] for r in cohort if r["name"] in target_vids}
        blocks = load_8mbps_blocks(video_map)
    else:
        video_map = {r["name"]: r["path"] for r in cohort if r["name"] in v3ov.VIDEOS}
        blocks = select_blocks(args.panel)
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
            j["profile"] = f"bi_rtc_{args.panel}"
            j["method"] = m
            j["runner"] = spec["runner"]
            j["codec_key"] = spec.get("codec_key", spec.get("h264_kind"))
            all_jobs.append(j)

    def _folder(j: dict[str, Any]) -> Path:
        return out_root / j["split"] / j["group"] / j["method"]

    todo = [j for j in all_jobs if not (_folder(j) / "summary.json").is_file()]
    print(f"[bi_rtc eval] panel={args.panel} blocks={len(blocks)} methods={methods} total={len(all_jobs)} todo={len(todo)}", flush=True)

    v3ov.execute_todo_jobs(
        todo,
        folder_fn=_folder,
        videos=videos,
        cal_manifest=cal_manifest,
        max_clean_enc_ms=args.max_clean_enc_ms,
        prefix="bi-rtc-",
        cpu_workers=1,
    )

    records: list[dict[str, Any]] = []
    for b in blocks:
        records.append({
            "split": b["split"],
            "group": b["group"],
            "scenario": b["scenario"],
            "family": _family_prefix(b),
            "regime": _regime(b),
            "video": b["video"],
            "methods": {m: extract_bi_metrics(out_root / b["split"] / b["group"] / m, m) for m in methods},
        })

    report: dict[str, Any] = {
        "panel": args.panel,
        "methods": list(methods),
        "overall": summarize(f"OVERALL ({args.panel})", records, methods),
        "by_regime": {},
        "blocks": records,
    }
    by_reg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_reg[r["regime"]].append(r)
    for reg, rs in sorted(by_reg.items()):
        report["by_regime"][reg] = summarize(f"REGIME: {reg}", rs, methods)

    out_json = out_root / f"bi_rtc_{args.panel}_summary.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\nSaved Sumi live evaluation summary to {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
