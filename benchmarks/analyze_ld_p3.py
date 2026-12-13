"""Audit LD P3 TCP+UDP codec-by-transport sessions and compute matched statistical contrasts."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from functools import lru_cache
from itertools import groupby, pairwise
from pathlib import Path
from statistics import mean, median

from adaptivetokstream.backends.registry import BackendConfig, capabilities
from adaptivetokstream.estimator import StagePriorEstimator
from adaptivetokstream.profiling import write_csv
from adaptivetokstream.scheduler import AdaptiveScheduler, Policy, SendState
from benchmarks.analyze_dynamic_streaming import L2_DIR, _holm_adjust
from benchmarks.analyze_ld_p0 import exact_p, matched
from benchmarks.analyze_ld_p1 import STATE_FIELDS, check_shaping, digest, read
from benchmarks.analyze_ld_p2 import bootstrap_ci
from benchmarks.run_ld_p0 import ROOT
from benchmarks.run_ld_p3 import CONDITIONS, PHT_V2_PRIOR, SMOKE_CASES, config

# Three clean scientific contrast families:
# 1. Codec upgrade on TCP: v2 vs v1, v2 vs native
# 2. Transport upgrade (UDP vs TCP): ATS UDP vs TCP, Native UDP vs TCP
# 3. Head-to-head on Non-HOL UDP + overall P3 vs P2/TCP baselines
CODEC_CONTRASTS = (("tcp_p2_v2", "tcp_p2_v1"), ("tcp_p2_v2", "tcp_native"))
TRANSPORT_CONTRASTS = (("udp_ats_v2", "tcp_p2_v2"), ("udp_native", "tcp_native"))
PRIMARY_UDP_CONTRASTS = (
    ("udp_ats_v2", "udp_stage5_v2"),
    ("udp_ats_v2", "udp_native"),
    ("udp_ats_v2", "tcp_native"),
    ("udp_ats_v2", "tcp_p2_v1"),
)
ALL_CONTRASTS = CODEC_CONTRASTS + TRANSPORT_CONTRASTS + PRIMARY_UDP_CONTRASTS
DIFFERENCES = (
    "vmaf",
    "dmr_pp",
    "psnr",
    "wire_B",
    "retx_B",
    "fec_B",
    "decodes",
    "both_contribution",
    "left_only_contribution",
    "right_only_contribution",
    "neither_contribution",
)


@lru_cache
def prior_for(codec_key: str):
    if codec_key == "pht_ld_v2":
        path = PHT_V2_PRIOR
    elif codec_key == "pht_ld_v1":
        path = L2_DIR.parent / "calibration/pht_ld_l8/stage-prior.json"
    else:
        path = L2_DIR.parent / "calibration/native_ld/stage-prior.json"
    caps = capabilities(BackendConfig("pht_ld" if codec_key.startswith("pht") else "native_ld", layers=8 if codec_key.startswith("pht") else None))
    return StagePriorEstimator.load(path), caps


def replay_p3(job: dict, plans: list[dict], pb: list[dict]) -> dict[str, int]:
    if job["codec_key"] == "native_ld":
        return {"low_candidates": 0, "promoted": 0}
    prior, caps = prior_for(job["codec_key"])
    scheduler = AdaptiveScheduler(Policy.MPC, prior, prior, vod=False)
    is_stage5 = "stage5" in job["method"]
    promoted = 0
    for e in plans:
        qp, ref = prior.choose_encoding_plan(
            intra=False,
            count=1,
            budget_bytes=e["budget_bytes"],
            sustained_budget_bytes=e["sustained_budget_bytes"],
            candidates=caps.qp_candidates,
            reference_stage=caps.reference_stage,
            full=False,
            allow_dynamic_ref=not is_stage5,
            complexity_scale=e["complexity_scale"],
        )
        assert (qp, ref) == (e["qp"], e["reference_before_joint"])
        pred = None
        if job["joint_reference"] and ref < caps.reference_stage:
            state = SendState(**{k: e[k] for k in STATE_FIELDS})
            pred = scheduler.predict_reference(
                qp, ref, caps.reference_stage, state,
                deadline=e["deadline"], encode_s=e["inter_encode_s"], compact=job["compact_ld"],
            )
        assert (asdict(pred) if pred else None) == e["display_prediction"]
        assert (pred.reference if pred else ref) == e["reference_stage"]
        if ref < e["reference_stage"]:
            promoted += 1
    return {
        "low_candidates": sum(e["reference_before_joint"] < 5 for e in plans),
        "promoted": promoted,
    }


def audit_p3_session(root: Path, job: dict) -> tuple[dict, dict]:
    folder = root / job["group"] / job["method"]
    assert read(folder / "job.json") == job
    row = read(folder / "summary.json")
    tx = read(folder / "sender/sender.json")
    rx = read(folder / "receiver/receiver.json")
    net = read(folder / "net_ledger.json")

    for k, v in job.items():
        assert row[k] == v, (folder, k)
    assert tx["effective_config"] == config(job).to_dict()
    assert tx["max_units"] == rx["max_units"]
    assert row["audit_zero_reads"] and net["tx_rc"] == net["rx_rc"] == 0
    assert all(
        rx[k] == 0
        for k in ("decoder_source_pixel_reads", "sender_token_reads", "sender_reference_tensor_reads")
    )
    if job["transport"] == "tcp":
        for key in ("forward_application_bytes", "reverse_application_bytes", "codec_payload_bytes"):
            assert tx[key] == rx[key], (folder, key)
    else:
        assert tx["transport"] == rx["transport"] == "udp"
        assert tx["udp_wire_bytes_sent"] >= rx["udp_wire_bytes_received"] > 0
        assert net["veth0_tx_bytes"] >= rx["udp_wire_bytes_received"]

    check_shaping(job, net["link_changes"])

    pb = rx["playback"]
    assert len(pb) == len(row["vmaf_per_frame"]) == row["frames"] == 300
    assert sum(not p["missed"] for p in pb) == row["on_time_frames"]
    assert [p["missed"] for p in pb] == row["missed_per_frame"]
    assert abs(mean(row["vmaf_per_frame"]) - row["mean_vmaf"]) <= 0.00101

    events = defaultdict(list)
    for e in tx["events"]:
        events[e["kind"]].append(e)
    plans = {e["unit"]: e for e in events["ENCODING_PLAN"]}
    starts = events["ENCODE_START"]
    assert list(plans) == [e["unit"] for e in starts]
    inter = [e for e in plans.values() if not e["intra"]]
    rep_stats = replay_p3(job, inter, pb)

    arrivals = defaultdict(list)
    rx_counts = Counter()
    decs_by_unit = defaultdict(list)
    for e in rx["events"]:
        rx_counts[e["kind"]] += 1
        if e["kind"] == "PACKET_ARRIVED":
            arrivals[e["unit"]].append(e)
        elif e["kind"] == "DECODE_DONE":
            decs_by_unit[e["unit"]].append(e["stage"])

    is_native = job["codec_key"] == "native_ld"
    shown_partial = [
        k for k, p in plans.items() if not is_native and not p["intra"] and 0 < pb[k]["stage"] < p["reference_stage"]
    ]
    ref_late = []
    for k in shown_partial:
        ref_t = next((e["time"] for e in arrivals[k] if e["stage"] >= plans[k]["reference_stage"]), None)
        if ref_t is None or ref_t > pb[k]["deadline"]:
            ref_late.append(k)
    pipelined_s5 = [
        k
        for k, stages in decs_by_unit.items()
        if not is_native and not plans[k]["intra"]
        and len(stages) > 1 and stages[0] < plans[k]["reference_stage"]
        and not pb[k]["missed"] and pb[k]["stage"] >= plans[k]["reference_stage"]
    ]

    arr_times = [e["time"] for e in rx["events"] if e["kind"] == "PACKET_ARRIVED"]
    gap, end = max(((y - x, y) for x, y in pairwise(arr_times)), default=(0.0, 0.0))
    resume = next((p for p in pb if p["displayed_at"] >= end and not p["missed"]), None)
    spans = [list(g) for missed, g in groupby(pb, lambda p: p["missed"]) if missed]

    wire_b = tx["udp_wire_bytes_sent"] if job["transport"] == "udp" else tx["forward_application_bytes"]
    retx_b = tx["udp_retrans_bytes"] if job["transport"] == "udp" else row["b_rtx_bytes"]
    fec_b = tx.get("udp_fec_bytes_sent", 0)
    fec_rec = rx.get("udp_fec_recovered_packets", 0)

    rec = {
        **{k: job[k] for k in ("group", "case", "video", "trace", "rep", "method", "codec_key", "transport", "delay_ms")},
        "vmaf": row["mean_vmaf"],
        "dmr_pp": (300 - row["on_time_frames"]) / 3.0,
        "psnr": row["mean_psnr_db"],
        "ontime": row["on_time_frames"],
        "wire_B": wire_b,
        "veth0_tx_B": net["veth0_tx_bytes"],
        "tc_drops": net["tc_dropped_packets"],
        "retx_B": retx_b,
        "fec_B": fec_b,
        "fec_recovered": fec_rec,
        "purged_B": tx.get("udp_abandoned_purged_bytes", 0),
        "packets": rx_counts["PACKET_ARRIVED"],
        "decodes": rx_counts["DECODE_START"],
        "shown_partial": len(shown_partial),
        "ref_late": len(ref_late),
        "pipelined_stage5": len(pipelined_s5),
        "deferred_intra": len(events["DEFER_PERIODIC_INTRA"]),
        "jumps": len(events["CATCH_UP_INTRA"]),
        "longest_miss": max(map(len, spans), default=0),
        "gap_ms": 1000.0 * gap,
        "resume_ms": (resume["displayed_at"] - end) * 1000.0 if resume else None,
        "p_qp16": sum(e["qp"] == 16 for e in inter),
        "p_qp32": sum(e["qp"] == 32 for e in inter),
        "p_qp48": sum(e["qp"] == 48 for e in inter),
        "p_qp63": sum(e["qp"] == 63 for e in inter),
        **rep_stats,
    }
    return row, rec


def contrast(rows: dict, records: dict, left: str, right: str) -> dict:
    res = matched(rows, left, right)
    for k in ("psnr", "wire_B", "retx_B", "fec_B", "decodes", "ontime", "shown_partial", "ref_late", "pipelined_stage5"):
        res[k] = records[left][k] - records[right][k]
    return res


def summarize(pairs: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    cases = {p["case"] for p in pairs}
    loss_cases = {"loss5_150", "loss10_200", "loss5_400"}
    has_loss = bool(cases & loss_cases)
    for p in pairs:
        key = (p["left"], p["right"])
        groups[(p["case"], *key)].append(p)
        if has_loss and p["case"] in loss_cases:
            groups[("loss_pooled", *key)].append(p)
        groups[("panel", *key)].append(p)

    out = []
    for (case, left, right), g in sorted(groups.items()):
        diffs = [p["vmaf"] for p in g]
        dmrs = [p["dmr_pp"] for p in g]
        ci_low, ci_high = bootstrap_ci(diffs)
        dmr_low, dmr_high = bootstrap_ci(dmrs)
        row = {
            "case": case, "left": left, "right": right, "n": len(g),
            "win": sum(x > 0 for x in diffs), "tie": sum(x == 0 for x in diffs), "loss": sum(x < 0 for x in diffs),
            "ci_low": ci_low, "ci_high": ci_high,
            "dmr_ci_low": dmr_low, "dmr_ci_high": dmr_high,
            **{k: mean(p[k] for p in g) for k in DIFFERENCES},
        }
        if case in ("panel", "loss_pooled"):
            row["p_raw"] = exact_p(diffs)
        out.append(row)

    for scope in ("panel", "loss_pooled"):
        for family_pairs in (CODEC_CONTRASTS, TRANSPORT_CONTRASTS, PRIMARY_UDP_CONTRASTS):
            fam = [r for r in out if r["case"] == scope and (r["left"], r["right"]) in family_pairs and "p_raw" in r]
            if fam:
                for r, p in zip(fam, _holm_adjust([r["p_raw"] for r in fam]), strict=True):
                    r["p_holm"] = p
    return out


def analyze(root: Path, *, preview: bool = False):
    plan = read(root / "plan.json")
    for k, h in plan["hashes"].items():
        assert digest(ROOT / k) == h, k
    by_group = defaultdict(list)
    for job in plan["jobs"]:
        by_group[job["group"]].append(job)
    cells = {(g[0]["case"], g[0]["rep"]) for g in by_group.values()}
    repeats = max(rep for _, rep in cells)
    present_cases = {case for case, _ in cells}
    assert present_cases in ({c[0] for c in CONDITIONS}, set(SMOKE_CASES)), present_cases
    assert cells == {(case, rep) for case in present_cases for rep in range(1, repeats + 1)}

    sessions, pairs = [], []
    for group, jobs in by_group.items():
        if preview and not all((root / group / j["method"] / "summary.json").is_file() for j in jobs):
            continue
        rows, records = {}, {}
        for j in jobs:
            rows[j["method"]], records[j["method"]] = audit_p3_session(root, j)
            sessions.append(records[j["method"]])
        pairs.extend(contrast(rows, records, left, right) for left, right in ALL_CONTRASTS)

    grouped = defaultdict(list)
    for r in sessions:
        grouped[(r["case"], r["method"])].append(r)
    means = []
    for (case, method), g in sorted(grouped.items()):
        avg = {
            k: mean(r[k] for r in g)
            for k, v in g[0].items()
            if isinstance(v, (int, float)) and k not in ("rep", "resume_ms")
        }
        resumed = [r["resume_ms"] for r in g if r["resume_ms"] is not None]
        means.append({
            "case": case, "method": method, "n": len(g), **avg,
            "median_resume_ms": median(resumed) if resumed else None,
        })
    contrasts = summarize(pairs)

    if not preview:
        assert len(sessions) == len(plan["jobs"]) == len(list(root.rglob("summary.json")))
        assert not list(root.rglob("reconstruction.nut"))
        for name, rs in (("sessions", sessions), ("means", means), ("pairs", pairs), ("contrasts", contrasts)):
            write_csv(root / f"{name}.csv", rs)
        files = sorted(p for p in root.rglob("*") if p.is_file() and p.name != "checksums.sha256")
        (root / "checksums.sha256").write_text("".join(f"{digest(p)}  {p.relative_to(root)}\n" for p in files))

    print(f"{len(sessions)} sessions, {len(pairs)} paired comparisons")
    for r in means:
        print(
            f"{r['case']:11s} {r['method']:14s} n={int(r['n'])} "
            f"vmaf={r['vmaf']:5.2f} dmr={r['dmr_pp']:5.2f}% psnr={r['psnr']:5.2f} "
            f"wire={r['wire_B']/1000:6.1f}kB fecRec={r['fec_recovered']:4.1f} "
            f"dec={r['decodes']:5.1f} pt={r['shown_partial']:4.2f}/{r['ref_late']:4.2f}/pp={r['pipelined_stage5']:4.2f}"
        )
    return sessions, means, pairs, contrasts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    analyze(args.root, preview=args.preview)


if __name__ == "__main__":
    main()
