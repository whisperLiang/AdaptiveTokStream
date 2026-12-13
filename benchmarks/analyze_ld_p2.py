"""Audit LD P2 sessions, replay decisions, and summarize matched paired comparisons."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median

import numpy as np

from adaptivetokstream.profiling import write_csv
from adaptivetokstream.scheduler import AdaptiveScheduler, Policy, SendState
from benchmarks.analyze_dynamic_streaming import _holm_adjust
from benchmarks.analyze_ld_p0 import SEED, audit, exact_p, ld_calibration, matched
from benchmarks.analyze_ld_p1 import STATE_FIELDS, check_shaping, digest, read
from benchmarks.run_ld_p0 import ROOT, config
from benchmarks.run_ld_p2 import CONDITIONS, SMOKE_CASES

PRIMARY = (("p2", "p1_defer"), ("p2", "stage5"), ("p2", "native"))
ABLATIONS = (("p1_defer", "p1"), ("stage5", "stage5_nodefer"), ("p2", "p1"))
DIFFERENCES = (
    "vmaf",
    "dmr_pp",
    "fwd_B",
    "rev_B",
    "forward_metadata_B",
    "total_B",
    "retx_B",
    "packets",
    "decodes",
    "both_contribution",
    "left_only_contribution",
    "right_only_contribution",
    "neither_contribution",
)
BOOTSTRAP_SAMPLES = 20_000


def bootstrap_ci(values, *, samples=BOOTSTRAP_SAMPLES, seed=SEED):
    arr = np.asarray(values, dtype=float)
    if len(arr) <= 1:
        v = float(arr[0]) if len(arr) == 1 else 0.0
        return [v, v]
    draws = np.random.default_rng(seed).choice(arr, size=(samples, len(arr)))
    return [float(x) for x in np.percentile(draws.mean(axis=1), [2.5, 97.5])]


def replay(job, plans, pb):
    prior, caps = ld_calibration()
    scheduler = AdaptiveScheduler(Policy.MPC, prior, prior, vod=False)
    promoted = []
    predicted = []
    is_native = job["method"].startswith("native")
    is_stage5 = job["method"].startswith("stage5")
    if not is_native:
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
                    qp,
                    ref,
                    caps.reference_stage,
                    state,
                    deadline=e["deadline"],
                    encode_s=e["inter_encode_s"],
                    compact=job["compact_ld"],
                )
            assert (asdict(pred) if pred else None) == e["display_prediction"]
            assert (pred.reference if pred else ref) == e["reference_stage"]
            if pred:
                predicted.append(e)
            if ref < e["reference_stage"]:
                promoted.append(e)
    return {
        "low_candidates": sum(e["reference_before_joint"] < 5 for e in plans)
        if not is_native
        else 0,
        "predicted": len(predicted),
        "promoted": len(promoted),
        "promoted_visible": sum(not pb[e["unit"]]["missed"] for e in promoted),
        "promoted_visible5": sum(pb[e["unit"]]["stage"] == 5 for e in promoted),
        "predicted_display_hit": sum(
            pb[e["unit"]]["stage"] == e["display_prediction"]["display"] for e in predicted
        ),
    }


def delivery_diagnostics(job, tx, rx):
    plans = {e["unit"]: e for e in tx["events"] if e["kind"] == "ENCODING_PLAN"}
    arrivals = defaultdict(list)
    for e in rx["events"]:
        if e["kind"] == "PACKET_ARRIVED":
            arrivals[e["unit"]].append(e)
    pb = rx["playback"]
    is_native = job["method"].startswith("native")
    first_partial = [
        k
        for k, evs in arrivals.items()
        if not is_native and not plans[k]["intra"] and 0 < evs[0]["stage"] < plans[k]["reference_stage"]
    ]
    shown_partial = [
        k
        for k, p in plans.items()
        if not is_native and not p["intra"] and 0 < pb[k]["stage"] < p["reference_stage"]
    ]
    ref_late = []
    for k in shown_partial:
        ref_t = next(
            (e["time"] for e in arrivals[k] if e["stage"] >= plans[k]["reference_stage"]),
            None,
        )
        if ref_t is None or ref_t > pb[k]["deadline"]:
            ref_late.append(k)
    rx_counts = Counter(e["kind"] for e in rx["events"])
    decs_by_unit = defaultdict(list)
    for e in rx["events"]:
        if e["kind"] == "DECODE_DONE":
            decs_by_unit[e["unit"]].append(e["stage"])
    pipelined_stage5 = [
        k
        for k, stages in decs_by_unit.items()
        if not is_native
        and not plans[k]["intra"]
        and len(stages) > 1
        and stages[0] < plans[k]["reference_stage"]
        and not pb[k]["missed"]
        and pb[k]["stage"] >= plans[k]["reference_stage"]
    ]
    splits = Counter(
        e["split_reason"]
        for e in tx["events"]
        if e["kind"] == "PACKET_ENQUEUED" and "split_reason" in e
    )
    if not job["selective_prefix_split"]:
        assert not splits, (job, splits)
    defers = [e for e in tx["events"] if e["kind"] == "DEFER_PERIODIC_INTRA"]
    if not job["defer_periodic_intra"]:
        assert not defers, (job, len(defers))
    catchup_targets = {e["to_frame"] for e in tx["events"] if e["kind"] == "CATCH_UP_INTRA"}
    miss_intra_0 = int(pb[0]["missed"])
    miss_catchup = sum(
        1 for k, p in plans.items() if p["intra"] and k in catchup_targets and pb[k]["missed"]
    )
    miss_periodic = sum(
        1
        for k, p in plans.items()
        if p["intra"] and k != 0 and k not in catchup_targets and pb[k]["missed"]
    )
    out = {
        "packets": rx_counts["PACKET_ARRIVED"],
        "decodes": rx_counts["DECODE_START"],
        "first_partial": len(first_partial),
        "shown_partial": len(shown_partial),
        "ref_late": len(ref_late),
        "pipelined_stage5": len(pipelined_stage5),
        "split_packets": sum(splits.values()),
        "split_deadline": splits["deadline"],
        "split_congestion": splits["congestion"],
        "split_tight_large": splits["tight_large"],
        "deferred_intra": len(defers),
        "deferred_frames": [e["unit"] for e in defers],
        "miss_intra_0": miss_intra_0,
        "miss_periodic_intra": miss_periodic,
        "miss_catchup_intra": miss_catchup,
    }
    if job["trace"] == "cliff":
        inter = [e for e in plans.values() if not e["intra"]]
        in_cliff = [
            e
            for e in inter
            if any(start + 0.15 <= e["time"] <= start + 0.75 for start in (2.0, 5.0, 8.0))
        ]
        out["cliff_mid_plans"] = len(in_cliff)
        out["cliff_snap_high_qp"] = sum(e["qp"] >= 32 for e in in_cliff)
        out["cliff_snap_high_rate"] = sum(e["effective_bytes_s"] > 300_000 for e in in_cliff)
    return out


def session(root, job):
    folder = root / job["group"] / job["method"]
    assert read(folder / "job.json") == job
    row, m, info = audit(folder, job)
    tx = read(folder / "sender/sender.json")
    rx = read(folder / "receiver/receiver.json")
    assert tx["effective_config"] == config(job).to_dict()
    assert rx["codec_payload_bytes"] == tx["codec_payload_bytes"]
    assert rx["forward_control_bytes"] == tx["forward_control_bytes"]
    assert rx["data_framing_bytes"] == tx["data_framing_bytes"]
    changes = read(folder / "net_ledger.json")["link_changes"]
    check_shaping(job, changes)
    inter = [e for e in tx["events"] if e["kind"] == "ENCODING_PLAN" and not e["intra"]]
    playback = rx["playback"]
    meta = {k: job[k] for k in ("group", "case", "video", "trace", "rep", "method", "delay_ms")}
    diag = delivery_diagnostics(job, tx, rx)
    rec = {**meta, **m, **info, **replay(job, inter, playback), **diag}
    for qp in (32, 48, 63):
        rec[f"p_qp{qp}"] = sum(e["qp"] == qp for e in inter)
    assert sum(rec[f"p_qp{qp}"] for qp in (16, 32, 48, 63)) == len(inter)
    rec["coded_B"] = m["fwd_B"] - m["forward_metadata_B"]
    rec["unit_and_control_B"] = tx["forward_control_bytes"]
    rec["data_framing_B"] = tx["data_framing_bytes"]
    rec["first_miss"] = next((p["frame"] for p in playback if p["missed"]), None)
    rec["first_frame_late"] = int(playback[0]["missed"])
    return row, rec


def contrast(rows, records, left, right):
    result = matched(rows, left, right)
    for key in (
        "total_B",
        "forward_metadata_B",
        "coded_B",
        "retx_B",
        "ontime",
        "low_to5",
        "p_low_ref",
        "packets",
        "decodes",
        "shown_partial",
        "ref_late",
        "deferred_intra",
    ):
        result[key] = records[left][key] - records[right][key]
    return result


def summarize(pairs):
    groups = defaultdict(list)
    cases = {p["case"] for p in pairs}
    has_both_cliffs = {"cliff150", "cliff200"} <= cases
    for p in pairs:
        key = (p["left"], p["right"])
        groups[(p["case"], *key)].append(p)
        if has_both_cliffs and p["case"] in ("cliff150", "cliff200"):
            groups[("cliff_pooled", *key)].append(p)
        groups[("panel", *key)].append(p)
    output = []
    for (case, left, right), g in sorted(groups.items()):
        diffs = [p["vmaf"] for p in g]
        dmrs = [p["dmr_pp"] for p in g]
        ci_low, ci_high = bootstrap_ci(diffs)
        dmr_low, dmr_high = bootstrap_ci(dmrs)
        result = {
            "case": case,
            "left": left,
            "right": right,
            "n": len(g),
            "win": sum(x > 0 for x in diffs),
            "tie": sum(x == 0 for x in diffs),
            "loss": sum(x < 0 for x in diffs),
            "min_vmaf": min(diffs),
            "max_vmaf": max(diffs),
            "ci_low": ci_low,
            "ci_high": ci_high,
            "dmr_ci_low": dmr_low,
            "dmr_ci_high": dmr_high,
            **{k: mean(p[k] for p in g) for k in DIFFERENCES},
        }
        if (case in ("panel", "cliff_pooled") and (left, right) in PRIMARY) or (
            case == "cliff_pooled" and (left, right) in ABLATIONS
        ):
            result["p_raw"] = exact_p(diffs)
        output.append(result)
    for family_case, family_pairs in (
        ("panel", PRIMARY),
        ("cliff_pooled", PRIMARY),
        ("cliff_pooled", ABLATIONS),
    ):
        family = [
            r
            for r in output
            if r["case"] == family_case and (r["left"], r["right"]) in family_pairs and "p_raw" in r
        ]
        if family:
            for r, p in zip(family, _holm_adjust([r["p_raw"] for r in family]), strict=True):
                r["p_holm"] = p
    return output


def analyze(root, *, preview=False):
    plan = read(root / "plan.json")
    for k, h in plan["hashes"].items():
        assert digest(ROOT / k) == h, k
    by_group = defaultdict(list)
    for job in plan["jobs"]:
        by_group[job["group"]].append(job)
    cells = {(group[0]["case"], group[0]["rep"]) for group in by_group.values()}
    repeats = max(rep for _, rep in cells)
    assert len(cells) == len(by_group)
    present_cases = {case for case, _ in cells}
    full_cases = {case for case, *_ in CONDITIONS}
    smoke_cases = set(SMOKE_CASES)
    assert present_cases in (full_cases, smoke_cases), present_cases
    expected_conditions = tuple(c for c in CONDITIONS if c[0] in present_cases)
    assert cells == {
        (case, rep) for case, *_ in expected_conditions for rep in range(1, repeats + 1)
    }
    ablated = {case for case, _, _, _, yes in expected_conditions if yes}
    sessions = []
    pairs = []
    for group, jobs in by_group.items():
        if preview and not all(
            (root / group / j["method"] / "summary.json").is_file() for j in jobs
        ):
            continue
        rows = {}
        records = {}
        case = jobs[0]["case"]
        common = {
            k: v
            for k, v in jobs[0].items()
            if k
            not in (
                "method",
                "joint_reference",
                "compact_ld",
                "selective_prefix_split",
                "defer_periodic_intra",
            )
        }
        for j in jobs:
            assert all(j[k] == v for k, v in common.items())
            method = j["method"]
            assert j["compact_ld"] == (method != "native")
            assert j["joint_reference"] == (method in ("p2", "p1_defer", "p1"))
            assert j["selective_prefix_split"] == (method == "p2")
            assert j["defer_periodic_intra"] == (method in ("p2", "p1_defer", "stage5", "native"))
            assert method not in rows
            rows[method], records[method] = session(root, j)
            sessions.append(records[method])
        comparisons = PRIMARY + ABLATIONS if case in ablated else PRIMARY
        assert set(rows) == {m for pair in comparisons for m in pair}
        pairs.extend(contrast(rows, records, *c) for c in comparisons)
    grouped = defaultdict(list)
    for r in sessions:
        grouped[r["case"], r["method"]].append(r)
    means = []
    for (case, method), g in sorted(grouped.items()):
        avg = {
            k: mean(r[k] for r in g)
            for k, v in g[0].items()
            if isinstance(v, (int, float))
            and k not in ("rep", "first_miss", "resume_ms", "resume_frame")
        }
        resumed = [r["resume_ms"] for r in g if r["resume_ms"] is not None]
        means.append(
            {
                "case": case,
                "method": method,
                "n": len(g),
                **avg,
                "median_resume_ms": median(resumed) if resumed else None,
            }
        )
    contrasts = summarize(pairs)
    if not preview:
        assert len(sessions) == len(plan["jobs"]) == len(list(root.rglob("summary.json")))
        assert not list(root.rglob("reconstruction.nut"))
        for name, rs in [
            ("sessions", sessions),
            ("means", means),
            ("pairs", pairs),
            ("contrasts", contrasts),
        ]:
            write_csv(root / (name + ".csv"), rs)
        files = sorted(p for p in root.rglob("*") if p.is_file() and p.name != "checksums.sha256")
        (root / "checksums.sha256").write_text(
            "".join(f"{digest(p)}  {p.relative_to(root)}\n" for p in files)
        )
    print(f"{len(sessions)} sessions, {len(pairs)} paired comparisons")
    for r in means:
        print(
            r["case"],
            r["method"],
            *(
                round(r[k], 3)
                for k in (
                    "n",
                    "vmaf",
                    "dmr_pp",
                    "fwd_B",
                    "packets",
                    "decodes",
                    "shown_partial",
                    "ref_late",
                    "split_packets",
                    "deferred_intra",
                )
            ),
        )
    return sessions, means, pairs, contrasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    analyze(args.root, preview=args.preview)


if __name__ == "__main__":
    main()
