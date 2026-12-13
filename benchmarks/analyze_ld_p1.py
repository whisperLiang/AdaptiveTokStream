"""Audit LD P1 sessions, reconstruct decisions and compare matched playback timelines."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from dataclasses import asdict, fields
from pathlib import Path
from statistics import mean, median

from adaptivetokstream.profiling import write_csv
from adaptivetokstream.scheduler import AdaptiveScheduler, Policy, SendState
from benchmarks.analyze_dynamic_streaming import _holm_adjust
from benchmarks.analyze_ld_p0 import audit, exact_p, ld_calibration, matched
from benchmarks.run_ld_p0 import ROOT, config
from benchmarks.run_ld_p1 import CONDITIONS

PRIMARY = (("p1", "p0"), ("p1", "stage5"), ("p1", "native"))
ABLATIONS = (("joint_ref", "p0"), ("compact", "p0"), ("p1", "joint_ref"), ("p1", "compact"))
DIFFERENCES = (
    "vmaf",
    "dmr_pp",
    "fwd_B",
    "rev_B",
    "forward_metadata_B",
    "total_B",
    "retx_B",
    "both_contribution",
    "left_only_contribution",
    "right_only_contribution",
    "neither_contribution",
)
STATE_FIELDS = tuple(f.name for f in fields(SendState))


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_shaping(job, changes):
    assert changes
    times = [s["elapsed_s"] for s in changes]
    assert times == sorted(times)

    # Each tc change is timestamped after execution, on a 100 ms polling loop.
    # Allow one more poll for scheduling and command execution.
    def check_edge(actual, expected):
        assert 0 <= actual - expected < 0.2, (actual, expected)

    down = [i for i, s in enumerate(changes) if s["loss_pct"] == 100]
    assert bool(job["outage_window"]) == bool(down)
    assert not job["bidirectional_outage"] or down
    if down:
        assert down[0] > 0 and down[-1] + 1 < len(changes)
        assert down == list(range(down[0], down[-1] + 1))
        start, end = job["outage_window"]
        check_edge(times[down[0]], start)
        check_edge(times[down[-1] + 1], end)
    for i, s in enumerate(changes):
        assert s["loss_pct"] == (100 if i in down else job["loss_pct"])
        assert s["reverse_loss_pct"] == (100 if job["bidirectional_outage"] and i in down else 0)
    if job["case"] == "cliff200" or job.get("trace") == "cliff":
        assert [s["mbps"] for s in changes] == [24, 1, 24, 1, 24, 1, 24]
        for actual, expected in zip(times, (0, 2, 2.7, 5, 5.7, 8, 8.7), strict=True):
            check_edge(actual, expected)


def replay(job, plans, pb):
    prior, caps = ld_calibration()
    scheduler = AdaptiveScheduler(Policy.MPC, prior, prior, vod=False)
    promoted = []
    predicted = []
    if job["method"] != "native":
        for e in plans:
            qp, ref = prior.choose_encoding_plan(
                intra=False,
                count=1,
                budget_bytes=e["budget_bytes"],
                sustained_budget_bytes=e["sustained_budget_bytes"],
                candidates=caps.qp_candidates,
                reference_stage=caps.reference_stage,
                full=False,
                allow_dynamic_ref=job["method"] != "stage5",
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
        if job["method"] != "native"
        else 0,
        "predicted": len(predicted),
        "promoted": len(promoted),
        "promoted_visible": sum(not pb[e["unit"]]["missed"] for e in promoted),
        "promoted_visible5": sum(pb[e["unit"]]["stage"] == 5 for e in promoted),
        "predicted_display_hit": sum(
            pb[e["unit"]]["stage"] == e["display_prediction"]["display"] for e in predicted
        ),
    }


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
    rec = {**meta, **m, **info, **replay(job, inter, playback)}
    for qp in (32, 48, 63):
        rec[f"p_qp{qp}"] = sum(e["qp"] == qp for e in inter)
    assert sum(rec[f"p_qp{qp}"] for qp in (16, 32, 48, 63)) == len(inter)
    rec["coded_B"] = m["fwd_B"] - m["forward_metadata_B"]
    rec["unit_and_control_B"] = tx["forward_control_bytes"]
    rec["data_framing_B"] = tx["data_framing_bytes"]
    rec["first_miss"] = next((p["frame"] for p in playback if p["missed"]), None)
    rec["first_frame_late"] = int(playback[0]["missed"])
    # Relative to each session's own clock. These are transition diagnostics,
    # not a packet-level reconstruction of the emulator clock.
    if job["trace"] == "cliff":
        near = [e for e in inter if any(0 <= t - e["time"] < 0.2 for t in (2, 5, 8))]
        rec["pre_drop_plans"] = len(near)
        rec["pre_drop_high_qp"] = sum(e["qp"] >= 32 for e in near)
        rec["pre_drop_visible"] = sum(not playback[e["unit"]]["missed"] for e in near)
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
    ):
        result[key] = records[left][key] - records[right][key]
    return result


def summarize(pairs):
    groups = defaultdict(list)
    for p in pairs:
        key = (p["left"], p["right"])
        groups[(p["case"], *key)].append(p)
        groups[("panel", *key)].append(p)
    output = []
    for (case, left, right), g in sorted(groups.items()):
        diffs = [p["vmaf"] for p in g]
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
            **{k: mean(p[k] for p in g) for k in DIFFERENCES},
        }
        if case == "panel" and (left, right) in PRIMARY:
            result["p_raw"] = exact_p(diffs)
        output.append(result)
    primary = [r for r in output if "p_raw" in r]
    for r, p in zip(primary, _holm_adjust([r["p_raw"] for r in primary]), strict=True):
        r["p_holm"] = p
    return output


def analyze(root, *, preview=False):
    plan = read(root / "plan.json")
    for k, h in plan["hashes"].items():
        assert digest(ROOT / k) == h, k
    by_group = defaultdict(list)
    for job in plan["jobs"]:
        by_group[job["group"]].append(job)
    # A missing whole group would silently reweight the pooled comparisons.
    cells = {(group[0]["case"], group[0]["rep"]) for group in by_group.values()}
    repeats = max(rep for _, rep in cells)
    assert len(cells) == len(by_group)
    assert cells == {(case, rep) for case, *_ in CONDITIONS for rep in range(1, repeats + 1)}
    ablated = {case for case, _, _, _, yes in CONDITIONS if yes}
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
            k: v for k, v in jobs[0].items() if k not in ("method", "joint_reference", "compact_ld")
        }
        for j in jobs:
            assert all(j[k] == v for k, v in common.items())
            method = j["method"]
            assert j["compact_ld"] == (method in ("p1", "compact", "stage5"))
            assert j["joint_reference"] == (method in ("p1", "joint_ref"))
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
                    "forward_metadata_B",
                    "p_low_ref",
                    "low_to5",
                    "promoted",
                    "p_visible_below_ref",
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
