"""Audit and summarize a complete run_ld_p0 panel without treating frames as replicates."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from functools import lru_cache
from itertools import groupby, pairwise
from pathlib import Path
from statistics import mean, median

import numpy as np

from adaptivetokstream.backends.registry import BackendConfig, capabilities
from adaptivetokstream.estimator import StagePriorEstimator
from adaptivetokstream.network import BandwidthTrace
from adaptivetokstream.profiling import write_csv
from benchmarks.analyze_dynamic_streaming import L2_DIR, _holm_adjust
from benchmarks.portable_statistics import crossed_bootstrap
from benchmarks.run_ld_p0 import METHODS, competition_evidence

SEED = 272026
SAMPLES = 50_000
SCENARIOS = ("competition", "loss3", "loss5", "outage1000")
PRIMARY = ("legacy", "stage5", "native")


@lru_cache
def ld_calibration():
    path = L2_DIR.parent / "calibration/pht_ld_l8/stage-prior.json"
    return StagePriorEstimator.load(path), capabilities(BackendConfig("pht_ld", layers=8))


def replay_budget(inter):
    """One decision at a time. No counterfactual transport or quality is inferred."""
    prior, caps = ld_calibration()
    changed_qp = changed_ref = zero_ref5 = stage5_qp = restored_ref5 = 0
    for e in inter:
        common = {
            "intra": False,
            "count": 1,
            "candidates": caps.qp_candidates,
            "reference_stage": caps.reference_stage,
            "full": False,
            "allow_dynamic_ref": True,
            "complexity_scale": e["complexity_scale"],
            "sustained_budget_bytes": e["sustained_budget_bytes"],
        }
        recorded = prior.choose_encoding_plan(**common, budget_bytes=e["budget_bytes"])
        assert recorded == (e["qp"], e["reference_stage"])
        fixed_ref = prior.choose_encoding_plan(
            **{**common, "allow_dynamic_ref": False}, budget_bytes=e["budget_bytes"]
        )
        stage5_qp += fixed_ref[0] != recorded[0]
        zero_ref5 += e["budget_bytes"] == 0 and recorded[1] == caps.reference_stage
        upper = max(0.0, e["effective_bytes_s"] * e["allocation_s"])
        if upper != e["budget_bytes"]:
            alternative = prior.choose_encoding_plan(**common, budget_bytes=upper)
            changed_qp += alternative[0] != recorded[0]
            changed_ref += alternative[1] != recorded[1]
            restored_ref5 += recorded[1] < caps.reference_stage == alternative[1]
    return {
        "qp_changes_without_subtraction": changed_qp,
        "ref_changes_without_subtraction": changed_ref,
        "low_to_ref5_without_subtraction": restored_ref5,
        "qp_changes_with_stage5_same_state": stage5_qp,
        "budget0_ref5": zero_ref5,
    }


def exact_p(deltas):
    """Two-sided within-block label swaps, with ties on the saved 0.001 VMAF grid."""
    values = np.rint(np.asarray(deltas) * 1000).astype(np.int64)
    target = abs(int(values.sum()))
    if target == 0:
        return 1.0

    def signed_sums(part):
        sums = np.array([0], dtype=np.int64)
        for value in part:
            sums = np.concatenate([sums - value, sums + value])
        return sums

    # Sum the two symmetric tails without building a 2**24 array.
    if len(values) <= 30:
        left, right = map(signed_sums, np.array_split(values, 2))
        hits = np.searchsorted(np.sort(left), -target - right, side="right").sum()
        return 2 * int(hits) / (len(left) * len(right))
    rng = np.random.default_rng(SEED)
    flips = rng.choice([-1, 1], size=(SAMPLES, len(values)))
    return (1 + np.count_nonzero(np.abs(flips @ values) >= target)) / (1 + SAMPLES)


def interval(pairs, field):
    if pairs[0]["case"] == "competition":
        cells = defaultdict(list)
        for row in pairs:
            cells[row["video"], row["trace"]].append(row[field])
        videos, traces = (sorted(set(a)) for a in zip(*cells))
        grid = np.array([[cells[v, t] for t in traces] for v in videos])
        return crossed_bootstrap(grid, samples=SAMPLES, seed=SEED)["ci_95"]
    values = [r[field] for r in pairs]
    draws = np.random.default_rng(SEED).choice(values, size=(SAMPLES, len(values)))
    return np.percentile(draws.mean(axis=1), [2.5, 97.5]).tolist()


def trace_profiles(jobs):
    """Rate configured for the 10-second source interval, not observed throughput."""
    specs = {j["trace"]: j for j in jobs if j["case"] == "competition"}
    for name, job in sorted(specs.items()):
        tr = BandwidthTrace.from_swift(job["trace_path"], L2_DIR.parents[2] / "third_party/swift")
        at = integral = low = 0.0
        while at < 10.0:
            rate, stop = tr.rate_and_boundary(at)
            span = min(stop, 10.0) - at
            if span <= 0:
                raise ValueError("zero-length trace interval")
            integral += rate * span / 125000
            if rate <= 12500:
                low += span
            at = stop
        yield {
            "trace": name,
            "trace_file": Path(job["trace_path"]).name,
            "configured_10s_mbps": integral / 10,
            "below_or_equal_0.1_mbps_s": low,
            "competition_target_mbps": job["competing_iperf3"]["bitrate_mbps"],
            "rtt_ms": job["rtt_ms"],
            "jitter_ms": job["jitter_ms"],
        }


def audit(folder, job):
    row = json.loads((folder / "summary.json").read_bytes())
    tx = json.loads((folder / "sender/sender.json").read_bytes())
    rx = json.loads((folder / "receiver/receiver.json").read_bytes())
    net = json.loads((folder / "net_ledger.json").read_bytes())
    for k, v in job.items():
        assert row[k] == v, (folder, k)
    for key in ("forward_application_bytes", "reverse_application_bytes", "max_units"):
        assert tx[key] == rx[key], folder
    assert row["audit_zero_reads"] and net["tx_rc"] == net["rx_rc"] == 0
    assert all(
        rx[k] == 0
        for k in (
            "decoder_source_pixel_reads",
            "sender_token_reads",
            "sender_reference_tensor_reads",
        )
    )
    sent, end_status, evidence = (
        competition_evidence(folder, net) if job["competing_iperf3"] else (0, None, None)
    )
    pb = rx["playback"]
    assert len(pb) == len(row["vmaf_per_frame"]) == row["frames"] == 300
    assert sum(not p["missed"] for p in pb) == row["on_time_frames"]
    assert all(p["frame"] == i and bool(p["stage"]) != p["missed"] for i, p in enumerate(pb))
    assert [p["missed"] for p in pb] == row["missed_per_frame"]
    assert abs(mean(row["vmaf_per_frame"]) - row["mean_vmaf"]) <= 0.00101
    events = defaultdict(list)
    for e in tx["events"]:
        events[e["kind"]].append(e)
    plans = {e["unit"]: e for e in events["ENCODING_PLAN"]}
    starts = events["ENCODE_START"]
    assert list(plans) == [e["unit"] for e in starts]
    assert all(e["tcp"] and "snd_cwnd" in e["tcp"] for e in plans.values())
    assert all(
        abs(
            e["budget_bytes"]
            - max(0, e["effective_bytes_s"] * e["allocation_s"] - e["unconfirmed_bytes"])
        )
        < 1e-6
        for e in plans.values()
    )
    assert all(e["time"] >= e["t_capture"] for e in starts)
    for j in events["CATCH_UP_INTRA"]:
        target = j["to_frame"]
        assert plans[target]["intra"] and plans[target]["qp"] == 16
        assert all(p["missed"] for p in pb[j["from_frame"] : target])
        assert all(e["unit"] >= target for e in events["PACKET_ENQUEUED"] if e["time"] >= j["time"])
    if job["method"] == "legacy":
        assert tx["max_units"] == 8 and not events["CATCH_UP_INTRA"]
    if job["method"].startswith("stage5"):
        assert all(p["reference_stage"] == (1 if p["intra"] else 5) for p in plans.values())
        assert all(
            e["selected_stage"] == plans[e["unit"]]["reference_stage"]
            for e in events["PACKET_ENQUEUED"]
        )
        assert all(
            p["missed"] or p["stage"] == plans[i]["reference_stage"] for i, p in enumerate(pb)
        )
    inter = [e for e in plans.values() if not e["intra"]]
    low = [e for e in inter if e["reference_stage"] < 5 and not job["method"].startswith("native")]
    wait = [(e["time"] - e["t_capture"]) * 1000 for e in starts]
    received = [e for e in rx["events"] if e["kind"] == "PACKET_ARRIVED"]
    arrivals = [e["time"] for e in received]
    assert sum(e["payload_bytes"] for e in received) == tx["codec_payload_bytes"]
    assert tx["forward_application_bytes"] == (
        tx["codec_payload_bytes"] + tx["data_framing_bytes"] + tx["forward_control_bytes"]
    )
    gap, end = max(((y - x, y) for x, y in pairwise(arrivals)), default=(0, 0))
    resume = next((p for p in pb if p["displayed_at"] >= end and not p["missed"]), None)
    spans = [list(rows) for missed, rows in groupby(pb, lambda p: p["missed"]) if missed]
    tcp = events["TCP_INFO"]
    refreshes = events["CATCH_UP_INTRA"]
    ontime_refreshes = sum(not pb[e["to_frame"]]["missed"] for e in refreshes)
    feedback_edges = [
        e["time"] for prev, e in pairwise(tcp) if e["bytes_acked"] > prev["bytes_acked"]
    ]
    source_edges = [0.0, *(t for t in feedback_edges if t < 10), 10.0]
    sample_edges = [0.0, *(e["time"] for e in tcp if e["time"] < 10), 10.0]
    metric = {
        "vmaf": row["mean_vmaf"],
        "dmr_pp": (300 - row["on_time_frames"]) / 3,
        "psnr": row["mean_psnr_db"],
        "ontime": row["on_time_frames"],
        "fwd_B": tx["forward_application_bytes"],
        "rev_B": tx["reverse_application_bytes"],
        "total_B": tx["bidirectional_application_bytes"],
        "retx_B": row["b_rtx_bytes"],
        "container_B": tx["codec_container_bytes_at_sent_boundaries"],
        "forward_metadata_B": tx["codec_container_bytes_at_sent_boundaries"]
        + tx["forward_control_bytes"]
        + tx["data_framing_bytes"],
        "rx_data_10s_B": sum(e["payload_bytes"] for e in received if e["time"] < 10),
        "peak_reserved_B": rx["peak_receive_reserved_bytes"],
        "max_units": tx["max_units"],
        "lag_p50_ms": median(wait),
        "lag_p95_ms": np.percentile(wait, 95),
        "late_start": sum(v > job.get("delay_ms", 400) for v in wait),
        "miss_no_unit": sum(p["missed"] and p["unit_id"] is None for p in pb),
        "longest_miss": max(map(len, spans), default=0),
        "jumps": len(events["CATCH_UP_INTRA"]),
        "refresh_ontime": ontime_refreshes,
        "cancelled_ref_B": sum(e["cancelled_reference_bytes"] for e in refreshes),
        "skipped": sum(e["to_frame"] - e["from_frame"] for e in events["CATCH_UP_INTRA"]),
        "p_plans": len(inter),
        "p_qp16": sum(e["qp"] == 16 for e in inter),
        "budget0": sum(e["budget_bytes"] == 0 for e in inter),
        "budget0_positive_slack": sum(e["budget_bytes"] == 0 and e["slack_s"] > 0 for e in inter),
        "p_low_ref": len(low),
        "p_ref1": sum(e["reference_stage"] == 1 for e in low),
        "low_visible": sum(not pb[e["unit"]]["missed"] for e in low),
        "low_to5": sum(pb[e["unit"]]["stage"] == 5 for e in low),
        "p_visible": sum(not pb[e["unit"]]["missed"] for e in inter),
        "p_visible_below5": sum(
            0 < pb[e["unit"]]["stage"] < 5 for e in inter if not job["method"].startswith("native")
        ),
        "p_visible_below_ref": sum(
            0 < pb[e["unit"]]["stage"] < e["reference_stage"] for e in inter
        ),
        "p_visible_5": sum(pb[e["unit"]]["stage"] == 5 for e in inter),
        "tcp_samples": len(tcp),
        "longest_sample_gap_10s_ms": 1000 * max(y - x for x, y in pairwise(sample_edges)),
        "longest_ack_gap_10s_ms": 1000 * max(y - x for x, y in pairwise(source_edges)),
        "peak_notsent_B": max(e["notsent_bytes"] for e in tcp),
        "peak_rto_ms": max(e["rto_ms"] for e in tcp),
        "min_cwnd": min(e["snd_cwnd"] for e in tcp),
        "peak_backoff": max(e["backoff"] for e in tcp),
        "gap_ms": 1000 * gap,
    }
    if job["method"] in ("ats", "legacy"):
        metric.update(replay_budget(inter))
    info = {
        "resume_ms": (resume["displayed_at"] - end) * 1000 if resume else None,
        "resume_frame": resume["frame"] if resume else None,
        "refresh_targets": [e["to_frame"] for e in events["CATCH_UP_INTRA"]],
        "miss_spans": [[s[0]["frame"], s[-1]["frame"]] for s in spans],
        "iperf_sent_B": sent,
        "iperf_end": end_status,
        "iperf_evidence": evidence,
    }
    return row, metric, info


def matched(rows, left, right):
    a, b = rows[left], rows[right]
    on_a = ~np.array(a["missed_per_frame"], bool)
    on_b = ~np.array(b["missed_per_frame"], bool)
    dv = np.array(a["vmaf_per_frame"]) - np.array(b["vmaf_per_frame"])
    result = {k: a[k] for k in ("case", "video", "trace", "rep", "group")}
    result.update(
        left=left,
        right=right,
        vmaf=a["mean_vmaf"] - b["mean_vmaf"],
        dmr_pp=(b["on_time_frames"] - a["on_time_frames"]) / 3,
        fwd_B=a["forward_application_bytes"] - b["forward_application_bytes"],
        rev_B=a["reverse_application_bytes"] - b["reverse_application_bytes"],
    )
    for name, mask in [
        ("both", on_a & on_b),
        ("left_only", on_a & ~on_b),
        ("right_only", ~on_a & on_b),
        ("neither", ~on_a & ~on_b),
    ]:
        result[name + "_frames"] = int(mask.sum())
        result[name + "_contribution"] = float(dv[mask].sum() / len(dv))
    total = sum(v for k, v in result.items() if k.endswith("_contribution"))
    assert abs(total - result["vmaf"]) <= 0.00202
    return result


def summarize(pairs):
    lo, hi = interval(pairs, "vmaf")
    dl, dh = interval(pairs, "dmr_pp")
    delta = [r["vmaf"] for r in pairs]
    row = {k: pairs[0][k] for k in ("case", "left", "right")}
    row.update(
        n=len(pairs),
        delta_vmaf=mean(delta),
        ci_low=lo,
        ci_high=hi,
        wins=sum(d > 0 for d in delta),
        ties=delta.count(0),
        losses=sum(d < 0 for d in delta),
        delta_dmr_pp=mean(r["dmr_pp"] for r in pairs),
        dmr_low=dl,
        dmr_high=dh,
    )
    if row["left"] == "ats" and row["right"] in PRIMARY:
        row["p_two_sided"] = exact_p(delta)
    for k in ("fwd_B", "rev_B", "both", "left_only", "right_only", "neither"):
        key = k if k.endswith("_B") else k + "_contribution"
        row[key] = mean(r[key] for r in pairs)
    return row


def historical():
    """Published runs are a separate descriptive baseline, never pooled with reruns."""
    cases = {"loss_3.0pct": "loss3", "loss_5.0pct": "loss5", "outage_1000ms": "outage1000"}
    labels = {"ATS_PHT_LD": "ats", "PHT_LD_Full_Only": "full", "Native_DCVC_LD": "native"}
    groups = defaultdict(list)
    for fname in ("e4_group_b.csv", "e3_2_stress.csv"):
        with (L2_DIR / fname).open() as f:
            for row in csv.DictReader(f):
                case = cases.get(row["stress_case"]) if "stress_case" in row else "competition"
                if case and row["method"] in labels:
                    groups[case, labels[row["method"]]].append(row)
    for (case, method), group in groups.items():
        assert len(group) == (12 if case == "competition" else 1)
        yield {
            "case": case,
            "method": method,
            "n": len(group),
            "vmaf": mean(float(r["mean_vmaf"]) for r in group),
            "dmr_pp": mean((300 - int(r["on_time_frames"])) / 3 for r in group),
            "fwd_B": mean(float(r["forward_application_bytes"]) for r in group),
        }


def analyze(root):
    jobs = json.loads((root / "plan.json").read_bytes())["jobs"]
    sessions, blocks, grouped = [], defaultdict(dict), defaultdict(list)
    for job in jobs:
        folder = root / job["group"] / job["method"]
        score, metrics, info = audit(folder, job)
        assert job["method"] not in blocks[job["group"]]
        blocks[job["group"]][job["method"]] = score
        grouped[job["case"], job["method"]].append(metrics)
        session = {k: job[k] for k in ("case", "video", "trace", "rep", "method", "group")}
        sessions.append({**session, **metrics, **info})
    if not blocks or any(set(rows) != set(METHODS) for rows in blocks.values()):
        raise ValueError("Expected complete five-method blocks")
    means, pairs, contrasts, cells = [], [], [], []
    for case in SCENARIOS:
        for method in METHODS:
            values = grouped[case, method]
            if values:
                means.append(
                    {
                        "case": case,
                        "method": method,
                        "n": len(values),
                        **{k: mean(v[k] for v in values) for k in values[0]},
                    }
                )
        for left, right in [
            ("ats", "legacy"),
            ("ats", "stage5"),
            ("ats", "native"),
            ("ats", "full"),
            ("stage5", "full"),
        ]:
            comp = [matched(b, left, right) for b in blocks.values() if b["ats"]["case"] == case]
            if comp:
                pairs.extend(comp)
                contrasts.append(summarize(comp))
    primary = [c for c in contrasts if "p_two_sided" in c]
    for c, adj in zip(primary, _holm_adjust([r["p_two_sided"] for r in primary]), strict=True):
        c["p_holm"] = adj
    panel = [s for s in sessions if s["case"] == "competition"]
    for v, t in sorted({(s["video"], s["trace"]) for s in panel}):
        cell = {"video": v, "trace": t}
        for m in METHODS:
            runs = [s for s in panel if s["method"] == m and s["video"] == v and s["trace"] == t]
            for key in ("vmaf", "dmr_pp", "fwd_B"):
                cell[f"{m}_{key}"] = mean(s[key] for s in runs)
        cells.append(cell)
    for name, rows in [
        ("sessions", sessions),
        ("means", means),
        ("pairs", pairs),
        ("contrasts", contrasts),
        ("competition_cells", cells),
        ("trace_profiles", list(trace_profiles(jobs))),
        ("historical", list(historical())),
    ]:
        write_csv(root / f"{name}.csv", rows)
    for c in contrasts:
        print(
            c["case"],
            c["left"],
            c["right"],
            *(round(c[k], 3) for k in ["delta_vmaf", "ci_low", "ci_high", "delta_dmr_pp"]),
            c.get("p_holm", ""),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    analyze(parser.parse_args().root.resolve())


if __name__ == "__main__":
    main()
