"""Collect completed observations without turning missing conditions into zeros."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from adaptivetokstream.evaluation import bdrate
from adaptivetokstream.media import write_json
from adaptivetokstream.metrics import psnr
from adaptivetokstream.profiling import write_csv


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def curves(artifacts, results):
    rows = []
    for cohort in ("calibration", "historical", "frozen"):
        for path in (artifacts / cohort).glob("*/*/*/rd/curve.csv"):
            case, video, qp = path.relative_to(artifacts / cohort).parts[:3]
            for row in read_csv(path):
                rows.append({"cohort": cohort, "case": case, "video": video, "qp": qp,
                             **{key: value for key, value in row.items()}})
    out = results / "static_rd"
    write_csv(out / "curves_by_clip.csv", rows)
    by_point = defaultdict(list)
    for row in rows:
        by_point[row["cohort"], row["case"], row["qp"], row["stage"]].append(row)
    pooled = []
    for (cohort, case, qp, stage), sample in by_point.items():
        total = sum(int(r["frames"]) for r in sample)
        stats = {}
        for key in ("mse", "mean_frame_psnr", "mbps", "wire_mbps_without_hello", "lpips", "dists"):
            if all(r.get(key) for r in sample):
                stats[key] = sum(float(r[key]) * int(r["frames"]) for r in sample) / total
        pooled.append({"cohort": cohort, "case": case, "qp": qp, "stage": int(stage), "frames": total,
                       "clips": len(sample), "bytes": sum(int(r["bytes"]) for r in sample),
                       "closed_reference_chain": sample[0]["closed_reference_chain"],
                       "source_videos": ",".join(sorted(r["video"] for r in sample)),
                       "pooled_psnr": psnr(stats["mse"]), **stats})
    write_csv(out / "curves.csv", pooled)
    _rate_comparisons(pooled, out)
    return pooled


def _rate_comparisons(curves, out):
    by_case = defaultdict(list)
    for row in curves:
        if row["cohort"] == "historical" and row["frames"] == 174 and row["closed_reference_chain"] == "True":
            by_case[row["case"]].append(row)
    rows = []
    for baseline in ("s128", "s96", "native-ld", "native-hts"):
        for candidate, values in by_case.items():
            if candidate == baseline or baseline not in by_case:
                continue
            for key in ("pooled_psnr", "lpips", "dists"):
                base = [(r["wire_mbps_without_hello"], r[key]) for r in by_case[baseline] if key in r]
                proposed = [(r["wire_mbps_without_hello"], r[key]) for r in values if key in r]
                report = bdrate(base, proposed, lower_is_better=key != "pooled_psnr")
                rows.append({"baseline": baseline, "candidate": candidate, "metric": key, **report})
    write_csv(out / "equal_quality_rates.csv", rows)


def runtime(results):
    rows = []
    for path in (results / "runtime").glob("*/*/runtime.json"):
        data = json.loads(path.read_bytes())
        rows.append({"case": path.parent.parent.name, "mode": path.parent.name,
                     **{k: v for k, v in data.items() if isinstance(v, (str, int, float)) or v is None}})
    write_csv(results / "runtime" / "summary.csv", rows)
    return rows


def dynamics(roots, results, curves):
    calibration = [p for p in curves if p["cohort"] == "calibration"]
    scale_file = results / "manifests/qoe_calibration.json"
    scales = json.loads(scale_file.read_bytes()) if scale_file.exists() else _scales(calibration)
    output = {}
    for phase in ("dynamic", "ablation"):
        rows = _read_replays(roots, phase, scales)
        write_csv(results / phase / "summary.csv", rows)
        output[phase] = len(rows)
        if rows:
            _paired(rows, results / phase / "paired_summary.csv")
    if scales and not scale_file.exists():
        write_json(scale_file, scales)
    return output


def _read_replays(roots, phase, scales):
    selected = {}
    for root in roots:
        for path in (root / phase).glob("*/*/*/evaluation/evaluation.json"):
            case, video, scenario, _ = path.relative_to(root / phase).parts[:4]
            group = case, video, scenario
            stats = json.loads(path.read_bytes())
            log = json.loads((path.parent.parent / "simulation.json").read_bytes())
            mode, policy, trace, seed, delay = scenario.split("-")
            selected[group] = {"case": case, "video": video, "mode": mode, "policy": policy,
                               "trace": trace, "seed": int(seed), "delay_ms": int(delay),
                               "replay_set": root.name,
                               **stats["actual_displayed_quality"],
                               **{k: v for k, v in stats.items() if isinstance(v, (int, float))},
                               **log["sender"], **_qoe(stats, scales)}
    return [selected[k] for k in sorted(selected)]


def _paired(rows, path):
    import numpy as np

    by_condition = {
        (r["case"], r["mode"], r["policy"], r["video"], r["trace"], r["seed"], r["delay_ms"]): r
        for r in rows
    }
    comparisons = []
    targets = [
        ("ld-a3-l8", "joint", "native-ld", "qp_only"),
        ("hts-a3-l16", "joint", "native-hts", "qp_only"),
    ]
    for case in ("ld-a3-l8", "hts-a3-l16"):
        targets.extend((case, policy, case, "joint") for policy in
                       ("fixed", "qp_only", "prefix_only", "content", "deadline_mpc", "oracle"))
    rng = np.random.default_rng(272026)
    for case, policy, control, ctrl_policy in targets:
        groups = defaultdict(list)
        for key, item in by_condition.items():
            name, mode, method, video, trace, seed, delay = key
            other = by_condition.get((control, mode, ctrl_policy, video, trace, seed, delay))
            if (name, method) == (case, policy) and other is not None:
                groups[mode, delay, video, trace].append(item["pooled_psnr"] - other["pooled_psnr"])
        settings = {(mode, delay) for mode, delay, _, _ in groups}
        for mode, delay in sorted(settings):
            selected = [(video, trace, float(np.mean(values)))
                        for (m, d, video, trace), values in groups.items() if (m, d) == (mode, delay)]
            obs = [score for _, _, score in selected]
            n_videos = len({video for video, _, _ in selected})
            result = {"case": case, "policy": policy, "control": control, "control_policy": ctrl_policy,
                      "mode": mode, "delay_ms": delay, "video_trace_pairs": len(obs), "videos": n_videos,
                      "delta_display_psnr_db": float(np.mean(obs))}
            if len(obs) >= 6 and n_videos >= 3:
                lo, hi = np.percentile(np.mean(rng.choice(obs, (5000, len(obs)), replace=True), axis=1), [2.5, 97.5])
                result.update(ci95_low=float(lo), ci95_high=float(hi))
            comparisons.append(result)
    write_csv(path, comparisons)


def _scales(rows):
    import numpy as np

    return {k: list(map(float, np.percentile([r[k] for r in rows if k in r], [10, 90])))
            for k in ("pooled_psnr", "lpips", "dists") if any(k in r for r in rows)}


def _qoe(stats, scales):
    quality = stats["actual_displayed_quality"]
    psnr_span = scales.get("pooled_psnr")
    fluctuation = stats.get("mean_quality_change_db", 0.0)
    if psnr_span and psnr_span[1] > psnr_span[0]:
        fluctuation /= psnr_span[1] - psnr_span[0]
    penalty = (stats["deadline_miss_rate"] + stats["frame_drop_rate"] +
               0.2 * stats["stall_seconds"] + 0.05 * fluctuation +
               0.00005 * stats["latency_ms_p50"])
    normalized = {}
    for key, (low, high) in scales.items():
        if key in quality and low < high:
            score = max(0.0, min(1.0, (quality[key] - low) / (high - low)))
            normalized[key] = score if key == "pooled_psnr" else 1 - score
    result = {}
    if "pooled_psnr" in normalized:
        result["psnr_qoe"] = normalized["pooled_psnr"] - penalty
    if "lpips" in normalized and "dists" in normalized:
        result["perceptual_qoe"] = mean((normalized["lpips"], normalized["dists"])) - penalty
    return result


def sockets(results):
    rows = []
    archives = [(path.parent.parent.name, path.parent.name, json.loads(path.read_bytes()))
                for path in (results / "socket").glob("*/*/socket.json")]
    cross_host = results / "socket/e3/cross_host.json"
    if cross_host.is_file():
        archives.append(("s128", "cross-host", json.loads(cross_host.read_bytes())))
    for case, mode, report in archives:
        sender = report["sender"]
        names = ("forward_application_bytes", "forward_control_bytes", "codec_payload_bytes",
                 "codec_container_bytes_at_sent_boundaries", "data_framing_bytes",
                 "reverse_application_bytes")
        data = {k: sender[k] for k in names}
        rx = report["receiver"]
        rows.append({"case": case, "mode": mode, "frames": rx["frames"],
                     "frame_drops": rx["frame_drops"], "deadline_misses": rx["deadline_misses"],
                     "byte_difference": report["byte_difference"], "independent_processes": True,
                     "independent_hosts": report.get("independent_hosts", False), **data})
    write_csv(results / "socket" / "summary.csv", rows)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--replays", type=Path, action="append")
    args = p.parse_args()
    points = curves(args.artifacts, args.results)
    timing = runtime(args.results)
    dynamic = dynamics(args.replays or [args.artifacts], args.results, points)
    socket = sockets(args.results)
    write_json(args.results / "manifests/available_evidence.json",
               {"rd_points": len(points), "runtime_runs": len(timing), "socket_sessions": len(socket),
                **dynamic})


if __name__ == "__main__":
    main()
