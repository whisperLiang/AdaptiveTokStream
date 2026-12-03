"""Collect completed observations without turning missing conditions into zeros."""

import argparse
import csv
import gzip
import io
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import yaml

from adaptivetokstream.backends.upstream import sha256
from adaptivetokstream.evaluation import bdrate
from adaptivetokstream.media import write_json
from adaptivetokstream.metrics import psnr
from adaptivetokstream.profiling import latency_summary, write_csv

ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def curves(artifacts, results):
    rows = []
    for cohort in ("calibration", "historical", "frozen"):
        for path in sorted((artifacts / cohort).glob("*/*/*/rd/curve.csv")):
            case, video, qp = path.relative_to(artifacts / cohort).parts[:3]
            for row in read_csv(path):
                rows.append({"cohort": cohort, "case": case, "video": video, "qp": qp,
                             **{key: value for key, value in row.items()}})
    out = results / "static_rd"
    write_csv(out / "curves_by_clip.csv", rows)
    raw = []
    history = artifacts / "historical"
    for path in sorted(history.glob("*/*/*/rd/frames.csv")):
        case, video, qp = path.relative_to(history).parts[:3]
        raw.append(({"case": case, "video": video, "qp": qp}, path))
    _archive_rows(raw, out / "historical_frames.csv.gz", ("unit_id", "stage", "frame_id", "mse", "psnr", "lpips", "dists"))
    by_point = defaultdict(list)
    for row in rows:
        by_point[row["cohort"], row["case"], row["qp"], row["stage"]].append(row)
    pooled = []
    for (cohort, case, qp, stage), sample in by_point.items():
        total = sum(int(r["frames"]) for r in sample)
        stats = {}
        for key in ("mse", "mean_frame_psnr", "mbps", "wire_mbps_without_hello", "bpp", "lpips", "dists"):
            if all(r.get(key) for r in sample):
                stats[key] = sum(float(r[key]) * int(r["frames"]) for r in sample) / total
        pooled.append({"cohort": cohort, "case": case, "qp": qp, "stage": int(stage), "frames": total,
                       "clips": len(sample), "bytes": sum(int(r["bytes"]) for r in sample),
                       "wire_bytes_without_hello": sum(int(r["wire_bytes_without_hello"]) for r in sample),
                       "container_bytes": sum(int(r["container_bytes"]) for r in sample),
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
    by_quality, by_rate = [], []
    anchors = ("sf-adaptok", "sf-adaptok-uniform", "adaptok-s128", "adaptok-s96",
               "s128", "s96", "native-ld", "native-hts", "ld-a3-l8", "hts-a3-l8")
    for baseline in anchors:
        for candidate, values in by_case.items():
            if candidate == baseline or baseline not in by_case:
                continue
            for key in ("pooled_psnr", "lpips", "dists"):
                base = [(r["wire_mbps_without_hello"], r[key]) for r in by_case[baseline] if key in r]
                proposed = [(r["wire_mbps_without_hello"], r[key]) for r in values if key in r]
                lower = key != "pooled_psnr"
                contrast = {"baseline": baseline, "candidate": candidate, "metric": key}
                by_quality.append({**contrast, **bdrate(base, proposed, lower_is_better=lower)})
                by_rate.append({**contrast, **_equal_rate(base, proposed, lower)})
    write_csv(out / "equal_quality_rates.csv", by_quality)
    write_csv(out / "equal_bytes_quality.csv", by_rate)


def _equal_rate(anchor, candidate, lower):
    """Interpolate at the midpoint in log rate inside the observed operating range."""
    curves = []
    best = min if lower else max
    for points in (anchor, candidate):
        grouped = defaultdict(list)
        for rate, quality in points:
            grouped[rate].append(quality)
        curves.append(sorted((rate, best(values)) for rate, values in grouped.items()))
    a, b = curves
    if min(len(a), len(b)) < 2:
        return {"status": "N/A", "reason": "fewer than two measured rates"}
    low, high = max(a[0][0], b[0][0]), min(a[-1][0], b[-1][0])
    if low >= high:
        return {"status": "N/A", "reason": "no shared observed rate interval"}
    target_log = (np.log(low) + np.log(high)) / 2
    quality = []
    for curve in curves:
        rates, values = zip(*curve, strict=True)
        quality.append(float(np.interp(target_log, np.log(rates), values)))
    return {"status": "PASS", "shared_rate_mbps_low": low, "shared_rate_mbps_high": high,
            "equal_rate_mbps": float(np.exp(target_log)), "anchor_quality": quality[0],
            "candidate_quality": quality[1], "candidate_minus_anchor": quality[1] - quality[0]}


def runtime(results):
    rows = []
    for path in sorted((results / "runtime").glob("*/*/runtime.json")):
        data = json.loads(path.read_bytes())
        measurements = read_csv(path.with_suffix(".csv"))
        uniform = _runtime_windows(measurements)
        latencies = {f"{key}_{label}": value for key, values in data.items() if key.endswith("_latency_ms")
                     for label, value in values.items()}
        rows.append({"case": path.parent.parent.name, "mode": path.parent.name,
                     **{k: v for k, v in data.items() if isinstance(v, (str, int, float)) or v is None},
                     **latencies, **uniform})
    write_csv(results / "runtime" / "summary.csv", rows)
    return rows


def _runtime_windows(measurements):
    repeats = defaultdict(list)
    for row in measurements:
        repeats[row["repeat"]].append(row)
    steady = [row for sample in repeats.values() for row in sample[2:]]
    sessions = {"": steady, "full_timeline_": measurements}
    summary = {"excluded_warmup_units_per_repeat": 2, "samples": len(steady)}
    for prefix, rows in sessions.items():
        frames = sum(int(row["frames"]) for row in rows)
        summary[f"{prefix}effective_frames"] = frames
        if not frames:
            continue
        for phase in ("encode", "decode", "serial"):
            cost = [float(row[f"{phase}_ms"]) for row in rows]
            summary[f"{prefix}{phase}_fps"] = 1000 * frames / sum(cost)
            for key, value in latency_summary(cost).items():
                summary[f"{prefix}{phase}_latency_ms_{key}"] = value
    summary["steady_frames"] = summary["effective_frames"]
    for key in ("first_display_ms", "capture_wait_ms", "serialize_ms", "native_decode_ms", "ipc_ms"):
        values = [float(row[key]) for row in steady if row.get(key)]
        if values:
            summary.update({f"{key}_{label}": value for label, value in latency_summary(values).items()})
    return summary


def dynamics(roots, results):
    scale_file = results / "manifests/qoe_calibration.json"
    scales = json.loads(scale_file.read_bytes()) if scale_file.exists() else _psnr_calibration(results)
    output = {}
    for phase in ("dynamic", "ablation"):
        rows, paths = _read_replays(roots, phase, scales)
        write_csv(results / phase / "summary.csv", rows)
        output[phase] = len(rows)
        if rows:
            _archive_rows(paths, results / phase / "display_by_frame.csv.gz",
                          ("frame", "pts_us", "on_time", "mse", "psnr", "lpips", "dists"))
            _paired(rows, results / phase / "paired_summary.csv")
        if phase == "dynamic":
            _formal_completion(rows, results / "manifests")
    if scales and not scale_file.exists():
        write_json(scale_file, scales)
    return output


def _formal_completion(rows, folder):
    path = folder / "formal_dynamic_plan.json"
    if not path.is_file():
        return
    keys = ("case", "video", "mode", "policy", "trace", "seed", "delay_ms")
    measured = {tuple(row[key] for key in keys) for row in rows if row["replay_set"] == "formal"}
    plan = json.loads(path.read_bytes())["conditions"]
    missing = [condition for condition in plan if tuple(condition[key] for key in keys) not in measured]
    write_json(folder / "formal_dynamic_completion.json", {
        "planned": len(plan), "completed": len(plan) - len(missing), "missing": missing,
    })


def _read_replays(roots, phase, scales):
    selected = {}
    batch_costs = {}
    for root in roots:
        for path in (root / phase).glob("*/*/*/evaluation/evaluation.json"):
            case, video, scenario, _ = path.relative_to(root / phase).parts[:4]
            group = root.name, case, video, scenario
            sim = path.parent.parent / "simulation.json"
            if not sim.is_file():
                continue
            stats = json.loads(path.read_bytes())
            log = json.loads(sim.read_bytes())
            if stats.get("cache_key") != log.get("cache_key"):
                continue
            mode, policy, trace, seed, delay = scenario.split("-")
            condition = {"case": case, "video": video, "mode": mode, "policy": policy,
                         "trace": trace, "seed": int(seed), "delay_ms": int(delay), "replay_set": root.name}
            request = sim.parent.parent / f"{mode}-request.json"
            if request not in batch_costs:
                batch_costs[request] = _read_batch_plan(request)
            precomputation, order = batch_costs[request]
            selected[group] = (condition, path.parent / "display_metrics.csv",
                               {**condition,
                               **stats["actual_displayed_quality"],
                               **{f"on_time_{k}": v for k, v in stats["conditional_on_time_quality"].items()},
                               **{k: v for k, v in stats.items() if isinstance(v, (int, float))},
                               **log["sender"], **log.get("scheduler", {}), **_qoe(stats, scales),
                               **precomputation, **order.get(scenario, {}), **_ipc_observations(log)})
    ordered = [selected[k] for k in sorted(selected)]
    return [row for _, _, row in ordered], [(condition, path) for condition, path, _ in ordered]


def _read_batch_plan(path):
    if not path.is_file():
        return {}, {}
    request = json.loads(path.read_bytes())
    order = {Path(item["output"]).name: {"planned_batch_order": index + 1, "first_in_batch": index == 0}
             for index, item in enumerate(request["scenarios"])}
    result = {}
    if asset := request.get("asset"):
        manifest = Path(asset) / "asset.json"
        if manifest.is_file():
            data = json.loads(manifest.read_bytes())
            result.update(vod_preencode_ms=data["preencode_wall_ms"], vod_asset_bytes=data["storage_bytes"])
    if profile := request.get("offline_rd"):
        manifest = Path(profile) / "rd.json"
        if manifest.is_file():
            data = json.loads(manifest.read_bytes())
            result.update(offline_rd_ms=data["precompute_ms"], offline_rd_bytes=data["profile_storage_bytes"])
    return result, order


def _ipc_observations(log):
    decoded = [row for row in log["events"] if row["kind"] == "DECODE_DONE"]
    return {f"decoder_{key}": sum(item[key] for item in decoded if item.get(key) is not None)
            for key in ("ipc_ms", "ipc_bytes", "shared_output_bytes")
            if any(item.get(key) is not None for item in decoded)}


def _archive_rows(paths, output, fields):
    if not paths:
        return
    keys = [*paths[0][0], *fields]
    temporary = output.with_suffix(".tmp")
    with (temporary.open("wb") as raw,
          gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as archive,
          io.TextIOWrapper(archive, encoding="utf-8", newline="") as handle):
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for condition, path in paths:
            for row in read_csv(path):
                writer.writerow(condition | row)
    temporary.replace(output)


def _paired(rows, path):
    by_condition = {
        (r["replay_set"], r["case"], r["mode"], r["policy"], r["video"], r["trace"], r["seed"], r["delay_ms"]): r
        for r in rows
    }
    comparisons = []
    targets = [
        ("sf-adaptok", "prefix_only", "adaptok-s128", "qp_only"),
        ("sf-adaptok", "prefix_only", "sf-adaptok-uniform", "prefix_only"),
        ("sf-adaptok", "prefix_only", "sf-adaptok", "fixed"),
        ("ld-a3-l8", "joint", "native-ld", "qp_only"),
        ("hts-a3-l16", "joint", "native-hts", "qp_only"),
        ("ld-a4-l8", "joint", "ld-a3-l8", "joint"),
        ("hts-a4-l8", "joint", "hts-a3-l16", "joint"),
    ]
    metrics = ("pooled_psnr", "lpips", "dists", "deadline_miss_rate", "frame_drop_rate",
               "stall_seconds", "freeze_seconds", "latency_ms_p95", "forward_application_bytes",
               "psnr_qoe", "perceptual_qoe", "prefix_ms", "qp_ms")
    for case in ("ld-a3-l8", "hts-a3-l16"):
        targets.extend((case, policy, case, "joint") for policy in
                       ("fixed", "qp_only", "prefix_only", "content", "deadline_mpc", "oracle"))
        targets.extend((case, "joint", "sf-adaptok", "prefix_only") for _ in (0,))
        targets.extend((case, "joint", "adaptok-s128", "qp_only") for _ in (0,))
        targets.extend((case, "joint", anchor, "prefix_only") for anchor in ("s128", "s96"))
    rng = np.random.default_rng(272026)
    for case, policy, control, ctrl_policy in targets:
        groups = defaultdict(list)
        for key, item in by_condition.items():
            replay_set, name, mode, method, video, trace, seed, delay = key
            other = by_condition.get((replay_set, control, mode, ctrl_policy, video, trace, seed, delay))
            if (name, method) == (case, policy) and other is not None:
                groups[replay_set, mode, delay, video, trace].append(
                    {m: item[m] - other[m] for m in metrics if m in item and m in other}
                )
        settings = {(replay_set, mode, delay) for replay_set, mode, delay, _, _ in groups}
        for replay_set, mode, delay in sorted(settings):
            selected = [(video, {m: mean(r[m] for r in values if m in r)
                                 for m in metrics if any(m in r for r in values)})
                        for (key, m, d, video, trace), values in groups.items()
                        if (key, m, d) == (replay_set, mode, delay)]
            videos = sorted({name for name, _ in selected})
            averages = {f"delta_{metric}": mean(row[metric] for _, row in selected if metric in row)
                        for metric in metrics if any(metric in row for _, row in selected)}
            result = {"case": case, "policy": policy, "control": control, "control_policy": ctrl_policy,
                      "mode": mode, "replay_set": replay_set, "delay_ms": delay,
                      "video_trace_pairs": len(selected), "videos": len(videos),
                      "delta_display_psnr_db": averages.pop("delta_pooled_psnr"), **averages}
            if len(selected) >= 6 and len(videos) >= 3:
                cluster = [mean(row["pooled_psnr"] for name, row in selected if name == video)
                           for video in videos]
                draws = rng.choice(cluster, (5000, len(cluster)), replace=True)
                lo, hi = np.percentile(np.mean(draws, axis=1), [2.5, 97.5])
                result.update(ci95_low=float(lo), ci95_high=float(hi))
            comparisons.append(result)
    write_csv(path, comparisons)


def _scales(rows):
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


def _psnr_calibration(results):
    """Recover the original Train-only PSNR pilot freeze from exact clip rows."""
    required = {"s128": {"car-turn", "surf", "train", "mallard-fly"}, "s96": {"car-turn"}}
    grouped = defaultdict(list)
    for row in read_csv(results / "static_rd/curves_by_clip.csv"):
        if row["cohort"] == "calibration" and row["video"] in required.get(row["case"], ()):
            grouped[row["case"], row["stage"]].append(row)
    if len(grouped) != 14:
        return {}
    observed = []
    for (case, stage), rows in sorted(grouped.items()):
        clips = {row["video"] for row in rows}
        if clips != required[case]:
            return {}
        count = sum(int(row["frames"]) for row in rows)
        mse = sum(float(row["mse"]) * int(row["frames"]) for row in rows) / count
        observed.append({"case": case, "stage": int(stage), "train_videos": ",".join(sorted(clips)),
                         "pooled_psnr": psnr(mse)})
    write_csv(results / "manifests/qoe_psnr_train_points.csv", observed)
    return _scales(observed)


def freeze_qoe(results, perceptual_roots):
    folder = results / "manifests"
    path = folder / "qoe_calibration.json"
    prior = json.loads(path.read_bytes()) if path.is_file() else {}
    observed = {}
    for root in perceptual_roots:
        for curve in sorted(root.glob("calibration/*/*/*/rd/curve.csv")):
            case, video, qp = curve.relative_to(root / "calibration").parts[:3]
            if video == "car-turn" and qp in ("qp32", "native_budget"):
                observed[case] = [{"case": case, "video": video, "origin": root.name, **r} for r in read_csv(curve)]
    plan = json.loads((folder / "perceptual_calibration_plan.json").read_bytes())
    missing = sorted(set(plan["cases"]) - observed.keys())
    if missing:
        raise ValueError(f"missing predeclared perceptual Train profiles: {missing}")
    actual = [row for case in plan["cases"] for row in observed[case]]
    write_csv(folder / "qoe_perceptual_train_points.csv", actual)
    metrics = [{k: float(r[k]) for k in ("lpips", "dists")} for r in actual]
    scales = _psnr_calibration(results) | prior | _scales(metrics)
    if "pooled_psnr" not in scales:
        raise ValueError("missing predeclared PSNR Train pilot points")
    write_json(path, scales)
    write_json(folder / "qoe_calibration_provenance.json", {
        "cohort": "train", "method": "10th and 90th percentile, clip to [0, 1]",
        "psnr_previously_frozen": "pooled_psnr" in prior, "perceptual_points": len(actual),
        "psnr_input_table": "qoe_psnr_train_points.csv",
        "perceptual_cases": {case: observed[case][0]["origin"] for case in plan["cases"]},
        "validation_inputs_for_normalization": 0,
    })


def comparison_controls(results, fixed_root, balanced_root):
    output = results / "static_rd"
    if fixed_root:
        rows = []
        cases = {"pht_ld": "ld-a3-l8", "pht_hts": "hts-a3-l16"}
        for codec, case in cases.items():
            path = fixed_root / codec / "comparison.csv"
            if path.is_file():
                rows.extend({"case": case, **r} for r in read_csv(path))
        write_csv(output / "reference_history.csv", rows)
    if balanced_root:
        rows = []
        for path in sorted(balanced_root.glob("historical/*/blackswan/*/rd/curve.csv")):
            _, case, video, qp = path.relative_to(balanced_root).parts[:4]
            if qp in ("qp32", "native_budget"):
                rows.extend({"case": case, "video": video, "qp": qp, **r} for r in read_csv(path))
        write_csv(output / "blackswan_qp32_control.csv", rows)


def calibration_bandwidths(results, points, plan):
    table = []
    cases = plan["cases"]
    calibration = plan["calibration"]
    for case in cases:
        observed = [row for row in points if row["cohort"] == "calibration" and row["case"] == case
                    and row["clips"] == len(calibration["videos"]) and row["closed_reference_chain"] == "True"]
        for capacity in calibration["bandwidth_candidates_mbps"]:
            low_rate = [row for row in observed if row["wire_mbps_without_hello"] <= capacity]
            best = max(low_rate, key=lambda row: row["pooled_psnr"], default=None)
            note = "within_measured_budget" if best else "no_measured_closed_loop_point"
            if not observed:
                note = "calibration_incomplete"
            row = {"case": case, "link_mbps": capacity, "status": note, "physical_points": len(observed)}
            if best:
                for k in ("qp", "stage", "frames", "wire_mbps_without_hello", "pooled_psnr"):
                    row[k] = best[k]
            table.append(row)
    write_csv(results / "manifests/calibration_bandwidths.csv", table)


def export_replay_provenance(roots, artifacts, results):
    rows = []
    for cohort in ("calibration", "historical", "frozen"):
        for path in sorted((artifacts / cohort).glob("*/*/manifest.json")):
            rows.append({"artifact": str(path.relative_to(artifacts)), "provenance": json.loads(path.read_bytes())})
    for directory in roots:
        for phase in ("dynamic", "ablation"):
            for path in sorted((directory / phase).glob("*/*/*-request.json")):
                request = json.loads(path.read_bytes())
                rows.append({"artifact": str(path.relative_to(directory)), "replay_set": directory.name,
                             "request": request})
    write_json(results / "manifests/experiment_runs.json", rows)
    trace_paths = sorted(results.glob("**/manifests/traces/*.txt"))
    hashes = {str(path.relative_to(results)): sha256(path) for path in trace_paths}
    swift = Path("third_party/swift/streamer/datasets/test/oboe_trace_2")
    hashes[str(swift)] = sha256(ROOT / swift)
    write_json(results / "manifests/trace_hashes.json", hashes)


def sockets(results):
    rows = []
    archives = []
    for path in sorted((results / "socket").glob("*/*/socket.json")):
        case, mode = path.parent.parent.name, path.parent.name
        if case == "e2":
            case, mode = mode, "netem"
        archives.append((case, mode, json.loads(path.read_bytes())))
    for path in sorted((results / "socket/e3").rglob("cross_host.json")):
        report = json.loads(path.read_bytes())
        mode = "cross-host sm86" if "sm86" in path.parts else "cross-host"
        archives.append((report["case"], mode, report))
    for case, mode, report in archives:
        sender = report["sender"]
        names = ("forward_application_bytes", "forward_control_bytes", "codec_payload_bytes",
                 "codec_container_bytes_at_sent_boundaries", "data_framing_bytes",
                 "reverse_application_bytes")
        data = {k: sender[k] for k in names}
        rx = report["receiver"]
        rows.append({"case": case, "mode": mode, "frames": rx["frames"],
                     "frame_drops": rx["frame_drops"], "deadline_misses": rx["deadline_misses"],
                     "reconstruction_format": rx.get("reconstruction_format", "NUT/ffv1"),
                     "byte_difference": report["byte_difference"], "independent_processes": True,
                     "independent_hosts": report.get("independent_hosts", False),
                     "preencode_platform": report.get("preencode"), **data})
    write_csv(results / "socket" / "summary.csv", rows)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--replays", type=Path, action="append")
    p.add_argument("--fixed-reference", type=Path)
    p.add_argument("--balanced", type=Path)
    p.add_argument("--perceptual-calibration", type=Path, action="append")
    p.add_argument("--plan", type=Path, default=ROOT / "configs/experiments/unified.yaml")
    args = p.parse_args()
    points = curves(args.artifacts, args.results)
    calibration_bandwidths(args.results, points, yaml.safe_load(args.plan.read_text()))
    if args.perceptual_calibration:
        freeze_qoe(args.results, args.perceptual_calibration)
    comparison_controls(args.results, args.fixed_reference, args.balanced)
    timing = runtime(args.results)
    roots = args.replays or [args.artifacts]
    dynamic = dynamics(roots, args.results)
    export_replay_provenance(roots, args.artifacts, args.results)
    socket = sockets(args.results)
    write_json(args.results / "manifests/available_evidence.json",
               {"rd_points": len(points), "runtime_runs": len(timing), "socket_sessions": len(socket),
                **dynamic})


if __name__ == "__main__":
    main()
