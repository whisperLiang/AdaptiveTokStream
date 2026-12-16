"""Aggregate streaming QoE results across best-performing models and external baselines."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from adaptivetokstream.media import write_json
from adaptivetokstream.profiling import write_csv
from benchmarks.portable_statistics import crossed_bootstrap, live_display_qoe

ROOT = Path(__file__).resolve().parents[1]


def _load_csv_rows(csv_path: Path, method_override: str | None = None, filter_policy: str | None = None) -> list[dict[str, Any]]:
    if not csv_path.is_file():
        return []
    out: list[dict[str, Any]] = []
    with csv_path.open(newline="") as f:
        for r in csv.DictReader(f):
            if filter_policy and r.get("policy") and r["policy"] != filter_policy:
                continue
            row = dict(r)
            if method_override is not None:
                row["method"] = method_override
            for k in (
                "swift_qoe_psnr",
                "swift_qoe_perceptual",
                "live_qoe",
                "mean_psnr_db",
                "pooled_psnr_db",
                "ms_ssim",
                "lpips",
                "dists",
                "playback_fps",
                "miss_rate",
                "rebuffer_ratio",
                "freeze_ratio",
                "stall_s",
                "actual_sent_mbps",
                "bandwidth_utilization",
                "wasted_bytes_ratio",
            ):
                if k in row and row[k] not in ("", None):
                    row[k] = float(row[k])
            out.append(row)
    return out


def _summarize_group(rows: list[dict[str, Any]], primary: str) -> dict[str, Any]:
    methods = sorted({r["method"] for r in rows})
    summary: dict[str, Any] = {"primary_metric": primary, "methods": {}, "paired_comparisons": {}}
    for m in methods:
        sub = [r for r in rows if r["method"] == m]
        summary["methods"][m] = {
            "runs": len(sub),
            "videos": len({r["video"] for r in sub}),
            "traces": len({r["trace"] for r in sub}),
            f"{primary}_mean": round(float(np.mean([r[primary] for r in sub])), 4),
            f"{primary}_median": round(float(np.median([r[primary] for r in sub])), 4),
            "mean_psnr_db": round(float(np.mean([r["mean_psnr_db"] for r in sub])), 3),
            "ms_ssim_mean": round(float(np.mean([r["ms_ssim"] for r in sub])), 4),
            "lpips_mean": round(float(np.mean([r["lpips"] for r in sub])), 4),
            "dists_mean": round(float(np.mean([r.get("dists", float("nan")) for r in sub])), 4),
            "swift_qoe_perceptual_mean": round(float(np.mean([r.get("swift_qoe_perceptual", float("nan")) for r in sub])), 4),
            "fps_mean": round(float(np.mean([r["playback_fps"] for r in sub])), 2),
            "rebuffer_ratio_mean": round(float(np.mean([r.get("rebuffer_ratio", 0.0) for r in sub])), 4),
            "stall_mean_s": round(float(np.mean([r.get("stall_s", 0.0) for r in sub])), 3),
            "sent_mbps_mean": round(float(np.mean([r["actual_sent_mbps"] for r in sub])), 3),
            "miss_rate_mean": round(float(np.mean([r.get("miss_rate", 0.0) for r in sub])), 4),
            "freeze_ratio_mean": round(float(np.mean([r.get("freeze_ratio", 0.0) for r in sub])), 4),
            "wasted_bytes_ratio_mean": round(float(np.mean([r.get("wasted_bytes_ratio", 0.0) for r in sub])), 4),
        }

    videos = sorted({r["video"] for r in rows})
    traces = sorted({r["trace"] for r in rows})
    by_key = {(r["method"], r["video"], r["trace"]): float(r[primary]) for r in rows if primary in r}
    for m_ref in methods:
        for m_test in methods:
            if m_ref >= m_test:
                continue
            common_v = [v for v in videos if all((m, v, t) in by_key for m in (m_ref, m_test) for t in traces)]
            if len(common_v) >= 2 and len(traces) >= 2:
                deltas = np.array(
                    [[[by_key[m_test, v, t] - by_key[m_ref, v, t]] for t in traces] for v in common_v],
                    dtype=np.float64,
                )
                summary["paired_comparisons"][f"{m_test}_minus_{m_ref}"] = crossed_bootstrap(deltas)
            elif len(common_v) == 1 and len(traces) >= 2:
                v0 = common_v[0]
                d1 = np.array([by_key[m_test, v0, t] - by_key[m_ref, v0, t] for t in traces], dtype=np.float64)
                rng = np.random.default_rng(272026)
                idx = rng.integers(0, len(d1), size=(10000, len(d1)))
                boot = d1[idx].mean(axis=1)
                summary["paired_comparisons"][f"{m_test}_minus_{m_ref}"] = {
                    "videos": 1,
                    "traces": len(d1),
                    "mean": round(float(d1.mean()), 4),
                    "median": round(float(np.median(d1)), 4),
                    "ci_95": [round(float(x), 4) for x in np.percentile(boot, [2.5, 97.5])],
                    "paired_win_fraction": round(float(np.mean(d1 > 0)), 4),
                }
    return summary


def _load_live_unified_rows(
    suite_dir: Path,
    method_prefix: str,
    shared_cal: dict[str, Any],
    sla_ms: float,
    allowed_videos: set[str] | None = None,
) -> list[dict[str, Any]]:
    runs_dir = suite_dir / "runs"
    if not runs_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for sj in sorted(runs_dir.rglob("summary.json")):
        doc = json.loads(sj.read_text())
        row = dict(doc["row"])
        if allowed_videos is not None and row.get("video") not in allowed_videos:
            continue
        stats = doc["stats"]
        row["live_qoe_native"] = float(row.get("live_qoe", 0.0))
        row["live_qoe"] = float(live_display_qoe(stats, shared_cal, target_sla_ms=sla_ms))
        row["method"] = f"{method_prefix}:{row['policy']}"
        out.append(row)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale-dir", type=Path, default=ROOT / "artifacts/scale_eval/streaming")
    parser.add_argument("--paper-v2", type=Path, default=ROOT / "artifacts/paper_v2")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/scale_eval/streaming_summary.json")
    args = parser.parse_args()

    doc: dict[str, Any] = {
        "shakendry_20trace_vod": {},
        "uvg7_strat6_vod": {},
        "uvg7_live_d500": {},
        "paper_live_sla": {},
        "swift_track_b_60s": {},
    }
    flat_rows: list[dict[str, Any]] = []

    # 1. ShakeNDry 20-trace VOD (N1_broadband, N2_mobile, N3_stress) with all external baselines
    for panel in ("N1_broadband", "N2_mobile", "N3_stress"):
        rows: list[dict[str, Any]] = []
        rows.extend(_load_csv_rows(args.paper_v2 / f"shvc_grad_{panel}/external_vod_summary.csv"))
        for tag in ("sf_scale_7k", "sf_opt_l7", "sf_opt_l12", "pht_hts_protected", "pht_ld_protected"):
            rows.extend(_load_csv_rows(
                args.scale_dir / f"shakendry_{tag}_v3_{panel}/summary.csv", tag, "vod_waterfill",
            ))
        rows.extend(_load_csv_rows(args.scale_dir / f"swift_restored_track_a/shakendry_{panel}.csv"))
        if rows:
            grp = _summarize_group(rows, "swift_qoe_psnr")
            doc["shakendry_20trace_vod"][panel] = grp
            for m, st in grp["methods"].items():
                flat_rows.append({"suite": f"shakendry_vod_{panel}", "method": m, **st})

    # 2. All 7 UVG x Stratified 6-trace VOD (N1_strat6, N2_strat6, N3_strat6)
    panel_manifest = json.loads((ROOT / "artifacts/scale_eval/panel_scale/panel_manifest.json").read_bytes())
    for spanel, full_panel in (("N1_strat6", "N1_broadband"), ("N2_strat6", "N2_mobile"), ("N3_strat6", "N3_stress")):
        allowed_traces = {item["name"] for item in panel_manifest[spanel]}
        rows = [
            r for r in _load_csv_rows(args.paper_v2 / f"uvg7_external_vod_{full_panel}/external_vod_summary.csv")
            if r["trace"] in allowed_traces
        ]
        for tag in ("sf_scale_7k", "sf_opt_l12", "pht_hts_protected", "pht_ld_protected"):
            rows.extend(_load_csv_rows(args.scale_dir / f"uvg7_{tag}_v3_{spanel}/summary.csv", tag, "vod_waterfill"))
        rows.extend(_load_csv_rows(args.scale_dir / f"swift_restored_track_a/uvg7_{spanel}.csv"))
        if rows:
            grp = _summarize_group(rows, "swift_qoe_psnr")
            doc["uvg7_strat6_vod"][spanel] = grp
            for m, st in grp["methods"].items():
                flat_rows.append({"suite": f"uvg7_vod_{spanel}", "method": m, **st})

    # 3. UVG Live 500ms (3-video comparison)
    live_rows: list[dict[str, Any]] = []
    for tag, pol in (
        ("sf_scale_7k", "prefix_only"),
        ("sf_opt_l7", "prefix_only"),
        ("sf_opt_l12", "prefix_only"),
        ("pht_hts_protected", "deadline_mpc"),
    ):
        live_rows.extend(_load_csv_rows(args.scale_dir / f"live_d500_{tag}/summary.csv", tag, pol))
    if live_rows:
        grp = _summarize_group(live_rows, "live_qoe")
        doc["uvg7_live_d500"] = grp
        for m, st in grp["methods"].items():
            flat_rows.append({"suite": "uvg7_live_d500", "method": m, **st})

    # 4. Paper Live SLA benchmark (150 / 250 / 500 ms across Beauty + ShakeNDry x 4 probes, unified QoE ruler)
    shared_cal = json.loads((args.scale_dir / "cal_pht_hts_protected/qoe_calibration.json").read_bytes())
    paper_live_vids = {"Beauty", "ShakeNDry"}
    for sla in (150, 250, 500):
        sla_key = f"d{sla}"
        s_rows: list[dict[str, Any]] = []
        s_rows.extend(_load_live_unified_rows(args.scale_dir / f"live_paper_pht_hts_protected_v3_{sla_key}", "pht_hts_protected", shared_cal, float(sla)))
        s_rows.extend(_load_live_unified_rows(args.scale_dir / f"live_paper_pht_ld_protected_v3_{sla_key}", "pht_ld_protected", shared_cal, float(sla)))
        s_rows.extend(_load_live_unified_rows(args.scale_dir / f"live_{sla_key}_sf_opt_l12", "sf_opt_l12", shared_cal, float(sla), allowed_videos=paper_live_vids))
        if s_rows:
            grp = _summarize_group(s_rows, "live_qoe")
            doc["paper_live_sla"][sla_key] = grp
            for m, st in grp["methods"].items():
                flat_rows.append({"suite": f"paper_live_{sla_key}", "method": m, **st})

    track_b_path = ROOT / "artifacts/scale_eval/swift_track_b_summary.json"
    if track_b_path.is_file():
        track_b_doc = json.loads(track_b_path.read_bytes())
        doc["swift_track_b_60s"] = track_b_doc
        for m, st in track_b_doc.get("summary", {}).get("methods", {}).items():
            flat_rows.append({"suite": "swift_track_b_60s", "method": m, **st})

    write_json(args.output, doc)
    write_csv(args.output.with_suffix(".csv"), flat_rows)
    print(f"Wrote streaming summary to {args.output}", flush=True)


if __name__ == "__main__":
    main()
