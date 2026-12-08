"""Static Rate-Distortion & Bjontegaard BD-Rate evaluation for scaled SF-AdapTok and PHT-Tok."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

import numpy as np

from adaptivetokstream.asset import encode_video
from adaptivetokstream.backends.registry import BackendConfig, build_backend
from adaptivetokstream.cli import _seed
from adaptivetokstream.media import read_prepared, write_json
from adaptivetokstream.metrics import QualityMetrics
from adaptivetokstream.metrics import psnr as mse_to_psnr
from adaptivetokstream.profiling import profile_codec, summarize_rd, write_csv

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_UVG7 = [
    "Beauty",
    "Bosphorus",
    "HoneyBee",
    "Jockey",
    "ReadySteadyGo",
    "ShakeNDry",
    "YachtRide",
]
DEFAULT_VAL3 = ["blackswan", "car-roundabout", "dog"]


def bjontegaard_delta(
    r1: list[float],
    q1: list[float],
    r2: list[float],
    q2: list[float],
    *,
    higher_is_better: bool = True,
) -> tuple[float | None, float | None]:
    """Compute (BD-Rate %, BD-Quality delta) using ITU-T VCEG-M33 PCHIP integration in log-rate space."""
    pts1 = sorted((float(r), float(q)) for r, q in zip(r1, q1, strict=True) if r > 0 and math.isfinite(q))
    pts2 = sorted((float(r), float(q)) for r, q in zip(r2, q2, strict=True) if r > 0 and math.isfinite(q))
    if len(pts1) < 3 or len(pts2) < 3:
        return None, None

    lr1 = np.log10([p[0] for p in pts1])
    qv1 = np.array([p[1] for p in pts1], dtype=np.float64)
    lr2 = np.log10([p[0] for p in pts2])
    qv2 = np.array([p[1] for p in pts2], dtype=np.float64)

    # BD-Quality over overlapping log-rate interval
    lo_r = max(float(lr1.min()), float(lr2.min()))
    hi_r = min(float(lr1.max()), float(lr2.max()))
    bd_qual: float | None = None
    if hi_r > lo_r + 1e-6:
        grid_r = np.linspace(lo_r, hi_r, 500)
        try:
            from scipy.interpolate import PchipInterpolator

            f1 = PchipInterpolator(lr1, qv1)
            f2 = PchipInterpolator(lr2, qv2)
            v1, v2 = f1(grid_r), f2(grid_r)
        except ImportError:
            deg1, deg2 = min(3, len(lr1) - 1), min(3, len(lr2) - 1)
            v1 = np.polyval(np.polyfit(lr1, qv1, deg1), grid_r)
            v2 = np.polyval(np.polyfit(lr2, qv2, deg2), grid_r)
        bd_qual = float(np.trapezoid(v2 - v1, grid_r) / (hi_r - lo_r))

    # BD-Rate (%) over overlapping quality interval (require monotone order)
    s_qv1, s_lr1 = zip(*sorted(zip(qv1.tolist(), lr1.tolist(), strict=True)), strict=True)
    s_qv2, s_lr2 = zip(*sorted(zip(qv2.tolist(), lr2.tolist(), strict=True)), strict=True)
    uq1, ulr1 = _dedup_monotone(np.array(s_qv1), np.array(s_lr1))
    uq2, ulr2 = _dedup_monotone(np.array(s_qv2), np.array(s_lr2))
    bd_rate: float | None = None
    if len(uq1) >= 2 and len(uq2) >= 2:
        lo_q = max(float(uq1.min()), float(uq2.min()))
        hi_q = min(float(uq1.max()), float(uq2.max()))
        if hi_q > lo_q + 1e-6:
            grid_q = np.linspace(lo_q, hi_q, 500)
            try:
                from scipy.interpolate import PchipInterpolator

                g1 = PchipInterpolator(uq1, ulr1)
                g2 = PchipInterpolator(uq2, ulr2)
                w1, w2 = g1(grid_q), g2(grid_q)
            except ImportError:
                deg1, deg2 = min(3, len(uq1) - 1), min(3, len(uq2) - 1)
                w1 = np.polyval(np.polyfit(uq1, ulr1, deg1), grid_q)
                w2 = np.polyval(np.polyfit(uq2, ulr2, deg2), grid_q)
            avg_diff = float(np.trapezoid(w2 - w1, grid_q) / (hi_q - lo_q))
            bd_rate = (math.pow(10.0, avg_diff) - 1.0) * 100.0
    _ = higher_is_better
    return bd_rate, bd_qual


def _dedup_monotone(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ux: list[float] = []
    uy: list[float] = []
    for x, y in zip(xs.tolist(), ys.tolist(), strict=True):
        if ux and abs(x - ux[-1]) < 1e-7:
            uy[-1] = min(uy[-1], y)
        else:
            ux.append(x)
            uy.append(y)
    return np.array(ux, dtype=np.float64), np.array(uy, dtype=np.float64)


def _cmd_profile(args: argparse.Namespace) -> None:
    _seed(272026)
    out_tag_dir = args.output / args.tag
    out_tag_dir.mkdir(parents=True, exist_ok=True)
    codec_cfg = BackendConfig(
        args.backend, variant=args.variant, layers=args.layers,
        checkpoint=args.checkpoint, device=args.device,
    )
    backend = build_backend(codec_cfg)
    qps = args.qps if args.qps else (list(backend.capabilities.qp_candidates) or [None])

    videos: list[tuple[str, Path]] = []
    if args.videos:
        for vp in args.videos:
            parent = vp.resolve().parent.name
            cohort_name = "uvg7" if parent == "uvg" else ("val3" if parent == "validation" else "custom")
            videos.append((cohort_name, vp))
    else:
        for name in DEFAULT_UVG7:
            vp = ROOT / "artifacts/data/uvg" / name
            if vp.is_dir():
                videos.append(("uvg7", vp))
        for name in DEFAULT_VAL3:
            vp = ROOT / "artifacts/data/validation" / name
            if vp.is_dir():
                videos.append(("val3", vp))

    points: list[dict[str, Any]] = []
    shared_metrics = QualityMetrics(args.device, perceptual=True, batch_size=8)
    for cohort, vdir in videos:
        source = read_prepared(vdir)
        for qp in qps:
            qtag = f"qp{qp}" if qp is not None else "native"
            asset_dir = out_tag_dir / "assets" / vdir.name / qtag
            rd_dir = out_tag_dir / "rd" / vdir.name / qtag
            asset = encode_video(
                source, backend, asset_dir, qp=qp, gop_frames=args.gop_frames,
                effective={"backend": args.backend, "variant": args.variant},
            )
            rd = profile_codec(
                asset, source, backend, rd_dir, device=args.device,
                perceptual=True, metrics=shared_metrics,
            )
            curve = summarize_rd(rd["rows"], asset)

            p_rows_by_stage: dict[int, list[dict[str, Any]]] = {}
            all_rows_by_stage: dict[int, list[dict[str, Any]]] = {}
            for r in rd["rows"]:
                stg = int(r["stage"])
                all_rows_by_stage.setdefault(stg, []).append(r)
                if not r["intra"] or not backend.capabilities.supports_qp:
                    p_rows_by_stage.setdefault(stg, []).append(r)

            for c in curve:
                stg = int(c["stage"])
                p_list = p_rows_by_stage.get(stg, all_rows_by_stage[stg])
                dec_ms = float(statistics.median(x["decode_ms"] for x in p_list))
                enc_ms = float(statistics.median(x["encode_ms"] for x in p_list))
                p_mse = sum(x["mse"] * x["frames"] for x in p_list) / sum(x["frames"] for x in p_list)
                p_psnr = mse_to_psnr(p_mse)
                pt = {
                    "tag": args.tag,
                    "cohort": cohort,
                    "video": vdir.name,
                    "qp": qp if qp is not None else -1,
                    "stage": stg,
                    "frames": int(c["frames"]),
                    "mbps": round(float(c["mbps"]), 5),
                    "bpp": round(float(c["bpp"]), 6),
                    "pooled_psnr": round(float(c["pooled_psnr"]), 4),
                    "mean_frame_psnr": round(float(c.get("mean_frame_psnr", c["pooled_psnr"])), 4),
                    "p_unit_pooled_psnr": round(float(p_psnr), 4),
                    "ms_ssim": round(float(c.get("ms_ssim", float("nan"))), 5),
                    "lpips": round(float(c.get("lpips", float("nan"))), 5),
                    "dists": round(float(c.get("dists", float("nan"))), 5),
                    "decode_ms": round(dec_ms, 3),
                    "encode_ms": round(enc_ms, 3),
                }
                points.append(pt)
                print(
                    f"[{args.tag}] {vdir.name:14s} qp={qp!s:>4s} S{stg}: "
                    f"{pt['mbps']:6.3f} Mbps | PSNR={pt['mean_frame_psnr']:6.3f} "
                    f"MS-SSIM={pt['ms_ssim']:.4f} LPIPS={pt['lpips']:.4f} dec={pt['decode_ms']:.1f}ms",
                    flush=True,
                )

    payload = {
        "tag": args.tag,
        "backend": args.backend,
        "variant": args.variant,
        "weights_sha256": list(backend.identity.weights_sha256),
        "points": points,
    }
    write_json(out_tag_dir / "model_curves.json", payload)
    write_csv(out_tag_dir / "model_curves.csv", points)


def _mean_curve(points: list[dict[str, Any]], cohort: str) -> list[dict[str, Any]]:
    sub = [p for p in points if p["cohort"] == cohort]
    keys = sorted({(p["qp"], p["stage"]) for p in sub})
    rows: list[dict[str, Any]] = []
    for qp, stg in keys:
        grp = [p for p in sub if p["qp"] == qp and p["stage"] == stg]
        rows.append({
            "qp": qp,
            "stage": stg,
            "videos": len(grp),
            "mbps": round(float(np.mean([g["mbps"] for g in grp])), 4),
            "mean_frame_psnr": round(float(np.mean([g["mean_frame_psnr"] for g in grp])), 3),
            "pooled_psnr": round(float(np.mean([g["pooled_psnr"] for g in grp])), 3),
            "ms_ssim": round(float(np.mean([g["ms_ssim"] for g in grp])), 4),
            "lpips": round(float(np.mean([g["lpips"] for g in grp])), 4),
            "dists": round(float(np.mean([g["dists"] for g in grp])), 4),
            "decode_ms": round(float(np.mean([g["decode_ms"] for g in grp])), 2),
        })
    return rows


def _pairwise_bdrate(
    pts_ref: list[dict[str, Any]],
    pts_test: list[dict[str, Any]],
    cohort: str,
    *,
    filter_stage: int | None = None,
) -> dict[str, Any]:
    vids = sorted({p["video"] for p in pts_ref if p["cohort"] == cohort} & {p["video"] for p in pts_test if p["cohort"] == cohort})
    psnr_bdrates: list[float] = []
    psnr_deltas: list[float] = []
    lpips_bdrates: list[float] = []
    per_video: dict[str, Any] = {}
    for vid in vids:
        a = [p for p in pts_ref if p["cohort"] == cohort and p["video"] == vid and (filter_stage is None or p["stage"] == filter_stage)]
        b = [p for p in pts_test if p["cohort"] == cohort and p["video"] == vid and (filter_stage is None or p["stage"] == filter_stage)]
        bdr_p, bdq_p = bjontegaard_delta(
            [x["mbps"] for x in a], [x["mean_frame_psnr"] for x in a],
            [x["mbps"] for x in b], [x["mean_frame_psnr"] for x in b],
        )
        # Convert LPIPS to 1 - LPIPS so higher is better for BD-rate
        bdr_l, bdq_l = bjontegaard_delta(
            [x["mbps"] for x in a], [1.0 - x["lpips"] for x in a],
            [x["mbps"] for x in b], [1.0 - x["lpips"] for x in b],
        )
        per_video[vid] = {
            "psnr_bdrate_pct": None if bdr_p is None else round(bdr_p, 2),
            "bd_psnr_db": None if bdq_p is None else round(bdq_p, 3),
            "lpips_bdrate_pct": None if bdr_l is None else round(bdr_l, 2),
            "bd_one_minus_lpips": None if bdq_l is None else round(bdq_l, 4),
        }
        if bdr_p is not None:
            psnr_bdrates.append(bdr_p)
        if bdq_p is not None:
            psnr_deltas.append(bdq_p)
        if bdr_l is not None:
            lpips_bdrates.append(bdr_l)
    return {
        "videos": len(vids),
        "psnr_bdrate_mean_pct": round(float(np.mean(psnr_bdrates)), 2) if psnr_bdrates else None,
        "bd_psnr_mean_db": round(float(np.mean(psnr_deltas)), 3) if psnr_deltas else None,
        "lpips_bdrate_mean_pct": round(float(np.mean(lpips_bdrates)), 2) if lpips_bdrates else None,
        "per_video": per_video,
    }


def _cmd_aggregate(args: argparse.Namespace) -> None:
    models: dict[str, Any] = {}
    for mc in sorted(args.static_dir.glob("*/model_curves.json")):
        doc = json.loads(mc.read_bytes())
        models[doc["tag"]] = doc

    agg: dict[str, Any] = {"models": {}, "comparisons": {}}
    flat_rows: list[dict[str, Any]] = []
    for tag, doc in models.items():
        pts = doc["points"]
        cohorts = sorted({p["cohort"] for p in pts})
        agg["models"][tag] = {
            "weights_sha256": doc["weights_sha256"],
            "cohorts": {c: _mean_curve(pts, c) for c in cohorts},
        }
        for c, rows in agg["models"][tag]["cohorts"].items():
            for r in rows:
                flat_rows.append({"tag": tag, "cohort": c, **r})

    pairs = [
        ("sf_scale_vs_v52", "sf_v52_sealed", "sf_scale_7k", [None]),
        ("pht_hts_protected_vs_sealed", "pht_hts_sealed", "pht_hts_protected", [1, 2, 4, 6, 8]),
        ("pht_ld_protected_vs_sealed", "pht_ld_sealed", "pht_ld_protected", [1, 2, 5, 6, 8]),
    ]
    for cname, ref_tag, test_tag, stages in pairs:
        if ref_tag not in models or test_tag not in models:
            continue
        pts_ref = models[ref_tag]["points"]
        pts_test = models[test_tag]["points"]
        cohorts = sorted({p["cohort"] for p in pts_ref} & {p["cohort"] for p in pts_test})
        agg["comparisons"][cname] = {}
        for cohort in cohorts:
            agg["comparisons"][cname][cohort] = {}
            for stg in stages:
                s_key = "all_stages" if stg is None else f"stage_{stg}"
                agg["comparisons"][cname][cohort][s_key] = _pairwise_bdrate(
                    pts_ref, pts_test, cohort, filter_stage=stg
                )

    write_json(args.output, agg)
    write_csv(args.output.with_suffix(".csv"), flat_rows)
    print(f"Wrote static comparison summary to {args.output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    prof = sub.add_parser("profile-model")
    prof.add_argument("--tag", required=True)
    prof.add_argument("--backend", required=True)
    prof.add_argument("--variant", default=None)
    prof.add_argument("--layers", type=int, default=None)
    prof.add_argument("--checkpoint", type=Path, required=True)
    prof.add_argument("--qps", type=int, nargs="*", default=None)
    prof.add_argument("--videos", type=Path, nargs="*", default=None)
    prof.add_argument("--gop-frames", type=int, default=129)
    prof.add_argument("--device", default="cuda:0")
    prof.add_argument("--output", type=Path, default=ROOT / "artifacts/scale_eval/static_rd")
    prof.set_defaults(func=_cmd_profile)

    agg = sub.add_parser("aggregate")
    agg.add_argument("--static-dir", type=Path, default=ROOT / "artifacts/scale_eval/static_rd")
    agg.add_argument("--output", type=Path, default=ROOT / "artifacts/scale_eval/static_summary.json")
    agg.set_defaults(func=_cmd_aggregate)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
