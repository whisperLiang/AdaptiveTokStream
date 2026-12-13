"""Evaluate PHT-LD-v2 offline 12-video E1 RD/BD-Rate and freeze v2 stage-prior calibration."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from adaptivetokstream.asset import encode_video
from adaptivetokstream.backends.registry import BackendConfig, build_backend
from adaptivetokstream.buffer import ProgressiveReceiver
from adaptivetokstream.cli import _seed
from adaptivetokstream.media import (
    FrameAssembler,
    PreparedVideo,
    read_prepared,
    to_uint8,
    write_json,
)
from adaptivetokstream.profiling import freeze_prior, profile_codec, write_csv
from benchmarks.dynamic_eval_common import cached_ref_yuv, compute_vmaf_cached
from benchmarks.eval_scale_models import bjontegaard_delta
from benchmarks.freeze_dynamic_calibration import COHORT_MANIFEST, _coalesced_wire_bytes

ROOT = Path(__file__).resolve().parents[1]
E1_CSV = ROOT / "artifacts/dynamic_streaming_eval/e1_codec/e1_all_rd.csv"


def calibrate_v2_prior(weights: Path, out_dir: Path, device: str = "cuda:0") -> Path:
    """Freeze calibration-only stage-prior.json (with VMAF + ref_tier_rows) for PHT-LD-v2."""
    prior_path = out_dir / "stage-prior.json"
    cohorts = json.loads(COHORT_MANIFEST.read_bytes())
    cal_videos = cohorts["calibration"]
    _seed(272026)

    if not prior_path.is_file():
        backend = build_backend(BackendConfig("pht_ld", variant="drec", layers=8, checkpoint=weights, device=device))
        qps = backend.capabilities.qp_candidates or (16, 32, 48, 63)
        profiles: list[dict[str, Any]] = []
        for vent in cal_videos:
            v = read_prepared(Path(vent["path"]))
            n = min(len(v.pts_us), 64)
            v_slice = PreparedVideo(v.path, v.frames[:n], v.pts_us[:n], v.fps, v.metadata)
            for qp in qps:
                base = out_dir / vent["name"] / f"qp{qp}"
                asset = encode_video(
                    v_slice, backend, base / "asset", qp=qp, gop_frames=129,
                    effective={"backend": backend.identity.backend, "variant": backend.identity.variant},
                )
                profiles.append(profile_codec(asset, v_slice, backend, base / "rd", device=device, perceptual=False))
        freeze_prior(profiles, prior_path)
        del backend

    manifest = json.loads(prior_path.read_bytes())
    if manifest.get("ref_tier_rows"):
        print(f"Reuse existing enriched {prior_path}", flush=True)
        return prior_path

    cal_slices: list[tuple[PreparedVideo, Path]] = []
    for vent in cal_videos:
        v = read_prepared(Path(vent["path"]))
        n = min(len(v.pts_us), 64)
        vs = PreparedVideo(v.path, v.frames[:n], v.pts_us[:n], v.fps, v.metadata)
        cal_slices.append((vs, cached_ref_yuv(vs, f"cal_{vent['name']}_{n}f")))

    ref_tier_grouped: dict[tuple[bool, int, int, int], list[dict[str, Any]]] = {}
    for kref in (1, 2, 5):
        b = build_backend(
            BackendConfig("pht_ld", variant="drec", layers=8, reference_stage=kref, checkpoint=weights, device=device)
        )
        enc = b.create_encoder()
        dec = b.create_decoder(isolated=b.capabilities.isolate_native_peers)
        try:
            qps = b.capabilities.qp_candidates or (16, 32, 48, 63)
            gop = b.capabilities.effective_gop(129)
            for qp in qps:
                for vs, ref_yuv in cal_slices:
                    enc.reset()
                    dec.reset()
                    rx = ProgressiveReceiver(dec, b.identity, b.capabilities)
                    queue = FrameAssembler(vs, b.capabilities, gop)
                    rec_by_stage: dict[int, list[np.ndarray]] = {s: [] for s in range(1, 9)}
                    sample_rows: list[dict[str, Any]] = []
                    while ready := queue.take(len(vs.pts_us)):
                        batch, intra = ready
                        u = enc.encode(batch, qp=qp, force_intra=intra)
                        d = u.descriptor
                        rx.begin_unit(d)
                        prev = 0
                        cum_dec_ms = 0.0
                        for stg in range(1, d.full_stage + 1):
                            rx.append_bytes(d.unit_id, d.end_offset(prev), u.delta(prev, stg))
                            res = rx.decode(d.unit_id, stg)
                            prev = stg
                            cum_dec_ms += float(res.cost.entropy_ms or 0.0)
                            dec_ms = (
                                cum_dec_ms
                                + float(res.cost.reconstruction_ms or 0.0)
                                + float(res.cost.stitching_ms or 0.0)
                            )
                            rgb_list = [to_uint8(res.frames[fi]).transpose(2, 0, 1) for fi in range(d.valid_frames)]
                            target_stages = range(1, 9) if (d.is_intra and stg == d.full_stage) else (stg,)
                            for arr in rgb_list:
                                for ts in target_stages:
                                    rec_by_stage[ts].append(arr)
                            sample_rows.append({
                                "intra": d.is_intra, "qp": int(qp), "ref_stage": int(d.reference_stage),
                                "stage": stg, "frames": d.valid_frames, "decode_ms": dec_ms,
                                "wire_bytes": _coalesced_wire_bytes(d, stg), "frame_ids": d.frame_ids,
                            })
                        rx.retire(d.unit_id)

                    src_arr = np.asarray(vs.frames)
                    vmaf_by_stage: dict[int, list[float]] = {}
                    psnr_by_stage: dict[int, list[float]] = {}
                    for stg in range(1, 9):
                        if not rec_by_stage[stg]:
                            continue
                        rec_arr = np.stack(rec_by_stage[stg])
                        vmaf_by_stage[stg] = compute_vmaf_cached(ref_yuv, rec_arr, threads=16)
                        diff = (src_arr.astype(np.float32) - rec_arr.astype(np.float32)) / 255.0
                        mse_per_f = np.mean(diff * diff, axis=(1, 2, 3))
                        psnr_by_stage[stg] = [-10.0 * float(np.log10(max(float(m), 1e-12))) for m in mse_per_f]

                    for sr in sample_rows:
                        stg = sr["stage"]
                        fids = sr["frame_ids"]
                        vm = float(np.mean([vmaf_by_stage[stg][fi] for fi in fids]))
                        ps = float(np.mean([psnr_by_stage[stg][fi] for fi in fids]))
                        key = (sr["intra"], sr["qp"], sr["ref_stage"], stg)
                        ref_tier_grouped.setdefault(key, []).append({
                            "frames": sr["frames"], "decode_ms": sr["decode_ms"],
                            "wire_bytes": sr["wire_bytes"], "vmaf": vm, "psnr": ps,
                        })
        finally:
            enc.close()
            dec.close()

    ref_tier_rows: list[dict[str, Any]] = []
    default_lookup: dict[tuple[bool, int, int], dict[str, Any]] = {}
    for (intra, qp, kref, stg), items in sorted(ref_tier_grouped.items()):
        tot_f = sum(x["frames"] for x in items)
        row_obj = {
            "intra": intra, "qp": qp, "reference_stage": kref, "stage": stg,
            "quality": round(sum(x["psnr"] * x["frames"] for x in items) / tot_f, 4),
            "vmaf": round(sum(x["vmaf"] * x["frames"] for x in items) / tot_f, 4),
            "decode_ms": round(float(np.median([x["decode_ms"] for x in items])), 4),
            "wire_bytes_per_frame": round(sum(x["wire_bytes"] for x in items) / tot_f, 4),
            "units": len(items), "frames": tot_f,
        }
        ref_tier_rows.append(row_obj)
        if kref == 5 or intra:
            default_lookup[(intra, qp, stg)] = row_obj

    updated_rows = []
    for r in manifest["rows"]:
        hit = default_lookup.get((bool(r["intra"]), int(r["qp"]), int(r["stage"])))
        nr = dict(r)
        if hit is not None:
            nr["vmaf"] = hit["vmaf"]
            nr["wire_bytes_per_frame"] = hit["wire_bytes_per_frame"]
        updated_rows.append(nr)
    manifest["rows"] = updated_rows
    manifest["ref_tier_rows"] = ref_tier_rows
    write_json(prior_path, manifest)
    print(f"Frozen v2 prior: {prior_path} ({len(updated_rows)} rows, {len(ref_tier_rows)} ref_tier_rows)", flush=True)
    return prior_path


def evaluate_e1_v2(weights: Path, out_dir: Path, device: str = "cuda:0") -> dict[str, Any]:
    """Run exact 12-video E1 RD evaluation (Stages 1, 2, 5, 8) for PHT-LD-v2 vs Native & PHT-LD-v1."""
    from adaptivetokstream.backends.contracts import FrameBatch

    cohorts = json.loads(COHORT_MANIFEST.read_bytes())
    videos = cohorts["streaming_test"]
    csv_path = out_dir / "e1_v2_rd.csv"
    if csv_path.is_file():
        v2_rows = list(csv.DictReader(csv_path.open()))
    else:
        import lpips
        import torch

        lpips_net = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
        backend = build_backend(BackendConfig("pht_ld", variant="drec", layers=8, checkpoint=weights, device=device))
        enc = backend.create_encoder()
        dec = backend.create_decoder(isolated=backend.capabilities.isolate_native_peers)
        eval_stages = (1, 2, 5, 8)
        v2_rows = []
        try:
            for vent in videos:
                vname = vent["name"]
                print(f"[E1-v2] {vname} ...", flush=True)
                v = read_prepared(Path(vent["path"]))
                n = min(len(v.pts_us), 80)
                vs_frames = v.frames[:n]
                vs_slice = PreparedVideo(v.path, vs_frames, v.pts_us[:n], v.fps, v.metadata)
                ref_yuv = cached_ref_yuv(vs_slice, f"e1v2_{vname}_{n}")
                src_t = torch.from_numpy(np.asarray(vs_frames)).to(device=device, dtype=torch.float32) / 127.5 - 1.0
                for qp in (16, 32, 48, 63):
                    enc.reset()
                    dec.reset()
                    rec_by_s: dict[int, list[np.ndarray]] = {s: [] for s in eval_stages}
                    bytes_by_s: dict[int, int] = {s: 0 for s in eval_stages}
                    for i in range(n):
                        u = enc.encode(FrameBatch(vs_frames[i : i + 1], (i,), (int(v.pts_us[i]),)), qp=qp, force_intra=(i == 0))
                        d = u.descriptor
                        if d.is_intra:
                            r = dec.decode_fragment(d, 0, u.payload, 1)
                            arr = to_uint8(r.frames[0]).transpose(2, 0, 1)
                            for s in eval_stages:
                                rec_by_s[s].append(arr)
                                bytes_by_s[s] += len(u.payload)
                        else:
                            prev = 0
                            for s in eval_stages:
                                r = dec.decode_fragment(d, d.end_offset(prev), u.delta(prev, s), s)
                                prev = s
                                rec_by_s[s].append(to_uint8(r.frames[0]).transpose(2, 0, 1))
                                bytes_by_s[s] += d.end_offset(s)
                        dec.retire(d.unit_id)
                    for s in eval_stages:
                        rec_arr = np.stack(rec_by_s[s])
                        vmaf_val = float(np.mean(compute_vmaf_cached(ref_yuv, rec_arr, threads=16)))
                        diff = (np.asarray(vs_frames, dtype=np.float32) - rec_arr.astype(np.float32)) / 255.0
                        psnr_val = float(np.mean([-10.0 * np.log10(max(float(m), 1e-12)) for m in np.mean(diff * diff, axis=(1, 2, 3))]))
                        with torch.inference_mode():
                            rec_t = torch.from_numpy(rec_arr).to(device=device, dtype=torch.float32) / 127.5 - 1.0
                            lp_vals = []
                            for b0 in range(0, n, 16):
                                lp_vals.append(lpips_net(src_t[b0 : b0 + 16], rec_t[b0 : b0 + 16]).view(-1).cpu().numpy())
                            lp_val = float(np.mean(np.concatenate(lp_vals)))
                        mbps = bytes_by_s[s] * 8.0 * float(v.fps) / (n * 1e6)
                        v2_rows.append({
                            "tag": "pht_ld_v2_l8", "video": vname, "qp": qp, "stage": s,
                            "frames": n, "total_bytes": bytes_by_s[s], "mbps": round(mbps, 6),
                            "mean_frame_psnr": round(psnr_val, 4), "vmaf": round(vmaf_val, 4),
                            "lpips": round(lp_val, 5),
                        })
        finally:
            enc.close()
            dec.close()
        write_csv(csv_path, v2_rows)

    base_rows = list(csv.DictReader(E1_CSV.open()))
    all_rows = [r for r in base_rows if r["tag"] in ("native_ld", "pht_ld_l8")] + v2_rows

    def curve(tag: str, video: str, stage: int, metric: str) -> tuple[list[float], list[float]]:
        sub = [r for r in all_rows if r["tag"] == tag and r["video"] == video and int(r["stage"]) == stage]
        sub.sort(key=lambda r: float(r["mbps"]))
        return [float(r["mbps"]) for r in sub], [float(r[metric]) for r in sub]

    video_names = sorted({v["name"] for v in videos})
    bd_summary: dict[str, Any] = {}
    for label, tag, stg in (
        ("pht_ld_v1_st5", "pht_ld_l8", 5),
        ("pht_ld_v1_st8", "pht_ld_l8", 8),
        ("pht_ld_v2_st5", "pht_ld_v2_l8", 5),
        ("pht_ld_v2_st8", "pht_ld_v2_l8", 8),
    ):
        vmaf_bdr, bd_vmaf, psnr_bdr, bd_psnr = [], [], [], []
        for vn in video_names:
            r0, v0 = curve("native_ld", vn, 1, "vmaf")
            r1, v1 = curve(tag, vn, stg, "vmaf")
            bdr_v, bdq_v = bjontegaard_delta(r0, v0, r1, v1)
            r0p, p0 = curve("native_ld", vn, 1, "mean_frame_psnr")
            r1p, p1 = curve(tag, vn, stg, "mean_frame_psnr")
            bdr_p, bdq_p = bjontegaard_delta(r0p, p0, r1p, p1)
            if bdr_v is not None and np.isfinite(bdr_v):
                vmaf_bdr.append(float(bdr_v))
            if bdq_v is not None and np.isfinite(bdq_v):
                bd_vmaf.append(float(bdq_v))
            if bdr_p is not None and np.isfinite(bdr_p):
                psnr_bdr.append(float(bdr_p))
            if bdq_p is not None and np.isfinite(bdq_p):
                bd_psnr.append(float(bdq_p))
        bd_summary[label] = {
            "vmaf_bd_rate_pct": round(mean(vmaf_bdr), 3),
            "bd_vmaf": round(mean(bd_vmaf), 4),
            "psnr_bd_rate_pct": round(mean(psnr_bdr), 3),
            "bd_psnr_db": round(mean(bd_psnr), 4),
            "n_videos": len(video_names),
        }

    # Per-QP summary across all 12 videos
    per_qp: list[dict[str, Any]] = []
    grouped = defaultdict(list)
    for r in all_rows:
        grouped[(r["tag"], int(r["qp"]), int(r["stage"]))].append(r)
    for (tag, qp, stg), items in sorted(grouped.items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][2])):
        if tag == "native_ld" or stg in (1, 2, 5, 8):
            per_qp.append({
                "tag": tag, "qp": qp, "stage": stg, "n": len(items),
                "mbps": round(mean(float(x["mbps"]) for x in items), 4),
                "bytes_per_frame": round(mean(float(x["total_bytes"]) / float(x["frames"]) for x in items), 1),
                "psnr_db": round(mean(float(x["mean_frame_psnr"]) for x in items), 3),
                "vmaf": round(mean(float(x["vmaf"]) for x in items), 3),
                "lpips": round(mean(float(x["lpips"]) for x in items), 4),
            })

    summary = {"bd_rate_vs_native_ld": bd_summary, "per_qp_12videos": per_qp}
    write_json(out_dir / "e1_v2_summary.json", summary)
    print("\n=== E1 12-VIDEO BD-RATE VS NATIVE DCVC-LD ===", flush=True)
    for k, v in bd_summary.items():
        print(f"  {k:16s}: VMAF BD-Rate={v['vmaf_bd_rate_pct']:+6.2f}% (BD-VMAF={v['bd_vmaf']:+.3f}) | "
              f"PSNR BD-Rate={v['psnr_bd_rate_pct']:+6.2f}% (BD-PSNR={v['bd_psnr_db']:+.3f} dB)", flush=True)
    print("\n=== E1 12-VIDEO PER-QP COMPARISON ===", flush=True)
    for r in per_qp:
        print(f"  qp={r['qp']:2d} {r['tag']:13s} st={r['stage']} mbps={r['mbps']:6.3f} "
              f"B/f={r['bytes_per_frame']:7.1f} psnr={r['psnr_db']:5.2f} vmaf={r['vmaf']:5.2f} lpips={r['lpips']:.4f}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "artifacts/weights/pht_tok_ld_v2_joint")
    parser.add_argument("--prior-out", type=Path, default=ROOT / "artifacts/dynamic_streaming_eval/calibration/pht_ld_v2_l8")
    parser.add_argument("--e1-out", type=Path, default=ROOT / "artifacts/dynamic_streaming_eval/analysis/ld_p3")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    calibrate_v2_prior(args.weights.resolve(), args.prior_out.resolve(), device=args.device)
    evaluate_e1_v2(args.weights.resolve(), args.e1_out.resolve(), device=args.device)


if __name__ == "__main__":
    main()
