"""Audit k_ref=1 DREC progressive decoding (Stage 1..8) and freeze k_ref=1 Calibration priors."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from adaptivetokstream.asset import encode_video
from adaptivetokstream.backends.registry import BackendConfig, build_backend
from adaptivetokstream.buffer import ProgressiveReceiver
from adaptivetokstream.cli import _seed
from adaptivetokstream.estimator import StagePriorEstimator
from adaptivetokstream.media import (
    FrameAssembler,
    PreparedVideo,
    read_prepared,
    to_uint8,
    write_json,
)
from adaptivetokstream.profiling import freeze_prior, profile_codec
from benchmarks.dynamic_eval_common import cached_ref_yuv, compute_vmaf_cached
from benchmarks.freeze_dynamic_calibration import COHORT_MANIFEST, _coalesced_wire_bytes

ROOT = Path(__file__).resolve().parents[1]
CAL_ROOT = ROOT / "artifacts/dynamic_streaming_eval/calibration"


def audit_kref1_drec(weights: Path, *, tag: str, device: str = "cuda:0") -> dict[str, Any]:
    """Audit 8-stage DREC truncation & zero reference drift at reference_stage=1 on car-turn (qp=48)."""
    cohorts = json.loads(COHORT_MANIFEST.read_bytes())
    cal_car = next(v for v in cohorts["calibration"] if v["name"] == "car-turn")
    vs = read_prepared(Path(cal_car["path"]))
    n = len(vs.pts_us)
    ref_yuv = cached_ref_yuv(vs, f"audit_{cal_car['name']}_{n}f")

    _seed(272026)
    b = build_backend(
        BackendConfig("pht_ld", variant="drec", layers=8, reference_stage=1, checkpoint=weights, device=device)
    )
    enc = b.create_encoder()
    dec_s1 = b.create_decoder(isolated=b.capabilities.isolate_native_peers)
    dec_s8 = b.create_decoder(isolated=b.capabilities.isolate_native_peers)

    enc_ms_list: list[float] = []
    dec_ms_by_stage: dict[int, list[float]] = {s: [] for s in range(1, 9)}
    bytes_by_stage: dict[int, list[int]] = {s: [] for s in range(1, 9)}
    rec_by_stage: dict[int, list[np.ndarray]] = {s: [] for s in range(1, 9)}
    max_ref_drift_s1 = 0
    drift_frames = 0

    try:
        enc.reset()
        dec_s1.reset()
        dec_s8.reset()
        rx_s1 = ProgressiveReceiver(dec_s1, b.identity, b.capabilities)
        rx_s8 = ProgressiveReceiver(dec_s8, b.identity, b.capabilities)
        gop = b.capabilities.effective_gop(129)
        queue = FrameAssembler(vs, b.capabilities, gop)

        while ready := queue.take(n):
            batch, intra = ready
            t_e0 = time.perf_counter()
            u = enc.encode(batch, qp=48, force_intra=intra)
            enc_ms_list.append((time.perf_counter() - t_e0) * 1000.0)
            d = u.descriptor

            # Path A: decode ONLY Stage 1 for inter frames (exact truncated payload)
            rx_s1.begin_unit(d)
            target_a = d.full_stage if d.is_intra else 1
            trunc_a = u.payload[: d.end_offset(target_a)]
            rx_s1.append_bytes(d.unit_id, 0, trunc_a)
            res_a = rx_s1.decode(d.unit_id, target_a)
            rgb_a = [to_uint8(res_a.frames[fi]).copy() for fi in range(d.valid_frames)]
            rx_s1.retire(d.unit_id)

            # Path B: increment through EVERY prefix stage 1..full_stage on truncated slices
            rx_s8.begin_unit(d)
            prev = 0
            cum_ent_ms = 0.0
            for stg in range(1, d.full_stage + 1):
                delta = u.delta(prev, stg)
                rx_s8.append_bytes(d.unit_id, d.end_offset(prev), delta)
                t_d0 = time.perf_counter()
                res_b = rx_s8.decode(d.unit_id, stg)
                wall_dec_ms = (time.perf_counter() - t_d0) * 1000.0
                prev = stg
                cum_ent_ms += float(res_b.cost.entropy_ms or 0.0)
                if d.is_intra and stg == d.full_stage:
                    arr_list = [to_uint8(res_b.frames[fi]).transpose(2, 0, 1) for fi in range(d.valid_frames)]
                    for s_fill in range(1, 9):
                        for arr in arr_list:
                            assert np.isfinite(arr).all(), f"{tag}: non-finite intra decode"
                            rec_by_stage[s_fill].append(arr)
                        bytes_by_stage[s_fill].append(len(trunc_a))
                        dec_ms_by_stage[s_fill].append(wall_dec_ms)
                elif not d.is_intra:
                    for fi in range(d.valid_frames):
                        u8_hwc = to_uint8(res_b.frames[fi]).copy()
                        if stg == 1:
                            drift = int(np.max(np.abs(u8_hwc.astype(np.int16) - rgb_a[fi].astype(np.int16))))
                            max_ref_drift_s1 = max(max_ref_drift_s1, drift)
                            if drift > 0:
                                drift_frames += 1
                        arr = u8_hwc.transpose(2, 0, 1)
                        assert np.isfinite(arr).all(), f"{tag}: non-finite inter decode at stage {stg}"
                        rec_by_stage[stg].append(arr)
                    bytes_by_stage[stg].append(_coalesced_wire_bytes(d, stg))
                    dec_ms_by_stage[stg].append(wall_dec_ms)
            rx_s8.retire(d.unit_id)
    finally:
        enc.close()
        dec_s1.close()
        dec_s8.close()

    if max_ref_drift_s1 != 0:
        raise RuntimeError(
            f"{tag}: k_ref=1 reference drift detected! max_abs_diff={max_ref_drift_s1}, drift_frames={drift_frames}"
        )

    src_arr = np.asarray(vs.frames)
    stage_stats: dict[str, Any] = {}
    for stg in range(1, 9):
        rec_arr = np.stack(rec_by_stage[stg])
        assert len(rec_arr) == n
        vmaf_vals = compute_vmaf_cached(ref_yuv, rec_arr, threads=16)
        diff = (src_arr.astype(np.float32) - rec_arr.astype(np.float32)) / 255.0
        psnr_vals = [-10.0 * float(np.log10(max(float(m), 1e-12))) for m in np.mean(diff * diff, axis=(1, 2, 3))]
        stage_stats[str(stg)] = {
            "mean_psnr": round(float(np.mean(psnr_vals)), 3),
            "mean_vmaf": round(float(np.mean(vmaf_vals)), 3),
            "mean_wire_bytes": round(float(np.mean(bytes_by_stage[stg])), 1),
            "mean_dec_ms": round(float(np.mean(dec_ms_by_stage[stg])), 2),
        }

    report = {
        "tag": tag,
        "weights": str(weights),
        "video": cal_car["name"],
        "frames": n,
        "qp": 48,
        "reference_stage": 1,
        "bitstream_config": b.identity.bitstream_config,
        "max_ref_drift_s1": max_ref_drift_s1,
        "mean_enc_ms": round(float(np.mean(enc_ms_list)), 2),
        "stages": stage_stats,
    }
    print(f"[AUDIT {tag}] drift={max_ref_drift_s1}, enc={report['mean_enc_ms']}ms, "
          f"S1={stage_stats['1']}, S5={stage_stats['5']}, S8={stage_stats['8']}", flush=True)
    return report


def freeze_kref1_prior(weights: Path, out_dir: Path, *, tag: str, device: str = "cuda:0") -> Path:
    """Freeze calibration-only stage-prior.json (with VMAF + ref_tier_rows) for PHT-LD k_ref=1."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prior_path = out_dir / "stage-prior.json"
    cohorts = json.loads(COHORT_MANIFEST.read_bytes())
    cal_videos = cohorts["calibration"]
    _seed(272026)

    b = build_backend(
        BackendConfig("pht_ld", variant="drec", layers=8, reference_stage=1, checkpoint=weights, device=device)
    )

    if prior_path.is_file():
        existing = json.loads(prior_path.read_bytes())
        if existing.get("ref_tier_rows") and existing.get("codec", {}).get("bitstream_config") == b.identity.bitstream_config:
            StagePriorEstimator.load(prior_path, b.identity)
            print(f"[{tag}] Reuse validated prior: {prior_path}", flush=True)
            return prior_path

    qps = b.capabilities.qp_candidates or (16, 32, 48, 63)
    profiles: list[dict[str, Any]] = []
    for vent in cal_videos:
        v = read_prepared(Path(vent["path"]))
        n = min(len(v.pts_us), 64)
        v_slice = PreparedVideo(v.path, v.frames[:n], v.pts_us[:n], v.fps, v.metadata)
        for qp in qps:
            base = out_dir / vent["name"] / f"qp{qp}"
            asset = encode_video(
                v_slice, b, base / "asset", qp=qp, gop_frames=129,
                effective={"backend": b.identity.backend, "variant": b.identity.variant, "reference_stage": 1},
            )
            profiles.append(profile_codec(asset, v_slice, b, base / "rd", device=device, perceptual=False))
    freeze_prior(profiles, prior_path)
    manifest = json.loads(prior_path.read_bytes())

    cal_slices: list[tuple[PreparedVideo, Path]] = []
    for vent in cal_videos:
        v = read_prepared(Path(vent["path"]))
        n = min(len(v.pts_us), 64)
        vs = PreparedVideo(v.path, v.frames[:n], v.pts_us[:n], v.fps, v.metadata)
        cal_slices.append((vs, cached_ref_yuv(vs, f"cal_{vent['name']}_{n}f")))

    ref_tier_grouped: dict[tuple[bool, int, int, int], list[dict[str, Any]]] = {}
    enc = b.create_encoder()
    dec = b.create_decoder(isolated=b.capabilities.isolate_native_peers)
    try:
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
        if kref == 1 or intra:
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

    # Validate load parity
    est = StagePriorEstimator.load(prior_path, b.identity)
    if len(est.ref_tier_rows) != len(ref_tier_rows):
        raise RuntimeError(f"{tag}: prior verification mismatch")
    print(f"[{tag}] Frozen k_ref=1 prior: {prior_path} ({len(updated_rows)} rows, {len(ref_tier_rows)} ref_tier_rows)",
          flush=True)
    return prior_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    targets = (
        ("pht_ld_v2_kref1_l8", ROOT / "artifacts/weights/pht_tok_ld_v2_joint"),
        ("pht_ld_r1_kref1_l8", ROOT / "artifacts/weights/pht_tok_ld_r1_sfu"),
    )
    audit_reports: dict[str, Any] = {}
    for tag, weights in targets:
        audit_reports[tag] = audit_kref1_drec(weights, tag=tag, device=args.device)
        freeze_kref1_prior(weights, CAL_ROOT / tag, tag=tag, device=args.device)
    write_json(CAL_ROOT / "kref1_drec_audit.json", audit_reports)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
