"""Triple 0-drift DREC audit (k_ref=1, k_ref=5, dynamic 5<->1) and Calibration priors for pht_tok_ld_v3_dual."""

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
DEFAULT_V3_WEIGHTS = ROOT / "artifacts/weights/pht_tok_ld_v3_dual"


def _audit_mode(
    weights: Path,
    *,
    tag: str,
    backend_ref: int,
    schedule_name: str,
    device: str = "cuda:0",
) -> dict[str, Any]:
    cohorts = json.loads(COHORT_MANIFEST.read_bytes())
    cal_car = next(v for v in cohorts["calibration"] if v["name"] == "car-turn")
    vs = read_prepared(Path(cal_car["path"]))
    n = len(vs.pts_us)
    ref_yuv = cached_ref_yuv(vs, f"audit_{cal_car['name']}_{n}f")

    _seed(272026)
    b = build_backend(
        BackendConfig("pht_ld", variant="drec", layers=8, reference_stage=backend_ref, checkpoint=weights, device=device)
    )
    enc = b.create_encoder()
    dec_trunc = b.create_decoder(isolated=b.capabilities.isolate_native_peers)
    dec_prog = b.create_decoder(isolated=b.capabilities.isolate_native_peers)

    enc_ms_list: list[float] = []
    dec_ms_by_stage: dict[int, list[float]] = {s: [] for s in range(1, 9)}
    bytes_by_stage: dict[int, list[int]] = {s: [] for s in range(1, 9)}
    rec_by_stage: dict[int, list[np.ndarray]] = {s: [] for s in range(1, 9)}
    rec_trunc_frames: list[np.ndarray] = []
    max_ref_drift = 0
    drift_frames = 0
    ref_commit_ok = True

    try:
        enc.reset()
        dec_trunc.reset()
        dec_prog.reset()
        rx_trunc = ProgressiveReceiver(dec_trunc, b.identity, b.capabilities)
        rx_prog = ProgressiveReceiver(dec_prog, b.identity, b.capabilities)
        gop = b.capabilities.effective_gop(129)
        queue = FrameAssembler(vs, b.capabilities, gop)
        idx = 0

        while ready := queue.take(n):
            batch, intra = ready
            if schedule_name == "alternating":
                frame_ref = 1 if intra else (5 if ((idx % 8) < 4) else 1)
            else:
                frame_ref = 1 if intra else backend_ref
            idx += 1

            t_e0 = time.perf_counter()
            u = enc.encode(batch, qp=48, force_intra=intra, reference_stage=frame_ref)
            enc_ms_list.append((time.perf_counter() - t_e0) * 1000.0)
            d = u.descriptor

            rx_trunc.begin_unit(d)
            target_t = d.full_stage if d.is_intra else d.reference_stage
            trunc_bytes = u.payload[: d.end_offset(target_t)]
            rx_trunc.append_bytes(d.unit_id, 0, trunc_bytes)
            res_t = rx_trunc.decode(d.unit_id, target_t)
            if not res_t.reference_committed:
                ref_commit_ok = False
            rgb_t = [to_uint8(res_t.frames[fi]).copy() for fi in range(d.valid_frames)]
            for arr_hwc in rgb_t:
                rec_trunc_frames.append(arr_hwc.transpose(2, 0, 1))
            rx_trunc.retire(d.unit_id)

            rx_prog.begin_unit(d)
            prev = 0
            for stg in range(1, d.full_stage + 1):
                delta = u.delta(prev, stg)
                rx_prog.append_bytes(d.unit_id, d.end_offset(prev), delta)
                t_d0 = time.perf_counter()
                res_p = rx_prog.decode(d.unit_id, stg)
                wall_dec_ms = (time.perf_counter() - t_d0) * 1000.0
                prev = stg
                if d.is_intra and stg == d.full_stage:
                    arr_list = [to_uint8(res_p.frames[fi]).transpose(2, 0, 1) for fi in range(d.valid_frames)]
                    for s_fill in range(1, 9):
                        for arr in arr_list:
                            assert np.isfinite(arr).all(), f"{tag}: non-finite intra decode"
                            rec_by_stage[s_fill].append(arr)
                        bytes_by_stage[s_fill].append(len(trunc_bytes))
                        dec_ms_by_stage[s_fill].append(wall_dec_ms)
                elif not d.is_intra:
                    for fi in range(d.valid_frames):
                        u8_hwc = to_uint8(res_p.frames[fi]).copy()
                        if stg == d.reference_stage:
                            drift = int(np.max(np.abs(u8_hwc.astype(np.int16) - rgb_t[fi].astype(np.int16))))
                            max_ref_drift = max(max_ref_drift, drift)
                            if drift > 0:
                                drift_frames += 1
                        arr = u8_hwc.transpose(2, 0, 1)
                        assert np.isfinite(arr).all(), f"{tag}: non-finite inter decode at stage {stg}"
                        rec_by_stage[stg].append(arr)
                    bytes_by_stage[stg].append(_coalesced_wire_bytes(d, stg))
                    dec_ms_by_stage[stg].append(wall_dec_ms)
            rx_prog.retire(d.unit_id)
    finally:
        enc.close()
        dec_trunc.close()
        dec_prog.close()

    if not ref_commit_ok:
        raise RuntimeError(f"{tag} ({schedule_name}): reference_committed returned False")
    if max_ref_drift != 0:
        raise RuntimeError(
            f"{tag} ({schedule_name}): reference drift detected! max_abs_diff={max_ref_drift}, drift_frames={drift_frames}"
        )

    src_arr = np.asarray(vs.frames)
    trunc_arr = np.stack(rec_trunc_frames)
    trunc_vmaf = float(np.mean(compute_vmaf_cached(ref_yuv, trunc_arr, threads=16)))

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
        "schedule": schedule_name,
        "weights": str(weights),
        "video": cal_car["name"],
        "frames": n,
        "qp": 48,
        "backend_reference_stage": backend_ref,
        "bitstream_config": b.identity.bitstream_config,
        "max_ref_drift": max_ref_drift,
        "trunc_stream_vmaf": round(trunc_vmaf, 3),
        "mean_enc_ms": round(float(np.mean(enc_ms_list)), 2),
        "stages": stage_stats,
    }
    print(
        f"[AUDIT {tag}/{schedule_name}] drift={max_ref_drift}, trunc_vmaf={trunc_vmaf:.2f}, "
        f"enc={report['mean_enc_ms']}ms, S1={stage_stats['1']}, S5={stage_stats['5']}, S8={stage_stats['8']}",
        flush=True,
    )
    return report


def audit_v3_dual_drec(weights: Path, *, device: str = "cuda:0") -> dict[str, Any]:
    """Run all three 0-drift DREC checks: pure k_ref=1, pure k_ref=5, alternating 5<->1."""
    return {
        "kref1": _audit_mode(weights, tag="pht_ld_v3_dual", backend_ref=1, schedule_name="pure_kref1", device=device),
        "kref5": _audit_mode(weights, tag="pht_ld_v3_dual", backend_ref=5, schedule_name="pure_kref5", device=device),
        "alternating_5_1": _audit_mode(
            weights, tag="pht_ld_v3_dual", backend_ref=5, schedule_name="alternating", device=device
        ),
    }


def freeze_v3_prior(
    weights: Path,
    out_dir: Path,
    *,
    tag: str,
    default_ref: int,
    k_refs: tuple[int, ...],
    device: str = "cuda:0",
) -> Path:
    """Freeze calibration-only stage-prior.json with VMAF + ref_tier_rows for requested k_refs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prior_path = out_dir / "stage-prior.json"
    cohorts = json.loads(COHORT_MANIFEST.read_bytes())
    cal_videos = cohorts["calibration"]
    _seed(272026)

    b_main = build_backend(
        BackendConfig(
            "pht_ld", variant="drec", layers=8, reference_stage=default_ref, checkpoint=weights, device=device
        )
    )
    if prior_path.is_file():
        existing = json.loads(prior_path.read_bytes())
        if existing.get("ref_tier_rows") and existing.get("codec", {}).get("bitstream_config") == b_main.identity.bitstream_config:
            have_krefs = {int(r["reference_stage"]) for r in existing["ref_tier_rows"] if not r["intra"]}
            if set(k_refs).issubset(have_krefs):
                StagePriorEstimator.load(prior_path, b_main.identity)
                print(f"[{tag}] Reuse validated prior: {prior_path}", flush=True)
                return prior_path

    qps = b_main.capabilities.qp_candidates or (16, 32, 48, 63)
    profiles: list[dict[str, Any]] = []
    for vent in cal_videos:
        v = read_prepared(Path(vent["path"]))
        n = min(len(v.pts_us), 64)
        v_slice = PreparedVideo(v.path, v.frames[:n], v.pts_us[:n], v.fps, v.metadata)
        for qp in qps:
            base = out_dir / vent["name"] / f"qp{qp}"
            asset = encode_video(
                v_slice, b_main, base / "asset", qp=qp, gop_frames=129,
                effective={"backend": b_main.identity.backend, "variant": b_main.identity.variant, "reference_stage": default_ref},
            )
            profiles.append(profile_codec(asset, v_slice, b_main, base / "rd", device=device, perceptual=False))
    freeze_prior(profiles, prior_path)
    manifest = json.loads(prior_path.read_bytes())

    cal_slices: list[tuple[PreparedVideo, Path]] = []
    for vent in cal_videos:
        v = read_prepared(Path(vent["path"]))
        n = min(len(v.pts_us), 64)
        vs = PreparedVideo(v.path, v.frames[:n], v.pts_us[:n], v.fps, v.metadata)
        cal_slices.append((vs, cached_ref_yuv(vs, f"cal_{vent['name']}_{n}f")))

    ref_tier_grouped: dict[tuple[bool, int, int, int], list[dict[str, Any]]] = {}
    for kref in k_refs:
        b = (
            b_main
            if kref == default_ref
            else build_backend(
                BackendConfig("pht_ld", variant="drec", layers=8, reference_stage=kref, checkpoint=weights, device=device)
            )
        )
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
        if kref == default_ref or intra:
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

    est = StagePriorEstimator.load(prior_path, b_main.identity)
    if len(est.ref_tier_rows) != len(ref_tier_rows):
        raise RuntimeError(f"{tag}: prior verification mismatch")
    print(f"[{tag}] Frozen prior: {prior_path} ({len(updated_rows)} rows, {len(ref_tier_rows)} ref_tier_rows, k_refs={k_refs})",
          flush=True)
    return prior_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DEFAULT_V3_WEIGHTS)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    weights = args.weights.resolve()
    audit_report = audit_v3_dual_drec(weights, device=args.device)
    write_json(CAL_ROOT / "pht_ld_v3_drec_audit.json", audit_report)

    freeze_v3_prior(
        weights, CAL_ROOT / "pht_ld_v3_kref1_l8",
        tag="pht_ld_v3_kref1_l8", default_ref=1, k_refs=(1,), device=args.device,
    )
    freeze_v3_prior(
        weights, CAL_ROOT / "pht_ld_v3_l8",
        tag="pht_ld_v3_l8", default_ref=5, k_refs=(1, 2, 5), device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
