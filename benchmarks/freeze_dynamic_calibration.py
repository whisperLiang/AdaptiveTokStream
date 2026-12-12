"""Phase 2 Calibration Freeze: stage-priors, QoE normalization, & Group C rho-normalized traces."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from adaptivetokstream.asset import encode_video
from adaptivetokstream.backends.registry import BackendConfig, build_backend
from adaptivetokstream.buffer import ProgressiveReceiver
from adaptivetokstream.cli import _seed
from adaptivetokstream.media import FrameAssembler, PreparedVideo, read_prepared, to_uint8, write_json
from adaptivetokstream.metrics import QualityMetrics
from adaptivetokstream.network import BandwidthTrace
from adaptivetokstream.profiling import freeze_prior, profile_codec
from adaptivetokstream.protocol import data_wire_bytes, write_unit
from benchmarks.dynamic_eval_common import cached_ref_yuv, compute_vmaf_cached

ROOT = Path(__file__).resolve().parents[1]
COHORT_MANIFEST = ROOT / "artifacts/dynamic_streaming_eval/manifests/video_cohorts.json"
TRACE_MANIFEST = ROOT / "artifacts/dynamic_streaming_eval/manifests/trace_manifest.json"
E1_SUMMARY = ROOT / "artifacts/dynamic_streaming_eval/e1_codec/e1_all_rd.csv"
CAL_DIR = ROOT / "artifacts/dynamic_streaming_eval/calibration"
SWIFT_ROOT = ROOT / "third_party/swift"

NATIVE_PY = os.environ.get("ATS_NATIVE_PYTHON", sys.executable)
PHT_WEIGHTS = Path(os.environ.get("ATS_PHT_TOK_WEIGHTS", ROOT / "artifacts/weights/PHT-Tok"))
SF_WEIGHTS = Path(os.environ.get("ATS_SF_ADAPTOK_WEIGHTS", ROOT / "artifacts/weights/SF-AdapTok"))
ADAPTOK_WEIGHTS = Path(os.environ.get("ATS_ADAPTOK_WEIGHTS", ROOT / "artifacts/weights/AdapTok"))
NATIVE_WEIGHTS = Path(os.environ.get("ATS_OFFICIAL_WEIGHTS", Path.home() / "CP-AdapTok/checkpoints"))
ADAPTOK_PY = os.environ.get(
    "ATS_ADAPTOK_PYTHON",
    str(Path.home() / "CP-AdapTok/.venv-adaptok-official/bin/python"),
)


def _calibrate_group(specs: list[dict[str, Any]], cal_videos: list[dict[str, Any]], device: str) -> None:
    _seed(272026)
    for sp in specs:
        tag = sp["tag"]
        out_dir = CAL_DIR / tag
        prior_path = out_dir / "stage-prior.json"
        if prior_path.is_file():
            continue
        backend = build_backend(BackendConfig(
            sp["backend"], variant=sp.get("variant"), layers=sp.get("layers"),
            checkpoint=Path(sp["checkpoint"]), device=device,
        ))
        qps = backend.capabilities.qp_candidates or (None,)
        profiles: list[dict[str, Any]] = []
        for vent in cal_videos:
            v = read_prepared(Path(vent["path"]))
            n = min(len(v.pts_us), 64)
            v_slice = PreparedVideo(v.path, v.frames[:n], v.pts_us[:n], v.fps, v.metadata)
            for qp in qps:
                qp_tag = f"qp{qp}" if qp is not None else "native"
                base = out_dir / vent["name"] / qp_tag
                asset = encode_video(
                    v_slice, backend, base / "asset", qp=qp, gop_frames=129,
                    effective={"backend": backend.identity.backend, "variant": backend.identity.variant},
                )
                profiles.append(profile_codec(asset, v_slice, backend, base / "rd", device=device, perceptual=False))
        freeze_prior(profiles, prior_path)
        del backend


def _freeze_group_c_and_qoe(cal_traces: list[dict[str, Any]], test_traces_strat: list[dict[str, Any]]) -> dict[str, Any]:
    # Freeze R_ref as Native DCVC-UF-LD (drec, qp=48) measured calibration bitrate
    nat_prior = json.loads((CAL_DIR / "native_ld/stage-prior.json").read_bytes())
    qp48_rows = [r for r in nat_prior["rows"] if r["qp"] == 48 and not r["intra"]]
    r_ref_mbps = round(float(np.mean([r["wire_bytes_per_frame"] * 30.0 * 8.0 / 1e6 for r in qp48_rows])), 4)

    # Generate Group C rho-normalized traces from 8 stratified dynamic trace shapes
    # (one representative shape per N1..N8 from stratified_test_traces_16[:8])
    rho_values = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0]
    group_c_dir = ROOT / "artifacts/dynamic_streaming_eval/traces/group_c"
    group_c_dir.mkdir(parents=True, exist_ok=True)
    group_c_manifest: dict[str, list[dict[str, Any]]] = {}

    shapes = test_traces_strat[:8]
    for rho in rho_values:
        rho_key = f"rho_{rho:.2f}".replace(".", "p")
        recs: list[dict[str, Any]] = []
        for tr_rec in shapes:
            tr = BandwidthTrace.from_swift(Path(tr_rec["path"]), SWIFT_ROOT)
            raw_m = np.asarray(tr.mbps, dtype=np.float64)
            shape_mean = max(0.05, float(raw_m.mean()))
            target_mean = rho * r_ref_mbps
            scaled_m = np.maximum(0.02, raw_m * (target_mean / shape_mean))
            out_path = group_c_dir / f"{rho_key}_{tr_rec['name']}"
            out_path.write_text("".join(f"{t:.3f} {m:.4f}\n" for t, m in zip(tr.times, scaled_m, strict=True)))
            recs.append({
                "name": out_path.name,
                "base_trace": tr_rec["name"],
                "scenario": tr_rec.get("scenario", "unknown"),
                "rtt_ms": tr_rec.get("rtt_ms", 40.0),
                "jitter_ms": tr_rec.get("jitter_ms", 6.0),
                "rho": rho,
                "target_mean_mbps": round(target_mean, 4),
                "path": str(out_path.resolve()),
            })
        group_c_manifest[rho_key] = recs

    # Freeze auxiliary QoE P10-P90 normalization from calibration PHT-LD rows
    pht_prior = json.loads((CAL_DIR / "pht_ld_l8/stage-prior.json").read_bytes())
    psnrs = [r.get("psnr", r["quality"]) for r in pht_prior["rows"]]
    lpipss = [r["lpips"] for r in pht_prior["rows"] if "lpips" in r]
    msssims = [r["ms_ssim"] for r in pht_prior["rows"] if "ms_ssim" in r]

    frozen = {
        "schema_version": 1,
        "calibration_cohort": "DAVIS2017-train-cal (car-turn, mallard-fly, surf, train)",
        "calibration_traces": [t["name"] for t in cal_traces],
        "R_ref_codec": "native_ld (drec, qp=48)",
        "R_ref_mbps": r_ref_mbps,
        "rho_values": rho_values,
        "group_c_traces": group_c_manifest,
        "qoe_weights_frozen": {"alpha_stall": 2.0, "beta_smooth": 0.5, "gamma_dmr": 1.0},
        "normalization_p10_p90": {
            "vmaf": [25.0, 95.0],
            "psnr": [round(float(np.percentile(psnrs, 10)), 3), round(float(np.percentile(psnrs, 90)), 3)],
            "ms_ssim": [round(float(np.percentile(msssims, 10)), 4), round(float(np.percentile(msssims, 90)), 4)] if msssims else [0.80, 0.97],
            "lpips": [round(float(np.percentile(lpipss, 10)), 4), round(float(np.percentile(lpipss, 90)), 4)] if lpipss else [0.10, 0.45],
        },
    }
    write_json(CAL_DIR / "frozen_calibration_manifest.json", frozen)
    return frozen


def _coalesced_wire_bytes(d, stage: int) -> int:
    end = d.end_offset(stage)
    unit_hdr = len(write_unit(d))
    if d.is_intra or d.reference_stage <= 0 or stage <= d.reference_stage:
        return data_wire_bytes(end) + unit_hdr
    ref_end = d.end_offset(d.reference_stage)
    enh_bytes = end - ref_end
    if d.valid_frames == 1 and enh_bytes <= 6144:
        return data_wire_bytes(end) + unit_hdr
    return data_wire_bytes(ref_end) + data_wire_bytes(enh_bytes) + unit_hdr


def _enrich_vmaf_and_tiers(cal_videos: list[dict[str, Any]], device: str) -> None:
    """Measure per-(qp, reference_stage, stage) VMAF and coalesced wire bytes strictly on Calibration clips."""
    _seed(272026)
    cal_slices: list[tuple[PreparedVideo, Path]] = []
    for vent in cal_videos:
        v = read_prepared(Path(vent["path"]))
        n = min(len(v.pts_us), 64)
        vs = PreparedVideo(v.path, v.frames[:n], v.pts_us[:n], v.fps, v.metadata)
        cal_slices.append((vs, cached_ref_yuv(vs, f"cal_{vent['name']}_{n}f")))

    specs: list[dict[str, Any]] = [
        {"tag": "pht_ld_l8", "backend": "pht_ld", "variant": "drec", "layers": 8,
         "checkpoint": PHT_WEIGHTS, "k_refs": (1, 2, 5), "default_ref": 5},
        {"tag": "pht_ld_l16", "backend": "pht_ld", "variant": "drec", "layers": 16,
         "checkpoint": PHT_WEIGHTS, "k_refs": (10,), "default_ref": 10},
        {"tag": "pht_hts_l8", "backend": "pht_hts", "variant": "drec", "layers": 8,
         "checkpoint": PHT_WEIGHTS, "k_refs": (1, 2, 4), "default_ref": 4},
        {"tag": "native_ld", "backend": "native_ld", "variant": "drec", "layers": None,
         "checkpoint": NATIVE_WEIGHTS, "k_refs": (None,), "default_ref": None},
        {"tag": "native_hts", "backend": "native_hts", "variant": "drec", "layers": None,
         "checkpoint": NATIVE_WEIGHTS, "k_refs": (None,), "default_ref": None},
    ]

    for sp in specs:
        prior_path = CAL_DIR / sp["tag"] / "stage-prior.json"
        if not prior_path.is_file():
            continue
        manifest = json.loads(prior_path.read_bytes())
        is_pht = str(sp["backend"]).startswith("pht_")
        ref_tier_grouped: dict[tuple[bool, int, int, int], list[dict[str, Any]]] = {}

        for kref in sp["k_refs"]:
            b = build_backend(BackendConfig(
                sp["backend"], variant=sp["variant"], layers=sp["layers"],
                reference_stage=kref, checkpoint=sp["checkpoint"], device=device,
            ))
            enc = b.create_encoder()
            dec = b.create_decoder(isolated=b.capabilities.isolate_native_peers)
            try:
                qps = b.capabilities.qp_candidates or (None,)
                gop = b.capabilities.effective_gop(129)
                for qp in qps:
                    for vs, ref_yuv in cal_slices:
                        enc.reset()
                        dec.reset()
                        rx = ProgressiveReceiver(dec, b.identity, b.capabilities)
                        queue = FrameAssembler(vs, b.capabilities, gop)
                        max_st = b.capabilities.layers
                        rec_by_stage: dict[int, list[np.ndarray]] = {s: [] for s in range(1, max_st + 1)}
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
                                if b.capabilities.incremental_entropy_decode:
                                    cum_dec_ms += float(res.cost.entropy_ms or 0.0)
                                    dec_ms = (
                                        cum_dec_ms
                                        + float(res.cost.reconstruction_ms or 0.0)
                                        + float(res.cost.stitching_ms or 0.0)
                                    )
                                else:
                                    dec_ms = float(res.cost.elapsed_ms)
                                rgb_list = [to_uint8(res.frames[fi]).transpose(2, 0, 1) for fi in range(d.valid_frames)]
                                target_stages = range(1, max_st + 1) if (d.is_intra and stg == d.full_stage) else (stg,)
                                for arr in rgb_list:
                                    for ts in target_stages:
                                        rec_by_stage[ts].append(arr)
                                sample_rows.append({
                                    "intra": d.is_intra, "qp": int(qp), "ref_stage": int(d.reference_stage),
                                    "stage": stg, "frames": d.valid_frames, "decode_ms": dec_ms,
                                    "wire_bytes": _coalesced_wire_bytes(d, stg),
                                    "frame_ids": d.frame_ids,
                                })
                            rx.retire(d.unit_id)

                        # Compute per-frame VMAF & PSNR for every stage on this (video, qp, kref)
                        vmaf_by_stage: dict[int, list[float]] = {}
                        psnr_by_stage: dict[int, list[float]] = {}
                        src_arr = np.asarray(vs.frames)
                        for stg in range(1, max_st + 1):
                            if not rec_by_stage[stg]:
                                continue
                            rec_arr = np.stack(rec_by_stage[stg])
                            assert len(rec_arr) == len(src_arr), f"stage {stg} len {len(rec_arr)} != {len(src_arr)}"
                            vmaf_by_stage[stg] = compute_vmaf_cached(ref_yuv, rec_arr, threads=16)
                            diff = (src_arr.astype(np.float32) - rec_arr.astype(np.float32)) / 255.0
                            mse_per_f = np.mean(diff * diff, axis=(1, 2, 3))
                            psnr_by_stage[stg] = [-10.0 * float(np.log10(max(float(m), 1e-12))) for m in mse_per_f]

                        for sr in sample_rows:
                            stg = sr["stage"]
                            fids = sr["frame_ids"]
                            vm_l = vmaf_by_stage.get(stg, [])
                            ps_l = psnr_by_stage.get(stg, [])
                            vm = float(np.mean([vm_l[fi] for fi in fids])) if vm_l else 0.0
                            ps = float(np.mean([ps_l[fi] for fi in fids])) if ps_l else 0.0
                            eff_kref = sr["ref_stage"]
                            key = (sr["intra"], sr["qp"], eff_kref, stg)
                            ref_tier_grouped.setdefault(key, []).append({
                                "frames": sr["frames"], "decode_ms": sr["decode_ms"],
                                "wire_bytes": sr["wire_bytes"], "vmaf": vm, "psnr": ps,
                            })
            finally:
                enc.close()
                dec.close()

        # Build ref_tier_rows & update default rows
        ref_tier_rows: list[dict[str, Any]] = []
        default_lookup: dict[tuple[bool, int, int], dict[str, Any]] = {}
        for (intra, qp, kref, stg), items in sorted(ref_tier_grouped.items()):
            tot_f = sum(x["frames"] for x in items)
            row_obj = {
                "intra": intra,
                "qp": qp,
                "reference_stage": kref,
                "stage": stg,
                "quality": round(sum(x["psnr"] * x["frames"] for x in items) / tot_f, 4),
                "vmaf": round(sum(x["vmaf"] * x["frames"] for x in items) / tot_f, 4),
                "decode_ms": round(float(np.median([x["decode_ms"] for x in items])), 4),
                "wire_bytes_per_frame": round(sum(x["wire_bytes"] for x in items) / tot_f, 4),
                "units": len(items),
                "frames": tot_f,
            }
            ref_tier_rows.append(row_obj)
            if not is_pht or kref == sp["default_ref"] or intra:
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
        if is_pht:
            manifest["ref_tier_rows"] = ref_tier_rows
        write_json(prior_path, manifest)
        print(f"[Calibration Enrich] updated {prior_path.name} ({sp['tag']}): {len(updated_rows)} rows, {len(ref_tier_rows)} ref_tier_rows", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=("pht", "sf", "adaptok"))
    parser.add_argument("--enrich-vmaf-tiers", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    cohorts = json.loads(COHORT_MANIFEST.read_bytes())
    traces = json.loads(TRACE_MANIFEST.read_bytes())
    cal_videos = cohorts["calibration"]

    if args.enrich_vmaf_tiers:
        _enrich_vmaf_and_tiers(cal_videos, args.device)
        return 0

    if args.worker == "pht":
        _calibrate_group([
            {"tag": "pht_ld_l8", "backend": "pht_ld", "variant": "drec", "layers": 8, "checkpoint": str(PHT_WEIGHTS)},
            {"tag": "pht_ld_l16", "backend": "pht_ld", "variant": "drec", "layers": 16, "checkpoint": str(PHT_WEIGHTS)},
            {"tag": "pht_hts_l8", "backend": "pht_hts", "variant": "drec", "layers": 8, "checkpoint": str(PHT_WEIGHTS)},
            {"tag": "pht_hts_l16", "backend": "pht_hts", "variant": "drec", "layers": 16, "checkpoint": str(PHT_WEIGHTS)},
            {"tag": "native_ld", "backend": "native_ld", "variant": "drec", "layers": None, "checkpoint": str(NATIVE_WEIGHTS)},
            {"tag": "native_hts", "backend": "native_hts", "variant": "drec", "layers": None, "checkpoint": str(NATIVE_WEIGHTS)},
        ], cal_videos, args.device)
        return 0

    if args.worker == "sf":
        _calibrate_group([
            {"tag": "sf_adaptive", "backend": "sf_adaptok", "variant": "adaptive", "layers": None, "checkpoint": str(SF_WEIGHTS)},
            {"tag": "sf_uniform", "backend": "sf_adaptok", "variant": "uniform", "layers": None, "checkpoint": str(SF_WEIGHTS)},
        ], cal_videos, args.device)
        return 0

    if args.worker == "adaptok":
        _calibrate_group([
            {"tag": "adaptok_s128", "backend": "adaptok_budget", "variant": "s128", "layers": None, "checkpoint": str(ADAPTOK_WEIGHTS)},
        ], cal_videos, args.device)
        return 0

    base_env = os.environ.copy()
    ext_site = os.environ.get("ATS_EXTENSION_DIR", str(Path.home() / "CP-AdapTok/.build/pht-tok/dual/site"))
    pht_env = {**base_env, "ATS_EXTENSION_DIR": ext_site, "PYTHONPATH": f"{ROOT / 'src'}:{ROOT / 'artifacts/env/native'}:{ext_site}:{ROOT}"}
    sf_env = {**base_env, "PYTHONPATH": f"{ROOT / 'src'}:{ROOT / 'artifacts/env/native'}:{ROOT}"}
    ad_env = {**base_env, "PYTHONPATH": f"{ROOT / 'src'}:{ROOT / 'artifacts/env/adaptok'}:{ROOT}"}

    for w, py, env in [
        ("pht", NATIVE_PY, pht_env),
        ("sf", NATIVE_PY, sf_env),
        ("adaptok", ADAPTOK_PY, ad_env),
    ]:
        print(f"[Phase 2 Calibration] worker={w} ...", flush=True)
        subprocess.run(
            [py, "-m", "benchmarks.freeze_dynamic_calibration", "--worker", w, "--device", args.device],
            cwd=str(ROOT), env=env, check=True,
        )

    frozen = _freeze_group_c_and_qoe(traces["calibration_traces"], traces["stratified_test_traces_16"])
    print(json.dumps({k: v for k, v in frozen.items() if k != "group_c_traces"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
