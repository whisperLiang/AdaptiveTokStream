"""Calibrate frozen 56-QP Sumi prior (k_ref in {1, 2, 4, 8}) on the 4 calibration videos."""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmarks.dynamic_eval_common import cached_ref_yuv, compute_vmaf_cached
from benchmarks.freeze_dynamic_calibration import COHORT_MANIFEST, _coalesced_wire_bytes
from sumi.backends.registry import BackendConfig, build_backend
from sumi.buffer import ProgressiveReceiver
from sumi.cli import _seed
from sumi.estimator import StagePriorEstimator
from sumi.media import FrameAssembler, PreparedVideo, read_prepared, to_uint8, write_json

DEFAULT_WEIGHTS = ROOT / "artifacts/bi_s1s5_experiment/weights/pht_tok_ld_bi_split_v1"
DEFAULT_OUT_PRIOR = ROOT / "artifacts/bi_s1s5_experiment/calibration/pht_ld_bi_split_v1_kref8_l8/stage-prior.json"
CALIBRATION_TIERS: tuple[tuple[int, tuple[int, ...]], ...] = (
    (1, (1, 2, 3, 4, 5, 6, 7, 8)),
    (2, (1, 2, 3, 4, 5, 6, 7, 8)),
    (4, (4, 6, 8)),
    (8, (8,)),
)


def _score_video_stages(
    ref_yuv: Path,
    src_arr: np.ndarray,
    rec_by_stage: dict[int, np.ndarray],
    sample_rows: list[dict[str, Any]],
) -> list[tuple[tuple[bool, int, int, int], dict[str, Any]]]:
    vmaf_by_stage: dict[int, list[float]] = {}
    psnr_by_stage: dict[int, list[float]] = {}
    for stg, rec_arr in rec_by_stage.items():
        vmaf_by_stage[stg] = compute_vmaf_cached(ref_yuv, rec_arr, threads=4)
        diff = (src_arr.astype(np.float32) - rec_arr.astype(np.float32)) / 255.0
        mse_per_f = np.mean(diff * diff, axis=(1, 2, 3))
        psnr_by_stage[stg] = [-10.0 * float(np.log10(max(float(m), 1e-12))) for m in mse_per_f]
    out = []
    for sr in sample_rows:
        stg = sr["stage"]
        fids = sr["frame_ids"]
        vm = float(np.mean([vmaf_by_stage[stg][fi] for fi in fids]))
        ps = float(np.mean([psnr_by_stage[stg][fi] for fi in fids]))
        key = (bool(sr["intra"]), sr["qp"], sr["ref_stage"], stg)
        out.append((key, {
            "frames": sr["frames"], "decode_ms": sr["decode_ms"],
            "wire_bytes": sr["wire_bytes"], "vmaf": vm, "psnr": ps,
        }))
    return out


def _aggregate_ref_rows(
    grouped: dict[tuple[bool, int, int, int], list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for (intra, qp, kref, stg), items in sorted(grouped.items()):
        tot_f = sum(x["frames"] for x in items)
        rows.append({
            "intra": intra, "qp": qp, "reference_stage": kref, "stage": stg,
            "quality": round(sum(x["psnr"] * x["frames"] for x in items) / tot_f, 4),
            "vmaf": round(sum(x["vmaf"] * x["frames"] for x in items) / tot_f, 4),
            "decode_ms": round(float(np.median([x["decode_ms"] for x in items])), 4),
            "wire_bytes_per_frame": round(sum(x["wire_bytes"] for x in items) / tot_f, 4),
            "units": len(items), "frames": tot_f,
        })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PRIOR)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    t0 = time.monotonic()
    _seed(272026)
    cohorts = json.loads(COHORT_MANIFEST.read_bytes())
    cal_videos = cohorts["calibration"]
    cal_slices: list[tuple[PreparedVideo, Path, np.ndarray]] = []
    for vent in cal_videos:
        v = read_prepared(Path(vent["path"]))
        n = min(len(v.pts_us), 32)  # 4 calibration clips * 31 P-frames = 124 P-frames per (qp, k_ref)
        vs = PreparedVideo(v.path, v.frames[:n], v.pts_us[:n], v.fps, v.metadata)
        cal_slices.append((vs, cached_ref_yuv(vs, f"cal_{vent['name']}_{n}f"), np.asarray(vs.frames)))

    b_main = build_backend(
        BackendConfig("pht_ld", variant="drec", layers=8, reference_stage=8, checkpoint=args.weights, device=args.device)
    )
    qps = b_main.capabilities.qp_candidates or tuple(range(8, 64))
    enc = b_main.create_encoder()
    dec = b_main.create_decoder(isolated=False)

    ref_tier_grouped: dict[tuple[bool, int, int, int], list[dict[str, Any]]] = {}
    futures: list[Future] = []
    try:
        gop = b_main.capabilities.effective_gop(129)
        with ThreadPoolExecutor(max_workers=24) as pool:
            for kref, eval_stages in CALIBRATION_TIERS:
                t_k = time.monotonic()
                record_intra = kref == 2
                for qi, qp in enumerate(qps):
                    for vs, ref_yuv, src_arr in cal_slices:
                        enc.reset()
                        dec.reset()
                        rx = ProgressiveReceiver(dec, b_main.identity, b_main.capabilities)
                        queue = FrameAssembler(vs, b_main.capabilities, gop)
                        rec_by_stage_list: dict[int, list[np.ndarray]] = {s: [] for s in eval_stages}
                        sample_rows: list[dict[str, Any]] = []
                        while ready := queue.take(len(vs.pts_us)):
                            batch, intra = ready
                            u = enc.encode(batch, qp=qp, force_intra=intra, reference_stage=(1 if intra else kref))
                            d = u.descriptor
                            rx.begin_unit(d)
                            if d.is_intra:
                                rx.append_bytes(d.unit_id, 0, u.payload)
                                res = rx.decode(d.unit_id, 1)
                                arr = to_uint8(res.frames[0]).transpose(2, 0, 1)
                                for s in eval_stages:
                                    rec_by_stage_list[s].append(arr)
                                if record_intra:
                                    sample_rows.append({
                                        "intra": True, "qp": int(qp), "ref_stage": 1, "stage": 1,
                                        "frames": d.valid_frames, "decode_ms": float(res.cost.native_ms),
                                        "wire_bytes": _coalesced_wire_bytes(d, 1), "frame_ids": d.frame_ids,
                                    })
                            else:
                                prev = 0
                                for stg in eval_stages:
                                    rx.append_bytes(d.unit_id, d.end_offset(prev), u.delta(prev, stg))
                                    res = rx.decode(d.unit_id, stg)
                                    prev = stg
                                    arr = to_uint8(res.frames[0]).transpose(2, 0, 1)
                                    rec_by_stage_list[stg].append(arr)
                                    sample_rows.append({
                                        "intra": False, "qp": int(qp), "ref_stage": kref, "stage": stg,
                                        "frames": d.valid_frames, "decode_ms": float(res.cost.native_ms),
                                        "wire_bytes": _coalesced_wire_bytes(d, stg), "frame_ids": d.frame_ids,
                                    })
                            rx.retire(d.unit_id)

                        stacked = {s: np.stack(lst) for s, lst in rec_by_stage_list.items()}
                        futures.append(pool.submit(_score_video_stages, ref_yuv, src_arr, stacked, sample_rows))
                    if (qi + 1) % 14 == 0 or qi == len(qps) - 1:
                        print(f"  k_ref={kref} GPU done: {qi+1}/{len(qps)} QPs ({time.monotonic() - t_k:.1f}s)", flush=True)
            for idx, fut in enumerate(futures):
                for key, item in fut.result():
                    ref_tier_grouped.setdefault(key, []).append(item)
                if (idx + 1) % 112 == 0 or idx == len(futures) - 1:
                    print(f"  VMAF collected: {idx+1}/{len(futures)} ({time.monotonic() - t0:.1f}s)", flush=True)
    finally:
        enc.close()
        dec.close()

    ref_tier_rows = _aggregate_ref_rows(ref_tier_grouped)
    base_rows = [
        {k: v for k, v in r.items() if k != "reference_stage"}
        for r in ref_tier_rows
        if r["intra"] or int(r["reference_stage"]) == 2
    ]

    codec_doc = asdict(b_main.identity)
    codec_doc["weights_sha256"] = list(b_main.identity.weights_sha256)
    out_doc = {
        "cohort": "calibration",
        "profiles": [],
        "codec": codec_doc,
        "rows": sorted(base_rows, key=lambda r: (bool(r["intra"]), int(r["qp"]), int(r["stage"]))),
        "ref_tier_rows": sorted(
            ref_tier_rows,
            key=lambda r: (bool(r["intra"]), int(r["qp"]), int(r["reference_stage"]), int(r["stage"])),
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, out_doc)

    est = StagePriorEstimator.load(args.out, b_main.identity)
    print(
        f"DONE calibrating Sumi-BI-DynRef prior in {time.monotonic() - t0:.1f}s -> {args.out} "
        f"(rows={len(est.rows)}, ref_tier_rows={len(est.ref_tier_rows)})",
        flush=True,
    )
    for qp in (24, 36, 48, 56, 63):
        parts = []
        for kr in (2, 4, 8):
            row = next(
                r for r in est.ref_tier_rows
                if not r["intra"] and r["qp"] == qp and r["reference_stage"] == kr and r["stage"] == kr
            )
            parts.append(f"r={kr}: {row['wire_bytes_per_frame']/1000:5.2f}kB V={row['vmaf']:5.2f} ({row['quality']:5.2f}dB)")
        print(f"  QP={qp:2d} | " + " | ".join(parts), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
