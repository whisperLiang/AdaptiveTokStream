"""Experiment 1: Offline 1080p DREC Prefix Rate-Distortion & Granularity Comparison (BI r=2 vs Seq r=5 vs Native).

Evaluates exact INT16 DREC rANS wire bytes (with compact_ld), RGB PSNR, VMAF, and decode latency across
the 6 live test 1080p videos (ReadySteadyGo, Beauty, mae_lecture, Jockey, Bosphorus, HoneyBee; first 65 frames,
64 P-frames per clip) at QPs {16, 32, 48, 56}, plus Bjontegaard BD-Rate / BD-VMAF against Native DCVC-UF LD.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmarks.dynamic_eval_common import cached_ref_yuv, compute_vmaf_cached
from benchmarks.freeze_dynamic_calibration import COHORT_MANIFEST
from sumi.backends.ld_wire import compact_unit
from sumi.backends.registry import BackendConfig, build_backend
from sumi.cli import _seed
from sumi.media import FrameAssembler, PreparedVideo, read_prepared, to_uint8, write_json
from sumi.protocol import write_unit

QPS = (16, 32, 48, 56)


def _find_live6_videos() -> list[tuple[str, PreparedVideo]]:
    cohorts = json.loads(COHORT_MANIFEST.read_bytes())
    all_entries: dict[str, str] = {}
    for split in ("streaming_test", "codec_test", "test", "validation", "blind", "holdout"):
        for item in cohorts.get(split, []):
            all_entries.setdefault(item["name"], item["path"])
    targets = ("ReadySteadyGo", "Beauty", "mae_lecture", "Jockey", "Bosphorus", "HoneyBee")
    out: list[tuple[str, PreparedVideo]] = []
    for name in targets:
        if name in all_entries:
            v = read_prepared(Path(all_entries[name]))
            n = min(65, len(v.pts_us))
            out.append((name, PreparedVideo(v.path, v.frames[:n], v.pts_us[:n], v.fps, v.metadata)))
    assert len(out) == 6, f"Expected 6 live test videos, found {[n for n, _ in out]} from keys {list(cohorts.keys())}"
    return out


def _bd_rate(rate_ref: list[float], score_ref: list[float], rate_test: list[float], score_test: list[float]) -> tuple[float, float]:
    """Piecewise cubic / poly3 Bjontegaard BD-rate (%) and BD-metric."""
    lr1 = np.log(np.asarray(rate_ref, dtype=np.float64))
    s1 = np.asarray(score_ref, dtype=np.float64)
    lr2 = np.log(np.asarray(rate_test, dtype=np.float64))
    s2 = np.asarray(score_test, dtype=np.float64)

    # BD-metric (integrate score over overlapping log-rate)
    lo_r, hi_r = max(lr1.min(), lr2.min()), min(lr1.max(), lr2.max())
    bd_m = float("nan")
    if hi_r > lo_r:
        deg = min(3, len(lr1) - 1)
        p1 = np.poly1d(np.polyfit(lr1, s1, deg))
        p2 = np.poly1d(np.polyfit(lr2, s2, deg))
        i1 = np.polyint(p1)
        i2 = np.polyint(p2)
        bd_m = float(((i2(hi_r) - i2(lo_r)) - (i1(hi_r) - i1(lo_r))) / (hi_r - lo_r))

    # BD-rate (integrate log-rate over overlapping score)
    idx1, idx2 = np.argsort(s1), np.argsort(s2)
    s1s, lr1s = s1[idx1], lr1[idx1]
    s2s, lr2s = s2[idx2], lr2[idx2]
    lo_s, hi_s = max(s1s.min(), s2s.min()), min(s1s.max(), s2s.max())
    bd_r = float("nan")
    if hi_s > lo_s:
        deg = min(3, len(s1s) - 1)
        p1 = np.poly1d(np.polyfit(s1s, lr1s, deg))
        p2 = np.poly1d(np.polyfit(s2s, lr2s, deg))
        i1 = np.polyint(p1)
        i2 = np.polyint(p2)
        avg_diff = ((i2(hi_s) - i2(lo_s)) - (i1(hi_s) - i1(lo_s))) / (hi_s - lo_s)
        bd_r = float((math.exp(avg_diff) - 1.0) * 100.0)
    return bd_r, bd_m


def _eval_native(videos: list[tuple[str, PreparedVideo]], native_weights: Path, device: str) -> dict[tuple[str, int], dict[str, float]]:
    _seed(272026)
    b = build_backend(BackendConfig("native_ld", variant="drec", checkpoint=native_weights, device=device))
    enc = b.create_encoder()
    dec = b.create_decoder(isolated=b.capabilities.isolate_native_peers)
    res: dict[tuple[str, int], dict[str, float]] = {}
    try:
        for vname, vs in videos:
            p_ref_vs = PreparedVideo(vs.path, vs.frames[1:], vs.pts_us[1:], vs.fps, vs.metadata)
            ref_yuv = cached_ref_yuv(p_ref_vs, f"bi_exp1_p64_{vname}_{len(p_ref_vs.pts_us)}f")
            for qp in QPS:
                enc.reset()
                dec.reset()
                queue = FrameAssembler(vs, b.capabilities, gop_frames=129)
                p_bytes: list[int] = []
                p_frames_rec: list[np.ndarray] = []
                enc_ms: list[float] = []
                dec_ms: list[float] = []
                idx = 0
                while ready := queue.take(len(vs.pts_us)):
                    batch, intra = ready
                    t0 = time.perf_counter()
                    unit = enc.encode(batch, qp=qp, force_intra=intra)
                    t1 = time.perf_counter()
                    out = dec.decode_fragment(unit.descriptor, 0, unit.payload, 1, render=(not intra))
                    t2 = time.perf_counter()
                    if not intra:
                        assert out.frames is not None
                        p_bytes.append(len(write_unit(unit.descriptor)) + len(unit.payload))
                        p_frames_rec.append(to_uint8(out.frames[0]).transpose(2, 0, 1))
                        enc_ms.append((t1 - t0) * 1000.0)
                        dec_ms.append((t2 - t1) * 1000.0)
                    idx += 1
                rec_np = np.stack(p_frames_rec, axis=0)
                diff = (rec_np.astype(np.float32) - p_ref_vs.frames.astype(np.float32)) / 255.0
                mse_per_f = np.mean(diff * diff, axis=(1, 2, 3))
                psnr = float(np.mean([-10.0 * math.log10(max(float(m), 1e-12)) for m in mse_per_f]))
                vmaf = float(np.mean(compute_vmaf_cached(ref_yuv, rec_np, threads=16)))
                mbps = float(np.mean(p_bytes)) * 8.0 * float(vs.fps) / 1e6
                res[(vname, qp)] = {
                    "bytes": float(np.mean(p_bytes)),
                    "mbps": mbps,
                    "psnr": psnr,
                    "vmaf": vmaf,
                    "enc_ms": float(np.mean(enc_ms)),
                    "dec_ms": float(np.mean(dec_ms)),
                }
                print(f"[Native] {vname:15s} QP={qp:2d} | {np.mean(p_bytes):8.1f} B ({mbps:5.3f} Mb/s) | PSNR {psnr:5.2f} | VMAF {vmaf:5.2f}", flush=True)
    finally:
        enc.close()
        dec.close()
    return res


def _eval_progressive(
    label: str,
    videos: list[tuple[str, PreparedVideo]],
    weights: Path,
    ref_stage: int,
    stages_to_score: tuple[int, ...],
    device: str,
) -> dict[tuple[str, int, int], dict[str, float]]:
    _seed(272026)
    b = build_backend(
        BackendConfig("pht_ld", variant="drec", layers=8, reference_stage=ref_stage, checkpoint=weights, device=device)
    )
    enc = b.create_encoder()
    dec = b.create_decoder(isolated=b.capabilities.isolate_native_peers)
    res: dict[tuple[str, int, int], dict[str, float]] = {}
    try:
        for vname, vs in videos:
            p_ref_vs = PreparedVideo(vs.path, vs.frames[1:], vs.pts_us[1:], vs.fps, vs.metadata)
            ref_yuv = cached_ref_yuv(p_ref_vs, f"bi_exp1_p64_{vname}_{len(p_ref_vs.pts_us)}f")
            for qp in QPS:
                enc.reset()
                dec.reset()
                queue = FrameAssembler(vs, b.capabilities, gop_frames=129)
                bytes_by_s: dict[int, list[int]] = {s: [] for s in stages_to_score}
                rec_by_s: dict[int, list[np.ndarray]] = {s: [] for s in stages_to_score}
                enc_ms: list[float] = []
                while ready := queue.take(len(vs.pts_us)):
                    batch, intra = ready
                    t0 = time.perf_counter()
                    unit = enc.encode(batch, qp=qp, force_intra=intra)
                    t1 = time.perf_counter()
                    if intra:
                        dec.decode_fragment(unit.descriptor, 0, unit.payload, 1, render=False)
                        continue
                    enc_ms.append((t1 - t0) * 1000.0)
                    c_unit = compact_unit(unit)
                    u_hdr_len = len(write_unit(c_unit.descriptor))
                    # Decode sequentially 1..8 on single session so reference commits at ref_stage
                    prev_end = 0
                    for s in range(1, 9):
                        end = unit.descriptor.end_offset(s)
                        want_render = s in stages_to_score
                        out = dec.decode_fragment(unit.descriptor, prev_end, unit.payload[prev_end:end], s, render=want_render)
                        prev_end = end
                        if want_render:
                            assert out.frames is not None
                            bytes_by_s[s].append(u_hdr_len + c_unit.descriptor.end_offset(s))
                            rec_by_s[s].append(to_uint8(out.frames[0]).transpose(2, 0, 1))
                    dec.retire(unit.descriptor.unit_id)
                assert enc.reference_digest() == dec.reference_digest(), f"{label} reference drift on {vname} QP={qp}!"
                parts = []
                for s in stages_to_score:
                    rec_np = np.stack(rec_by_s[s], axis=0)
                    diff = (rec_np.astype(np.float32) - p_ref_vs.frames.astype(np.float32)) / 255.0
                    mse_per_f = np.mean(diff * diff, axis=(1, 2, 3))
                    psnr = float(np.mean([-10.0 * math.log10(max(float(m), 1e-12)) for m in mse_per_f]))
                    vmaf = float(np.mean(compute_vmaf_cached(ref_yuv, rec_np, threads=16)))
                    mean_b = float(np.mean(bytes_by_s[s]))
                    mbps = mean_b * 8.0 * float(vs.fps) / 1e6
                    res[(vname, qp, s)] = {
                        "bytes": mean_b,
                        "mbps": mbps,
                        "psnr": psnr,
                        "vmaf": vmaf,
                        "enc_ms": float(np.mean(enc_ms)),
                    }
                    parts.append(f"S{s}:{vmaf:5.2f}V/{mean_b/1000:5.2f}kB")
                print(f"[{label:6s}] {vname:15s} QP={qp:2d} | " + " | ".join(parts), flush=True)
    finally:
        enc.close()
        dec.close()
    return res


def _eval_native_worker(videos: list[tuple[str, PreparedVideo]], native_weights: Path, device: str, out_json: Path) -> None:
    res = _eval_native(videos, native_weights, device)
    serializable = {f"{v}||{qp}": vals for (v, qp), vals in res.items()}
    write_json(out_json, serializable)


def main() -> None:
    import os
    import subprocess

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-weights", type=Path, default=Path.home() / "CP-AdapTok/checkpoints")
    parser.add_argument("--seq-weights", type=Path, default=ROOT / "artifacts/weights/pht_tok_ld_v3_dual")
    parser.add_argument(
        "--bi-weights", type=Path, default=ROOT / "artifacts/bi_s1s5_experiment/weights/pht_tok_ld_bi_v1"
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "artifacts/bi_s1s5_experiment/exp1_offline_rd_summary.json"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--worker", choices=("all", "native", "pht"), default="all")
    args = parser.parse_args()

    videos = _find_live6_videos()
    vnames = [n for n, _ in videos]
    nat_cache = args.out.parent / "_exp1_native_cache.json"

    if args.worker == "native":
        _eval_native_worker(videos, args.native_weights, args.device, nat_cache)
        return

    print(f"Evaluating 1080p offline RD across {len(videos)} videos: {vnames}", flush=True)
    if not nat_cache.is_file():
        env = os.environ.copy()
        subprocess.run(
            [
                sys.executable, str(Path(__file__).resolve()),
                "--worker", "native",
                "--native-weights", str(args.native_weights),
                "--out", str(args.out),
                "--device", args.device,
            ],
            env=env,
            check=True,
        )
    nat_raw = json.loads(nat_cache.read_bytes())
    nat = {(k.split("||")[0], int(k.split("||")[1])): v for k, v in nat_raw.items()}

    seq = _eval_progressive("Seq-r5", videos, args.seq_weights, 5, (1, 4, 5, 6, 8), args.device)
    bi = _eval_progressive("BI-r2", videos, args.bi_weights, 2, (1, 2, 3, 4, 6, 8), args.device)

    # Aggregate mean across videos for each QP and stage
    mean_table: dict[str, Any] = {"videos": vnames, "qps": list(QPS), "by_qp": {}, "bd_vs_native": {}}
    for qp in QPS:
        qkey = str(qp)
        mean_table["by_qp"][qkey] = {
            "native": {
                k: round(float(np.mean([nat[(v, qp)][k] for v in vnames])), 4)
                for k in ("bytes", "mbps", "psnr", "vmaf", "enc_ms", "dec_ms")
            },
            "seq_r5": {
                f"S{s}": {
                    k: round(float(np.mean([seq[(v, qp, s)][k] for v in vnames])), 4)
                    for k in ("bytes", "mbps", "psnr", "vmaf", "enc_ms")
                }
                for s in (1, 4, 5, 6, 8)
            },
            "bi_r2": {
                f"S{s}": {
                    k: round(float(np.mean([bi[(v, qp, s)][k] for v in vnames])), 4)
                    for k in ("bytes", "mbps", "psnr", "vmaf", "enc_ms")
                }
                for s in (1, 2, 3, 4, 6, 8)
            },
        }

    # Per-video & mean BD-rate / BD-VMAF vs Native LD
    for tag, src, stg in [
        ("Seq_S4_M0Only", seq, 4),
        ("Seq_S5_Ref", seq, 5),
        ("Seq_S8_Full", seq, 8),
        ("BI_S2_S1plusS5_Ref", bi, 2),
        ("BI_S3_plusS2", bi, 3),
        ("BI_S4_plusS2S6", bi, 4),
        ("BI_S8_Full", bi, 8),
    ]:
        bdrs, bdvs, bdr_psnr, bdp = [], [], [], []
        for v in vnames:
            r_nat = [nat[(v, q)]["mbps"] for q in QPS]
            v_nat = [nat[(v, q)]["vmaf"] for q in QPS]
            p_nat = [nat[(v, q)]["psnr"] for q in QPS]
            r_tst = [src[(v, q, stg)]["mbps"] for q in QPS]
            v_tst = [src[(v, q, stg)]["vmaf"] for q in QPS]
            p_tst = [src[(v, q, stg)]["psnr"] for q in QPS]
            br_v, bm_v = _bd_rate(r_nat, v_nat, r_tst, v_tst)
            br_p, bm_p = _bd_rate(r_nat, p_nat, r_tst, p_tst)
            bdrs.append(br_v)
            bdvs.append(bm_v)
            bdr_psnr.append(br_p)
            bdp.append(bm_p)
        mean_table["bd_vs_native"][tag] = {
            "vmaf_bd_rate_pct": round(float(np.nanmean(bdrs)), 3),
            "bd_vmaf": round(float(np.nanmean(bdvs)), 3),
            "psnr_bd_rate_pct": round(float(np.nanmean(bdr_psnr)), 3),
            "bd_psnr_db": round(float(np.nanmean(bdp)), 3),
        }

    write_json(args.out, mean_table)
    print("\n================ SUMMARY BD-RATE VS NATIVE LD (6-VIDEO MEAN) ================", flush=True)
    for tag, vals in mean_table["bd_vs_native"].items():
        print(
            f"  {tag:22s} | VMAF BD-Rate: {vals['vmaf_bd_rate_pct']:+7.2f}% (BD-VMAF {vals['bd_vmaf']:+6.2f}) | "
            f"PSNR BD-Rate: {vals['psnr_bd_rate_pct']:+7.2f}% (BD-PSNR {vals['bd_psnr_db']:+6.3f} dB)",
            flush=True,
        )


if __name__ == "__main__":
    main()
