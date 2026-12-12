"""E1 Codec Performance, Progressive Prefix RD (VMAF/PSNR/LPIPS), BD-Rate, and Incremental Decode Benchmark."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from adaptivetokstream.asset import encode_video
from adaptivetokstream.backends.contracts import FrameBatch
from adaptivetokstream.backends.registry import BackendConfig, build_backend
from adaptivetokstream.cli import _seed
from adaptivetokstream.media import PreparedVideo, read_prepared, write_json
from adaptivetokstream.metrics import QualityMetrics, aggregate_quality, compute_vmaf, _resolve_vmaf_binary, _write_yuv420p
from adaptivetokstream.profiling import profile_codec, write_csv
from benchmarks.baselines.hevc import _encode_decode_clip
from benchmarks.eval_scale_models import bjontegaard_delta

ROOT = Path(__file__).resolve().parents[1]
COHORT_MANIFEST = ROOT / "artifacts/dynamic_streaming_eval/manifests/video_cohorts.json"
OUT_DIR = ROOT / "artifacts/dynamic_streaming_eval/e1_codec"
NATIVE_PY = os.environ.get("ATS_NATIVE_PYTHON", sys.executable)
PHT_WEIGHTS = Path(os.environ.get("ATS_PHT_TOK_WEIGHTS", ROOT / "artifacts/weights/PHT-Tok"))
SF_WEIGHTS = Path(os.environ.get("ATS_SF_ADAPTOK_WEIGHTS", ROOT / "artifacts/weights/SF-AdapTok"))
ADAPTOK_WEIGHTS = Path(os.environ.get("ATS_ADAPTOK_WEIGHTS", ROOT / "artifacts/weights/AdapTok"))
NATIVE_WEIGHTS = Path(os.environ.get("ATS_OFFICIAL_WEIGHTS", Path.home() / "CP-AdapTok/checkpoints"))
ADAPTOK_PY = os.environ.get(
    "ATS_ADAPTOK_PYTHON",
    str(Path.home() / "CP-AdapTok/.venv-adaptok-official/bin/python"),
)


def _cached_ref_yuv(vname: str, ref_rgb: np.ndarray) -> Path:
    ref_dir = Path("/dev/shm/ats_vmaf_refs")
    ref_dir.mkdir(parents=True, exist_ok=True)
    ref_path = ref_dir / f"{vname}_{ref_rgb.shape[0]}_{ref_rgb.shape[3]}x{ref_rgb.shape[2]}.yuv"
    if not ref_path.is_file():
        tmp = ref_path.with_suffix(".tmp.yuv")
        _write_yuv420p(ref_rgb, tmp)
        tmp.replace(ref_path)
    return ref_path


def _vmaf_worker_task(args: tuple[str, np.ndarray, str]) -> float:
    ref_yuv_str, rec_rgb, binary = args
    _, _, h, w = rec_rgb.shape
    with tempfile.TemporaryDirectory(prefix="ats-vmaf-", dir="/dev/shm") as scratch:
        dis = Path(scratch) / "dis.yuv"
        out_j = Path(scratch) / "out.json"
        _write_yuv420p(rec_rgb, dis)
        subprocess.run(
            [binary, "-r", ref_yuv_str, "-d", str(dis), "-w", str(w), "-h", str(h),
             "-p", "420", "-b", "8", "--threads", "8", "--json", "-o", str(out_j)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        frames = json.loads(out_j.read_bytes())["frames"]
        return float(np.mean([float(f["metrics"]["vmaf"]) for f in frames]))


def _vmaf_parallel_batch(vname: str, ref_rgb: np.ndarray, recs: list[np.ndarray]) -> list[float]:
    if not recs:
        return []
    binary = _resolve_vmaf_binary()
    if binary is None:
        return [0.0] * len(recs)
    ref_yuv = str(_cached_ref_yuv(vname, ref_rgb))
    tasks = [(ref_yuv, rec, binary) for rec in recs]
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, len(recs))) as pool:
        return list(pool.map(_vmaf_worker_task, tasks))


def _slice_video(video: PreparedVideo, max_frames: int) -> PreparedVideo:
    n = min(len(video.pts_us), max_frames)
    if n == len(video.pts_us):
        return video
    return PreparedVideo(video.path, video.frames[:n], video.pts_us[:n], video.fps, video.metadata)


def _to_u8_tchw(fr: Any) -> np.ndarray:
    if isinstance(fr, torch.Tensor):
        if fr.dtype == torch.uint8:
            return fr.detach().cpu().numpy()
        return fr.detach().clamp(0, 1).mul(255).round().to(dtype=torch.uint8).cpu().numpy()
    arr = np.asarray(fr)
    return arr if arr.dtype == np.uint8 else np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)


def _profile_backend_family(
    family_tag: str,
    specs: list[dict[str, Any]],
    video_entries: list[dict[str, Any]],
    out_dir: Path,
    device: str,
    *,
    max_frames: int = 80,
) -> list[dict[str, Any]]:
    _seed(272026)
    out_dir.mkdir(parents=True, exist_ok=True)
    fast_metrics = QualityMetrics(device, perceptual=True, batch_size=8, include_dists=False)
    full_metrics = QualityMetrics(device, perceptual=True, batch_size=4, include_dists=True)
    rows: list[dict[str, Any]] = []

    for sp in specs:
        tag = sp["tag"]
        cfg = BackendConfig(
            sp["backend"],
            variant=sp.get("variant"),
            layers=sp.get("layers"),
            checkpoint=Path(sp["checkpoint"]),
            device=device,
        )
        backend = build_backend(cfg)
        qps = sp["qps"]
        target_videos = sp.get("videos", video_entries)
        for vent in target_videos:
            vname = vent["name"]
            vpath = Path(vent["path"])
            print(f"[E1]   {tag} / {vname} ...", flush=True)
            video = _slice_video(read_prepared(vpath), max_frames)
            fps = float(video.fps)
            nframes = len(video.pts_us)
            dur_s = nframes / fps
            arr_ref = np.asarray(video.frames[:nframes])
            for qp in qps:
                qp_tag = f"qp{qp}" if qp is not None else "native"
                run_dir = out_dir / tag / vname / qp_tag
                summary_path = run_dir / "e1_summary.json"
                if summary_path.is_file():
                    rows.extend(json.loads(summary_path.read_bytes()))
                    continue
                asset = encode_video(
                    video, backend, run_dir / "asset", qp=qp, gop_frames=129,
                    effective={"backend": backend.identity.backend, "variant": backend.identity.variant, "layers": sp.get("layers")},
                )
                dec = backend.create_decoder()
                units = list(asset)
                stage_cnt = backend.capabilities.layers
                incremental = backend.capabilities.incremental_entropy_decode
                stage_recs = [np.empty_like(arr_ref) for _ in range(stage_cnt)]
                stage_dec_ms = [0.0 for _ in range(stage_cnt)]
                try:
                    # Warmup unit 0 across stages before timing
                    if units:
                        u0 = units[0]
                        for s in range(1, u0.descriptor.full_stage + 1):
                            if incremental:
                                dec.decode_fragment(u0.descriptor, u0.descriptor.end_offset(s - 1), u0.delta(s - 1, s), s, render=True)
                            else:
                                dec.decode_fragment(u0.descriptor, 0, u0.prefix(s), s, render=True)
                        dec.retire(u0.descriptor.unit_id)
                        dec.reset()

                    for u in units:
                        d = u.descriptor
                        f0 = d.frame_ids[0]
                        cnt = d.valid_frames
                        if incremental:
                            # Incremental entropy decode across stages 1..full_stage
                            prev_off = 0
                            cum_ent = 0.0
                            for stg in range(1, d.full_stage + 1):
                                end_off = d.end_offset(stg)
                                res = dec.decode_fragment(d, prev_off, u.payload[prev_off:end_off], stg, render=True)
                                f_u8 = _to_u8_tchw(res.frames)
                                stage_recs[stg - 1][f0 : f0 + cnt] = f_u8
                                cum_ent += float(res.cost.entropy_ms or 0.0)
                                stage_dec_ms[stg - 1] += cum_ent + float(res.cost.reconstruction_ms or 0.0) + float(res.cost.stitching_ms or 0.0)
                                prev_off = end_off
                            for stg in range(d.full_stage + 1, stage_cnt + 1):
                                stage_recs[stg - 1][f0 : f0 + cnt] = stage_recs[d.full_stage - 1][f0 : f0 + cnt]
                                stage_dec_ms[stg - 1] += stage_dec_ms[d.full_stage - 1] if False else 0.0
                        else:
                            for stg in range(1, d.full_stage + 1):
                                res = dec.decode_fragment(d, 0, u.prefix(stg), stg, render=True)
                                f_u8 = _to_u8_tchw(res.frames)
                                stage_recs[stg - 1][f0 : f0 + cnt] = f_u8
                                stage_dec_ms[stg - 1] += float(res.cost.elapsed_ms)
                            for stg in range(d.full_stage + 1, stage_cnt + 1):
                                stage_recs[stg - 1][f0 : f0 + cnt] = stage_recs[d.full_stage - 1][f0 : f0 + cnt]
                        dec.retire(d.unit_id)
                finally:
                    dec.close()

                # Compute PSNR, MS-SSIM, LPIPS on prefix stages, plus DISTS on full stage, & parallel VMAF
                if stage_cnt > 1:
                    qual_per_stage = fast_metrics.compare_prefixes(arr_ref, stage_recs[:-1])
                    qual_per_stage.append(full_metrics.frames(arr_ref, stage_recs[-1]))
                else:
                    qual_per_stage = [full_metrics.frames(arr_ref, stage_recs[0])]
                vmaf_by_stage = _vmaf_parallel_batch(vname, arr_ref, stage_recs)
                per_stage_rows: list[dict[str, Any]] = []
                for stg in range(1, stage_cnt + 1):
                    agg = aggregate_quality(qual_per_stage[stg - 1])
                    total_bytes = sum(u.descriptor.end_offset(min(stg, u.descriptor.full_stage)) for u in units)
                    container_bytes = sum(u.descriptor.container_bytes(min(stg, u.descriptor.full_stage)) for u in units)
                    per_stage_rows.append({
                        "tag": tag,
                        "backend": sp["backend"],
                        "variant": sp.get("variant"),
                        "layers": stage_cnt,
                        "video": vname,
                        "source": vent["source"],
                        "qp": qp if qp is not None else -1,
                        "stage": stg,
                        "is_full": stg == stage_cnt,
                        "frames": nframes,
                        "mbps": round(total_bytes * 8.0 / dur_s / 1e6, 5),
                        "total_bytes": int(total_bytes),
                        "container_bytes": int(container_bytes),
                        "container_pct": round(100.0 * container_bytes / max(1, total_bytes), 3),
                        "vmaf": round(vmaf_by_stage[stg - 1], 4),
                        "mean_frame_psnr": round(float(agg["mean_frame_psnr"]), 4),
                        "pooled_psnr": round(float(agg["pooled_psnr"]), 4),
                        "ms_ssim": round(float(agg.get("ms_ssim", 0.0)), 5),
                        "lpips": round(float(agg.get("lpips", 0.0)), 5),
                        "dists": round(float(agg.get("dists", 0.0)), 5),
                        "decode_fps": round(nframes * 1000.0 / max(1e-3, stage_dec_ms[stg - 1]), 2),
                    })
                write_json(summary_path, per_stage_rows)
                rows.extend(per_stage_rows)
        del backend
        torch.cuda.empty_cache()
    return rows


def _run_traditional_e1(video_entries: list[dict[str, Any]], out_dir: Path, device: str) -> list[dict[str, Any]]:
    cache_path = out_dir / "traditional_e1.json"
    if cache_path.is_file():
        return json.loads(cache_path.read_bytes())
    metrics = QualityMetrics(device, perceptual=True, batch_size=4, include_dists=True)
    rows: list[dict[str, Any]] = []
    configs = [
        ("x265_zerolatency", "libx265", ["-c:v", "libx265", "-preset", "ultrafast", "-tune", "zerolatency", "-x265-params", "log-level=error:keyint=65:min-keyint=65", "-pix_fmt", "yuv420p"]),
        ("x265_fast", "libx265", ["-c:v", "libx265", "-preset", "fast", "-x265-params", "log-level=error:keyint=65:min-keyint=65", "-pix_fmt", "yuv420p"]),
        ("x264_zerolatency", "libx264", ["-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-g", "65", "-pix_fmt", "yuv420p"]),
    ]
    for vent in video_entries:
        video = _slice_video(read_prepared(Path(vent["path"])), 80)
        fps = float(video.fps)
        nframes = len(video.pts_us)
        dur_s = nframes / fps
        arr_ref = np.asarray(video.frames[:nframes])
        ref_yuv = _cached_ref_yuv(vent["name"], arr_ref)
        binary = _resolve_vmaf_binary()
        bitrates = (300, 600, 1200, 2500, 5000)
        for tag, _cname, base_args in configs:
            recons: list[np.ndarray] = []
            meta_rows: list[tuple[int, int, dict[str, float]]] = []
            for kbps in bitrates:
                args = [*base_args, "-b:v", f"{kbps}k", "-maxrate", f"{int(kbps * 1.25)}k", "-bufsize", f"{kbps * 2}k"]
                nbytes, recon = _encode_decode_clip(arr_ref, fps, args, "mp4")
                q_rows = metrics.frames(arr_ref, recon)
                agg = aggregate_quality(q_rows)
                recons.append(recon)
                meta_rows.append((kbps, nbytes, agg))
            if binary:
                with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
                    vmaf_vals = list(pool.map(_vmaf_worker_task, [(str(ref_yuv), rec, binary) for rec in recons]))
            else:
                vmaf_vals = [0.0] * len(recons)
            for (kbps, nbytes, agg), vmaf_mean in zip(meta_rows, vmaf_vals, strict=True):
                rows.append({
                    "tag": tag,
                    "backend": tag,
                    "variant": "cbr",
                    "layers": 1,
                    "video": vent["name"],
                    "source": vent["source"],
                    "qp": kbps,
                    "stage": 1,
                    "is_full": True,
                    "frames": nframes,
                    "mbps": round(nbytes * 8.0 / dur_s / 1e6, 5),
                    "total_bytes": int(nbytes),
                    "container_bytes": 0,
                    "container_pct": 0.0,
                    "vmaf": round(vmaf_mean, 4),
                    "mean_frame_psnr": round(float(agg["mean_frame_psnr"]), 4),
                    "pooled_psnr": round(float(agg["pooled_psnr"]), 4),
                    "ms_ssim": round(float(agg.get("ms_ssim", 0.0)), 5),
                    "lpips": round(float(agg.get("lpips", 0.0)), 5),
                    "dists": round(float(agg.get("dists", 0.0)), 5),
                    "decode_fps": 0.0,
                })
    write_json(cache_path, rows)
    return rows


def _measure_throughput_and_incremental(video_path: Path, out_dir: Path, device: str) -> dict[str, Any]:
    """E1.5 + E1.6: Exclusive H100 1080p encode/decode/serial FPS, peak VRAM, & incremental vs full decode."""
    out_path = out_dir / "throughput_and_incremental.json"
    if out_path.is_file():
        return json.loads(out_path.read_bytes())
    video = read_prepared(video_path)
    frames_arr = np.asarray(video.frames[:96])
    pts_arr = video.pts_us[:96]
    specs = [
        ("pht_ld_l8", "pht_ld", "drec", 8, PHT_WEIGHTS),
        ("pht_ld_l16", "pht_ld", "drec", 16, PHT_WEIGHTS),
        ("pht_hts_l8", "pht_hts", "drec", 8, PHT_WEIGHTS),
        ("pht_hts_l16", "pht_hts", "drec", 16, PHT_WEIGHTS),
        ("native_ld", "native_ld", "drec", None, NATIVE_WEIGHTS),
        ("native_hts", "native_hts", "drec", None, NATIVE_WEIGHTS),
    ]
    results: dict[str, Any] = {}
    for tag, bname, var, layers, ckpt in specs:
        backend = build_backend(BackendConfig(bname, variant=var, layers=layers, checkpoint=ckpt, device=device))
        enc = backend.create_encoder()
        dec = backend.create_decoder()
        fpu = backend.capabilities.frames_per_unit
        batches: list[FrameBatch] = []
        idx = 0
        while idx < len(frames_arr):
            step = 1 if idx == 0 else min(fpu, len(frames_arr) - idx)
            ids = tuple(range(idx, idx + step))
            batches.append(FrameBatch(frames_arr[idx : idx + step], ids, pts_arr[idx : idx + step]))
            idx += step

        # Warmup first 2 units
        for b in batches[:2]:
            u = enc.encode(b, qp=32)
            s_full = u.descriptor.full_stage
            dec.decode_fragment(u.descriptor, 0, u.prefix(s_full), s_full, render=True)
        enc.reset()
        dec.reset()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        enc_ms = dec_ms = serial_ms = 0.0
        units = []
        t_s0 = time.perf_counter()
        for b in batches:
            te0 = time.perf_counter()
            u = enc.encode(b, qp=32)
            torch.cuda.synchronize()
            enc_ms += (time.perf_counter() - te0) * 1000.0
            units.append(u)
            td0 = time.perf_counter()
            s_full = u.descriptor.full_stage
            dec.decode_fragment(u.descriptor, 0, u.prefix(s_full), s_full, render=True)
            torch.cuda.synchronize()
            dec_ms += (time.perf_counter() - td0) * 1000.0
        serial_ms = (time.perf_counter() - t_s0) * 1000.0
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)

        # Steady-state (exclude unit 0 I-frame)
        n_steady = len(frames_arr) - len(batches[0].frame_ids)
        enc.reset(); dec.reset()
        steady_enc_ms = steady_dec_ms = 0.0
        for ui, b in enumerate(batches):
            te0 = time.perf_counter()
            u = enc.encode(b, qp=32)
            torch.cuda.synchronize()
            dt_e = (time.perf_counter() - te0) * 1000.0
            td0 = time.perf_counter()
            s_full = u.descriptor.full_stage
            dec.decode_fragment(u.descriptor, 0, u.prefix(s_full), s_full, render=True)
            torch.cuda.synchronize()
            dt_d = (time.perf_counter() - td0) * 1000.0
            if ui >= 1:
                steady_enc_ms += dt_e
                steady_dec_ms += dt_d

        # E1.6: Incremental rANS decode vs Repeated Full decode on P-units
        inc_compare: dict[str, Any] = {}
        if layers is not None and len(units) >= 3:
            dec.reset()
            dec.decode_fragment(units[0].descriptor, 0, units[0].prefix(1), 1, render=False)
            t_inc = 0.0
            prev_off = 0
            for stg in range(1, layers + 1):
                ti0 = time.perf_counter()
                end_off = units[1].descriptor.end_offset(stg)
                dec.decode_fragment(units[1].descriptor, prev_off, units[1].payload[prev_off:end_off], stg, render=(stg == layers))
                torch.cuda.synchronize()
                t_inc += (time.perf_counter() - ti0) * 1000.0
                prev_off = end_off

            dec.reset()
            dec.decode_fragment(units[0].descriptor, 0, units[0].prefix(1), 1, render=False)
            t_rep = 0.0
            for stg in range(1, layers + 1):
                dec.reset()
                dec.decode_fragment(units[0].descriptor, 0, units[0].prefix(1), 1, render=False)
                tr0 = time.perf_counter()
                dec.decode_fragment(units[1].descriptor, 0, units[1].prefix(stg), stg, render=(stg == layers))
                torch.cuda.synchronize()
                t_rep += (time.perf_counter() - tr0) * 1000.0
            inc_compare = {
                "layers": layers,
                "incremental_all_stages_ms": round(t_inc, 3),
                "repeated_full_all_stages_ms": round(t_rep, 3),
                "speedup": round(t_rep / max(1e-3, t_inc), 2),
            }

        enc.close()
        dec.close()
        results[tag] = {
            "encode_fps": round(n_steady * 1000.0 / max(1e-3, steady_enc_ms), 2),
            "decode_fps": round(n_steady * 1000.0 / max(1e-3, steady_dec_ms), 2),
            "serial_fps": round(len(frames_arr) * 1000.0 / max(1e-3, serial_ms), 2),
            "peak_vram_mb": round(peak_vram_mb, 1),
            "incremental_decode": inc_compare,
        }
        del backend
        torch.cuda.empty_cache()
    write_json(out_path, results)
    return results


def _measure_sf_throughput(video_path: Path, out_dir: Path, device: str) -> dict[str, Any]:
    out_path = out_dir / "throughput_sf.json"
    if out_path.is_file():
        return json.loads(out_path.read_bytes())
    video = read_prepared(video_path)
    backend = build_backend(BackendConfig("sf_adaptok", variant="adaptive", checkpoint=SF_WEIGHTS, device=device))
    enc = backend.create_encoder()
    dec = backend.create_decoder()
    b0 = video.batch(0, 4)
    b1 = video.batch(4, 8)
    u0 = enc.encode(b0)
    dec.decode_fragment(u0.descriptor, 0, u0.prefix(7), 7, render=True)
    enc.reset(); dec.reset()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    te0 = time.perf_counter(); u1 = enc.encode(b1); torch.cuda.synchronize(); enc_ms = (time.perf_counter() - te0) * 1000.0
    td0 = time.perf_counter(); dec.decode_fragment(u1.descriptor, 0, u1.prefix(7), 7, render=True); torch.cuda.synchronize(); dec_ms = (time.perf_counter() - td0) * 1000.0
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
    enc.close(); dec.close()
    res = {
        "sf_adaptok": {
            "encode_fps": round(4 * 1000.0 / enc_ms, 2),
            "decode_fps": round(4 * 1000.0 / dec_ms, 2),
            "serial_fps": round(4 * 1000.0 / (enc_ms + dec_ms), 2),
            "chunk_encode_ms": round(enc_ms, 2),
            "chunk_decode_ms": round(dec_ms, 2),
            "peak_vram_mb": round(peak_vram_mb, 1),
        }
    }
    write_json(out_path, res)
    return res


def _compute_bd_summary(all_rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    full_rows = [r for r in all_rows if r["is_full"]]
    for cohort_name, filt in [("all12", lambda r: True), ("uvg7", lambda r: r["source"] == "UVG")]:
        c_rows = [r for r in full_rows if filt(r)]
        def _curve(tag: str) -> tuple[list[float], list[float], list[float]]:
            qps = sorted({r["qp"] for r in c_rows if r["tag"] == tag})
            rates, vmafs, psnrs = [], [], []
            for q in qps:
                sub = [r for r in c_rows if r["tag"] == tag and r["qp"] == q]
                if sub:
                    rates.append(float(np.mean([r["mbps"] for r in sub])))
                    vmafs.append(float(np.mean([r["vmaf"] for r in sub])))
                    psnrs.append(float(np.mean([r["pooled_psnr"] for r in sub])))
            return rates, vmafs, psnrs

        pairs = [
            ("pht_ld_l8", "native_ld"),
            ("pht_ld_l16", "native_ld"),
            ("pht_hts_l8", "native_hts"),
            ("pht_hts_l16", "native_hts"),
        ]
        bd_out = {}
        for test_t, ref_t in pairs:
            r_ref, v_ref, p_ref = _curve(ref_t)
            r_tst, v_tst, p_tst = _curve(test_t)
            if len(r_ref) >= 3 and len(r_tst) >= 3:
                bd_rate_psnr, bd_psnr = bjontegaard_delta(r_ref, p_ref, r_tst, p_tst)
                bd_rate_vmaf, bd_vmaf = bjontegaard_delta(r_ref, v_ref, r_tst, v_tst)
                bd_out[f"{test_t}_vs_{ref_t}"] = {
                    "bd_rate_psnr_pct": round(bd_rate_psnr, 3) if bd_rate_psnr is not None else None,
                    "bd_psnr_db": round(bd_psnr, 4) if bd_psnr is not None else None,
                    "bd_rate_vmaf_pct": round(bd_rate_vmaf, 3) if bd_rate_vmaf is not None else None,
                    "bd_vmaf": round(bd_vmaf, 4) if bd_vmaf is not None else None,
                }
        summary[cohort_name] = bd_out
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=("pht", "sf", "adaptok", "trad", "throughput_pht", "throughput_sf"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    cohorts = json.loads(COHORT_MANIFEST.read_bytes())
    videos = cohorts["streaming_test"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.worker == "pht":
        subset6 = cohorts["pareto_subset_6"]
        specs = [
            {"tag": "pht_ld_l8", "backend": "pht_ld", "variant": "drec", "layers": 8, "checkpoint": str(PHT_WEIGHTS), "qps": [16, 32, 48, 63], "videos": videos},
            {"tag": "pht_ld_l16", "backend": "pht_ld", "variant": "drec", "layers": 16, "checkpoint": str(PHT_WEIGHTS), "qps": [32, 48], "videos": subset6},
            {"tag": "pht_hts_l8", "backend": "pht_hts", "variant": "drec", "layers": 8, "checkpoint": str(PHT_WEIGHTS), "qps": [16, 32, 48, 63], "videos": videos},
            {"tag": "pht_hts_l16", "backend": "pht_hts", "variant": "drec", "layers": 16, "checkpoint": str(PHT_WEIGHTS), "qps": [32, 48], "videos": subset6},
            {"tag": "native_ld", "backend": "native_ld", "variant": "drec", "layers": None, "checkpoint": str(NATIVE_WEIGHTS), "qps": [16, 32, 48, 63], "videos": videos},
            {"tag": "native_hts", "backend": "native_hts", "variant": "drec", "layers": None, "checkpoint": str(NATIVE_WEIGHTS), "qps": [16, 32, 48, 63], "videos": videos},
        ]
        rows = _profile_backend_family("pht", specs, videos, OUT_DIR / "runs", args.device)
        write_json(OUT_DIR / "pht_native_e1.json", rows)
        return 0

    if args.worker == "sf":
        specs = [
            {"tag": "sf_adaptive", "backend": "sf_adaptok", "variant": "adaptive", "layers": None, "checkpoint": str(SF_WEIGHTS), "qps": [None]},
            {"tag": "sf_uniform", "backend": "sf_adaptok", "variant": "uniform", "layers": None, "checkpoint": str(SF_WEIGHTS), "qps": [None]},
        ]
        rows = _profile_backend_family("sf", specs, videos, OUT_DIR / "runs", args.device)
        write_json(OUT_DIR / "sf_e1.json", rows)
        return 0

    if args.worker == "adaptok":
        specs = [
            {"tag": "adaptok_s128", "backend": "adaptok_budget", "variant": "s128", "layers": None, "checkpoint": str(ADAPTOK_WEIGHTS), "qps": [1, 2, 3, 4, 5, 6, 7]},
        ]
        rows = _profile_backend_family("adaptok", specs, cohorts["pareto_subset_6"], OUT_DIR / "runs", args.device, max_frames=80)
        write_json(OUT_DIR / "adaptok_e1.json", rows)
        return 0

    if args.worker == "trad":
        rows = _run_traditional_e1(videos, OUT_DIR, args.device)
        return 0

    if args.worker == "throughput_pht":
        _measure_throughput_and_incremental(Path(videos[0]["path"]), OUT_DIR, args.device)
        return 0

    if args.worker == "throughput_sf":
        _measure_sf_throughput(Path(videos[0]["path"]), OUT_DIR, args.device)
        return 0

    # Orchestrator mode: invoke isolated subprocess per codec family
    base_env = os.environ.copy()
    ext_site = os.environ.get("ATS_EXTENSION_DIR", str(Path.home() / "CP-AdapTok/.build/pht-tok/dual/site"))
    pht_env = {**base_env, "ATS_EXTENSION_DIR": ext_site, "PYTHONPATH": f"{ROOT / 'src'}:{ROOT / 'artifacts/env/native'}:{ext_site}:{ROOT}"}
    sf_env = {**base_env, "PYTHONPATH": f"{ROOT / 'src'}:{ROOT / 'artifacts/env/native'}:{ROOT}"}
    ad_env = {**base_env, "PYTHONPATH": f"{ROOT / 'src'}:{ROOT / 'artifacts/env/adaptok'}:{ROOT}"}

    for w, py, env in [
        ("pht", NATIVE_PY, pht_env),
        ("throughput_pht", NATIVE_PY, pht_env),
        ("sf", NATIVE_PY, sf_env),
        ("throughput_sf", NATIVE_PY, sf_env),
        ("adaptok", ADAPTOK_PY, ad_env),
        ("trad", NATIVE_PY, sf_env),
    ]:
        print(f"[E1] Running worker={w} ...", flush=True)
        subprocess.run(
            [py, "-m", "benchmarks.run_e1_codec_bench", "--worker", w, "--device", args.device],
            cwd=str(ROOT), env=env, check=True,
        )

    all_rows: list[dict[str, Any]] = []
    for fn in ("pht_native_e1.json", "sf_e1.json", "adaptok_e1.json", "traditional_e1.json"):
        all_rows.extend(json.loads((OUT_DIR / fn).read_bytes()))
    write_csv(OUT_DIR / "e1_all_rd.csv", all_rows)
    bd = _compute_bd_summary(all_rows)
    tp = {
        **json.loads((OUT_DIR / "throughput_and_incremental.json").read_bytes()),
        **json.loads((OUT_DIR / "throughput_sf.json").read_bytes()),
    }
    summary = {"bd_rate_summary": bd, "throughput_and_incremental": tp}
    write_json(OUT_DIR / "e1_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
