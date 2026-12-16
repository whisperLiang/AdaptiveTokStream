"""Option A: Faithful 1080p codec-level & loss-resilience comparison of official GRACE (NSDI'24)
against Native_LD (DCVC-UF) and converged PHT_v3_k5_Overlap (pht_tok_ld_v3_dual + compact_ld + P0).

Design & scientific fairness:
  - Evaluates all 6 canonical 1080p@30fps test videos (ReadySteadyGo, Beauty, mae_lecture,
    Jockey, Bosphorus, HoneyBee), first N=64 frames (1 I-frame + 63 P-frames, GOP=64).
  - Official UChi-JCL/Grace weights (11 frozen models 64..16384_freeze.model, FP16, exact
    scale_factor mapping from grace-gpu.py), replicate-padded 1920x1080 -> 1920x1088 (mod 64,
    zero aspect-ratio distortion) and cropped back to exact 1920x1080 for libvmaf/PSNR.
  - Generous to GRACE:
      (1) Clean lossless frame 0 (0 I-frame bytes charged) with metrics computed over P-frames 1..63;
      (2) Official Shannon-entropy lower-bound rate (-log2 p, zero packet/arithmetic-coding overhead);
      (3) Best-case randomized element-level packetization (blocksize=1, matching grace-gpu.py L685),
          evaluated both with and without official 128x128 BPG intra-refresh patches, plus GRACE's
          nframe=5 periodic-reset protocol on 4096_freeze.model for direct literature cross-check.
  - Native_LD & PHT_v3_k5_Overlap:
      (1) Exact real entropy-coded bitstream bytes (PHT_v3 uses Level-1 compact_ld S5 wire bytes);
      (2) Real idle-H100 encode/decode timing (including P0 Pass-1 0->S1 and Pass-2 S1->S5);
      (3) Rate-matched lossy-channel comparison at 5%/10%/20% random packet loss using exact
          binomial RS-FEC overhead (residual frame-failure prob <= 1e-3, MTU=1180 B).
  - Strictly GPU-guarded: waits until zero foreign GPU compute PIDs and zero active
    run_rtc_v3_* benchmark processes exist before initializing CUDA.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Remove benchmarks/ from sys.path so benchmarks/baselines never shadows upstream CP-AdapTok baselines!
_BENCH_DIR = str(ROOT / "benchmarks")
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _BENCH_DIR]
for _p in (str(ROOT), str(ROOT / "src"), str(ROOT / "artifacts/env/native")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from adaptivetokstream.backends.contracts import FrameBatch
from adaptivetokstream.backends.ld_wire import compact_unit, native_fragment
from adaptivetokstream.backends.registry import BackendConfig, build_backend
from adaptivetokstream.media import PreparedVideo, read_prepared
from benchmarks import dynamic_eval_common as common
from benchmarks.eval_scale_models import bjontegaard_delta
from benchmarks.run_rtc_v3_overlap_eval import _gpu_compute_pids

COHORT_MANIFEST = ROOT / "artifacts/dynamic_streaming_eval/manifests/video_cohorts.json"
GRACE_ROOT = ROOT / "third_party/grace"
DEFAULT_OUT = ROOT / "artifacts/grace_1080p_comparison"
PHT_V3_WEIGHTS = ROOT / "artifacts/weights/pht_tok_ld_v3_dual"
NATIVE_WEIGHTS = Path(os.environ.get("ATS_OFFICIAL_WEIGHTS", Path.home() / "CP-AdapTok/checkpoints"))
EXT_DUAL = os.environ.get("ATS_EXTENSION_DIR", str(Path.home() / "CP-AdapTok/.build/pht-tok/dual/site"))

VIDEOS = ("ReadySteadyGo", "Beauty", "mae_lecture", "Jockey", "Bosphorus", "HoneyBee")
DCVC_QPS = (8, 16, 24, 32, 40, 48, 56, 63)

# Exact 11 frozen models and scale_factor mapping from third_party/grace/grace-gpu.py L618-630.
GRACE_MODELS: tuple[tuple[str, float], ...] = (
    ("64", 0.25),
    ("128", 0.5),
    ("256", 0.5),
    ("512", 0.5),
    ("1024", 0.5),
    ("2048", 1.0),
    ("4096", 1.0),
    ("6144", 1.0),
    ("8192", 1.0),
    ("12288", 1.0),
    ("16384", 1.0),
)
LOSS_RATES = (0.0, 0.05, 0.10, 0.20)
LOSS_SEEDS = (0,)  # 6 videos x 63 frames x ~1M latent elements = >370M independent trials per point
MTU_PAYLOAD_BYTES = 1180


def _active_rtc_bench_pids() -> set[int]:
    """Detect any live run_rtc_v3_* evaluation script so we never contend on H100."""
    try:
        out = subprocess.check_output(
            ["pgrep", "-f", "run_rtc_v3_(overlap|blind)_eval\\.py"],
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return set()
    return {int(line.strip()) for line in out.splitlines() if line.strip().isdigit()} - {os.getpid()}


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_gpu_completely_idle(
    poll_s: float = 20.0, *, wait_rtc_eval: bool = True, wait_pid: int | None = None
) -> None:
    waited = False
    while True:
        pid_busy = wait_pid is not None and _pid_alive(wait_pid)
        gpu_pids = _gpu_compute_pids() - {os.getpid()}
        rtc_pids = _active_rtc_bench_pids() if wait_rtc_eval else set()
        if not pid_busy and not gpu_pids and not rtc_pids:
            if waited:
                print(time.strftime("%H:%M:%S"), "[GPU-guard] H100 & RTC bench completely idle; starting!", flush=True)
            return
        if not waited:
            print(
                time.strftime("%H:%M:%S"),
                f"[GPU-guard] waiting: wait_pid={wait_pid}({pid_busy}) gpu_pids={sorted(gpu_pids)} rtc_eval_pids={sorted(rtc_pids)}",
                flush=True,
            )
            waited = True
        time.sleep(poll_s)


def _assert_no_foreign_gpu(own_pids: set[int], context: str) -> None:
    foreign = _gpu_compute_pids() - own_pids
    if foreign:
        raise RuntimeError(f"Foreign GPU PIDs {sorted(foreign)} appeared during {context}; aborting to keep timing clean.")


def load_video_paths() -> dict[str, Path]:
    manifest = json.loads(COHORT_MANIFEST.read_bytes())
    by_name = {v["name"]: Path(v["path"]) for v in manifest["streaming_test"]}
    return {name: by_name[name] for name in VIDEOS}


def load_clipped_video(path: Path, n_frames: int) -> PreparedVideo:
    v = read_prepared(path)
    n = min(len(v.pts_us), n_frames)
    return PreparedVideo(v.path, v.frames[:n], v.pts_us[:n], v.fps, v.metadata)


def rs_fec_overhead_factor(mean_frame_bytes: float, loss_p: float, *, window_frames: int = 1, target_fail: float = 1e-3) -> float:
    """Exact minimum RS(n, k) rate expansion n/k achieving Pr[Binomial(n, loss_p) > n - k] <= target_fail."""
    if loss_p <= 0.0:
        return 1.0
    k_frame = max(1, math.ceil(mean_frame_bytes / MTU_PAYLOAD_BYTES))
    k = max(1, k_frame * window_frames)
    # Start near expected lossless threshold k / (1 - loss_p)
    n = max(k, math.ceil(k / max(1e-6, 1.0 - loss_p)))
    while True:
        max_losses = n - k
        # Compute tail Pr[X > max_losses] for X ~ Binomial(n, loss_p) in log space.
        tail = 0.0
        for r in range(max_losses + 1, n + 1):
            log_p = (
                math.lgamma(n + 1)
                - math.lgamma(r + 1)
                - math.lgamma(n - r + 1)
                + r * math.log(loss_p)
                + (n - r) * math.log(1.0 - loss_p)
            )
            tail += math.exp(log_p)
        if tail <= target_fail:
            return n / k
        n += 1


def _to_u8_chw(fr: Any) -> np.ndarray:
    import torch

    if isinstance(fr, torch.Tensor):
        t = fr[0].detach()
        if t.dtype == torch.uint8:
            return t.cpu().numpy()
        return t.clamp(0.0, 1.0).mul(255.0).round().to(dtype=torch.uint8).cpu().numpy()
    arr = np.asarray(fr[0])
    return arr.copy() if arr.dtype == np.uint8 else np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)


def _psnr_u8(ref_p: np.ndarray, rec_p: np.ndarray) -> float:
    diff = ref_p.astype(np.float64) - rec_p.astype(np.float64)
    mse = float(np.mean(diff * diff))
    return 10.0 * math.log10((255.0 * 255.0) / max(mse, 1e-12))


def _score_p_frames_vmaf(ref_p_yuv: Path, rec_p_u8: np.ndarray, *, threads: int = 8) -> float:
    vals = common.compute_vmaf_cached(ref_p_yuv, rec_p_u8, threads=threads)
    return float(np.mean(vals)) if vals else 0.0


def _write_p_ref_yuv(video: PreparedVideo, scratch: Path, name: str) -> Path:
    from adaptivetokstream.metrics import _write_yuv420p

    ref_p = np.asarray(video.frames[1:])
    path = scratch / f"{name}_p{len(ref_p)}_{video.width}x{video.height}.yuv"
    if not path.is_file():
        _write_yuv420p(ref_p, path)
    return path


def _bpg_precompute_patches(video: PreparedVideo, *, pad_h: int = 1088, step: int = 128) -> dict[str, Any]:
    """Encode official 128x128 BPG intra-refresh patches once per P-frame on CPU."""
    lib_dir = GRACE_ROOT / "libs"
    # Preload dependent libs in order so bpgenc.so finds libx265.so.75 / libjpeg.so.8 without requiring LD_LIBRARY_PATH.
    ctypes.CDLL(str(lib_dir / "libjpeg.so.8"), mode=ctypes.RTLD_GLOBAL)
    ctypes.CDLL(str(lib_dir / "libx265.so.75"), mode=ctypes.RTLD_GLOBAL)
    lib_enc = ctypes.CDLL(str(lib_dir / "bpgenc.so"))
    lib_dec = ctypes.CDLL(str(lib_dir / "bpgdec.so"))
    lib_enc.get_buf.restype = ctypes.POINTER(ctypes.c_char)
    lib_dec.bpg_decode_bytes.restype = ctypes.POINTER(ctypes.c_char)

    frames = np.asarray(video.frames)  # (N, 3, H, W) uint8
    n, _, h, w = frames.shape
    w_tot = w // step  # 1920 // 128 = 15
    # 9 rows covering [0, 128, ..., 896, 960] cleanly inside pad_h=1088 (zero distortion!)
    h_offsets = [min(r * step, pad_h - step) for r in range((pad_h + step - 1) // step)]
    h_tot = len(h_offsets)

    patches: list[dict[str, Any]] = []
    enc_ms_list: list[float] = []
    dec_ms_list: list[float] = []
    byte_list: list[int] = []

    for p_idx, f_idx in enumerate(range(1, n)):
        w_off = (p_idx % w_tot) * step
        h_off = h_offsets[(p_idx // w_tot) % h_tot]
        # Build padded RGB frame slice (HWC uint8)
        fr = frames[f_idx]  # (3, 1080, 1920)
        if h_off + step > h:
            pad_rows = h_off + step - h
            fr_pad = np.concatenate([fr, np.repeat(fr[:, -1:, :], pad_rows, axis=1)], axis=1)
            patch_chw = fr_pad[:, h_off : h_off + step, w_off : w_off + step]
        else:
            patch_chw = fr[:, h_off : h_off + step, w_off : w_off + step]
        patch_hwc = np.ascontiguousarray(patch_chw.transpose(1, 2, 0))
        bs = patch_hwc.tobytes()
        ubs = (ctypes.c_ubyte * len(bs)).from_buffer(bytearray(bs))

        t0 = time.perf_counter()
        lib_enc.bpg_encode_bytes(ubs, step, step)
        buflen = int(lib_enc.get_buf_length())
        buf = lib_enc.get_buf()
        stream = ctypes.string_at(buf, buflen)
        lib_enc.free_memory(buf)
        t1 = time.perf_counter()

        ub2 = (ctypes.c_ubyte * len(stream)).from_buffer(bytearray(stream))
        dec_ptr = lib_dec.bpg_decode_bytes(ub2, len(stream), step, step)
        dec_raw = ctypes.string_at(dec_ptr, step * step * 3)
        lib_enc.free_memory(dec_ptr)
        t2 = time.perf_counter()

        dec_hwc = np.frombuffer(dec_raw, dtype=np.uint8).reshape(step, step, 3).copy()
        dec_chw_f32 = dec_hwc.transpose(2, 0, 1).astype(np.float32) / 255.0

        enc_ms_list.append((t1 - t0) * 1000.0)
        dec_ms_list.append((t2 - t1) * 1000.0)
        byte_list.append(len(stream))
        patches.append(
            {
                "frame": f_idx,
                "h_off": h_off,
                "w_off": w_off,
                "bytes": len(stream),
                "dec_chw_f32": dec_chw_f32,
            }
        )

    return {
        "patches": patches,
        "mean_enc_ms": float(np.mean(enc_ms_list)),
        "mean_dec_ms": float(np.mean(dec_ms_list)),
        "mean_bytes": float(np.mean(byte_list)),
    }


def run_dcvc_or_pht(
    which: str,
    videos: dict[str, PreparedVideo],
    ref_yuvs: dict[str, Path],
    out_dir: Path,
    own_pids: set[int],
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Measure one upstream codec ('native' or 'pht') in its own isolated Python process."""
    os.environ.setdefault("ATS_EXTENSION_DIR", EXT_DUAL)
    if EXT_DUAL not in sys.path:
        sys.path.insert(0, EXT_DUAL)

    import torch

    spec_map = {
        "native": (
            "Native_LD",
            out_dir / "native_ld_rd.json",
            BackendConfig("native_ld", checkpoint=NATIVE_WEIGHTS, device="cuda:0"),
            False,
        ),
        "pht": (
            "PHT_v3_k5_Overlap",
            out_dir / "pht_v3_rd.json",
            BackendConfig("pht_ld", layers=8, reference_stage=5, checkpoint=PHT_V3_WEIGHTS, device="cuda:0"),
            True,
        ),
    }
    method_name, cache_path, cfg, is_pht = spec_map[which]
    if cache_path.is_file() and not force:
        print(f"[Cache] loading {cache_path.name}", flush=True)
        return json.loads(cache_path.read_bytes())

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as vmaf_pool:
        if True:
            print(f"\n[Run] {method_name} across {len(videos)} videos x {len(DCVC_QPS)} QPs...", flush=True)
            backend = build_backend(cfg)
            enc = backend.create_encoder()
            dec = backend.create_decoder()
            own_pids.update(_gpu_compute_pids())

            # Warmup 4 frames on first video before timing
            v0 = next(iter(videos.values()))
            enc.reset()
            dec.reset()
            for idx in range(min(4, len(v0.pts_us))):
                fb = FrameBatch(np.asarray(v0.frames[idx : idx + 1]), (idx,), (int(v0.pts_us[idx]),))
                u = enc.encode(fb, qp=32, force_intra=(idx == 0))
                if is_pht and not u.descriptor.is_intra:
                    cu = compact_unit(u)
                    d1, o1, p1 = native_fragment(cu.descriptor, 0, cu.prefix(1), 1)
                    dec.decode_fragment(d1, o1, p1, 1, render=False)
                    d5, o5, p5 = native_fragment(cu.descriptor, cu.descriptor.end_offset(1), cu.delta(1, 5), 5)
                    dec.decode_fragment(d5, o5, p5, 5, render=True)
                else:
                    dec.decode_fragment(u.descriptor, 0, u.payload, u.descriptor.full_stage, render=True)
                dec.retire(u.descriptor.unit_id)
            torch.cuda.synchronize()

            rows: list[dict[str, Any]] = []
            pending: list[tuple[dict[str, Any], concurrent.futures.Future[float]]] = []

            for vname, video in videos.items():
                fps = float(video.fps)
                n_frames = len(video.pts_us)
                ref_p = np.asarray(video.frames[1:])
                for qp in DCVC_QPS:
                    _assert_no_foreign_gpu(own_pids, f"{method_name}/{vname}/qp{qp}")
                    enc.reset()
                    dec.reset()

                    enc_ms: list[float] = []
                    dec_single_ms: list[float] = []
                    dec_p1_ms: list[float] = []
                    dec_p2_ms: list[float] = []
                    p_bytes: list[int] = []
                    p_s1_bytes: list[int] = []
                    p_s8_bytes: list[int] = []
                    rec_p_list: list[np.ndarray] = []

                    # First pass: encode + overlapped decode (for PHT) or single decode (for Native)
                    units_cache = []
                    for idx in range(n_frames):
                        fb = FrameBatch(np.asarray(video.frames[idx : idx + 1]), (idx,), (int(video.pts_us[idx]),))
                        t0 = time.perf_counter()
                        u = enc.encode(fb, qp=qp, force_intra=(idx == 0))
                        t1 = time.perf_counter()

                        if idx == 0:
                            dec.decode_fragment(u.descriptor, 0, u.payload, u.descriptor.full_stage, render=True)
                            dec.retire(u.descriptor.unit_id)
                            units_cache.append(u)
                            continue

                        enc_ms.append((t1 - t0) * 1000.0)
                        if is_pht:
                            cu = compact_unit(u)
                            p_s1_bytes.append(cu.descriptor.end_offset(1))
                            p_bytes.append(cu.descriptor.end_offset(5))
                            p_s8_bytes.append(cu.descriptor.end_offset(8))

                            d1, o1, p1 = native_fragment(cu.descriptor, 0, cu.prefix(1), 1)
                            td0 = time.perf_counter()
                            dec.decode_fragment(d1, o1, p1, 1, render=False)
                            td1 = time.perf_counter()
                            d5, o5, p5 = native_fragment(
                                cu.descriptor, cu.descriptor.end_offset(1), cu.delta(1, 5), 5
                            )
                            td2 = time.perf_counter()
                            res = dec.decode_fragment(d5, o5, p5, 5, render=True)
                            td3 = time.perf_counter()
                            dec.retire(u.descriptor.unit_id)
                            dec_p1_ms.append((td1 - td0) * 1000.0)
                            dec_p2_ms.append((td3 - td2) * 1000.0)
                            rec_p_list.append(_to_u8_chw(res.frames))
                            units_cache.append(cu)
                        else:
                            p_bytes.append(len(u.payload))
                            td0 = time.perf_counter()
                            res = dec.decode_fragment(u.descriptor, 0, u.payload, 1, render=True)
                            td1 = time.perf_counter()
                            dec.retire(u.descriptor.unit_id)
                            dec_single_ms.append((td1 - td0) * 1000.0)
                            rec_p_list.append(_to_u8_chw(res.frames))

                    # Also measure single-pass S5 atomic decode for PHT_v3 so we have direct P0 comparison
                    if is_pht:
                        dec.reset()
                        for idx, u_item in enumerate(units_cache):
                            if idx == 0:
                                dec.decode_fragment(
                                    u_item.descriptor, 0, u_item.payload, u_item.descriptor.full_stage, render=True
                                )
                                dec.retire(u_item.descriptor.unit_id)
                                continue
                            d5, o5, p5 = native_fragment(u_item.descriptor, 0, u_item.prefix(5), 5)
                            td0 = time.perf_counter()
                            dec.decode_fragment(d5, o5, p5, 5, render=True)
                            td1 = time.perf_counter()
                            dec.retire(u_item.descriptor.unit_id)
                            dec_single_ms.append((td1 - td0) * 1000.0)

                    rec_p = np.stack(rec_p_list, axis=0)
                    mean_p_bytes = float(np.mean(p_bytes))
                    mbps = mean_p_bytes * 8.0 * fps / 1e6
                    psnr = _psnr_u8(ref_p, rec_p)

                    row: dict[str, Any] = {
                        "method": method_name,
                        "video": vname,
                        "qp": qp,
                        "p_frames": len(p_bytes),
                        "mean_p_bytes": round(mean_p_bytes, 1),
                        "mbps": round(mbps, 4),
                        "psnr_db": round(psnr, 3),
                        "enc_ms": round(float(np.mean(enc_ms)), 3),
                        "dec_single_ms": round(float(np.mean(dec_single_ms)), 3),
                        "dec_pass1_ms": round(float(np.mean(dec_p1_ms)), 3) if dec_p1_ms else None,
                        "dec_pass2_ms": round(float(np.mean(dec_p2_ms)), 3) if dec_p2_ms else None,
                        "s1_frac": round(float(np.mean(p_s1_bytes)) / max(1.0, mean_p_bytes), 4) if p_s1_bytes else None,
                        "s8_mbps": round(float(np.mean(p_s8_bytes)) * 8.0 * fps / 1e6, 4) if p_s8_bytes else None,
                        "fec_mbps_1f": {
                            f"{int(p*100)}": round(mbps * rs_fec_overhead_factor(mean_p_bytes, p, window_frames=1), 4)
                            for p in LOSS_RATES
                        },
                        "fec_mbps_4f": {
                            f"{int(p*100)}": round(mbps * rs_fec_overhead_factor(mean_p_bytes, p, window_frames=4), 4)
                            for p in LOSS_RATES
                        },
                    }
                    fut = vmaf_pool.submit(_score_p_frames_vmaf, ref_yuvs[vname], rec_p, threads=6)
                    pending.append((row, fut))
                    rows.append(row)

            for row, fut in pending:
                row["vmaf"] = round(fut.result(), 3)

            dec.close()
            enc.close()
            torch.cuda.empty_cache()

            payload = {"method": method_name, "rows": rows}
            cache_path.write_text(json.dumps(payload, indent=2))
            print(f"[Saved] {cache_path.name} ({len(rows)} rows)", flush=True)
            return payload


def run_grace_official(
    videos: dict[str, PreparedVideo],
    ref_yuvs: dict[str, Path],
    out_dir: Path,
    own_pids: set[int],
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Run official UChi-JCL/Grace 11 checkpoints at 1920x1088 -> 1920x1080 on idle H100."""
    cache_path = out_dir / "grace_rd_loss.json"
    if cache_path.is_file() and not force:
        print(f"[Cache] loading {cache_path.name}", flush=True)
        return json.loads(cache_path.read_bytes())

    import warnings

    import torch
    import torch.nn.functional as F

    warnings.filterwarnings("ignore", message="Default grid_sample")

    # Stub unused optional imports in third_party/grace/grace/subnet/flowlib.py & grace_model.py.
    for stub in ("torchac", "imageio", "png"):
        if stub not in sys.modules:
            sys.modules[stub] = types.ModuleType(stub)

    orig_cwd = os.getcwd()
    if str(GRACE_ROOT) not in sys.path:
        sys.path.insert(0, str(GRACE_ROOT))

    # Precompute official 128x128 BPG intra-refresh patches once per video on CPU.
    print("\n[GRACE] Precomputing official 128x128 BPG intra-refresh patches on CPU...", flush=True)
    bpg_by_video: dict[str, dict[str, Any]] = {}
    for vname, video in videos.items():
        bpg_by_video[vname] = _bpg_precompute_patches(video)
        print(
            f"  BPG {vname:14s}: patch_bytes={bpg_by_video[vname]['mean_bytes']:.1f} B, "
            f"cpu_enc={bpg_by_video[vname]['mean_enc_ms']:.2f} ms, cpu_dec={bpg_by_video[vname]['mean_dec_ms']:.2f} ms",
            flush=True,
        )

    os.chdir(GRACE_ROOT)
    try:
        from grace.grace_model import GraceEntropyCoder
        from grace.net import VideoCompressor

        model = VideoCompressor()
        model = model.cuda().eval()
        ec = GraceEntropyCoder(types.SimpleNamespace(model=model))
        own_pids.update(_gpu_compute_pids())

        def set_half_official(m: VideoCompressor) -> None:
            m.half()
            m.respriorEncoder.float()
            m.respriorDecoder.float()

        # Pre-upload padded 1920x1088 video tensors (fp32 CPU -> move per frame to CUDA)
        def pad_frame_to_1088(arr_chw_u8: np.ndarray) -> torch.Tensor:
            t = torch.from_numpy(arr_chw_u8).float().div_(255.0).unsqueeze(0)  # (1,3,1080,1920)
            return F.pad(t, (0, 0, 0, 8), mode="replicate")  # (1,3,1088,1920)

        # Warmup GPU on first model
        sd0 = torch.load("models/grace/4096_freeze.model", map_location="cpu", weights_only=False)
        model.load_state_dict(sd0, strict=True)
        set_half_official(model)
        model.set_scale_factor(1.0)
        v0 = next(iter(videos.values()))
        w_ref = pad_frame_to_1088(np.asarray(v0.frames[0])).cuda().half()
        w_cur = pad_frame_to_1088(np.asarray(v0.frames[1])).cuda().half()
        with torch.no_grad():
            for _ in range(4):
                mv, res, z, _ = model.encode(w_cur, w_ref, return_z=True)
                _ = model.decode(w_ref, mv, res)
        torch.cuda.synchronize()
        del w_ref, w_cur

        clean_rows: list[dict[str, Any]] = []
        loss_rows: list[dict[str, Any]] = []
        nframe5_rows: list[dict[str, Any]] = []

        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as vmaf_pool:
            pending_vmaf: list[tuple[dict[str, Any], concurrent.futures.Future[float]]] = []

            for model_id, sf in GRACE_MODELS:
                ckpt_path = f"models/grace/{model_id}_freeze.model"
                sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                model.float()
                model.load_state_dict(sd, strict=True)
                set_half_official(model)
                model.set_scale_factor(sf)
                # Clear entropy coder cached CDF shapes if any
                ec.mvshape = None
                ec.zshape = None

                print(f"[GRACE] Model {model_id:>5s} (scale_factor={sf})...", flush=True)
                for vname, video in videos.items():
                    _assert_no_foreign_gpu(own_pids, f"GRACE/{model_id}/{vname}")
                    fps = float(video.fps)
                    n_frames = len(video.pts_us)
                    ref_p = np.asarray(video.frames[1:])
                    bpg_info = bpg_by_video[vname]
                    bpg_patches = bpg_info["patches"]

                    # Preload padded fp16 frames on GPU for clean measurement (64 x 1920x1088x3x2B ~= 795 MB, easily fits H100 80GB!)
                    frames_gpu = [pad_frame_to_1088(np.asarray(video.frames[i])).cuda().half() for i in range(n_frames)]

                    # --- 1) Clean 0% loss closed-loop encode + decode + Shannon lower-bound bytes ---
                    enc_ms_list: list[float] = []
                    dec_ms_list: list[float] = []
                    ent_ms_list: list[float] = []
                    shannon_bytes_list: list[float] = []

                    # Cache latents on CPU for deterministic loss sweeps (matching grace-gpu.py encode_whole_video!)
                    cached_mvs: list[torch.Tensor] = []
                    cached_ress: list[torch.Tensor] = []
                    cached_clean_refs: list[torch.Tensor] = [frames_gpu[0]]  # lossless frame 0
                    rec_clean_list: list[np.ndarray] = []

                    ref_cur = frames_gpu[0]
                    with torch.no_grad():
                        for idx in range(1, n_frames):
                            cur = frames_gpu[idx]
                            torch.cuda.synchronize()
                            t0 = time.perf_counter()
                            mv, res, z, _ = model.encode(cur, ref_cur, return_z=True)
                            torch.cuda.synchronize()
                            t1 = time.perf_counter()

                            out_dec = model.decode(ref_cur, mv, res).float().clamp_(0.0, 1.0)
                            torch.cuda.synchronize()
                            t2 = time.perf_counter()

                            code_flat = torch.cat([mv.flatten(), res.flatten()])
                            _, est_bytes = ec.entropy_encode(code_flat, mv.shape, res.shape, z, use_estimation=True)
                            torch.cuda.synchronize()
                            t3 = time.perf_counter()

                            enc_ms_list.append((t1 - t0) * 1000.0)
                            dec_ms_list.append((t2 - t1) * 1000.0)
                            ent_ms_list.append((t3 - t2) * 1000.0)
                            shannon_bytes_list.append(float(est_bytes))

                            cached_mvs.append(mv)
                            cached_ress.append(res)
                            ref_cur = out_dec.half()
                            cached_clean_refs.append(ref_cur)

                            crop_u8 = (
                                out_dec[0, :, :1080, :].mul(255.0).round().to(torch.uint8).cpu().numpy()
                            )
                            rec_clean_list.append(crop_u8)

                    rec_clean_p = np.stack(rec_clean_list, axis=0)
                    mean_shannon_bytes = float(np.mean(shannon_bytes_list))
                    mbps_no_bpg = mean_shannon_bytes * 8.0 * fps / 1e6
                    mbps_with_bpg = (mean_shannon_bytes + bpg_info["mean_bytes"]) * 8.0 * fps / 1e6

                    clean_row: dict[str, Any] = {
                        "method": "GRACE_Official",
                        "model_id": model_id,
                        "scale_factor": sf,
                        "video": vname,
                        "loss": 0.0,
                        "p_frames": n_frames - 1,
                        "mean_shannon_bytes": round(mean_shannon_bytes, 1),
                        "mbps_shannon": round(mbps_no_bpg, 4),
                        "mbps_with_bpg": round(mbps_with_bpg, 4),
                        "psnr_db": round(_psnr_u8(ref_p, rec_clean_p), 3),
                        "enc_ms": round(float(np.mean(enc_ms_list)), 3),
                        "dec_ms": round(float(np.mean(dec_ms_list)), 3),
                        "ent_est_ms": round(float(np.mean(ent_ms_list)), 3),
                        "bpg_patch_bytes": round(bpg_info["mean_bytes"], 1),
                        "bpg_patch_enc_ms": round(bpg_info["mean_enc_ms"], 3),
                        "bpg_patch_dec_ms": round(bpg_info["mean_dec_ms"], 3),
                    }
                    pending_vmaf.append((clean_row, vmaf_pool.submit(_score_p_frames_vmaf, ref_yuvs[vname], rec_clean_p, threads=6)))
                    clean_rows.append(clean_row)

                    # --- 2) Continuous 63-P-frame GOP loss sweep (5%, 10%, 20% x 3 seeds, with & without BPG patch) ---
                    # Pre-upload decoded BPG patches to GPU once per video for fast pasting.
                    bpg_tensors = [
                        torch.from_numpy(p["dec_chw_f32"]).cuda().half() for p in bpg_patches
                    ]
                    for loss_p in LOSS_RATES[1:]:
                        for use_bpg in (False, True):
                            seed_psnrs: list[float] = []
                            seed_vmaf_futs: list[concurrent.futures.Future[float]] = []
                            for seed in LOSS_SEEDS:
                                gen = torch.Generator(device="cuda")
                                gen.manual_seed(10_000 * seed + int(loss_p * 1000) + int(model_id))
                                py_rng = np.random.default_rng(10_000 * seed + int(loss_p * 1000) + int(model_id))

                                ref_l = frames_gpu[0]
                                rec_l_list: list[np.ndarray] = []
                                with torch.no_grad():
                                    for p_idx in range(n_frames - 1):
                                        mv = cached_mvs[p_idx]
                                        res = cached_ress[p_idx]
                                        # Best-case element-wise Bernoulli survival (exact match to grace-gpu.py L685!)
                                        m_mv = (torch.rand(mv.shape, generator=gen, device="cuda") > loss_p).half()
                                        m_res = (torch.rand(res.shape, generator=gen, device="cuda") > loss_p).half()
                                        out_l = model.decode(ref_l, mv * m_mv, res * m_res).float().clamp_(0.0, 1.0)
                                        if use_bpg and py_rng.random() >= loss_p:
                                            pt = bpg_patches[p_idx]
                                            h0, w0 = pt["h_off"], pt["w_off"]
                                            out_l[0, :, h0 : h0 + 128, w0 : w0 + 128] = bpg_tensors[p_idx].float()
                                        ref_l = out_l.half()
                                        crop_u8 = (
                                            out_l[0, :, :1080, :].mul(255.0).round().to(torch.uint8).cpu().numpy()
                                        )
                                        rec_l_list.append(crop_u8)

                                rec_l = np.stack(rec_l_list, axis=0)
                                seed_psnrs.append(_psnr_u8(ref_p, rec_l))
                                seed_vmaf_futs.append(
                                    vmaf_pool.submit(_score_p_frames_vmaf, ref_yuvs[vname], rec_l, threads=4)
                                )

                            loss_row: dict[str, Any] = {
                                "method": "GRACE_with_BPG" if use_bpg else "GRACE_Official",
                                "model_id": model_id,
                                "scale_factor": sf,
                                "video": vname,
                                "loss": loss_p,
                                "use_bpg": use_bpg,
                                "mbps": round(mbps_with_bpg if use_bpg else mbps_no_bpg, 4),
                                "psnr_db": round(float(np.mean(seed_psnrs)), 3),
                                "_vmaf_futs": seed_vmaf_futs,
                            }
                            loss_rows.append(loss_row)

                    # --- 3) Paper-style nframe=5 oracle-reset cross-check on 4096_freeze.model ---
                    if model_id == "4096":
                        for loss_p in LOSS_RATES[1:]:
                            gen = torch.Generator(device="cuda")
                            gen.manual_seed(42_000 + int(loss_p * 1000))
                            py_rng = np.random.default_rng(42_000 + int(loss_p * 1000))
                            rec_n5_list: list[np.ndarray] = []
                            with torch.no_grad():
                                ref_n5 = cached_clean_refs[0]
                                for p_idx in range(n_frames - 1):
                                    if p_idx % 5 == 0:
                                        ref_n5 = cached_clean_refs[p_idx]
                                    mv = cached_mvs[p_idx]
                                    res = cached_ress[p_idx]
                                    m_mv = (torch.rand(mv.shape, generator=gen, device="cuda") > loss_p).half()
                                    m_res = (torch.rand(res.shape, generator=gen, device="cuda") > loss_p).half()
                                    out_n5 = model.decode(ref_n5, mv * m_mv, res * m_res).float().clamp_(0.0, 1.0)
                                    if py_rng.random() >= loss_p:
                                        pt = bpg_patches[p_idx]
                                        h0, w0 = pt["h_off"], pt["w_off"]
                                        out_n5[0, :, h0 : h0 + 128, w0 : w0 + 128] = bpg_tensors[p_idx].float()
                                    ref_n5 = out_n5.half()
                                    crop_u8 = (
                                        out_n5[0, :, :1080, :].mul(255.0).round().to(torch.uint8).cpu().numpy()
                                    )
                                    rec_n5_list.append(crop_u8)
                            rec_n5 = np.stack(rec_n5_list, axis=0)
                            r5 = {
                                "model_id": model_id,
                                "video": vname,
                                "loss": loss_p,
                                "mbps_with_bpg": round(mbps_with_bpg, 4),
                                "psnr_db": round(_psnr_u8(ref_p, rec_n5), 3),
                            }
                            pending_vmaf.append((r5, vmaf_pool.submit(_score_p_frames_vmaf, ref_yuvs[vname], rec_n5, threads=4)))
                            nframe5_rows.append(r5)

                    # Drain pending futures per video to keep memory bounded
                    for row, fut in pending_vmaf:
                        row["vmaf"] = round(fut.result(), 3)
                    pending_vmaf.clear()
                    for row in loss_rows:
                        if "_vmaf_futs" in row:
                            futs = row.pop("_vmaf_futs")
                            row["vmaf"] = round(float(np.mean([f.result() for f in futs])), 3)

                    del frames_gpu, cached_mvs, cached_ress, cached_clean_refs, bpg_tensors
                    torch.cuda.empty_cache()

        payload = {
            "clean_rows": clean_rows,
            "loss_rows": loss_rows,
            "nframe5_reset_4096": nframe5_rows,
            "bpg_cpu_summary": {
                v: {
                    "mean_bytes": round(d["mean_bytes"], 1),
                    "mean_enc_ms": round(d["mean_enc_ms"], 3),
                    "mean_dec_ms": round(d["mean_dec_ms"], 3),
                }
                for v, d in bpg_by_video.items()
            },
        }
        cache_path.write_text(json.dumps(payload, indent=2))
        print(f"[Saved] {cache_path.name}", flush=True)
        return payload
    finally:
        os.chdir(orig_cwd)


def summarize_and_report(
    dcvc_data: dict[str, Any],
    grace_data: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    """Build complete per-video and 6-video-averaged BD-Rate, latency, and loss-resilience summary."""
    nat_rows = dcvc_data["Native_LD"]["rows"]
    pht_rows = dcvc_data["PHT_v3_k5_Overlap"]["rows"]
    gr_clean = grace_data["clean_rows"]
    gr_loss = grace_data["loss_rows"]

    # 1) Latency summary across all 6 videos x operating points
    latency = {
        "Native_LD": {
            "enc_ms": round(float(np.mean([r["enc_ms"] for r in nat_rows])), 2),
            "dec_single_ms": round(float(np.mean([r["dec_single_ms"] for r in nat_rows])), 2),
            "post_arr_critical_ms": round(float(np.mean([r["dec_single_ms"] for r in nat_rows])), 2),
        },
        "PHT_v3_k5_Overlap": {
            "enc_ms": round(float(np.mean([r["enc_ms"] for r in pht_rows])), 2),
            "dec_single_ms": round(float(np.mean([r["dec_single_ms"] for r in pht_rows])), 2),
            "dec_pass1_ms": round(float(np.mean([r["dec_pass1_ms"] for r in pht_rows])), 2),
            "post_arr_critical_ms": round(float(np.mean([r["dec_pass2_ms"] for r in pht_rows])), 2),
        },
        "GRACE_Official_NeuralOnly": {
            "enc_ms": round(float(np.mean([r["enc_ms"] for r in gr_clean])), 2),
            "dec_ms": round(float(np.mean([r["dec_ms"] for r in gr_clean])), 2),
            "ent_est_ms": round(float(np.mean([r["ent_est_ms"] for r in gr_clean])), 2),
            "bpg_patch_cpu_enc_ms": round(float(np.mean([r["bpg_patch_enc_ms"] for r in gr_clean])), 2),
            "bpg_patch_cpu_dec_ms": round(float(np.mean([r["bpg_patch_dec_ms"] for r in gr_clean])), 2),
            "total_enc_with_bpg_patch_ms": round(
                float(np.mean([r["enc_ms"] + r["bpg_patch_enc_ms"] for r in gr_clean])), 2
            ),
        },
    }

    # 2) Per-loss BD-Rate (test vs reference PHT_v3_k5_Overlap and Native_LD) averaged across 6 videos
    def _mean_bd(pairs: list[tuple[list[float], list[float], list[float], list[float]]]) -> dict[str, Any]:
        bdrs: list[float] = []
        bdqs: list[float] = []
        for r1, q1, r2, q2 in pairs:
            bdr, bdq = bjontegaard_delta(r1, q1, r2, q2)
            if bdr is not None:
                bdrs.append(bdr)
            if bdq is not None:
                bdqs.append(bdq)
        return {
            "bd_rate_pct": round(float(np.mean(bdrs)), 2) if bdrs else None,
            "bd_vmaf": round(float(np.mean(bdqs)), 2) if bdqs else None,
            "n_videos": len(bdrs),
        }

    bd_by_loss: dict[str, Any] = {}
    curves_by_loss: dict[str, Any] = {}

    for loss_p in LOSS_RATES:
        lk = str(int(loss_p * 100))
        pairs_pht_vs_nat = []
        pairs_gr_vs_pht_1f = []
        pairs_gr_vs_pht_4f = []
        pairs_grbpg_vs_pht_1f = []
        pairs_grbpg_vs_pht_4f = []

        for v in VIDEOS:
            nr = [r for r in nat_rows if r["video"] == v]
            pr = [r for r in pht_rows if r["video"] == v]
            r_nat_1f = [r["fec_mbps_1f"][lk] for r in nr]
            r_pht_1f = [r["fec_mbps_1f"][lk] for r in pr]
            r_pht_4f = [r["fec_mbps_4f"][lk] for r in pr]
            q_nat = [r["vmaf"] for r in nr]
            q_pht = [r["vmaf"] for r in pr]
            pairs_pht_vs_nat.append((r_nat_1f, q_nat, r_pht_1f, q_pht))

            if loss_p == 0.0:
                gr = [r for r in gr_clean if r["video"] == v]
                r_gr = [r["mbps_shannon"] for r in gr]
                q_gr = [r["vmaf"] for r in gr]
                r_grb = [r["mbps_with_bpg"] for r in gr]
                q_grb = q_gr
            else:
                gr = [r for r in gr_loss if r["video"] == v and abs(r["loss"] - loss_p) < 1e-6 and not r["use_bpg"]]
                grb = [r for r in gr_loss if r["video"] == v and abs(r["loss"] - loss_p) < 1e-6 and r["use_bpg"]]
                r_gr = [r["mbps"] for r in gr]
                q_gr = [r["vmaf"] for r in gr]
                r_grb = [r["mbps"] for r in grb]
                q_grb = [r["vmaf"] for r in grb]

            # Reference = PHT_v3_k5_Overlap, Test = GRACE (positive BD-Rate => GRACE needs MORE bitrate!)
            pairs_gr_vs_pht_1f.append((r_pht_1f, q_pht, r_gr, q_gr))
            pairs_gr_vs_pht_4f.append((r_pht_4f, q_pht, r_gr, q_gr))
            pairs_grbpg_vs_pht_1f.append((r_pht_1f, q_pht, r_grb, q_grb))
            pairs_grbpg_vs_pht_4f.append((r_pht_4f, q_pht, r_grb, q_grb))

        bd_by_loss[f"loss_{lk}pct"] = {
            "PHT_v3_vs_Native_LD": _mean_bd(pairs_pht_vs_nat),
            "GRACE_vs_PHT_v3_RS1f": _mean_bd(pairs_gr_vs_pht_1f),
            "GRACE_vs_PHT_v3_RS4f": _mean_bd(pairs_gr_vs_pht_4f),
            "GRACE_BPG_vs_PHT_v3_RS1f": _mean_bd(pairs_grbpg_vs_pht_1f),
            "GRACE_BPG_vs_PHT_v3_RS4f": _mean_bd(pairs_grbpg_vs_pht_4f),
        }

        # Mean curves across 6 videos per QP / model_id
        curves_by_loss[f"loss_{lk}pct"] = {
            "Native_LD": [
                {
                    "qp": qp,
                    "mbps_1f": round(float(np.mean([r["fec_mbps_1f"][lk] for r in nat_rows if r["qp"] == qp])), 3),
                    "mbps_4f": round(float(np.mean([r["fec_mbps_4f"][lk] for r in nat_rows if r["qp"] == qp])), 3),
                    "vmaf": round(float(np.mean([r["vmaf"] for r in nat_rows if r["qp"] == qp])), 2),
                }
                for qp in DCVC_QPS
            ],
            "PHT_v3_k5_Overlap": [
                {
                    "qp": qp,
                    "mbps_1f": round(float(np.mean([r["fec_mbps_1f"][lk] for r in pht_rows if r["qp"] == qp])), 3),
                    "mbps_4f": round(float(np.mean([r["fec_mbps_4f"][lk] for r in pht_rows if r["qp"] == qp])), 3),
                    "vmaf": round(float(np.mean([r["vmaf"] for r in pht_rows if r["qp"] == qp])), 2),
                }
                for qp in DCVC_QPS
            ],
            "GRACE_Official": [
                {
                    "model_id": mid,
                    "mbps": round(
                        float(
                            np.mean(
                                [
                                    r["mbps_shannon"] if loss_p == 0.0 else r["mbps"]
                                    for r in (gr_clean if loss_p == 0.0 else gr_loss)
                                    if r["model_id"] == mid
                                    and (loss_p == 0.0 or (abs(r["loss"] - loss_p) < 1e-6 and not r["use_bpg"]))
                                ]
                            )
                        ),
                        3,
                    ),
                    "vmaf": round(
                        float(
                            np.mean(
                                [
                                    r["vmaf"]
                                    for r in (gr_clean if loss_p == 0.0 else gr_loss)
                                    if r["model_id"] == mid
                                    and (loss_p == 0.0 or (abs(r["loss"] - loss_p) < 1e-6 and not r["use_bpg"]))
                                ]
                            )
                        ),
                        2,
                    ),
                }
                for mid, _ in GRACE_MODELS
            ],
            "GRACE_with_BPG": [
                {
                    "model_id": mid,
                    "mbps": round(
                        float(
                            np.mean(
                                [
                                    r["mbps_with_bpg"] if loss_p == 0.0 else r["mbps"]
                                    for r in (gr_clean if loss_p == 0.0 else gr_loss)
                                    if r["model_id"] == mid
                                    and (loss_p == 0.0 or (abs(r["loss"] - loss_p) < 1e-6 and r["use_bpg"]))
                                ]
                            )
                        ),
                        3,
                    ),
                    "vmaf": round(
                        float(
                            np.mean(
                                [
                                    r["vmaf"]
                                    for r in (gr_clean if loss_p == 0.0 else gr_loss)
                                    if r["model_id"] == mid
                                    and (loss_p == 0.0 or (abs(r["loss"] - loss_p) < 1e-6 and r["use_bpg"]))
                                ]
                            )
                        ),
                        2,
                    ),
                }
                for mid, _ in GRACE_MODELS
            ],
        }

    # Summarize nframe=5 paper-style reset cross-check on 4096_freeze.model
    n5_summary: dict[str, Any] = {}
    for loss_p in LOSS_RATES[1:]:
        lk = str(int(loss_p * 100))
        r5 = [r for r in grace_data["nframe5_reset_4096"] if abs(r["loss"] - loss_p) < 1e-6]
        rc = [r for r in gr_loss if r["model_id"] == "4096" and abs(r["loss"] - loss_p) < 1e-6 and r["use_bpg"]]
        n5_summary[f"loss_{lk}pct"] = {
            "nframe5_reset_vmaf": round(float(np.mean([r["vmaf"] for r in r5])), 2) if r5 else None,
            "continuous_63p_vmaf": round(float(np.mean([r["vmaf"] for r in rc])), 2) if rc else None,
            "mbps_with_bpg": round(float(np.mean([r["mbps_with_bpg"] for r in r5])), 3) if r5 else None,
        }

    summary = {
        "videos": list(VIDEOS),
        "frames_per_video": 64,
        "latency_ms_1080p_h100": latency,
        "bd_rate_by_loss": bd_by_loss,
        "curves_6video_mean": curves_by_loss,
        "grace_4096_nframe5_vs_continuous": n5_summary,
    }
    (out_dir / "grace_1080p_summary.json").write_text(json.dumps(summary, indent=2))

    # Write clean markdown report
    lines = [
        "# 1080p@30fps Codec-Level & Loss-Resilience Comparison: GRACE (NSDI'24) vs. Native_LD vs. PHT_v3_k5_Overlap",
        "",
        f"- **Videos (N=6)**: {', '.join(VIDEOS)} (1920x1080@30fps, GOP=64, evaluated on P-frames 1..63)",
        "- **GRACE protocol**: Official 11 frozen checkpoints (`64..16384_freeze.model`, FP16), replicate-padded 1920x1088 -> cropped 1920x1080, lossless frame 0, Shannon-entropy lower-bound rate (zero packet/entropy-coding overhead), best-case element-wise randomized loss (`blocksize=1`).",
        "- **Native_LD & PHT_v3_k5_Overlap**: Real entropy-coded bitstream bytes (`compact_ld` S5 for PHT_v3) + exact binomial RS-FEC expansion (Pr[residual frame fail] <= 1e-3, MTU=1180 B) for 5%/10%/20% loss.",
        "",
        "## 1. Idle-H100 1080p Latency Breakdown (ms / P-frame)",
        "",
        "| Codec | Encode (ms) | Decode Full (ms) | Post-Arrival Critical Path (ms) | Extra CPU / Entropy Note |",
        "|---|---:|---:|---:|---|",
        f"| Native_LD (DCVC-UF) | {latency['Native_LD']['enc_ms']:.2f} | {latency['Native_LD']['dec_single_ms']:.2f} | {latency['Native_LD']['post_arr_critical_ms']:.2f} | Full real rANS bitstream |",
        f"| **PHT_v3_k5_Overlap** | **{latency['PHT_v3_k5_Overlap']['enc_ms']:.2f}** | {latency['PHT_v3_k5_Overlap']['dec_single_ms']:.2f} (P1: {latency['PHT_v3_k5_Overlap']['dec_pass1_ms']:.2f}) | **{latency['PHT_v3_k5_Overlap']['post_arr_critical_ms']:.2f}** | Full real compact_ld rANS bitstream |",
        f"| GRACE (Neural Only) | {latency['GRACE_Official_NeuralOnly']['enc_ms']:.2f} | {latency['GRACE_Official_NeuralOnly']['dec_ms']:.2f} | {latency['GRACE_Official_NeuralOnly']['dec_ms']:.2f} | Shannon est {latency['GRACE_Official_NeuralOnly']['ent_est_ms']:.2f} ms (no real entropy_decode) |",
        f"| GRACE (+ 128x128 BPG Patch) | {latency['GRACE_Official_NeuralOnly']['total_enc_with_bpg_patch_ms']:.2f} | {latency['GRACE_Official_NeuralOnly']['dec_ms'] + latency['GRACE_Official_NeuralOnly']['bpg_patch_cpu_dec_ms']:.2f} | {latency['GRACE_Official_NeuralOnly']['dec_ms'] + latency['GRACE_Official_NeuralOnly']['bpg_patch_cpu_dec_ms']:.2f} | CPU BPG patch enc {latency['GRACE_Official_NeuralOnly']['bpg_patch_cpu_enc_ms']:.2f} ms + dec {latency['GRACE_Official_NeuralOnly']['bpg_patch_cpu_dec_ms']:.2f} ms |",
        "",
        "## 2. VMAF BD-Rate & BD-VMAF Across Packet Loss Rates (6-Video Mean)",
        "*(Positive BD-Rate => test codec requires MORE bitrate than reference for equal VMAF; negative BD-VMAF => lower VMAF at equal bitrate.)*",
        "",
        "| Packet Loss | PHT_v3 vs Native_LD (BD-Rate / BD-VMAF) | GRACE (Zero-FEC) vs PHT_v3+RS1f | GRACE (Zero-FEC) vs PHT_v3+RS4f | GRACE+BPG vs PHT_v3+RS1f | GRACE+BPG vs PHT_v3+RS4f |",
        "|---:|---:|---:|---:|---:|---:|",
    ]

    def _fmt(entry: dict[str, Any]) -> str:
        r = "N/A" if entry["bd_rate_pct"] is None else f"{entry['bd_rate_pct']:+.1f}%"
        q = "N/A" if entry["bd_vmaf"] is None else f"{entry['bd_vmaf']:+.2f}"
        return f"{r} / {q}"

    for loss_p in LOSS_RATES:
        lk = str(int(loss_p * 100))
        b = bd_by_loss[f"loss_{lk}pct"]
        lines.append(
            f"| {lk}% | {_fmt(b['PHT_v3_vs_Native_LD'])} | {_fmt(b['GRACE_vs_PHT_v3_RS1f'])} | "
            f"{_fmt(b['GRACE_vs_PHT_v3_RS4f'])} | {_fmt(b['GRACE_BPG_vs_PHT_v3_RS1f'])} | {_fmt(b['GRACE_BPG_vs_PHT_v3_RS4f'])} |"
        )

    lines.extend(
        [
            "",
            "## 3. GRACE `4096_freeze.model`: Paper-Style `nframe=5` Oracle Reset vs. Continuous 63-P-Frame Loss",
            "",
            "| Loss | Mbps (Shannon+BPG) | `nframe=5` Reset VMAF | Continuous 63P VMAF |",
            "|---:|---:|---:|---:|",
        ]
    )
    for loss_p in LOSS_RATES[1:]:
        lk = str(int(loss_p * 100))
        n5 = n5_summary[f"loss_{lk}pct"]
        lines.append(
            f"| {lk}% | {n5['mbps_with_bpg']:.3f} | {n5['nframe5_reset_vmaf']:.2f} | {n5['continuous_63p_vmaf']:.2f} |"
        )

    (out_dir / "grace_1080p_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--frames", type=int, default=64)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Zero-GPU manifest/path/FEC sanity check only.")
    parser.add_argument("--no-wait-rtc", action="store_true", help="Do not wait for run_rtc_v3_* processes.")
    parser.add_argument("--wait-pid", type=int, default=None, help="Wait for a parent job PID to exit first.")
    parser.add_argument("--stage", choices=("all", "native", "pht", "grace", "report"), default="all")
    args = parser.parse_args()

    vpaths = load_video_paths()
    missing_ckpts = [
        mid for mid, _ in GRACE_MODELS if not (GRACE_ROOT / f"models/grace/{mid}_freeze.model").is_file()
    ]
    if missing_ckpts:
        raise FileNotFoundError(f"Missing GRACE checkpoints: {missing_ckpts}")

    if args.dry_run:
        print(f"[DRY-RUN] Verified {len(vpaths)} videos and {len(GRACE_MODELS)} GRACE checkpoints (ZERO GPU used).")
        for loss_p in LOSS_RATES:
            f1 = rs_fec_overhead_factor(8000.0, loss_p, window_frames=1)
            f4 = rs_fec_overhead_factor(8000.0, loss_p, window_frames=4)
            print(f"  RS-FEC factor (8KB/frame @ {int(loss_p*100):2d}% loss): 1-frame={f1:.3f}x, 4-frame={f4:.3f}x")
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "all":
        _wait_gpu_completely_idle(wait_rtc_eval=not args.no_wait_rtc, wait_pid=args.wait_pid)
        for st in ("native", "pht", "grace"):
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--stage",
                st,
                "--out",
                str(args.out),
                "--frames",
                str(args.frames),
                "--no-wait-rtc",
            ]
            if args.force:
                cmd.append("--force")
            subprocess.run(cmd, check=True)
        dcvc_data = {
            "Native_LD": json.loads((args.out / "native_ld_rd.json").read_bytes()),
            "PHT_v3_k5_Overlap": json.loads((args.out / "pht_v3_rd.json").read_bytes()),
        }
        grace_data = json.loads((args.out / "grace_rd_loss.json").read_bytes())
        summarize_and_report(dcvc_data, grace_data, args.out)
        return 0

    if args.stage == "report":
        dcvc_data = {
            "Native_LD": json.loads((args.out / "native_ld_rd.json").read_bytes()),
            "PHT_v3_k5_Overlap": json.loads((args.out / "pht_v3_rd.json").read_bytes()),
        }
        grace_data = json.loads((args.out / "grace_rd_loss.json").read_bytes())
        summarize_and_report(dcvc_data, grace_data, args.out)
        return 0

    _wait_gpu_completely_idle(wait_rtc_eval=not args.no_wait_rtc, wait_pid=args.wait_pid)
    videos = {name: load_clipped_video(path, args.frames) for name, path in vpaths.items()}
    own_pids = {os.getpid()}

    with tempfile.TemporaryDirectory(prefix="grace-cmp-", dir="/dev/shm") as scratch_str:
        scratch = Path(scratch_str)
        ref_yuvs = {name: _write_p_ref_yuv(v, scratch, name) for name, v in videos.items()}
        if args.stage in ("native", "pht"):
            run_dcvc_or_pht(args.stage, videos, ref_yuvs, args.out, own_pids, force=args.force)
        elif args.stage == "grace":
            run_grace_official(videos, ref_yuvs, args.out, own_pids, force=args.force)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
