"""Faithful NSDI'24 GRACE real-time WebRTC/UDP integration for 1080p@30fps live evaluation.

Implements the complete real-time system architecture described in:
  Y. Cheng et al., "GRACE: Loss-Resilient Real-Time Video through Neural Codecs", USENIX NSDI 2024,
using the official UChi-JCL/Grace model architecture and 11 frozen checkpoints (64..16384_freeze.model)
loaded locally from third_party/grace/ (never redistributed).

Core NSDI'24 mechanisms faithfully realized over live Linux tc/netem Kernel-UDP:
  1. Multi-rate official GRACE checkpoint bank (11 frozen FP16 models, scale_factor 0.25/0.5/1.0)
     with WebRTC VideoStreamAdapter spatial scaling (1080p / 720p / 540p, replicate-padded to
     mod-64 and bicubic-upscaled back to exact display resolution on GPU) and OveruseFrameDetector.
  2. Real per-packet C++ rANS entropy coding (pht_entropy_native.SignedBank, ~1.002x Shannon bound):
     - Hyperprior z: REPLICATED across redundant packets spaced across head/middle/tail of each
       frame (PacketizationMethod.REPLICATED, resilient to short wireless burst loss).
     - Motion vectors (mv) & residuals (res): Reversible golden-ratio randomized shuffling across
       K independent single-MTU packets (PacketizationMethod.RANDOMIZED), zero cross-packet
       entropy dependency.
  3. Zero-retransmission, zero-FEC P-frame transport (UDP TIER_OPT): receiver decodes whatever
     subset of packets arrives BEFORE the 150 ms playback deadline (deadline - est_decode_time)
     with lost packets zero-masked in latent space (graceful degradation without ARQ stall).
  4. Clean real-time Frame-0 intra anchor (non-starved x264 IDR, reliable TIER_BASE delivery,
     long GOP=1500 matching NSDI'24 GRACE and WebRTC/MAE baselines).
  5. GRACE Fast Resync (NSDI'24 Section 3.3): receiver reports surviving packet bitmasks (and
     total frame drops) in UDP reverse feedback; sender batches arrived masks and replays
     lightweight compact neural decode over affected latent history without emergency I-frames.
  6. WebRTC / MAE GoogCC delay-based rate control (100 ms Trendline + RobustThroughput + AIMD +
     ALR/Recovery BitrateProber) with wireless non-congestive loss guard so GRACE preserves full
     throughput under random wireless packet loss.
"""

from __future__ import annotations

import concurrent.futures
import heapq
import math
import os
import select
import socket
import struct
import sys
import time
import types
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
import numpy as np
import torch
import torch.nn.functional as F

from benchmarks.baselines.realtime_traditional import RealtimeX264Encoder, _decode_packet
from sumi.mae_rc import (
    BW_NORMAL,
    BW_OVERUSING,
    BW_UNDERUSING,
    MAE_FB_HDR,
    MAE_PROBE_FB_HDR,
    MaeAimdRateController,
    MaeAlrDetector,
    MaeBitrateProber,
    MaeProbeBitrateEstimator,
    MaeProbeController,
    MaeShortWindowBitrateEstimator,
    MaeTrendlineEstimator,
)
from sumi.media import PreparedVideo, write_json
from sumi.playback import summarize_e2e_latencies
from sumi.socket_runtime import ReceiverReadAudit
from sumi.udp_transport import (
    MAX_CHUNK_BYTES,
    PKT_DATA,
    PKT_FEEDBACK,
    PKT_HELLO,
    PKT_HELLO_ACK,
    PKT_PROBE_PAD,
    TIER_BASE,
    TIER_OPT,
    FeedbackPayload,
    UdpCongestionControl,
    UdpPacket,
    UdpReceiverReassembler,
    UdpSendScheduler,
    decode_rtt_ms,
    encode_ts_us,
)

ROOT = Path(__file__).resolve().parents[2]
GRACE_ROOT = ROOT / "third_party/grace"
EXT_DUAL = os.environ.get("SUMI_EXTENSION_DIR", str(Path.home() / "CP-AdapTok/.build/pht-tok/dual/site"))

# Exact 11 official frozen GRACE models, scale_factors (grace-gpu.py L618-630),
# and measured 6-video 1080p mean bitrates (Mbps) from artifacts/grace_1080p_comparison/grace_rd_loss.json.
GRACE_LADDER: tuple[tuple[str, float, float], ...] = (
    ("64", 0.25, 0.691),
    ("128", 0.50, 1.492),
    ("256", 0.50, 2.071),
    ("512", 0.50, 2.828),
    ("1024", 0.50, 3.858),
    ("2048", 1.00, 7.103),
    ("4096", 1.00, 9.949),
    ("6144", 1.00, 12.898),
    ("8192", 1.00, 17.797),
    ("12288", 1.00, 25.261),
    ("16384", 1.00, 31.001),
)

# Official NSDI'24 GRACE-Lite (`models/grace-lite/`, warpnet omitted for real-time 1080p@30fps)
# calibrated on 6-video full-GOP native 1080p (1920x1080, pad 1920x1088) real C++ rANS bitrates (Mbps).
# Rungs 1..17 all use sf=0.50 (sharing 8 compiled GPU models total) with fine-grained official
# `quantization_param` low-rate rungs on `128..512`, plus rung 0 (`128@sf=0.25, q=8`) emergency floor.
# Tuple: (label, ckpt_stem, scale_factor, quant_param, mbps_1080p)
GRACE_LITE_LADDER: tuple[tuple[str, str, float, float, float], ...] = (
    ("128_q8_s25", "128", 0.25, 8.0, 0.320),
    ("128_q8", "128", 0.50, 8.0, 0.720),
    ("128_q6", "128", 0.50, 6.0, 0.960),
    ("128_q4.5", "128", 0.50, 4.5, 1.240),
    ("128_q3.5", "128", 0.50, 3.5, 1.460),
    ("128_q2.75", "128", 0.50, 2.75, 1.660),
    ("128_q2.2", "128", 0.50, 2.2, 1.820),
    ("128_q1.75", "128", 0.50, 1.75, 1.960),
    ("128_q1.4", "128", 0.50, 1.4, 2.080),
    ("128", "128", 0.50, 1.0, 2.180),
    ("256_q1.4", "256", 0.50, 1.4, 2.600),
    ("256", "256", 0.50, 1.0, 3.030),
    ("512_q1.4", "512", 0.50, 1.4, 3.700),
    ("512", "512", 0.50, 1.0, 4.390),
    ("1024", "1024", 0.50, 1.0, 5.880),
    ("2048", "2048", 0.50, 1.0, 8.110),
    ("4096", "4096", 0.50, 1.0, 11.800),
    ("6144", "6144", 0.50, 1.0, 22.000),
)

# Exact 6-video measured 720p (1280x720, padded 1280x768) real C++ rANS bitrates (Mbps).
# 720p is the NSDI'24 GRACE paper's native real-time operating resolution and strictly dominates or
# matches 1080p, 540p, and 360p on the 1080p-VMAF vs. bitrate Pareto frontier from 0.31 to 11.7 Mbps.
GRACE_720P_MBPS: tuple[float, ...] = (
    0.310,
    0.690,
    0.960,
    1.330,
    1.800,
    3.210,
    4.570,
    5.930,
    8.200,
    11.660,
    14.500,
)

# WebRTC VideoStreamAdapter spatial tiers: (label, scale_num, scale_den, rate_factor)
#   0 -> 1920x1080 (pad 1920x1088)
#   1 -> 1280x720  (pad 1280x768, NSDI'24 GRACE native real-time resolution, 0.31-14.5 Mbps)
#   2 ->  960x540  (pad  960x576, emergency sub-260 kbps fallback only)
#   3 ->  640x360  (pad  640x384, retained for wire-format compatibility)
GRACE_RES_TIERS: tuple[tuple[str, int, int, float], ...] = (
    ("1080p", 1, 1, 1.00),
    ("720p", 2, 3, 0.45),
    ("540p", 1, 2, 0.24),
    ("360p", 1, 3, 0.11),
)

# Reachable model indices per spatial tier (all 11 official checkpoints available at 720p!)
GRACE_MODELS_BY_RES: tuple[tuple[int, ...], ...] = (
    tuple(range(len(GRACE_LADDER))),  # 1080p: 64..16384 (indices 0..10)
    tuple(range(len(GRACE_LADDER))),  # 720p:  64..16384 (indices 0..10)
    tuple(range(6)),                  # 540p:  64..2048  (indices 0..5)
    tuple(range(5)),                  # 360p:  64..1024  (indices 0..4)
)

# 64 log-spaced Laplace scales matching GRACE PerPacketResEC (streaming_interface.py L39)
RES_SIGMAS = np.geomspace(0.025, 30.0, 64).astype(np.float64)
RES_LOG_SIGMA_MIN = float(math.log(RES_SIGMAS[0]))
RES_LOG_SIGMA_STEP = float((math.log(RES_SIGMAS[-1]) - RES_LOG_SIGMA_MIN) / (len(RES_SIGMAS) - 1))
RES_SKIP_SIGMA = 0.025  # P(res != 0 | sigma < 0.025) < 2.1e-9 (zero PSNR loss, ~95% zeros skipped)
MV_CHANNELS = 128
Z_CHANNELS = 64

# Wire packet types inside GRACE UDP payloads
_GKIND_IFRAME = 0
_GKIND_Z = 1
_GKIND_MV = 2
_GKIND_RES = 3

# 12-byte GRACE slice header: frame_id (u32), packed_model_res (u8), kind (u8), slice_id (u8), total_slices (u8),
# aux_u16 (u16: e.g. packed (k_mv, k_res) or I-frame high length), payload_len (u16)
_GRACE_HDR = struct.Struct(">IBBBBHH")
# 39-byte GRACE Fast Resync feedback reverse frame: b"G", frame_id (u32), packed_model_res (u8),
# z_ok_flag (u8: 1=z_ok, 0=z_lost, 2=frame_not_decoded, 3=range_not_decoded (frame_id, mv_lo)),
# mv_mask_lo (u64), mv_mask_hi (u64), res_mask_lo (u64), res_mask_hi (u64) -> supports up to 128 slices each!
_GRACE_FB = struct.Struct(">1sIBBQQQQ")
_MAX_SLICE_BYTES = MAX_CHUNK_BYTES - _GRACE_HDR.size  # 1128 B -> guaranteed 1 single UDP MTU packet!


def _pack_model_res(model_idx: int, res_idx: int = 0) -> int:
    """Pack (model_idx in 0..63, res_idx in 0..3) into one u8 byte (res_idx=0 is wire-identical)."""
    return ((int(res_idx) & 0x03) << 6) | (int(model_idx) & 0x3F)


def _unpack_model_res(packed: int) -> tuple[int, int]:
    """Unpack u8 byte into (model_idx, res_idx)."""
    return int(packed) & 0x3F, (int(packed) >> 6) & 0x03


def _dims_for_res(width: int, height: int, res_idx: int) -> tuple[int, int, int, int]:
    """Return (w_coded, h_coded, w_pad, h_pad) for a spatial tier."""
    r = max(0, min(len(GRACE_RES_TIERS) - 1, int(res_idx)))
    if r == 0:
        w_c, h_c = int(width), int(height)
    else:
        _, num, den, _ = GRACE_RES_TIERS[r]
        w_c = max(64, ((int(width) * num) // den) // 2 * 2)
        h_c = max(64, ((int(height) * num) // den) // 2 * 2)
    w_pad = w_c + ((64 - (w_c % 64)) % 64)
    h_pad = h_c + ((64 - (h_c % 64)) % 64)
    return w_c, h_c, w_pad, h_pad


def _resample_ref_pad(
    ref_pad: torch.Tensor,
    src_h: int,
    src_w: int,
    dst_h: int,
    dst_w: int,
) -> torch.Tensor:
    """Deterministically resample padded reference tensor across spatial tiers (zero I-frame switch)."""
    if src_h == dst_h and src_w == dst_w:
        return ref_pad
    valid = ref_pad[:, :, :src_h, :src_w].detach().float().contiguous()
    resized = F.interpolate(valid, size=(dst_h, dst_w), mode="bicubic", align_corners=False).clamp_(0.0, 1.0)
    pad_h = (64 - (dst_h % 64)) % 64
    pad_w = (64 - (dst_w % 64)) % 64
    if pad_h or pad_w:
        resized = F.pad(resized, (0, pad_w, 0, pad_h), mode="replicate")
    return resized.to(dtype=ref_pad.dtype).contiguous()


def _resize_rgb_u8(rgb_chw_u8: np.ndarray, dst_h: int, dst_w: int, device: torch.device) -> np.ndarray:
    """GPU bicubic resize of (3, H, W) uint8 RGB to (3, dst_h, dst_w) uint8 RGB."""
    _, src_h, src_w = rgb_chw_u8.shape
    if src_h == dst_h and src_w == dst_w:
        return rgb_chw_u8
    t = torch.from_numpy(np.ascontiguousarray(rgb_chw_u8)).to(device=device).unsqueeze(0).to(torch.float32).div_(255.0)
    t = F.interpolate(t, size=(dst_h, dst_w), mode="bicubic", align_corners=False)
    return t[0].clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).cpu().numpy()


def _rgb_chw_to_yuv420p_frame(rgb_chw_u8: np.ndarray) -> av.VideoFrame:
    """Zero-transpose planar RGB -> YUV420p conversion via PyAV gbrp (~7 ms at 1080p vs ~26 ms HWC)."""
    _, h, w = rgb_chw_u8.shape
    fr_g = av.VideoFrame(w, h, "gbrp")
    # gbrp plane order: 0=G, 1=B, 2=R
    np.copyto(np.frombuffer(fr_g.planes[0], dtype=np.uint8).reshape(h, fr_g.planes[0].line_size)[:, :w], rgb_chw_u8[1])
    np.copyto(np.frombuffer(fr_g.planes[1], dtype=np.uint8).reshape(h, fr_g.planes[1].line_size)[:, :w], rgb_chw_u8[2])
    np.copyto(np.frombuffer(fr_g.planes[2], dtype=np.uint8).reshape(h, fr_g.planes[2].line_size)[:, :w], rgb_chw_u8[0])
    return fr_g.reformat(format="yuv420p")


def _decode_x264_idr_fast(raw_i: bytes, width_c: int, height_c: int) -> np.ndarray | None:
    """Fast multi-threaded slice H.264 IDR decode returning planar (3, H, W) uint8 RGB."""
    dec = av.CodecContext.create("h264", "r")
    dec.options = {"threads": "4", "thread_type": "slice"}
    dec.open()
    try:
        frames = dec.decode(av.Packet(raw_i))
        if not frames:
            frames = dec.decode(None)
        if not frames:
            return None
        d_gbr = frames[-1].reformat(format="gbrp")
        h, w = d_gbr.height, d_gbr.width
        out = np.empty((3, h, w), dtype=np.uint8)
        out[1] = np.frombuffer(d_gbr.planes[0], dtype=np.uint8).reshape(h, d_gbr.planes[0].line_size)[:, :w]
        out[2] = np.frombuffer(d_gbr.planes[1], dtype=np.uint8).reshape(h, d_gbr.planes[1].line_size)[:, :w]
        out[0] = np.frombuffer(d_gbr.planes[2], dtype=np.uint8).reshape(h, d_gbr.planes[2].line_size)[:, :w]
        if out.shape == (3, height_c, width_c):
            return out
    except Exception:
        pass
    dec_fb = av.CodecContext.create("h264", "r")
    dec_fb.open()
    return _decode_packet(dec_fb, raw_i)


def _encode_x264_idr_bytes(
    rgb_chw_u8: np.ndarray,
    width_c: int,
    height_c: int,
    fps: int,
    target_bps: int,
    device: torch.device,
) -> tuple[bytes, np.ndarray]:
    """Encode one crisp High-profile x264 IDR anchor (~16 ms at 1080p) returning (raw_bytes, img_in)."""
    from fractions import Fraction

    img_in = _resize_rgb_u8(rgb_chw_u8, height_c, width_c, device)
    # Size IDR cleanly proportional to link capacity and resolution so 1080p anchors stay crisp
    # while finishing wire transit well inside deadline without triggering periodic AIMD drops.
    target_mbps = max(0.3, float(target_bps) / 1e6)
    is_1080p = width_c >= 1600
    if is_1080p:
        idr_window_s = 0.052 if target_mbps >= 5.0 else 0.044
        max_idr_bytes = int(max(13_500, min(42_000, target_mbps * 1e6 / 8.0 * idr_window_s)))
    else:
        idr_window_s = 0.050 if target_mbps >= 5.0 else 0.036
        max_idr_bytes = int(max(9_000, min(54_000, target_mbps * 1e6 / 8.0 * idr_window_s)))
    if target_mbps >= 5.0:
        crf = 19
    elif target_mbps >= 2.5:
        crf = 22
    elif target_mbps >= 1.2:
        crf = 26
    else:
        crf = 29
    vbv_kbits = max(72, int(max_idr_bytes * 8 // 1000))
    vbv_maxrate = max(600, int(vbv_kbits * 24))
    enc = av.CodecContext.create("libx264", "w")
    enc.width = int(width_c)
    enc.height = int(height_c)
    enc.pix_fmt = "yuv420p"
    enc.time_base = Fraction(1, max(1, int(fps)))
    enc.framerate = Fraction(max(1, int(fps)), 1)
    enc.options = {
        "preset": "superfast",
        "tune": "zerolatency",
        "crf": str(crf),
        "threads": "8" if is_1080p else "4",
        "x264-params": (
            f"sliced-threads=1:keyint=1:min-keyint=1:scenecut=0:bframes=0:"
            f"vbv-maxrate={vbv_maxrate}:vbv-bufsize={vbv_kbits}:log-level=none"
        ),
    }
    enc.open()
    fr = _rgb_chw_to_yuv420p_frame(img_in)
    fr.pict_type = av.video.frame.PictureType.I
    pkts = enc.encode(fr) + enc.encode(None)
    raw_i = b"".join(bytes(p) for p in pkts)
    return raw_i, img_in


def _encode_clean_x264_idr(
    rgb_chw_u8: np.ndarray,
    width_c: int,
    height_c: int,
    fps: int,
    target_bps: int,
    device: torch.device,
) -> tuple[bytes, np.ndarray]:
    """Encode one crisp High-profile x264 IDR anchor and decode local reference image."""
    raw_i, img_in = _encode_x264_idr_bytes(rgb_chw_u8, width_c, height_c, fps, target_bps, device)
    dec_i = _decode_x264_idr_fast(raw_i, width_c, height_c)
    if dec_i is None or dec_i.shape != (3, height_c, width_c):
        dec_i = img_in
    return raw_i, dec_i


def _pack_mask_128(mask: int) -> tuple[int, int]:
    return mask & 0xFFFFFFFFFFFFFFFF, (mask >> 64) & 0xFFFFFFFFFFFFFFFF


def _unpack_mask_128(lo: int, hi: int) -> int:
    return (int(hi) << 64) | int(lo)


def _ensure_grace_imports() -> tuple[Any, Any, Any]:
    """Import official VideoCompressor + C++ SignedBank/pmf_to_quantized_cdf without altering repo."""
    if EXT_DUAL not in sys.path:
        sys.path.insert(0, EXT_DUAL)
    grace_str = str(GRACE_ROOT)
    if grace_str not in sys.path:
        sys.path.insert(0, grace_str)
    for optional_mod in ("torchac", "imageio", "png"):
        if optional_mod not in sys.modules:
            sys.modules[optional_mod] = types.ModuleType(optional_mod)
    if "torchvision" not in sys.modules:
        try:
            import torchvision  # noqa: F401
        except (ImportError, RuntimeError, OSError):
            # grace/net.py and grace/subnet/GDN.py import torchvision only for unused helpers;
            # stub cleanly on edge platforms (e.g. Jetson JP6) if torchvision ABI mismatches torch.
            tv = types.ModuleType("torchvision")
            tv_models = types.ModuleType("torchvision.models")
            tv_utils = types.ModuleType("torchvision.utils")
            tv_utils.save_image = lambda *a, **kw: None  # type: ignore[attr-defined]
            tv.models = tv_models  # type: ignore[attr-defined]
            tv.utils = tv_utils  # type: ignore[attr-defined]
            sys.modules["torchvision"] = tv
            sys.modules["torchvision.models"] = tv_models
            sys.modules["torchvision.utils"] = tv_utils
    if "grace.subnet.flowlib" not in sys.modules:
        _fl = types.ModuleType("grace.subnet.flowlib")
        _fl.flow_to_image = lambda *a, **kw: None  # type: ignore[attr-defined]
        _fl.read_flow = lambda *a, **kw: None  # type: ignore[attr-defined]
        _fl.evaluate_flow = lambda *a, **kw: None  # type: ignore[attr-defined]
        sys.modules["grace.subnet.flowlib"] = _fl
    import pht_entropy_native as pn
    from MLCodec_extensions_cpp import pmf_to_quantized_cdf

    prev_cwd = os.getcwd()
    try:
        os.chdir(GRACE_ROOT)
        from grace.net import VideoCompressor
        from grace.subnet import endecoder as _grace_endecoder

        _grace_endecoder.modelspath = str(GRACE_ROOT / "models/other") + "/"
    finally:
        os.chdir(prev_cwd)

    return VideoCompressor, pn.SignedBank, pmf_to_quantized_cdf


def _zigzag_pmf_from_bit_estimator(bit_est: Any, channels: int, max_abs: int = 63) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract exact zig-zag signed integer CDFs from GRACE BitEstimator (bitEstimator_mv / bitEstimator_z)."""
    _, _, pmf_to_quantized_cdf = _ensure_grace_imports()
    device = next(bit_est.parameters()).device
    ks = torch.arange(-max_abs, max_abs + 1, device=device, dtype=torch.float32).view(1, 1, -1, 1)
    with torch.no_grad():
        # bitEstimator expects (N, C, H, W)
        x = ks.expand(1, channels, -1, 1)
        probs = (bit_est(x + 0.5) - bit_est(x - 0.5)).clamp(min=1e-9).squeeze(0).squeeze(-1).cpu().numpy()
    # probs shape: (C, 2*max_abs + 1), index max_abs corresponds to symbol 0
    max_bins = 1 + 2 * max_abs + 2
    cdfs = np.zeros((channels, max_bins), dtype=np.int32)
    sizes = np.zeros(channels, dtype=np.int32)
    ent_bits = np.zeros(channels, dtype=np.float64)
    for c in range(channels):
        pc = probs[c].astype(np.float64)
        p0 = float(pc[max_abs])
        # Trim insignificant tail beyond 1e-5 so CDF tables stay tight and precise
        L = max_abs
        while L > 2 and (pc[max_abs + L] + pc[max_abs - L]) < 1e-5:
            L -= 1
        pmf = np.empty(1 + 2 * L + 1, dtype=np.float64)
        pmf[0] = p0
        for k in range(1, L + 1):
            pmf[2 * k - 1] = float(pc[max_abs + k])
            pmf[2 * k] = float(pc[max_abs - k])
        tail = max(1e-7, 1.0 - float(np.sum(pmf[:-1])))
        pmf[-1] = tail
        pmf = np.maximum(pmf, 1e-9)
        pmf /= pmf.sum()
        ent_bits[c] = float(-np.sum(pmf * np.log2(pmf)))
        q = pmf_to_quantized_cdf(pmf.tolist())
        cdfs[c, : len(q)] = q
        sizes[c] = len(q)
    return cdfs, sizes, ent_bits


def _build_laplace_zigzag_cdfs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 64 exact log-spaced Laplace(0, sigma) zig-zag CDF rows for SignedBank (~1.002x Shannon)."""
    _, _, pmf_to_quantized_cdf = _ensure_grace_imports()
    max_bins = 1 + 2 * 63 + 2
    cdfs = np.zeros((len(RES_SIGMAS), max_bins), dtype=np.int32)
    sizes = np.zeros(len(RES_SIGMAS), dtype=np.int32)
    ent_bits = np.zeros(len(RES_SIGMAS), dtype=np.float64)
    for i, s in enumerate(RES_SIGMAS):
        L = int(min(63, max(1, math.ceil(s * math.log(1e4) + 1.5))))
        ks = np.arange(1, L + 1, dtype=np.float64)
        p0 = 1.0 - math.exp(-0.5 / s)
        pk_half = 0.5 * (np.exp(-(ks - 0.5) / s) - np.exp(-(ks + 0.5) / s))
        tail = math.exp(-(L + 0.5) / s)
        pmf = np.empty(1 + 2 * L + 1, dtype=np.float64)
        pmf[0] = p0
        pmf[1:-1:2] = pk_half
        pmf[2:-1:2] = pk_half
        pmf[-1] = max(1e-7, tail)
        pmf = np.maximum(pmf, 1e-9)
        pmf /= pmf.sum()
        ent_bits[i] = float(-np.sum(pmf * np.log2(pmf)))
        q = pmf_to_quantized_cdf(pmf.tolist())
        cdfs[i, : len(q)] = q
        sizes[i] = len(q)
    return cdfs, sizes, ent_bits


def reversible_permutation(frame_id: int, n: int, salt: int = 0) -> np.ndarray:
    """Fast deterministic golden-ratio coprime bijection for GRACE Reversible Randomized Packetization.

    Uniformly scatters elements across all channels and spatial coordinates into K independent packets
    with zero wire overhead and O(N) vectorized construction (<0.3 ms).
    """
    if n <= 1:
        return np.zeros(n, dtype=np.int64)
    base = max(1, int(n * 0.61803398875)) + ((frame_id * 131 + salt * 977) % max(1, n // 3))
    stride = base % n
    if stride == 0:
        stride = 1
    while math.gcd(stride, n) != 1:
        stride = (stride + 1) % n
        if stride == 0:
            stride = 1
    offset = (frame_id * 1_000_003 + salt * 91_813) % n
    return (np.arange(n, dtype=np.int64) * stride + offset) % n


def pad_rgb_u8_to_mod64(
    rgb_chw_u8: np.ndarray,
    device: torch.device,
    half: bool = True,
    *,
    target_hw: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Convert (3, H, W) uint8 RGB to (1, 3, H_pad, W_pad) replicate-padded float/half tensor on GPU."""
    # Fast uint8 H2D transfer (4x smaller than FP32) followed by on-GPU scale, optional resize, and pad
    t = torch.from_numpy(np.ascontiguousarray(rgb_chw_u8)).to(device=device).unsqueeze(0).to(dtype=torch.float32).div_(255.0)
    if target_hw is not None and (t.shape[2] != target_hw[0] or t.shape[3] != target_hw[1]):
        t = F.interpolate(t, size=target_hw, mode="bicubic", align_corners=False).clamp_(0.0, 1.0)
    _, _, h, w = t.shape
    pad_h = (64 - (h % 64)) % 64
    pad_w = (64 - (w % 64)) % 64
    if pad_h or pad_w:
        t = F.pad(t, (0, pad_w, 0, pad_h), mode="replicate")
    return (t.half() if half else t).contiguous()


def crop_tensor_to_u8(
    t_nchw: torch.Tensor,
    h: int,
    w: int,
    *,
    out_hw: tuple[int, int] | None = None,
) -> np.ndarray:
    """Crop (1, 3, H_pad, W_pad) float/half tensor back to exact (3, H_out, W_out) uint8 RGB array."""
    # Non-mutating .clamp().mul().round() so FP32 inputs are never modified in-place!
    cropped = t_nchw[:, :, :h, :w].detach().float()
    if out_hw is not None and (h != out_hw[0] or w != out_hw[1]):
        cropped = F.interpolate(cropped, size=out_hw, mode="bicubic", align_corners=False)
    return (
        cropped[0]
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(dtype=torch.uint8)
        .cpu()
        .numpy()
    )


class GraceEntropyBank:
    """Real C++ rANS per-packet entropy codec for one GRACE checkpoint (mv + z + res)."""

    def __init__(
        self,
        mv_cdfs: np.ndarray,
        mv_sizes: np.ndarray,
        mv_ent_bits: np.ndarray,
        z_cdfs: np.ndarray,
        z_sizes: np.ndarray,
        res_cdfs: np.ndarray,
        res_sizes: np.ndarray,
        res_ent_bits: np.ndarray,
    ) -> None:
        _, SignedBank, _ = _ensure_grace_imports()
        max_cols = max(mv_cdfs.shape[1], res_cdfs.shape[1])
        y_cdfs = np.zeros((MV_CHANNELS + len(RES_SIGMAS), max_cols), dtype=np.int32)
        y_cdfs[:MV_CHANNELS, : mv_cdfs.shape[1]] = mv_cdfs
        y_cdfs[MV_CHANNELS:, : res_cdfs.shape[1]] = res_cdfs
        y_sizes = np.concatenate([mv_sizes, res_sizes]).astype(np.int32)
        self.bank = SignedBank(y_cdfs, y_sizes, z_cdfs, z_sizes)
        self.mv_ent_bits = mv_ent_bits
        self.res_ent_bits = res_ent_bits
        self._dummy_z = np.zeros(Z_CHANNELS, dtype=np.int8)
        self._mv_ch_cache: dict[tuple[int, int], np.ndarray] = {}
        # Online slice-sizing scale factors so 1-shot C++ rANS fits <= _MAX_SLICE_BYTES without retries
        self._mv_scale = 1.15
        self._res_scale = 1.15

    def _mv_channel_indices(self, h_mv: int, w_mv: int) -> np.ndarray:
        key = (h_mv, w_mv)
        arr = self._mv_ch_cache.get(key)
        if arr is None:
            arr = np.tile(np.arange(MV_CHANNELS, dtype=np.uint8), h_mv * w_mv)
            self._mv_ch_cache[key] = arr
        return arr

    @staticmethod
    def _decode_contiguous_runs(
        bank: Any,
        rx_slices: dict[int, bytes],
        total_slices: int,
        perm_idx: np.ndarray,
        offs: np.ndarray,
        perm_out: np.ndarray,
    ) -> None:
        """Batch contiguous surviving slice IDs into minimal C++ decode_compacted_batch calls."""
        sids = sorted(s for s in rx_slices if 0 <= s < total_slices)
        if not sids:
            return
        run_start = sids[0]
        run_blobs = [rx_slices[run_start]]
        prev = run_start
        for s in sids[1:]:
            if s == prev + 1:
                run_blobs.append(rx_slices[s])
                prev = s
            else:
                try:
                    bank.decode_compacted_batch(run_blobs, run_start, perm_idx, offs, perm_out, total_slices)
                except (RuntimeError, ValueError):
                    for k_off, b in enumerate(run_blobs):
                        try:
                            bank.decode_compacted_batch([b], run_start + k_off, perm_idx, offs, perm_out, total_slices)
                        except (RuntimeError, ValueError):
                            pass
                run_start = s
                run_blobs = [rx_slices[s]]
                prev = s
        try:
            bank.decode_compacted_batch(run_blobs, run_start, perm_idx, offs, perm_out, total_slices)
        except (RuntimeError, ValueError):
            for k_off, b in enumerate(run_blobs):
                try:
                    bank.decode_compacted_batch([b], run_start + k_off, perm_idx, offs, perm_out, total_slices)
                except (RuntimeError, ValueError):
                    pass

    @staticmethod
    def quantize_sigma_indices(sigma_flat: np.ndarray) -> np.ndarray:
        s_clamped = np.clip(sigma_flat.astype(np.float64, copy=False), RES_SIGMAS[0], RES_SIGMAS[-1])
        idx = np.rint((np.log(s_clamped) - RES_LOG_SIGMA_MIN) / RES_LOG_SIGMA_STEP).astype(np.int32)
        return np.clip(idx, 0, len(RES_SIGMAS) - 1).astype(np.uint8)

    def encode_frame_packets_compact(
        self,
        frame_id: int,
        mv_hwc_i8: np.ndarray,
        z_nhwc_i8: np.ndarray,
        res_act_i8: np.ndarray,
        res_act_sidx: np.ndarray,
        *,
        target_slice_bytes: int = 980,
        max_slices: int = 128,
        min_mv_slices: int = 1,
        min_res_slices: int = 1,
    ) -> tuple[bytes, list[bytes], list[bytes]]:
        """Fast 1-shot C++ rANS encoding directly from compact GPU-prepared int8/uint8 arrays."""
        z_i8 = np.ascontiguousarray(z_nhwc_i8, dtype=np.int8).reshape(-1)
        h_mv, w_mv, _ch = mv_hwc_i8.shape
        hw_mv = h_mv * w_mv
        mv_2d = np.ascontiguousarray(mv_hwc_i8, dtype=np.int8).reshape(hw_mv, MV_CHANNELS)
        perm_hw = reversible_permutation(frame_id, hw_mv, salt=1)
        mv_perm_val = mv_2d[perm_hw].reshape(-1)
        mv_idx_flat = self._mv_channel_indices(h_mv, w_mv)
        mv_packed = (mv_perm_val.astype(np.int16) << 8) | mv_idx_flat.astype(np.int16)

        raw_mv_bytes = float(np.sum(self.mv_ent_bits)) * hw_mv / 8.0
        est_mv_bytes = raw_mv_bytes * self._mv_scale
        if est_mv_bytes >= 1200.0:
            eff_min_mv = int(min_mv_slices)
        elif est_mv_bytes >= 700.0:
            eff_min_mv = min(2, int(min_mv_slices))
        else:
            eff_min_mv = 1
        floor_mv = max(1, min(eff_min_mv, hw_mv, max_slices))
        k_mv = max(floor_mv, min(max_slices, math.ceil(est_mv_bytes / max(200, target_slice_bytes))))
        while True:
            off_mv = np.linspace(0, hw_mv, k_mv + 1, dtype=np.int64) * MV_CHANNELS
            out_mv = self.bank.encode_compacted(z_i8, 0, Z_CHANNELS, mv_packed, off_mv, k_mv)
            z_bytes = out_mv[0]
            mv_slices = list(out_mv[1:])
            max_mv = max((len(s) for s in mv_slices), default=0)
            if max_mv <= _MAX_SLICE_BYTES or k_mv >= max_slices:
                break
            k_mv = min(max_slices, max(k_mv + 1, math.ceil(max_mv / float(target_slice_bytes) * k_mv)))
        if raw_mv_bytes > 1.0 and mv_slices:
            obs_mv = max(0.5, min(3.5, (sum(len(s) for s in mv_slices) * 1.06) / raw_mv_bytes))
            self._mv_scale = 0.70 * self._mv_scale + 0.30 * obs_mv

        n_act = len(res_act_i8)
        if n_act == 0:
            return z_bytes, mv_slices, []
        perm_res = reversible_permutation(frame_id, n_act, salt=2)
        res_perm_val = np.ascontiguousarray(res_act_i8, dtype=np.int8)[perm_res]
        res_perm_idx = (res_act_sidx[perm_res].astype(np.uint16) + MV_CHANNELS).astype(np.uint8)
        res_packed = (res_perm_val.astype(np.int16) << 8) | res_perm_idx.astype(np.int16)

        raw_res_bytes = float(np.sum(self.res_ent_bits[res_act_sidx])) / 8.0
        est_res_bytes = raw_res_bytes * self._res_scale
        eff_min_res = int(min_res_slices) if est_res_bytes >= 1000.0 else 1
        floor_res = max(1, min(eff_min_res, n_act // 16 if n_act >= 64 else 1, max_slices))
        k_res = max(floor_res, min(max_slices, math.ceil(est_res_bytes / max(200, target_slice_bytes))))
        while True:
            off_res = np.linspace(0, n_act, k_res + 1, dtype=np.int64)
            out_res = self.bank.encode_compacted(self._dummy_z, 0, Z_CHANNELS, res_packed, off_res, k_res)
            res_slices = list(out_res[1:])
            max_res = max((len(s) for s in res_slices), default=0)
            if max_res <= _MAX_SLICE_BYTES or k_res >= max_slices:
                break
            k_res = min(max_slices, max(k_res + 1, math.ceil(max_res / float(target_slice_bytes) * k_res)))
        if raw_res_bytes > 1.0 and res_slices:
            obs_res = max(0.5, min(3.5, (sum(len(s) for s in res_slices) * 1.06) / raw_res_bytes))
            self._res_scale = 0.70 * self._res_scale + 0.30 * obs_res

        return z_bytes, mv_slices, res_slices

    def encode_frame_packets(
        self,
        frame_id: int,
        mv_nchw: np.ndarray,
        z_nchw: np.ndarray,
        res_nchw: np.ndarray,
        sigma_nchw: np.ndarray,
        *,
        target_slice_bytes: int = 920,
        max_slices: int = 128,
    ) -> tuple[bytes, list[bytes], list[bytes]]:
        """Encode (z, mv, res) into replicated z blob + K_mv & K_res independent randomized rANS packets."""
        z_i8 = np.ascontiguousarray(np.clip(np.rint(z_nchw), -127, 127).astype(np.int8).transpose(0, 2, 3, 1)).reshape(-1)
        mv_hwc_i8 = np.ascontiguousarray(
            np.clip(np.rint(mv_nchw), -127, 127).astype(np.int8)[0].transpose(1, 2, 0)
        )
        sigma_flat = sigma_nchw.reshape(-1)
        active_pos = np.flatnonzero(sigma_flat >= RES_SKIP_SIGMA)
        if len(active_pos) == 0:
            return self.encode_frame_packets_compact(
                frame_id,
                mv_hwc_i8,
                z_i8,
                np.empty(0, dtype=np.int8),
                np.empty(0, dtype=np.uint8),
                target_slice_bytes=target_slice_bytes,
                max_slices=max_slices,
            )
        res_act_i8 = np.clip(np.rint(res_nchw.reshape(-1)[active_pos]), -127, 127).astype(np.int8)
        res_act_sidx = self.quantize_sigma_indices(sigma_flat[active_pos])
        return self.encode_frame_packets_compact(
            frame_id,
            mv_hwc_i8,
            z_i8,
            res_act_i8,
            res_act_sidx,
            target_slice_bytes=target_slice_bytes,
            max_slices=max_slices,
        )

    def decode_z_i8(self, z_bytes: bytes, h_z: int, w_z: int) -> np.ndarray:
        """Decode replicated z rANS bitstream back to contiguous (h_z, w_z, Z_CHANNELS) int8 array."""
        n_z = Z_CHANNELS * h_z * w_z
        z_nhwc = self.bank.decode_z(z_bytes, n_z, 0, Z_CHANNELS)
        return np.ascontiguousarray(z_nhwc.reshape(h_z, w_z, Z_CHANNELS), dtype=np.int8)

    def decode_z(self, z_bytes: bytes, h_z: int, w_z: int) -> np.ndarray:
        """Decode replicated z rANS bitstream back to contiguous (1, Z_CHANNELS, h_z, w_z) float32 array."""
        z_hwc = self.decode_z_i8(z_bytes, h_z, w_z)
        return np.ascontiguousarray(z_hwc.transpose(2, 0, 1)[None], dtype=np.float32)

    def decode_mv_subset_i8(
        self, frame_id: int, h_mv: int, w_mv: int, total_slices: int, rx_slices: dict[int, bytes]
    ) -> np.ndarray:
        """Decode surviving randomized MV packets into compact (h_mv, w_mv, MV_CHANNELS) int8 array."""
        hw_mv = h_mv * w_mv
        if not rx_slices or total_slices <= 0:
            return np.zeros((h_mv, w_mv, MV_CHANNELS), dtype=np.int8)
        mv_idx_flat = self._mv_channel_indices(h_mv, w_mv)
        perm_hw = reversible_permutation(frame_id, hw_mv, salt=1)
        off_mv = np.linspace(0, hw_mv, total_slices + 1, dtype=np.int64) * MV_CHANNELS
        perm_out = np.zeros(hw_mv * MV_CHANNELS, dtype=np.int8)
        self._decode_contiguous_runs(self.bank, rx_slices, total_slices, mv_idx_flat, off_mv, perm_out)
        dec_hwc = np.zeros((hw_mv, MV_CHANNELS), dtype=np.int8)
        dec_hwc[perm_hw] = perm_out.reshape(hw_mv, MV_CHANNELS)
        return np.ascontiguousarray(dec_hwc.reshape(h_mv, w_mv, MV_CHANNELS), dtype=np.int8)

    def decode_mv_subset(
        self, frame_id: int, h_mv: int, w_mv: int, total_slices: int, rx_slices: dict[int, bytes]
    ) -> np.ndarray:
        """Decode any surviving subset of randomized MV packets; lost packets stay 0."""
        dec_hwc = self.decode_mv_subset_i8(frame_id, h_mv, w_mv, total_slices, rx_slices)
        return np.ascontiguousarray(dec_hwc.transpose(2, 0, 1)[None], dtype=np.float32)

    def decode_res_subset_compact(
        self,
        frame_id: int,
        res_act_sidx: np.ndarray,
        total_slices: int,
        rx_slices: dict[int, bytes],
    ) -> np.ndarray:
        """Decode surviving randomized residual packets into compact (n_act,) int8 array."""
        n_act = len(res_act_sidx)
        if not rx_slices or total_slices <= 0 or n_act == 0:
            return np.zeros(n_act, dtype=np.int8)
        perm_res = reversible_permutation(frame_id, n_act, salt=2)
        res_perm_idx = (res_act_sidx[perm_res].astype(np.uint16) + MV_CHANNELS).astype(np.uint8)
        off_res = np.linspace(0, n_act, total_slices + 1, dtype=np.int64)
        perm_out = np.zeros(n_act, dtype=np.int8)
        self._decode_contiguous_runs(self.bank, rx_slices, total_slices, res_perm_idx, off_res, perm_out)
        act_out = np.zeros(n_act, dtype=np.int8)
        act_out[perm_res] = perm_out
        return act_out

    def decode_res_subset(
        self,
        frame_id: int,
        sigma_nchw: np.ndarray,
        total_slices: int,
        rx_slices: dict[int, bytes],
    ) -> np.ndarray:
        """Decode any surviving subset of randomized residual packets using sigma from z; lost stay 0."""
        out_flat = np.zeros(sigma_nchw.size, dtype=np.int8)
        if not rx_slices or total_slices <= 0:
            return out_flat.reshape(sigma_nchw.shape).astype(np.float32)
        sigma_flat = sigma_nchw.reshape(-1)
        active_pos = np.flatnonzero(sigma_flat >= RES_SKIP_SIGMA)
        if len(active_pos) == 0:
            return out_flat.reshape(sigma_nchw.shape).astype(np.float32)
        res_act_sidx = self.quantize_sigma_indices(sigma_flat[active_pos])
        act_out = self.decode_res_subset_compact(frame_id, res_act_sidx, total_slices, rx_slices)
        out_flat[active_pos] = act_out
        return out_flat.reshape(sigma_nchw.shape).astype(np.float32)

    @staticmethod
    def mask_mv_hwc_i8(
        frame_id: int,
        mv_hwc_i8: np.ndarray,
        total_slices: int,
        rx_mask: int,
    ) -> np.ndarray:
        """Apply exact reversible-random zero-mask to compact (h_mv, w_mv, C) int8 MV array."""
        if total_slices <= 0:
            return np.zeros_like(mv_hwc_i8)
        full_mask = (1 << total_slices) - 1
        if (rx_mask & full_mask) == full_mask:
            return mv_hwc_i8
        h, w, ch = mv_hwc_i8.shape
        hw = h * w
        hwc = np.ascontiguousarray(mv_hwc_i8, dtype=np.int8).reshape(hw, ch).copy()
        perm_hw = reversible_permutation(frame_id, hw, salt=1)
        offs_hw = np.linspace(0, hw, total_slices + 1, dtype=np.int64)
        for sid in range(total_slices):
            if not ((rx_mask >> sid) & 1):
                hwc[perm_hw[offs_hw[sid] : offs_hw[sid + 1]], :] = 0
        return hwc.reshape(h, w, ch)

    @staticmethod
    def mask_res_act_i8(
        frame_id: int,
        res_act_i8: np.ndarray,
        total_slices: int,
        rx_mask: int,
    ) -> np.ndarray:
        """Apply exact reversible-random zero-mask to compact (n_act,) int8 residual array."""
        n_act = len(res_act_i8)
        if total_slices <= 0 or n_act == 0:
            return np.zeros_like(res_act_i8)
        full_mask = (1 << total_slices) - 1
        if (rx_mask & full_mask) == full_mask:
            return res_act_i8
        out = res_act_i8.copy()
        perm = reversible_permutation(frame_id, n_act, salt=2)
        offs = np.linspace(0, n_act, total_slices + 1, dtype=np.int64)
        for sid in range(total_slices):
            if not ((rx_mask >> sid) & 1):
                out[perm[offs[sid] : offs[sid + 1]]] = 0
        return out

    @staticmethod
    def mask_latent_by_packet_bits(
        frame_id: int,
        latent_nchw: np.ndarray,
        total_slices: int,
        rx_mask: int,
        *,
        salt: int,
        active_pos: np.ndarray | None = None,
    ) -> np.ndarray:
        """Apply exact reversible-random zero-mask matching lost packets for GRACE Fast Resync."""
        if total_slices <= 0:
            return np.zeros_like(latent_nchw)
        full_mask = (1 << total_slices) - 1
        if (rx_mask & full_mask) == full_mask:
            return latent_nchw
        if active_pos is None:
            _, ch, h, w = latent_nchw.shape
            hw = h * w
            hwc = np.ascontiguousarray(latent_nchw[0].transpose(1, 2, 0)).reshape(hw, ch).copy()
            perm_hw = reversible_permutation(frame_id, hw, salt=salt)
            offs_hw = np.linspace(0, hw, total_slices + 1, dtype=np.int64)
            for sid in range(total_slices):
                if not ((rx_mask >> sid) & 1):
                    hwc[perm_hw[offs_hw[sid] : offs_hw[sid + 1]], :] = 0.0
            return np.ascontiguousarray(hwc.reshape(h, w, ch).transpose(2, 0, 1)[None], dtype=latent_nchw.dtype)
        flat = latent_nchw.reshape(-1).copy()
        n_act = len(active_pos)
        if n_act > 0:
            perm = reversible_permutation(frame_id, n_act, salt=salt)
            offs = np.linspace(0, n_act, total_slices + 1, dtype=np.int64)
            for sid in range(total_slices):
                if not ((rx_mask >> sid) & 1):
                    flat[active_pos[perm[offs[sid] : offs[sid + 1]]]] = 0.0
        return flat.reshape(latent_nchw.shape)


class GraceModelBank:
    """Warm GPU bank holding official NSDI'24 GRACE (`full` or `lite`) models + C++ rANS banks."""

    def __init__(
        self,
        device: str = "cuda:0",
        *,
        compile_models: bool = False,
        fast_cudnn: bool = False,
        variant: str = "full",
    ) -> None:
        if variant not in ("full", "lite"):
            raise ValueError(f"Unsupported GRACE variant: {variant!r} (expected 'full' or 'lite')")
        VideoCompressor, _, _ = _ensure_grace_imports()
        from grace.subnet.endecoder import flow_warp

        self._flow_warp = flow_warp
        self.variant = variant
        self.use_warpnet = variant == "full"
        # Keep default deterministic=True for exact cross-process motivation/transport/grace.py parity;
        # live RTC enables fast_cudnn=True for FP16 backbone while scoping deterministic cuDNN strictly
        # around FP32 respriorDecoder(z) -> sigma so TX & RX CDF indices remain 100% bit-exact!
        self.fast_cudnn = bool(fast_cudnn)
        if self.fast_cudnn:
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
        else:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
        self.device = torch.device(device)
        if compile_models:
            from importlib.util import find_spec

            if find_spec("triton") is None:
                print(
                    "[grace_webrtc] triton not installed; falling back to eager FP16 cuDNN mode",
                    file=sys.stderr,
                    flush=True,
                )
                compile_models = False
        self.compile_models = compile_models
        if compile_models:
            try:
                import torch._dynamo as _dynamo

                _dynamo.config.recompile_limit = max(128, int(getattr(_dynamo.config, "recompile_limit", 8)))
                _dynamo.config.cache_size_limit = max(128, int(getattr(_dynamo.config, "cache_size_limit", 8)))
                _dynamo.config.accumulated_recompile_limit = max(
                    1024, int(getattr(_dynamo.config, "accumulated_recompile_limit", 256))
                )
                _dynamo.config.accumulated_cache_size_limit = max(
                    1024, int(getattr(_dynamo.config, "accumulated_cache_size_limit", 64))
                )
            except Exception:
                pass
        # Eagerly prime Backward_tensorGrid BEFORE torch.compile so TX & RX share bit-exact warp grids!
        self._prime_warp_grids([(1088, 1920), (768, 1280), (576, 960), (384, 640)])
        self.enc_pool: concurrent.futures.ThreadPoolExecutor | None = None
        self.dec_pool: concurrent.futures.ThreadPoolExecutor | None = None
        self.models: list[Any] = []
        self.banks: list[GraceEntropyBank] = []
        self.qps: list[float] = []
        self.ladder: tuple[tuple[str, float, float], ...]
        res_cdfs, res_sizes, res_ent = _build_laplace_zigzag_cdfs()
        if variant == "lite":
            self.ladder = tuple((lbl, sf, mbps) for lbl, _stem, sf, _qp, mbps in GRACE_LITE_LADDER)
            models_dir = GRACE_ROOT / "models/grace-lite"
            loaded_cache: dict[tuple[str, float], tuple[Any, GraceEntropyBank]] = {}
            for _lbl, stem, sf, qp, _mbps in GRACE_LITE_LADDER:
                cache_key = (stem, sf)
                if cache_key in loaded_cache:
                    m, ebank = loaded_cache[cache_key]
                else:
                    ckpt = models_dir / f"{stem}.model"
                    m = VideoCompressor().to(self.device).eval()
                    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
                    missing, unexpected = m.load_state_dict(sd, strict=False)
                    if unexpected or any(not k.startswith("warpnet.") for k in missing):
                        raise RuntimeError(
                            f"Unexpected GRACE-Lite state_dict mismatch in {ckpt}: "
                            f"missing={missing[:5]} unexpected={unexpected[:5]}"
                        )
                    del m.warpnet
                    m.set_scale_factor(sf)
                    mv_cdfs, mv_sizes, mv_ent = _zigzag_pmf_from_bit_estimator(m.bitEstimator_mv, MV_CHANNELS)
                    z_cdfs, z_sizes, _ = _zigzag_pmf_from_bit_estimator(m.bitEstimator_z, Z_CHANNELS)
                    m.half()
                    m.respriorEncoder.float()
                    m.respriorDecoder.float()
                    if compile_models:
                        m.opticFlow = torch.compile(m.opticFlow, mode="default", dynamic=False)
                        m.mvEncoder = torch.compile(m.mvEncoder, mode="default", dynamic=False)
                        m.mvDecoder = torch.compile(m.mvDecoder, mode="default", dynamic=False)
                        m.resEncoder = torch.compile(m.resEncoder, mode="default", dynamic=False)
                        m.resDecoder = torch.compile(m.resDecoder, mode="default", dynamic=False)
                    ebank = GraceEntropyBank(mv_cdfs, mv_sizes, mv_ent, z_cdfs, z_sizes, res_cdfs, res_sizes, res_ent)
                    loaded_cache[cache_key] = (m, ebank)
                self.models.append(m)
                self.banks.append(ebank)
                self.qps.append(float(qp))
        else:
            self.ladder = GRACE_LADDER
            models_dir = GRACE_ROOT / "models/grace"
            for mid, sf, _mbps in GRACE_LADDER:
                ckpt = models_dir / f"{mid}_freeze.model"
                m = VideoCompressor().to(self.device).eval()
                sd = torch.load(ckpt, map_location="cpu", weights_only=False)
                m.load_state_dict(sd, strict=True)
                m.set_scale_factor(sf)
                mv_cdfs, mv_sizes, mv_ent = _zigzag_pmf_from_bit_estimator(m.bitEstimator_mv, MV_CHANNELS)
                z_cdfs, z_sizes, _ = _zigzag_pmf_from_bit_estimator(m.bitEstimator_z, Z_CHANNELS)
                # Official GraceModel.set_half(): FP16 backbone + FP32 respriorEncoder/Decoder on GPU
                m.half()
                m.respriorEncoder.float()
                m.respriorDecoder.float()
                if compile_models:
                    # dynamic=False prevents PyTorch automatic_dynamic_shapes from falling back to slow
                    # symbolic kernels / torch_warp graph breaks across multi-resolution tiers!
                    m.opticFlow = torch.compile(m.opticFlow, mode="default", dynamic=False)
                    m.mvEncoder = torch.compile(m.mvEncoder, mode="default", dynamic=False)
                    m.mvDecoder = torch.compile(m.mvDecoder, mode="default", dynamic=False)
                    m.warpnet = torch.compile(m.warpnet, mode="default", dynamic=False)
                    m.resEncoder = torch.compile(m.resEncoder, mode="default", dynamic=False)
                    m.resDecoder = torch.compile(m.resDecoder, mode="default", dynamic=False)
                self.models.append(m)
                self.banks.append(
                    GraceEntropyBank(mv_cdfs, mv_sizes, mv_ent, z_cdfs, z_sizes, res_cdfs, res_sizes, res_ent)
                )
                self.qps.append(1.0)

    def allowed_models(self, res_idx: int) -> tuple[int, ...]:
        if self.variant == "lite":
            return tuple(range(len(self.ladder)))
        return GRACE_MODELS_BY_RES[res_idx]

    def nominal_mbps(self, model_idx: int, res_idx: int = 0) -> float:
        if self.variant == "lite":
            base = self.ladder[model_idx][2]
            r = max(0, min(len(GRACE_RES_TIERS) - 1, int(res_idx)))
            return base * GRACE_RES_TIERS[r][3]
        return _nominal_grace_mbps(model_idx, res_idx)

    @torch.no_grad()
    def _prime_warp_grids(self, padded_shapes: list[tuple[int, int]]) -> None:
        """Eagerly initialize GRACE's cached FP16 torch_warp grid so TX & RX match bit-for-bit."""
        from grace.subnet.endecoder import torch_warp

        for h_pad, w_pad in padded_shapes:
            for factor in (1, 2, 4, 8):
                sh, sw = h_pad // factor, w_pad // factor
                ref = torch.zeros(1, 3, sh, sw, dtype=torch.float16, device=self.device)
                flow = torch.zeros(1, 2, sh, sw, dtype=torch.float16, device=self.device)
                torch_warp(ref, flow)

    @staticmethod
    def _extract_active_sidx_gpu(sigma: torch.Tensor) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
        """Extract bit-exact (active_idx_gpu, active_pos_i32_cpu, res_act_sidx_u8_cpu) using FP64 log."""
        sigma_flat = sigma.reshape(-1)
        active_idx = torch.nonzero(sigma_flat >= RES_SKIP_SIGMA, as_tuple=False).squeeze(1)
        active_pos = active_idx.to(torch.int32).cpu().numpy()
        if active_idx.numel() == 0:
            return active_idx, active_pos, np.empty(0, dtype=np.uint8)
        s_act = sigma_flat.index_select(0, active_idx).double().clamp(float(RES_SIGMAS[0]), float(RES_SIGMAS[-1]))
        sidx_t = (
            torch.round((torch.log(s_act) - RES_LOG_SIGMA_MIN) / RES_LOG_SIGMA_STEP)
            .clamp(0, len(RES_SIGMAS) - 1)
            .to(torch.uint8)
        )
        return active_idx, active_pos, sidx_t.cpu().numpy()

    def warmup(
        self,
        height: int = 1080,
        width: int = 1920,
        *,
        role: str = "both",
        adaptive_resolution: bool = False,
    ) -> None:
        # Warm up on the exact persistent thread and exact reachable (res_idx, model_idx) pairs!
        # When adaptive_resolution=True, live GRACE operates natively at 720p (tier 1, all 11 models)
        # with emergency 540p fallback (tier 2, 6 models) -> 3x faster warmup & zero 1080p/360p stalls.
        d0 = np.zeros((3, height, width), dtype=np.uint8)
        d1 = np.full((3, height, width), 16, dtype=np.uint8)
        res_list = (1, 2, 3) if adaptive_resolution else (0,)
        n_passes = 2 if self.compile_models else 1

        def _do_warm() -> None:
            with torch.no_grad():
                # Prepare tensors for all active resolutions first, then run outer passes across ALL
                # resolutions so every Dynamo specialization is verified hot before live frame 0!
                res_prep: list[tuple[int, int, int, torch.Tensor, torch.Tensor, tuple[int, ...]]] = []
                for res_idx in res_list:
                    w_c, h_c, w_pad, h_pad = _dims_for_res(width, height, res_idx)
                    self._prime_warp_grids([(h_pad, w_pad)])
                    t0 = pad_rgb_u8_to_mod64(d0, self.device, half=True, target_hw=(h_c, w_c))
                    t1 = pad_rgb_u8_to_mod64(d1, self.device, half=True, target_hw=(h_c, w_c))
                    allowed = self.allowed_models(res_idx)
                    if self.compile_models:
                        seen_ids: set[int] = set()
                        warm_indices = tuple(
                            i for i in allowed if not (id(self.models[i]) in seen_ids or seen_ids.add(id(self.models[i])))
                        )
                    else:
                        warm_indices = (allowed[0], allowed[min(2, len(allowed) - 1)], allowed[-1])
                    res_prep.append((res_idx, h_pad, w_pad, t0, t1, warm_indices))
                for _ in range(n_passes):
                    for _res_idx, h_pad, w_pad, t0, t1, warm_indices in res_prep:
                        h_z, w_z = h_pad // 64, w_pad // 64
                        for idx in warm_indices:
                            _, sf, _ = self.ladder[idx]
                            if role in ("tx", "both"):
                                mv_i8, _z_i8, act_pos, res_act_i8, _sidx, _rec = self.encode_p_compact(idx, t1, t0)
                                _ = self.decode_p_compact(idx, t0, mv_i8, act_pos, res_act_i8)
                            else:
                                h_mv, w_mv = round(h_pad * sf) // 16, round(w_pad * sf) // 16
                                mv_i8 = np.zeros((h_mv, w_mv, MV_CHANNELS), dtype=np.int8)
                                z_i8 = np.zeros((h_z, w_z, Z_CHANNELS), dtype=np.int8)
                                act_pos, _sidx = self.sigma_active_from_z(idx, z_i8, h_z, w_z)
                                res_act_i8 = np.zeros(len(act_pos), dtype=np.int8)
                                _ = self.decode_p_compact(idx, t0, mv_i8, act_pos, res_act_i8)
            torch.cuda.synchronize(self.device)

        if role in ("tx", "both"):
            if self.enc_pool is None:
                self.enc_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            self.enc_pool.submit(_do_warm).result()
        else:
            if self.dec_pool is None:
                self.dec_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            self.dec_pool.submit(_do_warm).result()

    def _motion_comp(self, m: Any, ref_c: torch.Tensor, quant_mv_up: torch.Tensor) -> torch.Tensor:
        if self.use_warpnet:
            pred, _ = m.motioncompensation(ref_c, quant_mv_up)
            return pred
        return self._flow_warp(ref_c, quant_mv_up)

    def encode_p_compact(
        self, model_idx: int, cur_pad: torch.Tensor, ref_pad: torch.Tensor
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, torch.Tensor]:
        """Wire-exact GPU GRACE P-frame encode returning compact int8/uint8 CPU arrays + overlapped recon."""
        m = self.models[model_idx]
        qp = self.qps[model_idx]
        with torch.no_grad():
            sf = m.scale_factor
            cur_c = cur_pad.contiguous()
            ref_c = ref_pad.contiguous()
            estmv = m.opticFlow(cur_c, ref_c)
            if sf != 1:
                estmv = F.interpolate(estmv, scale_factor=sf, mode="bicubic")
            # Wire-exact [-127, 127] clamping BEFORE mvDecoder so TX & RX prediction match identically
            quant_mv = torch.round(m.mvEncoder(estmv)).clamp_(-127.0, 127.0).contiguous()
            quant_mv_up = m.mvDecoder(quant_mv)
            if sf != 1:
                quant_mv_up = F.interpolate(quant_mv_up, scale_factor=1.0 / sf, mode="bicubic")
            prediction = self._motion_comp(m, ref_c, quant_mv_up)
            raw_res = m.resEncoder(cur_c - prediction)
            res = torch.round(raw_res if qp == 1.0 else raw_res / qp).contiguous()
            z_clamped = torch.round(m.respriorEncoder(res.float())).clamp_(-127.0, 127.0).contiguous()
            with torch.backends.cudnn.flags(deterministic=True, benchmark=False, allow_tf32=False):
                sigma = m.respriorDecoder(z_clamped).clamp_(1e-5, 1e5).contiguous()
            # Wire-exact zero-masking & [-127, 127] clamping so TX recon matches RX decode identically!
            res_wire = torch.where(sigma >= RES_SKIP_SIGMA, res.clamp(-127.0, 127.0), torch.zeros_like(res)).contiguous()
            active_idx, active_pos, res_act_sidx = self._extract_active_sidx_gpu(sigma)
            # Tiny int8 D2H copies BEFORE launching resDecoder so GPU resDecoder overlaps CPU rANS!
            z_i8_nhwc = z_clamped.to(torch.int8).permute(0, 2, 3, 1).contiguous().view(-1).cpu().numpy()
            mv_i8_hwc = quant_mv.to(torch.int8)[0].permute(1, 2, 0).contiguous().cpu().numpy()
            if active_idx.numel() > 0:
                res_act_i8 = res_wire.reshape(-1).index_select(0, active_idx).to(torch.int8).cpu().numpy()
            else:
                res_act_i8 = np.empty(0, dtype=np.int8)
            res_dec_in = res_wire if qp == 1.0 else (res_wire * qp)
            recon = (prediction + m.resDecoder(res_dec_in)).clamp_(0.0, 1.0)
        return mv_i8_hwc, z_i8_nhwc, active_pos, res_act_i8, res_act_sidx, recon.detach().half().contiguous()

    def encode_p(
        self, model_idx: int, cur_pad: torch.Tensor, ref_pad: torch.Tensor
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, torch.Tensor]:
        """Backward-compatible full-tensor GRACE P-frame encode with wire-exact masked reconstruction."""
        m = self.models[model_idx]
        qp = self.qps[model_idx]
        with torch.no_grad():
            sf = m.scale_factor
            cur_c = cur_pad.contiguous()
            ref_c = ref_pad.contiguous()
            estmv = m.opticFlow(cur_c, ref_c)
            if sf != 1:
                estmv = F.interpolate(estmv, scale_factor=sf, mode="bicubic")
            quant_mv = torch.round(m.mvEncoder(estmv)).clamp_(-127.0, 127.0).contiguous()
            quant_mv_up = m.mvDecoder(quant_mv)
            if sf != 1:
                quant_mv_up = F.interpolate(quant_mv_up, scale_factor=1.0 / sf, mode="bicubic")
            prediction = self._motion_comp(m, ref_c, quant_mv_up)
            raw_res = m.resEncoder(cur_c - prediction)
            res = torch.round(raw_res if qp == 1.0 else raw_res / qp).contiguous()
            z_clamped = torch.round(m.respriorEncoder(res.float())).clamp_(-127.0, 127.0).contiguous()
            with torch.backends.cudnn.flags(deterministic=True, benchmark=False, allow_tf32=False):
                sigma = m.respriorDecoder(z_clamped).clamp_(1e-5, 1e5).contiguous()
            res_wire = torch.where(sigma >= RES_SKIP_SIGMA, res.clamp(-127.0, 127.0), torch.zeros_like(res)).contiguous()
            mv_np = quant_mv.detach().float().cpu().numpy()
            z_np = z_clamped.detach().cpu().numpy()
            res_np = res_wire.detach().float().cpu().numpy()
            sig_np = sigma.detach().cpu().numpy()
            res_dec_in = res_wire if qp == 1.0 else (res_wire * qp)
            recon = (prediction + m.resDecoder(res_dec_in)).clamp_(0.0, 1.0)
        return mv_np, z_np, res_np, sig_np, recon.detach().half().contiguous()

    def decode_p_compact(
        self,
        model_idx: int,
        ref_pad: torch.Tensor,
        mv_i8_hwc: np.ndarray,
        active_pos: np.ndarray,
        res_act_i8: np.ndarray,
    ) -> torch.Tensor:
        """Fast GPU GRACE P-frame decode directly from compact int8 arrays."""
        m = self.models[model_idx]
        qp = self.qps[model_idx]
        h_pad, w_pad = ref_pad.shape[2], ref_pad.shape[3]
        with torch.no_grad():
            sf = m.scale_factor
            mv_t = (
                torch.from_numpy(np.ascontiguousarray(mv_i8_hwc))
                .to(device=self.device)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(dtype=torch.float16)
                .contiguous()
            )
            res_t = torch.zeros((1, 96, h_pad // 16, w_pad // 16), device=self.device, dtype=torch.float16)
            if len(active_pos) > 0:
                idx_t = torch.from_numpy(np.ascontiguousarray(active_pos)).to(device=self.device, dtype=torch.int64)
                val_t = torch.from_numpy(np.ascontiguousarray(res_act_i8)).to(device=self.device, dtype=torch.float16)
                res_t.view(-1).index_copy_(0, idx_t, val_t)
            quant_mv_up = m.mvDecoder(mv_t)
            if sf != 1:
                quant_mv_up = F.interpolate(quant_mv_up, scale_factor=1.0 / sf, mode="bicubic")
            prediction = self._motion_comp(m, ref_pad.contiguous(), quant_mv_up)
            res_dec_in = res_t if qp == 1.0 else (res_t * qp)
            out = (prediction + m.resDecoder(res_dec_in)).clamp_(0.0, 1.0)
        return out.detach().half().contiguous()

    def decode_p(
        self,
        model_idx: int,
        ref_pad: torch.Tensor,
        mv_np: np.ndarray,
        res_np: np.ndarray,
    ) -> torch.Tensor:
        m = self.models[model_idx]
        qp = self.qps[model_idx]
        mv_t = torch.from_numpy(np.ascontiguousarray(mv_np)).to(device=self.device, dtype=torch.float16).contiguous()
        res_t = torch.from_numpy(np.ascontiguousarray(res_np)).to(device=self.device, dtype=torch.float16).contiguous()
        with torch.no_grad():
            sf = m.scale_factor
            quant_mv_up = m.mvDecoder(mv_t)
            if sf != 1:
                quant_mv_up = F.interpolate(quant_mv_up, scale_factor=1.0 / sf, mode="bicubic")
            prediction = self._motion_comp(m, ref_pad.contiguous(), quant_mv_up)
            res_dec_in = res_t if qp == 1.0 else (res_t * qp)
            out = (prediction + m.resDecoder(res_dec_in)).clamp_(0.0, 1.0)
        return out.detach().half().contiguous()

    def sigma_active_from_z(
        self, model_idx: int, z_hwc_i8: np.ndarray, h_z: int, w_z: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run deterministic FP32 respriorDecoder(z) and extract bit-exact (active_pos_i32, res_act_sidx_u8)."""
        m = self.models[model_idx]
        with torch.no_grad():
            z_t = (
                torch.from_numpy(np.ascontiguousarray(z_hwc_i8))
                .to(device=self.device)
                .view(1, h_z, w_z, Z_CHANNELS)
                .permute(0, 3, 1, 2)
                .contiguous()
                .to(dtype=torch.float32)
            )
            with torch.backends.cudnn.flags(deterministic=True, benchmark=False, allow_tf32=False):
                sigma = m.respriorDecoder(z_t).clamp_(1e-5, 1e5).contiguous()
            _, active_pos, res_act_sidx = self._extract_active_sidx_gpu(sigma)
        return active_pos, res_act_sidx

    def sigma_from_z(self, model_idx: int, z_np: np.ndarray) -> np.ndarray:
        m = self.models[model_idx]
        z_t = torch.from_numpy(np.ascontiguousarray(z_np, dtype=np.float32)).to(device=self.device, dtype=torch.float32)
        with torch.no_grad():
            with torch.backends.cudnn.flags(deterministic=True, benchmark=False, allow_tf32=False):
                sigma = m.respriorDecoder(z_t.contiguous()).clamp_(1e-5, 1e5)
        return sigma.detach().cpu().numpy()


@dataclass
class _GraceHistEntry:
    fid: int
    model_idx: int
    res_idx: int
    mv_hwc_i8: np.ndarray
    active_pos: np.ndarray
    res_act_i8: np.ndarray
    k_mv: int
    k_res: int
    ref_before: torch.Tensor
    ref_res_before: int
    mv_mask: int
    res_mask: int
    z_ok: bool
    dropped: bool = False


def _nominal_grace_mbps(model_idx: int, res_idx: int = 0) -> float:
    """Exact measured 1x payload bitrate (Mbps) for (model_idx, res_idx)."""
    r = max(0, min(len(GRACE_RES_TIERS) - 1, int(res_idx)))
    if r == 1:
        return GRACE_720P_MBPS[model_idx]
    if r == 2:
        return GRACE_720P_MBPS[model_idx] * 0.54
    if r == 3:
        return GRACE_720P_MBPS[model_idx] * 0.27
    return GRACE_LADDER[model_idx][2]


def _select_grace_model(
    target_bps: float,
    content_scale: float,
    *,
    instant_frame_bytes: float | None = None,
    fps: float = 30.0,
    res_idx: int = 0,
    allowed_models: tuple[int, ...] | None = None,
    nominal_mbps_fn: Any = None,
) -> int:
    """Pick the highest official GRACE model_id fitting both sustained rate and per-frame deadline budget."""
    target_mbps = target_bps / 1e6
    candidates = allowed_models if allowed_models is not None else GRACE_MODELS_BY_RES[res_idx]
    mbps_fn = nominal_mbps_fn if nominal_mbps_fn is not None else _nominal_grace_mbps
    best = candidates[0]
    for idx in candidates:
        pred_mbps = mbps_fn(idx, res_idx) * content_scale
        if pred_mbps > 0.98 * target_mbps:
            continue
        if instant_frame_bytes is not None:
            pred_bytes = pred_mbps * 1e6 / 8.0 / max(1.0, fps)
            if pred_bytes > instant_frame_bytes:
                continue
        best = idx
    return best


def _choose_initial_res_idx(initial_mbps: float, adaptive_resolution: bool) -> int:
    if not adaptive_resolution:
        return 0
    # 720p (res_idx=1) is NSDI'24 GRACE's native real-time operating resolution and strictly dominates
    # 540p/360p at all bitrates >= 0.27 Mbps while sustaining 30 fps across all 11 checkpoints.
    if initial_mbps < 0.24:
        return 2  # 540p emergency ultra-low-bw fallback
    return 1  # 720p


def _update_resolution_tier(
    cur_res_idx: int,
    eff_bw_mbps: float,
    min_720p_mbps: float,
    min_compute_res_idx: int,
    now: float,
    last_switch_t: float,
    *,
    queued_bytes: int,
    overusing: bool,
    adaptive_resolution: bool,
    raw_loss: float = 0.0,
) -> int:
    """Content-aware overflow-only spatial controller: native 720p; drop to 540p/360p ONLY when m=64 overflows."""
    if not adaptive_resolution:
        return 0
    del min_compute_res_idx, raw_loss
    dt = now - last_switch_t
    m720 = max(0.28, min(1.30, float(min_720p_mbps)))
    m540 = max(0.16, m720 * 0.54)
    if cur_res_idx == 1:
        if dt >= 0.35 and eff_bw_mbps < 0.92 * m720 and (overusing or queued_bytes > 4_096):
            return 2
    elif cur_res_idx == 2:
        if dt >= 0.40 and eff_bw_mbps < 0.88 * m540 and (overusing or queued_bytes > 5_120):
            return 3
        if dt >= 0.45 and eff_bw_mbps >= 1.15 * m720 and not overusing and queued_bytes < 8_192:
            return 1
    elif cur_res_idx == 3:
        if dt >= 0.45 and eff_bw_mbps >= 1.15 * m540 and not overusing and queued_bytes < 8_192:
            return 2
    else:
        return 1
    return cur_res_idx


def _build_spaced_z_schedule(
    z_chunks: list[bytes],
    z_copies: int,
    mv_slices: list[bytes],
    res_slices: list[bytes],
) -> list[tuple[int, int, int, bytes]]:
    """Interleave replicated hyperprior z copies evenly across head/middle/tail of frame packets."""
    body: list[tuple[int, int, int, bytes]] = []
    k_mv = len(mv_slices)
    k_res = len(res_slices)
    for s_i, sl in enumerate(mv_slices):
        body.append((_GKIND_MV, s_i, k_mv, sl))
    for s_i, sl in enumerate(res_slices):
        body.append((_GKIND_RES, s_i, k_res, sl))
    n_zc = len(z_chunks)
    z_group = [(_GKIND_Z, zi, n_zc, zc) for zi, zc in enumerate(z_chunks)]
    copies = max(1, int(z_copies))
    if copies == 1 or not body:
        return z_group * copies + body
    # Insert copies evenly at indices [0, ..., len(body)] so burst fades cannot wipe all replicas
    insert_at: dict[int, int] = {}
    for c in range(copies):
        pos = int(round(len(body) * c / float(copies - 1)))
        insert_at[pos] = insert_at.get(pos, 0) + 1
    out: list[tuple[int, int, int, bytes]] = []
    for idx_b in range(len(body) + 1):
        cnt = insert_at.get(idx_b, 0)
        for _ in range(cnt):
            out.extend(z_group)
        if idx_b < len(body):
            out.append(body[idx_b])
    return out


def run_grace_udp_sender(
    sock: socket.socket,
    bank: GraceModelBank,
    video: PreparedVideo,
    *,
    delay_ms: int,
    initial_mbps: float,
    output_dir: Path,
    timeout: float = 180.0,
    gop_frames: int = 1500,
    adaptive_resolution: bool | None = None,
) -> dict[str, Any]:
    """Run live GRACE WebRTC/UDP sender over an already-connected UDP socket inside netns."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if adaptive_resolution is None:
        adaptive_resolution = os.environ.get("SUMI_GRACE_ADAPTIVE_RES", "1") == "1"
    fps = round(float(video.fps))
    n = len(video.pts_us)
    capture_times = [(pts - video.pts_us[0]) / 1e6 for pts in video.pts_us]
    deadlines = [t + delay_ms / 1000.0 for t in capture_times]

    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2 * 1024 * 1024)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 2 * 1024 * 1024)
    sock.setblocking(False)

    # Transport telemetry + MAE/WebRTC GoogCC rate control & probing stack
    cc = UdpCongestionControl(initial_mbps, rtt_ms=35.0, loss_backoff_thresh=0.10)
    sched = UdpSendScheduler(unit_ordered_opt=True)
    init_bps = max(180_000.0, float(initial_mbps) * 1e6)
    mae_aimd = MaeAimdRateController(init_bps, min_bps=150_000.0, max_bps=22_000_000.0)
    mae_alr = MaeAlrDetector()
    mae_alr.set_estimated_bitrate(mae_aimd.target_bps)
    mae_probe_ctrl = MaeProbeController(
        init_bps,
        min_bps=150_000.0,
        max_bps=max(12_000_000.0, 1.5 * init_bps),
    )
    mae_prober = MaeBitrateProber()

    # Pre-warm libx264 worker thread pool BEFORE handshake at initial coding resolution
    cur_res_idx = _choose_initial_res_idx(initial_mbps, adaptive_resolution)
    init_w, init_h, _, _ = _dims_for_res(video.width, video.height, cur_res_idx)
    _encode_clean_x264_idr(
        np.zeros((3, video.height, video.width), dtype=np.uint8),
        init_w,
        init_h,
        fps,
        int(init_bps),
        bank.device,
    )

    # Handshake
    hello_deadline = time.monotonic() + min(15.0, timeout)
    t0: float | None = None
    last_hello = 0.0
    while t0 is None:
        now_wall = time.monotonic()
        if now_wall > hello_deadline:
            raise TimeoutError("GRACE sender timed out waiting for PKT_HELLO_ACK")
        if now_wall - last_hello >= 0.05:
            hpkt = UdpPacket(PKT_HELLO, TIER_BASE, 0, 0, 0, 1, 0, encode_ts_us(now_wall), b"GRAC").pack()
            try:
                sock.send(hpkt)
            except OSError:
                pass
            last_hello = now_wall
        ready, _, _ = select.select([sock], [], [], 0.02)
        if ready:
            try:
                raw = sock.recv(65535)
            except OSError:
                continue
            pkt = UdpPacket.unpack(raw)
            if pkt.kind == PKT_HELLO_ACK:
                t0 = time.monotonic()
                rtt_init = decode_rtt_ms(t0, pkt.ts_us)
                if rtt_init is not None and 0.2 <= rtt_init <= 500.0:
                    cc.srtt_ms = rtt_init
                    cc.min_rtt_ms = rtt_init

    assert t0 is not None
    write_json(output_dir / "media_clock.json", {"mono_start": t0})

    idx = 0
    fwd_bytes = 0
    skipped_frames = 0
    eos_enqueued = False
    last_pto_t = 0.0
    last_ts_t = -1.0
    content_scale = 1.0
    min_720p_mbps_ema = GRACE_720P_MBPS[0]
    _init_enc_ms_by_res = (16.5, 11.0, 7.0, 5.0) if bank.variant == "lite" else (24.0, 12.0, 7.5, 5.0)
    enc_ms_ema = _init_enc_ms_by_res[cur_res_idx]
    enc_ms_window: deque[float] = deque(maxlen=8)
    frames_at_cur_res = 0
    min_compute_res_idx = 0
    last_res_switch_t = -10.0
    res_switches = 0
    res_counts: dict[str, int] = {}
    eff_bw_mbps = float(initial_mbps)

    ref_pad: torch.Tensor | None = None
    ref_res_idx = cur_res_idx
    history: deque[_GraceHistEntry] = deque(maxlen=48)
    dirty_from_fid: int | None = None
    dirty_mv_or_drop = False
    dirty_urgent = False
    need_recovery_intra = False
    last_resync_replay_t = -10.0
    fast_resync_count = 0
    last_intra_fid = -999
    prev_encoded_fid = -999
    prev_model_idx = 0
    model_counts: dict[str, int] = {}
    k_mv_list: list[int] = []
    k_res_list: list[int] = []
    unit_timings: dict[int, dict[str, Any]] = {}
    unit_deadlines: dict[int, float] = {}
    timeseries: list[dict[str, Any]] = []

    mae_next_send_at = 0.0
    mae_bw_state = BW_NORMAL
    mae_aggressive_state = 1.0
    mae_last_overuse_at = -10.0
    mae_saw_overuse = False
    mae_probe_applied = 0
    obs_fb_loss = 0.0
    target_bps = int(init_bps)
    max_end = min(timeout, deadlines[-1] + 2.5)

    def _ingest_resync_batch(batch: list[tuple[int, int, int, int]]) -> None:
        """Apply arrived G loss bitmasks to history (called only while enc_pool is idle)."""
        nonlocal dirty_from_fid, dirty_mv_or_drop, dirty_urgent, need_recovery_intra
        if not batch or not history:
            return
        oldest_fid = history[0].fid
        hist_by_fid = {h.fid: h for h in history}
        for fid_lost, z_flag, mv_mask, res_mask in batch:
            if z_flag == 3:
                # Range-drop feedback after long outage: every frame strictly in (fid_lost, mv_mask) was skipped by RX
                fid_end = int(mv_mask)
                if fid_lost + 1 < oldest_fid and fid_end > oldest_fid:
                    need_recovery_intra = True
                for entry in history:
                    if fid_lost < entry.fid < fid_end and not entry.dropped:
                        entry.dropped = True
                        entry.z_ok = False
                        entry.mv_mask = 0
                        entry.res_mask = 0
                        if dirty_from_fid is None or entry.fid < dirty_from_fid:
                            dirty_from_fid = entry.fid
                        dirty_urgent = True
                        dirty_mv_or_drop = True
                continue
            if fid_lost < oldest_fid and fid_lost > last_intra_fid:
                # Lost frame already evicted during prolonged blackout -> request clean recovery I-frame
                need_recovery_intra = True
                continue
            entry = hist_by_fid.get(fid_lost)
            if entry is None:
                continue
            new_dropped = z_flag == 2
            new_z_ok = z_flag == 1
            if (
                entry.dropped == new_dropped
                and entry.z_ok == new_z_ok
                and entry.mv_mask == mv_mask
                and entry.res_mask == res_mask
            ):
                continue
            entry.dropped = new_dropped
            entry.z_ok = new_z_ok
            entry.mv_mask = mv_mask
            entry.res_mask = res_mask
            full_mv = (1 << entry.k_mv) - 1 if entry.k_mv > 0 else 0
            mv_lost = (mv_mask & full_mv) != full_mv
            res_recv = (res_mask & ((1 << entry.k_res) - 1)).bit_count() if entry.k_res > 0 else 0
            heavy_res_loss = entry.k_res > 0 and res_recv < int(0.80 * entry.k_res)
            if z_flag != 1:
                if dirty_from_fid is None or fid_lost < dirty_from_fid:
                    dirty_from_fid = fid_lost
                dirty_urgent = True
                dirty_mv_or_drop = True
            elif mv_lost:
                if dirty_from_fid is None or fid_lost < dirty_from_fid:
                    dirty_from_fid = fid_lost
                dirty_mv_or_drop = True
            elif heavy_res_loss:
                if dirty_from_fid is None or fid_lost < dirty_from_fid:
                    dirty_from_fid = fid_lost

    def _pick_resync_replay_pos(now_chk: float, rtt_s_chk: float) -> int | None:
        """Return bounded history start index for Fast Resync GPU replay (never stalls GPU > 80 ms)."""
        nonlocal dirty_from_fid, dirty_mv_or_drop, dirty_urgent, need_recovery_intra
        if dirty_from_fid is None or not history:
            return None
        if dirty_from_fid < history[0].fid:
            if dirty_urgent:
                need_recovery_intra = True
            dirty_from_fid = None
            dirty_mv_or_drop = False
            dirty_urgent = False
            return None
        pos: int | None = None
        for i, h in enumerate(history):
            if h.fid >= dirty_from_fid:
                pos = i
                break
        if pos is None:
            dirty_from_fid = None
            dirty_mv_or_drop = False
            dirty_urgent = False
            return None
        depth = len(history) - pos
        max_replay_depth = 12 if bank.variant == "lite" else 8
        if depth > max_replay_depth:
            # Replaying deeper frames stalls TX GPU and causes multi-frame skip cascades.
            # For urgent z_lost/drop divergence, trigger a fast clean recovery I-frame instead!
            if dirty_urgent:
                need_recovery_intra = True
            dirty_from_fid = None
            dirty_mv_or_drop = False
            dirty_urgent = False
            return None
        if dirty_urgent:
            min_gap = 0.140 if bank.variant == "lite" else 0.200
        elif dirty_mv_or_drop:
            min_gap = max(0.200 if bank.variant == "lite" else 0.280, 2.2 * rtt_s_chk)
        else:
            min_gap = max(0.300 if bank.variant == "lite" else 0.380, 3.0 * rtt_s_chk)
        if (now_chk - last_resync_replay_t) < min_gap:
            return None
        return pos

    def _run_resync_gpu(pos: int, now_job: float) -> None:
        """Execute bounded GRACE Fast Resync neural replay on background GPU thread."""
        nonlocal ref_pad, ref_res_idx, fast_resync_count, dirty_from_fid
        nonlocal dirty_mv_or_drop, dirty_urgent, last_resync_replay_t
        cur_ref = history[pos].ref_before
        cur_ref_res = history[pos].ref_res_before
        for j in range(pos, len(history)):
            hj = history[j]
            hj.ref_before = cur_ref
            hj.ref_res_before = cur_ref_res
            if hj.dropped:
                continue
            if cur_ref_res != hj.res_idx:
                old_w, old_h, _, _ = _dims_for_res(video.width, video.height, cur_ref_res)
                new_w, new_h, _, _ = _dims_for_res(video.width, video.height, hj.res_idx)
                cur_ref = _resample_ref_pad(cur_ref, old_h, old_w, new_h, new_w)
                cur_ref_res = hj.res_idx
            mv_m = GraceEntropyBank.mask_mv_hwc_i8(hj.fid, hj.mv_hwc_i8, hj.k_mv, hj.mv_mask)
            if hj.z_ok and hj.k_res > 0 and len(hj.active_pos) > 0:
                res_m = GraceEntropyBank.mask_res_act_i8(hj.fid, hj.res_act_i8, hj.k_res, hj.res_mask)
                act_m = hj.active_pos
            else:
                res_m = np.empty(0, dtype=np.int8)
                act_m = np.empty(0, dtype=np.int32)
            cur_ref = bank.decode_p_compact(hj.model_idx, cur_ref, mv_m, act_m, res_m)
        ref_pad = cur_ref
        ref_res_idx = cur_ref_res
        dirty_from_fid = None
        dirty_mv_or_drop = False
        dirty_urgent = False
        last_resync_replay_t = now_job
        fast_resync_count += 1

    pending_resyncs: list[tuple[int, int, int, int]] = []
    resync_fut: concurrent.futures.Future[None] | None = None
    enc_fut: concurrent.futures.Future[dict[str, Any]] | None = None

    def _encode_p_job(
        fid_j: int,
        model_idx_j: int,
        res_idx_j: int,
        min_mv_k: int,
        min_res_k: int,
    ) -> dict[str, Any]:
        nonlocal ref_pad, ref_res_idx
        assert ref_pad is not None
        ref_before = ref_pad
        ref_res_before = ref_res_idx
        w_c, h_c, _, _ = _dims_for_res(video.width, video.height, res_idx_j)
        t_e0 = time.monotonic() - t0
        if ref_res_idx != res_idx_j:
            old_w, old_h, _, _ = _dims_for_res(video.width, video.height, ref_res_idx)
            ref_pad = _resample_ref_pad(ref_pad, old_h, old_w, h_c, w_c)
            ref_res_idx = res_idx_j
        cur_pad = pad_rgb_u8_to_mod64(video.frames[fid_j], bank.device, half=True, target_hw=(h_c, w_c))
        mv_hwc_i8, z_nhwc_i8, active_pos, res_act_i8, res_act_sidx, recon_pad = bank.encode_p_compact(
            model_idx_j, cur_pad, ref_pad
        )
        ebank = bank.banks[model_idx_j]
        z_bytes, mv_slices, res_slices = ebank.encode_frame_packets_compact(
            fid_j,
            mv_hwc_i8,
            z_nhwc_i8,
            res_act_i8,
            res_act_sidx,
            min_mv_slices=min_mv_k,
            min_res_slices=min_res_k,
        )
        t_e1 = time.monotonic() - t0
        ref_pad = recon_pad
        ref_res_idx = res_idx_j
        k_mv = len(mv_slices)
        k_res = len(res_slices)
        history.append(
            _GraceHistEntry(
                fid=fid_j,
                model_idx=model_idx_j,
                res_idx=res_idx_j,
                mv_hwc_i8=mv_hwc_i8,
                active_pos=active_pos,
                res_act_i8=res_act_i8,
                k_mv=k_mv,
                k_res=k_res,
                ref_before=ref_before,
                ref_res_before=ref_res_before,
                mv_mask=(1 << k_mv) - 1,
                res_mask=(1 << k_res) - 1,
                z_ok=True,
                dropped=False,
            )
        )
        return {
            "fid": fid_j,
            "model_idx": model_idx_j,
            "res_idx": res_idx_j,
            "t_e0": t_e0,
            "t_e1": t_e1,
            "z_bytes": z_bytes,
            "mv_slices": mv_slices,
            "res_slices": res_slices,
        }

    if bank.enc_pool is None:
        bank.enc_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    enc_pool = bank.enc_pool

    while not (
        eos_enqueued
        and enc_fut is None
        and resync_fut is None
        and sched.queued_bytes() == 0
        and sched.inflight_bytes() == 0
    ):
        now = time.monotonic() - t0
        if now > max_end:
            break

        # 1. Read UDP feedback + MAE GoogCC signals + GRACE Fast Resync bitmasks
        for _ in range(32):
            try:
                raw = sock.recv(65535)
            except BlockingIOError:
                break
            except OSError:
                break
            pkt = UdpPacket.unpack(raw)
            if pkt.kind != PKT_FEEDBACK:
                continue
            fb = FeedbackPayload.unpack(pkt.payload)
            cc.on_feedback(fb, now, inflight_bytes=sched.inflight_bytes(), queued_bytes=sched.queued_bytes())
            sched.on_feedback(fb, now, cc.srtt_ms)
            fb_loss = fb.loss_permille / 1000.0
            obs_fb_loss = 0.70 * obs_fb_loss + 0.30 * fb_loss
            for rf in fb.reverse_frames:
                if len(rf) == _GRACE_FB.size and rf.startswith(b"G"):
                    _, fid_fb, _packed_mr, z_flag_u8, mv_lo, mv_hi, res_lo, res_hi = _GRACE_FB.unpack(rf)
                    pending_resyncs.append((
                        int(fid_fb),
                        int(z_flag_u8),
                        _unpack_mask_128(mv_lo, mv_hi),
                        _unpack_mask_128(res_lo, res_hi),
                    ))
                elif len(rf) == MAE_PROBE_FB_HDR.size and rf.startswith(b"Q"):
                    _, cid, n_pkts, _pflags, n_bytes, raw_probe_bps = MAE_PROBE_FB_HDR.unpack(rf)
                    valid_bps = mae_prober.validate_feedback(cid, n_pkts, n_bytes, raw_probe_bps, now)
                    if valid_bps is not None and mae_bw_state != BW_OVERUSING:
                        if valid_bps <= mae_aimd.target_bps:
                            mae_probe_ctrl.set_estimated_bitrate(
                                valid_bps, now, is_probe_result=True, allow_chain=False
                            )
                            mae_probe_ctrl.estimated_bitrate = mae_aimd.target_bps
                            continue
                        new_t = mae_aimd.set_estimate(valid_bps, now)
                        mae_probe_applied += 1
                        mae_alr.set_estimated_bitrate(new_t)
                        jitter_guard = cc._jitter_guard_ms()
                        q_ms = max(0.0, cc.srtt_ms - (cc.min_rtt_ms + 1.8 * jitter_guard))
                        delay_inc = mae_aggressive_state > 1.25 or q_ms >= 8.0
                        congestive_loss = (fb_loss >= 0.10 and q_ms >= 10.0) or (now - mae_aimd.last_loss_cut_t) < 0.60
                        for c in mae_probe_ctrl.set_estimated_bitrate(
                            new_t,
                            now,
                            is_probe_result=True,
                            delay_increased=delay_inc,
                            loss_limited=congestive_loss,
                            allow_chain=(q_ms < 8.0),
                        ):
                            mae_prober.create_cluster(c)
                elif len(rf) == MAE_FB_HDR.size and rf.startswith(b"M"):
                    _, bw_st, agg_st, short_bps = MAE_FB_HDR.unpack(rf)
                    prev_bw = mae_bw_state
                    mae_aggressive_state = float(agg_st)
                    rtt_s = max(0.010, min(0.150, cc.srtt_ms / 1000.0))
                    acked_v = short_bps if short_bps > 0.0 else None
                    jitter_guard = cc._jitter_guard_ms()
                    q_ms = max(0.0, cc.srtt_ms - (cc.min_rtt_ms + 1.8 * jitter_guard))
                    raw_loss_m = max(cc.loss_ewma, fb_loss)
                    # Guard against Frame-0 startup ramp, self-induced periodic I-frame transient burst,
                    # and encode/pacing jitter false BW_OVERUSING when the bottleneck queue is empty.
                    eff_bw_st = int(bw_st)
                    recent_intra = (idx - last_intra_fid) <= 8
                    if now < 0.30 or (
                        recent_intra
                        and eff_bw_st == BW_OVERUSING
                        and q_ms < 32.0
                        and sched.queued_bytes() < 20_480
                    ):
                        eff_bw_st = BW_NORMAL
                    elif (
                        eff_bw_st == BW_OVERUSING
                        and q_ms < 7.0
                        and mae_aggressive_state < 2.2
                        and sched.queued_bytes() < 8_192
                    ):
                        eff_bw_st = BW_NORMAL if q_ms < 5.0 else BW_UNDERUSING
                    elif (
                        eff_bw_st == BW_OVERUSING
                        and q_ms < 10.0
                        and mae_aggressive_state < 2.5
                        and sched.queued_bytes() < 8_192
                        and (raw_loss_m >= 0.02 or cc.rttvar_ms >= 3.0)
                    ):
                        eff_bw_st = BW_NORMAL if raw_loss_m >= 0.04 and q_ms < 8.0 else BW_UNDERUSING
                    mae_bw_state = eff_bw_st
                    if eff_bw_st == BW_OVERUSING or (now >= 0.25 and mae_aggressive_state > 1.8 and q_ms >= 5.0):
                        mae_last_overuse_at = now
                        mae_saw_overuse = True
                    # Clear stale link_cap_kbps after 0.8 s of clean, uncongested delivery so AIMD
                    # escapes slow additive crawl when available capacity rebounds.
                    if (
                        mae_aimd.link_cap_kbps is not None
                        and eff_bw_st == BW_NORMAL
                        and q_ms < 4.0
                        and sched.queued_bytes() < 4_096
                        and (now - mae_last_overuse_at) >= 0.80
                    ):
                        mae_aimd.link_cap_kbps = None
                    # Separate random wireless loss (<= 12%, empty queue -> non-congestive, do not collapse)
                    # from genuine bottleneck queue-overflow loss (> 12% with queuing -> back off cleanly!).
                    is_congested = (
                        (eff_bw_st == BW_OVERUSING)
                        or (mae_aggressive_state > 1.5 and q_ms >= 6.0)
                        or (q_ms >= 10.0)
                    )
                    congestive_overflow = raw_loss_m > 0.12 and (is_congested or q_ms >= 5.0)
                    eff_loss_for_aimd = raw_loss_m if congestive_overflow else 0.0
                    acked_eff = acked_v
                    if (
                        acked_eff is not None
                        and (not is_congested)
                        and q_ms < 6.5
                        and sched.queued_bytes() < 8_192
                        and 0.005 <= raw_loss_m <= 0.12
                    ):
                        acked_eff = acked_eff / (1.0 - raw_loss_m)
                    # Break app-limited AIMD stagnation on clean uncongested links (matching Sumi/MAE recovery)
                    deliv_bps = cc.delivery_bps * 8.0
                    clean_uncongested = (
                        eff_bw_st == BW_NORMAL
                        and mae_aggressive_state <= 1.25
                        and q_ms < 3.5
                        and not congestive_overflow
                        and sched.queued_bytes() == 0
                        and (now - mae_last_overuse_at) >= max(0.35, 4.0 * rtt_s)
                    )
                    if clean_uncongested and deliv_bps > 0.0:
                        loss_comp = (1.0 - min(0.10, raw_loss_m)) if 0.005 <= raw_loss_m <= 0.10 else 1.0
                        acked_eff = max(acked_eff or 0.0, 0.90 * deliv_bps / max(0.90, loss_comp))
                    mae_aimd.update(now, eff_bw_st, acked_eff, eff_loss_for_aimd, rtt_s=rtt_s)
                    if clean_uncongested and deliv_bps > 0.0:
                        loss_comp = (1.0 - min(0.10, raw_loss_m)) if 0.005 <= raw_loss_m <= 0.10 else 1.0
                        cap_bps = min(mae_aimd.max_bps, 0.90 * deliv_bps / max(0.90, loss_comp))
                        if cap_bps > mae_aimd.target_bps:
                            mae_aimd.target_bps = min(
                                cap_bps, 0.75 * mae_aimd.target_bps + 0.25 * cap_bps
                            )
                    mae_alr.set_estimated_bitrate(mae_aimd.target_bps)
                    mae_probe_ctrl.set_alr_state(mae_alr.alr_start_s, now)
                    delay_inc = eff_bw_st == BW_OVERUSING or (mae_aggressive_state > 1.5 and q_ms >= 6.0) or q_ms >= 10.0
                    loss_lim = congestive_overflow or (now - mae_aimd.last_loss_cut_t) < 0.60
                    for c in mae_probe_ctrl.set_estimated_bitrate(
                        mae_aimd.target_bps,
                        now,
                        is_probe_result=False,
                        delay_increased=delay_inc,
                        loss_limited=loss_lim,
                    ):
                        mae_prober.create_cluster(c)
                    recovered = (prev_bw == BW_UNDERUSING and eff_bw_st == BW_NORMAL) or (
                        mae_saw_overuse
                        and eff_bw_st == BW_NORMAL
                        and not delay_inc
                        and (now - mae_last_overuse_at) >= max(0.25, 2.0 * rtt_s)
                    )
                    probe_loss_scale = 1.5 if is_congested and cc.loss_ewma >= 0.025 else None
                    if recovered:
                        mae_saw_overuse = False
                        for c in mae_probe_ctrl.request_probe(
                            now,
                            delay_increased=delay_inc,
                            loss_limited=loss_lim,
                            loss_scale=probe_loss_scale,
                        ):
                            mae_prober.create_cluster(c)
                    for c in mae_probe_ctrl.process(
                        now,
                        has_link_cap=(mae_aimd.link_cap_kbps is not None),
                        last_overuse_at=mae_last_overuse_at,
                        delay_increased=delay_inc,
                        loss_limited=loss_lim,
                        loss_scale=probe_loss_scale,
                    ):
                        mae_prober.create_cluster(c)

        now = time.monotonic() - t0
        if now - last_pto_t >= 0.012:
            sched.schedule_timeouts(now, cc.srtt_ms, cc.rttvar_ms)
            # NEVER chop an already-transmitting DVC P-frame in half before deadline (causes RX partial-decode
            # & Fast Resync storms!). Only cancel unsent frames when queue is severely backed up, or truly
            # obsolete frames >120 ms past deadline during severe congestion.
            for u_exp in [u for u, due_u in unit_deadlines.items() if u > 1 and now >= due_u - 0.015]:
                ut_c = unit_timings.get(u_exp)
                unsent = ut_c is not None and ut_c.get("t_first_send") is None
                if unsent and sched.queued_bytes() > 28_672:
                    sched.cancel_unit_optional(u_exp, 0)
                    pending_resyncs.append((u_exp - 1, 2, 0, 0))
                    unit_deadlines.pop(u_exp, None)
                elif now >= unit_deadlines[u_exp] + 0.120 and sched.queued_bytes() > 49_152:
                    sched.cancel_unit_optional(u_exp, 0)
                    if unsent:
                        pending_resyncs.append((u_exp - 1, 2, 0, 0))
                    unit_deadlines.pop(u_exp, None)
                elif now >= unit_deadlines[u_exp] + 0.150:
                    unit_deadlines.pop(u_exp, None)
            last_pto_t = now

        # 1a. Harvest finished decoupled Fast Resync job
        if resync_fut is not None and resync_fut.done():
            resync_fut.result()
            resync_fut = None

        # 1a-bis. Ingest arrived G masks while enc_pool is idle, and launch decoupled GPU replay ONLY when due!
        if enc_fut is None and resync_fut is None and (pending_resyncs or dirty_from_fid is not None):
            if pending_resyncs:
                batch_r = list(pending_resyncs)
                pending_resyncs.clear()
                _ingest_resync_batch(batch_r)
            if ref_pad is not None and history:
                rtt_r = min(0.100, max(0.012, cc.srtt_ms / 1000.0))
                replay_pos = _pick_resync_replay_pos(now, rtt_r)
                if replay_pos is not None:
                    resync_fut = enc_pool.submit(_run_resync_gpu, replay_pos, now)

        # 1b. Harvest finished background GRACE GPU encode without stalling UDP pacing
        if enc_fut is not None and enc_fut.done():
            out_j = enc_fut.result()
            enc_fut = None
            fid_d = int(out_j["fid"])
            uid_d = fid_d + 1
            mid_idx = int(out_j["model_idx"])
            r_idx = int(out_j["res_idx"])
            mid_str, _sf, base_mbps = bank.ladder[mid_idx]
            res_label, _, _, res_factor = GRACE_RES_TIERS[r_idx]
            z_bytes: bytes = out_j["z_bytes"]
            mv_slices: list[bytes] = out_j["mv_slices"]
            res_slices: list[bytes] = out_j["res_slices"]
            k_mv = len(mv_slices)
            k_res = len(res_slices)
            k_mv_list.append(k_mv)
            k_res_list.append(k_res)

            # Causal adaptive hyperprior z replication spaced across head/middle/tail of frame.
            # Keep z_copies compact (1 on clean/0.1% links, 2 under 0.5-8% loss -> 0.09-0.25% z_lost,
            # 3 only >= 8% loss) so small z packets never exhaust packet-limited tc/netem queues!
            raw_loss = max(cc.loss_ewma, obs_fb_loss)
            q_ms_now = max(0.0, cc.srtt_ms - (cc.min_rtt_ms + 1.8 * cc._jitter_guard_ms()))
            low_bw_cong = q_ms_now >= 14.0 or (mae_aimd.target_bps < 450_000.0 and q_ms_now >= 6.0)
            if low_bw_cong:
                z_copies = 2 if raw_loss >= 0.025 else 1
            else:
                z_copies = 3 if raw_loss >= 0.070 else (2 if raw_loss >= 0.005 else 1)
            z_chunks = [z_bytes[i : i + _MAX_SLICE_BYTES] for i in range(0, max(1, len(z_bytes)), _MAX_SLICE_BYTES)]
            counts_aux = ((k_mv & 0xFF) << 8) | (k_res & 0xFF)
            packed_mr = _pack_model_res(mid_idx, r_idx)

            pkt_schedule = _build_spaced_z_schedule(z_chunks, z_copies, mv_slices, res_slices)
            off_cursor = 0
            frame_app_bytes = 0
            for kind_b, sid, tot_s, pay in pkt_schedule:
                pkt_blob = _GRACE_HDR.pack(fid_d, packed_mr, kind_b, sid, tot_s, counts_aux, len(pay)) + pay
                sched.enqueue_data_span(uid_d, off_cursor, pkt_blob, tier=TIER_OPT)
                off_cursor += max(MAX_CHUNK_BYTES, len(pkt_blob))
                frame_app_bytes += len(pkt_blob)
            mae_prober.on_incoming_packet(frame_app_bytes, now)

            fwd_bytes += frame_app_bytes
            this_enc_ms = max(2.0, (float(out_j["t_e1"]) - float(out_j["t_e0"])) * 1000.0)
            enc_ms_ema = 0.72 * enc_ms_ema + 0.28 * this_enc_ms
            enc_ms_window.append(this_enc_ms)
            frames_at_cur_res += 1

            # Update monotonic content_scale on consecutive non-skipped P-frames for all sf>=0.50 rungs
            # (mid_idx >= 1); on the sf=0.25 emergency floor (mid_idx == 0), gently decay content_scale
            # toward 1.0 so a transient spike can NEVER freeze the sender in rung 0/1 after bandwidth rebounds!
            if fid_d == prev_encoded_fid + 1 and prev_encoded_fid != last_intra_fid:
                payload_1x = len(z_bytes) + sum(len(s) for s in mv_slices) + sum(len(s) for s in res_slices)
                actual_mbps = (payload_1x * 8.0 * fps) / 1e6
                if mid_idx == 0:
                    tier_scale = 1.0 if r_idx == 1 else (0.54 if r_idx == 2 else 0.27)
                    est_720p_m0 = max(0.26, min(1.30, actual_mbps / tier_scale))
                    min_720p_mbps_ema = 0.65 * min_720p_mbps_ema + 0.35 * est_720p_m0
                    if bank.variant == "lite" and content_scale > 1.25:
                        content_scale = 0.94 * content_scale + 0.06 * 1.15
                else:
                    nom_mbps = max(0.08, bank.nominal_mbps(mid_idx, r_idx))
                    ratio = max(0.28, min(2.40, actual_mbps / nom_mbps))
                    alpha = 0.22 if ratio > content_scale else 0.18
                    content_scale = (1.0 - alpha) * content_scale + alpha * ratio
                    min_720p_mbps_ema = 0.85 * min_720p_mbps_ema + 0.15 * max(0.28, GRACE_720P_MBPS[0] * content_scale)
            prev_encoded_fid = fid_d

            unit_timings[uid_d] = {
                "frame": fid_d,
                "pts_us": video.pts_us[fid_d],
                "t_capture": round(capture_times[fid_d], 6),
                "t_encode_start": round(float(out_j["t_e0"]), 6),
                "t_encode_end": round(float(out_j["t_e1"]), 6),
                "t_first_send": None,
                "t_last_send": None,
                "bytes": frame_app_bytes,
                "model_id": mid_str,
                "res": res_label,
                "k_mv": k_mv,
                "k_res": k_res,
                "z_bytes": len(z_bytes),
            }

        # 2. Submit at most one captured frame to background GPU encoder when idle
        if enc_fut is None and resync_fut is None and idx < n and now >= capture_times[idx]:
            while idx > 0 and idx + 1 < n and now >= capture_times[idx + 1]:
                skipped_frames += 1
                unit_timings[idx + 1] = {
                    "frame": idx,
                    "pts_us": video.pts_us[idx],
                    "t_capture": round(capture_times[idx], 6),
                    "skipped_tx": True,
                    "bytes": 0,
                }
                idx += 1
            cc.observe_queue_state(now, queued_bytes=sched.queued_bytes(), inflight_bytes=sched.inflight_bytes())
            raw_loss = max(cc.loss_ewma, obs_fb_loss)
            q_ms_now = max(0.0, cc.srtt_ms - (cc.min_rtt_ms + 1.8 * cc._jitter_guard_ms()))
            low_bw_cong = q_ms_now >= 14.0 or (mae_aimd.target_bps < 450_000.0 and q_ms_now >= 6.0)
            if low_bw_cong:
                z_copies_est = 2 if raw_loss >= 0.025 else 1
            else:
                z_copies_est = 3 if raw_loss >= 0.070 else (2 if raw_loss >= 0.005 else 1)
            overhead = 1.03 + 0.025 * max(0, z_copies_est - 1)
            q_free_bytes = max(8_192, int(mae_aimd.target_bps / 8.0 * 0.025))
            drain_penalty_bps = max(0.0, sched.queued_bytes() - q_free_bytes) * 8.0 / 0.18
            target_bps = int(max(120_000.0, min(22_000_000.0, mae_aimd.target_bps / overhead - drain_penalty_bps)))
            eff_bw_mbps = 0.70 * eff_bw_mbps + 0.30 * (mae_aimd.target_bps / overhead / 1e6)
            uid = idx + 1
            unit_deadlines[uid] = deadlines[idx]

            intra_q_cap = max(16_384, int(target_bps / 8.0 * 0.045))
            is_periodic_intra = (
                idx == 0
                or (gop_frames > 0 and idx - last_intra_fid >= gop_frames and sched.queued_bytes() < intra_q_cap)
                or (
                    need_recovery_intra
                    and idx - last_intra_fid >= max(45, int(1.5 * fps))
                    and sched.queued_bytes() < intra_q_cap
                )
            )
            if is_periodic_intra:
                need_recovery_intra = False
                t_e0 = time.monotonic() - t0
                if idx > 0:
                    new_r = _update_resolution_tier(
                        cur_res_idx,
                        eff_bw_mbps,
                        min_720p_mbps_ema,
                        min_compute_res_idx,
                        now,
                        last_res_switch_t,
                        queued_bytes=sched.queued_bytes(),
                        overusing=(mae_bw_state == BW_OVERUSING),
                        adaptive_resolution=adaptive_resolution,
                        raw_loss=raw_loss,
                    )
                    if new_r != cur_res_idx:
                        cur_res_idx = new_r
                        last_res_switch_t = now
                        res_switches += 1
                        frames_at_cur_res = 0
                        enc_ms_window.clear()
                        enc_ms_ema = _init_enc_ms_by_res[cur_res_idx]
                w_c, h_c, _, _ = _dims_for_res(video.width, video.height, cur_res_idx)
                raw_i, img_in_i = _encode_x264_idr_bytes(
                    video.frames[idx], w_c, h_c, fps, target_bps, bank.device
                )
                t_e_wire = time.monotonic() - t0
                res_label = GRACE_RES_TIERS[cur_res_idx][0]
                res_counts[res_label] = res_counts.get(res_label, 0) + 1
                packed_mr_i = _pack_model_res(0, cur_res_idx)
                hdr_i = _GRACE_HDR.pack(
                    idx, packed_mr_i, _GKIND_IFRAME, 0, 1, (len(raw_i) >> 16) & 0xFFFF, len(raw_i) & 0xFFFF
                )
                blob_i = hdr_i + raw_i
                sched.enqueue_data_span(uid, 0, blob_i, tier=TIER_BASE)
                mae_prober.on_incoming_packet(len(blob_i), t_e_wire)
                fwd_bytes += len(blob_i)
                history.clear()
                pending_resyncs.clear()
                dirty_from_fid = None
                dirty_mv_or_drop = False
                dirty_urgent = False
                last_intra_fid = idx
                prev_encoded_fid = idx
                # Decode local IDR reference asynchronously on enc_pool while the main loop
                # immediately starts smooth paced UDP transmission (~12 ms earlier RX arrival, zero burst!).
                def _decode_idr_ref_job(
                    raw_bytes: bytes,
                    fallback_img: np.ndarray,
                    w_j: int,
                    h_j: int,
                    res_j: int,
                ) -> None:
                    nonlocal ref_pad, ref_res_idx
                    dec_img = _decode_x264_idr_fast(raw_bytes, w_j, h_j)
                    if dec_img is None or dec_img.shape != (3, h_j, w_j):
                        dec_img = fallback_img
                    ref_pad = pad_rgb_u8_to_mod64(dec_img, bank.device, half=True)
                    ref_res_idx = res_j

                resync_fut = enc_pool.submit(_decode_idr_ref_job, raw_i, img_in_i, w_c, h_c, cur_res_idx)
                unit_timings[uid] = {
                    "frame": idx,
                    "pts_us": video.pts_us[idx],
                    "t_capture": round(capture_times[idx], 6),
                    "t_encode_start": round(t_e0, 6),
                    "t_encode_end": round(t_e_wire, 6),
                    "t_first_send": None,
                    "t_last_send": None,
                    "bytes": len(blob_i),
                    "model_id": "I_x264",
                    "res": res_label,
                }
                now = time.monotonic() - t0
                idx += 1
            else:
                rate_Bps = max(20_000.0, mae_aimd.target_bps / 8.0)
                drain_s = sched.queued_bytes() / rate_Bps
                # Use bounded base RTT for admission so a transient queue RTT spike (>150 ms)
                # can NEVER deadlock an empty send queue into skipping all subsequent frames!
                base_rtt_s = min(0.080, max(0.010, cc.min_rtt_ms / 1000.0))
                rtt_s = min(0.100, max(0.012, cc.srtt_ms / 1000.0))
                enc_s = enc_ms_ema / 1000.0
                dec_s = max(0.004, (0.28 if bank.variant == "lite" else 0.55) * enc_s)
                can_skip = (sched.queued_bytes() > 0) or ((now - capture_times[idx]) > 0.045)
                if can_skip and (
                    now >= deadlines[idx] - (enc_s + dec_s + base_rtt_s + 0.006)
                    or (drain_s > 0.065 and sched.queued_bytes() > 20_480)
                ):
                    skipped_frames += 1
                    unit_timings[uid] = {
                        "frame": idx,
                        "pts_us": video.pts_us[idx],
                        "t_capture": round(capture_times[idx], 6),
                        "skipped_tx": True,
                        "bytes": 0,
                    }
                    idx += 1
                else:
                    new_res = _update_resolution_tier(
                        cur_res_idx,
                        eff_bw_mbps,
                        min_720p_mbps_ema,
                        min_compute_res_idx,
                        now,
                        last_res_switch_t,
                        queued_bytes=sched.queued_bytes(),
                        overusing=(mae_bw_state == BW_OVERUSING),
                        adaptive_resolution=adaptive_resolution,
                        raw_loss=raw_loss,
                    )
                    if new_res != cur_res_idx:
                        cur_res_idx = new_res
                        last_res_switch_t = now
                        res_switches += 1
                        frames_at_cur_res = 0
                        enc_ms_window.clear()
                        enc_ms_ema = _init_enc_ms_by_res[cur_res_idx]
                        enc_s = enc_ms_ema / 1000.0
                        dec_s = max(0.006, 0.55 * enc_s)

                    # Smooth deadline-aware byte budget (bounded by base RTT so jitter never starves model_id)
                    avail_wire_s = max(0.025, (deadlines[idx] - now) - enc_s - dec_s - base_rtt_s - drain_s)
                    sustained_frame_bytes = (target_bps / 8.0) / max(1.0, fps)
                    instant_bytes = max(0.75 * sustained_frame_bytes, rate_Bps * avail_wire_s)
                    allowed_m = bank.allowed_models(cur_res_idx)
                    # After skipped frames, the inter-frame motion jump inflates residuals 1.5-2.4x;
                    # right after an I-frame (especially f1 before content_scale is measured), the residual
                    # repairs x264 intra noise (~1.45x larger) -> size cleanly to avoid startup queue spike!
                    frame_gap = max(1, idx - prev_encoded_fid) if prev_encoded_fid >= 0 else 1
                    gap_scale = min(2.4, 1.0 + 0.55 * (frame_gap - 1))
                    if prev_encoded_fid == last_intra_fid:
                        gap_scale = max(gap_scale, 1.45)
                    sel_target_bps = target_bps * (0.78 if idx <= 2 else 1.0)
                    raw_mid = _select_grace_model(
                        sel_target_bps,
                        content_scale * gap_scale,
                        instant_frame_bytes=instant_bytes,
                        fps=fps,
                        res_idx=cur_res_idx,
                        allowed_models=allowed_m,
                        nominal_mbps_fn=bank.nominal_mbps,
                    )
                    # Smooth upward ramp (+3 rungs/frame for 18-rung lite, +2 for 11-rung full);
                    # immediate downward reaction on congestion.
                    max_step_up = 3 if bank.variant == "lite" else 2
                    if prev_encoded_fid != last_intra_fid and raw_mid > prev_model_idx + max_step_up:
                        model_idx = min(allowed_m[-1], prev_model_idx + max_step_up)
                    else:
                        model_idx = raw_mid
                    prev_model_idx = model_idx
                    mid_str = bank.ladder[model_idx][0]
                    res_label = GRACE_RES_TIERS[cur_res_idx][0]
                    model_counts[mid_str] = model_counts.get(mid_str, 0) + 1
                    res_counts[res_label] = res_counts.get(res_label, 0) + 1
                    # Pack full MTU slices by default so GRACE never fragments frames into tiny packets
                    # that overflow packet-limited tc/netem queues; split >=2 slices under >=1.5% loss.
                    if low_bw_cong or raw_loss < 0.015:
                        min_k_mv = 1
                        min_k_res = 1
                    else:
                        min_k_mv = 2
                        min_k_res = 2
                    enc_fut = enc_pool.submit(_encode_p_job, idx, model_idx, cur_res_idx, min_k_mv, min_k_res)
                    idx += 1

        if idx >= n and enc_fut is None and resync_fut is None and not eos_enqueued:
            sched.enqueue_eos()
            eos_enqueued = True

        # 3a. Flush active WebRTC/MAE BitrateProber cluster packets (media first, else padding)
        # Keep media CWND >= 1.45 * rate * (RTT + 25 ms) so full MTU GRACE frames are never throttled
        # below link rate, while capping prober bursts separately below netem limit_pkts!
        if cc.bytes_acked == 0:
            mae_cwnd = 18.0 * MAX_CHUNK_BYTES
            max_inflight_pkts = 18
            probe_max_pkts = 14
        else:
            mae_cwnd = min(
                cc.max_inflight_bytes(),
                max(
                    18.0 * MAX_CHUNK_BYTES,
                    1.45 * (mae_aimd.target_bps / 8.0) * (max(0.025, cc.min_rtt_ms / 1000.0) + 0.025),
                ),
            )
            max_inflight_pkts = max(23, int(mae_cwnd // 920))
            probe_max_pkts = max(14, int((mae_aimd.target_bps / 8.0) * 0.060 / 1500.0))
        for _ in range(16):
            cluster = mae_prober.current_cluster(now)
            if cluster is None or now < mae_prober.next_probe_time(now):
                break
            if sched.inflight_bytes() > mae_cwnd or len(sched.unacked) >= probe_max_pkts:
                break
            while sched._heap and (sched._heap[0][-1].acked or sched._heap[0][-1].cancelled):
                heapq.heappop(sched._heap)
            if sched._heap and sched._heap[0][-1].priority != sched.PRIO_CTRL:
                item = sched.pop_next(now, probe_id=cluster.cluster_id)
                if item is not None:
                    try:
                        sock.send(item.wire_bytes)
                    except OSError:
                        break
                    if item.pkt.kind == PKT_DATA and item.unit_id in unit_timings:
                        ut = unit_timings[item.unit_id]
                        if ut["t_first_send"] is None:
                            ut["t_first_send"] = round(now, 6)
                        ut["t_last_send"] = round(now, 6)
                    wlen = len(item.wire_bytes)
                    cc.on_sent(wlen, now, is_retrans=item.is_retrans)
                    mae_alr.on_bytes_sent(wlen, now)
                    mae_prober.probe_sent(now, wlen)
                    mae_next_send_at = max(mae_next_send_at, now)
                    now = time.monotonic() - t0
                    continue
            pad_len = mae_prober.recommended_pad_bytes(MAX_CHUNK_BYTES)
            pad_wire = UdpPacket(
                PKT_PROBE_PAD,
                TIER_OPT,
                0,
                0,
                0,
                1,
                0,
                encode_ts_us(now),
                b"\x00" * pad_len,
                probe_id=cluster.cluster_id,
            ).pack()
            try:
                sock.send(pad_wire)
            except OSError:
                break
            wlen = len(pad_wire)
            sched.wire_bytes_sent += wlen
            cc.on_sent(wlen, now, is_retrans=False)
            mae_alr.on_bytes_sent(wlen, now)
            mae_prober.probe_sent(now, wlen)
            mae_next_send_at = max(mae_next_send_at, now)
            now = time.monotonic() - t0

        # 3b. Flush paced UDP packets (WebRTC/MAE pacing + BDP cwnd guard)
        for _ in range(24):
            while sched._heap and sched._heap[0][-1].cancelled:
                heapq.heappop(sched._heap)
            if not sched._heap:
                break
            top_prio = sched._heap[0][-1].priority
            if top_prio != sched.PRIO_CTRL:
                if now < mae_next_send_at:
                    break
                if top_prio != sched.PRIO_RETX and (
                    sched.inflight_bytes() > mae_cwnd or len(sched.unacked) >= max_inflight_pkts
                ):
                    break
            item = sched.pop_next(now)
            if item is None:
                break
            try:
                sock.send(item.wire_bytes)
            except OSError:
                break
            if item.pkt.kind == PKT_DATA and item.unit_id in unit_timings:
                ut = unit_timings[item.unit_id]
                if ut["t_first_send"] is None:
                    ut["t_first_send"] = round(now, 6)
                ut["t_last_send"] = round(now, 6)
            wlen = len(item.wire_bytes)
            cc.on_sent(wlen, now, is_retrans=item.is_retrans)
            mae_alr.on_bytes_sent(wlen, now)
            # Smooth queue-safe pacing (1.35x on clean paths keeps forward netem occupancy well below
            # limit_pkts while finishing wire transit inside ~20 ms; 1.12x when queuing delay >= 5 ms).
            q_ms_pace = max(0.0, cc.srtt_ms - (cc.min_rtt_ms + 1.8 * cc._jitter_guard_ms()))
            pace_mult = 1.12 if q_ms_pace >= 5.0 else 1.35
            pace_Bps = max(180_000.0 / 8.0, pace_mult * max(mae_aimd.target_bps / 8.0, cc.delivery_bps))
            mae_next_send_at = max(now - 0.002, mae_next_send_at) + wlen / pace_Bps
            now = time.monotonic() - t0

        if now - last_ts_t >= 0.025:
            timeseries.append({
                "t": round(now, 4),
                "target_bps": int(target_bps),
                "aimd_bps": round(mae_aimd.target_bps, 1),
                "pacing_bps": round(cc.pacing_bps * 8.0, 1),
                "delivery_bps": round(cc.delivery_bps * 8.0, 1),
                "queued_bytes": int(sched.queued_bytes()),
                "inflight_bytes": int(sched.inflight_bytes()),
                "srtt_ms": round(cc.srtt_ms, 2),
                "loss_ewma": round(cc.loss_ewma, 5),
                "res": GRACE_RES_TIERS[cur_res_idx][0],
            })
            last_ts_t = now

        cwnd_blocked = bool(sched._heap) and (
            sched.inflight_bytes() > mae_cwnd or len(sched.unacked) >= max_inflight_pkts
        )
        if mae_prober.is_probing(now) and not cwnd_blocked:
            wait_s = min(0.0005, max(0.0, mae_prober.next_probe_time(now) - now))
        elif cwnd_blocked or not sched._heap:
            wait_s = 0.001
        else:
            wait_s = min(0.001, max(0.0, mae_next_send_at - now))
        if wait_s > 0.00005:
            select.select([sock], [], [], wait_s)

    drain_end = time.monotonic() + 0.30
    while time.monotonic() < drain_end:
        ready, _, _ = select.select([sock], [], [], 0.02)
        if not ready:
            break
        try:
            raw = sock.recv(65535)
            pkt = UdpPacket.unpack(raw)
            if pkt.kind == PKT_FEEDBACK:
                fb = FeedbackPayload.unpack(pkt.payload)
                now = time.monotonic() - t0
                cc.on_feedback(fb, now, inflight_bytes=sched.inflight_bytes(), queued_bytes=sched.queued_bytes())
                sched.on_feedback(fb, now, cc.srtt_ms)
        except OSError:
            break

    res = {
        "kind": "grace_webrtc",
        "mode": "live",
        "transport": "udp",
        "forward_application_bytes": int(fwd_bytes),
        "udp_wire_bytes_sent": int(sched.wire_bytes_sent),
        "udp_retrans_packets": int(cc.retrans_packets),
        "udp_retrans_bytes": int(cc.retrans_bytes),
        "udp_cancelled_opt_bytes": int(sched.cancelled_opt_bytes),
        "skipped_frames": int(skipped_frames),
        "cc_telemetry": cc.telemetry_dict(sched.queued_bytes(), len(sched.unacked)),
        "grace_telemetry": {
            "variant": bank.variant,
            "model_counts": model_counts,
            "res_counts": res_counts,
            "res_switches": int(res_switches),
            "adaptive_resolution": bool(adaptive_resolution),
            "min_compute_res_idx": int(min_compute_res_idx),
            "enc_ms_ema": round(float(enc_ms_ema), 2),
            "fast_resync_count": int(fast_resync_count),
            "mae_probe_applied": int(mae_probe_applied),
            "mae_aimd_final_bps": round(float(mae_aimd.target_bps), 1),
            "avg_k_mv": round(float(np.mean(k_mv_list)), 2) if k_mv_list else 0.0,
            "avg_k_res": round(float(np.mean(k_res_list)), 2) if k_res_list else 0.0,
        },
        "unit_timings": list(unit_timings.values()),
        "timeseries": timeseries,
    }
    write_json(output_dir / "sender.json", res)
    return res


def run_grace_udp_receiver(
    sock: socket.socket,
    bank: GraceModelBank,
    *,
    width: int,
    height: int,
    fps: float,
    pts_us: list[int],
    delay_ms: int,
    output_dir: Path,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Run live GRACE WebRTC/UDP receiver over an already-bound UDP socket inside netns."""
    output_dir.mkdir(parents=True, exist_ok=True)
    audit = ReceiverReadAudit()
    n = len(pts_us)
    frame_dur = 1.0 / float(fps)
    capture_times = [(pts - pts_us[0]) / 1e6 for pts in pts_us]
    deadlines = [t + delay_ms / 1000.0 for t in capture_times]

    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2 * 1024 * 1024)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 2 * 1024 * 1024)
    sock.setblocking(False)

    peer_addr: tuple[str, int] | None = None
    t0: float | None = None
    deadline_wait = time.monotonic() + timeout
    while peer_addr is None:
        rem = deadline_wait - time.monotonic()
        if rem <= 0:
            raise TimeoutError("GRACE receiver timed out waiting for PKT_HELLO")
        ready, _, _ = select.select([sock], [], [], min(0.05, rem))
        if not ready:
            continue
        raw, addr = sock.recvfrom(65535)
        pkt = UdpPacket.unpack(raw)
        if pkt.kind == PKT_HELLO:
            peer_addr = addr
            t0 = time.monotonic()
            ack = UdpPacket(PKT_HELLO_ACK, TIER_BASE, 0, 0, 0, 1, 0, pkt.ts_us, b"").pack()
            sock.sendto(ack, peer_addr)

    assert t0 is not None
    reasm = UdpReceiverReassembler()
    mae_trend = MaeTrendlineEstimator()
    mae_bwe = MaeShortWindowBitrateEstimator()
    mae_probe_est = MaeProbeBitrateEstimator()
    pkts_since_fb = 0

    iframe_spans: dict[int, dict[int, bytes]] = {}
    iframe_fids: set[int] = set()
    iframe_decoded = False
    ref_pad: torch.Tensor | None = None
    ref_res_idx = 0

    p_bufs: dict[int, dict[str, Any]] = {}
    decoded_frames: dict[int, tuple[np.ndarray, int]] = {}
    decoded_fids: set[int] = set()
    last_submitted_p_fid = -1
    last_decoded_p_fid = -1
    dec_ms_ema = 5.0 if bank.variant == "lite" else 12.0
    unit_first_recv: dict[int, float] = {}
    events: list[dict[str, Any]] = []
    pending_reverse: list[bytes] = []
    last_fb_t = -1.0
    next_disp = 0
    last_decoded = np.zeros((3, height, width), dtype=np.uint8)
    last_decoded_from: int | None = None
    displayed_rgb: list[np.ndarray] = []
    display_rows: list[dict[str, Any]] = []
    used_bytes = wasted_bytes = 0
    partial_decoded_frames = 0
    z_lost_frames = 0

    def _enqueue_drop_feedback(fid_drop: int) -> None:
        if fid_drop <= 0 or fid_drop in iframe_fids:
            return
        pending_reverse.append(_GRACE_FB.pack(b"G", fid_drop, 0, 2, 0, 0, 0, 0))

    def _assemble_iframe(fid_i: int) -> None:
        nonlocal iframe_decoded, ref_pad, ref_res_idx, used_bytes, wasted_bytes
        nonlocal last_decoded, last_decoded_from, last_decoded_p_fid, last_submitted_p_fid
        spans = iframe_spans.get(fid_i)
        if not spans or fid_i in decoded_fids or 0 not in spans or len(spans[0]) < _GRACE_HDR.size:
            return
        _fid, packed_mr, _knd, _sid, _ts, aux_hi, pay_lo = _GRACE_HDR.unpack_from(spans[0], 0)
        _, res_idx_i = _unpack_model_res(packed_mr)
        pay_len = (aux_hi << 16) | pay_lo
        tot = _GRACE_HDR.size + pay_len
        pos = 0
        parts: list[bytes] = []
        while pos < tot:
            c = spans.get(pos)
            if c is None:
                return
            parts.append(c)
            pos += len(c)
        if dec_fut is not None:
            dec_fut.result()
            _harvest_decode()
        blob = b"".join(parts)[:tot]
        iframe_spans.pop(fid_i, None)
        t_d0 = time.monotonic() - t0
        w_c, h_c, _, _ = _dims_for_res(width, height, res_idx_i)
        img_coded = _decode_x264_idr_fast(blob[_GRACE_HDR.size : tot], w_c, h_c)
        t_d1 = time.monotonic() - t0
        if img_coded is not None:
            iframe_decoded = True
            ref_pad = pad_rgb_u8_to_mod64(img_coded, bank.device, half=True, target_hw=(h_c, w_c))
            ref_res_idx = res_idx_i
            if img_coded.shape == (3, height, width):
                img_disp = img_coded
            else:
                img_disp = crop_tensor_to_u8(ref_pad, h_c, w_c, out_hw=(height, width))
            # Purge any older stale P-frame buffers superseded by this I-frame
            for stale_f in [f for f in p_bufs if f <= fid_i]:
                wasted_bytes += int(p_bufs.pop(stale_f)["bytes"])
                decoded_fids.add(stale_f)
            last_submitted_p_fid = max(last_submitted_p_fid, fid_i)
            last_decoded_p_fid = max(last_decoded_p_fid, fid_i)
            decoded_fids.add(fid_i)
            if fid_i >= next_disp:
                decoded_frames[fid_i] = (img_disp, tot)
            if last_decoded_from is None or fid_i < next_disp:
                last_decoded = img_disp
                last_decoded_from = fid_i
                if fid_i < next_disp:
                    used_bytes += tot
            events.append({
                "kind": "DECODE_DONE",
                "unit": fid_i,
                "stage": 1,
                "render": True,
                "decode_ms": round((t_d1 - t_d0) * 1000.0, 3),
            })

    def _decode_p_sync(fid: int, buf: dict[str, Any]) -> dict[str, Any] | None:
        """Run CPU rANS + GPU GRACE decode on background dec_pool thread (never blocks UDP socket I/O!)."""
        nonlocal ref_pad, ref_res_idx
        if not iframe_decoded or ref_pad is None:
            return None
        packed_mr = int(buf["packed_mr"])
        model_idx, res_idx = _unpack_model_res(packed_mr)
        w_c, h_c, w_pad, h_pad = _dims_for_res(width, height, res_idx)
        h_z, w_z = h_pad // 64, w_pad // 64
        _mid, sf, _mbps = bank.ladder[model_idx]
        h_mv = round(h_pad * sf) // 16
        w_mv = round(w_pad * sf) // 16
        ebank = bank.banks[model_idx]

        t_d0 = time.monotonic() - t0
        if ref_res_idx != res_idx:
            old_w, old_h, _, _ = _dims_for_res(width, height, ref_res_idx)
            ref_pad = _resample_ref_pad(ref_pad, old_h, old_w, h_c, w_c)
            ref_res_idx = res_idx

        n_zc = int(buf["n_zc"])
        z_ok = n_zc > 0 and len(buf["z_chunks"]) >= n_zc
        active_pos = np.empty(0, dtype=np.int32)
        res_act_sidx = np.empty(0, dtype=np.uint8)
        if z_ok:
            z_bytes = b"".join(buf["z_chunks"][i] for i in range(n_zc))
            try:
                z_hwc_i8 = ebank.decode_z_i8(z_bytes, h_z, w_z)
                active_pos, res_act_sidx = bank.sigma_active_from_z(model_idx, z_hwc_i8, h_z, w_z)
            except (RuntimeError, ValueError):
                z_ok = False
                active_pos = np.empty(0, dtype=np.int32)
                res_act_sidx = np.empty(0, dtype=np.uint8)

        k_mv = int(buf["k_mv"])
        mv_hwc_i8 = ebank.decode_mv_subset_i8(fid, h_mv, w_mv, k_mv, buf["mv_slices"])
        k_res = int(buf["k_res"])
        if z_ok and len(active_pos) > 0 and k_res > 0:
            res_act_i8 = ebank.decode_res_subset_compact(fid, res_act_sidx, k_res, buf["res_slices"])
        else:
            active_pos = np.empty(0, dtype=np.int32)
            res_act_i8 = np.empty(0, dtype=np.int8)

        out_pad = bank.decode_p_compact(model_idx, ref_pad, mv_hwc_i8, active_pos, res_act_i8)
        ref_pad = out_pad
        ref_res_idx = res_idx
        img_u8 = crop_tensor_to_u8(out_pad, h_c, w_c, out_hw=(height, width))
        t_d1 = time.monotonic() - t0
        dec_ms = round((t_d1 - t_d0) * 1000.0, 3)

        mv_mask = 0
        for s in buf["mv_slices"]:
            if 0 <= s < 128:
                mv_mask |= 1 << s
        res_mask = 0
        for s in buf["res_slices"]:
            if 0 <= s < 128:
                res_mask |= 1 << s
        full_mv = (1 << k_mv) - 1 if k_mv > 0 else 0
        full_res = (1 << k_res) - 1 if k_res > 0 else 0
        had_loss = (not z_ok) or (mv_mask != full_mv) or (res_mask != full_res)
        fb_bytes = None
        if had_loss:
            mv_lo, mv_hi = _pack_mask_128(mv_mask)
            res_lo, res_hi = _pack_mask_128(res_mask)
            fb_bytes = _GRACE_FB.pack(b"G", fid, packed_mr, 1 if z_ok else 0, mv_lo, mv_hi, res_lo, res_hi)
        return {
            "fid": fid,
            "img_u8": img_u8,
            "bytes": int(buf["bytes"]),
            "dec_ms": dec_ms,
            "z_ok": z_ok,
            "had_loss": had_loss,
            "fb_bytes": fb_bytes,
        }

    if bank.dec_pool is None:
        bank.dec_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    dec_pool = bank.dec_pool
    dec_fut: concurrent.futures.Future[dict[str, Any] | None] | None = None

    def _harvest_decode() -> None:
        nonlocal dec_fut, last_decoded_p_fid, last_decoded, last_decoded_from
        nonlocal used_bytes, partial_decoded_frames, z_lost_frames, dec_ms_ema
        if dec_fut is None or not dec_fut.done():
            return
        res_d = dec_fut.result()
        dec_fut = None
        if res_d is None:
            return
        fid_r = int(res_d["fid"])
        dec_ms = float(res_d["dec_ms"])
        dec_ms_ema = 0.72 * dec_ms_ema + 0.28 * max(2.0, dec_ms)
        events.append({"kind": "DECODE_DONE", "unit": fid_r, "stage": 1, "render": True, "decode_ms": res_d["dec_ms"]})
        if not res_d["z_ok"]:
            z_lost_frames += 1
        if res_d["had_loss"]:
            partial_decoded_frames += 1
            if res_d["fb_bytes"] is not None:
                pending_reverse.append(res_d["fb_bytes"])
        last_decoded_p_fid = max(last_decoded_p_fid, fid_r)
        decoded_fids.add(fid_r)
        if fid_r >= next_disp:
            decoded_frames[fid_r] = (res_d["img_u8"], int(res_d["bytes"]))
        else:
            last_decoded = res_d["img_u8"]
            last_decoded_from = fid_r
            used_bytes += int(res_d["bytes"])

    def _is_p_complete(buf: dict[str, Any]) -> bool:
        if not buf.get("counts_known"):
            return False
        n_zc = int(buf["n_zc"])
        k_mv = int(buf["k_mv"])
        k_res = int(buf["k_res"])
        return (
            n_zc > 0
            and len(buf["z_chunks"]) >= n_zc
            and len(buf["mv_slices"]) >= k_mv
            and len(buf["res_slices"]) >= k_res
        )

    while not (reasm.eos_received and next_disp >= n):
        now = time.monotonic() - t0
        if now > timeout or now > deadlines[-1] + 5.0:
            while next_disp < n:
                displayed_rgb.append(last_decoded.copy())
                display_rows.append({
                    "frame": next_disp,
                    "pts_us": pts_us[next_disp],
                    "capture_s": capture_times[next_disp],
                    "deadline": deadlines[next_disp],
                    "displayed_at": now,
                    "missed": True,
                    "freeze_seconds": round(frame_dur, 6),
                    "stage": 0,
                    "displayed_from": last_decoded_from,
                })
                next_disp += 1
            break

        select.select([sock], [], [], 0.0015)
        now = time.monotonic() - t0
        for _ in range(128):
            try:
                raw, addr = sock.recvfrom(65535)
            except BlockingIOError:
                break
            except OSError:
                break
            pkt = UdpPacket.unpack(raw)
            if pkt.kind == PKT_HELLO:
                ack = UdpPacket(PKT_HELLO_ACK, TIER_BASE, 0, 0, 0, 1, 0, pkt.ts_us, b"").pack()
                sock.sendto(ack, addr)
                continue
            if pkt.kind in (PKT_DATA, PKT_PROBE_PAD):
                send_ms = mae_trend.observe_packet(pkt.ts_us, now, is_probe=(pkt.probe_id > 0))
                send_s = None if send_ms is None else send_ms / 1000.0
                mae_bwe.observe(now, len(raw), send_s=send_s)
                if pkt.probe_id > 0 and send_s is not None:
                    mae_probe_est.handle_probe(pkt.probe_id, send_s, now, len(raw))
                pkts_since_fb += 1
            _, _, ready_data, _ = reasm.observe_packet(pkt, len(raw), now)
            pkt_is_base = pkt.tier == TIER_BASE
            for uid, offset, chunk in ready_data:
                fid = uid - 1
                if fid in decoded_fids:
                    wasted_bytes += len(chunk)
                    continue
                is_iframe_pkt = (
                    pkt_is_base
                    or fid == 0
                    or fid in iframe_fids
                    or (offset == 0 and len(chunk) >= _GRACE_HDR.size and chunk[5] == _GKIND_IFRAME)
                )
                if is_iframe_pkt:
                    iframe_fids.add(fid)
                    spans = iframe_spans.setdefault(fid, {})
                    if offset not in spans:
                        spans[offset] = chunk
                        unit_first_recv.setdefault(fid, round(now, 6))
                        _assemble_iframe(fid)
                    else:
                        wasted_bytes += len(chunk)
                    continue
                if fid <= last_submitted_p_fid or len(chunk) < _GRACE_HDR.size:
                    wasted_bytes += len(chunk)
                    continue
                pfid, packed_mr, kind_b, sid, tot_s, aux_counts, plen = _GRACE_HDR.unpack_from(chunk, 0)
                if pfid != fid or _GRACE_HDR.size + plen > len(chunk):
                    wasted_bytes += len(chunk)
                    continue
                pay = chunk[_GRACE_HDR.size : _GRACE_HDR.size + plen]
                unit_first_recv.setdefault(fid, round(now, 6))
                buf = p_bufs.get(fid)
                if buf is None:
                    buf = {
                        "packed_mr": packed_mr,
                        "z_chunks": {},
                        "n_zc": 0,
                        "mv_slices": {},
                        "k_mv": (aux_counts >> 8) & 0xFF,
                        "res_slices": {},
                        "k_res": aux_counts & 0xFF,
                        "counts_known": True,
                        "bytes": 0,
                        "last_rx_t": now,
                    }
                    p_bufs[fid] = buf
                buf["last_rx_t"] = now
                if kind_b == _GKIND_Z:
                    buf["n_zc"] = max(buf["n_zc"], tot_s)
                    if sid not in buf["z_chunks"]:
                        buf["z_chunks"][sid] = pay
                        buf["bytes"] += len(chunk)
                    else:
                        wasted_bytes += len(chunk)
                elif kind_b == _GKIND_MV:
                    buf["k_mv"] = max(buf["k_mv"], tot_s)
                    if sid not in buf["mv_slices"]:
                        buf["mv_slices"][sid] = pay
                        buf["bytes"] += len(chunk)
                    else:
                        wasted_bytes += len(chunk)
                elif kind_b == _GKIND_RES:
                    buf["k_res"] = max(buf["k_res"], tot_s)
                    if sid not in buf["res_slices"]:
                        buf["res_slices"][sid] = pay
                        buf["bytes"] += len(chunk)
                    else:
                        wasted_bytes += len(chunk)

        _harvest_decode()
        # Submit next P-frame in strict reference order!
        # CRITICAL DVC RULE: Because TIER_OPT UDP packets are sent in strict frame order with ZERO
        # retransmission, once a newer frame (max_rx_fid > cand_fid) arrives and cand_fid has been quiet
        # >= 10 ms, any missing slices of cand_fid are 100% lost -> decode immediately (even if slightly past
        # its own display deadline so ref_pad stays intact for all future frames!). Conversely, NEVER kill or
        # chop the newest actively-arriving frame while packets are still flowing (rx_quiet_s < 18 ms)!
        now = time.monotonic() - t0
        est_dec_s = max(0.006, min(0.028, (dec_ms_ema * 1.15 + 2.0) / 1000.0))
        if dec_fut is None and iframe_decoded and p_bufs:
            max_rx_fid = max(p_bufs.keys())
            for cand_fid in sorted(p_bufs.keys()):
                if cand_fid <= last_submitted_p_fid or cand_fid in decoded_fids:
                    wasted_bytes += int(p_bufs.pop(cand_fid)["bytes"])
                    continue
                buf = p_bufs[cand_fid]
                has_any_data = bool(buf["mv_slices"] or buf["res_slices"])
                complete = _is_p_complete(buf)
                rx_quiet_s = now - float(buf.get("last_rx_t", now))
                newer_arrived = max_rx_fid > cand_fid
                at_deadline = now >= deadlines[cand_fid] - est_dec_s
                # Newer frame already arrived + 10 ms reordering guard -> cand_fid will receive no more packets
                newer_done = newer_arrived and rx_quiet_s >= 0.010
                # Latest frame in flight, genuinely stalled >= 18 ms at deadline (tail packet lost)
                tail_lost = (not newer_arrived) and at_deadline and rx_quiet_s >= 0.018
                ready_partial = has_any_data and (newer_done or tail_lost)
                if complete or ready_partial:
                    # Report any completely-lost intermediate frames (0 packets received) for Fast Resync
                    if last_submitted_p_fid >= 0 and cand_fid > last_submitted_p_fid + 1:
                        gap_len = cand_fid - last_submitted_p_fid - 1
                        if gap_len <= 8:
                            for gap_f in range(last_submitted_p_fid + 1, cand_fid):
                                if gap_f not in decoded_fids:
                                    decoded_fids.add(gap_f)
                                    _enqueue_drop_feedback(gap_f)
                        else:
                            # Long outage gap: emit one compact range-drop (z_flag=3) covering (last_submitted, cand_fid)
                            for gap_f in range(last_submitted_p_fid + 1, cand_fid):
                                decoded_fids.add(gap_f)
                            pending_reverse.append(
                                _GRACE_FB.pack(b"G", last_submitted_p_fid, 0, 3, cand_fid, 0, 0, 0)
                            )
                    p_bufs.pop(cand_fid)
                    # Mark submitted IMMEDIATELY so trailing packets can NEVER recreate a zombie buffer!
                    decoded_fids.add(cand_fid)
                    last_submitted_p_fid = max(last_submitted_p_fid, cand_fid)
                    dec_fut = dec_pool.submit(_decode_p_sync, cand_fid, buf)
                    break
                if not has_any_data and (
                    newer_done or (now >= deadlines[cand_fid] + 0.030 and rx_quiet_s >= 0.045)
                ):
                    wasted_bytes += int(p_bufs.pop(cand_fid)["bytes"])
                    decoded_fids.add(cand_fid)
                    last_submitted_p_fid = max(last_submitted_p_fid, cand_fid)
                    _enqueue_drop_feedback(cand_fid)
                    continue
                break

        _harvest_decode()
        now = time.monotonic() - t0
        while next_disp < n and now >= deadlines[next_disp]:
            due = deadlines[next_disp]
            _harvest_decode()
            got = False
            if next_disp in decoded_frames:
                last_decoded, sz = decoded_frames.pop(next_disp)
                last_decoded_from = next_disp
                used_bytes += sz
                got = True
            displayed_rgb.append(last_decoded.copy())
            display_rows.append({
                "frame": next_disp,
                "pts_us": pts_us[next_disp],
                "capture_s": capture_times[next_disp],
                "deadline": due,
                "displayed_at": now,
                "missed": not got,
                "freeze_seconds": 0.0 if got else round(frame_dur, 6),
                "stage": 1 if got else 0,
                "displayed_from": last_decoded_from,
            })
            next_disp += 1
            stale_lag = 6 if len(p_bufs) >= 6 else 10
            for old_f in [f for f in p_bufs if f < next_disp - stale_lag]:
                wasted_bytes += int(p_bufs.pop(old_f)["bytes"])
                decoded_fids.add(old_f)
                last_submitted_p_fid = max(last_submitted_p_fid, old_f)
                _enqueue_drop_feedback(old_f)

        now = time.monotonic() - t0
        if peer_addr is not None and (
            pending_reverse
            or reasm.should_send_nack(now)
            or mae_probe_est._latest is not None
            or (now - last_fb_t >= 0.015)
            or (pkts_since_fb >= 8 and now - last_fb_t >= 0.004)
        ):
            pkts_since_fb = 0
            rev = pending_reverse[:4]
            del pending_reverse[:4]
            est = mae_bwe.bitrate_bps()
            short_bps = -1.0 if est is None else float(est)
            rev.append(MAE_FB_HDR.pack(b"M", mae_trend.hypothesis, float(mae_trend.hypothesis_aggressive), short_bps))
            pe = mae_probe_est.fetch_latest()
            if pe is not None:
                cid, n_pkts, saturated, n_bytes, p_bps = pe
                rev.append(
                    MAE_PROBE_FB_HDR.pack(b"Q", cid, min(255, n_pkts), 1 if saturated else 0, n_bytes, float(p_bps))
                )
            fb = reasm.build_feedback(now, rev)
            fb_pkt = UdpPacket(PKT_FEEDBACK, TIER_BASE, 0, 0, 0, 1, 0, encode_ts_us(now), fb.pack()).pack()
            try:
                sock.sendto(fb_pkt, peer_addr)
            except OSError:
                pass
            last_fb_t = now

    if dec_fut is not None:
        dec_fut.result()
        _harvest_decode()
    for buf in p_bufs.values():
        wasted_bytes += int(buf["bytes"])
    if peer_addr is not None:
        fb = reasm.build_feedback(time.monotonic() - t0, [])
        fb_pkt = UdpPacket(PKT_FEEDBACK, TIER_BASE, 0, 0, 0, 1, 0, encode_ts_us(time.monotonic() - t0), fb.pack()).pack()
        try:
            sock.sendto(fb_pkt, peer_addr)
        except OSError:
            pass

    np.save(output_dir / "displayed_rgb.npy", np.stack(displayed_rgb))
    audit_rep = audit.report()
    audit_zero = (
        audit_rep.get("decoder_source_pixel_reads", 0) == 0
        and audit_rep.get("sender_token_reads", 0) == 0
        and audit_rep.get("sender_reference_tensor_reads", 0) == 0
    )
    e2e_summary = summarize_e2e_latencies(display_rows, pts_us[0])
    deadline_misses = sum(1 for r in display_rows if r["missed"])
    frame_drops = sum(1 for r in display_rows if r["stage"] == 0)
    freeze_tot = round(sum(float(r.get("freeze_seconds", 0.0)) for r in display_rows), 6)
    unique_pay = min(int(reasm.rx_data_bytes), int(used_bytes + wasted_bytes))
    dup_pay = max(0, int(reasm.rx_data_bytes) - unique_pay)
    res = {
        "kind": "grace_webrtc",
        "mode": "live",
        "transport": "udp",
        "delay_ms": delay_ms,
        "deadline_misses": deadline_misses,
        "frame_drops": frame_drops,
        "stall_seconds": 0.0,
        "freeze_seconds": freeze_tot,
        "rx_application_bytes": int(reasm.rx_data_bytes),
        "rx_wire_bytes": int(reasm.rx_wire_bytes),
        "unique_payload_bytes": unique_pay,
        "late_enhancement_bytes": 0,
        "duplicate_payload_bytes": dup_pay,
        "used_for_playback_bytes": int(used_bytes),
        "wasted_bytes": int(wasted_bytes),
        "partial_decoded_frames": int(partial_decoded_frames),
        "z_lost_frames": int(z_lost_frames),
        "decoder_source_pixel_reads": int(audit_rep.get("decoder_source_pixel_reads", 0)),
        "sender_token_reads": int(audit_rep.get("sender_token_reads", 0)),
        "sender_reference_tensor_reads": int(audit_rep.get("sender_reference_tensor_reads", 0)),
        "audit": audit_rep,
        "audit_zero_reads": audit_zero,
        **e2e_summary,
        "unit_first_recv": unit_first_recv,
        "events": events,
        "playback": display_rows,
    }
    write_json(output_dir / "receiver.json", res)
    return res
