"""Faithful NSDI'24 GRACE real-time WebRTC/UDP integration for 1080p@30fps live evaluation.

Implements the complete real-time system architecture described in:
  Y. Cheng et al., "GRACE: Loss-Resilient Real-Time Video through Neural Codecs", USENIX NSDI 2024,
using the official UChi-JCL/Grace model architecture and 11 frozen checkpoints (64..16384_freeze.model)
loaded locally from third_party/grace/ (never redistributed).

Core NSDI'24 mechanisms faithfully realized over live Linux tc/netem Kernel-UDP:
  1. Multi-rate official GRACE checkpoint bank (11 frozen FP16 models, scale_factor 0.25/0.5/1.0,
     replicate-padded 1920x1080 -> 1920x1088 and cropped back to exact 1920x1080).
  2. Real per-packet C++ rANS entropy coding (pht_entropy_native.SignedBank, ~1.002x Shannon bound):
     - Hyperprior z: REPLICATED across redundant packets (PacketizationMethod.REPLICATED).
     - Motion vectors (mv) & residuals (res): Reversible golden-ratio randomized shuffling across
       K independent single-MTU packets (PacketizationMethod.RANDOMIZED), zero cross-packet
       entropy dependency.
  3. Zero-retransmission, zero-FEC P-frame transport (UDP TIER_OPT): receiver decodes whatever
     subset of packets arrives before the 150 ms playback deadline with lost packets zero-masked
     in latent space (graceful degradation without ARQ stall).
  4. Real-time Frame-0 intra anchor (x264 IDR, reliable TIER_BASE delivery).
  5. GRACE Fast Resync (NSDI'24 Section 3.3): receiver reports surviving packet bitmasks in UDP
     reverse feedback; sender replays lightweight neural decode over affected latent history to
     resynchronize reference frames without giant I-frames.
  6. Symmetric unbiased congestion control (UdpCongestionControl) driving dynamic model_id
     selection across the 11-checkpoint ladder via online content-complexity EMA.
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

from adaptivetokstream.media import PreparedVideo, write_json
from adaptivetokstream.playback import summarize_e2e_latencies
from adaptivetokstream.socket_runtime import ReceiverReadAudit
from adaptivetokstream.udp_transport import (
    MAX_CHUNK_BYTES,
    PKT_DATA,
    PKT_FEEDBACK,
    PKT_HELLO,
    PKT_HELLO_ACK,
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
from benchmarks.baselines.realtime_traditional import RealtimeX264Encoder, _decode_packet

ROOT = Path(__file__).resolve().parents[2]
GRACE_ROOT = ROOT / "third_party/grace"
EXT_DUAL = os.environ.get("ATS_EXTENSION_DIR", str(Path.home() / "CP-AdapTok/.build/pht-tok/dual/site"))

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

# 12-byte GRACE slice header: frame_id (u32), model_idx (u8), kind (u8), slice_id (u8), total_slices (u8),
# aux_u16 (u16: e.g. z_len or flags), payload_len (u16)
_GRACE_HDR = struct.Struct(">IBBBBHH")
# 39-byte GRACE Fast Resync feedback reverse frame: b"G", frame_id (u32), model_idx (u8), z_ok (u8),
# mv_mask_lo (u64), mv_mask_hi (u64), res_mask_lo (u64), res_mask_hi (u64) -> supports up to 128 slices each!
_GRACE_FB = struct.Struct(">1sIBBQQQQ")
_MAX_SLICE_BYTES = MAX_CHUNK_BYTES - _GRACE_HDR.size  # 1128 B -> guaranteed 1 single UDP MTU packet!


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
        # Trim insignificant tail beyond 1e-4 so CDF tables stay tight and precise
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
    # Golden-ratio stride guaranteed coprime to n, varied deterministically per frame_id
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


def pad_rgb_u8_to_mod64(rgb_chw_u8: np.ndarray, device: torch.device, half: bool = True) -> torch.Tensor:
    """Convert (3, H, W) uint8 RGB to (1, 3, H_pad, W_pad) replicate-padded float/half tensor."""
    _, h, w = rgb_chw_u8.shape
    pad_h = (64 - (h % 64)) % 64
    pad_w = (64 - (w % 64)) % 64
    t = torch.from_numpy(np.ascontiguousarray(rgb_chw_u8)).to(device=device, dtype=torch.float32).div_(255.0).unsqueeze(0)
    if pad_h or pad_w:
        t = F.pad(t, (0, pad_w, 0, pad_h), mode="replicate")
    return t.half() if half else t


def crop_tensor_to_u8(t_nchw: torch.Tensor, h: int, w: int) -> np.ndarray:
    """Crop (1, 3, H_pad, W_pad) float/half tensor back to exact (3, H, W) uint8 RGB numpy array."""
    return (
        t_nchw[0, :, :h, :w]
        .detach()
        .float()
        .clamp_(0.0, 1.0)
        .mul_(255.0)
        .round_()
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

    def _mv_channel_indices(self, h_mv: int, w_mv: int) -> np.ndarray:
        key = (h_mv, w_mv)
        arr = self._mv_ch_cache.get(key)
        if arr is None:
            # Spatial NHWC order -> channel index repeats 0..127 for every spatial coordinate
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
        s_clamped = np.clip(sigma_flat, RES_SIGMAS[0], RES_SIGMAS[-1])
        idx = np.rint((np.log(s_clamped) - RES_LOG_SIGMA_MIN) / RES_LOG_SIGMA_STEP).astype(np.int32)
        return np.clip(idx, 0, len(RES_SIGMAS) - 1).astype(np.uint8)

    def encode_frame_packets(
        self,
        frame_id: int,
        mv_nchw: np.ndarray,
        z_nchw: np.ndarray,
        res_nchw: np.ndarray,
        sigma_nchw: np.ndarray,
        *,
        target_slice_bytes: int = 960,
        max_slices: int = 128,
    ) -> tuple[bytes, list[bytes], list[bytes]]:
        """Encode (z, mv, res) into replicated z blob + K_mv & K_res independent randomized rANS packets."""
        # 1) Prepare z in NHWC flat int8 (full signed int8 [-127, 127] supported via SignedBank escape coding)
        z_i8 = np.ascontiguousarray(np.clip(np.rint(z_nchw), -127, 127).astype(np.int8).transpose(0, 2, 3, 1)).reshape(-1)

        # 2) Cache-aligned NHWC spatial reversible randomized packetization of mv
        _, _, h_mv, w_mv = mv_nchw.shape
        hw_mv = h_mv * w_mv
        mv_hwc = np.ascontiguousarray(
            np.clip(np.rint(mv_nchw), -127, 127).astype(np.int8)[0].transpose(1, 2, 0)
        ).reshape(hw_mv, MV_CHANNELS)
        perm_hw = reversible_permutation(frame_id, hw_mv, salt=1)
        mv_perm_val = mv_hwc[perm_hw].reshape(-1)
        mv_idx_flat = self._mv_channel_indices(h_mv, w_mv)
        mv_packed = (mv_perm_val.astype(np.int16) << 8) | mv_idx_flat.astype(np.int16)

        est_mv_bytes = float(np.sum(self.mv_ent_bits)) * hw_mv / 8.0
        k_mv = max(1, min(max_slices, math.ceil(est_mv_bytes / max(200, target_slice_bytes))))
        while True:
            off_mv = np.linspace(0, hw_mv, k_mv + 1, dtype=np.int64) * MV_CHANNELS
            out_mv = self.bank.encode_compacted(z_i8, 0, Z_CHANNELS, mv_packed, off_mv, k_mv)
            z_bytes = out_mv[0]
            mv_slices = list(out_mv[1:])
            if max((len(s) for s in mv_slices), default=0) <= _MAX_SLICE_BYTES or k_mv >= max_slices:
                break
            k_mv = min(max_slices, max(k_mv + 1, math.ceil(max(len(s) for s in mv_slices) / 960.0 * k_mv)))

        # 3) Active-sigma masking + reversible randomized packetization of res
        sigma_flat = sigma_nchw.reshape(-1)
        active_pos = np.flatnonzero(sigma_flat >= RES_SKIP_SIGMA)
        if len(active_pos) == 0:
            return z_bytes, mv_slices, []
        res_act_val = np.clip(np.rint(res_nchw.reshape(-1)[active_pos]), -127, 127).astype(np.int8)
        res_act_sidx = self.quantize_sigma_indices(sigma_flat[active_pos])
        n_act = len(active_pos)
        perm_res = reversible_permutation(frame_id, n_act, salt=2)
        res_perm_val = res_act_val[perm_res]
        res_perm_idx = (res_act_sidx[perm_res].astype(np.uint16) + MV_CHANNELS).astype(np.uint8)
        res_packed = (res_perm_val.astype(np.int16) << 8) | res_perm_idx.astype(np.int16)

        est_res_bytes = float(np.sum(self.res_ent_bits[res_act_sidx])) / 8.0
        k_res = max(1, min(max_slices, math.ceil(est_res_bytes / max(200, target_slice_bytes))))
        while True:
            off_res = np.linspace(0, n_act, k_res + 1, dtype=np.int64)
            out_res = self.bank.encode_compacted(self._dummy_z, 0, Z_CHANNELS, res_packed, off_res, k_res)
            res_slices = list(out_res[1:])
            if max((len(s) for s in res_slices), default=0) <= _MAX_SLICE_BYTES or k_res >= max_slices:
                break
            k_res = min(max_slices, max(k_res + 1, math.ceil(max(len(s) for s in res_slices) / 960.0 * k_res)))

        return z_bytes, mv_slices, res_slices

    def decode_z(self, z_bytes: bytes, h_z: int, w_z: int) -> np.ndarray:
        """Decode replicated z rANS bitstream back to contiguous (1, Z_CHANNELS, h_z, w_z) float32 array."""
        n_z = Z_CHANNELS * h_z * w_z
        z_nhwc = self.bank.decode_z(z_bytes, n_z, 0, Z_CHANNELS)
        return np.ascontiguousarray(
            z_nhwc.reshape(1, h_z, w_z, Z_CHANNELS).transpose(0, 3, 1, 2), dtype=np.float32
        )

    def decode_mv_subset(
        self, frame_id: int, h_mv: int, w_mv: int, total_slices: int, rx_slices: dict[int, bytes]
    ) -> np.ndarray:
        """Decode any surviving subset of randomized MV packets; lost packets stay 0."""
        hw_mv = h_mv * w_mv
        if not rx_slices or total_slices <= 0:
            return np.zeros((1, MV_CHANNELS, h_mv, w_mv), dtype=np.float32)
        mv_idx_flat = self._mv_channel_indices(h_mv, w_mv)
        perm_hw = reversible_permutation(frame_id, hw_mv, salt=1)
        off_mv = np.linspace(0, hw_mv, total_slices + 1, dtype=np.int64) * MV_CHANNELS
        perm_out = np.zeros(hw_mv * MV_CHANNELS, dtype=np.int8)
        self._decode_contiguous_runs(self.bank, rx_slices, total_slices, mv_idx_flat, off_mv, perm_out)
        dec_hwc = np.zeros((hw_mv, MV_CHANNELS), dtype=np.int8)
        dec_hwc[perm_hw] = perm_out.reshape(hw_mv, MV_CHANNELS)
        return np.ascontiguousarray(dec_hwc.reshape(h_mv, w_mv, MV_CHANNELS).transpose(2, 0, 1)[None], dtype=np.float32)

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
        n_act = len(active_pos)
        if n_act == 0:
            return out_flat.reshape(sigma_nchw.shape).astype(np.float32)
        res_act_sidx = self.quantize_sigma_indices(sigma_flat[active_pos])
        perm_res = reversible_permutation(frame_id, n_act, salt=2)
        res_perm_idx = (res_act_sidx[perm_res].astype(np.uint16) + MV_CHANNELS).astype(np.uint8)
        off_res = np.linspace(0, n_act, total_slices + 1, dtype=np.int64)
        perm_out = np.zeros(n_act, dtype=np.int8)
        self._decode_contiguous_runs(self.bank, rx_slices, total_slices, res_perm_idx, off_res, perm_out)
        act_out = np.zeros(n_act, dtype=np.int8)
        act_out[perm_res] = perm_out
        out_flat[active_pos] = act_out
        return out_flat.reshape(sigma_nchw.shape).astype(np.float32)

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
            # Spatial NHWC masking matching decode_mv_subset bit-for-bit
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
    """Warm GPU bank holding all 11 official frozen GRACE models + C++ rANS entropy banks."""

    def __init__(self, device: str = "cuda:0", *, compile_models: bool = False) -> None:
        VideoCompressor, _, _ = _ensure_grace_imports()
        # Deterministic cuDNN/FP32 guarantees bit-exact GPU respriorDecoder(z) -> sigma between tx & rx
        # without per-frame cuDNN cache thrashing when switching across scale_factors 0.25/0.50/1.00!
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        self.device = torch.device(device)
        self.compile_models = compile_models
        self.enc_pool: concurrent.futures.ThreadPoolExecutor | None = None
        self.dec_pool: concurrent.futures.ThreadPoolExecutor | None = None
        self.models: list[Any] = []
        self.banks: list[GraceEntropyBank] = []
        res_cdfs, res_sizes, res_ent = _build_laplace_zigzag_cdfs()
        models_dir = GRACE_ROOT / "models/grace"
        for mid, sf, _mbps in GRACE_LADDER:
            ckpt = models_dir / f"{mid}_freeze.model"
            m = VideoCompressor().to(self.device).eval()
            sd = torch.load(ckpt, map_location="cpu", weights_only=False)
            m.load_state_dict(sd, strict=True)
            m.set_scale_factor(sf)
            # Extract bitEstimator CDFs in FP32 before converting backbone to FP16
            mv_cdfs, mv_sizes, mv_ent = _zigzag_pmf_from_bit_estimator(m.bitEstimator_mv, MV_CHANNELS)
            z_cdfs, z_sizes, _ = _zigzag_pmf_from_bit_estimator(m.bitEstimator_z, Z_CHANNELS)
            # Official GraceModel.set_half(): FP16 backbone + FP32 respriorEncoder/Decoder on GPU
            m.half()
            m.respriorEncoder.float()
            m.respriorDecoder.float()
            if compile_models:
                m.opticFlow = torch.compile(m.opticFlow, mode="default")
                m.mvEncoder = torch.compile(m.mvEncoder, mode="default")
                m.mvDecoder = torch.compile(m.mvDecoder, mode="default")
                m.warpnet = torch.compile(m.warpnet, mode="default")
                m.resEncoder = torch.compile(m.resEncoder, mode="default")
                m.resDecoder = torch.compile(m.resDecoder, mode="default")
            self.models.append(m)
            self.banks.append(
                GraceEntropyBank(mv_cdfs, mv_sizes, mv_ent, z_cdfs, z_sizes, res_cdfs, res_sizes, res_ent)
            )

    def warmup(self, height: int = 1080, width: int = 1920, *, role: str = "both") -> None:
        # Use TWO distinct tensors (t0 is not t1) and run tx warmup inside the persistent enc_pool thread
        # so torch.compile & CUDA context warm up on the EXACT thread used during live encoding!
        d0 = np.zeros((3, height, width), dtype=np.uint8)
        d1 = np.full((3, height, width), 16, dtype=np.uint8)
        warm_indices = range(len(self.models)) if self.compile_models else (0, 2, 5)
        n_passes = 2 if self.compile_models else 1

        def _do_warm() -> None:
            t0 = pad_rgb_u8_to_mod64(d0, self.device, half=True)
            t1 = pad_rgb_u8_to_mod64(d1, self.device, half=True)
            h_pad, w_pad = t0.shape[2], t0.shape[3]
            with torch.no_grad():
                for _ in range(n_passes):
                    for idx in warm_indices:
                        _, sf, _ = GRACE_LADDER[idx]
                        if role in ("tx", "both"):
                            mv_np, _z_np, res_np, _sig_np, _rec = self.encode_p(idx, t1, t0)
                            _ = self.decode_p(idx, t0, mv_np, res_np)
                        else:
                            h_mv, w_mv = round(h_pad * sf) // 16, round(w_pad * sf) // 16
                            mv_np = np.zeros((1, MV_CHANNELS, h_mv, w_mv), dtype=np.float32)
                            res_np = np.zeros((1, 96, h_pad // 16, w_pad // 16), dtype=np.float32)
                            z_np = np.zeros((1, Z_CHANNELS, h_pad // 64, w_pad // 64), dtype=np.float32)
                            _ = self.sigma_from_z(idx, z_np)
                            _ = self.decode_p(idx, t0, mv_np, res_np)
            torch.cuda.synchronize(self.device)

        if role in ("tx", "both"):
            if self.enc_pool is None:
                self.enc_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            self.enc_pool.submit(_do_warm).result()
        else:
            if self.dec_pool is None:
                self.dec_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            self.dec_pool.submit(_do_warm).result()

    def encode_p(
        self, model_idx: int, cur_pad: torch.Tensor, ref_pad: torch.Tensor
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, torch.Tensor]:
        m = self.models[model_idx]
        with torch.no_grad():
            # Faithful official VideoCompressor.encode() decomposed only to overlap resDecoder(res)
            # with CPU rANS encoding? First compute mv, prediction, res, z, sigma (on critical path),
            # then launch resDecoder(res) asynchronously on GPU right before returning numpy views!
            sf = m.scale_factor
            estmv = m.opticFlow(cur_pad, ref_pad)
            if sf != 1:
                estmv = F.interpolate(estmv, scale_factor=sf, mode="bicubic")
            quant_mv = torch.round(m.mvEncoder(estmv))
            quant_mv_up = m.mvDecoder(quant_mv)
            if sf != 1:
                quant_mv_up = F.interpolate(quant_mv_up, scale_factor=1.0 / sf, mode="bicubic")
            prediction, _ = m.motioncompensation(ref_pad, quant_mv_up)
            res = m.round_values(m.resEncoder(cur_pad - prediction))
            z_clamped = torch.round(m.respriorEncoder(res.float())).clamp_(-127.0, 127.0)
            sigma = m.respriorDecoder(z_clamped).clamp_(1e-5, 1e5)
            # Copy latents to CPU first, then enqueue resDecoder on GPU so it overlaps CPU rANS!
            mv_np = quant_mv.detach().float().cpu().numpy()
            z_np = z_clamped.detach().cpu().numpy()
            res_np = res.detach().float().cpu().numpy()
            sig_np = sigma.detach().cpu().numpy()
            recon = (prediction + m.resDecoder(res)).clamp_(0.0, 1.0)
        return mv_np, z_np, res_np, sig_np, recon.detach().half()

    def decode_p(
        self,
        model_idx: int,
        ref_pad: torch.Tensor,
        mv_np: np.ndarray,
        res_np: np.ndarray,
    ) -> torch.Tensor:
        m = self.models[model_idx]
        mv_t = torch.from_numpy(mv_np).to(device=self.device, dtype=torch.float16)
        res_t = torch.from_numpy(res_np).to(device=self.device, dtype=torch.float16)
        with torch.no_grad():
            out = m.decode(ref_pad, mv_t, res_t).clamp_(0.0, 1.0)
        return out.detach().half()

    def sigma_from_z(self, model_idx: int, z_np: np.ndarray) -> np.ndarray:
        m = self.models[model_idx]
        z_t = torch.from_numpy(np.ascontiguousarray(z_np, dtype=np.float32)).to(device=self.device, dtype=torch.float32)
        with torch.no_grad():
            sigma = m.respriorDecoder(z_t).clamp_(1e-5, 1e5)
        return sigma.detach().cpu().numpy()


@dataclass
class _GraceHistEntry:
    fid: int
    model_idx: int
    mv_np: np.ndarray
    res_np: np.ndarray
    active_pos: np.ndarray
    k_mv: int
    k_res: int
    ref_before: torch.Tensor
    mv_mask: int
    res_mask: int
    z_ok: bool


def _select_grace_model(
    target_bps: float,
    content_scale: float,
    *,
    instant_frame_bytes: float | None = None,
    fps: float = 30.0,
) -> int:
    """Pick the highest official GRACE model_id fitting both sustained rate and per-frame deadline budget."""
    target_mbps = target_bps / 1e6
    best = 0
    for idx, (_mid, _sf, base_mbps) in enumerate(GRACE_LADDER):
        pred_mbps = base_mbps * content_scale
        if pred_mbps > 0.92 * target_mbps:
            continue
        if instant_frame_bytes is not None:
            pred_bytes = pred_mbps * 1e6 / 8.0 / max(1.0, fps)
            if pred_bytes > instant_frame_bytes:
                continue
        best = idx
    return best


def run_grace_udp_sender(
    sock: socket.socket,
    bank: GraceModelBank,
    video: PreparedVideo,
    *,
    delay_ms: int,
    initial_mbps: float,
    output_dir: Path,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Run live GRACE WebRTC/UDP sender over an already-connected UDP socket inside netns."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fps = round(float(video.fps))
    n = len(video.pts_us)
    capture_times = [(pts - video.pts_us[0]) / 1e6 for pts in video.pts_us]
    deadlines = [t + delay_ms / 1000.0 for t in capture_times]

    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2 * 1024 * 1024)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 2 * 1024 * 1024)
    sock.setblocking(False)

    # WebRTC GCC standard 10% loss-backoff threshold (2%-10% hold zone) for FEC-less GRACE transport
    cc = UdpCongestionControl(initial_mbps, rtt_ms=35.0, loss_backoff_thresh=0.10)
    # Zero FEC + zero P-frame retransmissions (TIER_OPT) with unit-ordered delivery
    sched = UdpSendScheduler(enable_fec=False, unit_ordered_opt=True)

    # Pre-initialize & warm up Frame-0 real-time x264 intra anchor BEFORE handshake so startup latency
    # never inflates Frame-0 encoding time; size Frame-0 (~18-24 KB) to arrive cleanly inside 150 ms.
    iframe_bps = max(800_000, min(2_500_000, int(initial_mbps * 0.75 * 1e6)))
    iframe_enc = RealtimeX264Encoder(
        video.width, video.height, fps, iframe_bps,
        preset="ultrafast", keyint=1500, vbv_ms=100, threads=4, sliced_threads=True,
    )
    iframe_dec = av.CodecContext.create("h264", "r")
    iframe_dec.open()
    _warm_raw, _ = iframe_enc.encode(np.zeros((3, video.height, video.width), dtype=np.uint8), 0, force_idr=True)
    _decode_packet(iframe_dec, _warm_raw)
    iframe_enc.close()
    iframe_enc = RealtimeX264Encoder(
        video.width, video.height, fps, iframe_bps,
        preset="ultrafast", keyint=1500, vbv_ms=100, threads=4, sliced_threads=True,
    )
    iframe_dec = av.CodecContext.create("h264", "r")
    iframe_dec.open()

    # Handshake
    hello_deadline = time.monotonic() + min(15.0, timeout)
    t0: float | None = None
    last_hello = 0.0
    while t0 is None:
        now_wall = time.monotonic()
        if now_wall > hello_deadline:
            raise TimeoutError("GRACE sender timed out waiting for PKT_HELLO_ACK")
        if now_wall - last_hello >= 0.05:
            hpkt = UdpPacket(PKT_HELLO, TIER_BASE, 0, 0, 0, 1, 0, 0, 0, encode_ts_us(now_wall), b"GRAC").pack()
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

    idx = 0
    fwd_bytes = 0
    skipped_frames = 0
    eos_enqueued = False
    last_pto_t = 0.0
    last_ts_t = -1.0
    content_scale = 1.0
    enc_ms_ema = 38.0
    ref_pad: torch.Tensor | None = None
    history: deque[_GraceHistEntry] = deque(maxlen=8)
    last_resync_t = -10.0
    fast_resync_count = 0
    last_intra_fid = -999
    model_counts: dict[str, int] = {}
    k_mv_list: list[int] = []
    k_res_list: list[int] = []
    unit_timings: dict[int, dict[str, Any]] = {}
    unit_deadlines: dict[int, float] = {}
    timeseries: list[dict[str, Any]] = []
    target_bps = int(initial_mbps * 1e6)
    max_end = min(timeout, deadlines[-1] + 2.5)

    def _run_fast_resync(fid_lost: int, z_ok: bool, mv_mask: int, res_mask: int) -> None:
        nonlocal ref_pad, fast_resync_count
        pos = None
        for i, h in enumerate(history):
            if h.fid == fid_lost:
                pos = i
                break
        if pos is None:
            return
        entry = history[pos]
        entry.z_ok = z_ok
        entry.mv_mask = mv_mask
        entry.res_mask = res_mask
        # GRACE NSDI'24 Fast Resync: replay up to 4 frames from pos forward without emergency I-frames!
        if len(history) - pos > 4:
            return
        cur_ref = history[pos].ref_before
        for j in range(pos, len(history)):
            hj = history[j]
            hj.ref_before = cur_ref
            mv_m = GraceEntropyBank.mask_latent_by_packet_bits(
                hj.fid, hj.mv_np, hj.k_mv, hj.mv_mask, salt=1
            )
            if hj.z_ok and hj.k_res > 0:
                res_m = GraceEntropyBank.mask_latent_by_packet_bits(
                    hj.fid, hj.res_np, hj.k_res, hj.res_mask, salt=2, active_pos=hj.active_pos
                )
            else:
                res_m = np.zeros_like(hj.res_np)
            cur_ref = bank.decode_p(hj.model_idx, cur_ref, mv_m, res_m)
        ref_pad = cur_ref
        fast_resync_count += 1

    pending_resync: tuple[int, bool, int, int] | None = None
    enc_fut: concurrent.futures.Future[dict[str, Any]] | None = None

    def _encode_p_job(
        fid_j: int, model_idx_j: int, resync_req: tuple[int, bool, int, int] | None
    ) -> dict[str, Any]:
        nonlocal ref_pad
        if resync_req is not None:
            _run_fast_resync(*resync_req)
        assert ref_pad is not None
        ref_before = ref_pad
        t_e0 = time.monotonic() - t0
        cur_pad = pad_rgb_u8_to_mod64(video.frames[fid_j], bank.device, half=True)
        mv_np, z_np, res_np, sigma_np, recon_pad = bank.encode_p(model_idx_j, cur_pad, ref_pad)
        ebank = bank.banks[model_idx_j]
        z_bytes, mv_slices, res_slices = ebank.encode_frame_packets(fid_j, mv_np, z_np, res_np, sigma_np)
        t_e1 = time.monotonic() - t0
        ref_pad = recon_pad
        active_pos = np.flatnonzero(sigma_np.reshape(-1) >= RES_SKIP_SIGMA)
        k_mv = len(mv_slices)
        k_res = len(res_slices)
        history.append(
            _GraceHistEntry(
                fid=fid_j, model_idx=model_idx_j, mv_np=mv_np, res_np=res_np,
                active_pos=active_pos, k_mv=k_mv, k_res=k_res,
                ref_before=ref_before,
                mv_mask=(1 << k_mv) - 1, res_mask=(1 << k_res) - 1, z_ok=True,
            )
        )
        return {
            "fid": fid_j, "model_idx": model_idx_j, "t_e0": t_e0, "t_e1": t_e1,
            "z_bytes": z_bytes, "mv_slices": mv_slices, "res_slices": res_slices,
        }

    if bank.enc_pool is None:
        bank.enc_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    enc_pool = bank.enc_pool
    try:
        if True:
            while not (eos_enqueued and enc_fut is None and sched.queued_bytes() == 0 and sched.inflight_bytes() == 0):
                now = time.monotonic() - t0
                if now > max_end:
                    break

                # 1. Read UDP feedback + GRACE Fast Resync bitmasks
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
                    for rf in fb.reverse_frames:
                        if len(rf) == _GRACE_FB.size and rf.startswith(b"G"):
                            _, fid_fb, _mid_fb, z_ok_u8, mv_lo, mv_hi, res_lo, res_hi = _GRACE_FB.unpack(rf)
                            min_gap = 0.060 if not z_ok_u8 else max(0.120, 2.0 * cc.srtt_ms / 1000.0)
                            if now - last_resync_t >= min_gap:
                                pending_resync = (
                                    int(fid_fb),
                                    bool(z_ok_u8),
                                    _unpack_mask_128(mv_lo, mv_hi),
                                    _unpack_mask_128(res_lo, res_hi),
                                )
                                last_resync_t = now

                now = time.monotonic() - t0
                if now - last_pto_t >= 0.015:
                    sched.schedule_timeouts(now, cc.srtt_ms, cc.rttvar_ms)
                    # Only retire queued packets of severely stalled outage frames (>150 ms past deadline);
                    # GRACE recovers reference drift via Fast Resync + periodic GOP refresh, NEVER I-frame storms!
                    for u_exp in [u for u, due_u in unit_deadlines.items() if u > 1 and now >= due_u + 0.150]:
                        sched.cancel_unit_optional(u_exp, 0)
                        unit_deadlines.pop(u_exp, None)
                    last_pto_t = now

                # 1b. Harvest finished background GRACE GPU encode without stalling UDP pacing
                if enc_fut is not None and enc_fut.done():
                    out_j = enc_fut.result()
                    enc_fut = None
                    fid_d = int(out_j["fid"])
                    uid_d = fid_d + 1
                    mid_idx = int(out_j["model_idx"])
                    mid_str, _sf, base_mbps = GRACE_LADDER[mid_idx]
                    z_bytes: bytes = out_j["z_bytes"]
                    mv_slices: list[bytes] = out_j["mv_slices"]
                    res_slices: list[bytes] = out_j["res_slices"]
                    k_mv = len(mv_slices)
                    k_res = len(res_slices)
                    k_mv_list.append(k_mv)
                    k_res_list.append(k_res)

                    # Causal adaptive z replication (symmetric with causal FEC: 1x at 0% loss, 2x/3x under loss)
                    z_copies = 3 if cc.loss_ewma >= 0.008 else (2 if cc.loss_ewma >= 0.001 else 1)
                    z_chunks = [z_bytes[i : i + _MAX_SLICE_BYTES] for i in range(0, max(1, len(z_bytes)), _MAX_SLICE_BYTES)]
                    n_zc = len(z_chunks)
                    off_cursor = 0
                    frame_app_bytes = 0
                    # Pack exact (k_mv, k_res) into aux_u16 on EVERY packet so receiver never decodes prematurely!
                    counts_aux = ((k_mv & 0xFF) << 8) | (k_res & 0xFF)

                    def _enqueue_slice(
                        kind_b: int,
                        sid: int,
                        tot_s: int,
                        aux: int,
                        pay: bytes,
                        *,
                        _fid: int = fid_d,
                        _mid: int = mid_idx,
                        _uid: int = uid_d,
                    ) -> None:
                        nonlocal off_cursor, frame_app_bytes
                        pkt_blob = _GRACE_HDR.pack(_fid, _mid, kind_b, sid, tot_s, aux, len(pay)) + pay
                        sched.enqueue_data_span(_uid, off_cursor, pkt_blob, tier=TIER_OPT, protect_fec=False)
                        off_cursor += max(MAX_CHUNK_BYTES, len(pkt_blob))
                        frame_app_bytes += len(pkt_blob)

                    for _copy in range(z_copies):
                        for z_i, zc in enumerate(z_chunks):
                            _enqueue_slice(_GKIND_Z, z_i, n_zc, counts_aux, zc)
                    for s_i, sl in enumerate(mv_slices):
                        _enqueue_slice(_GKIND_MV, s_i, k_mv, counts_aux, sl)
                    for s_i, sl in enumerate(res_slices):
                        _enqueue_slice(_GKIND_RES, s_i, k_res, counts_aux, sl)

                    fwd_bytes += frame_app_bytes
                    enc_ms_ema = 0.75 * enc_ms_ema + 0.25 * max(15.0, (float(out_j["t_e1"]) - float(out_j["t_e0"])) * 1000.0)
                    actual_mbps = (frame_app_bytes * 8.0 * fps) / 1e6
                    ratio = max(0.35, min(3.5, actual_mbps / max(0.2, base_mbps)))
                    content_scale = 0.80 * content_scale + 0.20 * ratio
                    unit_timings[uid_d] = {
                        "frame": fid_d, "pts_us": video.pts_us[fid_d], "t_capture": round(capture_times[fid_d], 6),
                        "t_encode_start": round(float(out_j["t_e0"]), 6),
                        "t_encode_end": round(float(out_j["t_e1"]), 6),
                        "t_first_send": None, "t_last_send": None,
                        "bytes": frame_app_bytes, "model_id": mid_str,
                        "k_mv": k_mv, "k_res": k_res, "z_bytes": len(z_bytes),
                    }

                # 2. Submit at most one captured frame to background GPU encoder when idle
                if enc_fut is None and idx < n and now >= capture_times[idx]:
                    # Live catch-up (symmetric with WebRTC / Native+ / PHT_v3 live_catch_up=True):
                    # always encode the freshest captured live frame so zero stale capture wait is wasted!
                    while idx > 0 and idx + 1 < n and now >= capture_times[idx + 1]:
                        skipped_frames += 1
                        unit_timings[idx + 1] = {
                            "frame": idx, "pts_us": video.pts_us[idx], "t_capture": round(capture_times[idx], 6),
                            "skipped_tx": True, "bytes": 0,
                        }
                        idx += 1
                    cc.observe_queue_state(now, queued_bytes=sched.queued_bytes(), inflight_bytes=sched.inflight_bytes())
                    eff_Bps = cc.effective_rate_bps(
                        sched.queued_bytes(), len(sched.unacked), inflight_bytes=sched.inflight_bytes(), now=now
                    )
                    target_bps = int(max(180_000.0, min(25_000_000.0, eff_Bps * 8.0 / 1.05)))
                    uid = idx + 1
                    unit_deadlines[uid] = deadlines[idx]

                    # Frame 0 + periodic GOP=64 intra anchor (symmetric with Native+ & PHT_v3 intra_period=64);
                    # never trigger loss-induced emergency I-frame storms (GRACE uses Fast Resync instead!)
                    is_periodic_intra = (
                        idx == 0
                        or (idx - last_intra_fid >= 64 and sched.queued_bytes() < 12_288)
                    )
                    if is_periodic_intra:
                        t_e0 = time.monotonic() - t0
                        if idx > 0:
                            iframe_enc.reconfigure(max(700_000, min(2_500_000, int(target_bps * 0.75))))
                        raw_i, _ = iframe_enc.encode(video.frames[idx], idx, force_idr=True)
                        dec_i = _decode_packet(iframe_dec, raw_i)
                        if dec_i is None:
                            dec_i = video.frames[idx]
                        ref_pad = pad_rgb_u8_to_mod64(dec_i, bank.device, half=True)
                        history.clear()
                        pending_resync = None
                        last_intra_fid = idx
                        t_e1 = time.monotonic() - t0
                        # Reliable TIER_BASE intra anchor (32-bit length across aux_u16 << 16 | plen_u16)
                        hdr_i = _GRACE_HDR.pack(
                            idx, 0, _GKIND_IFRAME, 0, 1, (len(raw_i) >> 16) & 0xFFFF, len(raw_i) & 0xFFFF
                        )
                        blob_i = hdr_i + raw_i
                        sched.enqueue_data_span(uid, 0, blob_i, tier=TIER_BASE, protect_fec=False)
                        fwd_bytes += len(blob_i)
                        unit_timings[uid] = {
                            "frame": idx, "pts_us": video.pts_us[idx], "t_capture": round(capture_times[idx], 6),
                            "t_encode_start": round(t_e0, 6), "t_encode_end": round(t_e1, 6),
                            "t_first_send": None, "t_last_send": None, "bytes": len(blob_i), "model_id": "I_x264",
                        }
                        now = time.monotonic() - t0
                        idx += 1
                    else:
                        # Proactive queue-drain admission: skip BEFORE encoding if send queue is backed up
                        # so encoded frames are delivered 100% cleanly without mid-frame cancellation drift!
                        drain_s = sched.queued_bytes() / max(30_000.0, eff_Bps)
                        if now >= deadlines[idx] - 0.055 or (
                            drain_s > 0.060 and sched.queued_bytes() > 16_384
                        ):
                            skipped_frames += 1
                            unit_timings[uid] = {
                                "frame": idx, "pts_us": video.pts_us[idx], "t_capture": round(capture_times[idx], 6),
                                "skipped_tx": True, "bytes": 0,
                            }
                            idx += 1
                        else:
                            # Deadline-aware per-frame byte budget (symmetric with Native+ / PHT_v3 StreamSender!):
                            # tx_t0 trails rx_t0 by RTT/2 and forward transit takes RTT/2 -> full 1.0*RTT offset!
                            rtt_s = max(0.015, cc.srtt_ms / 1000.0)
                            enc_s = enc_ms_ema / 1000.0
                            dec_s = max(0.020, 0.72 * enc_s)
                            slack_s = max(0.006, (deadlines[idx] - now) - enc_s - dec_s - rtt_s - drain_s)
                            instant_bytes = eff_Bps * slack_s
                            model_idx = _select_grace_model(
                                target_bps, content_scale, instant_frame_bytes=instant_bytes, fps=fps
                            )
                            mid_str = GRACE_LADDER[model_idx][0]
                            model_counts[mid_str] = model_counts.get(mid_str, 0) + 1
                            req_resync = pending_resync
                            pending_resync = None
                            enc_fut = enc_pool.submit(_encode_p_job, idx, model_idx, req_resync)
                            idx += 1

                if idx >= n and enc_fut is None and not eos_enqueued:
                    sched.enqueue_eos()
                    eos_enqueued = True

                # 3. Flush paced UDP packets
                for _ in range(24):
                    while sched._heap and sched._heap[0][-1].cancelled:
                        heapq.heappop(sched._heap)
                    if not sched._heap:
                        break
                    top_prio = sched._heap[0][-1].priority
                    bypass_cc = top_prio == sched.PRIO_CTRL
                    bypass_cwnd = top_prio == sched.PRIO_RETX
                    if not cc.can_send(now, sched.inflight_bytes(), bypass_cc=bypass_cc, bypass_cwnd=bypass_cwnd):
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
                    cc.on_sent(len(item.wire_bytes), now, is_retrans=item.is_retrans)
                    now = time.monotonic() - t0

                if now - last_ts_t >= 0.025:
                    timeseries.append({
                        "t": round(now, 4),
                        "target_bps": int(target_bps),
                        "pacing_bps": round(cc.pacing_bps * 8.0, 1),
                        "delivery_bps": round(cc.delivery_bps * 8.0, 1),
                        "queued_bytes": int(sched.queued_bytes()),
                        "inflight_bytes": int(sched.inflight_bytes()),
                        "srtt_ms": round(cc.srtt_ms, 2),
                        "loss_ewma": round(cc.loss_ewma, 5),
                    })
                    last_ts_t = now

                wait_s = min(0.001, max(0.0, cc._next_send_at - now)) if sched._heap else 0.001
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
    finally:
        iframe_enc.close()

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
            "model_counts": model_counts,
            "fast_resync_count": int(fast_resync_count),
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
    h_pad = height + ((64 - (height % 64)) % 64)
    w_pad = width + ((64 - (width % 64)) % 64)
    h_z, w_z = h_pad // 64, w_pad // 64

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
            ack = UdpPacket(PKT_HELLO_ACK, TIER_BASE, 0, 0, 0, 1, 0, 0, 0, pkt.ts_us, b"").pack()
            sock.sendto(ack, peer_addr)

    assert t0 is not None
    iframe_dec = av.CodecContext.create("h264", "r")
    iframe_dec.open()

    reasm = UdpReceiverReassembler()
    # Reliable intra-frame reassembly spans per fid (Frame 0 + periodic GOP=64 I-frames)
    iframe_spans: dict[int, dict[int, bytes]] = {}
    iframe_fids: set[int] = set()
    iframe_decoded = False
    ref_pad: torch.Tensor | None = None

    # Per-P-frame packet buffers: fid -> dict(...)
    p_bufs: dict[int, dict[str, Any]] = {}
    decoded_frames: dict[int, tuple[np.ndarray, int]] = {}
    decoded_fids: set[int] = set()
    last_decoded_p_fid = 0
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

    def _assemble_iframe(fid_i: int) -> None:
        nonlocal iframe_decoded, ref_pad, used_bytes, last_decoded, last_decoded_from, last_decoded_p_fid
        spans = iframe_spans.get(fid_i)
        if not spans or fid_i in decoded_fids or 0 not in spans or len(spans[0]) < _GRACE_HDR.size:
            return
        _fid, _mid, _knd, _sid, _ts, aux_hi, pay_lo = _GRACE_HDR.unpack_from(spans[0], 0)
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
        # Wait for any in-flight GPU P-frame decode before replacing ref_pad with a periodic I-frame
        if dec_fut is not None:
            dec_fut.result()
            _harvest_decode()
        blob = b"".join(parts)[:tot]
        iframe_spans.pop(fid_i, None)
        t_d0 = time.monotonic() - t0
        img = _decode_packet(iframe_dec, blob[_GRACE_HDR.size : tot])
        t_d1 = time.monotonic() - t0
        if img is not None:
            iframe_decoded = True
            ref_pad = pad_rgb_u8_to_mod64(img, bank.device, half=True)
            last_decoded_p_fid = max(last_decoded_p_fid, fid_i)
            decoded_fids.add(fid_i)
            if fid_i >= next_disp:
                decoded_frames[fid_i] = (img, tot)
            if last_decoded_from is None or fid_i < next_disp:
                last_decoded = img
                last_decoded_from = fid_i
                if fid_i < next_disp:
                    used_bytes += tot
            events.append({"kind": "DECODE_DONE", "unit": fid_i, "stage": 1, "render": True, "decode_ms": round((t_d1 - t_d0) * 1000.0, 3)})

    def _decode_p_sync(fid: int, buf: dict[str, Any]) -> dict[str, Any] | None:
        """Run CPU rANS + GPU GRACE decode on background dec_pool thread (never blocks UDP socket I/O!)."""
        nonlocal ref_pad
        if not iframe_decoded or ref_pad is None:
            return None
        model_idx = int(buf["model_idx"])
        _mid, sf, _mbps = GRACE_LADDER[model_idx]
        h_mv = round(h_pad * sf) // 16
        w_mv = round(w_pad * sf) // 16
        ebank = bank.banks[model_idx]

        t_d0 = time.monotonic() - t0
        n_zc = int(buf["n_zc"])
        z_ok = n_zc > 0 and len(buf["z_chunks"]) >= n_zc
        if z_ok:
            z_bytes = b"".join(buf["z_chunks"][i] for i in range(n_zc))
            try:
                z_np = ebank.decode_z(z_bytes, h_z, w_z)
                sigma_np = bank.sigma_from_z(model_idx, z_np)
            except (RuntimeError, ValueError):
                z_ok = False
                sigma_np = None
        else:
            sigma_np = None

        k_mv = int(buf["k_mv"])
        mv_np = ebank.decode_mv_subset(fid, h_mv, w_mv, k_mv, buf["mv_slices"])
        k_res = int(buf["k_res"])
        if z_ok and sigma_np is not None and k_res > 0:
            res_np = ebank.decode_res_subset(fid, sigma_np, k_res, buf["res_slices"])
        else:
            res_np = np.zeros((1, 96, h_pad // 16, w_pad // 16), dtype=np.float32)

        out_pad = bank.decode_p(model_idx, ref_pad, mv_np, res_np)
        ref_pad = out_pad
        img_u8 = crop_tensor_to_u8(out_pad, height, width)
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
            fb_bytes = _GRACE_FB.pack(b"G", fid, model_idx, 1 if z_ok else 0, mv_lo, mv_hi, res_lo, res_hi)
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
    in_flight_dec_fid: int | None = None

    def _harvest_decode() -> None:
        nonlocal dec_fut, in_flight_dec_fid, last_decoded_p_fid, last_decoded, last_decoded_from
        nonlocal used_bytes, partial_decoded_frames, z_lost_frames
        if dec_fut is None or not dec_fut.done():
            return
        res_d = dec_fut.result()
        dec_fut = None
        in_flight_dec_fid = None
        if res_d is None:
            return
        fid_r = int(res_d["fid"])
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
                    "frame": next_disp, "pts_us": pts_us[next_disp], "capture_s": capture_times[next_disp],
                    "deadline": deadlines[next_disp], "displayed_at": now, "missed": True,
                    "freeze_seconds": round(frame_dur, 6), "stage": 0, "displayed_from": last_decoded_from,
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
                ack = UdpPacket(PKT_HELLO_ACK, TIER_BASE, 0, 0, 0, 1, 0, 0, 0, pkt.ts_us, b"").pack()
                sock.sendto(ack, addr)
                continue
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
                if fid <= last_decoded_p_fid or len(chunk) < _GRACE_HDR.size:
                    wasted_bytes += len(chunk)
                    continue
                pfid, mid, kind_b, sid, tot_s, aux_counts, plen = _GRACE_HDR.unpack_from(chunk, 0)
                if pfid != fid or _GRACE_HDR.size + plen > len(chunk):
                    wasted_bytes += len(chunk)
                    continue
                pay = chunk[_GRACE_HDR.size : _GRACE_HDR.size + plen]
                unit_first_recv.setdefault(fid, round(now, 6))
                buf = p_bufs.get(fid)
                if buf is None:
                    buf = {
                        "model_idx": mid, "z_chunks": {}, "n_zc": 0,
                        "mv_slices": {}, "k_mv": (aux_counts >> 8) & 0xFF,
                        "res_slices": {}, "k_res": aux_counts & 0xFF,
                        "counts_known": True, "bytes": 0, "last_rx_t": now,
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
        # Submit next P-frame in strict reference order to non-blocking background GPU dec_pool
        # so socket I/O and RTT-echo feedback NEVER stall during GPU decode!
        now = time.monotonic() - t0
        loss_observed = bool(reasm.missing_seqs or reasm.confirmed_lost_seqs)
        if dec_fut is None and iframe_decoded and p_bufs:
            max_rx_fid = max(p_bufs.keys())
            for cand_fid in sorted(p_bufs.keys()):
                if cand_fid == in_flight_dec_fid:
                    break
                buf = p_bufs[cand_fid]
                has_any_data = bool(buf["mv_slices"] or buf["res_slices"])
                complete = _is_p_complete(buf)
                rx_quiet_s = now - float(buf.get("last_rx_t", now))
                newer_arrived = max_rx_fid > cand_fid
                ready_partial = has_any_data and (
                    (newer_arrived and rx_quiet_s >= 0.006)
                    or (loss_observed and rx_quiet_s >= 0.015)
                    or (now >= deadlines[cand_fid] + 0.030 and rx_quiet_s >= 0.025)
                )
                if complete or ready_partial:
                    p_bufs.pop(cand_fid)
                    in_flight_dec_fid = cand_fid
                    dec_fut = dec_pool.submit(_decode_p_sync, cand_fid, buf)
                    break
                if not has_any_data and (now >= deadlines[cand_fid] + 0.030 or (newer_arrived and rx_quiet_s >= 0.010)):
                    wasted_bytes += int(p_bufs.pop(cand_fid)["bytes"])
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
                "frame": next_disp, "pts_us": pts_us[next_disp], "capture_s": capture_times[next_disp],
                "deadline": due, "displayed_at": now, "missed": not got,
                "freeze_seconds": 0.0 if got else round(frame_dur, 6),
                "stage": 1 if got else 0, "displayed_from": last_decoded_from,
            })
            next_disp += 1
            for old_f in [f for f in p_bufs if f < next_disp - 6]:
                wasted_bytes += int(p_bufs.pop(old_f)["bytes"])
                decoded_fids.add(old_f)  # Never recreate a z-less zombie buffer from trailing packets!

        now = time.monotonic() - t0
        if peer_addr is not None and (pending_reverse or reasm.should_send_nack(now) or (now - last_fb_t >= 0.012)):
            rev = pending_reverse[:4]
            del pending_reverse[:4]
            fb = reasm.build_feedback(now, rev)
            fb_pkt = UdpPacket(PKT_FEEDBACK, TIER_BASE, 0, 0, 0, 1, 0, 0, 0, encode_ts_us(now), fb.pack()).pack()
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
        fb_pkt = UdpPacket(PKT_FEEDBACK, TIER_BASE, 0, 0, 0, 1, 0, 0, 0, encode_ts_us(time.monotonic() - t0), fb.pack()).pack()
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
        "udp_fec_recovered_packets": 0,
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
