"""Lossless Context-Adaptive Binary Arithmetic Coder (CABAC) for Swift NSDI'22 restoration.

Implements:
1. ``BinaryCABACCoder``: Bit-exact 32-bit carryless integer range encoder/decoder with both
   a reference pure-Python implementation and a lazily compiled C accelerator via ``ctypes``
   that produces byte-for-byte identical compressed streams.
2. ``BinaryContextModel``: Strictly causal 4-pass Checkerboard + 2-Channel-Group + Iterative
   context network predicting Bernoulli probabilities over ``(B, C, H', W')`` binary codes,
   guaranteeing zero causal leakage and bit-exact lossless round-trip encode/decode.
"""

from __future__ import annotations

import ctypes
import logging
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Final

import numpy as np
try:
    import torch
    import torch.nn as nn
except ModuleNotFoundError:  # pragma: no cover - allow pure-Python BinaryCABACCoder in slim venvs
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_TOP: Final[int] = 1 << 24
_BOT: Final[int] = 1 << 16
_MASK32: Final[int] = 0xFFFFFFFF
_PROB_BITS: Final[int] = 12
_PROB_SCALE: Final[int] = 1 << _PROB_BITS
_MIN_PQ: Final[int] = 1
_MAX_PQ: Final[int] = _PROB_SCALE - 1

_CABAC_C_SOURCE = r"""
#include <stdint.h>
#include <stddef.h>

#define CABAC_TOP 0x01000000u
#define CABAC_BOT 0x00010000u
#define PROB_BITS 12

size_t cabac_encode(
    const uint8_t *bits,
    const uint16_t *pqs,
    size_t n,
    uint8_t *out_buf,
    size_t out_cap
) {
    uint32_t low = 0u;
    uint32_t range = 0xFFFFFFFFu;
    size_t pos = 0u;

    for (size_t i = 0; i < n; ++i) {
        uint32_t pq = (uint32_t)pqs[i];
        if (pq < 1u) pq = 1u;
        if (pq > ((1u << PROB_BITS) - 1u)) pq = (1u << PROB_BITS) - 1u;
        uint32_t mid = (range >> PROB_BITS) * pq;
        if (bits[i] != 0u) {
            range = mid;
        } else {
            low += mid;
            range -= mid;
        }
        while (((low ^ (low + range)) < CABAC_TOP) || (range < CABAC_BOT)) {
            if (((low ^ (low + range)) >= CABAC_TOP) && (range < CABAC_BOT)) {
                range = (uint32_t)(-(int32_t)low) & (CABAC_BOT - 1u);
            }
            if (pos >= out_cap) return (size_t)-1;
            out_buf[pos++] = (uint8_t)(low >> 24);
            low <<= 8;
            range <<= 8;
        }
    }
    for (int k = 0; k < 4; ++k) {
        if (pos >= out_cap) return (size_t)-1;
        out_buf[pos++] = (uint8_t)(low >> 24);
        low <<= 8;
    }
    return pos;
}

int cabac_decode(
    const uint8_t *in_buf,
    size_t in_len,
    const uint16_t *pqs,
    size_t n,
    uint8_t *out_bits
) {
    if (in_len < 4u) return -1;
    uint32_t code = ((uint32_t)in_buf[0] << 24)
                  | ((uint32_t)in_buf[1] << 16)
                  | ((uint32_t)in_buf[2] << 8)
                  | ((uint32_t)in_buf[3]);
    size_t in_pos = 4u;
    uint32_t low = 0u;
    uint32_t range = 0xFFFFFFFFu;

    for (size_t i = 0; i < n; ++i) {
        uint32_t pq = (uint32_t)pqs[i];
        if (pq < 1u) pq = 1u;
        if (pq > ((1u << PROB_BITS) - 1u)) pq = (1u << PROB_BITS) - 1u;
        uint32_t mid = (range >> PROB_BITS) * pq;
        uint32_t offset = code - low;
        if (offset < mid) {
            out_bits[i] = 1u;
            range = mid;
        } else {
            out_bits[i] = 0u;
            low += mid;
            range -= mid;
        }
        while (((low ^ (low + range)) < CABAC_TOP) || (range < CABAC_BOT)) {
            if (((low ^ (low + range)) >= CABAC_TOP) && (range < CABAC_BOT)) {
                range = (uint32_t)(-(int32_t)low) & (CABAC_BOT - 1u);
            }
            uint8_t next_b = (in_pos < in_len) ? in_buf[in_pos++] : 0u;
            code = (code << 8) | (uint32_t)next_b;
            low <<= 8;
            range <<= 8;
        }
    }
    return 0;
}
"""

_C_LIB: ctypes.CDLL | None = None
_C_TRIED: bool = False


def _load_c_backend() -> ctypes.CDLL | None:
    global _C_LIB, _C_TRIED
    if _C_TRIED:
        return _C_LIB
    _C_TRIED = True
    gcc = shutil.which("gcc")
    if gcc is None:
        return None
    cache_dir = Path.home() / ".cache" / "adaptivetokstream"
    so_path = cache_dir / "libswift_cabac_v1.so"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        if not so_path.exists():
            with tempfile.TemporaryDirectory(dir=cache_dir) as tmp:
                c_file = Path(tmp) / "cabac.c"
                tmp_so = Path(tmp) / "libswift_cabac_v1.so"
                c_file.write_text(_CABAC_C_SOURCE)
                subprocess.run(
                    [gcc, "-O3", "-shared", "-fPIC", str(c_file), "-o", str(tmp_so)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                os.replace(tmp_so, so_path)
        lib = ctypes.CDLL(str(so_path))
        lib.cabac_encode.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
        ]
        lib.cabac_encode.restype = ctypes.c_size_t
        lib.cabac_decode.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.cabac_decode.restype = ctypes.c_int
        _C_LIB = lib
    except Exception as exc:
        logger.debug("Falling back to pure-Python CABAC backend: %s", exc)
        _C_LIB = None
    return _C_LIB


def _quantize_probs(probs: np.ndarray) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64).ravel()
    pq = np.rint(p * _PROB_SCALE).astype(np.int64)
    return np.clip(pq, _MIN_PQ, _MAX_PQ).astype(np.uint16)


class BinaryCABACCoder:
    """Bit-exact 32-bit carryless range coder for binary streams ``bits in {0, 1}``."""

    def __init__(self, *, use_c: bool = True):
        self._lib = _load_c_backend() if use_c else None

    @staticmethod
    def encode_python(bits: np.ndarray, probs: np.ndarray) -> bytes:
        b_arr = np.asarray(bits, dtype=np.uint8).ravel()
        p_arr = _quantize_probs(probs)
        if b_arr.size != p_arr.size:
            raise ValueError(f"bits size {b_arr.size} != probs size {p_arr.size}")

        low = 0
        rng = _MASK32
        out = bytearray()
        b_list = b_arr.tolist()
        p_list = p_arr.tolist()
        top = _TOP
        bot = _BOT
        bot_mask = bot - 1
        mask32 = _MASK32
        p_bits = _PROB_BITS

        for b, pq in zip(b_list, p_list):
            mid = (rng >> p_bits) * pq
            if b:
                rng = mid
            else:
                low = (low + mid) & mask32
                rng = (rng - mid) & mask32
            while ((low ^ ((low + rng) & mask32)) < top) or (rng < bot):
                if ((low ^ ((low + rng) & mask32)) >= top) and (rng < bot):
                    rng = (-low) & bot_mask
                out.append((low >> 24) & 0xFF)
                low = (low << 8) & mask32
                rng = (rng << 8) & mask32
        for _ in range(4):
            out.append((low >> 24) & 0xFF)
            low = (low << 8) & mask32
        return bytes(out)

    @staticmethod
    def decode_python(payload: bytes, probs: np.ndarray) -> np.ndarray:
        if len(payload) < 4:
            raise ValueError("CABAC payload shorter than 4-byte initial state")
        p_arr = _quantize_probs(probs)
        n = p_arr.size
        p_list = p_arr.tolist()

        code = (payload[0] << 24) | (payload[1] << 16) | (payload[2] << 8) | payload[3]
        in_pos = 4
        in_len = len(payload)
        low = 0
        rng = _MASK32
        out = np.empty(n, dtype=np.uint8)

        top = _TOP
        bot = _BOT
        bot_mask = bot - 1
        mask32 = _MASK32
        p_bits = _PROB_BITS

        for i, pq in enumerate(p_list):
            mid = (rng >> p_bits) * pq
            offset = (code - low) & mask32
            if offset < mid:
                out[i] = 1
                rng = mid
            else:
                out[i] = 0
                low = (low + mid) & mask32
                rng = (rng - mid) & mask32
            while ((low ^ ((low + rng) & mask32)) < top) or (rng < bot):
                if ((low ^ ((low + rng) & mask32)) >= top) and (rng < bot):
                    rng = (-low) & bot_mask
                next_b = payload[in_pos] if in_pos < in_len else 0
                in_pos += 1
                code = ((code << 8) | next_b) & mask32
                low = (low << 8) & mask32
                rng = (rng << 8) & mask32
        return out

    def encode_bits(self, bits: np.ndarray, probs: np.ndarray) -> bytes:
        b_arr = np.ascontiguousarray(np.asarray(bits, dtype=np.uint8).ravel())
        p_arr = np.ascontiguousarray(_quantize_probs(probs))
        if b_arr.size != p_arr.size:
            raise ValueError(f"bits size {b_arr.size} != probs size {p_arr.size}")
        if self._lib is None:
            return self.encode_python(b_arr, probs)
        n = b_arr.size
        out_cap = max(32, (n * 2) + 32)
        out_buf = np.empty(out_cap, dtype=np.uint8)
        written = self._lib.cabac_encode(
            b_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            ctypes.c_size_t(n),
            out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_size_t(out_cap),
        )
        if written == ctypes.c_size_t(-1).value:
            raise RuntimeError("CABAC C encode buffer overflow")
        return out_buf[:written].tobytes()

    def decode_bits(self, payload: bytes, probs: np.ndarray) -> np.ndarray:
        p_arr = np.ascontiguousarray(_quantize_probs(probs))
        n = p_arr.size
        if self._lib is None or n == 0:
            return self.decode_python(payload, probs)
        in_arr = np.frombuffer(payload, dtype=np.uint8)
        out_bits = np.empty(n, dtype=np.uint8)
        rc = self._lib.cabac_decode(
            in_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_size_t(in_arr.size),
            p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            ctypes.c_size_t(n),
            out_bits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        if rc != 0:
            raise ValueError("CABAC C decode failed")
        return out_bits


def _checkerboard_masks(h: int, w: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    ys = torch.arange(h, device=device)[:, None]
    xs = torch.arange(w, device=device)[None, :]
    m0 = (((ys + xs) & 1) == 0).to(dtype).unsqueeze(0).unsqueeze(0)
    m1 = 1.0 - m0
    return m0, m1


_BaseModule = nn.Module if nn is not None else object
_no_grad = (lambda fn: torch.no_grad()(fn)) if torch is not None else (lambda fn: fn)


class BinaryContextModel(_BaseModule):
    """Strictly causal 4-pass Checkerboard + 2-Channel-Group + Iterative context model.

    Factorizes P(b_k) across four causally ordered passes per iteration ``k``:
      Pass 1: anchor sites (y+x even), channels [0 : C1]          | cond: prev_ctx, iter_k
      Pass 2: anchor sites (y+x even), channels [C1 : C]          | cond: prev_ctx, iter_k, Pass 1
      Pass 3: non-anchor sites (y+x odd), channels [0 : C1]       | cond: prev_ctx, iter_k, anchor all
      Pass 4: non-anchor sites (y+x odd), channels [C1 : C]       | cond: prev_ctx, iter_k, anchor all, Pass 3
    """

    def __init__(self, channels: int, max_iters: int = 10, hidden: int = 48):
        super().__init__()
        self.channels = int(channels)
        self.max_iters = int(max_iters)
        self.c1 = self.channels // 2
        self.c2 = self.channels - self.c1
        self.hidden = int(hidden)

        self.iter_embed = nn.Embedding(max_iters, 8)
        # Prior feature net takes normalized cumulative prev_codes (C) + iter embedding (8)
        self.prior_net = nn.Sequential(
            nn.Conv2d(self.channels + 8, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.head_a1 = nn.Conv2d(hidden, self.c1, kernel_size=1)
        self.net_a2 = nn.Sequential(
            nn.Conv2d(hidden + self.c1, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, self.c2, kernel_size=1),
        )
        self.net_n1 = nn.Sequential(
            nn.Conv2d(hidden + self.channels, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, self.c1, kernel_size=1),
        )
        self.net_n2 = nn.Sequential(
            nn.Conv2d(hidden + self.channels + self.c1, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, self.c2, kernel_size=1),
        )

    def _prior_feat(self, prev_ctx: torch.Tensor, iter_idx: int) -> torch.Tensor:
        b, _, h, w = prev_ctx.shape
        idx = torch.tensor([min(iter_idx, self.max_iters - 1)], device=prev_ctx.device, dtype=torch.long)
        emb = self.iter_embed(idx).view(1, 8, 1, 1).expand(b, 8, h, w).to(prev_ctx.dtype)
        return self.prior_net(torch.cat([prev_ctx, emb], dim=1))

    def forward_logits(self, b_01: torch.Tensor, prev_ctx: torch.Tensor, iter_idx: int) -> torch.Tensor:
        """Compute causal Bernoulli logits for every site in ``b_01`` ``(B, C, H, W)``."""
        _, _, h, w = b_01.shape
        m0, m1 = _checkerboard_masks(h, w, b_01.device, b_01.dtype)
        prior = self._prior_feat(prev_ctx, iter_idx)

        logits_a1 = self.head_a1(prior)
        b_a1_masked = b_01[:, : self.c1] * m0
        logits_a2 = self.net_a2(torch.cat([prior, b_a1_masked], dim=1))

        b_anchor_all = b_01 * m0
        logits_n1 = self.net_n1(torch.cat([prior, b_anchor_all], dim=1))
        b_n1_masked = b_01[:, : self.c1] * m1
        logits_n2 = self.net_n2(torch.cat([prior, b_anchor_all, b_n1_masked], dim=1))

        logits_c1 = logits_a1 * m0 + logits_n1 * m1
        logits_c2 = logits_a2 * m0 + logits_n2 * m1
        return torch.cat([logits_c1, logits_c2], dim=1)

    def forward_probs(self, b_01: torch.Tensor, prev_ctx: torch.Tensor, iter_idx: int) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(b_01, prev_ctx, iter_idx))

    def rate_bits(
        self,
        b_ste_01: torch.Tensor,
        b_hard_01: torch.Tensor,
        prev_ctx: torch.Tensor,
        iter_idx: int,
    ) -> torch.Tensor:
        """Differentiable bit-cost estimate for joint RD + MLE context optimization."""
        logits = self.forward_logits(b_hard_01, prev_ctx, iter_idx)
        probs = torch.sigmoid(logits).clamp(1e-5, 1.0 - 1e-5)
        bits = -(b_ste_01 * torch.log2(probs) + (1.0 - b_ste_01) * torch.log2(1.0 - probs))
        return bits.mean()

    @_no_grad
    def encode_layer(
        self,
        b_hard_01: torch.Tensor,
        prev_ctx: torch.Tensor,
        iter_idx: int,
        coder: BinaryCABACCoder | None = None,
        *,
        verify: bool = False,
    ) -> bytes:
        """Encode one binary code tensor ``(1, C, H, W)`` into a lossless 4-pass CABAC frame."""
        if b_hard_01.shape[0] != 1:
            raise ValueError("encode_layer expects batch size 1")
        coder = coder or BinaryCABACCoder()
        _, _, h, w = b_hard_01.shape
        work = b_hard_01.float()
        ctx = prev_ctx.float()
        m0_bool = (((torch.arange(h, device=work.device)[:, None] + torch.arange(w, device=work.device)[None, :]) & 1) == 0)
        m1_bool = ~m0_bool
        m0 = m0_bool.float().unsqueeze(0).unsqueeze(0)
        m1 = m1_bool.float().unsqueeze(0).unsqueeze(0)

        prior = self._prior_feat(ctx, iter_idx)

        def _pack(bits_t: torch.Tensor, probs_t: torch.Tensor) -> bytes:
            b_np = (bits_t > 0.5).cpu().numpy().astype(np.uint8)
            p_np = probs_t.float().cpu().numpy()
            return coder.encode_bits(b_np, p_np)

        # Pass 1
        p_a1 = torch.sigmoid(self.head_a1(prior))[0, :, m0_bool]
        b_a1 = work[0, : self.c1, m0_bool]
        s1 = _pack(b_a1, p_a1)

        # Pass 2
        b_a1_masked = work[:, : self.c1] * m0
        p_a2 = torch.sigmoid(self.net_a2(torch.cat([prior, b_a1_masked], dim=1)))[0, :, m0_bool]
        b_a2 = work[0, self.c1 :, m0_bool]
        s2 = _pack(b_a2, p_a2)

        # Pass 3
        b_anchor_all = work * m0
        p_n1 = torch.sigmoid(self.net_n1(torch.cat([prior, b_anchor_all], dim=1)))[0, :, m1_bool]
        b_n1 = work[0, : self.c1, m1_bool]
        s3 = _pack(b_n1, p_n1)

        # Pass 4
        b_n1_masked = work[:, : self.c1] * m1
        p_n2 = torch.sigmoid(self.net_n2(torch.cat([prior, b_anchor_all, b_n1_masked], dim=1)))[0, :, m1_bool]
        b_n2 = work[0, self.c1 :, m1_bool]
        s4 = _pack(b_n2, p_n2)

        payload = b"".join(struct.pack(">I", len(seg)) + seg for seg in (s1, s2, s3, s4))
        if verify:
            decoded = self.decode_layer(payload, ctx, iter_idx, h, w, coder=coder, device=work.device)
            if not torch.equal(decoded.to(torch.uint8), (work > 0.5).to(torch.uint8)):
                raise RuntimeError("BinaryContextModel CABAC bit-exact round-trip verification failed")
        return payload

    @_no_grad
    def decode_layer(
        self,
        payload: bytes,
        prev_ctx: torch.Tensor,
        iter_idx: int,
        height: int,
        width: int,
        coder: BinaryCABACCoder | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Causally decode a 4-pass CABAC payload back into ``(1, C, height, width)`` in ``{0, 1}``."""
        coder = coder or BinaryCABACCoder()
        dev = device or prev_ctx.device
        ctx = prev_ctx.float().to(dev)
        segs: list[bytes] = []
        off = 0
        for _ in range(4):
            (seg_len,) = struct.unpack_from(">I", payload, off)
            off += 4
            segs.append(payload[off : off + seg_len])
            off += seg_len

        m0_bool = (((torch.arange(height, device=dev)[:, None] + torch.arange(width, device=dev)[None, :]) & 1) == 0)
        m1_bool = ~m0_bool
        prior = self._prior_feat(ctx, iter_idx)
        out = torch.zeros((1, self.channels, height, width), device=dev, dtype=torch.float32)

        def _unpack(seg: bytes, probs_t: torch.Tensor) -> torch.Tensor:
            p_np = probs_t.float().cpu().numpy()
            b_np = coder.decode_bits(seg, p_np)
            return torch.from_numpy(b_np).to(device=dev, dtype=torch.float32).view_as(probs_t)

        # Pass 1
        p_a1 = torch.sigmoid(self.head_a1(prior))[0, :, m0_bool]
        out[0, : self.c1, m0_bool] = _unpack(segs[0], p_a1)

        # Pass 2
        b_a1_masked = out[:, : self.c1]
        p_a2 = torch.sigmoid(self.net_a2(torch.cat([prior, b_a1_masked], dim=1)))[0, :, m0_bool]
        out[0, self.c1 :, m0_bool] = _unpack(segs[1], p_a2)

        # Pass 3 (uses only anchor sites so far)
        p_n1 = torch.sigmoid(self.net_n1(torch.cat([prior, out], dim=1)))[0, :, m1_bool]
        out[0, : self.c1, m1_bool] = _unpack(segs[2], p_n1)

        # Pass 4 (uses anchor sites + Pass 3)
        b_n1_masked = out[:, : self.c1] * m1_bool.float().unsqueeze(0).unsqueeze(0)
        p_n2 = torch.sigmoid(self.net_n2(torch.cat([prior, out * m0_bool.float().unsqueeze(0).unsqueeze(0), b_n1_masked], dim=1)))[0, :, m1_bool]
        out[0, self.c1 :, m1_bool] = _unpack(segs[3], p_n2)
        return out
