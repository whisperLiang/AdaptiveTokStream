"""Deterministic Stage-3 Coarse-Quantized Reference + 1-Bit Binary Refinement tables.

For any quantized integer latent residual ``s in [-128, 127]`` in the coarse-refinable
subset of Band 0 (channels ``k_fine <= (ch % 64) < 16`` across both checkerboard masks),
defines an exact, lossless bijection on ``int8``:

    q_c = floor(s / 2) in [-64, 63]
    r   = s - 2 * q_c  in {0, 1}
    s   = 2 * q_c + r  (exact bit-identical recovery)

Tables are derived purely analytically from the official 128-level DCVC Gaussian scale
table (``scale_min=0.11, scale_max=16.0, scale_level=128``), matching ``drec_spec_v1``:
  - ``coarse_cdfs``, ``coarse_sizes``: exact 16-bit integer rANS CDFs for ``q_c`` using
    Microsoft's signed zigzag symbol mapping ``v = |q_c|*2 - (q_c > 0)``.
  - ``bin_freq0``: ``(128, 128)`` ``uint16`` conditional probability ``P(r=0 | scale_idx, q_c)``
    quantized to ``[1, 65535]`` (total ``65536 = 1 << 16``).
  - ``mmse_fp16``: ``(128, 128)`` ``float16`` conditional expectation ``E[s | scale_idx, q_c]``
    clamped to ``[2*q_c, 2*q_c + 0.995]`` so ``floor(mmse_fp16) >> 1 == q_c`` holds with
    zero exceptions across all 16,384 table entries (guaranteeing idempotent causal spatial
    priors whether invoked at S1/S2 coarse or S3..S8 refined).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class CoarseRefineTables:
    coarse_cdfs: np.ndarray     # (128, 131) int32
    coarse_sizes: np.ndarray    # (128,) int32
    bin_freq0: np.ndarray       # (128, 128) uint16
    mmse_fp16: np.ndarray       # (128, 128) float16
    mmse_u16: np.ndarray        # (128, 128) uint16 raw FP16 bits


def _signed_zigzag(q: int) -> int:
    return abs(q) * 2 - (1 if q > 0 else 0)


def _erf_vec(z: np.ndarray) -> np.ndarray:
    return np.vectorize(math.erf, otypes=[np.float64])(z)


def build_coarse_refine_tables(
    scale_table: np.ndarray | None = None,
) -> CoarseRefineTables:
    """Build deterministic Stage-3 M2_floor coarse-refine tables for all 128 scale levels."""
    if scale_table is None:
        scales = np.exp(np.linspace(math.log(0.11), math.log(16.0), 128, dtype=np.float64))
    else:
        scales = np.asarray(scale_table, dtype=np.float64).reshape(-1)
    n_scales = len(scales)
    s_col = np.maximum(scales[:, None], 1e-6)

    # Exact discrete Gaussian PMF on int8 domain s in [-128, 127]
    ks = np.arange(-128, 128, dtype=np.float64)[None, :]  # (1, 256)
    hi = 0.5 * (1.0 + _erf_vec((ks + 0.5) / (s_col * math.sqrt(2.0))))
    lo = 0.5 * (1.0 + _erf_vec((ks - 0.5) / (s_col * math.sqrt(2.0))))
    pmf = np.maximum(hi - lo, 1e-15)
    pmf = pmf / pmf.sum(axis=1, keepdims=True)

    # Pair {2*qc, 2*qc + 1} for qc in [-64, 63] (index 0..127 -> qc = idx - 64)
    p_even = pmf[:, 0::2]   # s = 2*qc     (s = -128, -126, ..., 126)
    p_odd = pmf[:, 1::2]    # s = 2*qc + 1 (s = -127, -125, ..., 127)
    p_qc = np.maximum(p_even + p_odd, 1e-15)

    # 1. Exact conditional binary probability P(r=0 | s_idx, qc) in [1, 65535]
    p0 = p_even / p_qc
    freq0 = np.clip(np.rint(p0 * 65536.0), 1.0, 65535.0).astype(np.uint16)

    # 2. Exact MMSE reconstruction E[s | s_idx, qc] = 2*qc + p_odd / p_qc
    #    Quantized to Q7 (1/128) in FP16 and clamped to [2*qc, 2*qc + 0.9921875]
    #    so floor(mmse_fp16) >> 1 == qc holds with ZERO exceptions!
    qcs = np.arange(-64, 64, dtype=np.float64)[None, :]
    mmse_raw = 2.0 * qcs + (p_odd / p_qc)
    # Snap to 1/128 grid so FP16 -> INT16 Q7 conversion inside DREC is bit-exact!
    mmse_q7 = np.rint(mmse_raw * 128.0) / 128.0
    mmse_clamped = np.clip(mmse_q7, 2.0 * qcs, 2.0 * qcs + (127.0 / 128.0))
    mmse_fp16 = mmse_clamped.astype(np.float16)
    # Verify 100% idempotency on all (128 x 128) entries
    rec_qc = np.floor(mmse_fp16.astype(np.float32)).astype(np.int32) >> 1
    if not np.array_equal(rec_qc, np.broadcast_to(qcs.astype(np.int32), rec_qc.shape)):
        raise RuntimeError("MMSE FP16 LUT failed floor(x)>>1 == qc idempotency check")
    mmse_u16 = mmse_fp16.view(np.uint16).copy()

    # 3. Exact 16-bit integer rANS CDFs for q_c in [-64, 63]
    #    Signed zigzag maps q_c in [-64, 63] -> v in [0, 128]:
    #      0->0, +1->1, -1->2, ..., +63->125, -63->126, -64->128 (Note: +64 not in [-64,63] so v=127 has min freq=1)
    #    Keep max_val = 128 -> length = 130 (CDF entries 0..129, cdf[129] = 65536).
    #    Wait: SignedDecoder allows tail escape at s == max_val, so use max_val = 129 (length = 131)!
    #    Then v in [0..128] NEVER hits bypass escape (fastest possible rANS path!).
    max_val = 129
    cdf_len = max_val + 2  # 131
    coarse_cdfs = np.zeros((n_scales, cdf_len), dtype=np.int32)
    coarse_sizes = np.full((n_scales,), cdf_len, dtype=np.int32)
    total = 65536

    for si in range(n_scales):
        probs = np.full(max_val + 1, 1e-12, dtype=np.float64)
        for qi, q_val in enumerate(range(-64, 64)):
            v = _signed_zigzag(q_val)
            probs[v] = p_qc[si, qi]
        probs /= probs.sum()
        # Allocate integer frequencies >= 1 summing to 65536
        freqs = np.maximum(1, np.rint(probs * total).astype(np.int64))
        diff = int(freqs.sum()) - total
        if diff > 0:
            # Trim from highest-frequency bins while keeping >= 1
            order = np.argsort(-freqs)
            for idx in order:
                take = min(diff, int(freqs[idx]) - 1)
                if take > 0:
                    freqs[idx] -= take
                    diff -= take
                if diff == 0:
                    break
        elif diff < 0:
            freqs[int(np.argmax(freqs))] += -diff
        assert int(freqs.sum()) == total and int(freqs.min()) >= 1
        coarse_cdfs[si, 0] = 0
        coarse_cdfs[si, 1:] = np.cumsum(freqs, dtype=np.int32)
        assert coarse_cdfs[si, -1] == total

    return CoarseRefineTables(
        coarse_cdfs=np.ascontiguousarray(coarse_cdfs),
        coarse_sizes=np.ascontiguousarray(coarse_sizes),
        bin_freq0=np.ascontiguousarray(freq0),
        mmse_fp16=np.ascontiguousarray(mmse_fp16),
        mmse_u16=np.ascontiguousarray(mmse_u16),
    )
