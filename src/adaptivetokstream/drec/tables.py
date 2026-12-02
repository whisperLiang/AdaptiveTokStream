"""Platform-independent canonical CDFs, WSiLU/scale LUTs, and CPU weight quantization."""

from __future__ import annotations

import hashlib
import math
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from functools import lru_cache

import numpy as np

INT16_MIN = -32768
INT16_MAX = 32767
MAX_ENTROPY_CODING_VALUE = 8
SCALE_MIN = Decimal("0.11")
SCALE_MAX = Decimal("16.0")
SCALE_LEVEL = 128
PROB_MAX = 1 << 16


def tensor_bytes_sha256(array: np.ndarray) -> str:
    """Hash a little-endian C-contiguous NumPy array."""
    little = np.ascontiguousarray(array.astype(array.dtype.newbyteorder("<"), copy=False))
    return hashlib.sha256(little.tobytes()).hexdigest()


def round_shift_rne(values: np.ndarray, shift: int) -> np.ndarray:
    """Exact signed arithmetic right shift with round-half-to-even."""
    if shift == 0:
        return values
    if shift < 0:
        return values << (-shift)
    quotient = values >> shift
    remainder = values - (quotient << shift)
    half = 1 << (shift - 1)
    inc = (remainder > half) | ((remainder == half) & ((quotient & 1) != 0))
    return quotient + inc.astype(values.dtype)


def _decimal_pi() -> Decimal:
    return Decimal("3.14159265358979323846264338327950288419716939937510")


def _decimal_erf_series(x: Decimal) -> Decimal:
    """Convergent Taylor series for erf(x) when |x| <= 4.0 under 60-digit precision."""
    x2 = x * x
    term = x
    total = x
    for k in range(1, 140):
        term = -term * x2 / Decimal(k)
        delta = term / Decimal(2 * k + 1)
        total += delta
        if abs(delta) < Decimal("1e-55"):
            break
    return Decimal(2) * total / _decimal_pi().sqrt()


def _decimal_erfc_cf(x: Decimal) -> Decimal:
    """Continued fraction for erfc(x) when x > 4.0 under 60-digit precision."""
    x2 = x * x
    b = x2 + Decimal("0.5")
    c = Decimal("1e30")
    d = Decimal(1) / b
    h = d
    for n in range(1, 120):
        an = -Decimal(n) * (Decimal(n) - Decimal("0.5"))
        b += Decimal(2)
        d = an * d + b
        if abs(d) < Decimal("1e-30"):
            d = Decimal("1e-30")
        c = b + an / c
        if abs(c) < Decimal("1e-30"):
            c = Decimal("1e-30")
        d = Decimal(1) / d
        delta = d * c
        h *= delta
        if abs(delta - Decimal(1)) < Decimal("1e-50"):
            break
    return (-x2).exp() * x * h / _decimal_pi().sqrt()


def _decimal_normal_cdf(x: Decimal) -> Decimal:
    """Standard normal CDF Phi(x) computed strictly in 60-digit Decimal."""
    inv_sqrt2 = Decimal(1) / Decimal(2).sqrt()
    z = x * inv_sqrt2
    if z >= 0:
        if z <= Decimal("4.0"):
            return Decimal("0.5") * (Decimal(1) + _decimal_erf_series(z))
        return Decimal(1) - Decimal("0.5") * _decimal_erfc_cf(z)
    az = -z
    if az <= Decimal("4.0"):
        return Decimal("0.5") * (Decimal(1) - _decimal_erf_series(az))
    return Decimal("0.5") * _decimal_erfc_cf(az)


def _reorder_prob(prob: list[float]) -> list[float]:
    length = len(prob)
    reordered = list(prob)
    center = (length - 1) // 2
    reordered[0] = prob[center]
    for i in range(1, center + 1):
        reordered[2 * i - 1] = prob[center + i]
        reordered[2 * i] = prob[center - i]
    return reordered


def _steal_frequency(cdf: list[int], idx: int) -> None:
    best_freq = PROB_MAX + 1
    best_steal = -1
    for j in range(len(cdf) - 1):
        freq = cdf[j + 1] - cdf[j]
        if 2 <= freq < best_freq:
            best_freq = freq
            best_steal = j
    if best_steal < 0:
        raise RuntimeError("unable to normalize quantized CDF frequencies")
    if best_steal < idx:
        for j in range(best_steal + 1, idx + 1):
            cdf[j] -= 1
    else:
        for j in range(idx + 1, best_steal + 1):
            cdf[j] += 1


def pmf_to_quantized_cdf_exact(pmf: list[float]) -> list[int]:
    """Deterministic integer mirror of DCVC py_rans::pmf_to_quantized_cdf."""
    cdf = [0] + [int(max(0.0, p) * PROB_MAX + 0.5) for p in pmf]
    total = sum(cdf)
    if total <= 0:
        raise ValueError("PMF total mass must be positive")
    scaled = [(PROB_MAX * v) // total for v in cdf]
    running = 0
    for i, v in enumerate(scaled):
        running += v
        scaled[i] = running
    scaled[-1] = PROB_MAX
    for i in range(len(scaled) - 1):
        if scaled[i] + 1 > scaled[i + 1]:
            _steal_frequency(scaled, i)
    return scaled


def _decimal_scale_table() -> list[Decimal]:
    lo = SCALE_MIN.ln()
    hi = SCALE_MAX.ln()
    step = (hi - lo) / Decimal(SCALE_LEVEL - 1)
    return [(lo + step * Decimal(i)).exp() for i in range(SCALE_LEVEL)]


@lru_cache(maxsize=4)
def canonical_gaussian_cdf(max_val: int = MAX_ENTROPY_CODING_VALUE) -> tuple[np.ndarray, np.ndarray]:
    """Build canonical 128-row Gaussian int32 CDF table via 60-digit Decimal."""
    max_len = 2 * max_val + 1
    cdf_table = np.zeros((SCALE_LEVEL, max_len + 2), dtype="<i4")
    lengths = np.zeros((SCALE_LEVEL,), dtype="<i4")
    with localcontext() as ctx:
        ctx.prec = 60
        scales = _decimal_scale_table()
        for row_idx, scale in enumerate(scales):
            sym_range = max_val
            for candidate in range(max_val, 1, -1):
                if _decimal_normal_cdf(Decimal(candidate) / scale) > Decimal("0.999"):
                    sym_range = candidate
            pmf_len = 2 * sym_range + 1
            pmf = []
            for k in range(pmf_len):
                s = Decimal(k - sym_range)
                upper = _decimal_normal_cdf((s + Decimal("0.5")) / scale)
                lower = _decimal_normal_cdf((s - Decimal("0.5")) / scale)
                pmf.append(float(upper - lower))
            tail_low = _decimal_normal_cdf((Decimal(-sym_range) - Decimal("0.5")) / scale)
            tail = float(Decimal(2) * tail_low)
            quantized = pmf_to_quantized_cdf_exact(_reorder_prob(pmf + [tail]))
            cdf_table[row_idx, : len(quantized)] = quantized
            lengths[row_idx] = pmf_len + 2
    cdf_table.flags.writeable = False
    lengths.flags.writeable = False
    return cdf_table, lengths


def _softplus_f64(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def _sigmoid_f64(x: np.ndarray) -> np.ndarray:
    pos = x >= 0
    out = np.empty_like(x, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def _bit_estimator_prob_f64(x: np.ndarray, h: np.ndarray, b: np.ndarray, a: np.ndarray) -> np.ndarray:
    cur = x.astype(np.float64, copy=True)
    for layer in range(4):
        cur = cur * _softplus_f64(h[:, :, layer : layer + 1, None]) + b[:, :, layer : layer + 1, None]
        if layer != 3:
            cur = cur + np.tanh(cur) * np.tanh(a[:, :, layer : layer + 1, None])
    return _sigmoid_f64(cur)


def canonical_bit_estimator_cdf(
    h: np.ndarray,
    b: np.ndarray,
    a: np.ndarray,
    max_val: int = MAX_ENTROPY_CODING_VALUE,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate BitEstimator CDFs deterministically on CPU float64 from FP16-canonicalized weights."""
    h64 = np.asarray(h, dtype=np.float16).astype(np.float64)
    b64 = np.asarray(b, dtype=np.float16).astype(np.float64)
    a64 = np.asarray(a, dtype=np.float16).astype(np.float64)
    qp_num, channels = h64.shape[0], h64.shape[1]
    zeros = np.zeros((qp_num, channels, 1, 1), dtype=np.float64)
    sym_range = np.full((qp_num, channels, 1, 1), max_val, dtype=np.int32)
    for candidate in range(max_val, 1, -1):
        neg_p = _bit_estimator_prob_f64(zeros - candidate, h64, b64, a64)
        pos_p = _bit_estimator_prob_f64(zeros + candidate, h64, b64, a64)
        sym_range = np.where((neg_p < 0.001) & (pos_p > 0.999), candidate, sym_range)
    pmf_len = (sym_range * 2 + 1).reshape(-1)
    max_len = 2 * max_val + 1
    samples = np.arange(max_len, dtype=np.float64)[None, None, None, :] - sym_range.astype(np.float64)
    lower = _bit_estimator_prob_f64(samples - 0.5, h64, b64, a64)
    upper = _bit_estimator_prob_f64(samples + 0.5, h64, b64, a64)
    pmf = (upper - lower)[:, :, 0, :].reshape(-1, max_len)
    upper_end = _bit_estimator_prob_f64(sym_range.astype(np.float64), h64, b64, a64)
    tail = (lower[:, :, 0, :1] + (1.0 - upper_end[:, :, 0, -1:])).reshape(-1)
    cdf_table = np.zeros((len(pmf_len), max_len + 2), dtype="<i4")
    for row_idx in range(len(pmf_len)):
        length = int(pmf_len[row_idx])
        row_prob = pmf[row_idx, :length].tolist() + [float(tail[row_idx])]
        quantized = pmf_to_quantized_cdf_exact(_reorder_prob(row_prob))
        cdf_table[row_idx, : len(quantized)] = quantized
    lengths = (pmf_len + 2).astype("<i4")
    return cdf_table, lengths


@lru_cache(maxsize=2)
def wsilu_lut_q2_13() -> np.ndarray:
    """Global 128 KB Q2.13 WSiLU LUT for u in [-4.0, 4.0)."""
    table = np.empty(65536, dtype="<i2")
    with localcontext() as ctx:
        ctx.prec = 50
        step = Decimal(4) / Decimal(1 << 13)
        for idx, raw in enumerate(range(INT16_MIN, INT16_MAX + 1)):
            scaled = Decimal(raw) / (Decimal(1) + (-step * Decimal(raw)).exp())
            table[idx] = int(scaled.to_integral_value(rounding=ROUND_HALF_EVEN))
    table.flags.writeable = False
    return table


@lru_cache(maxsize=16)
def scale_lut_u8(scale_bits: int) -> np.ndarray:
    """64 KB int16->uint8 LUT mapping fixed-point scales directly to Gaussian CDF index [0..127]."""
    if not 0 <= scale_bits <= 15:
        raise ValueError("scale_bits must be in [0, 15]")
    table = np.empty(65536, dtype=np.uint8)
    with localcontext() as ctx:
        ctx.prec = 50
        log_min = SCALE_MIN.ln()
        log_max = SCALE_MAX.ln()
        log_step_recip = Decimal(SCALE_LEVEL - 1) / (log_max - log_min)
        denom = Decimal(1 << scale_bits)
        for u16 in range(65536):
            signed = u16 - 65536 if u16 >= 32768 else u16
            val = Decimal(signed) / denom
            if val <= SCALE_MIN:
                table[u16] = 0
            elif val >= SCALE_MAX:
                table[u16] = SCALE_LEVEL - 1
            else:
                mapped = (val.ln() - log_min) * log_step_recip
                idx = int(mapped)
                table[u16] = min(SCALE_LEVEL - 1, max(0, idx))
    table.flags.writeable = False
    return table


def skip_threshold_int(skip_threshold: float, scale_bits: int) -> int:
    """Canonical integer threshold matching `scale > skip_threshold` for int16 scales."""
    with localcontext() as ctx:
        ctx.prec = 50
        scaled = Decimal(str(skip_threshold)) * Decimal(1 << scale_bits)
        return int(scaled.to_integral_value(rounding=ROUND_HALF_EVEN))


def fold_dcb_bias_cpu(
    dc2_bias: np.ndarray,
    dc3_weight: np.ndarray,
    dc3_bias: np.ndarray,
) -> np.ndarray:
    """Deterministically fold depthwise bias into dc.3.bias on CPU float64."""
    w = np.asarray(dc3_weight, dtype=np.float64)
    if w.ndim == 4:
        w = w[:, :, 0, 0]
    b2 = np.asarray(dc2_bias, dtype=np.float64).reshape(1, -1)
    b3 = np.asarray(dc3_bias, dtype=np.float64).reshape(-1)
    # Deterministic non-BLAS sum avoids OpenBLAS thread spikes and cross-BLAS ULP drift.
    return np.sum(w * b2, axis=1) + b3


def quantize_conv_weights_cpu(
    weight: np.ndarray,
    bias: np.ndarray | None,
    input_group_bits: list[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Quantize a Conv2d weight/bias on CPU float64 with per-output-channel shifts.

    `input_group_bits` is a list of `(channels, frac_bits)` segments matching the
    concatenated input channel order. Different input segments are absorbed into
    the weights relative to `b_in_ref = max(frac_bits)`.
    """
    w64 = np.asarray(weight, dtype=np.float64)
    cout = w64.shape[0]
    b_in_ref = max(bits for _, bits in input_group_bits)
    scaled = w64.copy()
    offset = 0
    for ch, bits in input_group_bits:
        if bits != b_in_ref:
            scaled[:, offset : offset + ch] *= float(1 << (b_in_ref - bits))
        offset += ch
    if offset != w64.shape[1]:
        raise ValueError(f"input channel segments sum to {offset}, expected {w64.shape[1]}")
    flat = scaled.reshape(cout, -1)
    max_abs = np.max(np.abs(flat), axis=1)
    shifts = np.empty(cout, dtype=np.uint8)
    w_int16 = np.empty_like(scaled, dtype=np.int16)
    b64 = np.zeros(cout, dtype=np.float64) if bias is None else np.asarray(bias, dtype=np.float64)
    b_int64 = np.empty(cout, dtype=np.int64)
    for c in range(cout):
        peak = float(max_abs[c])
        bw = 15 if peak < 1e-12 else math.floor(math.log2(INT16_MAX / peak))
        bw = max(0, min(20, bw))
        shifts[c] = bw
        q_w = np.rint(scaled[c] * float(1 << bw))
        w_int16[c] = np.clip(q_w, INT16_MIN, INT16_MAX).astype(np.int16)
        b_int64[c] = round(float(b64[c]) * float(1 << (b_in_ref + bw)))
    return w_int16, shifts, b_int64, b_in_ref
