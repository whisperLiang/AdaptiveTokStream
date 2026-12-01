"""Fixed-point prototype for the first divergent DCVC-UF operator."""

from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from functools import lru_cache

import numpy as np

INT16_MIN, INT16_MAX = -32768, 32767
# Each CUDA limb GEMM accumulates products of signed int8 values into int32.
MAX_CHANNELS = (2**31 - 1) // (128 * 128)


@dataclass(frozen=True, slots=True)
class WSiLUSpec:
    input_bits: int
    weight_bits: int
    activation_bits: int

    def __post_init__(self) -> None:
        if not all(0 <= v <= 24 for v in (self.input_bits, self.weight_bits, self.activation_bits)) or self.shift < 0:
            raise ValueError("invalid fixed-point binary scales")

    @property
    def shift(self) -> int:
        return self.input_bits + self.weight_bits - self.activation_bits


def round_shift(values, shift: int):
    """Signed right shift with nearest-even rounding on either NumPy or CUDA tensors."""
    if shift == 0:
        return values
    quotient = values >> shift
    remainder = values - (quotient << shift)
    half = 1 << (shift - 1)
    return quotient + ((remainder > half) | ((remainder == half) & ((quotient & 1) != 0)))


@lru_cache(maxsize=8)
def integer_lut(fraction_bits: int) -> np.ndarray:
    """Signed little-endian WSiLU LUT. Generate before inference and hash the complete table."""
    if not 0 <= fraction_bits <= 24:
        raise ValueError("invalid WSiLU LUT scale")
    result = np.empty(65536, dtype="<i2")
    with localcontext() as context:
        context.prec = 50
        four = Decimal(4) / Decimal(1 << fraction_bits)
        for index, value in enumerate(range(INT16_MIN, INT16_MAX + 1)):
            scaled = Decimal(value) / (1 + (-four * value).exp())
            result[index] = int(scaled.to_integral_value(rounding=ROUND_HALF_EVEN))
    result.flags.writeable = False
    return result


def _check(x: np.ndarray, weights: np.ndarray, bias: np.ndarray) -> None:
    if x.ndim != 2 or weights.ndim != 2 or x.shape[1] != weights.shape[1] or min(*x.shape, *weights.shape) < 1:
        raise ValueError("expected nonempty samples and weights with shared input channels")
    if x.dtype != np.int16 or weights.dtype != np.int16 or bias.dtype != np.int64 or bias.shape != (len(weights),):
        raise ValueError("the fixed-point operator requires int16 samples and weights and int64 channel biases")
    channels = x.shape[1]
    max_bias = np.iinfo(np.int64).max - channels * (32768 * 32768)
    if channels > MAX_CHANNELS or np.any((bias < -max_bias) | (bias > max_bias)):
        raise ValueError("fixed-point accumulator would exceed the signed integer safety bound")


def cpu_w_silu(x: np.ndarray, weights: np.ndarray, bias: np.ndarray, spec: WSiLUSpec) -> np.ndarray:
    _check(x, weights, bias)
    convolved = x.astype(np.int64) @ weights.astype(np.int64).T + bias
    indexes = round_shift(convolved, spec.shift).clip(INT16_MIN, INT16_MAX) - INT16_MIN
    return integer_lut(spec.activation_bits)[indexes]


def _signed_limbs(values, torch):
    values = values.to(torch.int32)
    return (values >> 8).to(torch.int8), ((values & 255) - 128).to(torch.int8)


def _cuda_dot(left, right, torch):
    # CUDA's int8 matrix product requires aligned dimensions and at least 17 rows.
    m, k = left.shape
    n = right.shape[0]
    padded_m, padded_n, padded_k = (max(24, (m + 7) & -8), (n + 7) & -8, (k + 7) & -8)
    pad = torch.nn.functional.pad
    a = pad(left, (0, padded_k - k, 0, padded_m - m))
    b = pad(right, (0, padded_k - k, 0, padded_n - n))
    return torch._int_mm(a, b.T)[:m, :n].to(torch.int64)


def _cuda_accumulate(x, weights, torch):
    high_x, low_x = _signed_limbs(x, torch)
    high_w, low_w = _signed_limbs(weights, torch)
    high = _cuda_dot(high_x, high_w, torch)
    cross = _cuda_dot(high_x, low_w, torch) + _cuda_dot(low_x, high_w, torch)
    low = _cuda_dot(low_x, low_w, torch)
    # Signed low limbs represent the unsigned low byte minus 128.
    correction = (high_x.sum(dim=1)[:, None] + high_w.sum(dim=1)) * 32768
    correction += (low_x.sum(dim=1)[:, None] + low_w.sum(dim=1)) * 128 + x.shape[1] * 16384
    return (high << 16) + (cross << 8) + low + correction


class CudaWSiLU:
    """Run the same integer operator with real CUDA int8 matrix products and int64 sums."""

    def __init__(self, x: np.ndarray, weights: np.ndarray, bias: np.ndarray, spec: WSiLUSpec):
        import torch

        _check(x, weights, bias)
        self.torch, self.spec = torch, spec
        self.x, self.weights, self.bias = (torch.from_numpy(np.array(v)).cuda() for v in (x, weights, bias))
        self.table = torch.from_numpy(integer_lut(spec.activation_bits).copy()).cuda()

    def run(self):
        convolved = _cuda_accumulate(self.x, self.weights, self.torch) + self.bias
        indexes = round_shift(convolved, self.spec.shift).clamp(INT16_MIN, INT16_MAX) - INT16_MIN
        return self.table[indexes]
