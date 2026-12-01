import numpy as np
import pytest

from scripts.drec_operator import WSiLUSpec, cpu_w_silu, integer_lut, round_shift


def test_division_rounds_even_for_positive_and_negative_ties():
    data = np.arange(-7, 8, dtype=np.int64)
    np.testing.assert_array_equal(round_shift(data, 1), [-4, -3, -2, -2, -2, -1, 0, 0, 0, 1, 2, 2, 2, 3, 4])


def test_cpu_accumulates_without_int32_overflow_then_saturates():
    spec = WSiLUSpec(input_bits=0, weight_bits=0, activation_bits=0)
    x = np.full((1, 4), 32767, dtype=np.int16)
    weights = np.array([[32767] * 4, [-32768] * 4], dtype=np.int16)
    bias = np.zeros(2, dtype=np.int64)
    np.testing.assert_array_equal(cpu_w_silu(x, weights, bias, spec), [[32767, 0]])
    bias[0] = np.iinfo(np.int64).max
    with pytest.raises(ValueError, match="accumulator"):
        cpu_w_silu(x, weights, bias, spec)


def test_integer_lut_is_signed_and_immutable():
    table = integer_lut(4)
    assert table.dtype == np.dtype("<i2") and table.shape == (65536,)
    assert table[32768] == 0
    assert table[32768 + 16] == 16
    assert table[32768 - 4] == -1
    assert not table.flags.writeable
