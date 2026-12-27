"""Unit tests for Stage-3 BI-CR-L8 coarse-quantized reference + 1-bit binary refinement."""

from __future__ import annotations

import numpy as np

from sumi.backends.coarse_refine import build_coarse_refine_tables


def test_coarse_refine_tables_analytical_invariants() -> None:
    t = build_coarse_refine_tables()

    assert t.coarse_cdfs.shape == (128, 131)
    assert t.coarse_cdfs.dtype == np.int32
    assert t.coarse_sizes.shape == (128,)
    assert t.coarse_sizes.dtype == np.int32
    assert np.all(t.coarse_sizes == 131)

    # Every CDF starts at 0, ends at 65536, and has strictly positive frequencies >= 1
    assert np.all(t.coarse_cdfs[:, 0] == 0)
    assert np.all(t.coarse_cdfs[:, -1] == 65536)
    freqs = np.diff(t.coarse_cdfs, axis=1)
    assert np.all(freqs >= 1)
    assert np.all(freqs.sum(axis=1) == 65536)

    # Conditional binary frequencies strictly inside [1, 65535]
    assert t.bin_freq0.shape == (128, 128)
    assert t.bin_freq0.dtype == np.uint16
    assert int(t.bin_freq0.min()) >= 1
    assert int(t.bin_freq0.max()) <= 65535

    # Exact symmetry: at qc=0 (pair {0, +1}), P(s=0) > P(s=1) -> freq0 > 32768
    assert np.all(t.bin_freq0[:, 64] > 32768)
    # At qc=-1 (pair {-2, -1}), P(s=-1) > P(s=-2) -> freq0 < 32768
    assert np.all(t.bin_freq0[:, 63] < 32768)


def test_mmse_fp16_lut_exact_q7_and_idempotency() -> None:
    t = build_coarse_refine_tables()
    assert t.mmse_fp16.shape == (128, 128)
    assert t.mmse_fp16.dtype == np.float16
    assert t.mmse_u16.shape == (128, 128)
    assert t.mmse_u16.dtype == np.uint16
    assert np.array_equal(t.mmse_fp16.view(np.uint16), t.mmse_u16)

    qcs = np.arange(-64, 64, dtype=np.int32)[None, :]
    mmse_f32 = t.mmse_fp16.astype(np.float32)

    # 100% idempotency: floor(mmse_fp16) >> 1 == qc for all 16,384 entries
    rec_qc = np.floor(mmse_f32).astype(np.int32) >> 1
    assert np.array_equal(rec_qc, np.broadcast_to(qcs, rec_qc.shape))

    # Every entry is bounded inside [2*qc, 2*qc + 1)
    assert np.all(mmse_f32 >= 2.0 * qcs)
    assert np.all(mmse_f32 < 2.0 * qcs + 1.0)

    # Exact bijection on full int8 domain s in [-128, 127]
    s = np.arange(-128, 128, dtype=np.int32)
    qc = s >> 1
    rem = s - 2 * qc
    assert int(qc.min()) == -64 and int(qc.max()) == 63
    assert set(rem.tolist()) == {0, 1}
    assert np.array_equal(2 * qc + rem, s)


def test_coarse_refine_tables_determinism_and_custom_scales() -> None:
    t1 = build_coarse_refine_tables()
    t2 = build_coarse_refine_tables()
    assert np.array_equal(t1.coarse_cdfs, t2.coarse_cdfs)
    assert np.array_equal(t1.bin_freq0, t2.bin_freq0)
    assert np.array_equal(t1.mmse_u16, t2.mmse_u16)

    small_scales = np.array([0.11, 0.5, 2.0, 16.0], dtype=np.float64)
    ts = build_coarse_refine_tables(small_scales)
    assert ts.coarse_cdfs.shape == (4, 131)
    assert ts.bin_freq0.shape == (4, 128)
    assert ts.mmse_fp16.shape == (4, 128)
    assert np.all(ts.coarse_cdfs[:, -1] == 65536)
