"""Unit tests for faithful NSDI'24 GRACE WebRTC/UDP integration."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")
from benchmarks.baselines import grace_webrtc as gw


def test_reversible_permutation_is_exact_bijection() -> None:
    for n in (1, 17, 1024, 4096, 65536, 123457):
        for fid in (0, 1, 7, 299):
            perm = gw.reversible_permutation(fid, n, salt=1)
            assert perm.shape == (n,)
            assert perm.dtype == np.int64
            assert np.array_equal(np.sort(perm), np.arange(n, dtype=np.int64))
            if n > 10:
                perm2 = gw.reversible_permutation(fid, n, salt=2)
                assert not np.array_equal(perm, perm2)


def test_mask_128_pack_unpack_roundtrip() -> None:
    for mask in (0, 1, (1 << 64) - 1, 1 << 64, (1 << 127) | (1 << 73) | 0xA5A5, (1 << 128) - 1):
        lo, hi = gw._pack_mask_128(mask)
        assert gw._unpack_mask_128(lo, hi) == mask


def test_select_grace_model_monotonic() -> None:
    rates = [0.3e6, 0.8e6, 1.8e6, 3.2e6, 5.0e6, 9.0e6, 15.0e6, 30.0e6, 50.0e6]
    chosen = [gw._select_grace_model(r, content_scale=1.0) for r in rates]
    assert chosen == sorted(chosen)
    assert chosen[0] == 0
    assert chosen[-1] == len(gw.GRACE_LADDER) - 1


def _make_synthetic_entropy_bank() -> gw.GraceEntropyBank:
    """Build a valid GraceEntropyBank purely on CPU using Laplace CDFs for mv/z/res."""
    gw._ensure_grace_imports()
    res_cdfs, res_sizes, res_ent = gw._build_laplace_zigzag_cdfs()
    # Use a realistic Laplace scale (sigma=1.2) for mv and z channels
    mv_cdfs = np.repeat(res_cdfs[24:25], gw.MV_CHANNELS, axis=0)
    mv_sizes = np.repeat(res_sizes[24:25], gw.MV_CHANNELS, axis=0)
    mv_ent = np.repeat(res_ent[24:25], gw.MV_CHANNELS, axis=0)
    z_cdfs = np.repeat(res_cdfs[20:21], gw.Z_CHANNELS, axis=0)
    z_sizes = np.repeat(res_sizes[20:21], gw.Z_CHANNELS, axis=0)
    return gw.GraceEntropyBank(mv_cdfs, mv_sizes, mv_ent, z_cdfs, z_sizes, res_cdfs, res_sizes, res_ent)


def test_grace_entropy_bank_bit_exact_and_resync_mask_parity() -> None:
    try:
        gw._ensure_grace_imports()
    except ImportError:
        pytest.skip("pht_entropy_native / MLCodec_extensions_cpp not available in this venv")

    ebank = _make_synthetic_entropy_bank()
    rng = np.random.default_rng(20261217)
    h_mv, w_mv = 17, 30
    h_z, w_z = 17, 30
    h_r, w_r = 34, 60

    mv = np.clip(np.rint(rng.laplace(0.0, 1.2, size=(1, gw.MV_CHANNELS, h_mv, w_mv))), -120, 120).astype(np.float32)
    # Inject a few large-magnitude escape symbols (>63) to verify full int8 [-127, 127] coding
    mv[0, 0, 0, 0] = 95.0
    mv[0, 1, 0, 1] = -102.0
    z = np.clip(np.rint(rng.laplace(0.0, 0.8, size=(1, gw.Z_CHANNELS, h_z, w_z))), -120, 120).astype(np.float32)
    sigma = np.where(rng.random((1, 96, h_r, w_r)) < 0.25, rng.uniform(0.05, 3.0, size=(1, 96, h_r, w_r)), 0.01).astype(
        np.float32
    )
    res = np.where(
        sigma >= gw.RES_SKIP_SIGMA,
        np.clip(np.rint(rng.laplace(0.0, np.maximum(sigma, 0.05))), -120, 120),
        0.0,
    ).astype(np.float32)

    fid = 42
    z_bytes, mv_slices, res_slices = ebank.encode_frame_packets(fid, mv, z, res, sigma, target_slice_bytes=900)
    assert len(z_bytes) > 0
    assert len(mv_slices) >= 2
    assert len(res_slices) >= 2
    assert max(len(s) for s in mv_slices) <= gw._MAX_SLICE_BYTES
    assert max(len(s) for s in res_slices) <= gw._MAX_SLICE_BYTES

    # 1. Exact 0%-loss lossless round-trip
    z_dec = ebank.decode_z(z_bytes, h_z, w_z)
    assert np.array_equal(z_dec, z)
    mv_dec = ebank.decode_mv_subset(fid, h_mv, w_mv, len(mv_slices), dict(enumerate(mv_slices)))
    assert np.array_equal(mv_dec, mv)
    res_dec = ebank.decode_res_subset(fid, sigma, len(res_slices), dict(enumerate(res_slices)))
    assert np.array_equal(res_dec, res)

    # 2. Exact parity between Receiver partial decode & Sender Fast Resync mask under ~30% packet loss
    mv_keep = {i: s for i, s in enumerate(mv_slices) if i % 3 != 1}
    res_keep = {i: s for i, s in enumerate(res_slices) if i % 3 != 2}
    mv_mask = sum(1 << i for i in mv_keep)
    res_mask = sum(1 << i for i in res_keep)

    rx_mv_partial = ebank.decode_mv_subset(fid, h_mv, w_mv, len(mv_slices), mv_keep)
    tx_mv_resync = gw.GraceEntropyBank.mask_latent_by_packet_bits(fid, mv, len(mv_slices), mv_mask, salt=1)
    assert np.array_equal(rx_mv_partial, tx_mv_resync)

    active_pos = np.flatnonzero(sigma.reshape(-1) >= gw.RES_SKIP_SIGMA)
    rx_res_partial = ebank.decode_res_subset(fid, sigma, len(res_slices), res_keep)
    tx_res_resync = gw.GraceEntropyBank.mask_latent_by_packet_bits(
        fid, res, len(res_slices), res_mask, salt=2, active_pos=active_pos
    )
    assert np.array_equal(rx_res_partial, tx_res_resync)
