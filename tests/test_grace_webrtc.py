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
    chosen_720 = [gw._select_grace_model(r, content_scale=1.0, res_idx=1) for r in rates]
    assert chosen_720 == sorted(chosen_720)
    assert chosen_720[0] == 0
    assert chosen_720[-1] == len(gw.GRACE_LADDER) - 1


def test_update_resolution_tier_overflow_fallback_and_recovery() -> None:
    # Stay at native 720p on normal/high bandwidth links
    assert gw._update_resolution_tier(1, 3.0, 0.65, 0, 2.0, 0.0, queued_bytes=0, overusing=False, adaptive_resolution=True) == 1
    # Drop 720p -> 540p only when bandwidth < 0.92 * min_720p_mbps with congestion/queue
    assert gw._update_resolution_tier(1, 0.50, 0.80, 0, 2.0, 0.0, queued_bytes=8192, overusing=True, adaptive_resolution=True) == 2
    # Recover 540p -> 720p once bandwidth rebounds above 1.15 * min_720p_mbps without congestion
    assert gw._update_resolution_tier(2, 1.20, 0.80, 0, 2.0, 0.0, queued_bytes=1024, overusing=False, adaptive_resolution=True) == 1
    # Drop 540p -> 360p only when even 540p m=64 overflows
    assert gw._update_resolution_tier(2, 0.25, 0.80, 0, 2.0, 0.0, queued_bytes=8192, overusing=True, adaptive_resolution=True) == 3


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

    # 3. Compact int8/uint8 encode/decode/resync path matches full float32 path bit-for-bit
    mv_hwc_i8 = np.ascontiguousarray(mv[0].transpose(1, 2, 0).astype(np.int8))
    z_nhwc_i8 = np.ascontiguousarray(z.transpose(0, 2, 3, 1).astype(np.int8)).reshape(-1)
    res_act_i8 = res.reshape(-1)[active_pos].astype(np.int8)
    res_act_sidx = ebank.quantize_sigma_indices(sigma.reshape(-1)[active_pos])
    zc, mvc, resc = ebank.encode_frame_packets_compact(
        fid, mv_hwc_i8, z_nhwc_i8, res_act_i8, res_act_sidx, target_slice_bytes=900
    )
    z_dec_i8 = ebank.decode_z_i8(zc, h_z, w_z)
    assert np.array_equal(z_dec_i8.transpose(2, 0, 1)[None].astype(np.float32), z)
    mv_keep_c = {i: s for i, s in enumerate(mvc) if i % 3 != 1}
    res_keep_c = {i: s for i, s in enumerate(resc) if i % 3 != 2}
    mv_mask_c = sum(1 << i for i in mv_keep_c)
    res_mask_c = sum(1 << i for i in res_keep_c)
    assert np.array_equal(
        ebank.decode_mv_subset_i8(fid, h_mv, w_mv, len(mvc), mv_keep_c),
        gw.GraceEntropyBank.mask_mv_hwc_i8(fid, mv_hwc_i8, len(mvc), mv_mask_c),
    )
    assert np.array_equal(
        ebank.decode_res_subset_compact(fid, res_act_sidx, len(resc), res_keep_c),
        gw.GraceEntropyBank.mask_res_act_i8(fid, res_act_i8, len(resc), res_mask_c),
    )


def test_model_res_packing_and_dims() -> None:
    for res_idx in range(len(gw.GRACE_RES_TIERS)):
        w_c, h_c, w_pad, h_pad = gw._dims_for_res(1920, 1080, res_idx)
        assert w_pad % 64 == 0 and h_pad % 64 == 0
        for sf in (0.25, 0.5, 1.0):
            assert int(round(h_pad * sf)) % 16 == 0
            assert int(round(w_pad * sf)) % 16 == 0
        for mid in range(len(gw.GRACE_LADDER)):
            packed = gw._pack_model_res(mid, res_idx)
            if res_idx == 0:
                assert packed == mid
            assert gw._unpack_model_res(packed) == (mid, res_idx)


def test_crop_tensor_non_mutating_and_resample() -> None:
    import torch

    t = torch.linspace(0.0, 1.0, 1 * 3 * 128 * 192, dtype=torch.float32).reshape(1, 3, 128, 192)
    t_before = t.clone()
    out_same = gw.crop_tensor_to_u8(t, 120, 180)
    assert out_same.shape == (3, 120, 180)
    assert torch.equal(t, t_before), "crop_tensor_to_u8 must never mutate FP32 inputs in-place"
    out_up = gw.crop_tensor_to_u8(t, 120, 180, out_hw=(240, 360))
    assert out_up.shape == (3, 240, 360)

    resamp = gw._resample_ref_pad(t.half(), 120, 180, 180, 270)
    assert resamp.shape == (1, 3, 192, 320)
    assert resamp.dtype == torch.float16
    assert float(resamp.min()) >= 0.0 and float(resamp.max()) <= 1.0


def test_spaced_z_schedule_separates_replicas() -> None:
    z_chunks = [b"z0"]
    mv = [b"m0", b"m1", b"m2"]
    res = [b"r0", b"r1", b"r2", b"r3", b"r4"]
    sched3 = gw._build_spaced_z_schedule(z_chunks, 3, mv, res)
    z_positions = [i for i, item in enumerate(sched3) if item[0] == gw._GKIND_Z]
    assert len(z_positions) == 3
    assert z_positions[0] == 0
    assert z_positions[-1] == len(sched3) - 1
    assert z_positions[1] - z_positions[0] >= 3
    assert z_positions[2] - z_positions[1] >= 3


def test_clean_x264_idr_no_vbv_starvation() -> None:
    import torch

    # Textured gradient frame to verify repeated IDR calls stay >32 dB PSNR (never VBV-starved)
    yy, xx = np.mgrid[0:720, 0:1280]
    img = np.stack(
        [
            ((xx * 255) // 1280).astype(np.uint8),
            ((yy * 255) // 720).astype(np.uint8),
            (((xx + yy) * 127) // 2000).astype(np.uint8),
        ],
        axis=0,
    )
    dev = torch.device("cpu")
    for _ in range(3):
        raw_i, dec_i = gw._encode_clean_x264_idr(img, 1280, 720, 30, 2_000_000, dev)
        assert len(raw_i) > 2_000
        assert dec_i.shape == (3, 720, 1280)
        mse = float(np.mean((img.astype(np.float64) - dec_i.astype(np.float64)) ** 2))
        psnr = 10.0 * np.log10((255.0**2) / max(mse, 1e-9))
        assert psnr > 32.0, f"x264 IDR PSNR collapsed to {psnr:.2f} dB"


def test_gpu_sigma_extract_and_compact_roundtrip_parity() -> None:
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    rng = np.random.default_rng(12345)
    sigma_np = np.where(
        rng.random((1, 96, 48, 80)) < 0.15,
        rng.uniform(0.025, 25.0, size=(1, 96, 48, 80)),
        0.01,
    ).astype(np.float32)
    sigma_t = torch.from_numpy(sigma_np).to("cuda:0")
    _idx, pos_gpu, sidx_gpu = gw.GraceModelBank._extract_active_sidx_gpu(sigma_t)
    pos_cpu = np.flatnonzero(sigma_np.reshape(-1) >= gw.RES_SKIP_SIGMA).astype(np.int32)
    sidx_cpu = gw.GraceEntropyBank.quantize_sigma_indices(sigma_np.reshape(-1)[pos_cpu])
    assert np.array_equal(pos_gpu, pos_cpu)
    assert np.array_equal(sidx_gpu, sidx_cpu)


def test_grace_lite_1080p_bit_exact_tx_rx_parity() -> None:
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    bank = gw.GraceModelBank("cuda:0", compile_models=False, fast_cudnn=False, variant="lite")
    assert len(bank.ladder) == len(gw.GRACE_LITE_LADDER)
    assert not bank.use_warpnet
    # Verify monotonic selection on native 1080p GRACE-Lite ladder
    rates = [0.2e6, 0.7e6, 1.0e6, 1.6e6, 3.5e6, 6.0e6, 10.0e6, 35.0e6]
    chosen = [
        gw._select_grace_model(
            r, 1.0, res_idx=0, allowed_models=bank.allowed_models(0), nominal_mbps_fn=bank.nominal_mbps
        )
        for r in rates
    ]
    assert chosen == sorted(chosen)
    assert chosen[0] == 0
    assert chosen[-1] == len(bank.ladder) - 1

    # Verify TX encode_p_compact recon == RX decode_p_compact bit-for-bit across q=8.0 (idx=0) and q=1.0 (idx=9)
    rng = np.random.default_rng(7)
    ref = gw.pad_rgb_u8_to_mod64(rng.integers(0, 256, (3, 1080, 1920), dtype=np.uint8), bank.device, half=True)
    cur = gw.pad_rgb_u8_to_mod64(rng.integers(0, 256, (3, 1080, 1920), dtype=np.uint8), bank.device, half=True)
    for idx in (0, 3, 9):
        mv_i8, z_i8, act_pos, res_act_i8, sidx, tx_recon = bank.encode_p_compact(idx, cur, ref)
        rx_recon = bank.decode_p_compact(idx, ref, mv_i8, act_pos, res_act_i8)
        assert torch.equal(tx_recon, rx_recon), f"TX/RX mismatch on GRACE-Lite idx={idx}"
