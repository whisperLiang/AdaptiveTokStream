"""Unit tests for Swift NSDI'22 faithful restoration (CABAC, causal context, waterfill)."""

from __future__ import annotations

import numpy as np
import pytest

from benchmarks.baselines.abr import SegmentManifest, SegmentRep, simulate_vod_abr
from benchmarks.baselines.swift_cabac import BinaryCABACCoder
from adaptivetokstream.network import BandwidthTrace


def test_binary_cabac_python_c_parity_and_entropy_bound():
    rng = np.random.default_rng(12345)
    py_coder = BinaryCABACCoder(use_c=False)
    c_coder = BinaryCABACCoder(use_c=True)

    for n in (1, 7, 64, 8160, 130560):
        probs = np.clip(rng.beta(0.6, 2.2, size=n), 1e-3, 1.0 - 1e-3)
        bits = (rng.random(n) < probs).astype(np.uint8)

        enc_py = py_coder.encode_bits(bits, probs)
        enc_c = c_coder.encode_bits(bits, probs)
        assert enc_py == enc_c

        dec_py = py_coder.decode_bits(enc_py, probs)
        dec_c = c_coder.decode_bits(enc_c, probs)
        assert np.array_equal(dec_py, bits)
        assert np.array_equal(dec_c, bits)

        if n >= 8160:
            shannon_bits = float(np.sum(
                -(bits * np.log2(probs) + (1.0 - bits) * np.log2(1.0 - probs))
            ))
            shannon_bytes = shannon_bits / 8.0
            assert len(enc_c) <= shannon_bytes * 1.01 + 16.0


def test_binary_context_model_strict_causality_and_roundtrip():
    torch = pytest.importorskip("torch")
    from benchmarks.baselines.swift_cabac import BinaryContextModel

    torch.manual_seed(7)
    model = BinaryContextModel(channels=8, max_iters=4, hidden=16).eval()
    prev_ctx = torch.rand(1, 8, 6, 8)
    b_hard = (torch.rand(1, 8, 6, 8) > 0.7).float()

    b_perturbed = b_hard.clone()
    ys = torch.arange(6)[:, None]
    xs = torch.arange(8)[None, :]
    m1 = ((ys + xs) & 1) == 1
    b_perturbed[:, :, m1] = 1.0 - b_perturbed[:, :, m1]
    b_perturbed[:, 4:, ~m1] = 1.0 - b_perturbed[:, 4:, ~m1]

    p_orig = model.forward_probs(b_hard, prev_ctx, iter_idx=1)
    p_pert = model.forward_probs(b_perturbed, prev_ctx, iter_idx=1)
    assert torch.allclose(p_orig[:, :4, ~m1], p_pert[:, :4, ~m1], atol=1e-6)

    coder = BinaryCABACCoder(use_c=True)
    payload = model.encode_layer(b_hard, prev_ctx, iter_idx=1, coder=coder, verify=True)
    decoded = model.decode_layer(payload, prev_ctx, iter_idx=1, height=6, width=8, coder=coder)
    assert torch.equal(decoded.to(torch.uint8), b_hard.to(torch.uint8))


def _toy_layered_segments(count: int = 5, dur_s: float = 2.0) -> list[SegmentManifest]:
    segs = []
    mbps_tiers = (1.0, 2.5, 5.0, 8.0, 11.5, 15.0)
    psnrs = (31.5, 33.0, 34.4, 35.5, 36.2, 36.7)
    for idx in range(count):
        reps = tuple(
            SegmentRep(
                level=lvl,
                bytes=int(mbps * 1e6 / 8.0 * dur_s),
                psnr_db=psnr,
                lpips=0.25 - 0.02 * lvl,
                dists=0.14 - 0.01 * lvl,
                ms_ssim=0.92 + 0.01 * lvl,
                utility=psnr,
            )
            for lvl, (mbps, psnr) in enumerate(zip(mbps_tiers, psnrs))
        )
        segs.append(SegmentManifest(index=idx, duration_s=dur_s, frames=int(round(dur_s * 30)), reps=reps))
    return segs


def test_swift_waterfill_on_2s_segments():
    segs = _toy_layered_segments(count=5, dur_s=2.0)
    trace = BandwidthTrace([0.0, 30.0], [6.0, 6.0])

    res_wf = simulate_vod_abr(
        segs, trace, strategy="swift_waterfill", rtt_ms=40.0, buffer_max_s=16.0, init_buffer_s=2.0,
    )
    assert res_wf["stall_seconds"] == 0.0
    assert res_wf["upgraded_segments"] > 0
    assert res_wf["actual_displayed_quality"]["mean_frame_psnr"] > 33.5
    assert res_wf["mean_quality_change_db"] <= 1.05

    segs12 = _toy_layered_segments(count=12, dur_s=2.0)
    res_wf12 = simulate_vod_abr(
        segs12, trace, strategy="swift_waterfill", rtt_ms=40.0, buffer_max_s=16.0, init_buffer_s=2.0,
    )
    assert res_wf12["stall_seconds"] == 0.0
    assert res_wf12["mean_quality_change_db"] < 0.5
