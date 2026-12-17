"""Unit tests for faithful MAE-NSDI-26 Trendline, 60 ms BWE, AIMD, and adaptive VBV x264 logic."""

from __future__ import annotations

import numpy as np

from benchmarks.baselines.realtime_traditional import (
    _BW_NORMAL,
    _BW_OVERUSING,
    _BW_UNDERUSING,
    MaeAimdRateController,
    MaeShortWindowBitrateEstimator,
    MaeTrendlineEstimator,
    _create_encoder,
)


def test_mae_trendline_steady_overuse_and_recovery() -> None:
    est = MaeTrendlineEstimator()
    # 1) Steady 0-queue link for 300 ms (30 groups @ 10 ms)
    for i in range(30):
        t_ms = i * 10.0
        est.observe_packet(int(t_ms * 1000) + 1000, t_ms / 1000.0)
    assert est.hypothesis == _BW_NORMAL
    assert est.hypothesis_aggressive == 1.0

    # 2) Queue ramp-up: +2.5 ms extra delay per 10 ms group over 250 ms
    max_agg = 1.0
    saw_overuse = False
    arr_ms = 290.0
    for i in range(30, 55):
        send_ms = i * 10.0
        arr_ms += 12.5
        est.observe_packet(int(send_ms * 1000) + 1000, arr_ms / 1000.0)
        max_agg = max(max_agg, est.hypothesis_aggressive)
        if est.hypothesis == _BW_OVERUSING:
            saw_overuse = True
    assert saw_overuse, "Expected MaeTrendlineEstimator to detect overuse on queue ramp"
    assert max_agg > 2.0, f"Expected aggressive_state > 2.0 to trigger MAE 40ms VBV, got {max_agg}"

    # 3) Queue draining: -1.5 ms per 10 ms group over 250 ms
    for i in range(55, 80):
        send_ms = i * 10.0
        arr_ms += 8.5
        est.observe_packet(int(send_ms * 1000) + 1000, arr_ms / 1000.0)
    assert est.hypothesis_aggressive == 1.0


def test_mae_short_window_bwe_and_aimd() -> None:
    bwe = MaeShortWindowBitrateEstimator()
    # Fewer than required_packets (10) -> None (matches RobustThroughputEstimator)
    for i in range(9):
        bwe.observe(i * 0.005, 1000, send_s=i * 0.005)
    assert bwe.bitrate_bps() is None
    # 1000 B every 5 ms = 1.6 Mbps
    for i in range(9, 18):
        bwe.observe(i * 0.005, 1000, send_s=i * 0.005)
    rate = bwe.bitrate_bps()
    assert rate is not None and 1_550_000.0 <= rate <= 1_650_000.0

    # AimdRateControl: BW_NORMAL must NEVER slash target_bps when acked_bps dips!
    aimd = MaeAimdRateController(initial_bps=3_000_000.0)
    r_dip = aimd.update(0.05, _BW_NORMAL, 200_000.0, loss_ratio=0.0)
    assert r_dip == 3_000_000.0, f"BW_NORMAL slashed target_bps on low acked_bps: {r_dip}"
    r_over = aimd.update(0.20, _BW_OVERUSING, 1_500_000.0, loss_ratio=0.0)
    assert abs(r_over - (0.85 * 1_500_000.0 - 5_000.0)) < 1e-3
    r_under = aimd.update(0.30, _BW_UNDERUSING, 1_500_000.0, loss_ratio=0.0)
    assert r_under == r_over
    aimd.update(0.40, _BW_NORMAL, 2_000_000.0, loss_ratio=0.0)  # HOLD -> INCREASE
    r_norm = aimd.update(0.60, _BW_NORMAL, 2_000_000.0, loss_ratio=0.0)
    assert r_norm > r_over


def test_mae_x264_dynamic_vbv_reconfig() -> None:
    enc = _create_encoder("h264_mae", 320, 192, 30, 1_500_000)
    try:
        assert enc._vbv_ms == 500
        frame = np.zeros((3, 192, 320), dtype=np.uint8)
        raw0, is_key = enc.encode(frame, 0, force_idr=True)
        assert len(raw0) > 0 and is_key
        enc.reconfigure(1_500_000, vbv_ms=40)
        assert enc._vbv_ms == 40
        raw1, _ = enc.encode(frame, 1, force_idr=False)
        assert len(raw1) > 0
        enc.reconfigure(1_500_000, vbv_ms=500)
        assert enc._vbv_ms == 500
    finally:
        enc.close()
