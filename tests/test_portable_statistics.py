import numpy as np
import pytest

from benchmarks.portable_statistics import crossed_bootstrap, display_qoe


def test_qoe_is_affine_above_train_p90_and_does_not_double_penalize_drop():
    calibration = {"ranges": {"pooled_psnr": [10, 20], "lpips": [0, 1], "dists": [0, 1]}}
    stats = {"actual_displayed_quality": {"pooled_psnr": 25, "lpips": 0.2, "dists": 0.2},
             "deadline_miss_rate": 0.25, "frame_drop_rate": 0.25, "stall_seconds": 0.0,
             "mean_quality_change_db": 0.0, "latency_ms_p50": 0.0}
    primary = {"miss": 1.0, "drop": 0.0, "stall": 0.2, "variation": 0.05, "latency": 0.05}
    assert display_qoe(stats, calibration, primary) == pytest.approx((1.5 + 0.8 + 0.8) / 3 - 0.25)


def test_crossed_bootstrap_keeps_seeds_inside_video_trace_pairs():
    deltas = np.array([[[1, 5], [3, 7]], [[5, 9], [7, 11]]], dtype=float)
    result = crossed_bootstrap(deltas, samples=1000, seed=2)
    assert result["pairs"] == 4
    assert result["mean"] == 6
    assert result["worst_case"] == 3
    assert result["ci_95"] == pytest.approx([3, 9])
    assert result["paired_win_fraction"] == 1


def test_crossed_bootstrap_rejects_insufficient_or_missing_independent_pairs():
    with pytest.raises(ValueError, match="complete crossed observations"):
        crossed_bootstrap(np.ones((1, 2, 3)))
    with pytest.raises(ValueError, match="complete crossed observations"):
        crossed_bootstrap(np.array([[[1], [np.nan]], [[3], [4]]]))
