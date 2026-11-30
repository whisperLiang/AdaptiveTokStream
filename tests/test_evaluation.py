import pytest

from adaptivetokstream.evaluation import bdrate
from adaptivetokstream.metrics import aggregate_quality


def test_pooled_and_mean_psnr_differ_and_remain_traceable():
    summary = aggregate_quality([{"mse": 0.01, "psnr": 20.0}, {"mse": 0.1, "psnr": 10.0}])
    assert summary["mean_frame_psnr"] == 15
    assert summary["pooled_psnr"] == pytest.approx(12.596, abs=0.001)


def test_equal_quality_and_bd_rate_are_only_computed_in_observed_overlap():
    pytest.importorskip("scipy", reason="BD-rate interpolation is an experiment dependency")
    anchor = [(1, 17), (2, 20), (3, 23), (6, 26)]
    candidate = [(0.9 * r, q) for r, q in anchor]
    result = bdrate(anchor, candidate)
    assert result["overlap"] == [17, 26]
    assert result["bd_rate_percent"] == pytest.approx(-10)
    assert result["equal_quality_rate_ratio"] == pytest.approx(0.9)
    assert bdrate(anchor, [(r, q + 12) for r, q in anchor])["status"] == "N/A"


def test_bdrate_collapses_duplicate_quality_without_repeating_spline_knots():
    anchor = [(1, 17), (2, 20), (3, 23), (6, 26)]
    candidate = [(r / 2, q) for r, q in anchor] + [(4, 26)]
    measured = bdrate(anchor, candidate)
    assert measured["status"] == "PASS"
    assert measured["bd_rate_percent"] == pytest.approx(-50.0)
