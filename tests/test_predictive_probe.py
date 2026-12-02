import numpy as np
import pytest

from benchmarks.probe_predictive import compare_tensors, matrix_entry, tensor_snapshot


def test_compare_tensors_reports_first_difference_and_original_layout():
    source = np.array([[0, 4, 8], [3, 5, 7]], dtype=">i2").T
    candidate = source.astype("<i2")
    candidate[1, 0] -= 1
    candidate[2, 0] += 5
    left, metadata = tensor_snapshot(source)
    right, _ = tensor_snapshot(candidate)
    assert metadata["stride"] == [1, 3]
    assert metadata["shape"] == [3, 2]
    assert left.dtype.str == "<i2"
    result = compare_tensors(left, right)
    assert result["first_mismatch"] == [1, 0]
    assert result["mismatched_elements"] == 2
    assert result["integer_mismatches"] == 2
    assert result["max_abs_error"] == 5
    assert result["mean_abs_error"] == pytest.approx(1)


def test_float_bitwise_comparison_distinguishes_signed_zero_and_nan():
    result = compare_tensors(np.array([0.0, np.nan]), np.array([-0.0, np.nan]))
    assert result["mismatched_elements"] == 1
    assert result["first_mismatch"] == [0]
    assert result["integer_mismatches"] is None
    assert result["nonfinite_elements"] == 1
    assert result["max_abs_error"] == 0


def receipt(render="pixels", *, asset="stream", status="PASS"):
    return {
        "status": status,
        "payload_sha256": asset,
        "hello_sha256": "timeline",
        "events": [{"unit": 0, "frames": 1, "display_sha256": render}],
        "expected_units": 1,
    }


def test_matrix_requires_same_stream_and_explicitly_counts_render_drift():
    own = receipt()
    assert matrix_entry(own, own)["status"] == "PASS"
    cross = matrix_entry(own, receipt("different display"))
    assert cross["status"] == "FAIL"
    assert cross["decode_status"] == "PASS"
    assert cross["first_display_mismatch"] == 0
    assert matrix_entry(own, receipt(asset="different stream"))["status"] == "BLOCKED"
    assert matrix_entry(own, None)["status"] == "BLOCKED"


def test_matrix_fails_if_a_backend_returns_an_incomplete_reference_chain():
    own = receipt()
    partial = {**own, "status": "FAIL", "events": [{"unit": 0, "frames": 0, "error": "rANS"}]}
    row = matrix_entry(own, partial)
    assert row["status"] == "FAIL"
    assert row["error"] == "rANS"
    assert row["decoded_frames"] == 0
