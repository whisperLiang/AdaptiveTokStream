import pytest

from benchmarks.replay_atomic_availability import atomic_playback


def test_atomic_display_uses_identical_live_decode_completion_and_freezes_partial_frames():
    log = {"mode": "live", "events": [
        {"kind": "ENCODE_DONE", "unit": 0, "full_stage": 1},
        {"kind": "ENCODE_DONE", "unit": 1, "full_stage": 8},
    ], "playback": [
        {"frame": 0, "pts_us": 0, "unit_id": 0, "stage": 1},
        {"frame": 1, "pts_us": 33333, "unit_id": 1, "stage": 5},
        {"frame": 2, "pts_us": 66667, "unit_id": 1, "stage": 8},
        {"frame": 3, "pts_us": 100000, "unit_id": None, "stage": 0},
    ]}
    atomic = atomic_playback(log, fps=30)
    assert [row["stage"] for row in atomic["playback"]] == [1, 0, 8, 0]
    assert [row["displayed_from"] for row in atomic["playback"]] == [0, 0, 2, 2]
    assert atomic["deadline_misses"] == atomic["frame_drops"] == 2
    assert atomic["freeze_seconds"] == pytest.approx(0.033334 + 1 / 30)
    assert log["playback"][1]["stage"] == 5


def test_atomic_display_does_not_apply_live_freeze_rules_to_vod():
    with pytest.raises(ValueError, match="Live"):
        atomic_playback({"mode": "vod"}, fps=30)
