"""Unit tests for unified VOD no-drop playout, time-based buffer, and vod_waterfill scheduler."""

from __future__ import annotations

from adaptivetokstream.asset import encode_video
from adaptivetokstream.config import Config, NetworkConfig, StreamingConfig
from adaptivetokstream.simulator import simulate


def test_vod_waterfill_utilizes_bandwidth_and_never_drops_frames(tmp_path, prepared, fake_backend):
    backend = fake_backend(4, decode_ms=2.0)
    asset = encode_video(prepared, backend, tmp_path / "asset", qp=None, gop_frames=0, effective={})
    cfg = Config(
        network=NetworkConfig(bandwidth_mbps=5.0, rtt_ms=20.0),
        streaming=StreamingConfig(
            mode="vod",
            policy="vod_waterfill",
            delay_ms=1000,
            buffer_max_s=8.0,
            vod_safe_buffer_s=2.0,
        ),
    )
    report = simulate(cfg, backend, tmp_path / "out", asset_path=asset.path)
    assert report["frame_drops"] == 0
    assert report["late_enhancement_bytes"] == 0
    # Under generous bandwidth, water-fill should upgrade units well above stage 1.
    stages = [row["stage"] for row in report["playback"]]
    assert max(stages) == 3
    assert sum(stages) / len(stages) >= 2.5


def test_vod_never_drops_frames_even_under_severe_stall(tmp_path, prepared, fake_backend):
    backend = fake_backend(4, decode_ms=1.0)
    asset = encode_video(prepared, backend, tmp_path / "asset", qp=None, gop_frames=0, effective={})
    # Very slow bandwidth forces >2s stall; VOD must wait rather than drop/black-frame.
    cfg = Config(
        network=NetworkConfig(bandwidth_mbps=0.0005, rtt_ms=10.0),
        streaming=StreamingConfig(mode="vod", policy="vod_waterfill", delay_ms=500, buffer_max_s=4.0),
    )
    report = simulate(cfg, backend, tmp_path / "out_slow", asset_path=asset.path)
    assert report["frame_drops"] == 0
    assert all(row["stage"] >= 1 for row in report["playback"])
