import pytest

from adaptivetokstream.asset import encode_video
from adaptivetokstream.config import Config, NetworkConfig, StreamingConfig
from adaptivetokstream.network import BandwidthTrace
from adaptivetokstream.simulator import simulate


@pytest.mark.parametrize("frames_per_unit", [1, 8, 16])
def test_a_single_vod_event_loop_serves_different_backends(tmp_path, prepared, fake_backend, frames_per_unit):
    backend = fake_backend(frames_per_unit)
    cfg = Config(streaming=StreamingConfig(max_units=2, delay_ms=100))
    asset = encode_video(prepared, backend, tmp_path / "asset", qp=None, gop_frames=0, effective={})
    run = simulate(cfg, backend, tmp_path / "out", asset_path=asset.path)
    assert run["frames"] == 19 and run["frame_drops"] == 0
    assert run["peak_receive_reserved_bytes"] <= 2 * 6
    for key in ("forward_application_bytes", "reverse_application_bytes"):
        assert run["sender"][key] == run["receiver"][key]
    assert run["sender"]["codec_payload_bytes"] == 6 * len(asset.units)
    assert not any(e["kind"] == "ENCODE_START" for e in run["events"])
    assert run["scheduler"]["prefix_calls"] >= len(asset.units)
    assert run["scheduler"]["prefix_ms"] > 0
    assert run["scheduler"]["qp_calls"] == 0


def test_live_keeps_first_frame_deadline_and_waits_for_native_capture(tmp_path, prepared, fake_backend):
    cfg = Config(network=NetworkConfig(bandwidth_mbps=10),
                 streaming=StreamingConfig(mode="live", delay_ms=100))
    run = simulate(cfg, fake_backend(16), tmp_path, video=prepared,
                   trace=BandwidthTrace.constant(10))
    ready = [e for e in run["events"] if e["kind"] == "UNIT_READY"]
    assert ready[0]["capture_wait_ms"] == pytest.approx(500.0)
    assert ready[1]["frames"] == 3
    assert run["playback"][0]["nominal"] == 0.1
    assert run["playback"][0]["stage"] == 0
    assert run["stall_seconds"] == 0 and run["frame_drops"] > 0
    assert len([e for e in run["events"] if e["kind"] == "FRAME_CAPTURED"]) == 19
    assert run["scheduler"]["qp_calls"] == len(ready)
    assert run["scheduler"]["qp_ms"] > 0


def test_received_frames_are_not_displayable_before_decode_completion(tmp_path, prepared, fake_backend):
    b = fake_backend(8, decode_ms=150)
    cfg = Config(streaming=StreamingConfig(delay_ms=100, max_units=2))
    asset = encode_video(prepared, b, tmp_path / "asset", qp=None, gop_frames=0, effective={})
    run = simulate(cfg, b, tmp_path / "slow", asset_path=asset.path)
    assert run["stall_seconds"] > 0 and run["frame_drops"] == 0
    first = next(e for e in run["events"] if e["kind"] == "DECODE_DONE")
    assert run["playback"][0]["displayed_at"] >= first["time"]


def test_receive_credit_bounds_long_replay(tmp_path, prepared, fake_backend):
    from dataclasses import replace

    import numpy as np

    count = 1_024
    frames = np.resize(prepared.frames[:, :, :2, :2], (count, 3, 2, 2))
    source = replace(prepared, frames=frames,
                     pts_us=tuple(round(i * 1e6 / 30) for i in range(count)))
    b = fake_backend(1, decode_ms=1)
    cfg = Config(streaming=StreamingConfig(max_units=3, max_bytes=24, delay_ms=150))
    asset = encode_video(source, b, tmp_path / "asset", qp=None, gop_frames=0, effective={})
    report = simulate(cfg, b, tmp_path / "run", asset_path=asset.path)
    assert report["frames"] == count
    assert report["frame_drops"] == 0
    assert report["peak_receive_reserved_bytes"] <= 18


def test_shared_gpu_serializes_live_encode_and_decode_jobs(tmp_path, prepared, fake_backend):
    codec = fake_backend(1, decode_ms=85)
    cfg = Config(streaming=StreamingConfig(mode="live", policy="fixed",
                                            delay_ms=2000, shared_gpu=True))
    report = simulate(cfg, codec, tmp_path, video=prepared)
    active = None
    for event in report["events"]:
        kind = event["kind"]
        if kind in ("ENCODE_START", "DECODE_START"):
            assert active is None
            active = kind.replace("_START", "_DONE")
        elif kind in ("ENCODE_DONE", "DECODE_DONE"):
            assert kind == active
            active = None
    assert active is None
    assert report["frames"] == 19


def test_mpc_does_not_end_vod_while_units_beyond_the_horizon_are_unsent(tmp_path, prepared, fake_backend):
    backend = fake_backend(8)
    config = Config(network=NetworkConfig(bandwidth_mbps=100),
                    streaming=StreamingConfig(policy="deadline_mpc", delay_ms=1000,
                                              horizon_ms=100, max_units=3))
    asset = encode_video(prepared, backend, tmp_path / "asset", qp=None, gop_frames=0, effective={})
    report = simulate(config, backend, tmp_path / "mpc", asset_path=asset.path)
    assert report["sender"]["codec_payload_bytes"] == sum(entry.descriptor.full_size for entry in asset.units)
    assert report["frame_drops"] == 0
    assert report["stall_seconds"] == 0
