"""Tests for RealtimeX264Encoder rate adaptation and kernel-UDP H.264 endpoints."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from adaptivetokstream.backends.upstream import sha256
from benchmarks.baselines.realtime_traditional import (
    RealtimeX264Encoder,
    _create_decoder,
    _decode_packet,
    _select_bitrate,
)


def _write_synthetic_prepared(root: Path, *, n_frames: int = 16, width: int = 320, height: int = 240) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1234)
    frames = np.zeros((n_frames, 3, height, width), dtype=np.uint8)
    base = rng.integers(30, 220, size=(3, height, width), dtype=np.uint8)
    for i in range(n_frames):
        rolled = np.roll(base, shift=i * 4, axis=2)
        frames[i] = rolled
    frames_path = root / "frames.npy"
    np.save(frames_path, frames)
    pts_us = [round(i * 1_000_000 / 30) for i in range(n_frames)]
    meta = {
        "pts_us": pts_us,
        "fps": "30",
        "width": width,
        "height": height,
        "storage": "frames.npy",
        "frames_sha256": sha256(frames_path),
    }
    (root / "video.json").write_text(json.dumps(meta))
    return root


def test_realtime_x264_reconfigure_adapts_without_idr_storm() -> None:
    rng = np.random.default_rng(7)
    w, h = 640, 360
    img = rng.integers(0, 255, size=(3, h, w), dtype=np.uint8)
    enc = RealtimeX264Encoder(w, h, 30, 6_000_000, keyint=129, vbv_ms=150)
    dec = _create_decoder("h264_mae")
    hi_bytes = 0
    lo_bytes = 0
    idrs: list[int] = []
    try:
        for i in range(40):
            if i == 20:
                enc.reconfigure(1_200_000)
            frame = np.roll(img, shift=i * 6, axis=2)
            raw, is_idr = enc.encode(frame, i, force_idr=(i == 0))
            if is_idr:
                idrs.append(i)
            out = _decode_packet(dec, raw)
            assert out is not None and out.shape == (3, h, w)
            if i < 20:
                hi_bytes += len(raw)
            else:
                lo_bytes += len(raw)
    finally:
        enc.close()

    assert idrs == [0]
    assert hi_bytes > lo_bytes * 2.2


def test_select_bitrate_mae_vs_gcc() -> None:
    assert _select_bitrate("h264_webrtc_gcc", 5_000_000.0, 10_000, 4_000.0) == 4_250_000
    gcc_bps = _select_bitrate("h264_webrtc_gcc", 5_000_000.0, 25_000, 4_000.0)
    mae_bps = _select_bitrate("h264_mae", 5_000_000.0, 25_000, 4_000.0)
    assert mae_bps < gcc_bps < 4_250_000
    assert _select_bitrate("h264_mae", 100_000.0, 50_000, 10_000.0) >= 180_000


def test_h264_udp_loopback_zero_audit_and_playback(tmp_path: Path) -> None:
    video_dir = _write_synthetic_prepared(tmp_path / "vid", n_frames=16, width=320, height=240)
    ready_file = tmp_path / "ready.json"
    rx_dir = tmp_path / "rx"
    tx_dir = tmp_path / "tx"
    env = os.environ.copy()

    rx_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "benchmarks.baselines.realtime_traditional",
            "udp-receiver",
            "--kind",
            "h264_mae",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--ready-file",
            str(ready_file),
            "--video",
            str(video_dir),
            "--delay-ms",
            "150",
            "--output",
            str(rx_dir),
            "--timeout",
            "20",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 5.0
        while not ready_file.is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready_file.is_file(), f"rx stderr: {rx_proc.stderr.read().decode() if rx_proc.stderr else ''}"
        info = json.loads(ready_file.read_text())
        assert info["transport"] == "udp"

        tx_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "benchmarks.baselines.realtime_traditional",
                "udp-sender",
                "--kind",
                "h264_mae",
                "--host",
                "127.0.0.1",
                "--port",
                str(int(info["port"])),
                "--video",
                str(video_dir),
                "--delay-ms",
                "150",
                "--initial-mbps",
                "3.0",
                "--output",
                str(tx_dir),
                "--timeout",
                "20",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
        assert tx_proc.returncode == 0
        rx_rc = rx_proc.wait(timeout=15)
        assert rx_rc == 0, f"rx stderr: {rx_proc.stderr.read().decode() if rx_proc.stderr else ''}"
    finally:
        if rx_proc.poll() is None:
            rx_proc.kill()
            rx_proc.wait(timeout=5)

    rx_res = json.loads((rx_dir / "receiver.json").read_text())
    tx_res = json.loads((tx_dir / "sender.json").read_text())
    assert rx_res["transport"] == "udp"
    assert rx_res["audit_zero_reads"] is True
    assert rx_res["used_for_playback_bytes"] > 0
    assert rx_res["l_e2e_on_time_p95_ms"] is not None
    arr = np.load(rx_dir / "displayed_rgb.npy")
    assert arr.shape == (16, 3, 240, 320)
    assert len(tx_res["unit_timings"]) == 16
    assert len(tx_res["timeseries"]) >= 1
