import json
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import av
import pytest

from adaptivetokstream.asset import encode_video
from adaptivetokstream.buffer import ProgressiveReceiver
from adaptivetokstream.config import Config, NetworkConfig, StreamingConfig
from adaptivetokstream.estimator import StagePriorEstimator
from adaptivetokstream.protocol import Hello, read_hello
from adaptivetokstream.scheduler import AdaptiveScheduler, Policy
from adaptivetokstream.simulator import simulate
from adaptivetokstream.socket_runtime import Channel, ReceiverRuntime, SenderRuntime, _wait_hello
from adaptivetokstream.streaming import StreamSender


class ShortWritingSocket:
    """Exercise both a short TCP write and EAGAIN in the middle of a message."""

    def __init__(self, connection):
        self.connection = connection
        self.retries = 0
        self.split = set()
        self.retry = False

    def __getattr__(self, key):
        return getattr(self.connection, key)

    def send(self, data):
        assert not self.connection.getblocking()
        if self.retry:
            self.retry = False
            self.retries += 1
            raise BlockingIOError
        kind = bytes(data[4:5])
        if kind in (b"U", b"D", b"E") and kind not in self.split:
            self.split.add(kind)
            self.retry = True
            return self.connection.send(data[:3])
        return self.connection.send(data)


@pytest.mark.parametrize("mode,pacing", [("vod", "trace"), ("live", "trace"), ("live", "kernel")])
def test_event_protocol_matches_real_tcp_state_and_byte_accounting(
    tmp_path, fake_backend, prepared, mode, pacing
):
    codec = fake_backend(8)
    asset = None
    if mode == "vod":
        asset = encode_video(prepared, codec, tmp_path / "asset", qp=None, gop_frames=0, effective={})
    delay = 100 if asset else 500
    hello = Hello(1, codec.identity, codec.capabilities, 16, 12, Fraction(30),
                  prepared.pts_us, mode, delay)
    cfg = Config(network=NetworkConfig(bandwidth_mbps=100, rtt_ms=0, pacing=pacing),
                 streaming=StreamingConfig(mode=mode, policy="fixed", delay_ms=delay, max_units=2))
    prior = StagePriorEstimator()
    schedule = AdaptiveScheduler(Policy.FIXED, prior, prior)
    rx = ProgressiveReceiver(codec.create_decoder(), codec.identity, codec.capabilities, max_units=2)
    with (socket.create_server(("127.0.0.1", 0)) as listener,
          socket.create_connection(listener.getsockname()) as sender_conn):
        receiver_conn, _ = listener.accept()
        with receiver_conn, ThreadPoolExecutor(max_workers=1) as executor:
            peer = Channel(receiver_conn, 5)

            def receive():
                _, content, size = _wait_hello(peer, 5)
                actual_hello = read_hello(content)
                return ReceiverRuntime(cfg, peer, rx, tmp_path / "receiver",
                                       actual_hello, 5, 0).run(size)

            task = executor.submit(receive)
            tx = StreamSender(hello, cfg, schedule)
            video = None if asset else prepared
            encoder = None if asset else codec.create_encoder()
            conn = ShortWritingSocket(sender_conn) if pacing == "kernel" else sender_conn
            result = SenderRuntime(cfg, Channel(conn, 5), tx, asset=asset,
                                   video=video, encoder=encoder, timeout=5,
                                   output=tmp_path / "sender").run()
            decoded = task.result(timeout=5)
            if pacing == "kernel":
                assert conn.retries == 3
                assert result["forward_messages"] == decoded["forward_messages"]
    assert decoded["frame_drops"] == 0
    assert decoded["frames"] == len(prepared.pts_us)
    assert decoded["forward_application_bytes"] == result["forward_application_bytes"]
    assert decoded["reverse_application_bytes"] == result["reverse_application_bytes"]
    assert [row["stage"] for row in decoded["playback"]] == [3] * len(prepared.pts_us)
    replay = simulate(cfg, codec, tmp_path / "simulation", asset_path=asset.path if asset else None,
                      video=None if asset else prepared)
    for key in ("frame", "pts_us", "unit_id", "stage", "displayed_from"):
        assert [row[key] for row in decoded["playback"]] == [row[key] for row in replay["playback"]]
    assert replay["sender"]["codec_payload_bytes"] == result["codec_payload_bytes"]
    with av.open(str(tmp_path / "receiver/reconstruction.nut")) as archive:
        assert archive.streams.video[0].codec_context.name == "rawvideo"
        frames = list(archive.decode(video=0))
        assert [round(frame.pts * frame.time_base * 1_000_000) for frame in frames] == list(prepared.pts_us)
        assert [int(frame.to_ndarray(format="rgb24")[0, 0, 0]) for frame in frames] == (
            [3] * 8 + [11] * 8 + [19] * 3
        )


def test_standalone_read_audit_counts_sender_and_source_files(tmp_path):
    for name in ("frames.rgb", "original.mp4", "tokens.npy", "units.bin", "net.weights"):
        (tmp_path / name).write_bytes(b"fixture")
    script = """
import json
from pathlib import Path
from adaptivetokstream.socket_runtime import ReceiverReadAudit

ReceiverReadAudit.on_open.__cantrace__ = True
audit = ReceiverReadAudit()
for name in ('frames.rgb', 'original.mp4', 'tokens.npy', 'units.bin', 'net.weights'):
    Path(name).read_bytes()
with open('net.weights', 'rb') as data:
    with open(data.fileno(), 'rb', closefd=False) as descriptor:
        assert descriptor.read() == b'fixture'
print(json.dumps(audit.report()))
"""
    run = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True,
                         capture_output=True, text=True, timeout=20)
    assert json.loads(run.stdout) == {"decoder_source_pixel_reads": 2, "sender_token_reads": 2,
                                      "sender_reference_tensor_reads": 0}
