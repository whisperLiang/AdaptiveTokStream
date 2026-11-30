import socket
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import av

from adaptivetokstream.asset import encode_video
from adaptivetokstream.buffer import ProgressiveReceiver
from adaptivetokstream.config import Config, NetworkConfig, StreamingConfig
from adaptivetokstream.estimator import StagePriorEstimator
from adaptivetokstream.protocol import Hello, read_hello
from adaptivetokstream.scheduler import AdaptiveScheduler, Policy
from adaptivetokstream.socket_runtime import Channel, ReceiverRuntime, SenderRuntime, _wait_hello
from adaptivetokstream.streaming import StreamSender


def test_event_protocol_matches_real_tcp_state_and_byte_accounting(tmp_path, fake_backend, prepared):
    codec = fake_backend(8)
    asset = encode_video(prepared, codec, tmp_path / "asset", qp=None, gop_frames=0, effective={})
    hello = Hello(1, codec.identity, codec.capabilities, 16, 12, Fraction(30),
                  prepared.pts_us, "vod", 100)
    cfg = Config(network=NetworkConfig(bandwidth_mbps=100, rtt_ms=0),
                 streaming=StreamingConfig(policy="fixed", delay_ms=100, max_units=2))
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
            result = SenderRuntime(cfg, Channel(sender_conn, 5), tx, asset=asset,
                                   video=None, encoder=None, timeout=5,
                                   output=tmp_path / "sender").run()
            decoded = task.result(timeout=5)
    assert decoded["frame_drops"] == 0
    assert decoded["frames"] == len(prepared.pts_us)
    assert decoded["forward_application_bytes"] == result["forward_application_bytes"]
    assert decoded["reverse_application_bytes"] == result["reverse_application_bytes"]
    assert [row["stage"] for row in decoded["playback"]] == [3] * len(prepared.pts_us)
    with av.open(str(tmp_path / "receiver/reconstruction.nut")) as archive:
        assert archive.streams.video[0].codec_context.name == "rawvideo"
        frames = list(archive.decode(video=0))
        assert [round(frame.pts * frame.time_base * 1_000_000) for frame in frames] == list(prepared.pts_us)
        assert [int(frame.to_ndarray(format="rgb24")[0, 0, 0]) for frame in frames] == (
            [3] * 8 + [11] * 8 + [19] * 3
        )
