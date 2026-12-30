"""Persistent TCP runtime with isolated sender/receiver processes and CUDA workers."""

from __future__ import annotations

import bisect
import ctypes
import json
import os
import queue
import select
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml


class _LinuxTcpInfo(ctypes.Structure):
    _fields_ = [
        ("tcpi_state", ctypes.c_uint8),
        ("tcpi_ca_state", ctypes.c_uint8),
        ("tcpi_retransmits", ctypes.c_uint8),
        ("tcpi_probes", ctypes.c_uint8),
        ("tcpi_backoff", ctypes.c_uint8),
        ("tcpi_options", ctypes.c_uint8),
        ("tcpi_wscale", ctypes.c_uint8),
        ("tcpi_flags", ctypes.c_uint8),
        ("tcpi_rto", ctypes.c_uint32),
        ("tcpi_ato", ctypes.c_uint32),
        ("tcpi_snd_mss", ctypes.c_uint32),
        ("tcpi_rcv_mss", ctypes.c_uint32),
        ("tcpi_unacked", ctypes.c_uint32),
        ("tcpi_sacked", ctypes.c_uint32),
        ("tcpi_lost", ctypes.c_uint32),
        ("tcpi_retrans", ctypes.c_uint32),
        ("tcpi_fackets", ctypes.c_uint32),
        ("tcpi_last_data_sent", ctypes.c_uint32),
        ("tcpi_last_ack_sent", ctypes.c_uint32),
        ("tcpi_last_data_recv", ctypes.c_uint32),
        ("tcpi_last_ack_recv", ctypes.c_uint32),
        ("tcpi_pmtu", ctypes.c_uint32),
        ("tcpi_rcv_ssthresh", ctypes.c_uint32),
        ("tcpi_rtt", ctypes.c_uint32),
        ("tcpi_rttvar", ctypes.c_uint32),
        ("tcpi_snd_ssthresh", ctypes.c_uint32),
        ("tcpi_snd_cwnd", ctypes.c_uint32),
        ("tcpi_advmss", ctypes.c_uint32),
        ("tcpi_reordering", ctypes.c_uint32),
        ("tcpi_rcv_rtt", ctypes.c_uint32),
        ("tcpi_rcv_space", ctypes.c_uint32),
        ("tcpi_total_retrans", ctypes.c_uint32),
        ("tcpi_pacing_rate", ctypes.c_uint64),
        ("tcpi_max_pacing_rate", ctypes.c_uint64),
        ("tcpi_bytes_acked", ctypes.c_uint64),
        ("tcpi_bytes_received", ctypes.c_uint64),
        ("tcpi_segs_out", ctypes.c_uint32),
        ("tcpi_segs_in", ctypes.c_uint32),
        ("tcpi_notsent_bytes", ctypes.c_uint32),
        ("tcpi_min_rtt", ctypes.c_uint32),
        ("tcpi_data_segs_in", ctypes.c_uint32),
        ("tcpi_data_segs_out", ctypes.c_uint32),
        ("tcpi_delivery_rate", ctypes.c_uint64),
        ("tcpi_busy_time", ctypes.c_uint64),
        ("tcpi_rwnd_limited", ctypes.c_uint64),
        ("tcpi_sndbuf_limited", ctypes.c_uint64),
        ("tcpi_delivered", ctypes.c_uint32),
        ("tcpi_delivered_ce", ctypes.c_uint32),
        ("tcpi_bytes_sent", ctypes.c_uint64),
        ("tcpi_bytes_retrans", ctypes.c_uint64),
        ("tcpi_dsack_dups", ctypes.c_uint32),
        ("tcpi_reord_seen", ctypes.c_uint32),
        ("tcpi_rcv_ooopack", ctypes.c_uint32),
        ("tcpi_snd_wnd", ctypes.c_uint32),
    ]


def _linux_tcp_telemetry(sock: socket.socket) -> dict[str, int | float] | None:
    if not hasattr(socket, "TCP_INFO"):
        return None
    try:
        size = ctypes.sizeof(_LinuxTcpInfo)
        raw = sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_INFO, size)
        if len(raw) < size:
            return None
        ti = _LinuxTcpInfo.from_buffer_copy(raw[:size])
        return {
            "rtt_ms": ti.tcpi_rtt / 1000.0,
            "min_rtt_ms": ti.tcpi_min_rtt / 1000.0,
            "rttvar_ms": ti.tcpi_rttvar / 1000.0,
            "snd_cwnd": int(ti.tcpi_snd_cwnd),
            "rto_ms": ti.tcpi_rto / 1000.0,
            "backoff": int(ti.tcpi_backoff),
            "snd_mss": int(ti.tcpi_snd_mss),
            "unacked": int(ti.tcpi_unacked),
            "notsent_bytes": int(ti.tcpi_notsent_bytes),
            "total_retrans": int(ti.tcpi_total_retrans),
            "bytes_sent": int(ti.tcpi_bytes_sent),
            "bytes_acked": int(ti.tcpi_bytes_acked),
            "bytes_retrans": int(ti.tcpi_bytes_retrans),
            "delivery_rate_mbps": ti.tcpi_delivery_rate * 8.0 / 1e6,
            "delivery_rate_app_limited": bool(ti.tcpi_flags & 1),
        }
    except OSError:
        return None

from .asset import VideoAsset, VideoAssetLadder, load_vod_asset
from .backends.contracts import DecodeResult, EncodedUnit, FrameBatch
from .backends.registry import build_backend
from .buffer import DecodeJob, ProgressiveReceiver
from .config import Config
from .media import FrameAssembler, VideoWriter, read_prepared, write_json
from .network import TraceLink
from .playback import Playback, summarize_e2e_latencies
from .protocol import (
    DATA,
    EOS,
    HELLO,
    UNIT,
    ProgressivePacket,
    read_hello,
    read_unit,
)
from .simulator import configured_trace, make_hello, scheduler_for
from .streaming import ByteLedger, FeedbackState, StreamSender
from .transport import FrameReader, frame_message


class Channel:
    def __init__(self, connection: socket.socket, timeout: float):
        self.connection = connection
        self.connection.settimeout(timeout)
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.reader = FrameReader()
        self.closed = False
        self.pending: list[tuple[bytes, bytes, int]] = []

    def send(self, wire: bytes) -> None:
        self.connection.sendall(wire)

    def read(self, wait: float) -> list[tuple[bytes, bytes, int]]:
        if self.pending:
            ready, self.pending = self.pending, []
            return ready
        readable, _, _ = select.select([self.connection], [], [], max(0.0, wait))
        if not readable:
            return []
        try:
            data = self.connection.recv(128 * 1024)
        except BlockingIOError:
            return []
        if not data:
            self.closed = True
            self.reader.finish()
            return []
        return self.reader.feed(data)


class ReceiverReadAudit:
    """Count source and pre-encoding files opened by the standalone receiver."""

    def __init__(self) -> None:
        self.pixel_reads = 0
        self.sender_asset_reads = 0
        sys.addaudithook(self.on_open)

    def on_open(self, event, args) -> None:
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        path = Path(os.fsdecode(args[0]))
        if path.name in ("tokens.npy", "units.bin", "asset.json", "ladder.json"):
            self.sender_asset_reads += 1
        if path.name in ("frames.npy", "frames.rgb") or path.suffix.lower() in (
            ".mp4", ".mov", ".avi", ".mkv", ".yuv", ".webm",
        ):
            self.pixel_reads += 1

    def report(self) -> dict[str, int]:
        return {"decoder_source_pixel_reads": self.pixel_reads,
                "sender_token_reads": self.sender_asset_reads, "sender_reference_tensor_reads": 0}


class _AsyncFrameSink:
    """Offload NUT/rgb24 muxing so live transport + GPU never stall on disk I/O."""

    def __init__(self, writer: VideoWriter, maxsize: int = 128, *, defer_flush: bool = False):
        self._writer = writer
        self._defer_flush = bool(defer_flush)
        self._buffered: list[tuple[object, int]] = []
        self._queue: queue.Queue[tuple[object, int] | None] | None = None
        self._error: Exception | None = None
        self._thread: threading.Thread | None = None
        if not self._defer_flush:
            self._queue = queue.Queue(maxsize=maxsize)
            self._thread = threading.Thread(target=self._run, name="codec-mux", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        assert self._queue is not None
        while True:
            item = self._queue.get()
            if item is None:
                return
            try:
                self._writer.write(item[0], item[1])  # type: ignore[arg-type]
            except (OSError, RuntimeError, ValueError) as exc:
                self._error = exc

    def write(self, rgb: object, pts_us: int) -> None:
        if self._defer_flush:
            self._buffered.append((rgb, pts_us))
            return
        if self._error is not None:
            raise self._error
        assert self._queue is not None
        self._queue.put((rgb, pts_us))

    def close(self) -> None:
        if self._defer_flush:
            for rgb, pts_us in self._buffered:
                self._writer.write(rgb, pts_us)  # type: ignore[arg-type]
            self._buffered.clear()
            return
        assert self._queue is not None and self._thread is not None
        self._queue.put(None)
        self._thread.join()
        if self._error is not None:
            raise self._error


class ReceiverRuntime:
    def __init__(self, cfg: Config, channel: Channel, receiver: ProgressiveReceiver, output: Path,
                 hello, timeout: float, model_load_ms: float, audit: ReceiverReadAudit | None = None):
        self.cfg = cfg
        self.channel = channel
        self.receiver = receiver
        self.output = output
        self.hello = hello
        self.timeout = timeout
        self.model_load_ms = model_load_ms
        self.audit = audit
        self.ledger = ByteLedger()
        self.start = time.monotonic()
        self.feedback = FeedbackState(cfg.streaming.feedback_ms / 1000, measured_link=False,
                                      immediate_retire=hello.mode == "live" and cfg.streaming.immediate_retire)
        self.peak_reserved = 0
        self.future: Future[tuple[DecodeResult, float]] | None = None
        self._unit_first_recv: dict[int, float] = {}

    def now(self) -> float:
        return time.monotonic() - self.start

    def run(self, hello_bytes: int) -> dict:
        self.ledger.forward(HELLO, b"", hello_bytes)
        try:
            with (VideoWriter(self.output / "reconstruction.nut", self.hello.width,
                              self.hello.height, self.hello.fps, uncompressed=True) as writer,
                  ThreadPoolExecutor(max_workers=1, thread_name_prefix="codec-rx") as pool):
                async_sink = _AsyncFrameSink(
                    writer,
                    defer_flush=(self.hello.mode == "live" and len(self.hello.pts_us) <= 600),
                )
                try:
                    caps = self.hello.capabilities
                    lazy_render = bool(
                        (caps.incremental_entropy_decode and self.hello.mode != "live")
                        or (not caps.incremental_entropy_decode and caps.layers > 1)
                    )
                    defer_partial = bool(
                        not lazy_render
                        and self.hello.mode == "live"
                        and caps.incremental_entropy_decode
                    )
                    atomic_policy = (
                        self.cfg.streaming.policy
                        if self.cfg.streaming.policy in ("qp_only", "full_only", "stage5_only", "atomic_stage") else None
                    )
                    playback = Playback(self.hello, self.receiver, async_sink.write,
                                        lazy_render=lazy_render, defer_partial_prefix=defer_partial,
                                        atomic_policy=atomic_policy,
                                        max_useful_stage=self.cfg.streaming.max_useful_stage,
                                        overlap_pre_decode=self.cfg.streaming.overlap_pre_decode,
                                        adaptive_suffix=self.cfg.streaming.adaptive_suffix,
                                        opportunistic_suffix=self.cfg.streaming.opportunistic_suffix)
                    self._loop(playback, pool)
                finally:
                    async_sink.close()
        finally:
            if self.receiver.in_flight is not None:
                self.receiver.fail_decode(self.receiver.in_flight)
            self.receiver.close()
        rep = playback.report()
        result = {**rep, **self.ledger.report(),
                  "unit_first_recv": {str(k): round(v, 6) for k, v in self._unit_first_recv.items()},
                  **summarize_e2e_latencies(rep.get("playback", []), self.hello.pts_us[0]),
                  "model_load_ms": self.model_load_ms,
                  "clock": "receiver monotonic since negotiated HELLO", "elapsed_seconds": self.now(),
                  "reconstruction_format": "NUT/rgb24",
                  "peak_receive_reserved_bytes": self.peak_reserved, "max_units": self.receiver.max_units}
        if self.audit is not None:
            result.update(self.audit.report())
        write_json(self.output / "receiver.json", result)
        return result

    def _loop(self, playback: Playback, pool: ThreadPoolExecutor) -> None:
        while self.now() < self.timeout:
            now = self.now()
            self._process_decoder(playback, pool, now)
            finished = playback.eos and playback.done and self.future is None
            for wire in self.feedback.messages(playback, now, final=finished):
                self._send(wire)
            if finished:
                self._send(frame_message(EOS, b""))
                return
            for kind, body, size in self.channel.read(min(0.005, playback.next_wakeup() - now)):
                self._receive(playback, kind, body, size)
            if self.channel.closed:
                raise ConnectionError("sender disconnected before end of stream")
        raise TimeoutError("receiver deadline elapsed before playback drained")

    def _process_decoder(self, playback: Playback, pool: ThreadPoolExecutor, now: float) -> None:
        if self.future is not None and self.future.done():
            self._decoded(playback, *self.future.result())
            self.future = None
        playback.advance(now)
        if self.future is None and (job := playback.decode_ready(now)) is not None:
            self.future = pool.submit(self._execute_decode, job)

    def _execute_decode(self, job: DecodeJob) -> tuple[DecodeResult, float]:
        result = job.run(self.receiver.decoder)
        return result, self.now()

    def _decoded(self, playback: Playback, result: DecodeResult, now: float) -> None:
        job = self.receiver.in_flight
        assert job is not None
        playback.decoded(job, result, now)
        if job.render or self.feedback.decode_ms <= 0.0:
            self.feedback.decode_ms = playback.render_decode_ms() or result.cost.elapsed_ms

    def _receive(self, playback: Playback, kind: bytes, body: bytes, size: int) -> None:
        self.ledger.forward(kind, body, size)
        if kind == UNIT:
            playback.begin_unit(read_unit(body, self.hello))
            self.peak_reserved = max(self.peak_reserved, self.receiver.reserved)
        elif kind == DATA:
            now_rx = self.now()
            pkt = ProgressivePacket.deserialize(body)
            self._unit_first_recv.setdefault(pkt.unit_id, now_rx)
            playback.receive(pkt, now_rx)
            self.feedback.observe(size)
        elif kind == EOS and not body:
            playback.eos = True
        else:
            raise ValueError("unexpected forward TCP message")

    def _send(self, wire: bytes) -> None:
        self.channel.send(wire)
        self.ledger.reverse(len(wire))


def _warmup_live_cuda_codec(cfg: Config, backend, *, encoder=None, decoder=None,
                             height: int = 1080, width: int = 1920) -> None:
    """Warm PyTorch/CUDA kernels in-memory before starting live protocol clocks."""
    if (
        cfg.streaming.mode != "live"
        or "cuda" not in str(cfg.codec.device).lower()
        or backend.identity.backend not in ("pht_ld", "pht_hts", "native_ld", "native_hts")
    ):
        return
    caps = backend.capabilities
    qp = caps.default_qp
    n_i = caps.intra_frames_per_unit
    n_p = caps.frames_per_unit
    b0 = FrameBatch(
        np.zeros((n_i, 3, height, width), dtype=np.uint8),
        tuple(range(n_i)),
        tuple(i * 33_333 for i in range(n_i)),
    )
    b1 = FrameBatch(
        np.zeros((n_p, 3, height, width), dtype=np.uint8),
        tuple(range(n_i, n_i + n_p)),
        tuple((n_i + i) * 33_333 for i in range(n_p)),
    )
    if encoder is not None:
        encoder.encode(b0, qp=qp, force_intra=True)
        encoder.encode(b1, qp=qp, force_intra=False)
        encoder.reset()
    if decoder is not None:
        tmp_enc = backend.create_encoder()
        try:
            u0 = tmp_enc.encode(b0, qp=qp, force_intra=True)
            u1 = tmp_enc.encode(b1, qp=qp, force_intra=False)
        finally:
            tmp_enc.close()
            del tmp_enc
        decoder.decode_fragment(u0.descriptor, 0, u0.prefix(u0.descriptor.full_stage),
                                u0.descriptor.full_stage, render=True)
        decoder.retire(u0.descriptor.unit_id)
        decoder.decode_fragment(u1.descriptor, 0, u1.prefix(u1.descriptor.full_stage),
                                u1.descriptor.full_stage, render=True)
        decoder.retire(u1.descriptor.unit_id)
        decoder.reset()
        if hasattr(backend, "torch"):
            backend.torch.cuda.empty_cache()


def run_receiver(cfg: Config, args) -> dict:
    from .cli import _seed

    audit = ReceiverReadAudit()
    _seed(cfg.seed)
    begin = time.monotonic()
    backend = build_backend(cfg.codec)
    decoder = backend.create_decoder()
    _warmup_live_cuda_codec(cfg, backend, decoder=decoder)
    load_ms = (time.monotonic() - begin) * 1000
    try:
        if cfg.network.transport == "udp":
            from .udp_runtime import UdpReceiverRuntime, wait_udp_hello

            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.bind((args.host, args.port))
                if args.ready_file is not None:
                    write_json(args.ready_file, {"port": sock.getsockname()[1], "transport": "udp"})
                body, size, peer = wait_udp_hello(sock, args.timeout)
                hello = read_hello(body)
                if hello.codec != backend.identity or hello.capabilities != backend.capabilities:
                    raise ValueError("remote codec/weights or capabilities differ from the local decoder")
                max_units = cfg.streaming.effective_max_units(
                    float(hello.fps), backend.capabilities.frames_per_unit, cfg.network.rtt_ms,
                )
                receiver = ProgressiveReceiver(
                    decoder, backend.identity, backend.capabilities,
                    cfg.streaming.max_bytes, max_units,
                )
                return UdpReceiverRuntime(
                    cfg, sock, peer, receiver, args.output, hello, args.timeout, load_ms, audit=audit
                ).run(size)
        with socket.create_server((args.host, args.port)) as listener:
            listener.settimeout(args.timeout)
            if args.ready_file is not None:
                write_json(args.ready_file, {"port": listener.getsockname()[1]})
            connection, _ = listener.accept()
            with connection:
                channel = Channel(connection, args.timeout)
                opening = _wait_hello(channel, args.timeout)
                hello = read_hello(opening[1])
                if hello.codec != backend.identity or hello.capabilities != backend.capabilities:
                    raise ValueError("remote codec/weights or capabilities differ from the local decoder")
                max_units = cfg.streaming.effective_max_units(
                    float(hello.fps), backend.capabilities.frames_per_unit, cfg.network.rtt_ms,
                )
                receiver = ProgressiveReceiver(
                    decoder, backend.identity, backend.capabilities,
                    cfg.streaming.max_bytes, max_units,
                )
                return ReceiverRuntime(cfg, channel, receiver, args.output, hello, args.timeout,
                                       load_ms, audit=audit).run(opening[2])
    except Exception:
        decoder.close()
        raise


def _wait_hello(channel: Channel, timeout: float) -> tuple[bytes, bytes, int]:
    stop = time.monotonic() + timeout
    while not channel.closed and time.monotonic() < stop:
        if frames := channel.read(0.02):
            if frames[0][0] != HELLO:
                raise ValueError("TCP connection must start with HELLO")
            channel.pending = frames[1:]
            return frames[0]
    raise TimeoutError("sender failed to negotiate HELLO")


class SenderRuntime:
    KERNEL_QUEUE_LIMIT_BYTES = 24_576
    KERNEL_NOTSENT_LOWAT = KERNEL_QUEUE_LIMIT_BYTES

    def __init__(self, cfg: Config, channel: Channel, tx: StreamSender, *,
                 asset: VideoAsset | None, video, encoder, timeout: float, output: Path,
                 asset_ladder: VideoAssetLadder | None = None):
        self.cfg = cfg
        self.channel = channel
        self.tx = tx
        self.timeout = timeout
        self.output = output
        self.asset = iter(asset) if asset is not None else None
        self.asset_ladder = asset_ladder
        self.encoder = encoder
        self.assembly = None if video is None or asset is not None or asset_ladder is not None else FrameAssembler(
            video, tx.hello.capabilities, tx.hello.capabilities.effective_gop(cfg.streaming.gop_frames))
        self.kernel_pacing = cfg.network.pacing == "kernel"
        self._nonblocking = self.kernel_pacing and tx.hello.mode == "live"
        self._partial_wire: bytes | None = None
        self._write_offset = 0
        self._not_writable_since: float | None = None
        if self.kernel_pacing:
            lowat_opt = getattr(socket, "TCP_NOTSENT_LOWAT", 25)
            try:
                self.channel.connection.setsockopt(socket.IPPROTO_TCP, lowat_opt, self.KERNEL_NOTSENT_LOWAT)
            except OSError:
                pass
        self.pace = None if self.kernel_pacing else TraceLink(
            configured_trace(cfg), cfg.network.rtt_ms, cfg.network.jitter_ms, cfg.seed
        )
        self.start = time.monotonic()
        self.eos_received = False
        self.writes: deque[tuple[float, bytes]] = deque()
        self.encode: Future[EncodedUnit] | None = None
        self.captured = 0
        self.media_times = tuple((pts - tx.hello.pts_us[0]) / 1e6 for pts in tx.hello.pts_us)

    def _kernel_available(self, now: float) -> float:
        ti = _linux_tcp_telemetry(self.channel.connection)
        if ti is None:
            return now
        self.tx.observe_kernel_telemetry(ti, now)
        return now + float(ti["notsent_bytes"]) / max(1e4, self.tx.goodput.estimate)

    def _available_at(self, now: float) -> float:
        if self.kernel_pacing:
            return self._kernel_available(now)
        assert self.pace is not None
        return self.pace.available_at

    def run(self) -> dict:
        # Send handshake independently of the measured data phase.
        now = time.monotonic() - self.start
        hello = self.tx.message(now, now)
        assert hello is not None
        self.channel.send(hello)
        self.tx.sent(hello)
        if self._nonblocking:
            # A positive Python socket timeout can wait for POLLOUT inside
            # send(). From here on the live loop owns the timeout and retries.
            self.channel.connection.setblocking(False)
        self.start = time.monotonic()
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="codec-tx") as pool:
            self._loop(pool)
        tcp_final = _linux_tcp_telemetry(self.channel.connection)
        if self.encoder is not None:
            self.encoder.close()
        report = {
            **self.tx.ledger.report(),
            "events": self.tx.events,
            "effective_config": self.cfg.to_dict(),
            "max_units": self.tx.max_units,
            "scheduler": self.tx.scheduler_metrics(),
            "elapsed_seconds": time.monotonic() - self.start,
            "pacing": (
                "kernel-tcp (TCP_NOTSENT_LOWAT+TCP_INFO)"
                if self.kernel_pacing
                else "application-layer trace service over a persistent TCP connection"
            ),
        }
        if tcp_final is not None:
            report["tcp_info_final"] = tcp_final
        write_json(self.output / "sender.json", report)
        return report

    def _loop(self, pool: ThreadPoolExecutor) -> None:
        while not self.eos_received:
            now = time.monotonic() - self.start
            if now > self.timeout:
                raise TimeoutError("sender timed out waiting for receiver drain")
            self._offer(pool, now)
            self._pace_messages(now)
            self._read_feedback(now)

    def _writable(self, now: float) -> bool:
        if not select.select([], [self.channel.connection], [], 0)[1]:
            if self._not_writable_since is None:
                self._not_writable_since = now
            return False
        if self._not_writable_since is not None:
            self.tx.events.append({"kind": "TCP_WRITABLE", "time": now,
                                   "wait_ms": (now - self._not_writable_since) * 1000})
            self._not_writable_since = None
        return True

    def _try_write(self, wire: bytes) -> bool:
        """Retain at most one framed message. Never interleave or resend its prefix."""
        try:
            n = self.channel.connection.send(memoryview(wire)[self._write_offset:])
        except BlockingIOError:
            self._partial_wire = wire
            return False
        if not n:
            raise ConnectionError("receiver disconnected during a TCP write")
        self._write_offset += n
        if self._write_offset < len(wire):
            self._partial_wire = wire
            return False
        self._partial_wire = None
        self._write_offset = 0
        return True

    def _pace_messages(self, now: float) -> None:
        if self.kernel_pacing:
            for _ in range(8):
                ti = _linux_tcp_telemetry(self.channel.connection)
                notsent = int(ti["notsent_bytes"]) if ti is not None else 0
                if ti is not None:
                    self.tx.observe_kernel_telemetry(ti, now)
                if self._nonblocking and not self._writable(now):
                    break
                if notsent > self.KERNEL_QUEUE_LIMIT_BYTES:
                    break
                avail = now + notsent / max(1e4, self.tx.goodput.estimate)
                wire = self._partial_wire or self.tx.message(now, avail)
                if wire is None:
                    break
                if self._nonblocking:
                    if not self._try_write(wire):
                        break
                else:
                    self.channel.send(wire)
                self.tx.sent(wire)
                if wire[4:5] == DATA:
                    break
            return
        assert self.pace is not None
        if self.pace.available_at <= now and (wire := self.tx.message(now, self.pace.available_at)):
            transfer = self.pace.send(len(wire), now)
            self.writes.append((transfer.delivery, wire))
        while self.writes and self.writes[0][0] <= now:
            _, wire = self.writes.popleft()
            self.channel.send(wire)
            self.tx.sent(wire)

    def _read_feedback(self, now: float) -> None:
        for kind, body, size in self.channel.read(self._wait(now)):
            recovered = self.tx.feedback(kind, body, size, now)
            if recovered is not None and self.assembly is not None:
                self.assembly.recover = True
            self.eos_received = self.eos_received or kind == EOS
        if self.channel.closed and not self.eos_received:
            raise ConnectionError("receiver disconnected before confirming EOS")

    def _wait(self, now: float) -> float:
        delays = [0.002]
        if self.writes:
            delays.append(self.writes[0][0] - now)
        if self.pace is not None and self.pace.available_at > now:
            delays.append(self.pace.available_at - now)
        return min(delays)

    def _offer(self, pool: ThreadPoolExecutor, now: float) -> None:
        if self.asset_ladder is not None:
            self.tx.offer_vod_ladder(self.asset_ladder, now, self._available_at(now), require_status=False)
        elif self.asset is not None:
            self._offer_vod()
        elif self.assembly is not None:
            self._offer_live(pool, now)

    def _offer_vod(self) -> None:
        assert self.asset is not None
        while self.tx.may_offer and not self.tx.exhausted:
            unit = next(self.asset, None)
            if unit is None:
                self.tx.exhausted = True
            else:
                self.tx.offer(unit)

    def _offer_live(self, pool: ThreadPoolExecutor, now: float) -> None:
        if self.tx.eos:
            return
        assert self.assembly is not None and self.encoder is not None
        self.captured = bisect.bisect_right(self.media_times, now, lo=self.captured)
        if self.encode is not None:
            if not self.encode.done():
                return
            unit = self.encode.result()
            self.tx.offer(unit, now=now)
            self.tx.events.append({"kind": "ENCODE_DONE", "time": now,
                                   "unit": unit.descriptor.unit_id, "qp": unit.descriptor.qp})
            self.encode = None
            self.tx.exhausted = self.assembly.plan() is None
        # A started message must finish even if its reference chain expires.
        # Feedback and TCP_INFO remain active while it drains.
        if self._partial_wire is not None or self.captured <= self.assembly.next_frame:
            return
        available = self._available_at(now)
        if ready := self.tx.take_live(self.assembly, self.captured, now, available):
            frames, intra = ready
            frame = frames.frame_ids[0]
            dyn_ref = bool(
                getattr(self.encoder, "supports_dynamic_reference", False)
                and self.tx.scheduler.policy.stage_stepping
                and (
                    not self.cfg.streaming.adaptive_suffix
                    or self.cfg.streaming.unified_rd_planner
                )
            )
            qp, ref_stage = self.tx.choose_encoding_plan(
                frame, len(frames.frame_ids), intra=intra, now=now,
                available=available, allow_dynamic_ref=dyn_ref,
            )
            self.tx.events.append({
                "kind": "ENCODE_START", "time": now, "unit": frame, "qp": qp,
                "t_capture": self.media_times[frame],
                "capture_wait_ms": (frames.pts_us[-1] - frames.pts_us[0]) / 1000,
            })
            if dyn_ref:
                self.encode = pool.submit(self.encoder.encode, frames, qp=qp, force_intra=intra,
                                          reference_stage=ref_stage)
            else:
                self.encode = pool.submit(self.encoder.encode, frames, qp=qp, force_intra=intra)


def run_sender(cfg: Config, args) -> dict:
    asset, asset_ladder = load_vod_asset(args.asset) if args.asset else (None, None)
    video = read_prepared(args.prepared) if args.prepared else None
    encoder = None
    if cfg.streaming.mode == "vod" and (asset is not None or asset_ladder is not None):
        source_hello = asset.hello if asset is not None else asset_ladder.hello  # type: ignore[union-attr]
        hello = replace(source_hello, delay_ms=cfg.streaming.delay_ms)
    else:
        from .cli import _seed

        _seed(cfg.seed)
        backend = build_backend(cfg.codec)
        hello = make_hello(cfg, backend, asset, video, asset_ladder=asset_ladder)
        encoder = backend.create_encoder()
        _warmup_live_cuda_codec(cfg, backend, encoder=encoder, height=hello.height, width=hello.width)
    asset_key = (
        asset.metadata["cache_key"] if asset is not None
        else (asset_ladder.cache_key if asset_ladder is not None else None)
    )
    policy = scheduler_for(cfg, args.prior, args.rd, hello=hello, asset_key=asset_key)
    if cfg.network.transport == "udp":
        from .udp_runtime import UdpSenderRuntime

        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as conn:
            conn.connect((args.host, args.port))
            tx = StreamSender(hello, cfg, policy)
            return UdpSenderRuntime(
                cfg, conn, tx, video=video, encoder=encoder, timeout=args.timeout, output=args.output
            ).run()
    with socket.create_connection((args.host, args.port), timeout=args.timeout) as conn:
        tx = StreamSender(hello, cfg, policy)
        return SenderRuntime(cfg, Channel(conn, args.timeout), tx, asset=asset, video=video,
                             encoder=encoder, timeout=args.timeout, output=args.output,
                             asset_ladder=asset_ladder).run()


def socket_demo(cfg: Config, args) -> dict:
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    effective = output / "effective.yaml"
    effective.write_text(yaml.safe_dump(cfg.to_dict()))
    ready = output / "receiver.ready.json"
    ready.unlink(missing_ok=True)
    root = [sys.executable, "-m", "sumi"]
    common = ["--config", str(effective), "--host", args.host, "--timeout", str(args.timeout)]
    rx_args = [*root, "run-receiver", *common, "--port", "0", "--ready-file", str(ready),
               "--output", str(output / "receiver")]
    with (output / "receiver.log").open("w") as rx_log:
        receiver = subprocess.Popen(rx_args, stdout=rx_log, stderr=subprocess.STDOUT)
        try:
            port = _wait_ready(ready, receiver, args.timeout)
            tx_args = [*root, "run-sender", *common, "--port", str(port),
                       "--output", str(output / "sender")]
            for key in ("asset", "prepared", "prior", "rd"):
                if path := getattr(args, key):
                    tx_args.extend([f"--{key}", str(path.resolve())])
            with (output / "sender.log").open("w") as tx_log:
                subprocess.run(tx_args, stdout=tx_log, stderr=subprocess.STDOUT,
                               timeout=args.timeout + 30, check=True)
            if receiver.wait(timeout=args.timeout + 10) != 0:
                raise RuntimeError(f"receiver failed. See {output / 'receiver.log'}")
        finally:
            if receiver.poll() is None:
                receiver.terminate()
                receiver.wait(timeout=10)
    sender = json.loads((output / "sender" / "sender.json").read_bytes())
    receiver_result = json.loads((output / "receiver" / "receiver.json").read_bytes())
    if cfg.network.transport == "tcp":
        for key in ("forward_application_bytes", "reverse_application_bytes"):
            if sender[key] != receiver_result[key]:
                raise RuntimeError(f"independent application byte accounting disagrees: {key}")
    result = {"sender": sender, "receiver": receiver_result, "byte_difference": 0, "independent_processes": True}
    write_json(output / "socket.json", result)
    return result


def _wait_ready(path: Path, process: subprocess.Popen, timeout: float) -> int:
    stop = time.monotonic() + timeout
    while time.monotonic() < stop and process.poll() is None:
        if path.exists():
            return int(json.loads(path.read_bytes())["port"])
        time.sleep(0.02)
    raise RuntimeError(f"receiver did not start. See {path.parent / 'receiver.log'}")


def run_command(args, cfg: Config) -> dict:
    commands = {"run-receiver": run_receiver, "run-sender": run_sender, "socket-demo": socket_demo}
    return commands[args.command](cfg, args)
