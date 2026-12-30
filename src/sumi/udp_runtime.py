"""Real Linux kernel UDP non-HOL-blocking live sender and receiver runtimes."""

from __future__ import annotations

import bisect
import math
import os
import select
import socket
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from .backends.contracts import DecodeResult, EncodedUnit
from .buffer import DecodeJob, ProgressiveReceiver
from .config import Config
from .mae_rc import (
    BW_NORMAL,
    BW_OVERUSING,
    BW_UNDERUSING,
    MAE_FB_HDR,
    MAE_PROBE_FB_HDR,
    MaeAimdRateController,
    MaeAlrDetector,
    MaeBitrateProber,
    MaeProbeBitrateEstimator,
    MaeProbeController,
    MaeShortWindowBitrateEstimator,
    MaeTrendlineEstimator,
)
from .media import FrameAssembler, VideoWriter, write_json
from .playback import Playback, summarize_e2e_latencies
from .protocol import (
    ACK,
    DATA,
    EOS,
    HELLO,
    STATUS,
    UNIT,
    Ack,
    ProgressivePacket,
    frame_message,
    read_unit,
    write_ack,
)
from .socket_runtime import ReceiverReadAudit, _AsyncFrameSink
from .streaming import ByteLedger, FeedbackState, StreamSender
from .udp_transport import (
    MAX_CHUNK_BYTES,
    PKT_DATA,
    PKT_EOS,
    PKT_FEEDBACK,
    PKT_HELLO,
    PKT_HELLO_ACK,
    PKT_PROBE_PAD,
    TIER_BASE,
    TIER_OPT,
    FeedbackPayload,
    UdpCongestionControl,
    UdpPacket,
    UdpReceiverReassembler,
    UdpSendScheduler,
    encode_ts_us,
)


def _configure_udp_socket(sock: socket.socket) -> None:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 * 1024 * 1024)
    sock.setblocking(False)


def wait_udp_hello(sock: socket.socket, timeout: float) -> tuple[bytes, int, tuple[str, int]]:
    """Receive fragmented UDP HELLO and acknowledge it reliably."""
    _configure_udp_socket(sock)
    reasm = UdpReceiverReassembler()
    stop = time.monotonic() + timeout
    peer: tuple[str, int] | None = None
    while time.monotonic() < stop:
        ready, _, _ = select.select([sock], [], [], 0.01)
        if not ready:
            continue
        while True:
            try:
                raw, addr = sock.recvfrom(4096)
            except BlockingIOError:
                break
            peer = addr
            try:
                pkt = UdpPacket.unpack(raw)
            except ValueError:
                continue
            hello_body, _, _, _ = reasm.observe_packet(pkt, len(raw), time.monotonic())
            if hello_body is not None:
                ack = UdpPacket(PKT_HELLO_ACK, TIER_BASE, 0, 0, 0, 1, 0, pkt.ts_us, b"").pack()
                for _ in range(2):
                    try:
                        sock.sendto(ack, peer)
                    except OSError:
                        pass
                return hello_body, len(hello_body) + 5, peer
    raise TimeoutError("UDP sender failed to negotiate HELLO")


class UdpReceiverRuntime:
    """Non-HOL UDP receiver sharing Playback, ProgressiveReceiver, and ReceiverReadAudit."""

    def __init__(
        self,
        cfg: Config,
        sock: socket.socket,
        peer: tuple[str, int],
        receiver: ProgressiveReceiver,
        output: Path,
        hello,
        timeout: float,
        model_load_ms: float,
        audit: ReceiverReadAudit | None = None,
    ) -> None:
        self.cfg = cfg
        self.sock = sock
        self.peer = peer
        self.receiver = receiver
        self.output = output
        self.hello = hello
        self.timeout = timeout
        self.model_load_ms = model_load_ms
        self.audit = audit
        self.ledger = ByteLedger()
        self.reasm = UdpReceiverReassembler()
        self.start = time.monotonic()
        self.feedback = FeedbackState(
            cfg.streaming.feedback_ms / 1000,
            measured_link=False,
            immediate_retire=hello.mode == "live" and cfg.streaming.immediate_retire,
        )
        self.peak_reserved = 0
        self.future: Future[tuple[DecodeResult, float]] | None = None
        self._last_fb_at = 0.0
        self._last_ack_snapshot_at = 0.0
        self._fb_seq = 0
        self._pending_reverse: list[bytes] = []
        self._unit_first_recv: dict[int, float] = {}
        self._wake_r: int | None = None
        self._wake_w: int | None = None
        self._mae_trend = MaeTrendlineEstimator() if cfg.streaming.mae_rate_control else None
        self._mae_bwe = MaeShortWindowBitrateEstimator() if cfg.streaming.mae_rate_control else None
        self._mae_probe_est = MaeProbeBitrateEstimator() if cfg.streaming.mae_rate_control else None

    def now(self) -> float:
        return time.monotonic() - self.start

    def run(self, hello_bytes: int) -> dict:
        _configure_udp_socket(self.sock)
        self.ledger.forward(HELLO, b"", hello_bytes)
        self._wake_r, self._wake_w = os.pipe()
        os.set_blocking(self._wake_r, False)
        os.set_blocking(self._wake_w, False)
        try:
            with (
                VideoWriter(
                    self.output / "reconstruction.nut",
                    self.hello.width,
                    self.hello.height,
                    self.hello.fps,
                    uncompressed=True,
                ) as writer,
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="codec-rx") as pool,
            ):
                async_sink = _AsyncFrameSink(
                    writer,
                    defer_flush=(self.hello.mode == "live" and len(self.hello.pts_us) <= 600),
                )
                try:
                    caps = self.hello.capabilities
                    lazy_render = bool(
                        (self.cfg.streaming.cancel_post_encode_opt and self.hello.mode == "live")
                        or (caps.incremental_entropy_decode and self.hello.mode != "live")
                        or (not caps.incremental_entropy_decode and caps.layers > 1)
                    )
                    defer_partial = bool(
                        not lazy_render
                        and self.hello.mode == "live"
                        and caps.incremental_entropy_decode
                    )
                    atomic_policy = (
                        self.cfg.streaming.policy
                        if self.cfg.streaming.policy in ("qp_only", "full_only", "stage5_only", "atomic_stage")
                        else None
                    )
                    playback = Playback(
                        self.hello,
                        self.receiver,
                        async_sink.write,
                        lazy_render=lazy_render,
                        defer_partial_prefix=defer_partial,
                        atomic_policy=atomic_policy,
                        max_useful_stage=self.cfg.streaming.max_useful_stage,
                        overlap_pre_decode=self.cfg.streaming.overlap_pre_decode,
                        adaptive_suffix=self.cfg.streaming.adaptive_suffix,
                        opportunistic_suffix=self.cfg.streaming.opportunistic_suffix,
                    )
                    self._loop(playback, pool)
                finally:
                    async_sink.close()
        finally:
            if self.receiver.in_flight is not None:
                self.receiver.fail_decode(self.receiver.in_flight)
            self.receiver.close()
            for fd in (self._wake_r, self._wake_w):
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            self._wake_r = self._wake_w = None
        rep = playback.report()
        result = {
            **rep,
            **self.ledger.report(),
            "transport": "udp",
            "mono_start": self.start,
            "udp_wire_bytes_received": self.reasm.rx_wire_bytes,
            "unit_first_recv": {str(k): round(v, 6) for k, v in self._unit_first_recv.items()},
            **summarize_e2e_latencies(rep.get("playback", []), self.hello.pts_us[0]),
            "model_load_ms": self.model_load_ms,
            "clock": "receiver monotonic since negotiated UDP HELLO",
            "elapsed_seconds": self.now(),
            "reconstruction_format": "NUT/rgb24",
            "peak_receive_reserved_bytes": self.peak_reserved,
            "max_units": self.receiver.max_units,
        }
        if self.audit is not None:
            result.update(self.audit.report())
        write_json(self.output / "receiver.json", result)
        return result

    def _loop(self, playback: Playback, pool: ThreadPoolExecutor) -> None:
        while self.now() < self.timeout:
            now = self.now()
            if self.reasm.pending_units:
                self._try_announce_units(playback, now)
            self._process_decoder(playback, pool, now)
            finished = playback.eos and playback.done and self.future is None
            rev = self.feedback.messages(playback, now, final=finished)
            if finished:
                rev.append(frame_message(EOS, b""))
                self._send_feedback(now, rev)
                # Repeat final EOS feedback robustly so reverse loss never stalls sender exit.
                end_drain = time.monotonic() + 0.12
                repeats = 0
                while time.monotonic() < end_drain:
                    ready, _, _ = select.select([self.sock], [], [], 0.015)
                    if ready:
                        while True:
                            try:
                                raw, _ = self.sock.recvfrom(4096)
                            except BlockingIOError:
                                break
                            try:
                                pkt = UdpPacket.unpack(raw)
                            except ValueError:
                                continue
                            if pkt.kind == PKT_EOS:
                                self._send_feedback(self.now(), [frame_message(EOS, b"")])
                    if repeats < 3:
                        self._send_feedback(self.now(), [frame_message(EOS, b"")])
                        repeats += 1
                return
            if (
                self.hello.mode == "live"
                and playback.done
                and not playback.eos
                and now - self.feedback.last_status >= 0.10
                and not any(len(m) >= 5 and m[4:5] == STATUS for m in rev)
            ):
                rev.append(self.feedback._status(playback, now))
            if (
                rev
                or self.reasm.should_send_nack(now)
                or (self._mae_probe_est is not None and self._mae_probe_est._latest is not None)
                or (now - self._last_fb_at >= 0.025 and self.reasm.highest_seq > 0)
            ):
                has_ack = any(len(m) >= 5 and m[4:5] == ACK for m in rev)
                if not has_ack and now - self._last_ack_snapshot_at >= 0.05 and self.receiver.states:
                    snap = tuple(
                        Ack(uid, st.received_offset, st.decoded_stage, st.reference_committed)
                        for uid, st in self.receiver.states.items()
                        if st.received_offset > 0
                    )
                    if snap:
                        rev.append(write_ack(snap))
                        self._last_ack_snapshot_at = now
                self._send_feedback(now, rev)
            self.reasm.prune_unit(self.receiver.retired_through)
            wait = max(0.0, min(0.003, playback.next_wakeup() - now))
            rlist = [self.sock] if self._wake_r is None else [self.sock, self._wake_r]
            ready, _, _ = select.select(rlist, [], [], wait)
            if self._wake_r is not None and self._wake_r in ready:
                try:
                    os.read(self._wake_r, 64)
                except OSError:
                    pass
            if self.sock in ready:
                self._drain_udp(playback)
        raise TimeoutError("UDP receiver deadline elapsed before playback drained")

    def _drain_udp(self, playback: Playback) -> None:
        for _ in range(64):
            try:
                raw, addr = self.sock.recvfrom(4096)
            except BlockingIOError:
                break
            self.peer = addr
            try:
                pkt = UdpPacket.unpack(raw)
            except ValueError:
                continue
            now = self.now()
            if pkt.kind == PKT_HELLO:
                # Duplicate HELLO from sender handshake retry — re-ACK immediately
                ack = UdpPacket(PKT_HELLO_ACK, TIER_BASE, 0, 0, 0, 1, 0, pkt.ts_us, b"").pack()
                try:
                    self.sock.sendto(ack, self.peer)
                except OSError:
                    pass
                continue
            if self._mae_trend is not None and pkt.kind in (PKT_DATA, PKT_PROBE_PAD):
                send_ms = self._mae_trend.observe_packet(pkt.ts_us, now, is_probe=(pkt.probe_id > 0))
                assert self._mae_bwe is not None
                send_s = send_ms / 1000.0 if send_ms is not None else None
                self._mae_bwe.observe(now, len(raw), send_s)
                if pkt.probe_id > 0 and send_s is not None and self._mae_probe_est is not None:
                    self._mae_probe_est.handle_probe(pkt.probe_id, send_s, now, len(raw))
            _, ready_units, ready_data, eos_now = self.reasm.observe_packet(pkt, len(raw), now)
            if ready_units:
                self._try_announce_units(playback, now)
            for uid, offset, chunk in ready_data:
                if uid in self.reasm.announced_units:
                    self._deliver_data(playback, uid, offset, chunk, now)
                elif uid > self.receiver.retired_through:
                    self.reasm.buffered_data.setdefault(uid, []).append((offset, chunk))
            if eos_now:
                playback.eos = True

    def _try_announce_units(self, playback: Playback, now: float) -> None:
        """Announce ready UNIT descriptors cleanly, allowing independent I-frames to jump gaps."""
        while self.reasm.pending_units:
            prior = self.receiver.last_announced
            progressed = False
            for uid in sorted(self.reasm.pending_units):
                if uid <= self.receiver.retired_through or uid in self.reasm.announced_units:
                    self.reasm.pending_units.pop(uid, None)
                    continue
                body = self.reasm.pending_units[uid]
                d = read_unit(body, self.hello)
                expected_frame = 0 if prior is None else prior.frame_ids[-1] + 1
                has_gap = d.frame_ids[0] > expected_frame
                gap_expired = (
                    expected_frame < playback.next_frame
                    or (
                        expected_frame < len(self.hello.pts_us)
                        and now >= playback.nominal(expected_frame) - 0.025
                    )
                )
                can_announce = False
                if prior is None:
                    can_announce = d.dependency is None and (not has_gap or gap_expired)
                elif d.is_intra and d.unit_id > prior.unit_id:
                    version_ok = (
                        d.reference_version is None
                        or prior.reference_version is None
                        or d.reference_version > prior.reference_version
                    )
                    can_announce = version_ok and (not has_gap or gap_expired)
                elif d.dependency == prior.key and not has_gap:
                    can_announce = True
                if not can_announce:
                    continue
                if len(self.receiver.states) >= self.receiver.max_units or (
                    self.receiver.reserved + d.full_size > self.receiver.max_bytes
                ):
                    break
                self.reasm.pending_units.pop(uid)
                # If an independent I-frame jumped a gap, discard obsolete older buffered units/data.
                if d.is_intra:
                    for old in [u for u in self.reasm.pending_units if u < uid]:
                        del self.reasm.pending_units[old]
                    for old in [u for u in self.reasm.buffered_data if u < uid]:
                        del self.reasm.buffered_data[old]
                playback.begin_unit(d)
                self.ledger.forward(UNIT, body, len(body) + 5)
                self.peak_reserved = max(self.peak_reserved, self.receiver.reserved)
                self.reasm.announced_units.add(uid)
                self.reasm.highest_announced_unit = max(self.reasm.highest_announced_unit, uid)
                for offset, chunk in self.reasm.buffered_data.pop(uid, []):
                    self._deliver_data(playback, uid, offset, chunk, now)
                progressed = True
                break
            if not progressed:
                break

    def _deliver_data(self, playback: Playback, uid: int, offset: int, chunk: bytes, now: float) -> None:
        if uid <= self.receiver.retired_through:
            return
        self._unit_first_recv.setdefault(uid, now)
        pkt = ProgressivePacket(self.hello.stream_id, uid, offset, chunk)
        body = pkt.serialize()
        self.ledger.forward(DATA, body, len(body) + 5)
        playback.receive(pkt, now)
        self.feedback.observe(len(chunk))

    def _send_feedback(self, now: float, rev: list[bytes]) -> None:
        self._last_fb_at = now
        self._fb_seq += 1
        out_rev = list(rev)
        if self._mae_trend is not None and self._mae_bwe is not None:
            short_bps = self._mae_bwe.bitrate_bps() or 0.0
            out_rev.append(
                MAE_FB_HDR.pack(
                    b"M",
                    self._mae_trend.hypothesis,
                    float(self._mae_trend.hypothesis_aggressive),
                    float(short_bps),
                )
            )
            if self._mae_probe_est is not None:
                pe = self._mae_probe_est.fetch_latest()
                if pe is not None:
                    cid, n_pkts, saturated, n_bytes, p_bps = pe
                    out_rev.append(
                        MAE_PROBE_FB_HDR.pack(
                            b"Q", cid, min(255, n_pkts), 1 if saturated else 0, n_bytes, float(p_bps)
                        )
                    )
        fb = self.reasm.build_feedback(now, out_rev)
        raw = UdpPacket(
            PKT_FEEDBACK, TIER_BASE, self._fb_seq, 0, 0, 1, 0, encode_ts_us(now), fb.pack()
        ).pack()
        try:
            self.sock.sendto(raw, self.peer)
            self.ledger.reverse(len(raw))
        except OSError:
            pass

    def _process_decoder(self, playback: Playback, pool: ThreadPoolExecutor, now: float) -> None:
        if self.future is not None and self.future.done():
            self._decoded(playback, *self.future.result())
            self.future = None
        playback.advance(now)
        if self.future is None and (job := playback.decode_ready(now)) is not None:
            self.future = pool.submit(self._execute_decode, job)

    def _execute_decode(self, job: DecodeJob) -> tuple[DecodeResult, float]:
        try:
            result = job.run(self.receiver.decoder)
            return result, self.now()
        finally:
            if self._wake_w is not None:
                try:
                    os.write(self._wake_w, b"\x01")
                except OSError:
                    pass

    def _decoded(self, playback: Playback, result: DecodeResult, now: float) -> None:
        job = self.receiver.in_flight
        assert job is not None
        playback.decoded(job, result, now)
        if not job.descriptor.is_intra and (
            job.render or (result.reference_committed and self.feedback.decode_ms <= 0.0)
        ):
            ms = playback.effective_render_decode_ms() or result.cost.elapsed_ms
            self.feedback.decode_ms = (
                ms if self.feedback.decode_ms <= 0.0 else 0.7 * self.feedback.decode_ms + 0.3 * ms
            )


class UdpSenderRuntime:
    """Non-HOL UDP sender with paced CC, Stage-1 Tier-0 priority, instant stale purge, and cancelable TIER_OPT."""

    QUEUE_LIMIT_BYTES = 24_576

    def __init__(
        self,
        cfg: Config,
        sock: socket.socket,
        tx: StreamSender,
        *,
        video,
        encoder,
        timeout: float,
        output: Path,
    ) -> None:
        self.cfg = cfg
        self.sock = sock
        self.tx = tx
        self.encoder = encoder
        self.timeout = timeout
        self.output = output
        self.assembly = FrameAssembler(
            video, tx.hello.capabilities, tx.hello.capabilities.effective_gop(cfg.streaming.gop_frames)
        )
        self.cc = UdpCongestionControl(
            cfg.network.initial_estimate_mbps,
            cfg.network.rtt_ms,
            suffix_probe=cfg.streaming.suffix_probe,
        )
        self.udp = UdpSendScheduler(
            unit_ordered_opt=(tx.hello.capabilities.max_active_decode_sessions == 1),
        )
        self.start = time.monotonic()
        self.eos_received = False
        self.encode: Future[EncodedUnit] | None = None
        self.captured = 0
        self.media_times = tuple((pts - tx.hello.pts_us[0]) / 1e6 for pts in tx.hello.pts_us)
        self._abandoned_synced: set[int] = set()
        self._abandoned_purged_bytes = 0
        self._last_pto_check = 0.0
        self._last_telemetry_at = -1.0
        self._last_fb_seq = 0
        self._last_series_at = -1.0
        self._timeseries: list[dict[str, float | int]] = []
        self._unit_timings: dict[int, dict[str, float | int | None]] = {}
        self._inflight_encode_timing: dict[str, float | int] | None = None
        init_mae_bps = cfg.network.initial_estimate_mbps * 1e6
        self._mae_aimd = (
            MaeAimdRateController(init_mae_bps)
            if cfg.streaming.mae_rate_control
            else None
        )
        self._mae_alr = MaeAlrDetector() if cfg.streaming.mae_rate_control else None
        self._mae_probe_ctrl = (
            MaeProbeController(init_mae_bps, max_bps=max(5_500_000.0, 1.15 * init_mae_bps))
            if cfg.streaming.mae_rate_control
            else None
        )
        self._mae_prober = MaeBitrateProber() if cfg.streaming.mae_rate_control else None
        if self._mae_alr is not None and self._mae_aimd is not None:
            self._mae_alr.set_estimated_bitrate(self._mae_aimd.target_bps)
        self._mae_next_send_at = 0.0
        self._mae_bw_state = BW_NORMAL
        self._mae_aggressive_state = 1.0
        self._mae_max_aggressive = 1.0
        self._mae_tight_vbv_frames = 0
        self._mae_enc_frames = 0
        self._mae_last_probe_recover = -1.0
        self._mae_last_loss_at = -10.0
        self._mae_last_overuse_at = -10.0
        self._mae_saw_overuse = False
        self._mae_probe_applied = 0
        self._mae_probe_pad_bytes = 0
        self._mae_probe_media_bytes = 0
        self._mae_loss_slow = 0.0
        self._mae_last_fb_at = -1.0
        self._mae_prev_retrans = 0
        self._mae_probe_recover_events = 0
        self._wake_r: int | None = None
        self._wake_w: int | None = None

    def _negotiate_hello(self) -> None:
        _configure_udp_socket(self.sock)
        hello_wire = self.tx.message(0.0, 0.0)
        assert hello_wire is not None and hello_wire[4:5] == HELLO
        hello_body = hello_wire[5:]
        chunks = [hello_body[i : i + MAX_CHUNK_BYTES] for i in range(0, len(hello_body), MAX_CHUNK_BYTES)]
        stop = time.monotonic() + min(15.0, self.timeout)
        last_tx = 0.0
        while time.monotonic() < stop:
            now_m = time.monotonic()
            if now_m - last_tx >= 0.04:
                for idx, chunk in enumerate(chunks):
                    pkt = UdpPacket(
                        PKT_HELLO, TIER_BASE, 0, 0, idx, len(chunks), idx * MAX_CHUNK_BYTES,
                        encode_ts_us(now_m - self.start), chunk,
                    ).pack()
                    try:
                        self.sock.send(pkt)
                    except OSError:
                        pass
                last_tx = now_m
            ready, _, _ = select.select([self.sock], [], [], 0.01)
            if not ready:
                continue
            while True:
                try:
                    raw = self.sock.recv(4096)
                except BlockingIOError:
                    break
                try:
                    pkt = UdpPacket.unpack(raw)
                except ValueError:
                    continue
                if pkt.kind == PKT_HELLO_ACK:
                    self.tx.sent(hello_wire)
                    return
        raise TimeoutError("UDP sender timed out waiting for HELLO_ACK")

    def run(self) -> dict:
        self._negotiate_hello()
        self.start = time.monotonic()
        if isinstance(self.output, Path):
            write_json(self.output / "media_clock.json", {"mono_start": self.start})
        self._wake_r, self._wake_w = os.pipe()
        os.set_blocking(self._wake_r, False)
        os.set_blocking(self._wake_w, False)
        try:
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="codec-tx") as pool:
                self._loop(pool)
        finally:
            if self.encoder is not None:
                self.encoder.close()
            for fd in (self._wake_r, self._wake_w):
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            self._wake_r = self._wake_w = None
        final_ti = self.cc.telemetry_dict(
            self.udp.queued_bytes(),
            len(self.udp.unacked),
            inflight_bytes=self.udp.inflight_bytes(),
            now=time.monotonic() - self.start,
        )
        report = {
            **self.tx.ledger.report(),
            "transport": "udp",
            "mono_start": self.start,
            "udp_wire_bytes_sent": self.udp.wire_bytes_sent,
            "udp_retrans_packets": self.cc.retrans_packets,
            "udp_retrans_bytes": self.cc.retrans_bytes,
            "udp_abandoned_purged_bytes": self._abandoned_purged_bytes,
            "udp_cancelled_opt_bytes": self.udp.cancelled_opt_bytes,
            "udp_cancelled_opt_packets": self.udp.cancelled_opt_packets,
            "unit_timings": [self._unit_timings[k] for k in sorted(self._unit_timings)],
            "timeseries": self._timeseries,
            "events": self.tx.events,
            "effective_config": self.cfg.to_dict(),
            "max_units": self.tx.max_units,
            "scheduler": self.tx.scheduler_metrics(),
            "elapsed_seconds": time.monotonic() - self.start,
            "pacing": (
                "kernel-udp-non-hol (mae-nsdi26-aimd+selective-nack)"
                if self._mae_aimd is not None
                else "kernel-udp-non-hol (delay-loss-cc+selective-nack)"
            ),
            "tcp_info_final": final_ti,
        }
        if self._mae_aimd is not None:
            report["mae_telemetry"] = {
                "final_target_mbps": round(self._mae_aimd.target_bps / 1e6, 3),
                "overuse_events": int(self._mae_aimd.overuse_events),
                "max_aggressive_state": round(self._mae_max_aggressive, 3),
                "tight_vbv_frames": int(self._mae_tight_vbv_frames),
                "encoded_frames": int(self._mae_enc_frames),
                "probe_recover_events": int(self._mae_probe_recover_events),
                "probe_clusters_created": (
                    int(self._mae_probe_ctrl.clusters_created) if self._mae_probe_ctrl is not None else 0
                ),
                "probe_estimates_applied": int(self._mae_probe_applied),
                "probe_media_bytes": int(self._mae_probe_media_bytes),
                "probe_pad_bytes": int(self._mae_probe_pad_bytes),
            }
        write_json(self.output / "sender.json", report)
        return report

    def _sync_telemetry(self, now: float) -> float:
        queued = self.udp.queued_bytes()
        mand_queued = self.udp.mandatory_queued_bytes()
        full_inf = self.udp.inflight_bytes()
        if now - self._last_telemetry_at >= 0.008 or self._last_telemetry_at < 0:
            ti = self.cc.telemetry_dict(
                mand_queued if self.cfg.streaming.cancel_post_encode_opt else queued,
                len(self.udp.unacked),
                inflight_bytes=full_inf,
                now=now,
            )
            ti["total_queued_bytes"] = int(queued)
            if self.cfg.streaming.suffix_probe or self.cfg.streaming.opportunistic_suffix:
                # Decouple cancelable low-priority suffixes from mandatory backlog accounting U.
                ti["inflight_bytes"] = self.udp.mandatory_inflight_bytes()
            if self.cfg.streaming.suffix_probe:
                base_credit = self.cc.probe_credit_bytes(
                    now, queued_bytes=queued, inflight_bytes=full_inf
                )
                mae_credit = (
                    self._mae_prober.pending_credit_bytes(now)
                    if self._mae_prober is not None
                    else 0
                )
                ti["probe_credit_bytes"] = max(base_credit, mae_credit)
            if self._mae_aimd is not None:
                loss_active = self.cc.loss_ewma >= 0.025
                wire_overhead = 1.05 * (1.25 if loss_active else 1.0)
                mae_target_bps = max(150_000.0, min(20_000_000.0, self._mae_aimd.target_bps / wire_overhead))
                ti["mae_target_bytes_s"] = mae_target_bps / 8.0
                ti["mae_aggressive_state"] = self._mae_aggressive_state
            self.tx.observe_kernel_telemetry(ti, now)
            self._last_telemetry_at = now
        if now - self._last_series_at >= 0.025 or self._last_series_at < 0:
            jitter_guard = self.cc._jitter_guard_ms()
            q_ms = max(0.0, self.cc.srtt_ms - (self.cc.min_rtt_ms + 1.8 * jitter_guard))
            pace_mbps = (
                self._mae_aimd.target_bps / 1e6
                if self._mae_aimd is not None
                else self.cc.pacing_bps * 8.0 / 1e6
            )
            self._timeseries.append({
                "t": round(now, 4),
                "pacing_mbps": round(pace_mbps, 4),
                "delivery_mbps": round(self.cc.delivery_bps * 8.0 / 1e6, 4),
                "srtt_ms": round(self.cc.srtt_ms, 2),
                "q_ms": round(q_ms, 2),
                "queued_bytes": int(queued),
                "mandatory_queued_bytes": int(mand_queued),
                "inflight_bytes": int(self.udp.inflight_bytes()),
                "cancelled_cum_bytes": int(self.udp.cancelled_opt_bytes),
                "loss_ewma": round(self.cc.loss_ewma, 4),
            })
            self._last_series_at = now
        q_est = mand_queued if self.cfg.streaming.cancel_post_encode_opt else queued
        pace_Bps = (
            max(1e4, self._mae_aimd.target_bps / 8.0)
            if self._mae_aimd is not None
            else max(1e4, self.cc.pacing_bps)
        )
        return now + q_est / pace_Bps

    def _prune_expired_opt(self, now: float) -> None:
        if not self.cfg.streaming.cancel_post_encode_opt:
            return
        deadlines = {
            uid: self.tx.deadline(p.unit.descriptor.frame_ids[-1])
            for uid, p in self.tx.pending.items()
            if not p.abandoned
        }
        if not deadlines:
            return
        eff_rate = self.cc.effective_rate_bps(
            self.udp.queued_bytes(),
            len(self.udp.unacked),
            inflight_bytes=self.udp.inflight_bytes(),
            now=now,
        )
        stage_bounds = {
            uid: tuple(pt.end_offset for pt in p.unit.descriptor.prefixes)
            for uid, p in self.tx.pending.items()
            if not p.abandoned
        }
        adaptive_suffix = self.cfg.streaming.adaptive_suffix
        opportunistic = self.cfg.streaming.opportunistic_suffix
        jitter_guard = self.cc._jitter_guard_ms()
        frame_period_s = 1.0 / max(1.0, float(self.tx.hello.fps))
        q_s = max(0.0, self.cc.srtt_ms - (self.cc.min_rtt_ms + 1.8 * jitter_guard)) / 1000.0
        rttvar_s = max(0.0, self.cc.rttvar_ms / 1000.0)
        mand_units_queued = {
            item.unit_id
            for _, _, _, _, _, item in self.udp._heap
            if not item.acked and not item.cancelled and item.priority < self.udp.PRIO_OPT
        }
        # Mandatory-first preemption: purge queued TIER_OPT iff >=2 frames have unsent mandatory
        # cores competing in the sender queue, standing bottleneck queue reaches >= 1/4 frame,
        # or MAE's 100 ms Trendline detects overuse / rising aggressive_state > 1.5 (0-RTT MAE!).
        multi_unit_backlog = len(mand_units_queued) >= 2
        mae_overused = self._mae_aimd is not None and (
            self._mae_aggressive_state > 1.5 or self._mae_bw_state == BW_OVERUSING
        )
        congested_opt = opportunistic and (
            multi_unit_backlog or q_s >= 0.25 * frame_period_s or mae_overused
        )
        suffix_dec_margin = (
            0.001 if (self.cfg.streaming.suffix_probe or opportunistic)
            else (0.005 if adaptive_suffix else 0.0)
        )
        cancel_next = adaptive_suffix and (not opportunistic or multi_unit_backlog)
        est_dec_s = self.tx.decoder_ms / 1000.0 if self.tx.decoder_ms > 0.0 else 0.5 * frame_period_s
        cancelled = self.udp.prune_expired_optional(
            deadlines,
            now,
            eff_rate,
            self.cc.srtt_ms / 2000.0,
            est_dec_s + suffix_dec_margin,
            stage_bounds=stage_bounds,
            cancel_when_next_queued=cancel_next,
            self_slack_margin_s=(2.0 * rttvar_s) if opportunistic else (0.025 if adaptive_suffix else 0.0),
            force_cancel_all=congested_opt,
        )
        for uid, min_off, nbytes in cancelled:
            self.tx.mark_opt_cancelled(uid, min_off)
            if uid in self._unit_timings:
                self._unit_timings[uid]["cancelled_opt_bytes"] = (
                    int(self._unit_timings[uid].get("cancelled_opt_bytes") or 0) + nbytes
                )
            self.tx.events.append({
                "kind": "OPT_ENHANCEMENT_CANCELLED",
                "time": now,
                "unit": uid,
                "offset": min_off,
                "bytes": nbytes,
            })

    def _sync_abandoned_and_retired(self) -> None:
        self.udp.retire_through(self.tx.retired_through)
        for uid, p in self.tx.pending.items():
            if p.abandoned and uid not in self._abandoned_synced:
                self._abandoned_synced.add(uid)
                self._abandoned_purged_bytes += self.udp.abandon_unit(uid)

    def _loop(self, pool: ThreadPoolExecutor) -> None:
        while not self.eos_received:
            now = time.monotonic() - self.start
            if now > self.timeout:
                raise TimeoutError("UDP sender timed out waiting for receiver drain")
            self._offer_live(pool, now)
            self._sync_abandoned_and_retired()
            self._enqueue_stream_messages(now)
            self._pace_udp(now)
            self._read_feedback(now)

    def _enqueue_stream_messages(self, now: float) -> None:
        avail = self._sync_telemetry(now)
        loss_active = self.cc.loss_ewma >= 0.025
        progressive = self.cfg.streaming.selective_prefix_split
        cancel_opt = self.cfg.streaming.cancel_post_encode_opt
        live_done = self.tx.hello.mode == "live" and self.tx.playback_frame >= len(self.tx.hello.pts_us)
        if live_done:
            self.udp.retire_through(0xFFFFFFFE)
        for _ in range(8):
            if not live_done:
                if cancel_opt:
                    if (
                        self.udp.mandatory_queued_bytes() > self.QUEUE_LIMIT_BYTES
                        or self.udp.queued_bytes() > 2 * self.QUEUE_LIMIT_BYTES
                    ):
                        break
                elif self.udp.queued_bytes() > self.QUEUE_LIMIT_BYTES:
                    break
            wire = self.tx.message(now, avail)
            if wire is None:
                break
            kind, body = wire[4:5], wire[5:]
            self.tx.sent(wire)
            if kind == UNIT:
                d = read_unit(body, self.tx.hello)
                self.udp.enqueue_unit_control(d.unit_id, body, duplicate=loss_active)
            elif kind == DATA:
                pkt = ProgressivePacket.deserialize(body)
                pending = self.tx.pending.get(pkt.unit_id)
                d = pending.unit.descriptor if pending is not None else None
                self._enqueue_data_packet(
                    pkt, d, progressive=progressive, cancel_opt=cancel_opt
                )
                q_est = self.udp.mandatory_queued_bytes() if cancel_opt else self.udp.queued_bytes()
                avail = now + q_est / max(1e4, self.cc.pacing_bps)
            elif kind == EOS:
                self.udp.enqueue_eos()
                break

    def _enqueue_data_packet(
        self, pkt: ProgressivePacket, d, *, progressive: bool, cancel_opt: bool
    ) -> None:
        if self._mae_prober is not None:
            self._mae_prober.on_incoming_packet(len(pkt.payload), time.monotonic() - self.start)
        start = pkt.byte_offset
        end = start + len(pkt.payload)
        if d is not None and not d.is_intra and d.reference_stage < d.full_stage and (cancel_opt or progressive):
            ref_end = d.end_offset(d.reference_stage)
            s1_end = d.end_offset(1)
            # Keep single-MTU frames (<= 1 chunk) atomic on TIER_BASE to avoid sub-MSS header bloat.
            if start == 0 and end <= MAX_CHUNK_BYTES:
                self.udp.enqueue_data_span(pkt.unit_id, start, pkt.payload, tier=TIER_BASE)
                return
            # Split mandatory prefix [0, ref_end) from optional cancelable enhancement [ref_end, full)
            if start >= ref_end:
                self.udp.enqueue_data_span(pkt.unit_id, start, pkt.payload, tier=TIER_OPT)
                return
            if start < ref_end < end:
                opt_cut = ref_end - start
                self._enqueue_mandatory_span(
                    pkt.unit_id, start, pkt.payload[:opt_cut], s1_end=s1_end,
                    ref_stage=d.reference_stage, progressive=progressive,
                )
                self.udp.enqueue_data_span(pkt.unit_id, ref_end, pkt.payload[opt_cut:], tier=TIER_OPT)
                return
            self._enqueue_mandatory_span(
                pkt.unit_id, start, pkt.payload, s1_end=s1_end,
                ref_stage=d.reference_stage, progressive=progressive,
            )
            return
        # Atomic frame (Native DCVC-LD, Stage-5-Only, or I-frame)
        self.udp.enqueue_data_span(pkt.unit_id, start, pkt.payload, tier=TIER_BASE)

    def _enqueue_mandatory_span(
        self,
        unit_id: int,
        start: int,
        payload: bytes,
        *,
        s1_end: int,
        ref_stage: int,
        progressive: bool,
    ) -> None:
        # Keep the mandatory reference prefix [0, ref_end) unified on TIER_BASE without sub-MSS splitting.
        _ = (s1_end, ref_stage, progressive)
        self.udp.enqueue_data_span(unit_id, start, payload, tier=TIER_BASE)

    def _pace_udp(self, now: float) -> None:
        self._prune_expired_opt(now)
        if now - self._last_pto_check >= 0.010:
            self.udp.schedule_timeouts(now, self.cc.srtt_ms, self.cc.rttvar_ms)
            self._last_pto_check = now
        if self._mae_aimd is not None and self._mae_prober is not None:
            mae_cwnd = min(
                self.cc.max_inflight_bytes(),
                max(
                    14.0 * MAX_CHUNK_BYTES,
                    1.25
                    * (self._mae_aimd.target_bps / 8.0)
                    * (max(0.020, self.cc.min_rtt_ms / 1000.0) + 0.020),
                ),
            )
            for _ in range(16):
                cluster = self._mae_prober.current_cluster(now)
                if cluster is None or now < self._mae_prober.next_probe_time(now):
                    break
                if cluster.sent_probes == 0 and self.udp.inflight_bytes() > mae_cwnd:
                    break
                while self.udp._heap and (self.udp._heap[0][-1].acked or self.udp._heap[0][-1].cancelled):
                    self.udp.pop_next(now)
                if self.udp._heap and self.udp._heap[0][-1].priority != self.udp.PRIO_CTRL:
                    item = self.udp.pop_next(now, probe_id=cluster.cluster_id)
                    if item is not None:
                        try:
                            self.sock.send(item.wire_bytes)
                        except OSError:
                            break
                        if item.pkt.kind == PKT_DATA and item.unit_id in self._unit_timings:
                            ut = self._unit_timings[item.unit_id]
                            if ut["t_first_send"] is None:
                                ut["t_first_send"] = round(now, 6)
                            ut["t_last_send"] = round(now, 6)
                        wlen = len(item.wire_bytes)
                        self.cc.on_sent(wlen, now, is_retrans=item.is_retrans)
                        if self._mae_alr is not None:
                            self._mae_alr.on_bytes_sent(wlen, now)
                        self._mae_prober.probe_sent(now, wlen)
                        self._mae_probe_media_bytes += wlen
                        self._mae_next_send_at = max(self._mae_next_send_at, now)
                        now = time.monotonic() - self.start
                        continue
                pad_len = self._mae_prober.recommended_pad_bytes(MAX_CHUNK_BYTES)
                pad_wire = UdpPacket(
                    PKT_PROBE_PAD, TIER_OPT, 0, 0, 0, 1, 0, encode_ts_us(now),
                    b"\x00" * pad_len, probe_id=cluster.cluster_id,
                ).pack()
                try:
                    self.sock.send(pad_wire)
                except OSError:
                    break
                wlen = len(pad_wire)
                self.udp.wire_bytes_sent += wlen
                self.cc.on_sent(wlen, now, is_retrans=False)
                if self._mae_alr is not None:
                    self._mae_alr.on_bytes_sent(wlen, now)
                self._mae_prober.probe_sent(now, wlen)
                self._mae_probe_pad_bytes += wlen
                self._mae_next_send_at = max(self._mae_next_send_at, now)
                now = time.monotonic() - self.start
        for _ in range(16):
            if not self.udp._heap:
                break
            top_item = self.udp._heap[0][-1]
            top_prio = top_item.priority
            if self._mae_aimd is not None:
                if top_prio != self.udp.PRIO_CTRL:
                    if now < self._mae_next_send_at:
                        break
                    mae_cwnd = min(
                        self.cc.max_inflight_bytes(),
                        max(
                            14.0 * MAX_CHUNK_BYTES,
                            1.25
                            * (self._mae_aimd.target_bps / 8.0)
                            * (max(0.020, self.cc.min_rtt_ms / 1000.0) + 0.020),
                        ),
                    )
                    if top_prio != self.udp.PRIO_RETX and self.udp.inflight_bytes() > mae_cwnd:
                        break
            else:
                bypass_cc = top_prio == self.udp.PRIO_CTRL
                bypass_cwnd = top_prio == self.udp.PRIO_RETX
                if not self.cc.can_send(
                    now, self.udp.inflight_bytes(), bypass_cc=bypass_cc, bypass_cwnd=bypass_cwnd
                ):
                    break
            item = self.udp.pop_next(now)
            if item is None:
                break
            try:
                self.sock.send(item.wire_bytes)
            except OSError:
                break
            if item.pkt.kind == PKT_DATA and item.unit_id in self._unit_timings:
                ut = self._unit_timings[item.unit_id]
                if ut["t_first_send"] is None:
                    ut["t_first_send"] = round(now, 6)
                ut["t_last_send"] = round(now, 6)
            self.cc.on_sent(len(item.wire_bytes), now, is_retrans=item.is_retrans)
            if self._mae_alr is not None:
                self._mae_alr.on_bytes_sent(len(item.wire_bytes), now)
            if self._mae_aimd is not None:
                pace_Bps = max(
                    180_000.0 / 8.0,
                    2.5 * max(self._mae_aimd.target_bps / 8.0, self.cc.delivery_bps),
                )
                self._mae_next_send_at = (
                    max(now - 0.002, self._mae_next_send_at) + len(item.wire_bytes) / pace_Bps
                )
            now = time.monotonic() - self.start
        self.cc.observe_queue_state(
            now, queued_bytes=self.udp.queued_bytes(), inflight_bytes=self.udp.inflight_bytes()
        )

    def _read_feedback(self, now: float) -> None:
        wait_s = 0.0015
        if self._mae_prober is not None and self._mae_prober.is_probing(now):
            wait_s = min(0.0005, max(0.00005, self._mae_prober.next_probe_time(now) - now))
        rlist = [self.sock] if self._wake_r is None else [self.sock, self._wake_r]
        ready, _, _ = select.select(rlist, [], [], wait_s)
        if self._wake_r is not None and self._wake_r in ready:
            try:
                os.read(self._wake_r, 64)
            except OSError:
                pass
        if self.sock not in ready:
            return
        for _ in range(32):
            try:
                raw = self.sock.recv(4096)
            except BlockingIOError:
                break
            try:
                pkt = UdpPacket.unpack(raw)
            except ValueError:
                continue
            if pkt.kind != PKT_FEEDBACK:
                continue
            if pkt.seq and pkt.seq <= self._last_fb_seq:
                continue
            if pkt.seq:
                self._last_fb_seq = pkt.seq
            now = time.monotonic() - self.start
            fb = FeedbackPayload.unpack(pkt.payload)
            self.cc.on_feedback(
                fb, now, inflight_bytes=self.udp.inflight_bytes(), queued_bytes=self.udp.queued_bytes()
            )
            self.udp.on_feedback(fb, now, self.cc.srtt_ms)
            self.tx.ledger.reverse(len(raw))
            for frame in fb.reverse_frames:
                if (
                    self._mae_aimd is not None
                    and self._mae_prober is not None
                    and self._mae_probe_ctrl is not None
                    and len(frame) == MAE_PROBE_FB_HDR.size
                    and frame.startswith(b"Q")
                ):
                    _, cid, n_pkts, pflags, n_bytes, raw_probe_bps = MAE_PROBE_FB_HDR.unpack(frame)
                    _saturated = bool(pflags & 1)
                    valid_bps = self._mae_prober.validate_feedback(cid, n_pkts, n_bytes, raw_probe_bps, now)
                    if valid_bps is not None and self._mae_bw_state != BW_OVERUSING:
                        # Upward recovery probes never cut an already-working BW_NORMAL rate on
                        # netem jitter; still report the measured value to ProbeController for backoff.
                        if valid_bps <= self._mae_aimd.target_bps:
                            self._mae_probe_ctrl.set_estimated_bitrate(
                                valid_bps, now, is_probe_result=True, allow_chain=False
                            )
                            self._mae_probe_ctrl.estimated_bitrate = self._mae_aimd.target_bps
                            continue
                        new_t = self._mae_aimd.set_estimate(valid_bps, now)
                        self._mae_probe_applied += 1
                        if self._mae_alr is not None:
                            self._mae_alr.set_estimated_bitrate(new_t)
                        jitter_guard = self.cc._jitter_guard_ms()
                        q_ms = max(0.0, self.cc.srtt_ms - (self.cc.min_rtt_ms + 1.8 * jitter_guard))
                        fb_loss = fb.loss_permille / 1000.0
                        delay_inc = self._mae_aggressive_state > 1.25 or q_ms >= 8.0
                        loss_lim = fb_loss >= 0.10 or (now - self._mae_aimd.last_loss_cut_t) < 0.60
                        for c in self._mae_probe_ctrl.set_estimated_bitrate(
                            new_t,
                            now,
                            is_probe_result=True,
                            delay_increased=delay_inc,
                            loss_limited=loss_lim,
                            allow_chain=(self.cc.loss_ewma < 0.020),
                        ):
                            self._mae_prober.create_cluster(c)
                    continue
                if (
                    self._mae_aimd is not None
                    and len(frame) == MAE_FB_HDR.size
                    and frame.startswith(b"M")
                ):
                    _, bw_st, agg_st, short_bps = MAE_FB_HDR.unpack(frame)
                    prev_bw = self._mae_bw_state
                    self._mae_bw_state = int(bw_st)
                    self._mae_aggressive_state = float(agg_st)
                    self._mae_max_aggressive = max(self._mae_max_aggressive, self._mae_aggressive_state)
                    fb_loss = fb.loss_permille / 1000.0
                    inst_loss = max(self.cc.loss_ewma, fb_loss)
                    rtt_s = max(0.010, self.cc.srtt_ms / 1000.0)
                    eff_acked = short_bps if short_bps > 0.0 else None
                    if bw_st == BW_OVERUSING or self._mae_aggressive_state > 1.5:
                        self._mae_last_overuse_at = now
                        self._mae_saw_overuse = True
                    jitter_guard = self.cc._jitter_guard_ms()
                    q_ms = max(0.0, self.cc.srtt_ms - (self.cc.min_rtt_ms + 1.8 * jitter_guard))
                    clean_probe_ok = False
                    deliv_bps = self.cc.delivery_bps * 8.0
                    if self.cfg.streaming.suffix_probe:
                        rtx_now = self.cc.retrans_packets
                        rtx_delta = max(0, rtx_now - self._mae_prev_retrans)
                        self._mae_prev_retrans = rtx_now
                        has_loss_event = fb.loss_permille > 0 or bool(fb.missing_seqs) or rtx_delta > 0
                        if has_loss_event:
                            self._mae_last_loss_at = now
                        dt_fb = (
                            0.02
                            if self._mae_last_fb_at < 0.0
                            else max(0.0, min(0.5, now - self._mae_last_fb_at))
                        )
                        self._mae_last_fb_at = now
                        alpha_slow = 1.0 - math.exp(-dt_fb / 2.5)
                        loss_sample = max(fb_loss, 0.02 if rtx_delta > 0 else 0.0)
                        self._mae_loss_slow = (
                            (1.0 - alpha_slow) * self._mae_loss_slow + alpha_slow * loss_sample
                        )
                        clean_probe_ok = (
                            bw_st == BW_NORMAL
                            and self._mae_aggressive_state <= 1.2
                            and q_ms < 2.0
                            and inst_loss < 0.005
                            and self._mae_loss_slow < 0.005
                            and (now - self._mae_last_loss_at) >= max(1.5, 10.0 * rtt_s)
                            and (now - self._mae_last_overuse_at) >= max(0.35, 4.0 * rtt_s)
                            and (now - self._mae_aimd.last_loss_cut_t) >= 2.0
                            and (
                                self._mae_aimd.overuse_events > 0
                                or self._mae_aimd.link_cap_kbps is not None
                            )
                            and self.udp.queued_bytes() == 0
                        )
                        if clean_probe_ok and deliv_bps > 0.0:
                            eff_acked = max(short_bps, 0.85 * deliv_bps)
                    self._mae_aimd.update(
                        now,
                        bw_st,
                        eff_acked,
                        inst_loss,
                        rtt_s=rtt_s,
                    )
                    if clean_probe_ok and deliv_bps > 0.0:
                        # Suffix-as-a-Probe recovery: break WebRTC/MAE's app-limited death spiral
                        # after brief periodic I-frame bursts once sustained loss & queue are zero.
                        cap_bps = min(self._mae_aimd.max_bps, 0.85 * deliv_bps)
                        if cap_bps > self._mae_aimd.target_bps and (
                            now - self._mae_last_probe_recover >= rtt_s
                        ):
                            self._mae_aimd.target_bps = min(
                                cap_bps,
                                0.75 * self._mae_aimd.target_bps + 0.25 * cap_bps,
                            )
                            self._mae_last_probe_recover = now
                            self._mae_probe_recover_events += 1
                    if self._mae_probe_ctrl is not None and self._mae_prober is not None:
                        if self._mae_alr is not None:
                            self._mae_alr.set_estimated_bitrate(self._mae_aimd.target_bps)
                            self._mae_probe_ctrl.set_alr_state(self._mae_alr.alr_start_s, now)
                        delay_inc = (
                            bw_st == BW_OVERUSING
                            or self._mae_aggressive_state > 1.25
                            or q_ms >= 8.0
                        )
                        loss_lim = (
                            fb_loss >= 0.10
                            or (now - self._mae_aimd.last_loss_cut_t) < 0.60
                        )
                        for c in self._mae_probe_ctrl.set_estimated_bitrate(
                            self._mae_aimd.target_bps,
                            now,
                            is_probe_result=False,
                            delay_increased=delay_inc,
                            loss_limited=loss_lim,
                        ):
                            self._mae_prober.create_cluster(c)
                        recovered = (prev_bw == BW_UNDERUSING and bw_st == BW_NORMAL) or (
                            self._mae_saw_overuse
                            and bw_st == BW_NORMAL
                            and not delay_inc
                            and (now - self._mae_last_overuse_at) >= max(0.25, 2.0 * rtt_s)
                        )
                        probe_loss_scale = (
                            1.4 if self.cc.loss_ewma >= 0.030 else (1.5 if self.cc.loss_ewma >= 0.015 else None)
                        )
                        if recovered:
                            self._mae_saw_overuse = False
                            for c in self._mae_probe_ctrl.request_probe(
                                now,
                                delay_increased=delay_inc,
                                loss_limited=loss_lim,
                                loss_scale=probe_loss_scale,
                            ):
                                self._mae_prober.create_cluster(c)
                        for c in self._mae_probe_ctrl.process(
                            now,
                            has_link_cap=(self._mae_aimd.link_cap_kbps is not None),
                            last_overuse_at=self._mae_last_overuse_at,
                            delay_increased=delay_inc,
                            loss_limited=loss_lim,
                            loss_scale=probe_loss_scale,
                        ):
                            self._mae_prober.create_cluster(c)
                    continue
                if len(frame) < 5:
                    continue
                kind, body = frame[4:5], frame[5:]
                recovered = self.tx.feedback(kind, body, 0, now)
                if recovered is not None:
                    self.assembly.recover = True
                if kind == EOS:
                    self.eos_received = True
            self._sync_abandoned_and_retired()
            self._prune_expired_opt(now)
            self._sync_telemetry(now)

    def _execute_encode(self, frames, *, qp: int | None, force_intra: bool, reference_stage: int | None = None) -> EncodedUnit:
        try:
            if reference_stage is not None:
                return self.encoder.encode(frames, qp=qp, force_intra=force_intra, reference_stage=reference_stage)
            return self.encoder.encode(frames, qp=qp, force_intra=force_intra)
        finally:
            if self._wake_w is not None:
                try:
                    os.write(self._wake_w, b"\x01")
                except OSError:
                    pass

    def _offer_live(self, pool: ThreadPoolExecutor, now: float) -> None:
        if self.tx.eos:
            return
        self.captured = bisect.bisect_right(self.media_times, now, lo=self.captured)
        if self.encode is not None:
            if not self.encode.done():
                return
            unit = self.encode.result()
            self.tx.offer(unit, now=now)
            pending_u = self.tx.pending.get(unit.descriptor.unit_id)
            d = pending_u.unit.descriptor if pending_u is not None else unit.descriptor
            ref_s = 1 if d.is_intra else max(1, d.reference_stage)
            base_b = d.end_offset(ref_s)
            timing = self._inflight_encode_timing or {}
            self._inflight_encode_timing = None
            self._unit_timings[d.unit_id] = {
                "unit_id": d.unit_id,
                "frame": d.frame_ids[0],
                "qp": d.qp,
                "t_capture": timing.get("t_capture", round(self.media_times[d.frame_ids[0]], 6)),
                "t_encode_start": timing.get("t_encode_start"),
                "t_encode_end": round(now, 6),
                "t_first_send": None,
                "t_last_send": None,
                "encoded_bytes": int(d.full_size),
                "base_bytes": int(base_b),
                "opt_bytes": int(max(0, d.full_size - base_b)),
                "cancelled_opt_bytes": 0,
            }
            self.tx.events.append({
                "kind": "ENCODE_DONE", "time": now,
                "unit": d.unit_id, "qp": d.qp,
            })
            self.encode = None
            self.tx.exhausted = self.assembly.plan() is None
        if self.captured <= self.assembly.next_frame:
            return
        available = self._sync_telemetry(now)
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
            if self._mae_aimd is not None:
                self._mae_enc_frames += 1
                if self._mae_aggressive_state > 2.0:
                    self._mae_tight_vbv_frames += 1
            self._inflight_encode_timing = {
                "t_capture": round(self.media_times[frame], 6),
                "t_encode_start": round(now, 6),
            }
            self.tx.events.append({
                "kind": "ENCODE_START", "time": now, "unit": frame, "qp": qp,
                "t_capture": self.media_times[frame],
                "capture_wait_ms": (frames.pts_us[-1] - frames.pts_us[0]) / 1000,
            })
            if dyn_ref:
                self.encode = pool.submit(
                    self._execute_encode, frames, qp=qp, force_intra=intra, reference_stage=ref_stage
                )
            else:
                self.encode = pool.submit(self._execute_encode, frames, qp=qp, force_intra=intra)
