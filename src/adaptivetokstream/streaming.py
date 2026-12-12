"""The byte sender and feedback state shared by simulation and persistent TCP."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass
from time import perf_counter_ns
from typing import TYPE_CHECKING

from .backends.contracts import EncodedUnit
from .config import Config
from .network import ThroughputEstimator
from .playback import Playback
from .protocol import (
    ACK,
    DATA,
    DATA_HEADER_BYTES,
    DATA_LIMIT,
    EOS,
    RECOVER,
    STATUS,
    Hello,
    ProgressivePacket,
    Status,
    data_wire_bytes,
    read_ack,
    read_recover,
    read_status,
    write_ack,
    write_hello,
    write_recover,
    write_status,
    write_unit,
)
from .scheduler import AdaptiveScheduler, SendState, UnitView
from .transport import frame_message

if TYPE_CHECKING:
    from .asset import VideoAssetLadder

STEP_QUANTUM = 16_384


@dataclass
class ByteLedger:
    forward_application_bytes: int = 0
    reverse_application_bytes: int = 0
    forward_control_bytes: int = 0
    codec_payload_bytes: int = 0
    codec_container_bytes_at_sent_boundaries: int = 0
    data_framing_bytes: int = 0
    forward_messages: int = 0
    reverse_messages: int = 0

    def forward(self, kind: bytes, body: bytes, wire_size: int) -> None:
        self.forward_application_bytes += wire_size
        self.forward_messages += 1
        if kind == DATA:
            codec_size = len(body) - DATA_HEADER_BYTES
            self.codec_payload_bytes += codec_size
            self.data_framing_bytes += wire_size - codec_size
        else:
            self.forward_control_bytes += wire_size

    def reverse(self, size: int) -> None:
        self.reverse_application_bytes += size
        self.reverse_messages += 1

    def report(self) -> dict:
        result = asdict(self)
        result["bidirectional_application_bytes"] = (
            self.forward_application_bytes + self.reverse_application_bytes
        )
        return result


@dataclass(slots=True)
class Pending:
    unit: EncodedUnit
    announced: bool = False
    queued_offset: int = 0
    sent_offset: int = 0
    acked_offset: int = 0
    decoded_stage: int = 0
    reference_committed: bool = False
    abandoned: bool = False


class StreamSender:
    def __init__(self, hello: Hello, config: Config, scheduler: AdaptiveScheduler):
        self.hello = hello
        self.config = config
        self.scheduler = scheduler
        self.goodput = ThroughputEstimator(config.network.initial_estimate_mbps * 125_000,
                                           config.network.ewma_alpha)
        self.pending: dict[int, Pending] = {}
        self.playback_frame = 0
        self.retired_through = -1
        self.stall = 0.0
        self.decoder_ms = 0.0
        self.hello_sent = False
        self.eos = False
        self.exhausted = False
        self.suspended_until_intra = False
        self.ledger = ByteLedger()
        self.events: list[dict] = []
        self.prefix_calls = self.prefix_ns = self.qp_calls = self.qp_ns = self.status_updates = 0
        self.live_rtt_ms: float | None = None
        self.kernel_delivery_bps: float | None = None
        self.kernel_min_rtt_ms: float | None = None
        self.kernel_notsent_bytes: int = 0
        self.kernel_snd_mss: int = 1448
        self.kernel_congestion_alpha: float = 0.0
        self.kernel_rttvar_ms: float = 0.0
        self._kernel_wq_wb: float = 0.0
        self._kernel_last_sample_at: float = 0.0
        self._kernel_last_bytes_acked: int = 0
        self._kernel_last_retrans: int = 0
        self._kernel_last_retrans_at: float = -1e9
        self.complexity_scale: float = 1.0
        self._complexity_window: deque[float] = deque(maxlen=3)
        self._next_vod_gop = 0
        self._pending_vod_units: deque[EncodedUnit] = deque()
        self._last_vod_qp: int | None = None

    def _unstarted_count(self) -> int:
        return sum(p.queued_offset == 0 and not p.abandoned for p in self.pending.values())

    @property
    def may_offer(self) -> bool:
        limit = self.config.streaming.effective_max_units(
            float(self.hello.fps), self.hello.capabilities.frames_per_unit,
        )
        if self.hello.capabilities.max_active_decode_sessions == 1:
            return len(self.pending) < limit and self._unstarted_count() < 2
        return len(self.pending) < limit

    def offer_vod_ladder(
        self,
        ladder: VideoAssetLadder,
        now: float,
        available: float,
        *,
        require_status: bool = False,
    ) -> None:
        if self.exhausted or (require_status and not self.status_updates):
            return
        while self.may_offer:
            if not self._pending_vod_units:
                if self._next_vod_gop >= ladder.num_gops:
                    self.exhausted = True
                    break
                if self._unstarted_count() > 0:
                    break
                g_idx = self._next_vod_gop
                st = self.state(now, available)
                eff_gp = (
                    st.goodput if (g_idx == 0 or st.harmonic_goodput <= 0)
                    else min(st.goodput, st.harmonic_goodput)
                )
                pending_ref = sum(
                    max(
                        0,
                        p.unit.descriptor.end_offset(
                            1 if p.unit.descriptor.is_intra
                            else max(1, p.unit.descriptor.reference_stage)
                        ) - p.queued_offset,
                    )
                    for p in self.pending.values()
                    if not p.abandoned
                )
                link_free = max(now, available) + pending_ref / max(1e3, eff_gp)
                first_f = ladder.gop_first_frame(g_idx)
                buf_s = max(0.0, self.deadline(first_f) - link_free)
                began = perf_counter_ns()
                qp = self.scheduler.choose_vod_gop_qp(
                    ladder.gop_stats(g_idx), st,
                    buffer_s=buf_s, initial=(g_idx == 0), last_qp=self._last_vod_qp,
                    fixed_qp=self.config.streaming.qp,
                )
                self.qp_calls += 1
                self.qp_ns += perf_counter_ns() - began
                self._last_vod_qp = qp
                self.events.append({
                    "kind": "VOD_GOP_QP_SELECTED",
                    "time": now,
                    "gop": g_idx,
                    "first_frame": first_f,
                    "qp": qp,
                    "buffer_s": round(buf_s, 3),
                    "goodput_mbps": round(eff_gp * 8 / 1e6, 3),
                })
                self._pending_vod_units.extend(ladder.gop_units(g_idx, qp))
                self._next_vod_gop += 1
                if not self._pending_vod_units:
                    continue
            self.offer(self._pending_vod_units.popleft())

    def offer(self, unit: EncodedUnit) -> None:
        d = unit.descriptor
        self.hello.check_unit(d)
        if d.full_size > self.config.streaming.max_bytes:
            raise ValueError("one coding unit exceeds the configured receive byte capacity")
        if self.suspended_until_intra:
            if not d.is_intra:
                return
            self.suspended_until_intra = False
        self.pending[d.unit_id] = Pending(unit)
        if self.config.streaming.content_scaling and d.qp is not None:
            if d.is_intra:
                if d.unit_id > 0:
                    self._complexity_window.clear()
                    self.complexity_scale = 0.5 * self.complexity_scale + 0.5
            else:
                from .scheduler import Policy
                full = self.scheduler.policy in (Policy.QP_ONLY, Policy.FULL_ONLY)
                k_target = d.full_stage if full else max(1, d.reference_stage)
                prior_bytes = self.scheduler.prior.expected_ref_bytes(
                    intra=False,
                    qp=d.qp,
                    reference_stage=k_target,
                    count=len(d.frame_ids),
                    full=full,
                )
                if prior_bytes and prior_bytes > 0:
                    actual_bytes = float(data_wire_bytes(d.end_offset(k_target)))
                    ratio = min(2.5, max(0.35, actual_bytes / prior_bytes))
                    self._complexity_window.append(ratio)
                    med = sorted(self._complexity_window)[len(self._complexity_window) // 2]
                    self.complexity_scale = 0.75 * self.complexity_scale + 0.25 * med

    def observe_kernel_telemetry(self, ti: dict[str, int | float], now: float) -> None:
        rtt_ms = float(ti.get("rtt_ms", 0.0))
        if rtt_ms > 0:
            self.live_rtt_ms = rtt_ms
        min_rtt = float(ti.get("min_rtt_ms", 0.0))
        cand_min = min_rtt if min_rtt > 0 else (rtt_ms if rtt_ms > 0 else 0.0)
        if cand_min > 0:
            self.kernel_min_rtt_ms = (
                cand_min if self.kernel_min_rtt_ms is None else min(self.kernel_min_rtt_ms, cand_min)
            )
        retrans = int(ti.get("total_retrans", 0))
        if retrans > self._kernel_last_retrans:
            self._kernel_last_retrans = retrans
            self._kernel_last_retrans_at = now
        bytes_acked = int(ti.get("bytes_acked", 0))
        deliv_mbps = float(ti.get("delivery_rate_mbps", 0.0))
        if bytes_acked > self._kernel_last_bytes_acked and deliv_mbps > 0:
            self._kernel_last_bytes_acked = bytes_acked
            bps = deliv_mbps * 125_000.0
            self.kernel_delivery_bps = (
                bps if self.kernel_delivery_bps is None else 0.75 * self.kernel_delivery_bps + 0.25 * bps
            )
        self.kernel_notsent_bytes = int(ti.get("notsent_bytes", 0))
        snd_mss = int(ti.get("snd_mss", 0))
        if snd_mss > 0:
            self.kernel_snd_mss = snd_mss
        rttvar_ms = float(ti.get("rttvar_ms", 0.0))
        if rttvar_ms >= 0:
            self.kernel_rttvar_ms = rttvar_ms
        self._kernel_last_sample_at = now
        ref_min = self.kernel_min_rtt_ms or 0.0
        frame_ms = 1000.0 / max(1.0, float(self.hello.fps))
        r_base = ref_min + 2.0 * self.kernel_rttvar_ms
        phi = max(0.0, rtt_ms - r_base) / max(ref_min, frame_ms) if (ref_min > 0 and rtt_ms > 0) else 0.0
        w_q = min(1.0, max(0.0, phi / 0.5))
        est_rate = self.kernel_delivery_bps or float(self.goodput.estimate)
        bdp_bytes = max(4.0 * self.kernel_snd_mss, est_rate * max(ref_min, 10.0) / 1000.0)
        w_b = min(1.0, max(0.0, self.kernel_notsent_bytes / (0.5 * bdp_bytes)))
        w_rtx = math.exp(-max(0.0, now - self._kernel_last_retrans_at) / 0.5) if self._kernel_last_retrans > 0 else 0.0
        self._kernel_wq_wb = max(w_q, w_b)
        self.kernel_congestion_alpha = max(self._kernel_wq_wb, w_rtx)

    def state(self, now: float, available: float) -> SendState:
        unconfirmed = sum(p.queued_offset - p.acked_offset for p in self.pending.values())
        rtt_ms = self.live_rtt_ms if self.live_rtt_ms is not None else self.config.network.rtt_ms
        one_way = rtt_ms / 2000
        backlog = sum(p.decoded_stage < p.unit.stage_for_bytes(p.acked_offset)
                      for p in self.pending.values() if not p.abandoned)
        decoder_available = now + backlog * self.decoder_ms / 1000
        recent = self.goodput.recent[-5:]
        bias = 1.0 + self.config.network.bandwidth_bias
        raw_est = float(self.goodput.estimate)
        raw_harm = (
            len(recent) / sum(1.0 / max(1.0, x) for x in recent)
            if recent else raw_est
        )
        if self.kernel_delivery_bps is not None:
            ref_min = self.kernel_min_rtt_ms or max(10.0, rtt_ms)
            bdp_bytes = max(4.0 * self.kernel_snd_mss, self.kernel_delivery_bps * max(ref_min, 10.0) / 1000.0)
            w_u = min(1.0, max(0.0, (unconfirmed - bdp_bytes) / bdp_bytes))
            w_rtx_now = math.exp(-max(0.0, now - self._kernel_last_retrans_at) / 0.5) if self._kernel_last_retrans > 0 else 0.0
            alpha = min(1.0, max(self._kernel_wq_wb, w_u, w_rtx_now))
            c_tcp = self.kernel_delivery_bps
            raw_est = (1.0 - alpha) * max(raw_est, 0.80 * c_tcp) + alpha * min(raw_est, c_tcp)
            raw_harm = (1.0 - alpha) * max(raw_harm, 0.80 * c_tcp) + alpha * min(raw_harm, c_tcp)
        est_gp = max(1e3, raw_est * bias)
        harmonic = max(1e3, raw_harm * bias)
        c_scale = self.complexity_scale if self.config.streaming.content_scaling else 1.0
        return SendState(now, available, decoder_available, est_gp, one_way,
                         unconfirmed, self.config.streaming.max_bytes, self.decoder_ms,
                         harmonic_goodput=harmonic, complexity_scale=c_scale)

    def deadline(self, frame: int) -> float:
        return (self.hello.pts_us[frame] - self.hello.pts_us[0]) / 1e6 + (
            self.hello.delay_ms / 1000 + self.stall
        )

    def choose_qp(self, first: int, count: int, *, intra: bool, now: float, available: float) -> int | None:
        return self.choose_encoding_plan(first, count, intra=intra, now=now, available=available)[0]

    def choose_encoding_plan(self, first: int, count: int, *, intra: bool, now: float, available: float,
                             allow_dynamic_ref: bool = False) -> tuple[int | None, int]:
        began = perf_counter_ns()
        plan = self.scheduler.choose_encoding_plan(
            self.hello.capabilities, self.config.streaming.qp, intra=intra, count=count,
            state=self.state(now, available), deadline=self.deadline(first),
            duration=count / float(self.hello.fps), allow_dynamic_ref=allow_dynamic_ref,
        )
        self.qp_calls += 1
        self.qp_ns += perf_counter_ns() - began
        return plan

    def scheduler_metrics(self) -> dict[str, int | float]:
        return {"prefix_calls": self.prefix_calls, "prefix_ms": self.prefix_ns / 1e6,
                "qp_calls": self.qp_calls, "qp_ms": self.qp_ns / 1e6}

    def message(self, now: float, available: float) -> bytes | None:
        if self.eos:
            return None
        if not self.hello_sent:
            self.hello_sent = True
            return write_hello(self.hello)
        if self.hello.mode == "live" and self.playback_frame >= len(self.hello.pts_us):
            self.eos = True
            return frame_message(EOS, b"")
        next_unit = self._next_unannounced()
        single_session = self.hello.capabilities.max_active_decode_sessions == 1
        unstarted_announced = single_session and any(
            p.announced and not p.abandoned and p.queued_offset == 0
            for p in self.pending.values()
        )
        if next_unit is not None and not unstarted_announced and self._has_room(next_unit):
            next_unit.announced = True
            return write_unit(next_unit.unit.descriptor)
        if decision := self._choose_prefix(now, available):
            return self._data(decision, now)
        if next_unit is not None and self._has_room(next_unit):
            next_unit.announced = True
            return write_unit(next_unit.unit.descriptor)
        if self.exhausted and next_unit is None:
            self.eos = True
            return frame_message(EOS, b"")
        return None

    def _choose_prefix(self, now: float, available: float):
        began = perf_counter_ns()
        decision = self.scheduler.choose(self._views(), self.state(now, available))
        self.prefix_calls += 1
        self.prefix_ns += perf_counter_ns() - began
        return decision

    def _next_unannounced(self) -> Pending | None:
        return next((p for p in self.pending.values() if not p.announced and not p.abandoned), None)

    def _views(self) -> tuple[UnitView, ...]:
        views = []
        for p in self.pending.values():
            if not p.announced or p.abandoned:
                continue
            d = p.unit.descriptor
            already_played = d.frame_ids[-1] < self.playback_frame
            ref_pending = (
                d.reference_stage > 0
                and not p.reference_committed
                and d.stage_for_bytes(p.queued_offset) < d.reference_stage
            )
            if already_played and not ref_pending:
                continue
            views.append(self._view(p))
        return tuple(views)

    def _has_room(self, next_unit: Pending) -> bool:
        reserved = sum(p.unit.descriptor.full_size for p in self.pending.values() if p.announced)
        return reserved + next_unit.unit.descriptor.full_size <= self.config.streaming.max_bytes

    def _view(self, pending: Pending) -> UnitView:
        d = pending.unit.descriptor
        frame = min(max(self.playback_frame, d.frame_ids[0]), d.frame_ids[-1])
        return UnitView(d, pending.queued_offset, pending.acked_offset, pending.decoded_stage,
                        self.deadline(frame), d.reference_stage > 0 and not pending.reference_committed)

    def _data(self, decision, now: float) -> bytes:
        p = self.pending[decision.unit_id]
        end = self._packet_end(p.unit.descriptor, decision)
        packet = ProgressivePacket(self.hello.stream_id, decision.unit_id, decision.offset,
                                   p.unit.payload[decision.offset:end])
        p.queued_offset = end
        self.events.append({"kind": "PACKET_ENQUEUED", "time": now, "unit": decision.unit_id,
                            "offset": decision.offset, "end": end, "selected_stage": decision.stage,
                            "qp": p.unit.descriptor.qp, "predicted_finish": decision.finish})
        return frame_message(DATA, packet.serialize())

    def _packet_end(self, d, decision) -> int:
        if not self.scheduler.policy.stage_stepping:
            return min(decision.stop, decision.offset + DATA_LIMIT)
        ref_end = d.end_offset(d.reference_stage) if d.reference_stage > 0 else 0
        if decision.offset < ref_end:
            target_end = min(decision.stop, ref_end)
            frame = min(max(self.playback_frame, d.frame_ids[0]), d.frame_ids[-1])
            if (
                d.valid_frames == 1
                and decision.stop - ref_end <= 6144
                and (self.deadline(frame) - decision.finish) >= 0.05
            ):
                target_end = decision.stop
            return min(target_end, decision.offset + STEP_QUANTUM)
        if d.valid_frames == 1:
            return min(decision.stop, decision.offset + STEP_QUANTUM)
        next_stage = min(d.stage_for_bytes(decision.offset) + 1, decision.stage)
        return min(decision.stop, d.end_offset(next_stage), decision.offset + STEP_QUANTUM)

    def sent(self, wire: bytes) -> None:
        kind, body = wire[4:5], wire[5:]
        if kind == DATA:
            packet = ProgressivePacket.deserialize(body)
            p = self.pending.get(packet.unit_id)
            if p is not None:
                d = p.unit.descriptor
                previous = d.stage_for_bytes(p.sent_offset)
                p.sent_offset = packet.byte_offset + len(packet.payload)
                self.ledger.codec_container_bytes_at_sent_boundaries += (
                    d.container_bytes(d.stage_for_bytes(p.sent_offset)) - d.container_bytes(previous)
                )
        self.ledger.forward(kind, body, len(wire))

    def feedback(self, kind: bytes, body: bytes, size: int, now: float) -> int | None:
        self.ledger.reverse(size)
        if kind == ACK:
            self._acknowledge(body)
        elif kind == STATUS:
            self._status(body)
        elif kind == RECOVER:
            missing = read_recover(body)
            if self._recover(missing, now):
                self._prune()
                return missing
        elif kind != EOS or body:
            raise ValueError("unknown reverse message or nonempty EOS")
        self._prune()
        return None

    def _recover(self, missing: int, now: float) -> bool:
        parent = self.pending.get(missing)
        if parent is not None and not parent.abandoned:
            d_p = parent.unit.descriptor
            ref_bytes = d_p.end_offset(max(1, d_p.reference_stage))
            if parent.sent_offset >= ref_bytes or (
                parent.queued_offset > 0 and ref_bytes - parent.sent_offset < 8192
            ):
                return False
        self.events.append({"kind": "REFERENCE_RECOVERY", "time": now, "missing": missing})
        for pending in self.pending.values():
            descriptor = pending.unit.descriptor
            if descriptor.unit_id > missing and descriptor.is_intra:
                return False
            if not descriptor.is_intra:
                pending.abandoned = True
        self.suspended_until_intra = True
        return True

    def _acknowledge(self, body: bytes) -> None:
        for ack in read_ack(body):
            p = self.pending.get(ack.unit_id)
            if p is None:
                continue
            if not p.acked_offset <= ack.offset <= p.sent_offset:
                raise ValueError("ACK offset exceeds bytes delivered to TCP")
            available = p.unit.stage_for_bytes(ack.offset)
            if not p.decoded_stage <= ack.decoded_stage <= available:
                raise ValueError("ACK reports decoding an unavailable prefix")
            ref_stage = p.unit.descriptor.reference_stage
            if ack.reference_committed != (0 < ref_stage <= ack.decoded_stage):
                raise ValueError("ACK reference status disagrees with the decoded stage")
            p.acked_offset, p.decoded_stage = ack.offset, ack.decoded_stage
            p.reference_committed = ack.reference_committed

    def _status(self, body: bytes) -> None:
        status = read_status(body)
        if not self.playback_frame <= status.playback_frame <= len(self.hello.pts_us):
            raise ValueError("invalid receiver playback watermark")
        self.status_updates += 1
        self.playback_frame = status.playback_frame
        self.retired_through = max(self.retired_through, status.retired_through)
        self.stall = status.stall_us / 1e6
        self.decoder_ms = status.decode_us / 1000
        if status.goodput_bytes_per_second > 0:
            if not self.goodput.recent:
                self.goodput.estimate = status.goodput_bytes_per_second
            self.goodput.observe(status.goodput_bytes_per_second, 1)

    def _prune(self) -> None:
        for unit_id, p in list(self.pending.items()):
            if unit_id <= self.retired_through or (p.abandoned and not p.announced):
                del self.pending[unit_id]


class FeedbackState:
    """Immediate reference ACKs share the wire with aggregated transport status."""

    def __init__(self, interval: float, *, measured_link: bool):
        self.interval = interval
        self.measured_link = measured_link
        self.last_status = 0.0
        self.playback_frame = 0
        self.bytes_since_status = 0
        self.service_seconds = 0.0
        self.decode_ms = 0.0
        self._handshake_reported = False

    def observe(self, wire_bytes: int, service_seconds: float = 0.0) -> None:
        self.bytes_since_status += wire_bytes
        self.service_seconds += service_seconds

    def pending(self, playback: Playback) -> bool:
        return bool(playback.pending_acks or self.bytes_since_status
                    or playback.next_frame != self.playback_frame)

    def messages(self, play: Playback, now: float, *, final: bool = False) -> list[bytes]:
        messages = []
        if play.recovery is not None:
            messages.append(write_recover(play.recovery))
            play.recovery = None
        handshake_due = self.measured_link and not self._handshake_reported and self.bytes_since_status > 0
        due = final or handshake_due or (self.pending(play) and now >= self.last_status + self.interval - 1e-9)
        if (due or play.urgent_ack) and (ack := play.acknowledgements()):
            messages.append(write_ack(ack))
        if due:
            self._handshake_reported = True
            messages.append(self._status(play, now))
        return messages

    def _status(self, play: Playback, now: float) -> bytes:
        elapsed = self.service_seconds if self.measured_link else now - self.last_status
        goodput = self.bytes_since_status / elapsed if elapsed > 0 else 0.0
        self.bytes_since_status = 0
        self.service_seconds = 0.0
        self.last_status = now
        self.playback_frame = play.next_frame
        return write_status(Status(play.receiver.reserved, round(self.decode_ms * 1000),
                                   goodput, play.next_frame, round(play.stall_seconds * 1e6),
                                   play.receiver.retired_through))
