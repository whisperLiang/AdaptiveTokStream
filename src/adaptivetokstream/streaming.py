"""The byte sender and feedback state shared by simulation and persistent TCP."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .backends.contracts import EncodedUnit
from .config import Config
from .network import ThroughputEstimator
from .protocol import (
    ACK,
    DATA,
    DATA_LIMIT,
    EOS,
    RECOVER,
    STATUS,
    Hello,
    ProgressivePacket,
    read_ack,
    read_recover,
    read_status,
    write_hello,
    write_unit,
)
from .scheduler import AdaptiveScheduler, SendState, UnitView
from .transport import frame_message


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
            packet = ProgressivePacket.deserialize(body)
            self.codec_payload_bytes += len(packet.payload)
            self.data_framing_bytes += wire_size - len(packet.payload)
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

    @property
    def may_offer(self) -> bool:
        return len(self.pending) < self.config.streaming.max_units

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

    def state(self, now: float, available: float) -> SendState:
        unconfirmed = sum(p.queued_offset - p.acked_offset for p in self.pending.values())
        one_way = self.config.network.rtt_ms / 2000
        return SendState(now, available, now, self.goodput.estimate, one_way, unconfirmed,
                         self.config.streaming.max_bytes, self.decoder_ms)

    def deadline(self, frame: int) -> float:
        return (self.hello.pts_us[frame] - self.hello.pts_us[0]) / 1e6 + (
            self.hello.delay_ms / 1000 + self.stall
        )

    def message(self, now: float, available: float) -> bytes | None:
        if self.eos:
            return None
        if not self.hello_sent:
            self.hello_sent = True
            return write_hello(self.hello)
        next_unit = next((p for p in self.pending.values() if not p.announced and not p.abandoned), None)
        reserved = sum(p.unit.descriptor.full_size for p in self.pending.values() if p.announced)
        if next_unit is not None and reserved + next_unit.unit.descriptor.full_size <= self.config.streaming.max_bytes:
            next_unit.announced = True
            return write_unit(next_unit.unit.descriptor)
        views = tuple(self._view(p) for p in self.pending.values() if p.announced and not p.abandoned)
        decision = self.scheduler.choose(views, self.state(now, available))
        if decision is not None:
            return self._data(decision, now)
        if self.exhausted and next_unit is None and not self.eos:
            self.eos = True
            return frame_message(EOS, b"")
        return None

    def _view(self, pending: Pending) -> UnitView:
        d = pending.unit.descriptor
        frame = min(max(self.playback_frame, d.frame_ids[0]), d.frame_ids[-1])
        return UnitView(d, pending.queued_offset, pending.acked_offset, pending.decoded_stage,
                        self.deadline(frame), not pending.reference_committed
                        and self.playback_frame <= d.frame_ids[-1] + self.hello.capabilities.frames_per_unit)

    def _data(self, decision, now: float) -> bytes:
        p = self.pending[decision.unit_id]
        end = min(decision.stop, decision.offset + DATA_LIMIT)
        packet = ProgressivePacket(self.hello.stream_id, decision.unit_id, decision.offset,
                                   p.unit.payload[decision.offset:end])
        p.queued_offset = end
        self.events.append({"kind": "PACKET_ENQUEUED", "time": now, "unit": decision.unit_id,
                            "offset": decision.offset, "end": end, "selected_stage": decision.stage,
                            "qp": p.unit.descriptor.qp, "predicted_finish": decision.finish})
        return frame_message(DATA, packet.serialize())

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
            self.suspended_until_intra = True
            self.events.append({"kind": "REFERENCE_RECOVERY", "time": now, "missing": missing})
            for p in self.pending.values():
                if not p.unit.descriptor.is_intra:
                    p.abandoned = True
            return missing
        elif kind != EOS or body:
            raise ValueError("unknown reverse message or nonempty EOS")
        self._prune()
        return None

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
        self.playback_frame = status.playback_frame
        self.retired_through = max(self.retired_through, status.retired_through)
        self.stall = status.stall_us / 1e6
        self.decoder_ms = status.decode_us / 1000
        if status.goodput_bytes_per_second > 0:
            self.goodput.observe(status.goodput_bytes_per_second, 1)

    def _prune(self) -> None:
        for unit_id, p in list(self.pending.items()):
            if unit_id <= self.retired_through or (p.abandoned and not p.announced):
                del self.pending[unit_id]
