"""Playback deadlines and receive/decode/commit transitions shared by both transports."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import inf, nextafter
from typing import Any

from .backends.contracts import DecodeResult, UnitDescriptor
from .buffer import DecodeJob, ProgressiveReceiver, UnitState
from .media import to_uint8
from .protocol import Ack, Hello, ProgressivePacket


@dataclass(frozen=True, slots=True)
class Display:
    frame: int
    pts_us: int
    nominal: float
    deadline: float
    displayed_at: float
    displayed_from: int | None
    unit_id: int | None
    stage: int
    missed: bool
    freeze_seconds: float


class Playback:
    def __init__(self, hello: Hello, receiver: ProgressiveReceiver,
                 sink: Callable[[Any, int], None] | None = None, *,
                 lazy_render_lead_s: float | None = None):
        self.hello = hello
        self.receiver = receiver
        self.sink = sink
        self.lazy_render_lead_s = lazy_render_lead_s
        self.next_frame = 0
        self.stall: float | None = None
        self.stall_seconds = 0.0
        self.max_stall = max(2.0, 4 * self.hello.delay_ms / 1000)
        self.mapping: dict[int, int] = {}
        self.pending_acks: dict[int, Ack] = {}
        self.urgent_ack = False
        self.recovery: int | None = None
        self.last_recover: int | None = None
        self.last_frame: int | None = None
        self.last_pixels: Any = None
        self.rows: list[Display] = []
        self.events: list[dict] = []
        self.codec_bytes = self.container_bytes = self.duplicate_bytes = self.late_bytes = 0
        self.eos = False

    def nominal(self, frame: int) -> float:
        return self.hello.delay_ms / 1000 + (self.hello.pts_us[frame] - self.hello.pts_us[0]) / 1e6

    def next_wakeup(self) -> float:
        wakeup = self._display_wakeup()
        state = next(iter(self.receiver.states.values()), None)
        if state is None or self.receiver.in_flight is not None or not state.display_frozen:
            return wakeup
        return min(wakeup, self._reference_expiry(state))

    def _display_wakeup(self) -> float:
        if self.done:
            return inf
        if self.stall is not None:
            return self.stall + self.max_stall
        return self.nominal(self.next_frame) + self.stall_seconds

    @property
    def done(self) -> bool:
        return self.next_frame == len(self.hello.pts_us)

    def begin_unit(self, d: UnitDescriptor) -> None:
        self.hello.check_unit(d)
        self.receiver.begin_unit(d)
        self.mapping.update({i: d.unit_id for i in d.frame_ids if i >= self.next_frame})
        if d.frame_ids[-1] < self.next_frame:
            self.receiver.freeze(d.unit_id, 0)

    def receive(self, packet: ProgressivePacket, now: float) -> None:
        if packet.stream_id != self.hello.stream_id:
            raise ValueError("DATA belongs to another session")
        rx = self.receiver
        unit = rx.states.get(packet.unit_id)
        previous = unit.received_offset if unit is not None else 0
        arrived = rx.append_bytes(packet.unit_id, packet.byte_offset, packet.payload)
        self.codec_bytes += arrived.new_bytes
        self.late_bytes += arrived.late_bytes
        self.duplicate_bytes += arrived.duplicate_bytes
        if unit is not None:
            before = unit.descriptor.stage_for_bytes(previous)
            if arrived.received_stage > before:
                unit.prefix_ready_at = now
            self.container_bytes += (
                unit.descriptor.container_bytes(arrived.received_stage)
                - unit.descriptor.container_bytes(before)
            )
            self._ack(unit)
        self.log("PACKET_ARRIVED", now, unit=packet.unit_id, offset=packet.byte_offset,
                 payload_bytes=len(packet.payload), received_offset=arrived.received_offset,
                 stage=arrived.received_stage, late_bytes=arrived.late_bytes)

    def _ack(self, state: UnitState) -> None:
        unit = state.descriptor.unit_id
        self.pending_acks[unit] = Ack(unit, state.received_offset, state.decoded_stage,
                                      state.reference_committed)

    def acknowledgements(self) -> tuple[Ack, ...]:
        records = tuple(self.pending_acks.values())
        self.pending_acks.clear()
        self.urgent_ack = False
        return records

    def decode_ready(self, now: float) -> DecodeJob | None:
        rx = self.receiver
        if rx.in_flight is not None:
            return None
        for unit, state in rx.states.items():
            target = min(state.received_stage, state.descriptor.reference_stage) if state.display_frozen else state.received_stage
            if not rx.reference_ready(state):
                continue
            render = self._should_render(state, target, now)
            if render is None:
                continue
            if target > state.decoded_stage or (render and state.frames is None):
                job = rx.prepare_decode(unit, target, render=render)
                self.log("DECODE_START", now, unit=unit, stage=target, render=job.render,
                         decode_queue_ms=max(0.0, now - state.prefix_ready_at) * 1000)
                return job
        return None

    def _lazy_render(self, state: UnitState, target: int, now: float) -> bool | None:
        d = state.descriptor
        due = self.nominal(d.frame_ids[0]) + self.stall_seconds
        if target >= d.full_stage or (due - now) <= (self.lazy_render_lead_s or 0.0):
            return True if (target > state.decoded_stage or state.frames is None) else None
        needs_ref = bool(d.reference_stage) and not state.reference_committed
        return False if (needs_ref and target >= d.reference_stage) else None

    def _should_render(self, state: UnitState, target: int, now: float) -> bool | None:
        if state.display_frozen:
            return False if target > state.decoded_stage else None
        if self.lazy_render_lead_s is None:
            return True if target > state.decoded_stage else None
        return self._lazy_render(state, target, now)

    def decoded(self, job: DecodeJob, result: DecodeResult, now: float) -> None:
        self.advance(nextafter(now, -inf))
        unit = self.receiver.states[result.unit_id]
        before = unit.reference_committed
        self.receiver.finish_decode(job, result)
        self._ack(unit)
        if unit.reference_committed and not before:
            self.urgent_ack = True
            self.log("REFERENCE_COMMITTED", now, unit=result.unit_id,
                     stage=unit.descriptor.reference_stage, version=unit.descriptor.reference_version)
        self.log("DECODE_DONE", now, unit=result.unit_id, stage=result.stage,
                 decode_ms=result.cost.elapsed_ms, entropy_ms=result.cost.entropy_ms,
                 reconstruction_ms=result.cost.reconstruction_ms, stitching_ms=result.cost.stitching_ms,
                 ipc_ms=result.cost.ipc_ms, ipc_bytes=result.cost.ipc_bytes,
                 shared_output_bytes=result.cost.shared_output_bytes)

    def advance(self, now: float) -> None:
        while not self.done:
            index = self.next_frame
            due = self.nominal(index) + self.stall_seconds
            if now < due:
                break
            state = self.receiver.states.get(self.mapping.get(index, -1))
            ready = state is not None and state.frames is not None
            if not ready and self.hello.mode == "vod" and self._wait_for_vod(index, due, now):
                break
            self._display(index, state, due, now)
        self._retire(now)

    def _wait_for_vod(self, index: int, due: float, now: float) -> bool:
        if self.stall is None:
            self.stall = due
            self.log("PLAYBACK_STALL", due, frame=index)
        return now < self.stall + self.max_stall

    def _display(self, index: int, state: UnitState | None, due: float, now: float) -> None:
        stalled = self.stall is not None
        if self.stall is not None:
            self.stall_seconds += max(0.0, now - self.stall)
            self.stall = None
        stage = self._present(index, state, now)
        if self.sink is not None:
            self._write(index)
        duration = float(1 / self.hello.fps)
        if index + 1 < len(self.hello.pts_us):
            duration = (self.hello.pts_us[index + 1] - self.hello.pts_us[index]) / 1e6
        self.rows.append(Display(index, self.hello.pts_us[index], self.nominal(index), due,
                                 now, self.last_frame, self.mapping.pop(index, None), stage,
                                 not stage or stalled, duration if not stage else 0.0))
        self.log("FRAME_DISPLAYED", now, frame=index, stage=stage, deadline=due,
                 displayed_from=self.last_frame)
        self.next_frame += 1
        if state is not None and index == state.descriptor.frame_ids[-1]:
            self.receiver.freeze(state.descriptor.unit_id, state.displayed_stage)

    def _present(self, index: int, state: UnitState | None, now: float) -> int:
        if state is None or state.frames is None:
            self._request_recovery(state, now)
            return 0
        stage = state.decoded_stage
        state.displayed_stage = stage
        self.last_frame = index
        if self.sink is not None:
            self.last_pixels = to_uint8(state.frames[index - state.descriptor.frame_ids[0]])
        return stage

    def _write(self, index: int) -> None:
        if self.last_pixels is None:
            import numpy as np

            self.last_pixels = np.zeros((self.hello.height, self.hello.width, 3), dtype=np.uint8)
        assert self.sink is not None
        self.sink(self.last_pixels, self.hello.pts_us[index])

    def _request_recovery(self, state: UnitState | None, now: float) -> None:
        if state is None or state.descriptor.dependency is None or self.receiver.reference_ready(state):
            return
        missing = state.descriptor.dependency.unit_id
        parent = self.receiver.states.get(missing)
        if parent is not None and (
            parent.decode_in_flight or parent.received_stage >= parent.descriptor.reference_stage
        ):
            return
        if missing != self.last_recover:
            self.recovery = missing
            self.last_recover = missing
            self.log("REFERENCE_RECOVERY", now, missing=missing)

    def _retire(self, now: float) -> None:
        rx = self.receiver
        if rx.in_flight is not None:
            return
        while rx.states:
            unit_id = next(iter(rx.states))
            state = rx.states[unit_id]
            if not self._releasable(state, now):
                break
            self._ack(state)
            rx.retire(unit_id)

    def _releasable(self, state: UnitState, now: float) -> bool:
        if not state.display_frozen or state.decode_in_flight:
            return False
        d = state.descriptor
        return (not d.reference_stage or state.reference_committed
                or self.receiver.superseded(d.unit_id) or self.eos or now >= self._reference_expiry(state))

    def _reference_expiry(self, state: UnitState) -> float:
        return self.nominal(state.descriptor.frame_ids[-1]) + self.stall_seconds + self.max_stall

    def log(self, kind: str, now: float, **fields: Any) -> None:
        self.events.append({"kind": kind, "time": now, **fields})

    def report(self) -> dict:
        from dataclasses import asdict

        rows = [asdict(d) for d in self.rows]
        return {
            "mode": self.hello.mode, "stall_seconds": self.stall_seconds,
            "freeze_seconds": sum(row.freeze_seconds for row in self.rows),
            "deadline_misses": sum(row.missed for row in self.rows),
            "frame_drops": sum(row.stage == 0 for row in self.rows), "frames": len(rows),
            "playback": rows, "events": self.events, "unique_payload_bytes": self.codec_bytes,
            "codec_container_bytes_at_received_boundaries": self.container_bytes,
            "duplicate_payload_bytes": self.duplicate_bytes, "late_enhancement_bytes": self.late_bytes,
        }
