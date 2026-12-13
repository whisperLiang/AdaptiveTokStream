"""Bounded byte reassembly with committed reference and display state."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Any

from .backends.contracts import (
    MAX_ID,
    CodecCapabilities,
    CodecIdentity,
    DecodeResult,
    ReceiveResult,
    ReferenceDependency,
    UnitDecoder,
    UnitDescriptor,
    require_int,
)


class Backpressure(ValueError):
    """Capacity is available again once a finished unit is retired."""


class ReferenceUnavailable(ValueError):
    """A dependent byte prefix cannot run against the currently committed reference."""


class ByteRanges:
    def __init__(self, capacity: int, max_ranges: int = 4096):
        self.data = bytearray(capacity)
        self.ranges: list[tuple[int, int]] = []
        self.max_ranges = max_ranges

    @property
    def received_offset(self) -> int:
        return self.ranges[0][1] if self.ranges and self.ranges[0][0] == 0 else 0

    def write(self, offset: int, payload: bytes) -> int:
        require_int(offset, 0, len(self.data) - len(payload), "DATA offset")
        end = offset + len(payload)
        first = bisect_left(self.ranges, (offset, -1))
        if first and self.ranges[first - 1][1] >= offset:
            first -= 1
        stop = bisect_right(self.ranges, (end, len(self.data)))
        if len(self.ranges) - (stop - first) >= self.max_ranges:
            raise Backpressure("too many disjoint byte ranges")
        touched = self.ranges[first:stop]
        duplicate = self._check_overlap(touched, offset, payload)
        self.data[offset:end] = payload
        if touched:
            offset = min(offset, touched[0][0])
            end = max(end, touched[-1][1])
        self.ranges[first:stop] = [(offset, end)]
        return duplicate

    def _check_overlap(self, touched: list[tuple[int, int]], offset: int, payload: bytes) -> int:
        duplicate = 0
        prior = memoryview(self.data)
        source = memoryview(payload)
        end = offset + len(payload)
        for old_start, old_end in touched:
            a, b = max(offset, old_start), min(end, old_end)
            if a < b and prior[a:b] != source[a - offset:b - offset]:
                raise ValueError("conflicting duplicate DATA bytes")
            duplicate += max(0, b - a)
        return duplicate


@dataclass(slots=True)
class UnitState:
    descriptor: UnitDescriptor
    bytes: ByteRanges
    decoded_stage: int = 0
    prefix_ready_at: float = 0.0
    displayed_stage: int = 0
    reference_committed: bool = False
    display_frozen: bool = False
    decode_in_flight: bool = False
    retired: bool = False
    frames: Any = None

    @property
    def received_offset(self) -> int:
        return self.bytes.received_offset

    @property
    def received_stage(self) -> int:
        return self.descriptor.stage_for_bytes(self.received_offset)


@dataclass(frozen=True, slots=True)
class DecodeJob:
    descriptor: UnitDescriptor
    stage: int
    offset: int
    payload: bytes
    render: bool

    def run(self, decoder: UnitDecoder) -> DecodeResult:
        descriptor, offset, payload = self.descriptor, self.offset, self.payload
        if descriptor.compact_ld:
            from .backends.ld_wire import native_fragment

            descriptor, offset, payload = native_fragment(descriptor, offset, payload, self.stage)
        return decoder.decode_fragment(descriptor, offset, payload, self.stage, render=self.render)


class ProgressiveReceiver:
    last_announced: UnitDescriptor | None
    committed: ReferenceDependency | None
    in_flight: DecodeJob | None
    reserved: int
    retired_through: int
    last_started: int
    failed_through: int

    def __init__(self, decoder: UnitDecoder, codec: CodecIdentity, capabilities: CodecCapabilities,
                 max_bytes: int = 32 * 1024**2, max_units: int = 16):
        require_int(max_bytes, 1, 2**32 - 1, "receiver byte capacity")
        require_int(max_units, 1, 1024, "receiver unit capacity")
        self.decoder = decoder
        self.codec = codec
        self.capabilities = capabilities
        self.max_bytes = max_bytes
        self.max_units = max_units
        self.reset(storage_only=True)

    def begin_unit(self, descriptor: UnitDescriptor) -> None:
        if descriptor.codec != self.codec:
            raise ValueError("unit belongs to a different codec or model")
        self.capabilities.check_unit(descriptor)
        self._check_sequence(descriptor)
        if len(self.states) >= self.max_units or self.reserved + descriptor.full_size > self.max_bytes:
            raise Backpressure("receive buffer capacity exceeded")
        self.states[descriptor.unit_id] = UnitState(descriptor, ByteRanges(descriptor.full_size))
        self.reserved += descriptor.full_size
        self.last_announced = descriptor

    def _check_sequence(self, d: UnitDescriptor) -> None:
        prior = self.last_announced
        if prior is None:
            if d.dependency is not None:
                raise ValueError("stream must start at an independent recovery point")
            return
        if (d.unit_id <= prior.unit_id or d.frame_ids[0] <= prior.frame_ids[-1]
                or d.pts_us[0] <= prior.pts_us[-1]
                or (d.width, d.height) != (prior.width, prior.height)):
            raise ValueError("unit IDs and timeline must advance at constant resolution")
        self._check_dependency(prior, d)

    @staticmethod
    def _check_dependency(prior: UnitDescriptor, d: UnitDescriptor) -> None:
        if d.is_intra:
            if (d.reference_version is not None and prior.reference_version is not None
                    and d.reference_version <= prior.reference_version):
                raise ValueError("independent refresh must advance the reference generation")
        elif d.dependency != prior.key or d.frame_ids[0] != prior.frame_ids[-1] + 1:
            raise ValueError("unit dependency or predicted frame range does not match its predecessor")

    def append_bytes(self, unit_id: int, offset: int, payload: bytes) -> ReceiveResult:
        require_int(unit_id, 0, MAX_ID, "unit ID")
        if not payload:
            raise ValueError("empty DATA")
        if unit_id <= self.retired_through:
            return ReceiveResult(0, 0, 0, late_bytes=len(payload))
        state = self._state(unit_id)
        d = state.descriptor
        require_int(offset, 0, d.full_size - len(payload), "DATA offset")
        usable = self._usable_bytes(state, offset, len(payload))
        duplicate = state.bytes.write(offset, payload[:usable]) if usable else 0
        return ReceiveResult(state.received_offset, state.received_stage, usable - duplicate,
                             duplicate, len(payload) - usable)

    def _usable_bytes(self, state: UnitState, offset: int, length: int) -> int:
        d = state.descriptor
        if self.superseded(d.unit_id):
            return 0
        if state.display_frozen:
            return max(0, min(length, d.end_offset(d.reference_stage) - offset))
        return length

    def superseded(self, unit_id: int) -> bool:
        return self.capabilities.max_active_decode_sessions == 1 and unit_id < self.last_started

    def prepare_decode(self, unit_id: int, target_stage: int, *,
                       render: bool = True) -> DecodeJob:
        state = self._state(unit_id)
        if self.in_flight is not None:
            raise RuntimeError("the receiver already has an active decode task")
        if not self.reference_ready(state):
            raise ReferenceUnavailable("required reference is unavailable or the session was superseded")
        needs_render = render and state.frames is None and not state.display_frozen
        same_stage_render = needs_render and 0 < target_stage == state.decoded_stage <= state.received_stage
        if not (state.decoded_stage < target_stage <= state.received_stage or same_stage_render):
            raise ValueError("decode requires a new completely received prefix")
        d = state.descriptor
        end = d.end_offset(target_stage)
        start = d.end_offset(state.decoded_stage) if self.capabilities.incremental_entropy_decode else 0
        if state.display_frozen:
            render = False
        job = DecodeJob(d, target_stage, start, bytes(memoryview(state.bytes.data)[start:end]), render)
        self.in_flight = job
        self.last_started = max(self.last_started, unit_id)
        state.decode_in_flight = True
        return job

    def reference_ready(self, state: UnitState) -> bool:
        d = state.descriptor
        if self.superseded(d.unit_id) or d.unit_id <= self.failed_through:
            return False
        if state.decoded_stage:
            return True
        if d.dependency is not None:
            return d.dependency == self.committed
        return self.committed is None or d.key is None or d.key.version > self.committed.version

    def finish_decode(self, job: DecodeJob, result: DecodeResult) -> None:
        if job is not self.in_flight or (result.unit_id, result.stage) != (job.descriptor.unit_id, job.stage):
            raise ValueError("decode completion does not match its submitted task")
        state = self.states[result.unit_id]
        expect_ref = 0 < state.descriptor.reference_stage <= result.stage
        if result.reference_committed != expect_ref:
            raise ValueError("decoder did not honor the negotiated reference prefix")
        state.decoded_stage = result.stage
        if expect_ref and not state.reference_committed:
            self.committed = state.descriptor.key
            state.reference_committed = True
        if not state.display_frozen:
            state.frames = result.frames
        self._clear_job(state)

    def fail_decode(self, job: DecodeJob) -> None:
        if self.in_flight is not job:
            raise ValueError("decode failure does not match its submitted task")
        state = self.states[job.descriptor.unit_id]
        self._clear_job(state)
        self.decoder.reset()
        self.committed = None
        self.failed_through = job.descriptor.unit_id

    def _clear_job(self, state: UnitState) -> None:
        state.decode_in_flight = False
        self.in_flight = None

    def decode(self, unit_id: int, target_stage: int) -> DecodeResult:
        job = self.prepare_decode(unit_id, target_stage)
        try:
            result = job.run(self.decoder)
            self.finish_decode(job, result)
        except Exception:
            self.fail_decode(job)
            raise
        return result

    def freeze(self, unit_id: int, displayed_stage: int) -> None:
        state = self._state(unit_id)
        require_int(displayed_stage, 0, state.decoded_stage, "displayed stage")
        if state.display_frozen and displayed_stage != state.displayed_stage:
            raise ValueError("cannot revise frozen display")
        state.displayed_stage = displayed_stage
        state.display_frozen = True
        state.frames = None

    def retire(self, unit_id: int) -> None:
        state = self._state(unit_id)
        if next(iter(self.states)) != unit_id or self.in_flight is not None:
            raise ValueError("retire units in receive order after their decode task completes")
        self.decoder.retire(unit_id)
        state.retired = True
        self.reserved -= state.descriptor.full_size
        self.retired_through = unit_id
        del self.states[unit_id]

    def _state(self, unit_id: int) -> UnitState:
        if unit_id not in self.states:
            raise ValueError(f"unknown or retired unit {unit_id}")
        return self.states[unit_id]

    def reset(self, *, storage_only: bool = False) -> None:
        if not storage_only:
            if self.in_flight is not None:
                raise RuntimeError("finish the outstanding decode task before resetting")
            self.decoder.reset()
        self.states: dict[int, UnitState] = {}
        self.last_announced = None
        self.committed = None
        self.in_flight = None
        self.reserved = 0
        self.retired_through = self.last_started = self.failed_through = -1

    def close(self) -> None:
        self.reset()
        self.decoder.close()
