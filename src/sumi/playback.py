"""Playback deadlines and receive/decode/commit transitions shared by both transports."""

from __future__ import annotations

from collections import deque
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
    qp: int | None = None
    reference_stage: int = 0
    received_bytes: int = 0
    decode_finish_time: float | None = None
    display_status: str = "normal"


def _display_status(stage: int, displayed_from: int | None, state: UnitState | None) -> str:
    if stage == 0:
        return "black" if displayed_from is None else "frozen"
    if state is not None and stage < state.descriptor.full_stage:
        return "degraded"
    return "normal"


class DecodeServiceTracker:
    """Online service-time estimator separating Pass-1, commit_only, single-pass, and Pass-2 renders."""

    def __init__(self, window: int = 32):
        self._window = window
        self._pass1: deque[float] = deque(maxlen=window)
        self._commit: deque[float] = deque(maxlen=window)
        self._render_all: deque[float] = deque(maxlen=window)
        self._render_single: deque[float] = deque(maxlen=window)
        self._render_pass2: deque[float] = deque(maxlen=window)
        self._render_by_stage: dict[int, deque[float]] = {}

    def record(
        self,
        stage: int,
        *,
        render: bool,
        elapsed_ms: float,
        single_pass: bool = True,
        predecode_only: bool = False,
    ) -> None:
        val = max(0.0, float(elapsed_ms))
        if not render:
            if predecode_only:
                self._pass1.append(val)
            else:
                self._commit.append(val)
            return
        self._render_all.append(val)
        if single_pass:
            self._render_single.append(val)
        else:
            self._render_pass2.append(val)
        bucket = self._render_by_stage.get(stage)
        if bucket is None:
            bucket = deque(maxlen=self._window)
            self._render_by_stage[stage] = bucket
        bucket.append(val)

    def has_render_samples(self) -> bool:
        return bool(self._render_all)

    @staticmethod
    def _quantile(samples: deque[float], q: float) -> float:
        if not samples:
            return 0.0
        ordered = sorted(samples)
        idx = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
        return ordered[idx]

    def commit_ms(self, *, p95: bool = False) -> float:
        return self._quantile(self._commit, 0.95 if p95 else 0.50)

    def render_ms(self, stage: int | None = None, *, p95: bool = False) -> float:
        q = 0.95 if p95 else 0.50
        if stage is not None:
            bucket = self._render_by_stage.get(stage)
            if bucket and len(bucket) >= 2:
                return self._quantile(bucket, q)
        return self._quantile(self._render_all, q)

    def single_pass_render_ms(self, *, p95: bool = False, min_samples: int = 2) -> float:
        q = 0.95 if p95 else 0.50
        if len(self._render_all) < min_samples:
            # Cold-start catch-up (e.g. f1..f5 after Frame-0 I-frame): commit_only P-frame
            # samples provide a strict lower bound on single-pass render time (never I-frames).
            if len(self._commit) >= min_samples:
                return self._quantile(self._commit, q)
            return 0.0
        if self._render_single:
            return self._quantile(self._render_single, q)
        # When normal frames use Pass-1 + Pass-2 overlap, _render_single is empty:
        # estimate an un-overlapped single-pass decode as Pass-1 + Pass-2 (or commit_only).
        if self._pass1 and self._render_pass2:
            return self._quantile(self._pass1, q) + self._quantile(self._render_pass2, q)
        if self._commit:
            return self._quantile(self._commit, q)
        return self._quantile(self._render_all, q)

    def pass2_render_ms(self, *, p95: bool = False, min_samples: int = 2) -> float:
        if len(self._render_all) < min_samples:
            return 0.0
        q = 0.95 if p95 else 0.50
        if self._render_pass2:
            return self._quantile(self._render_pass2, q)
        return self._quantile(self._render_all, q)


class Playback:
    def __init__(self, hello: Hello, receiver: ProgressiveReceiver,
                 sink: Callable[[Any, int], None] | None = None, *,
                 lazy_render: bool = False,
                 defer_partial_prefix: bool = False,
                 atomic_policy: str | None = None,
                 locked_stages: dict[int, int] | None = None,
                 max_useful_stage: int | None = None,
                 overlap_pre_decode: bool = False,
                 adaptive_suffix: bool = False,
                 opportunistic_suffix: bool = False):
        self.hello = hello
        self.receiver = receiver
        self.sink = sink
        self.lazy_render = bool(lazy_render)
        self.defer_partial_prefix = bool(defer_partial_prefix)
        self.atomic_policy = atomic_policy
        self.locked_stages = locked_stages
        self.max_useful_stage = max_useful_stage
        self.overlap_pre_decode = overlap_pre_decode
        self.adaptive_suffix = adaptive_suffix
        self.opportunistic_suffix = opportunistic_suffix
        self.decode_finish: dict[int, float] = {}
        self._overlap_pass1_finish: dict[int, float] = {}
        self._ref_ready_at: dict[int, float] = {}
        self._last_suffix_recv_at: float | None = None
        self._suffix_gap_by_unit: dict[int, float] = {}
        self._suffix_gaps_s: deque[float] = deque(maxlen=16)
        self._effective_render_ms: deque[float] = deque(maxlen=32)
        self.next_frame = 0
        self.stall: float | None = None
        self.stall_seconds = 0.0
        self.max_stall = max(2.0, 4 * self.hello.delay_ms / 1000)
        self.mapping: dict[int, int] = {}
        self.pending_acks: dict[int, Ack] = {}
        self.urgent_ack = False
        self.urgent_credit = False
        self.recovery: int | None = None
        self.last_recover: int | None = None
        self.last_frame: int | None = None
        self.last_pixels: Any = None
        self.rows: list[Display] = []
        self.events: list[dict] = []
        self.codec_bytes = self.container_bytes = self.duplicate_bytes = self.late_bytes = 0
        self.used_playback_bytes_by_unit: dict[int, int] = {}
        self.eos = False
        self.service_tracker = DecodeServiceTracker()

    def render_decode_ms(self, stage: int | None = None, *, p95: bool = False) -> float:
        return self.service_tracker.render_ms(stage, p95=p95)

    def effective_render_decode_ms(self) -> float:
        if not self._effective_render_ms:
            return self.render_decode_ms()
        ordered = sorted(self._effective_render_ms)
        return ordered[len(ordered) // 2]

    def _can_overlap_pre_decode(self, state: UnitState) -> bool:
        d = state.descriptor
        return (
            self.overlap_pre_decode
            and self.hello.mode == "live"
            and self.receiver.capabilities.incremental_entropy_decode
            and self.atomic_policy not in ("qp_only", "full_only", "atomic_stage")
            and not d.is_intra
            and d.reference_stage >= 2
            and state.decoded_stage == 0
        )

    def _suffix_coalesce_active(self, state: UnitState, now: float | None) -> bool:
        d = state.descriptor
        if d.reference_stage <= 0 or state.received_offset > d.end_offset(d.reference_stage):
            return True
        if self._last_suffix_recv_at is None:
            return False
        if now is None:
            return True
        return (now - self._last_suffix_recv_at) <= 0.20

    def _measured_suffix_gap_s(self) -> float:
        frame_period_s = 1.0 / max(1.0, float(self.hello.fps))
        cap = 0.5 * frame_period_s
        samples = list(self._suffix_gaps_s) + list(self._suffix_gap_by_unit.values())
        if not samples:
            return 0.0
        ordered = sorted(samples)
        idx = min(len(ordered) - 1, max(0, round(0.95 * (len(ordered) - 1))))
        return min(cap, max(0.0, ordered[idx]))

    def _suffix_hold_until(self, state: UnitState, due: float, eff_lead: float) -> float:
        frame_period_s = 1.0 / max(1.0, float(self.hello.fps))
        gap_s = self._measured_suffix_gap_s()
        if gap_s <= 0.0:
            return 0.0
        ref_ready = self._ref_ready_at.get(state.descriptor.unit_id, state.prefix_ready_at)
        dec_guard = max(eff_lead, self._est_render_s(state, p95=True, min_samples=1) + frame_period_s)
        return min(due - dec_guard, ref_ready + gap_s)

    def _is_multi_session_progressive(self) -> bool:
        caps = self.receiver.capabilities
        return (not caps.incremental_entropy_decode) and caps.layers > 1

    def _frame_period_s(self) -> float:
        return 1.0 / max(1.0, float(self.hello.fps))

    def _measured_render_lead_s(self, state: UnitState, target: int) -> float:
        """Device-agnostic render lead derived purely from online-measured p95 decode time."""
        c_p95_s = (
            self.service_tracker.render_ms(target, p95=True) / 1000.0
            if self._is_multi_session_progressive()
            else self._est_render_s(state, p95=True, min_samples=1)
        )
        if c_p95_s <= 0.0:
            return 0.0
        return 1.25 * c_p95_s + 0.25 * self._frame_period_s()

    def _emergency_partial_lead_s(self, state: UnitState) -> float:
        c_p95_s = self._est_render_s(state, p95=True, min_samples=1)
        if c_p95_s > 0.0:
            return 1.20 * c_p95_s
        return max(self._frame_period_s(), float(self.hello.delay_ms) / 1000.0)

    def _effective_partial_prefix_lead_s(self, state: UnitState, target: int) -> float:
        measured = self._measured_render_lead_s(state, target)
        if measured > 0.0:
            return measured
        return max(self._frame_period_s(), float(self.hello.delay_ms) / 1000.0)

    def _effective_lazy_lead_s(self, state: UnitState, target: int) -> float:
        frame_period_s = self._frame_period_s()
        delay_s = float(self.hello.delay_ms) / 1000.0
        if not self._is_multi_session_progressive():
            measured = self._measured_render_lead_s(state, target)
            if measured > 0.0:
                return measured
            # Cold start before online decode timing is observed: never hold live frames back.
            return delay_s if self.hello.mode == "live" else max(2.0 * frame_period_s, 0.15 * delay_s)

        base_lead = 0.60 * delay_s if self.hello.mode == "vod" else delay_s
        if not self.service_tracker.has_render_samples():
            return base_lead
        c_p95_s = self.service_tracker.render_ms(target, p95=True) / 1000.0
        if c_p95_s <= 0.0:
            return base_lead
        d = state.descriptor
        chunk_dur_s = max(1e-4, d.valid_frames / float(self.hello.fps))
        queued_ahead = sum(
            1
            for other in self.receiver.states.values()
            if other.frames is None
            and not other.display_frozen
            and other.descriptor.frame_ids[0] <= d.frame_ids[0]
        )
        if self.hello.mode == "vod":
            # Only tighten VOD lazy-render lead below base_lead when GPU has real-time headroom
            # (rho < 0.75); otherwise preserve full pre-render headroom so VOD playout never stalls.
            if c_p95_s >= 0.75 * chunk_dur_s:
                return base_lead
            needed = c_p95_s * (2.0 + 0.85 * max(0, queued_ahead - 1)) + chunk_dur_s
            return min(base_lead, max(2.0 * chunk_dur_s, needed))
        needed = c_p95_s * (1.30 + 0.35 * max(0, queued_ahead - 1)) + frame_period_s
        return max(base_lead, needed)

    def nominal(self, frame: int) -> float:
        return self.hello.delay_ms / 1000 + (self.hello.pts_us[frame] - self.hello.pts_us[0]) / 1e6

    def next_wakeup(self, now: float | None = None) -> float:
        display_at = self._display_wakeup()
        lazy_at = self._lazy_render_wakeup(now=now)
        wakeup = min(display_at, lazy_at)
        state = next(iter(self.receiver.states.values()), None)
        if state is None or self.receiver.in_flight is not None or not state.display_frozen:
            return wakeup
        return min(wakeup, self._reference_expiry(state))

    def _effective_full_stage(self, d: UnitDescriptor) -> int:
        if d.is_intra or self.max_useful_stage is None:
            return d.full_stage
        return max(d.reference_stage, min(d.full_stage, self.max_useful_stage))

    def _lazy_render_wakeup(self, *, now: float | None = None) -> float:
        if (not self.lazy_render and not self.defer_partial_prefix) or self.receiver.in_flight is not None:
            return inf
        wakeup = inf
        for state in self.receiver.states.values():
            if state.display_frozen or not self.receiver.reference_ready(state):
                continue
            if self.adaptive_suffix and state.frames is not None:
                continue
            target = state.received_stage
            if target < self._min_decodable_stage(state):
                continue
            if not self.lazy_render and (
                state.descriptor.reference_stage <= 0 or target >= state.descriptor.reference_stage
            ):
                continue
            if (
                self.overlap_pre_decode
                and self.hello.mode == "live"
                and self.receiver.capabilities.incremental_entropy_decode
                and not state.descriptor.is_intra
                and state.descriptor.reference_stage >= 2
                and target < state.descriptor.reference_stage
            ):
                continue
            if (
                self.lazy_render
                and self.hello.mode == "live"
                and state.descriptor.reference_stage > 0
                and target < state.descriptor.reference_stage
                and state.descriptor.reference_stage >= self._effective_full_stage(state.descriptor)
            ):
                continue
            if target > state.decoded_stage or state.frames is None:
                due = self.nominal(state.descriptor.frame_ids[0]) + self.stall_seconds
                eff_lead = (
                    self._emergency_partial_lead_s(state)
                    if (
                        self.lazy_render
                        and self.hello.mode == "live"
                        and state.descriptor.reference_stage > 0
                        and target < state.descriptor.reference_stage
                    )
                    else (
                        self._effective_lazy_lead_s(state, target)
                        if self.lazy_render
                        else self._effective_partial_prefix_lead_s(state, target)
                    )
                )
                if (
                    self.opportunistic_suffix
                    and self.hello.mode == "live"
                    and state.frames is None
                    and state.descriptor.reference_stage > 0
                    and state.descriptor.reference_stage <= target < self._effective_full_stage(state.descriptor)
                    and self._suffix_coalesce_active(state, now)
                ):
                    cand = self._suffix_hold_until(state, due, eff_lead)
                else:
                    cand = due - eff_lead
                if now is not None and cand <= now:
                    continue
                wakeup = min(wakeup, cand)
        return wakeup

    def _display_wakeup(self) -> float:
        if self.done:
            return inf
        if self.stall is not None:
            if self.hello.mode == "vod":
                return inf
            return self.stall + self.max_stall
        return self.nominal(self.next_frame) + self.stall_seconds

    @property
    def done(self) -> bool:
        return self.next_frame == len(self.hello.pts_us)

    def begin_unit(self, d: UnitDescriptor) -> None:
        self.hello.check_unit(d)
        previous = self.receiver.last_announced
        self.receiver.begin_unit(d)
        if d.is_intra and previous is not None and d.frame_ids[0] > previous.frame_ids[-1] + 1:
            # Send the next actual release promptly after a live timeline jump.
            self.urgent_credit = True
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
            ref_s = unit.descriptor.reference_stage
            if (
                not unit.descriptor.is_intra
                and ref_s > 0
                and packet.byte_offset + len(packet.payload) > unit.descriptor.end_offset(ref_s)
            ):
                self._last_suffix_recv_at = now
                ref_at = self._ref_ready_at.get(packet.unit_id)
                if ref_at is not None:
                    self._suffix_gap_by_unit[packet.unit_id] = max(0.0, now - ref_at)
            if arrived.received_stage > before:
                unit.prefix_ready_at = now
                if ref_s > 0 and before < ref_s <= arrived.received_stage:
                    self._ref_ready_at[packet.unit_id] = now
                    if arrived.received_offset > unit.descriptor.end_offset(ref_s):
                        self._suffix_gap_by_unit[packet.unit_id] = 0.0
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

    def _min_decodable_stage(self, state: UnitState) -> int:
        if self._can_overlap_pre_decode(state):
            return 1
        if state.display_frozen and state.descriptor.reference_stage > 0 and not state.reference_committed:
            return state.descriptor.reference_stage
        if self.atomic_policy in ("qp_only", "full_only"):
            return state.descriptor.full_stage
        if self.atomic_policy == "stage5_only":
            return 1 if state.descriptor.is_intra else 5
        if self.atomic_policy == "atomic_stage" and self.locked_stages is not None:
            return self.locked_stages.get(state.descriptor.unit_id, state.descriptor.full_stage)
        return 1

    def _est_render_s(self, state: UnitState, *, p95: bool = False, min_samples: int = 2) -> float:
        ms = (
            self.service_tracker.single_pass_render_ms(p95=p95, min_samples=min_samples)
            if state.decoded_stage == 0
            else self.service_tracker.pass2_render_ms(p95=p95, min_samples=min_samples)
        )
        return ms / 1000.0

    def decode_ready(self, now: float) -> DecodeJob | None:
        rx = self.receiver
        if rx.in_flight is not None:
            return None
        items = (
            sorted(rx.states.items(), key=lambda kv: (kv[1].frames is not None, kv[1].descriptor.frame_ids[0]))
            if rx.capabilities.max_active_decode_sessions != 1
            else rx.states.items()
        )
        for unit, state in items:
            d = state.descriptor
            target = min(state.received_stage, d.reference_stage) if state.display_frozen else state.received_stage
            if target < self._min_decodable_stage(state) or not rx.reference_ready(state):
                continue
            render = self._should_render(state, target, now)
            if render is None:
                continue
            if self.hello.mode == "live" and not d.is_intra and d.reference_stage > 0:
                last_due = self.nominal(d.frame_ids[-1]) + self.stall_seconds
                est_p50_s = self._est_render_s(state, p95=False)
                est_p95_s = self._est_render_s(state, p95=True)
                # Symmetric live dead-frame guard: if expected render completion exceeds the
                # display deadline, downgrade to commit_only so the reference chain catches up.
                if (
                    render
                    and state.frames is None
                    and not state.reference_committed
                    and target >= d.reference_stage
                    and est_p50_s > 0.005
                    and now + est_p50_s > last_due
                ):
                    render = False
                # Clamp to k_ref for commit-only decodes or progressive decode-time catch-up
                # whenever remaining slack is below max(measured p95 decode, 1 frame period).
                frame_period_s = 1.0 / max(1.0, float(self.hello.fps))
                if target > d.reference_stage and (
                    (not render and not state.reference_committed)
                    or (
                        render
                        and rx.capabilities.incremental_entropy_decode
                        and state.frames is None
                        and est_p95_s > 0.005
                        and now + max(est_p95_s, frame_period_s) > last_due
                    )
                ):
                    target = d.reference_stage
            if target > state.decoded_stage or (render and state.frames is None):
                job = rx.prepare_decode(unit, target, render=render)
                eligible_at = self._decode_eligible_at(state, target, job.render, now)
                self.log("DECODE_START", now, unit=unit, stage=target, render=job.render,
                         decode_queue_ms=max(0.0, now - state.prefix_ready_at) * 1000,
                         lazy_hold_ms=max(0.0, eligible_at - state.prefix_ready_at) * 1000,
                         gpu_busy_queue_ms=max(0.0, now - eligible_at) * 1000)
                return job
        return None

    def _decode_eligible_at(self, state: UnitState, target: int, render: bool, now: float) -> float:
        ready_at = state.prefix_ready_at
        if not render or not self.lazy_render:
            return ready_at
        d = state.descriptor
        if self.receiver.capabilities.incremental_entropy_decode and (
            target >= self._effective_full_stage(d)
            or (self.adaptive_suffix and target >= d.reference_stage)
        ):
            return ready_at
        due = self.nominal(d.frame_ids[0]) + self.stall_seconds
        release_at = due - self._effective_lazy_lead_s(state, target)
        return min(now, max(ready_at, release_at))

    def _lazy_render(self, state: UnitState, target: int, now: float) -> bool | None:
        d = state.descriptor
        due = self.nominal(d.frame_ids[0]) + self.stall_seconds
        effective_full = self._effective_full_stage(d)
        # Never allow a newer single-session unit to start and supersede an undisplayed unit.
        next_unit_started = (
            self.receiver.capabilities.max_active_decode_sessions == 1
            and any(
                uid > d.unit_id and other.received_stage >= 1
                for uid, other in self.receiver.states.items()
            )
        )
        rerender_guard = max(0.5 * self._frame_period_s(), 1.25 * self._est_render_s(state, p95=True))
        if state.frames is not None and (self.adaptive_suffix or next_unit_started or (due - now) < rerender_guard):
            return None
        # When the mandatory reference prefix (e.g. k_ref=5) has not yet arrived in live mode,
        # decoding a partial stage cannot commit the reference or unblock unit u+1. If all useful
        # stages are mandatory (k_ref >= effective_full), wait for the atomic mandatory prefix
        # instead of triggering a premature two-pass decode; otherwise allow last-chance rescue.
        if self.hello.mode == "live" and d.reference_stage > 0 and target < d.reference_stage:
            if d.reference_stage >= effective_full or self.adaptive_suffix:
                return None
            emergency_lead = self._emergency_partial_lead_s(state)
            if (due - now) <= emergency_lead + 1e-9:
                return True if (target > state.decoded_stage or state.frames is None) else None
            return None
        needs_ref = bool(d.reference_stage) and not state.reference_committed
        eff_lead = self._effective_lazy_lead_s(state, target)
        if self._is_multi_session_progressive():
            c_p50_s = self.service_tracker.render_ms(target, p95=False) / 1000.0
            c_p95_s = self.service_tracker.render_ms(target, p95=True) / 1000.0
            # Live dead-frame guard: if even the last frame in the chunk will expire before
            # rendering can finish, downgrade to fast commit_only so the reference chain stays intact.
            if self.hello.mode == "live" and state.frames is None and c_p50_s > 0.0:
                last_due = self.nominal(d.frame_ids[-1]) + self.stall_seconds
                if now + 0.80 * c_p50_s > last_due:
                    return False if (needs_ref and target >= d.reference_stage) else None
            # Re-render protection: never re-render an already-rendered chunk if another undisplayed
            # chunk needs commit/render, or if re-rendering risks missing the playback deadline.
            if state.frames is not None:
                other_pending = any(
                    uid != d.unit_id
                    and other.frames is None
                    and not other.display_frozen
                    and other.received_stage >= 1
                    for uid, other in self.receiver.states.items()
                )
                frame_period_s = self._frame_period_s()
                min_rerender_slack = (
                    (1.35 * c_p95_s + frame_period_s) if self.hello.mode == "live" else (c_p95_s + 1.5 * frame_period_s)
                )
                if other_pending or (c_p95_s > 0.0 and (due - now) <= min_rerender_slack):
                    return None
        if (
            self.opportunistic_suffix
            and self.hello.mode == "live"
            and needs_ref
            and state.frames is None
            and d.reference_stage <= target < effective_full
            and not next_unit_started
            and self._suffix_coalesce_active(state, now)
        ):
            # Self-tuning causal suffix coalescing: hold at most the observed p95 TIER_OPT
            # inter-arrival gap (0 ms when TIER_OPT is idle), bounded by measured p95 decode slack.
            hold_until = self._suffix_hold_until(state, due, eff_lead)
            if now + 1e-9 < hold_until:
                return None
        fuse_commit_render = (
            self.hello.mode == "live"
            and needs_ref
            and target >= d.reference_stage
            and (
                self.adaptive_suffix
                or self.overlap_pre_decode
                or d.reference_stage >= 5
                or (due - now) <= eff_lead + 1e-9
            )
        )
        if (
            ((self.receiver.capabilities.incremental_entropy_decode or (self._is_multi_session_progressive() and state.frames is None))
             and target >= effective_full)
            or next_unit_started
            or fuse_commit_render
            or (due - now) <= eff_lead + 1e-9
        ):
            return True if (target > state.decoded_stage or state.frames is None) else None
        return False if (needs_ref and target >= d.reference_stage) else None

    def _should_render(self, state: UnitState, target: int, now: float) -> bool | None:
        if state.display_frozen:
            return False if target > state.decoded_stage else None
        d = state.descriptor
        if (
            self.overlap_pre_decode
            and self.hello.mode == "live"
            and self.receiver.capabilities.incremental_entropy_decode
            and not d.is_intra
            and d.reference_stage >= 2
            and 0 < target < d.reference_stage
        ):
            # Single-shot overlapped pre-decode: run hyper + context + S1..target once with
            # render=False (zero-sync async GPU) while remaining stages are still on the wire.
            return False if state.decoded_stage == 0 else None
        if self.adaptive_suffix and state.frames is not None:
            return None
        if not self.lazy_render:
            if (
                self.defer_partial_prefix
                and state.descriptor.reference_stage > 0
                and 0 < target < state.descriptor.reference_stage
            ):
                due = self.nominal(state.descriptor.frame_ids[0]) + self.stall_seconds
                next_unit_started = (
                    self.receiver.capabilities.max_active_decode_sessions == 1
                    and any(
                        uid > state.descriptor.unit_id and other.received_offset > 0
                        for uid, other in self.receiver.states.items()
                    )
                )
                partial_lead = self._effective_partial_prefix_lead_s(state, target)
                if not next_unit_started and (due - now) > partial_lead + 1e-9:
                    return None
            return True if target > state.decoded_stage else None
        return self._lazy_render(state, target, now)

    def decoded(self, job: DecodeJob, result: DecodeResult, now: float) -> None:
        self.advance(nextafter(now, -inf))
        unit = self.receiver.states[result.unit_id]
        before = unit.reference_committed
        self.receiver.finish_decode(job, result)
        # Never pollute P-frame decode service estimates with 75-85 ms I-frame decodes.
        if not job.descriptor.is_intra:
            self.service_tracker.record(
                result.stage, render=job.render, elapsed_ms=result.cost.elapsed_ms,
                single_pass=(job.offset == 0),
                predecode_only=(not job.render and not result.reference_committed),
            )
        self.decode_finish[result.unit_id] = now
        if not job.descriptor.is_intra:
            if not job.render and not result.reference_committed and job.descriptor.reference_stage >= 2:
                self._overlap_pass1_finish[result.unit_id] = now
            elif job.render:
                pass1_done = self._overlap_pass1_finish.pop(result.unit_id, None)
                ref_ready = self._ref_ready_at.get(result.unit_id, unit.prefix_ready_at)
                wait_after_ref_ms = (
                    max(0.0, pass1_done - ref_ready) * 1000.0 if pass1_done is not None else 0.0
                )
                self._effective_render_ms.append(wait_after_ref_ms + result.cost.elapsed_ms)
        self._ack(unit)
        if unit.reference_committed and not before:
            self.urgent_ack = True
            ref_end = unit.descriptor.end_offset(unit.descriptor.reference_stage)
            uid = result.unit_id
            if ref_end > self.used_playback_bytes_by_unit.get(uid, 0):
                self.used_playback_bytes_by_unit[uid] = ref_end
            self.log("REFERENCE_COMMITTED", now, unit=result.unit_id,
                     stage=unit.descriptor.reference_stage, version=unit.descriptor.reference_version)
        self.log("DECODE_DONE", now, unit=result.unit_id, stage=result.stage, render=job.render,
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
        # True VOD playout waits until data arrives (no black/dropped frames),
        # only releasing if EOS has already arrived and no decode is in flight.
        return not (self.eos and self.receiver.in_flight is None)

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
        unit_id = self.mapping.pop(index, None)
        d = state.descriptor if state is not None else None
        self.rows.append(Display(
            index, self.hello.pts_us[index], self.nominal(index), due,
            now, self.last_frame, unit_id, stage, not stage or stalled,
            duration if not stage else 0.0,
            qp=d.qp if d is not None else None,
            reference_stage=d.reference_stage if d is not None else 0,
            received_bytes=state.received_offset if state is not None else 0,
            decode_finish_time=self.decode_finish.get(unit_id) if unit_id is not None else None,
            display_status=_display_status(stage, self.last_frame, state),
        ))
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
        uid = state.descriptor.unit_id
        if stage > 0:
            used_end = state.descriptor.end_offset(stage)
            if used_end > self.used_playback_bytes_by_unit.get(uid, 0):
                self.used_playback_bytes_by_unit[uid] = used_end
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
            # Check before removal so that a batch of retirements cannot hide
            # pressure on either of the receiver's two capacity limits.
            if (rx.max_units - len(rx.states) <= 4
                    or rx.max_bytes - rx.reserved < state.descriptor.full_size):
                self.urgent_credit = True
            self._ack(state)
            self._overlap_pass1_finish.pop(unit_id, None)
            self._ref_ready_at.pop(unit_id, None)
            gap = self._suffix_gap_by_unit.pop(unit_id, None)
            if gap is not None:
                self._suffix_gaps_s.append(gap)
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
            "used_for_playback_bytes": sum(self.used_playback_bytes_by_unit.values()),
            "codec_container_bytes_at_received_boundaries": self.container_bytes,
            "duplicate_payload_bytes": self.duplicate_bytes, "late_enhancement_bytes": self.late_bytes,
        }


def summarize_e2e_latencies(playback_rows: list[dict], pts0_us: int) -> dict[str, float | None]:
    """Compute capture-to-display E2E latency percentiles for on-time frames and displayed frame ages."""
    on_time_e2e = [
        (r["displayed_at"] - (r["pts_us"] - pts0_us) / 1e6) * 1000.0
        for r in playback_rows
        if r["stage"] > 0
    ]
    age_e2e = [
        (r["displayed_at"] - (playback_rows[r["displayed_from"]]["pts_us"] - pts0_us) / 1e6) * 1000.0
        for r in playback_rows
        if r["displayed_from"] is not None
    ]

    def _pct(vals: list[float], p: float) -> float | None:
        if not vals:
            return None
        s = sorted(vals)
        idx = min(len(s) - 1, max(0, round((p / 100.0) * (len(s) - 1))))
        return round(s[idx], 3)

    return {
        "l_e2e_on_time_p50_ms": _pct(on_time_e2e, 50.0),
        "l_e2e_on_time_p95_ms": _pct(on_time_e2e, 95.0),
        "l_e2e_on_time_p99_ms": _pct(on_time_e2e, 99.0),
        "l_e2e_age_p50_ms": _pct(age_e2e, 50.0),
        "l_e2e_age_p95_ms": _pct(age_e2e, 95.0),
        "l_e2e_age_p99_ms": _pct(age_e2e, 99.0),
    }
