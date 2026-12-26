"""The byte sender and feedback state shared by simulation and persistent TCP."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass
from time import perf_counter_ns
from typing import TYPE_CHECKING, Literal

from .backends.contracts import EncodedUnit
from .backends.ld_wire import compact_unit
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
    from .media import FrameAssembler

STEP_QUANTUM = 16_384
_REFRESH_WAITS = ("drain_before_refresh", "ack_before_refresh")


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
    cancelled_from_offset: int | None = None
    suffix_evaluated: bool = False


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
        self._kernel_wq: float = 0.0
        self._kernel_wq_wb: float = 0.0
        self._kernel_last_sample_at: float = 0.0
        self._kernel_last_bytes_acked: int = 0
        self._kernel_last_retrans: int = 0
        self._kernel_last_retrans_at: float = -1e9
        self._kernel_last_queue_cong_at: float = -1e9
        self._last_encoded_qp: int | None = None
        self._last_encoded_ref_stage: int = 2
        self._last_inter_bytes: float | None = None
        self.complexity_scale: float = 1.0
        self._complexity_window: deque[float] = deque(maxlen=3)
        self._phase_complexity_scales: list[float] = [1.0, 1.0]
        self._phase_complexity_windows: tuple[deque[float], deque[float]] = (deque(maxlen=3), deque(maxlen=3))
        self.suffix_scale: float = 1.0
        self._next_vod_gop = 0
        self._pending_vod_units: deque[EncodedUnit] = deque()
        self._last_vod_qp: int | None = None
        caps = hello.capabilities
        self.max_units = config.streaming.effective_max_units(
            float(hello.fps), caps.frames_per_unit, config.network.rtt_ms,
        )
        self.last_tcp: dict[str, int | float] = {}
        self._last_tcp_log = -math.inf
        self._progress_at = -math.inf
        self._last_refresh_at = -math.inf
        self._refresh_unit = -1
        self._last_block: str | None = None
        self._intra_encode_s = 0.0
        self._inter_start: float | None = None
        self._inter_encode_s = 0.0
        self._intra_start = 0.0
        self._intra_prior = None
        if hello.mode == "live" and caps.supports_intra_recovery:
            min_qp = min(caps.qp_candidates) if caps.qp_candidates else None
            self._intra_prior = next((
                r for r in scheduler.prior.rows if r["intra"] and r["stage"] == 1
                and r["qp"] == min_qp
            ), None)
        self._refresh_prior = self._intra_prior if config.streaming.live_catch_up else None
        self._reserve_slot = self._refresh_prior is not None and self.max_units > 1

    def _unstarted_count(self) -> int:
        return sum(p.queued_offset == 0 and not p.abandoned for p in self.pending.values())

    @property
    def may_offer(self) -> bool:
        limit = self.max_units - int(self._reserve_slot)
        if self.hello.capabilities.max_active_decode_sessions == 1:
            return len(self.pending) < limit and self._unstarted_count() < 2
        return len(self.pending) < limit

    def _blocked(self, reason: str | None, now: float, first: int) -> None:
        if reason != self._last_block:
            self.events.append({"kind": "OFFER_STATE", "time": now, "unit": first,
                                "reason": reason, "pending": len(self.pending),
                                "unstarted": self._unstarted_count(), "limit": self.max_units})
            self._last_block = reason

    def _should_defer_periodic_intra(self, first: int, now: float, available: float) -> tuple[bool, float]:
        prior = self._intra_prior
        if prior is None:
            return False, 0.0
        state = self.state(now, available)
        rate = (
            min(state.goodput, state.harmonic_goodput)
            if state.harmonic_goodput > 0 else state.goodput
        )
        size = float(prior["wire_bytes_per_frame"]) * self.hello.capabilities.intra_frames_per_unit
        # Offline isolated intra decode_ms underestimates live concurrent encode+decode GPU
        # contention (~75-85 ms live vs ~47-52 ms isolated); scale symmetrically when live intra
        # encode latency is observed so neither codec fires guaranteed-late periodic I-frames.
        prior_dec_ms = float(prior["decode_ms"]) * (1.35 if self._intra_encode_s > 0.03 else 1.0)
        decode_s = max(prior_dec_ms, state.observed_decode_ms) / 1000.0
        wire_wait = max(0.0, available - (now + self._intra_encode_s)) + size / max(1.0, rate)
        p_loss = min(0.5, max(0.0, state.loss_ewma))
        n_pkts = max(1, math.ceil(size / max(1.0, float(self.kernel_snd_mss))))
        q1 = 1.0 - ((1.0 - p_loss) ** n_pkts)
        expected_rtx_s = q1 / max(0.5, 1.0 - p_loss) * (2.0 * state.one_way)
        finish = (
            max(available, now + self._intra_encode_s)
            + size / max(1.0, rate)
            + expected_rtx_s
            + state.one_way
            + decode_s
        )
        due = self.deadline(first)
        frame_period_s = 1.0 / max(1.0, float(self.hello.fps))
        network_stressed = (
            self.kernel_congestion_alpha >= 0.5
            or (wire_wait + expected_rtx_s) > frame_period_s
        )
        return (network_stressed and finish > due), finish

    def take_live(self, assembly: FrameAssembler, captured: int, now: float, available: float):
        """Decide recovery before normal admission, even with a full ordinary window."""
        plan = assembly.plan()
        if plan is None or captured < plan[1]:
            return None
        first = plan[0]
        action = self._catch_up(assembly, captured, now, available)
        if action in _REFRESH_WAITS:
            self._blocked(action, now, first)
            return None
        if action == "normal" and not self.may_offer:
            self._blocked("unstarted" if self._unstarted_count() >= 2 else "window", now, first)
            return None
        self._blocked(None, now, first)
        if action == "normal" and self.config.streaming.defer_periodic_intra:
            max_defer = max(1, round(float(self.hello.fps)))
            if assembly.is_deferrable_periodic(max_defer):
                defer, finish = self._should_defer_periodic_intra(first, now, available)
                if defer:
                    p_plan = assembly.plan(defer_periodic=True)
                    if p_plan is not None and captured >= p_plan[1]:
                        self.events.append({
                            "kind": "DEFER_PERIODIC_INTRA", "time": now, "unit": first,
                            "age_frames": first - assembly.last_intra,
                            "predicted_finish": finish, "deadline": self.deadline(first),
                            "congestion_alpha": self.kernel_congestion_alpha,
                        })
                        return assembly.take(captured, defer_periodic=True)
        return assembly.take(captured)

    def _catch_up(
        self, assembly: FrameAssembler, captured: int, now: float, available: float,
    ) -> Literal["normal", "refresh", "drain_before_refresh", "ack_before_refresh"]:
        prior = self._refresh_prior
        first = assembly.next_frame
        count = self.hello.capabilities.intra_frames_per_unit
        latest = min(captured, len(self.hello.pts_us)) - count
        if (prior is None or not 0 < first < latest or self.playback_frame >= len(self.hello.pts_us)
                or now - self._last_refresh_at < 1.0):
            return "normal"
        # Both clocks start around HELLO. Use a guarded local lower bound if
        # reverse STATUS stalls. Never use the clock estimate as receive credit.
        guard = (self.config.network.rtt_ms + self.config.streaming.feedback_ms) / 1000
        lag = max(self.deadline(self.playback_frame), now - guard) - self.deadline(first)
        if lag < 0.2:
            return "normal"
        size = float(prior["wire_bytes_per_frame"]) * count
        reserved = [p for p in self.pending.values() if p.announced]
        if (len(reserved) >= self.max_units or size + sum(p.unit.descriptor.full_size for p in reserved)
                > self.config.streaming.max_bytes):
            return "normal"
        rate = max(1.0, self.kernel_delivery_bps or float(self.goodput.estimate))
        rtt = (self.live_rtt_ms or self.config.network.rtt_ms) / 1000
        service = size / rate + rtt / 2 + float(prior["decode_ms"]) / 1000
        # Do not freeze the chain on a path that cannot carry a refresh even
        # with an empty queue. Otherwise, let existing bytes drain first.
        encoded = now + self._intra_encode_s
        if encoded + service > self.deadline(latest):
            return "normal"
        if self.kernel_notsent_bytes > 2 * self.kernel_snd_mss:
            return "drain_before_refresh"
        if now - self._progress_at > max(0.1, rtt):
            # Waiting on an idle link would prevent the very next ACK.
            outstanding = (
                self.kernel_notsent_bytes or self.last_tcp.get("unacked", 0)
                if self.last_tcp else any(p.sent_offset > p.acked_offset for p in reserved)
            )
            return "ack_before_refresh" if outstanding else "normal"
        finish = max(available, encoded) + service
        if finish > self.deadline(latest):
            return "normal"
        # Earlier units have expired. Only cancel future sends. Published
        # descriptors retain their byte/slot reservations until actual retirement.
        cancelled = 0
        for pending in self.pending.values():
            if not pending.abandoned:
                d = pending.unit.descriptor
                cancelled += max(0, d.end_offset(d.reference_stage) - pending.queued_offset)
                pending.abandoned = True
        self._prune()
        self._last_refresh_at, self._refresh_unit = now, latest
        self.suspended_until_intra = True
        assembly.next_frame, assembly.recover = latest, True
        self.events.append({
            "kind": "CATCH_UP_INTRA", "time": now, "from_frame": first, "to_frame": latest,
            "playback_frame": self.playback_frame, "lag_ms": 1000 * lag,
            "ack_age_ms": 1000 * (now - self._progress_at), "notsent_bytes": self.kernel_notsent_bytes,
            "cancelled_reference_bytes": cancelled, "expected_wire_bytes": size,
            "rate_bytes_s": rate, "predicted_slack_ms": 1000 * (self.deadline(latest) - finish),
        })
        return "refresh"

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

    def observe_encoded(self, unit: EncodedUnit, *, now: float | None = None) -> EncodedUnit:
        """Record encode timing and online complexity/suffix statistics at encode completion."""
        d = unit.descriptor
        if d.is_intra and now is not None:
            self._intra_encode_s = max(0.0, now - self._intra_start)
        elif now is not None and self._inter_start is not None:
            self._inter_encode_s = max(0.0, now - self._inter_start)
            self._inter_start = None
        self.hello.check_unit(d)
        # Keep the complexity estimate in the native calibration domain.
        # All offsets, acknowledgements and capacity checks use transmitted bytes.
        compacted = compact_unit(unit) if (self.config.streaming.compact_ld and not d.is_intra) else unit
        if compacted.descriptor.full_size > self.config.streaming.max_bytes:
            raise ValueError("one coding unit exceeds the configured receive byte capacity")
        if d.qp is not None:
            self._last_encoded_qp = int(d.qp)
        if not d.is_intra and d.reference_stage > 0:
            self._last_encoded_ref_stage = int(d.reference_stage)
        if not d.is_intra:
            cap_s = (
                max(d.reference_stage, min(compacted.descriptor.full_stage, self.config.streaming.max_useful_stage))
                if self.config.streaming.max_useful_stage is not None
                else compacted.descriptor.full_stage
            )
            self._last_inter_bytes = float(compacted.descriptor.end_offset(cap_s))
        if self.config.streaming.content_scaling and d.qp is not None:
            if d.is_intra:
                if d.unit_id > 0:
                    self._complexity_window.clear()
                    self.complexity_scale = 0.5 * self.complexity_scale + 0.5
                    for ph in (0, 1):
                        self._phase_complexity_windows[ph].clear()
                        self._phase_complexity_scales[ph] = 0.5 * self._phase_complexity_scales[ph] + 0.5
            else:
                from .scheduler import Policy
                full = self.scheduler.policy in (Policy.QP_ONLY, Policy.FULL_ONLY)
                unified = self.config.streaming.unified_rd_planner
                # Under unified RD, track base-layer (k_ref<=2) complexity orthogonally from suffix energy gamma.
                if unified:
                    k_target = 1 if d.reference_stage == 1 else min(2, d.full_stage)
                else:
                    k_target = d.full_stage if full else max(1, d.reference_stage)
                prior_bytes = self.scheduler.prior.expected_ref_bytes(
                    intra=False,
                    qp=d.qp,
                    reference_stage=k_target,
                    count=len(d.frame_ids),
                    full=full and not unified,
                )
                if prior_bytes and prior_bytes > 0:
                    actual_bytes = float(data_wire_bytes(d.end_offset(k_target)))
                    ratio = min(3.0, max(0.12, actual_bytes / prior_bytes))
                    self._complexity_window.append(ratio)
                    med = sorted(self._complexity_window)[len(self._complexity_window) // 2]
                    self.complexity_scale = 0.75 * self.complexity_scale + 0.25 * med
                    if self.config.streaming.leaky_bucket_budget:
                        ph = int(d.unit_id) & 1
                        pw = self._phase_complexity_windows[ph]
                        pw.append(ratio)
                        pmed = sorted(pw)[len(pw) // 2]
                        self._phase_complexity_scales[ph] = 0.75 * self._phase_complexity_scales[ph] + 0.25 * pmed
                if unified and d.full_stage >= 8:
                    o2 = d.end_offset(2)
                    o8 = d.end_offset(8)
                    cal_ratio = self.scheduler.prior.expected_suffix_ratio(
                        qp=d.qp, reference_stage=max(2, d.reference_stage)
                    )
                    if o2 > 0 and o8 >= o2 and cal_ratio and cal_ratio > 0:
                        obs_ratio = (o8 - o2) / float(o2)
                        raw_gamma = min(2.0, max(0.25, obs_ratio / cal_ratio))
                        self.suffix_scale = 0.75 * self.suffix_scale + 0.25 * raw_gamma
        return compacted

    def offer(self, unit: EncodedUnit, *, now: float | None = None) -> None:
        unit = self.observe_encoded(unit, now=now)
        d = unit.descriptor
        if self.suspended_until_intra:
            if not d.is_intra:
                return
            self.suspended_until_intra = False
        self.pending[d.unit_id] = Pending(unit)

    def observe_kernel_telemetry(self, ti: dict[str, int | float], now: float) -> None:
        self.last_tcp = ti
        if self.hello.mode == "live" and now - self._last_tcp_log >= 1 / float(self.hello.fps):
            self.events.append({"kind": "TCP_INFO", "time": now, **ti})
            self._last_tcp_log = now
        rtt_ms = float(ti.get("rtt_ms", 0.0))
        if rtt_ms > 0:
            self.live_rtt_ms = rtt_ms
        min_rtt = float(ti.get("min_rtt_ms", 0.0))
        if min_rtt > 0:
            # Trust transport-maintained rolling P10 baseline RTT (eliminates stale left-tail outliers).
            self.kernel_min_rtt_ms = min_rtt
        elif rtt_ms > 0:
            self.kernel_min_rtt_ms = (
                rtt_ms if self.kernel_min_rtt_ms is None else min(self.kernel_min_rtt_ms, rtt_ms)
            )
        retrans = int(ti.get("total_retrans", 0))
        if retrans > self._kernel_last_retrans:
            self._kernel_last_retrans = retrans
            self._kernel_last_retrans_at = now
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
        idle_rttvar = float(ti.get("idle_rttvar_ms", 0.0))
        # Cap the jitter allowance using idle link jitter so sustained queueing cannot mask w_q
        # while genuine high-jitter wireless links do not hallucinate congestion.
        jitter_cap = max(0.25 * max(ref_min, frame_ms), 1.8 * idle_rttvar) if idle_rttvar > 0 else 0.25 * max(ref_min, frame_ms)
        jitter_guard = min(self.kernel_rttvar_ms, jitter_cap)
        r_base = ref_min + 2.0 * jitter_guard
        excess_rtt = max(0.0, rtt_ms - r_base) if (ref_min > 0 and rtt_ms > 0) else 0.0
        app_limited = bool(ti.get("delivery_rate_app_limited", False))
        if app_limited and self.kernel_notsent_bytes < 2 * self.kernel_snd_mss and excess_rtt <= 12.0:
            phi = 0.0
        else:
            phi = excess_rtt / max(ref_min, frame_ms) if (ref_min > 0 and rtt_ms > 0) else 0.0
        w_q = min(1.0, max(0.0, phi / 0.5))
        self._kernel_wq = w_q
        bytes_acked = int(ti.get("bytes_acked", 0))
        deliv_mbps = float(ti.get("delivery_rate_mbps", 0.0))
        if bytes_acked > self._kernel_last_bytes_acked:
            self._kernel_last_bytes_acked = bytes_acked
            self._progress_at = now
            if deliv_mbps > 0:
                bps = deliv_mbps * 125_000.0
                if self.kernel_delivery_bps is None:
                    self.kernel_delivery_bps = bps
                elif bps < self.kernel_delivery_bps:
                    self.kernel_delivery_bps = 0.5 * self.kernel_delivery_bps + 0.5 * bps
                else:
                    self.kernel_delivery_bps = 0.75 * self.kernel_delivery_bps + 0.25 * bps
        est_rate = self.kernel_delivery_bps or float(self.goodput.estimate)
        if w_q >= 1.0 and self.goodput.recent:
            est_rate = min(est_rate, float(self.goodput.estimate))
        bdp_bytes = max(4.0 * self.kernel_snd_mss, est_rate * max(ref_min, 10.0) / 1000.0)
        # Never hallucinate queue congestion from a single normal frame smoothly pacing over one
        # frame interval on low-RTT wired links (where 0.5*BDP < 1 frame).
        backlog_scale = max(0.5 * bdp_bytes, est_rate / max(1.0, float(self.hello.fps)))
        w_b = min(1.0, max(0.0, self.kernel_notsent_bytes / backlog_scale))
        w_rtx = math.exp(-max(0.0, now - self._kernel_last_retrans_at) / 0.5) if self._kernel_last_retrans > 0 else 0.0
        self._kernel_wq_wb = max(w_q, w_b)
        if self._kernel_wq_wb >= 1.0:
            self._kernel_last_queue_cong_at = now
        w_cong = (
            math.exp(-max(0.0, now - self._kernel_last_queue_cong_at) / 0.25)
            if self._kernel_last_queue_cong_at > -1e8 else 0.0
        )
        self.kernel_congestion_alpha = max(self._kernel_wq_wb, w_rtx, w_cong)

    def state(self, now: float, available: float) -> SendState:
        unconfirmed = 0
        for p in self.pending.values():
            eff_q = (
                min(p.queued_offset, p.cancelled_from_offset)
                if p.cancelled_from_offset is not None
                else p.queued_offset
            )
            if self.config.streaming.cancel_post_encode_opt and not p.unit.descriptor.is_intra:
                ref_end = p.unit.descriptor.end_offset(max(1, p.unit.descriptor.reference_stage))
                mand_unconf = max(0, min(eff_q, ref_end) - min(p.acked_offset, ref_end))
                opt_unconf = max(0, max(0, eff_q - ref_end) - max(0, p.acked_offset - ref_end))
                unconfirmed += mand_unconf + round(0.25 * opt_unconf)
            else:
                unconfirmed += max(0, eff_q - p.acked_offset)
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
        alpha_cong_out = self._kernel_wq
        if self.kernel_delivery_bps is not None:
            ref_min = self.kernel_min_rtt_ms or max(10.0, rtt_ms)
            w_cong_now = (
                math.exp(-max(0.0, now - self._kernel_last_queue_cong_at) / 0.25)
                if self._kernel_last_queue_cong_at > -1e8 else 0.0
            )
            ref_rate = (
                min(self.kernel_delivery_bps, raw_est)
                if max(self._kernel_wq_wb, w_cong_now) >= 0.75 and recent
                else self.kernel_delivery_bps
            )
            bdp_bytes = max(4.0 * self.kernel_snd_mss, ref_rate * max(ref_min, 10.0) / 1000.0)
            has_live_inf = "inflight_bytes" in self.last_tcp
            if has_live_inf:
                net_inf = int(self.last_tcp["inflight_bytes"])
                net_q = self.kernel_notsent_bytes
                w_u = min(1.0, max(0.0, (net_q + net_inf - 1.5 * bdp_bytes) / max(1.0, bdp_bytes)))
            else:
                w_u = min(1.0, max(0.0, (unconfirmed - bdp_bytes) / bdp_bytes))
            w_rtx_now = math.exp(-max(0.0, now - self._kernel_last_retrans_at) / 0.5) if self._kernel_last_retrans > 0 else 0.0
            alpha_cong = min(1.0, max(self._kernel_wq_wb, w_u, w_cong_now))
            alpha_cong_out = self._kernel_wq
            alpha = min(1.0, max(alpha_cong, w_rtx_now))
            c_tcp = self.kernel_delivery_bps
            app_limited = bool(self.last_tcp.get("delivery_rate_app_limited", False))
            if has_live_inf:
                if self.config.streaming.mae_rate_control and "mae_target_bytes_s" in self.last_tcp:
                    # Official MAE-NSDI-26: AimdRateControl target divided by wire/loss overhead drives
                    # encoder bitrate directly (no risk-aware Cantelli planner).
                    mae_bps = max(1e3, float(self.last_tcp["mae_target_bytes_s"]))
                    raw_est = mae_bps
                    raw_harm = mae_bps
                    bias = 1.0
                else:
                    # Live UDP transport already reports an unbiased, congestion- and loss-adjusted
                    # capacity rate in c_tcp; never blend it down to wall-clock app bitrate FeedbackState.goodput
                    # when a single frame briefly lifts net_inf above BDP on an uncongested link.
                    raw_est = 0.85 * c_tcp
                    raw_harm = 0.85 * c_tcp
            elif app_limited and alpha_cong < 0.25:
                # Idle wall-clock FeedbackState.goodput reflects application send rate, not link capacity;
                # non-congestive wireless retransmissions are already discounted inside transport c_tcp.
                raw_est = max(raw_est, 0.85 * c_tcp)
                raw_harm = max(raw_harm, 0.85 * c_tcp)
            else:
                raw_est = (1.0 - alpha) * max(raw_est, 0.80 * c_tcp) + alpha * min(raw_est, c_tcp)
                raw_harm = (1.0 - alpha) * max(raw_harm, 0.80 * c_tcp) + alpha * min(raw_harm, c_tcp)
            if has_live_inf:
                # Use true excess wire backlog (not slow application decode-ACK pipeline lag) to avoid
                # bang-bang QP oscillation while still reacting immediately to real queue buildup.
                unqueued_pending = 0
                for p in self.pending.values():
                    if p.abandoned:
                        continue
                    d = p.unit.descriptor
                    if self.config.streaming.cancel_post_encode_opt and not d.is_intra:
                        target_end = d.end_offset(max(1, d.reference_stage))
                    elif self.config.streaming.max_useful_stage is not None and not d.is_intra:
                        target_end = d.end_offset(
                            max(d.reference_stage, min(d.full_stage, self.config.streaming.max_useful_stage))
                        )
                    elif self.scheduler.policy.value == "stage5_only" and not d.is_intra:
                        target_end = d.end_offset(min(d.full_stage, 5))
                    else:
                        target_end = d.full_size
                    unqueued_pending += max(0, target_end - p.queued_offset)
                unconfirmed = unqueued_pending + net_q + max(0, net_inf - round(bdp_bytes))
        est_gp = max(1e3, raw_est * bias)
        harmonic = max(1e3, raw_harm * bias)
        c_scale = self.complexity_scale if self.config.streaming.content_scaling else 1.0
        loss_ewma = float(self.last_tcp.get("loss_ewma", 0.0))
        rtt_val = float(self.last_tcp.get("rtt_ms", 0.0))
        min_rtt_val = float(self.last_tcp.get("min_rtt_ms", 0.0))
        idle_rv = float(self.last_tcp.get("idle_rttvar_ms", 0.0))
        rttvar_val = float(self.last_tcp.get("rttvar_ms", self.kernel_rttvar_ms))
        j_guard = min(rttvar_val, max(2.0, 1.8 * idle_rv) if idle_rv > 0 else 8.0)
        q_ms = max(0.0, rtt_val - (min_rtt_val + 1.8 * j_guard)) if (rtt_val > 0 and min_rtt_val > 0) else 0.0
        recent_rtx = self._kernel_last_retrans > 0 and (now - self._kernel_last_retrans_at) < 1.5
        probe_credit = int(self.last_tcp.get("probe_credit_bytes", 0)) if self.config.streaming.suffix_probe else 0
        total_queued = int(self.last_tcp.get("total_queued_bytes", self.kernel_notsent_bytes))
        measured_deliv = float(self.last_tcp.get("measured_delivery_bps", 0.0))
        mae_agg = float(self.last_tcp.get("mae_aggressive_state", 1.0))
        return SendState(now, available, decoder_available, est_gp, one_way,
                         unconfirmed, self.config.streaming.max_bytes, self.decoder_ms,
                         harmonic_goodput=harmonic, complexity_scale=c_scale,
                         congestion_alpha=alpha_cong_out, loss_ewma=loss_ewma,
                         queue_ms=q_ms, rttvar_ms=rttvar_val, recent_rtx=recent_rtx,
                         frame_period_s=1.0 / max(1.0, float(self.hello.fps)),
                         notsent_bytes=self.kernel_notsent_bytes,
                         total_queued_bytes=total_queued,
                         measured_delivery_bps=measured_deliv,
                         suffix_scale=self.suffix_scale,
                         prev_ref_stage=self._last_encoded_ref_stage,
                         probe_credit_bytes=probe_credit,
                         mae_aggressive_state=mae_agg)

    def deadline(self, frame: int) -> float:
        return (self.hello.pts_us[frame] - self.hello.pts_us[0]) / 1e6 + (
            self.hello.delay_ms / 1000 + self.stall
        )

    def choose_qp(self, first: int, count: int, *, intra: bool, now: float, available: float) -> int | None:
        return self.choose_encoding_plan(first, count, intra=intra, now=now, available=available)[0]

    def choose_encoding_plan(self, first: int, count: int, *, intra: bool, now: float, available: float,
                             allow_dynamic_ref: bool = False) -> tuple[int | None, int]:
        began = perf_counter_ns()
        state = self.state(now, available)
        if (
            self.config.streaming.leaky_bucket_budget
            and self.config.streaming.content_scaling
            and not intra
        ):
            ph = int(first) & 1
            if self._phase_complexity_windows[ph]:
                state = SendState(
                    state.now, state.available, state.decoder_available, state.goodput, state.one_way,
                    state.unconfirmed_bytes, state.offered_credit, state.observed_decode_ms,
                    harmonic_goodput=state.harmonic_goodput,
                    complexity_scale=self._phase_complexity_scales[ph],
                    congestion_alpha=state.congestion_alpha, loss_ewma=state.loss_ewma,
                    queue_ms=state.queue_ms, rttvar_ms=state.rttvar_ms, recent_rtx=state.recent_rtx,
                    frame_period_s=state.frame_period_s, notsent_bytes=state.notsent_bytes,
                    total_queued_bytes=state.total_queued_bytes,
                    measured_delivery_bps=state.measured_delivery_bps,
                    suffix_scale=state.suffix_scale, prev_ref_stage=state.prev_ref_stage,
                    probe_credit_bytes=state.probe_credit_bytes,
                    mae_aggressive_state=state.mae_aggressive_state,
                )
        deadline, duration = self.deadline(first), count / float(self.hello.fps)
        mae_tight_vbv = bool(
            self.config.streaming.mae_rate_control
            and float(self.last_tcp.get("mae_aggressive_state", 1.0)) > 2.0
        )
        allocation = self.scheduler.encoding_budget(
            state, deadline, duration,
            intra_boost=intra and self.hello.capabilities.stateful_reference,
            leaky_bucket=self.config.streaming.leaky_bucket_budget and not mae_tight_vbv,
        )
        prediction = None
        full_ref = self.hello.capabilities.reference_stage
        max_qp_slew = (
            self._last_encoded_qp + 6
            if (
                (self.config.streaming.unified_rd_planner or self.config.streaming.risk_aware_qp)
                and not intra
                and self.config.streaming.qp is None
                and self._last_encoded_qp is not None
                and len(self.hello.capabilities.qp_candidates) > 8
            )
            else None
        )
        plan = self.scheduler.choose_encoding_plan(
            self.hello.capabilities, self.config.streaming.qp, intra=intra, count=count,
            state=state, deadline=deadline, duration=duration, allow_dynamic_ref=allow_dynamic_ref,
            allocation=allocation,
            progressive_opt_qp=(
                self.config.streaming.cancel_post_encode_opt
                and self.hello.capabilities.reference_stage == 1
            ),
            compact_ld=self.config.streaming.compact_ld,
            max_qp_slew=max_qp_slew,
        )
        qp, original_ref = plan
        if (self.config.streaming.joint_reference and not intra and allow_dynamic_ref
                and qp is not None and 0 < original_ref < full_ref):
            prediction = self.scheduler.predict_reference(
                qp, original_ref, full_ref, state, deadline=deadline,
                encode_s=self._inter_encode_s, compact=self.config.streaming.compact_ld,
            )
            if prediction is not None:
                plan = qp, prediction.reference
        slew_capped = False
        if (
            not intra
            and self.config.streaming.qp is None
            and plan[0] is not None
            and self._last_encoded_qp is not None
            and len(self.hello.capabilities.qp_candidates) > 8
        ):
            # Symmetric upward QP slew limit for Dense-QP: prevents post-Intra / empty-pipe residual spikes
            # while leaving downward QP drops on congestion completely unconstrained.
            max_up = self._last_encoded_qp + 6
            if plan[0] > max_up:
                capped = [q for q in self.hello.capabilities.qp_candidates if q <= max_up]
                if capped:
                    plan = (max(capped), plan[1])
                    slew_capped = True
        if intra:
            self._intra_start = now
            if first == self._refresh_unit:
                min_qp = min(self.hello.capabilities.qp_candidates) if self.hello.capabilities.qp_candidates else None
                plan = (min_qp, 1)
        else:
            self._inter_start = now
        self.qp_calls += 1
        self.qp_ns += perf_counter_ns() - began
        self.events.append({
            "kind": "ENCODING_PLAN", "unit": first, "time": now, "intra": intra,
            "qp": plan[0], "reference_stage": plan[1], "deadline": deadline,
            "slew_capped": slew_capped,
            "reference_before_joint": original_ref, "inter_encode_s": self._inter_encode_s,
            "display_prediction": asdict(prediction) if prediction is not None else None,
            "duration_s": duration, "pending": len(self.pending), "max_units": self.max_units,
            "playback_frame": self.playback_frame, "retired_through": self.retired_through,
            "tcp": self.last_tcp, **asdict(state), **asdict(allocation),
        })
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
        # Pausing the encoder alone would still let previously encoded old
        # descriptors and DATA refill the kernel queue while we wait.
        if self._last_block in _REFRESH_WAITS:
            return None
        next_unit = self._next_unannounced()
        single_session = self.hello.capabilities.max_active_decode_sessions == 1
        unstarted_announced = single_session and any(
            p.announced and not p.abandoned and p.queued_offset == 0
            for p in self.pending.values()
        )
        if next_unit is not None and not unstarted_announced and self._has_room(next_unit):
            next_unit.announced = True
            return write_unit(next_unit.unit.descriptor)
        state = self.state(now, available)
        if decision := self._choose_prefix(state):
            return self._data(decision, now, state)
        if next_unit is not None and self._has_room(next_unit):
            next_unit.announced = True
            return write_unit(next_unit.unit.descriptor)
        if self.exhausted and next_unit is None:
            self.eos = True
            return frame_message(EOS, b"")
        return None

    def _choose_prefix(self, state: SendState):
        began = perf_counter_ns()
        views = self._views()
        decision = self.scheduler.choose(views, state)
        if self.config.streaming.adaptive_suffix:
            opportunistic = self.config.streaming.opportunistic_suffix
            for v in views:
                d = v.descriptor
                if not d.is_intra and d.reference_stage > 0 and d.stage_for_bytes(v.queued_offset) >= d.reference_stage:
                    p = self.pending.get(d.unit_id)
                    if p is not None and (
                        not opportunistic
                        or (decision is not None and decision.unit_id == d.unit_id and decision.stage > d.reference_stage)
                        or p.decoded_stage >= d.reference_stage
                    ):
                        p.suffix_evaluated = True
        self.prefix_calls += 1
        self.prefix_ns += perf_counter_ns() - began
        return decision

    def _next_unannounced(self) -> Pending | None:
        return next((p for p in self.pending.values() if not p.announced and not p.abandoned), None)

    def _views(self) -> tuple[UnitView, ...]:
        views = []
        adaptive_suffix = self.config.streaming.adaptive_suffix
        latest_announced = (
            max((p.unit.descriptor.unit_id for p in self.pending.values() if p.announced and not p.abandoned), default=-1)
            if adaptive_suffix else -1
        )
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
            if (already_played or p.cancelled_from_offset is not None) and not ref_pending:
                continue
            if (
                adaptive_suffix
                and not d.is_intra
                and d.reference_stage > 0
                and not ref_pending
                and (p.suffix_evaluated or d.unit_id < latest_announced)
            ):
                p.suffix_evaluated = True
                continue
            views.append(self._view(p))
        return tuple(views)

    def _has_room(self, next_unit: Pending) -> bool:
        reserved = sum(p.unit.descriptor.full_size for p in self.pending.values() if p.announced)
        d = next_unit.unit.descriptor
        limit = self.config.streaming.max_bytes
        if self._reserve_slot and reserved and d.unit_id != self._refresh_unit:
            assert self._refresh_prior is not None
            limit -= math.ceil(float(self._refresh_prior["wire_bytes_per_frame"])
                               * self.hello.capabilities.intra_frames_per_unit)
        return reserved + d.full_size <= limit

    def _view(self, pending: Pending) -> UnitView:
        d = pending.unit.descriptor
        frame = min(max(self.playback_frame, d.frame_ids[0]), d.frame_ids[-1])
        return UnitView(d, pending.queued_offset, pending.acked_offset, pending.decoded_stage,
                        self.deadline(frame), d.reference_stage > 0 and not pending.reference_committed)

    def _data(self, decision, now: float, state: SendState) -> bytes:
        p = self.pending[decision.unit_id]
        end, split_reason = self._packet_end(p.unit.descriptor, decision, state)
        packet = ProgressivePacket(self.hello.stream_id, decision.unit_id, decision.offset,
                                   p.unit.payload[decision.offset:end])
        p.queued_offset = end
        event = {"kind": "PACKET_ENQUEUED", "time": now, "unit": decision.unit_id,
                 "offset": decision.offset, "end": end, "selected_stage": decision.stage,
                 "qp": p.unit.descriptor.qp, "predicted_finish": decision.finish}
        if split_reason is not None:
            event["split_reason"] = split_reason
        self.events.append(event)
        return frame_message(DATA, packet.serialize())

    def _selective_split_reason(self, d, target_end: int, frame: int, state: SendState) -> str | None:
        stage1_end = d.end_offset(1)
        if not (stage1_end < target_end and target_end - stage1_end >= 3072):
            return None
        cons_gp = (
            min(state.goodput, state.harmonic_goodput)
            if state.harmonic_goodput > 0 else state.goodput
        )
        start = max(state.available, state.now)
        est_t = self.scheduler.quality.estimate(
            d, d.stage_for_bytes(target_end), content=self.scheduler.policy.content,
        )
        cons_finish = max(
            start + data_wire_bytes(target_end) / max(1.0, cons_gp) + state.one_way,
            state.decoder_available,
        ) + max(est_t.decode_ms, state.observed_decode_ms) / 1000.0
        due = self.deadline(frame)
        cons_slack = due - cons_finish
        if cons_slack <= 0.045:
            return "deadline"
        if self.kernel_congestion_alpha >= 0.35 and cons_slack <= 0.09:
            return "congestion"
        if target_end >= 10240 and (due - start) <= 0.165:
            return "tight_large"
        return None

    def mark_opt_cancelled(self, unit_id: int, min_offset: int) -> None:
        p = self.pending.get(unit_id)
        if p is not None:
            p.cancelled_from_offset = (
                min_offset if p.cancelled_from_offset is None else min(p.cancelled_from_offset, min_offset)
            )

    def _packet_end(self, d, decision, state: SendState) -> tuple[int, str | None]:
        if not self.scheduler.policy.stage_stepping:
            return min(decision.stop, decision.offset + DATA_LIMIT), None
        ref_end = d.end_offset(d.reference_stage) if d.reference_stage > 0 else 0
        if self.config.streaming.cancel_post_encode_opt and not d.is_intra and d.reference_stage < d.full_stage:
            if decision.offset == 0 and decision.stop <= 1140:
                return min(decision.stop, DATA_LIMIT), None
            if decision.offset < ref_end:
                return min(decision.stop, ref_end, decision.offset + DATA_LIMIT), None
            # Emit [ref_end, decision.stop) as one span so UDP packs optional stages into full
            # MTU chunks instead of 7 tiny per-stage packets (avoiding header bloat & netem drops).
            return min(decision.stop, decision.offset + DATA_LIMIT), None
        if self.config.streaming.selective_prefix_split and d.valid_frames == 1:
            if decision.offset < ref_end:
                target_end = min(decision.stop, ref_end)
                frame = min(max(self.playback_frame, d.frame_ids[0]), d.frame_ids[-1])
                if decision.stop - ref_end <= 6144 and (self.deadline(frame) - decision.finish) >= 0.05:
                    target_end = decision.stop
                if (decision.offset == 0 and not d.is_intra and d.reference_stage > 1
                        and (reason := self._selective_split_reason(d, target_end, frame, state))):
                    return min(d.end_offset(1), decision.offset + DATA_LIMIT), reason
                return min(target_end, decision.offset + DATA_LIMIT), None
            return min(decision.stop, decision.offset + DATA_LIMIT), None
        if decision.offset < ref_end:
            target_end = min(decision.stop, ref_end)
            frame = min(max(self.playback_frame, d.frame_ids[0]), d.frame_ids[-1])
            if (
                d.valid_frames == 1
                and decision.stop - ref_end <= 6144
                and (self.deadline(frame) - decision.finish) >= 0.05
            ):
                target_end = decision.stop
            return min(target_end, decision.offset + STEP_QUANTUM), None
        if d.valid_frames == 1:
            return min(decision.stop, decision.offset + STEP_QUANTUM), None
        next_stage = min(d.stage_for_bytes(decision.offset) + 1, decision.stage)
        return min(decision.stop, d.end_offset(next_stage), decision.offset + STEP_QUANTUM), None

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
            self._acknowledge(body, now)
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
        if missing < self._refresh_unit:
            return False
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

    def _acknowledge(self, body: bytes, now: float) -> None:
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
            if ack.offset > p.acked_offset and not self.last_tcp:
                self._progress_at = now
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

    def __init__(self, interval: float, *, measured_link: bool, immediate_retire: bool = False):
        self.immediate_retire = immediate_retire
        self.retired_through = -1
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
                    or playback.next_frame != self.playback_frame
                    or self.immediate_retire and playback.receiver.retired_through > self.retired_through)

    def messages(self, play: Playback, now: float, *, final: bool = False) -> list[bytes]:
        messages = []
        if play.recovery is not None:
            messages.append(write_recover(play.recovery))
            play.recovery = None
        handshake_due = self.measured_link and not self._handshake_reported and self.bytes_since_status > 0
        due = final or handshake_due or (self.pending(play) and now >= self.last_status + self.interval - 1e-9)
        advanced = play.receiver.retired_through > self.retired_through
        released = self.immediate_retire and advanced and play.urgent_credit
        if (due or released or play.urgent_ack) and (ack := play.acknowledgements()):
            messages.append(write_ack(ack))
        if due or released:
            self.retired_through = play.receiver.retired_through
            if advanced:
                play.urgent_credit = False
        if due:
            self._handshake_reported = True
            messages.append(self._status(play, now))
        elif released:
            # A zero rate returns credit without resetting the throughput sample.
            messages.append(write_status(Status(play.receiver.reserved, round(self.decode_ms * 1000),
                                                0.0, play.next_frame, round(play.stall_seconds * 1e6),
                                                self.retired_through)))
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
