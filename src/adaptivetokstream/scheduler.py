"""Causal dual-stage decisions over real byte ranges and measured decode costs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

from .backends.contracts import CodecCapabilities, UnitDescriptor
from .backends.ld_wire import LD_OVERHEAD, native_overhead
from .estimator import QualityEstimator, StagePriorEstimator
from .protocol import data_wire_bytes


class Policy(str, Enum):
    FIXED = "fixed"
    QP_ONLY = "qp_only"
    FULL_ONLY = "full_only"
    STAGE5_ONLY = "stage5_only"
    ATOMIC_STAGE = "atomic_stage"
    PREFIX_ONLY = "prefix_only"
    NO_DEADLINE = "no_deadline"
    JOINT = "joint"
    CONTENT = "content"
    MPC = "deadline_mpc"
    VOD_WATERFILL = "vod_waterfill"
    ORACLE = "oracle"

    @property
    def dynamic_qp(self) -> bool:
        return self in (
            self.QP_ONLY, self.FULL_ONLY, self.STAGE5_ONLY, self.ATOMIC_STAGE,
            self.NO_DEADLINE, self.JOINT, self.CONTENT, self.MPC,
        )

    @property
    def vod_dynamic_qp(self) -> bool:
        return self not in (self.FIXED, self.PREFIX_ONLY)

    @property
    def atomic_delivery(self) -> bool:
        return self in (self.QP_ONLY, self.FULL_ONLY, self.STAGE5_ONLY, self.ATOMIC_STAGE)

    @property
    def stage_stepping(self) -> bool:
        return self in (
            self.PREFIX_ONLY, self.NO_DEADLINE, self.JOINT, self.CONTENT,
            self.MPC, self.VOD_WATERFILL, self.ORACLE,
        )

    @property
    def content(self) -> bool:
        return self in (self.CONTENT, self.MPC, self.VOD_WATERFILL, self.ORACLE)


@dataclass(frozen=True, slots=True)
class UnitView:
    descriptor: UnitDescriptor
    queued_offset: int
    acked_offset: int
    decoded_stage: int
    deadline: float
    reference_needed: bool


@dataclass(frozen=True, slots=True)
class SendState:
    now: float
    available: float
    decoder_available: float
    goodput: float
    one_way: float
    unconfirmed_bytes: int = 0
    offered_credit: int = 0
    observed_decode_ms: float = 0
    harmonic_goodput: float = 0.0
    complexity_scale: float = 1.0


@dataclass(frozen=True, slots=True)
class EncodingBudget:
    effective_bytes_s: float
    slack_s: float
    allocation_s: float
    budget_bytes: float
    sustained_budget_bytes: float


@dataclass(frozen=True, slots=True)
class Decision:
    unit_id: int
    stage: int
    offset: int
    stop: int
    finish: float
    utility: float


@dataclass(frozen=True, slots=True)
class ReferencePrediction:
    reference: int
    display: int
    finish: float
    utility: float
    wire_bytes: float


class AdaptiveScheduler:
    def __init__(self, policy: Policy, quality: QualityEstimator, prior: StagePriorEstimator,
                 *, fixed_stage: int | None = None, horizon_ms: int = 500, vod: bool = True,
                 safe_buffer_s: float = 4.0, lazy_render_lead_s: float = 0.25,
                 max_useful_stage: int | None = None,
                 oracle_service: Callable[[int, float], float] | None = None):
        if (policy is Policy.ORACLE) != (oracle_service is not None):
            raise ValueError("only the restricted oracle receives a future service function")
        self.policy = policy
        self.quality = quality
        self.prior = prior
        self.fixed_stage = fixed_stage
        self.horizon = horizon_ms / 1000
        self.vod = vod
        self.safe_buffer_s = safe_buffer_s
        self.lazy_render_lead_s = lazy_render_lead_s
        self.max_useful_stage = max_useful_stage
        self.oracle_service = oracle_service
        self.locked_stages: dict[int, int] = {}

    def choose_qp(self, caps: CodecCapabilities, fixed: int | None, *, intra: bool, count: int,
                  state: SendState, deadline: float, duration: float) -> int | None:
        return self.choose_encoding_plan(
            caps, fixed, intra=intra, count=count, state=state, deadline=deadline, duration=duration,
            allow_dynamic_ref=False,
        )[0]

    @staticmethod
    def encoding_budget(state: SendState, deadline: float, duration: float, *,
                        intra_boost: bool) -> EncodingBudget:
        eff_gp = (
            0.65 * state.goodput + 0.35 * state.harmonic_goodput
            if state.harmonic_goodput > 0 else state.goodput
        )
        dec_s = max(0.0, state.observed_decode_ms) / 1000.0
        slack = deadline - max(state.available, state.now) - state.one_way - dec_s
        eff_dur = (
            min(max(duration, 0.28 * slack), 3.5 * duration)
            if intra_boost and slack > duration else min(duration, slack)
        )
        return EncodingBudget(eff_gp, slack, eff_dur,
                              max(0.0, eff_dur * eff_gp - state.unconfirmed_bytes),
                              max(0.0, duration * eff_gp))

    def choose_encoding_plan(
        self,
        caps: CodecCapabilities,
        fixed: int | None,
        *,
        intra: bool,
        count: int,
        state: SendState,
        deadline: float,
        duration: float,
        allow_dynamic_ref: bool = False,
        allocation: EncodingBudget | None = None,
        progressive_opt_qp: bool = False,
        compact_ld: bool = False,
    ) -> tuple[int | None, int]:
        if not caps.supports_qp:
            caps.check_qp(fixed)
            return None, (1 if intra else caps.reference_stage)
        if fixed is not None:
            caps.check_qp(fixed)
            return int(fixed), (1 if intra else caps.reference_stage)
        if self.vod or not self.policy.dynamic_qp:
            return caps.default_qp, (1 if intra else caps.reference_stage)
        unit_intra = intra or not caps.stateful_reference
        allocation = allocation or self.encoding_budget(
            state, deadline, duration, intra_boost=intra and caps.stateful_reference,
        )
        if (
            progressive_opt_qp
            and not unit_intra
            and caps.reference_stage == 1
            and self.policy not in (Policy.QP_ONLY, Policy.FULL_ONLY, Policy.STAGE5_ONLY)
        ):
            qp = self.prior.choose_progressive_qp(
                intra=False,
                count=count,
                budget_bytes=allocation.budget_bytes,
                sustained_budget_bytes=allocation.sustained_budget_bytes,
                candidates=caps.qp_candidates,
                reference_stage=1,
                complexity_scale=state.complexity_scale,
            )
            return qp, 1
        return self.prior.choose_encoding_plan(
            intra=unit_intra,
            count=count,
            budget_bytes=allocation.budget_bytes,
            sustained_budget_bytes=allocation.sustained_budget_bytes,
            candidates=caps.qp_candidates,
            reference_stage=caps.reference_stage,
            full=self.policy in (Policy.QP_ONLY, Policy.FULL_ONLY),
            allow_dynamic_ref=allow_dynamic_ref and not unit_intra and self.policy is not Policy.STAGE5_ONLY,
            complexity_scale=state.complexity_scale,
            compact_ld=compact_ld,
        )

    def predict_reference(
        self, qp: int, low: int, full: int, state: SendState, *, deadline: float,
        encode_s: float, compact: bool,
    ) -> ReferencePrediction | None:
        """Compare same-QP LD references at their best timely display prefix.

        QP stays rate-limited. A temporary dip in the per-frame budget need
        not weaken the reference if the deadline can still accommodate it.
        The service clock already includes the outstanding send queue.
        """
        start = max(state.available, state.now + encode_s)
        best: ReferencePrediction | None = None
        for row in self.prior.ref_tier_rows:
            if row["intra"] or row["qp"] != qp:
                continue
            ref, stage = int(row["reference_stage"]), int(row["stage"])
            if ref not in (low, full) or stage < ref:
                continue
            estimate = self.prior.ref_tier_priors[False, qp, ref, stage]
            size = float(row["wire_bytes_per_frame"]) * max(0.12, state.complexity_scale)
            if compact:
                # Conservative saving for the envelope only. Do not count
                # the additional variable saving from the UNIT delta table.
                size = max(1.0, size - (native_overhead(stage) - LD_OVERHEAD))
            arrival = start + size / state.goodput + state.one_way
            finish = max(arrival, state.decoder_available) + max(
                estimate.decode_ms, state.observed_decode_ms
            ) / 1000
            if finish > deadline:
                continue
            if best is None or (estimate.utility, ref, -size) > (
                best.utility, best.reference, -best.wire_bytes
            ):
                best = ReferencePrediction(ref, stage, finish, estimate.utility, size)
        return best

    def _tier(self, view: UnitView) -> tuple[int, int]:
        d = view.descriptor
        if self.policy is Policy.STAGE5_ONLY:
            target = 1 if d.is_intra else 5
            return target, target
        if self.policy is Policy.FIXED:
            fixed = min(self.fixed_stage or d.full_stage, d.full_stage)
            return fixed, fixed
        if self.policy in (Policy.QP_ONLY, Policy.FULL_ONLY):
            return d.full_stage, d.full_stage
        if self.policy is Policy.ATOMIC_STAGE and d.unit_id in self.locked_stages:
            locked = self.locked_stages[d.unit_id]
            return locked, locked
        ceiling = d.full_stage
        if not self.vod and not d.is_intra and self.max_useful_stage is not None:
            ceiling = max(d.reference_stage, min(d.full_stage, self.max_useful_stage))
        return d.reference_stage if view.reference_needed else 0, ceiling

    def _cost(self, view: UnitView, stage: int, link: float, gpu: float,
              state: SendState) -> Decision:
        d = view.descriptor
        offset, stop = view.queued_offset, d.end_offset(stage)
        size = data_wire_bytes(stop - offset)
        arrival = (self.oracle_service(size, link) if self.oracle_service is not None
                   else link + size / state.goodput)
        estimate = self.quality.estimate(d, stage, content=self.policy.content)
        decay = view.decoded_stage > 0 and view.decoded_stage == stage
        finish = max(arrival + state.one_way, gpu) + (
            max(estimate.decode_ms, state.observed_decode_ms) / 1000 if not decay else 0
        )
        return Decision(d.unit_id, stage, offset, stop, finish, estimate.utility)

    def _options(self, view: UnitView, state: SendState, link: float, gpu: float) -> tuple[Decision, ...]:
        d = view.descriptor
        floor, ceiling = self._tier(view)
        existing = d.stage_for_bytes(view.queued_offset)
        if existing >= ceiling:
            return ()
        mandatory = (
            self.policy in (Policy.FIXED, Policy.QP_ONLY, Policy.FULL_ONLY, Policy.STAGE5_ONLY)
            or (self.policy is Policy.ATOMIC_STAGE and d.unit_id in self.locked_stages)
        )
        lower = max(existing + 1, floor if (mandatory or self.policy is Policy.ATOMIC_STAGE) else 1)
        choices = tuple(self._cost(view, k, link, gpu, state) for k in range(lower, ceiling + 1))
        if not mandatory and existing >= floor and existing > 0:
            cur_util = self.quality.estimate(d, existing, content=self.policy.content).utility
            choices = tuple(opt for opt in choices if opt.utility > cur_util)
            if not choices:
                return ()
        if self.policy is Policy.NO_DEADLINE or mandatory:
            return choices
        return self._fit_deadline(choices, view.deadline, existing, floor)

    def _fit_deadline(self, choices: tuple[Decision, ...], deadline: float,
                      existing: int, floor: int) -> tuple[Decision, ...]:
        on_time = tuple(opt for opt in choices if opt.finish <= deadline)
        if not on_time:
            return self._late_reference(choices, existing, floor)
        reference_ready = tuple(opt for opt in on_time if opt.stage >= floor)
        return reference_ready or on_time

    def _late_reference(self, choices: tuple[Decision, ...], existing: int,
                        floor: int) -> tuple[Decision, ...]:
        if floor > existing:
            return tuple(opt for opt in choices if opt.stage == floor)
        return choices[:1] if self.vod else ()

    def choose(self, views: tuple[UnitView, ...], state: SendState) -> Decision | None:
        if not views:
            return None
        start = max(state.available, state.now)
        # Unconfirmed bytes already in service are reflected in available; excess may be
        # in the kernel/feedback window, so do not schedule beyond advertised credit.
        if state.offered_credit and state.unconfirmed_bytes >= state.offered_credit:
            return None
        if self.policy is Policy.VOD_WATERFILL:
            return self._waterfill(views, state, start)
        if self.policy in (Policy.MPC, Policy.ORACLE):
            return self._beam(views, state, start)
        return self._greedy(views, state, start)

    def _stage_decode_s(self, d: UnitDescriptor, stage: int, state: SendState) -> float:
        est = self.quality.estimate(d, stage, content=self.policy.content)
        ms = est.decode_ms if est.decode_ms > 0 else state.observed_decode_ms
        if state.observed_decode_ms > 0 and est.decode_ms > 0:
            # Blend offline prior with online measured render time so runtime acceleration
            # or hardware contention updates scheduling feasibility accurately.
            base_est = self.quality.estimate(d, max(1, d.reference_stage), content=self.policy.content)
            ratio = (est.decode_ms / base_est.decode_ms) if base_est.decode_ms > 0 else 1.0
            scaled_obs = state.observed_decode_ms * max(0.75, min(1.5, ratio))
            ms = 0.5 * est.decode_ms + 0.5 * scaled_obs
        return max(0.0, ms) / 1000.0

    def _incremental_gpu_cost_s(
        self,
        v: UnitView,
        cur_stage: int,
        nxt_stage: int,
        state: SendState,
        freeze_lead_s: float,
    ) -> tuple[float, bool]:
        """Unified state-aware GPU cost model separating pre-render replacement from re-render."""
        d = v.descriptor
        if state.now >= v.deadline - freeze_lead_s:
            return float("inf"), False
        already_rendered = (
            v.decoded_stage > d.reference_stage
            or (v.decoded_stage > 0 and state.now >= v.deadline - freeze_lead_s)
        )
        cur_dec = self._stage_decode_s(d, cur_stage, state)
        nxt_dec = self._stage_decode_s(d, nxt_stage, state)
        if already_rendered:
            # Re-rendering an already displayed/rendered unit pays a full target-stage decode.
            return nxt_dec, True
        if cur_stage <= 0:
            return nxt_dec, False
        # Upgrading an unrendered queued prefix replaces its planned render in-place.
        return max(0.0, nxt_dec - cur_dec), False

    def _waterfill(self, views: tuple[UnitView, ...], state: SendState, start: float) -> Decision | None:
        """Two-watermark VOD progressive scheduler with single-session awareness.

        - For multi-session codecs (e.g., SF-AdapTok, ``max_active_decode_sessions != 1``):
          1. Safety watermark: fill mandatory base/reference prefixes until buffered_base_s >= safe_buffer_s.
          2. Enhancement water-filling: upgrade buffered undisplayed units by max marginal utility/byte
             subject to safe arrival + decode slack and base-prefetch reserve.
          3. Buffer fill: continue prefetching base/reference up to buffer_max_s.

        - For single-active-session codecs (e.g., PHT-Tok):
          Once a later unit starts decoding, earlier units' sessions are superseded and cannot accept
          further enhancements. Therefore, enhance the earliest incomplete unit to its bandwidth-safe
          target stage sequentially before advancing, avoiding superseded/wasted bytes.
        """
        fps = 30.0
        guard_s = max(0.05, state.one_way)

        # Single-session sequential progressive mode (e.g., PHT-Tok incremental rANS):
        # Never send enhancements to a unit once a strictly newer unit has already started decoding.
        single_session = any(v.descriptor.codec.backend.startswith("pht_") for v in views)
        if single_session:
            eff_gp = (
                min(state.goodput, state.harmonic_goodput)
                if state.harmonic_goodput > 0 else state.goodput
            )
            highest_queued_uid = max(
                (v.descriptor.unit_id for v in views if v.queued_offset > 0 or v.decoded_stage > 0),
                default=-1,
            )
            for v in views:
                d = v.descriptor
                existing = d.stage_for_bytes(v.queued_offset)
                if existing >= d.full_stage:
                    continue
                if self._needs_base(v):
                    floor = max(1, d.reference_stage if v.reference_needed else 1)
                    return self._cost(v, floor, start, state.now, state)
                # Lock prior units once a later unit has begun queuing to prevent superseded bytes.
                if d.unit_id < highest_queued_uid:
                    continue
                unit_dur = max(1e-4, d.valid_frames / fps)
                best_opt: Decision | None = None
                for stg in range(existing + 1, d.full_stage + 1):
                    opt = self._cost(v, stg, start, state.now, state)
                    slack_s = v.deadline - opt.finish
                    unit_wire = data_wire_bytes(d.end_offset(stg)) + 93
                    unit_rate = unit_wire / unit_dur
                    if slack_s < self.safe_buffer_s:
                        admit = slack_s >= max(0.5, guard_s) and unit_rate <= 0.78 * eff_gp
                    else:
                        high_s = max(self.safe_buffer_s * 2.0, 8.0)
                        alpha = min(
                            1.0, (slack_s - self.safe_buffer_s) / max(1e-3, high_s - self.safe_buffer_s)
                        )
                        admit = unit_rate <= (0.90 + 0.30 * alpha) * eff_gp
                    if admit:
                        best_opt = opt
                if best_opt is not None:
                    return best_opt
            return None

        # Multi-session interleaved water-filling mode (e.g., SF-AdapTok):
        buffered_base_s = 0.0
        for v in views:
            if not self._needs_base(v):
                if v.deadline > state.now:
                    buffered_base_s += v.descriptor.valid_frames / fps
            else:
                break

        # Phase 1: Safety watermark — prioritize earliest base/reference unit to prevent stall.
        if buffered_base_s < self.safe_buffer_s:
            for v in views:
                if self._needs_base(v):
                    d = v.descriptor
                    floor = max(1, d.reference_stage if v.reference_needed else 1)
                    return self._cost(v, floor, start, state.decoder_available, state)

        # Compute earliest un-fetched base deadline so enhancement never starves future base prefetch.
        next_base_deadline = next((v.deadline for v in views if self._needs_base(v)), None)
        base_reserve_s = self.safe_buffer_s * 0.5

        # Phase 2: Dual-resource enhancement water-filling — maximize marginal quality per weighted
        # network + GPU resource cost without triggering redundant re-renders or GPU backlog.
        eff_gp = (
            min(state.goodput, state.harmonic_goodput)
            if state.harmonic_goodput > 0 else state.goodput
        )
        vod_lead_s = self.lazy_render_lead_s if self.vod else 0.25
        freeze_lead_s = vod_lead_s + max(guard_s, 0.08)
        undec_prefix_s: dict[int, float] = {}
        running_dec_s = 0.0
        first_undec_due: float | None = None
        sample_chunk_dur = 4.0 / fps
        for u in views:
            sample_chunk_dur = max(1e-4, u.descriptor.valid_frames / fps)
            if self._needs_base(u):
                continue
            needs_render = u.decoded_stage == 0 or (
                u.decoded_stage <= u.descriptor.reference_stage and state.now < u.deadline - freeze_lead_s
            )
            if needs_render:
                if first_undec_due is None:
                    first_undec_due = u.deadline
                u_stg = max(1, u.descriptor.stage_for_bytes(u.queued_offset))
                running_dec_s += self._stage_decode_s(u.descriptor, u_stg, state)
            undec_prefix_s[u.descriptor.unit_id] = running_dec_s

        # Dual-resource shadow prices (network pressure lambda_n vs GPU utilization pressure lambda_g).
        obs_dec_s = (
            state.observed_decode_ms / 1000.0
            if state.observed_decode_ms > 0
            else (running_dec_s / max(1, len(undec_prefix_s)) if undec_prefix_s else 0.10)
        )
        gpu_rho = obs_dec_s / max(1e-4, sample_chunk_dur)
        lambda_n = 1.0 + max(0.0, self.safe_buffer_s / max(0.5, buffered_base_s) - 1.0)
        lambda_g = (
            0.15
            if gpu_rho <= 0.65
            else 0.15 + 2.5 * ((gpu_rho - 0.65) / 0.35) ** 2
        )

        best_dec: Decision | None = None
        best_key: tuple[float, float, float] = (-1.0, -1.0, 0.0)
        for v in views:
            if self._needs_base(v):
                continue
            d = v.descriptor
            existing = d.stage_for_bytes(v.queued_offset)
            if existing >= d.full_stage:
                continue
            delta_gpu_s, is_rerender = self._incremental_gpu_cost_s(
                v, existing, existing + 1, state, freeze_lead_s,
            )
            if is_rerender or delta_gpu_s == float("inf"):
                continue
            nxt = self._cost(v, existing + 1, start, state.decoder_available, state)
            delta_wire = data_wire_bytes(d.end_offset(existing + 1) - v.queued_offset)
            arrival = start + delta_wire / max(1.0, state.goodput) + state.one_way
            if arrival > v.deadline - freeze_lead_s:
                continue
            if next_base_deadline is not None and arrival > next_base_deadline - base_reserve_s:
                continue
            unit_dur = max(1e-4, d.valid_frames / fps)
            target_rate = (data_wire_bytes(d.end_offset(existing + 1)) + 93) / unit_dur
            rate_cap = (0.85 if buffered_base_s < self.safe_buffer_s * 1.5 else 1.00) * eff_gp
            if target_rate > rate_cap:
                continue
            cur_est = self.quality.estimate(d, existing, content=True)
            gpu_start = max(
                state.now,
                (first_undec_due - vod_lead_s) if first_undec_due is not None else state.now,
            )
            cum_gpu_finish = gpu_start + undec_prefix_s.get(d.unit_id, 0.0) + delta_gpu_s
            if cum_gpu_finish > v.deadline - guard_s:
                continue
            gain = max(0.0, nxt.utility - cur_est.utility)
            net_time_s = delta_wire / max(1.0, eff_gp)
            weighted_cost = max(1e-9, lambda_n * net_time_s + lambda_g * delta_gpu_s)
            key = (gain / weighted_cost, gain, -v.deadline)
            if key > best_key:
                best_key = key
                best_dec = nxt
        if best_dec is not None:
            return best_dec

        # Phase 3: Prefetch next base/reference unit beyond safe_buffer_s up to buffer_max_s.
        for v in views:
            if self._needs_base(v):
                d = v.descriptor
                floor = max(1, d.reference_stage if v.reference_needed else 1)
                return self._cost(v, floor, start, state.decoder_available, state)
        return None

    def choose_vod_gop_qp(
        self,
        rungs,
        state: SendState,
        *,
        buffer_s: float,
        initial: bool,
        last_qp: int | None,
        fixed_qp: int | None = None,
    ) -> int:
        """Select the highest GOP QP whose mandatory prefix preserves playback buffer headroom."""
        available_qps = tuple(sorted(int(r.qp) for r in rungs))
        if fixed_qp is not None:
            if fixed_qp not in available_qps:
                raise ValueError(f"requested QP {fixed_qp} is not in VOD ladder {available_qps}")
            return int(fixed_qp)
        if not self.policy.vod_dynamic_qp:
            return 32 if 32 in available_qps else int(available_qps[len(available_qps) // 2])
        ordered = sorted(
            rungs,
            key=lambda r: r.full_wire_bytes if self.policy is Policy.FULL_ONLY else r.ref_wire_bytes,
        )
        eff_gp = (
            state.goodput
            if (initial or state.harmonic_goodput <= 0)
            else min(state.goodput, state.harmonic_goodput)
        )
        chosen = ordered[0].qp
        for rung in ordered:
            wire_bytes = rung.full_wire_bytes if self.policy is Policy.FULL_ONLY else rung.ref_wire_bytes
            dl_s = wire_bytes / max(1e3, eff_gp) + state.one_way
            rate_bps = wire_bytes / max(1e-4, rung.duration_s)
            if initial:
                feasible = dl_s <= 0.70 * max(0.5, buffer_s) and rate_bps <= 0.75 * eff_gp
            else:
                post_buf = max(0.0, buffer_s - dl_s) + rung.duration_s
                target_buf = min(self.safe_buffer_s * 0.85, max(1.0, buffer_s + 0.25))
                cap = 0.90 if (last_qp is not None and rung.qp > last_qp) else 1.00
                feasible = post_buf >= target_buf and rate_bps <= cap * eff_gp
            if feasible:
                chosen = rung.qp
        return int(chosen)

    def _needs_base(self, view: UnitView) -> bool:
        d = view.descriptor
        floor = max(1, d.reference_stage if view.reference_needed else 1)
        return d.stage_for_bytes(view.queued_offset) < floor

    def _pick_option(self, view: UnitView, options: tuple[Decision, ...]) -> Decision:
        if self.policy is Policy.CONTENT:
            prior = self.quality.estimate(view.descriptor, view.decoded_stage, content=True)
            return max(options, key=lambda a: ((a.utility - prior.utility) / (a.stop - a.offset),
                                               a.utility, -a.stop))
        return max(options, key=lambda a: (a.utility, -a.stop))

    def _greedy(self, views: tuple[UnitView, ...], state: SendState, start: float) -> Decision | None:
        ordered = (
            tuple(v for v in views if self._needs_base(v))
            + tuple(v for v in views if not self._needs_base(v))
            if self.policy.stage_stepping else views
        )
        # For non-incremental multi-session progressive codecs (e.g. SF-AdapTok in Live mode),
        # avoid sending enhancements for units that are already rendered/too close to deadline
        # so we don't trigger redundant full re-renders on a busy GPU.
        multi_prog = any(
            v.descriptor.codec.backend == "sf_adaptok" for v in views
        )
        for view in ordered:
            if multi_prog and not self.vod and not self._needs_base(view):
                d = view.descriptor
                est_dec_s = self._stage_decode_s(d, max(1, d.stage_for_bytes(view.queued_offset)), state)
                if view.decoded_stage > d.reference_stage or state.now >= view.deadline - max(0.18, 1.35 * est_dec_s + 0.04):
                    continue
            options = self._options(view, state, start, state.decoder_available)
            if not options:
                continue
            chosen = self._pick_option(view, options)
            if self.policy is Policy.ATOMIC_STAGE:
                self.locked_stages.setdefault(view.descriptor.unit_id, chosen.stage)
            return chosen
        return None

    def _beam(self, views: tuple[UnitView, ...], state: SendState, start: float) -> Decision | None:
        first_sendable = next((i for i, view in enumerate(views)
                               if self._options(view, state, start, state.decoder_available)), None)
        if first_sendable is None:
            return None
        first_pts = views[first_sendable].descriptor.pts_us[0]
        selected = tuple(v for v in views[first_sendable:]
                         if (v.descriptor.pts_us[0] - first_pts) / 1e6 <= self.horizon)
        # Scores accumulate per effective frame. Keep exact first decisions, link service
        # and decoder occupancy for each surviving plan.
        beam: list[tuple[float, float, float, Decision | None]] = [
            (0.0, start, state.decoder_available, None)
        ]
        for view in selected:
            expanded = self._extend(beam, view, state)
            beam = sorted(expanded, key=lambda x: (-x[0], x[1], x[2]))[:12]
        return beam[0][3]

    def _extend(self, beam, view, state):
        expanded = []
        d = view.descriptor
        existing = d.stage_for_bytes(view.queued_offset)
        floor, _ = self._tier(view)
        can_skip = (not self.vod) and existing >= max(1, floor)
        cur_util = (
            self.quality.estimate(d, existing, content=self.policy.content).utility
            if can_skip else 0.0
        )
        for score, link, gpu, first in beam:
            options = self._options(view, state, link, gpu)
            if can_skip:
                expanded.append((score + cur_util * d.valid_frames, link, gpu, first))
            elif not options:
                expanded.append((score, link, gpu, first))
            for opt in options:
                size = data_wire_bytes(opt.stop - opt.offset)
                end = self.oracle_service(size, link) if self.oracle_service else link + size / state.goodput
                quality = opt.utility if opt.finish <= view.deadline else -1.0
                expanded.append((score + quality * d.valid_frames, end, opt.finish, first or opt))
        return expanded
