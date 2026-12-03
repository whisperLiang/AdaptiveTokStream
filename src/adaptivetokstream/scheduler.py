"""Causal dual-stage decisions over real byte ranges and measured decode costs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

from .backends.contracts import CodecCapabilities, UnitDescriptor
from .estimator import QualityEstimator, StagePriorEstimator
from .protocol import data_wire_bytes


class Policy(str, Enum):
    FIXED = "fixed"
    QP_ONLY = "qp_only"
    PREFIX_ONLY = "prefix_only"
    JOINT = "joint"
    CONTENT = "content"
    MPC = "deadline_mpc"
    ORACLE = "oracle"

    @property
    def dynamic_qp(self) -> bool:
        return self in (self.QP_ONLY, self.JOINT, self.CONTENT, self.MPC)

    @property
    def content(self) -> bool:
        return self in (self.CONTENT, self.MPC, self.ORACLE)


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


@dataclass(frozen=True, slots=True)
class Decision:
    unit_id: int
    stage: int
    offset: int
    stop: int
    finish: float
    utility: float


class AdaptiveScheduler:
    def __init__(self, policy: Policy, quality: QualityEstimator, prior: StagePriorEstimator,
                 *, fixed_stage: int | None = None, horizon_ms: int = 500, vod: bool = True,
                 oracle_service: Callable[[int, float], float] | None = None):
        if (policy is Policy.ORACLE) != (oracle_service is not None):
            raise ValueError("only the restricted oracle receives a future service function")
        self.policy = policy
        self.quality = quality
        self.prior = prior
        self.fixed_stage = fixed_stage
        self.horizon = horizon_ms / 1000
        self.vod = vod
        self.oracle_service = oracle_service

    def choose_qp(self, caps: CodecCapabilities, fixed: int | None, *, intra: bool, count: int,
                  state: SendState, deadline: float, duration: float) -> int | None:
        if not caps.supports_qp:
            caps.check_qp(fixed)
            return None
        if self.vod or not self.policy.dynamic_qp:
            return caps.default_qp if fixed is None else fixed
        unit_intra = intra or not caps.stateful_reference
        slack = deadline - max(state.available, state.now) - state.one_way
        budget = max(0.0, min(duration, slack) * state.goodput - state.unconfirmed_bytes)
        return self.prior.choose_qp(intra=unit_intra, count=count, budget_bytes=budget,
                                    candidates=caps.qp_candidates,
                                    reference_stage=caps.reference_stage,
                                    full=self.policy is Policy.QP_ONLY)

    def _tier(self, view: UnitView) -> tuple[int, int]:
        d = view.descriptor
        if self.policy is Policy.FIXED:
            fixed = min(self.fixed_stage or d.full_stage, d.full_stage)
            return fixed, fixed
        if self.policy is Policy.QP_ONLY:
            return d.full_stage, d.full_stage
        return d.reference_stage if view.reference_needed else 0, d.full_stage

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
        mandatory = self.policy in (Policy.FIXED, Policy.QP_ONLY)
        lower = max(existing + 1, floor if mandatory else 1)
        choices = tuple(self._cost(view, k, link, gpu, state) for k in range(lower, ceiling + 1))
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
        if self.policy in (Policy.MPC, Policy.ORACLE):
            return self._beam(views, state, start)
        return self._greedy(views, state, start)

    def _greedy(self, views: tuple[UnitView, ...], state: SendState, start: float) -> Decision | None:
        for view in views:
            options = self._options(view, state, start, state.decoder_available)
            if not options:
                continue
            if self.policy is Policy.CONTENT:
                prior = self.quality.estimate(view.descriptor, view.decoded_stage, content=True)
                return max(options, key=lambda a: ((a.utility - prior.utility) / (a.stop - a.offset),
                                                   a.utility, -a.stop))
            return max(options, key=lambda a: (a.utility, -a.stop))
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
        for score, link, gpu, first in beam:
            options = self._options(view, state, link, gpu)
            if not options:
                expanded.append((score, link, gpu, first))
            for opt in options:
                size = data_wire_bytes(opt.stop - opt.offset)
                end = self.oracle_service(size, link) if self.oracle_service else link + size / state.goodput
                quality = opt.utility if opt.finish <= view.deadline else -1.0
                expanded.append((score + quality * view.descriptor.valid_frames, end, opt.finish, first or opt))
        return expanded
