from dataclasses import replace

import pytest

from adaptivetokstream.backends.contracts import CodecCapabilities, QualityEstimate
from adaptivetokstream.estimator import StagePriorEstimator
from adaptivetokstream.protocol import data_wire_bytes
from adaptivetokstream.scheduler import AdaptiveScheduler, Policy, SendState, UnitView


def profile(prepared, fake_backend):
    codec = fake_backend()
    d = codec.create_encoder().encode(prepared.batch(0, 1)).descriptor
    return UnitView(d, 0, 0, 0, 1.0, False)


@pytest.mark.parametrize("name", ["prefix_only", "joint", "deadline_mpc"])
def test_schedulers_use_real_delta_wire_size(prepared, fake_backend, name):
    prior = StagePriorEstimator()
    policy = AdaptiveScheduler(Policy(name), prior, prior)
    view = replace(profile(prepared, fake_backend), queued_offset=2, acked_offset=2)
    state = SendState(0, 0, 0, 50, 0)
    a = policy.choose((view,), state)
    assert a.stage == 3 and a.offset == 2 and a.stop == 6
    assert a.finish == pytest.approx(data_wire_bytes(4) / 50)
    assert policy.choose((view,), replace(state, available=0.95)) is not None
    assert AdaptiveScheduler(Policy.JOINT, prior, prior, vod=False).choose(
        (view,), replace(state, available=0.95)) is None


def test_measured_non_monotonic_content_quality_can_favor_a_lower_stage(prepared, fake_backend):
    class Quality:
        def estimate(self, unit, stage, *, content=False):
            return QualityEstimate([0, 1, 6, 2][stage], 0)

    prior = StagePriorEstimator()
    plan = AdaptiveScheduler(Policy.JOINT, Quality(), prior)
    decision = plan.choose((profile(prepared, fake_backend),), SendState(0, 0, 0, 200, 0))
    assert decision.stage == 2


def test_qp_uses_calibration_measurements_instead_of_native_qp_order():
    caps = CodecCapabilities(1, 2, 1, (16, 32))
    prior = StagePriorEstimator([
        {"qp": 16, "intra": False, "stage": 1, "wire_bytes_per_frame": 80, "quality": 31, "decode_ms": 2},
        {"qp": 32, "intra": False, "stage": 1, "wire_bytes_per_frame": 100, "quality": 28, "decode_ms": 2},
    ])
    s = AdaptiveScheduler(Policy.JOINT, prior, prior, vod=False)
    state = SendState(0, 0, 0, 10_000, 0)
    assert s.choose_qp(caps, None, intra=False, count=1, state=state, deadline=0.04, duration=.033) == 16
    with pytest.raises(ValueError, match="Calibration"):
        AdaptiveScheduler(Policy.JOINT, prior, StagePriorEstimator(), vod=False).choose_qp(
            caps, None, intra=False, count=1, state=state, deadline=0.04, duration=.033
        )
    assert s.choose_qp(CodecCapabilities(16, 7), None, intra=False, count=16, state=state,
                       deadline=1, duration=.5) is None

    budget_caps = CodecCapabilities(16, 1, 0, (1, 2, 3))
    budget_prior = StagePriorEstimator([
        {"qp": 1, "intra": True, "stage": 1, "wire_bytes_per_frame": 200, "quality": 22, "decode_ms": 5},
        {"qp": 2, "intra": True, "stage": 1, "wire_bytes_per_frame": 500, "quality": 26, "decode_ms": 5},
        {"qp": 3, "intra": True, "stage": 1, "wire_bytes_per_frame": 1500, "quality": 30, "decode_ms": 5},
    ])
    budget_sched = AdaptiveScheduler(Policy.QP_ONLY, budget_prior, budget_prior, vod=False)
    assert budget_sched.choose_qp(
        budget_caps, None, intra=False, count=16, state=SendState(0, 0, 0, 20_000, 0),
        deadline=0.5, duration=0.5,
    ) == 2


def test_future_network_service_is_only_exposed_to_restricted_oracle(prepared, fake_backend):
    def future(n, t):
        return t + n / 500

    prior = StagePriorEstimator()
    with pytest.raises(ValueError, match="oracle"):
        AdaptiveScheduler(Policy.MPC, prior, prior, oracle_service=future)
    oracle = AdaptiveScheduler(Policy.ORACLE, prior, prior, oracle_service=future)
    result = oracle.choose((profile(prepared, fake_backend),), SendState(0, 0, 0, 1, 0))
    assert result.stage == 3 and result.finish < 1


def test_prefix_only_deadline_can_display_before_reference_is_delivered(prepared, fake_backend):
    from adaptivetokstream.backends.contracts import PrefixPoint, ReferenceDependency

    prior = StagePriorEstimator()
    base = profile(prepared, fake_backend)
    d = replace(base.descriptor, unit_id=1, is_intra=False, reference_version=0,
                dependency=ReferenceDependency(0, 0), reference_stage=2,
                prefixes=(PrefixPoint(1, 1000), PrefixPoint(2, 6000), PrefixPoint(3, 10000)))
    view = UnitView(d, 0, 0, 0, 0.15, True)
    s = AdaptiveScheduler(Policy.JOINT, prior, prior, vod=False)
    current = SendState(0, 0, 0, 10_000, 0)
    first = s.choose((view,), current)
    assert first.stage == 1 and first.stop == 1000
    ref = s.choose((replace(view, queued_offset=1000),), replace(current, now=0.11))
    assert ref.stage == 2 and ref.offset == 1000 and ref.finish > view.deadline


def test_atomic_stage_full_only_and_no_deadline_ablation_policies(prepared, fake_backend):
    from adaptivetokstream.backends.contracts import PrefixPoint

    prior = StagePriorEstimator()
    base = profile(prepared, fake_backend)
    d = replace(base.descriptor, prefixes=(PrefixPoint(1, 1000), PrefixPoint(2, 4000), PrefixPoint(3, 9000)))
    view = UnitView(d, 0, 0, 0, 0.5, False)

    # C2 (full_only): always commits to full_stage regardless of deadline
    full = AdaptiveScheduler(Policy.FULL_ONLY, prior, prior, vod=False)
    assert full.choose((view,), SendState(0, 0, 0, 5000, 0)).stage == 3

    # C3 (atomic_stage): selects best feasible stage (Stage 2 fits 0.5s at 10KB/s -> 0.4s) and locks it
    atomic = AdaptiveScheduler(Policy.ATOMIC_STAGE, prior, prior, vod=False)
    pick1 = atomic.choose((view,), SendState(0, 0, 0, 10_000, 0))
    assert pick1.stage == 2 and atomic.locked_stages[d.unit_id] == 2
    # Even if bandwidth surges later, atomic_stage cannot upgrade beyond locked Stage 2
    assert atomic.choose((replace(view, queued_offset=4000),), SendState(0, 0, 0, 1_000_000, 0)) is None
    # Even if bandwidth drops mid-unit after 1000B, atomic_stage remains locked to Stage 2
    pick2 = atomic.choose((replace(view, queued_offset=1000),), SendState(0, 0, 0, 500, 0))
    assert pick2.stage == 2 and pick2.stop == 4000

    # C6 (no_deadline): ignores deadline and picks max utility Stage 3 even when it misses 0.5s
    no_dl = AdaptiveScheduler(Policy.NO_DEADLINE, prior, prior, vod=False)
    assert no_dl.choose((view,), SendState(0, 0, 0, 5000, 0)).stage == 3


def test_progressive_scheduler_skips_non_positive_utility_upgrades(prepared, fake_backend):
    class Quality:
        def estimate(self, unit, stage, *, content=False):
            return QualityEstimate([0.0, 10.0, 28.0, 27.0][stage], 0.0)

    prior = StagePriorEstimator()
    base = profile(prepared, fake_backend)
    view_at_s2 = replace(base, queued_offset=base.descriptor.end_offset(2), acked_offset=base.descriptor.end_offset(2))
    state = SendState(0, 0, 0, 10_000, 0)
    for pol in (Policy.JOINT, Policy.MPC, Policy.NO_DEADLINE):
        sched = AdaptiveScheduler(pol, Quality(), prior, vod=False)
        first = sched.choose((base,), state)
        assert first is not None and first.stage == 2
        assert sched.choose((view_at_s2,), state) is None


def test_live_beam_noop_preserves_next_unit_deadline(prepared, fake_backend):
    from adaptivetokstream.backends.contracts import PrefixPoint

    class Quality:
        def estimate(self, unit, stage, *, content=False):
            return QualityEstimate([0.0, 20.0, 20.5][stage], 0.0)

    prior = StagePriorEstimator()
    base = profile(prepared, fake_backend)
    d0 = replace(base.descriptor, unit_id=0, prefixes=(PrefixPoint(1, 2000), PrefixPoint(2, 8000)))
    d1 = replace(base.descriptor, unit_id=1, frame_ids=(1,), pts_us=(33_333,),
                 prefixes=(PrefixPoint(1, 2000), PrefixPoint(2, 8000)))
    # u0 already queued stage 1 (2000B); upgrading u0 -> stage 2 costs +6000B.
    # At 40_000 B/s: upgrading u0 takes ~0.15s, pushing u1 (2000B -> 0.05s) past deadline 0.12s.
    u0 = UnitView(d0, 2000, 2000, 1, 0.40, False)
    u1 = UnitView(d1, 0, 0, 0, 0.12, False)
    sched = AdaptiveScheduler(Policy.MPC, Quality(), prior, vod=False)

    pick_tight = sched.choose((u0, u1), SendState(0, 0, 0, 40_000, 0))
    assert pick_tight is not None and pick_tight.unit_id == 1 and pick_tight.stage == 1

    # When bandwidth is ample (200_000 B/s), upgrading u0 (0.03s) still allows u1 to fit -> upgrades u0.
    pick_ample = sched.choose((u0, u1), SendState(0, 0, 0, 200_000, 0))
    assert pick_ample is not None and pick_ample.unit_id == 0 and pick_ample.stage == 2
