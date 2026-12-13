"""Admission, credit, independent refresh and the PHT reference-only control."""

from fractions import Fraction

import pytest

from adaptivetokstream.backends.contracts import (
    CodecCapabilities,
    CodecIdentity,
    EncodedUnit,
    PrefixPoint,
    ReferenceDependency,
    UnitDescriptor,
)
from adaptivetokstream.backends.registry import BackendConfig
from adaptivetokstream.buffer import ProgressiveReceiver
from adaptivetokstream.config import Config, NetworkConfig, StreamingConfig
from adaptivetokstream.estimator import StagePriorEstimator
from adaptivetokstream.media import FrameAssembler
from adaptivetokstream.playback import Playback
from adaptivetokstream.protocol import (
    ACK,
    DATA,
    RECOVER,
    STATUS,
    UNIT,
    Hello,
    ProgressivePacket,
    Status,
    read_status,
    write_recover,
    write_status,
)
from adaptivetokstream.scheduler import AdaptiveScheduler, Policy, SendState, UnitView
from adaptivetokstream.streaming import FeedbackState, StreamSender

CODEC = CodecIdentity("fixture", "ld", "a" * 40, ("b" * 64,), "p0")
CAPS = CodecCapabilities(1, 8, 5, (16, 32), True, max_active_decode_sessions=1)


def sender(video, *, units=2, policy=Policy.MPC, caps=CAPS, max_bytes=1 << 20):
    hello = Hello(1, CODEC, caps, 16, 12, Fraction(30), video.pts_us, "live", 100)
    rows = [
        {
            "qp": qp,
            "intra": intra,
            "stage": stage,
            "wire_bytes_per_frame": size,
            "vmaf": qp,
            "decode_ms": 10,
        }
        for qp, size in [(16, 2000), (32, 5000)]
        for intra, stage in [(True, 1), (False, 5), (False, 8)]
    ]
    prior = StagePriorEstimator(rows)
    cfg = Config(
        network=NetworkConfig(rtt_ms=10),
        streaming=StreamingConfig(
            mode="live",
            policy=policy.value,
            delay_ms=100,
            max_units=units,
            max_bytes=max_bytes,
        ),
    )
    return StreamSender(hello, cfg, AdaptiveScheduler(policy, prior, prior, vod=False))


def unit(video, index, *, intra, version=0):
    points = tuple(PrefixPoint(i, i * 2) for i in range(1, 2 if intra else 9))
    dep = None if intra else ReferenceDependency(index - 1, version)
    d = UnitDescriptor(
        index,
        (index,),
        (video.pts_us[index],),
        16,
        12,
        CODEC,
        points,
        16,
        version,
        1 if intra else 5,
        intra,
        dep,
    )
    return EncodedUnit(d, b"x" * d.full_size)


def send(tx, now):
    wire = tx.message(now, now)
    assert wire is not None
    tx.sent(wire)
    return wire


def test_auto_window_covers_rtt_and_respects_explicit_vod_and_chunk_limits():
    live = StreamingConfig(mode="live", delay_ms=400)
    assert live.effective_max_units(30, 1, 35) == 19
    assert live.effective_max_units(30, 1, 200) == 23
    assert live.effective_max_units(30, 8, 200) == 8
    assert live.effective_max_units(1000, 1, 1000) == 1024
    assert StreamingConfig(mode="live", max_units=8).effective_max_units(30, 1, 200) == 8
    assert StreamingConfig().effective_max_units(60, 1, 200) == 8
    assert StreamingConfig(buffer_max_s=30).effective_max_units(30, 1) == 900


@pytest.mark.parametrize(
    "capacity,max_bytes,jump", [(5, 4000, False), (16, 3, False), (16, 4000, True)]
)
def test_urgent_credit_preserves_rate_window(prepared, fake_backend, capacity, max_bytes, jump):
    tx = sender(prepared)
    rx = ProgressiveReceiver(fake_backend().create_decoder(), CODEC, CAPS, max_bytes, capacity)
    play = Playback(tx.hello, rx)
    feedback = FeedbackState(0.2, measured_link=False, immediate_retire=True)
    feedback.observe(1500)
    play.begin_unit(unit(prepared, 0, intra=True).descriptor)
    if jump:
        play.begin_unit(unit(prepared, 8, intra=True, version=1).descriptor)
    assert not feedback.messages(play, 0.04)
    rx.states[0].decoded_stage = 1
    rx.states[0].reference_committed = True
    play.advance(0.1)
    ack, wire = feedback.messages(play, 0.1)
    assert ack[4:5] == ACK
    assert wire[4:5] == STATUS
    assert read_status(wire[5:]) == Status(2 if jump else 0, 0, 0.0, 1, 0, 0)
    assert not play.urgent_credit and not feedback.messages(play, 0.15)
    feedback.observe(500)
    (periodic,) = feedback.messages(play, 0.2)
    assert read_status(periodic[5:]).goodput_bytes_per_second == 10_000


def test_unpressured_retirements_are_batched_without_suppressing_reference_ack(
    prepared, fake_backend
):
    tx = sender(prepared)
    rx = ProgressiveReceiver(fake_backend().create_decoder(), CODEC, CAPS)
    play = Playback(tx.hello, rx)
    feedback = FeedbackState(0.2, measured_link=False, immediate_retire=True)
    for i in range(2):
        play.begin_unit(unit(prepared, i, intra=not i).descriptor)
        rx.states[i].decoded_stage = 1 if not i else 5
        rx.states[i].reference_committed = True
        play.advance(0.10 + 0.035 * i)
        play.urgent_ack = True
        (ack,) = feedback.messages(play, 0.10 + 0.035 * i)
        assert ack[4:5] == ACK
    assert feedback.pending(play)
    (wire,) = feedback.messages(play, 0.2)
    assert read_status(wire[5:]).retired_through == 1


@pytest.mark.parametrize("queue,age,reason", [(4000, 0.01, "drain"), (0, 0.25, "ack")])
def test_stale_chain_waits_for_progress_even_with_free_slots(prepared, queue, age, reason):
    tx = sender(prepared, units=8)
    assembly = FrameAssembler(prepared, CAPS, 129)
    assembly.take(1)
    tx.offer(unit(prepared, 0, intra=True))
    send(tx, 0)
    assert send(tx, 0)[4:5] == UNIT
    ti = {"bytes_acked": 10, "delivery_rate_mbps": 1, "unacked": 1, "notsent_bytes": queue}
    tx.observe_kernel_telemetry(ti, 0.6 - age)
    assert tx.may_offer
    assert tx.take_live(assembly, 19, 0.6, 0.6 + queue / 10000) is None
    assert tx.message(0.6, 0.6) is None
    assert tx.events[-1]["reason"] == reason + "_before_refresh"
    assert assembly.next_frame == 1 and not tx.pending[0].abandoned
    tx.observe_kernel_telemetry({**ti, "bytes_acked": 11, "notsent_bytes": 0}, 0.61)
    batch, intra = tx.take_live(assembly, 19, 0.61, 0.61)
    assert intra and batch.frame_ids == (18,) and tx.pending[0].abandoned


@pytest.mark.parametrize("rate,queue,age", [(0.1, 5000, 0.01), (1, 0, 0.3)])
def test_unviable_refresh_or_idle_connection_does_not_wait_forever(prepared, rate, queue, age):
    tx = sender(prepared, units=8)
    assembly = FrameAssembler(prepared, CAPS, 129)
    assembly.take(1)
    tx.observe_kernel_telemetry(
        {"bytes_acked": 1, "delivery_rate_mbps": rate, "notsent_bytes": queue}, 0.6 - age
    )
    batch, intra = tx.take_live(assembly, 19, 0.6, 0.6)
    assert not intra and batch.frame_ids == (1,)


def test_refresh_ack_progress_uses_measured_rtt(prepared):
    tx = sender(prepared, units=8)
    assembly = FrameAssembler(prepared, CAPS, 129)
    assembly.take(1)
    tx.observe_kernel_telemetry({"bytes_acked": 42, "delivery_rate_mbps": 3, "rtt_ms": 140}, 0.48)
    batch, intra = tx.take_live(assembly, 19, 0.6, 0.6)
    assert intra and batch.frame_ids == (18,)


def test_catch_up_while_window_blocked_with_stale_status(prepared):
    tx = sender(prepared)
    assembly = FrameAssembler(prepared, CAPS, 129)
    assembly.take(1)
    tx.offer(unit(prepared, 0, intra=True))
    send(tx, 0)
    assert send(tx, 0)[4:5] == UNIT
    assert not tx.may_offer
    tx.observe_kernel_telemetry({"bytes_acked": 1024, "delivery_rate_mbps": 1}, 0.59)
    batch, intra = tx.take_live(assembly, 19, 0.60, 0.60)
    assert intra and batch.frame_ids == (18,) and tx.playback_frame == 0
    assert tx.pending[0].abandoned and tx.pending[0].announced
    assert tx.choose_encoding_plan(18, 1, intra=True, now=0.60, available=0.60) == (16, 1)
    tx.offer(unit(prepared, 18, intra=True, version=1), now=0.62)
    assert send(tx, 0.62)[4:5] == UNIT
    wire = send(tx, 0.62)
    assert wire[4:5] == DATA and ProgressivePacket.deserialize(wire[5:]).unit_id == 18
    msg = write_recover(0)
    assert tx.feedback(RECOVER, msg[5:], len(msg), 0.63) is None
    assert not tx.suspended_until_intra
    credit = write_status(Status(2, 0, 0, 10, 0, 0))
    tx.feedback(STATUS, credit[5:], len(credit), 0.64)
    assert list(tx.pending) == [18]


@pytest.mark.parametrize(
    "rate,when,queue,capacity",
    [
        (0.1, 0.59, 0, 4000),
        (1, 0.30, 0, 4000),
        (1, 0.59, 5000, 4000),
        (1, 0.59, 0, 2000),
    ],
)
def test_recovery_requires_time_progress_and_both_credits(prepared, rate, when, queue, capacity):
    tx = sender(prepared, max_bytes=capacity)
    assembly = FrameAssembler(prepared, CAPS, 129)
    assembly.take(1)
    tx.offer(unit(prepared, 0, intra=True))
    send(tx, 0)
    send(tx, 0)
    tx.observe_kernel_telemetry(
        {"bytes_acked": 100, "delivery_rate_mbps": rate, "notsent_bytes": queue}, when
    )
    assert tx.take_live(assembly, 19, 0.6, 0.6) is None
    assert assembly.next_frame == 1 and not tx.pending[0].abandoned


def test_refresh_discards_only_unpublished_descriptors_and_uses_captured_frames(prepared):
    caps = CodecCapabilities(8, 8, 5, (16, 32), True, max_active_decode_sessions=1)
    tx = sender(prepared, caps=caps)
    assembly = FrameAssembler(prepared, caps, 129)
    assembly.take(1)
    tx.offer(unit(prepared, 0, intra=True))
    tx.observe_kernel_telemetry({"bytes_acked": 1024, "delivery_rate_mbps": 2}, 0.49)
    batch, intra = tx.take_live(assembly, 16, 0.50, 0.50)
    assert intra and batch.frame_ids == (15,) and not tx.pending
    assert assembly.plan() == (16, 19, False)


def test_stage5_control_keeps_dynamic_qp_and_never_sends_a_tail(prepared, fake_backend):
    stream = StreamingConfig(mode="live", policy="stage5_only")
    Config(codec=BackendConfig("pht_ld", layers=8), streaming=stream).validate()
    with pytest.raises(ValueError, match="stage5_only"):
        Config(codec=BackendConfig("native_ld"), streaming=stream).validate()
    tx = sender(prepared, policy=Policy.STAGE5_ONLY)
    assert tx.scheduler.policy.dynamic_qp and not tx.scheduler.policy.stage_stepping
    assert tx.choose_encoding_plan(1, 1, intra=False, now=0, available=0) == (32, 5)
    tx.goodput.estimate = 30_000
    assert tx.choose_encoding_plan(1, 1, intra=False, now=0, available=0) == (16, 5)
    p = unit(prepared, 1, intra=False).descriptor
    state = SendState(0.1, 0.1, 0.1, 1e6, 0)
    for offset in (0, 4):
        view = UnitView(p, offset, 0, 0, 0.01, True)
        decision = tx.scheduler.choose((view,), state)
        assert decision.stage == 5 and decision.stop == p.end_offset(5)
    done = UnitView(p, p.end_offset(5), 0, 0, 1.0, False)
    assert tx.scheduler.choose((done,), state) is None
    rx = ProgressiveReceiver(fake_backend().create_decoder(), CODEC, CAPS)
    play = Playback(tx.hello, rx, atomic_policy="stage5_only")
    play.begin_unit(unit(prepared, 0, intra=True).descriptor)
    play.begin_unit(p)
    assert play._min_decodable_stage(rx.states[0]) == 1
    assert play._min_decodable_stage(rx.states[1]) == 5


def test_per_decision_budget_and_idle_tcp_sample_are_auditable(prepared):
    tx = sender(prepared, units=8, policy=Policy.STAGE5_ONLY)
    sample = {"snd_cwnd": 10, "rto_ms": 200, "notsent_bytes": 0, "bytes_acked": 100}
    tx.observe_kernel_telemetry(sample, 0.0)
    tx.observe_kernel_telemetry(sample, 0.005)
    tx.observe_kernel_telemetry(sample, 0.04)
    tx.choose_encoding_plan(1, 1, intra=False, now=0.04, available=0.045)
    assert [e["kind"] for e in tx.events] == ["TCP_INFO", "TCP_INFO", "ENCODING_PLAN"]
    record = tx.events[-1]
    assert record["tcp"]["rto_ms"] == 200 and record["reference_stage"] == 5
    assert record["sustained_budget_bytes"] == 12500
    assert record["budget_bytes"] == max(
        0, record["effective_bytes_s"] * record["allocation_s"] - record["unconfirmed_bytes"]
    )
