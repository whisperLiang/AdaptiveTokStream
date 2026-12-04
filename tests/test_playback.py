from fractions import Fraction

import pytest

from adaptivetokstream.backends.contracts import CodecCapabilities, PrefixPoint, make_unit
from adaptivetokstream.buffer import ProgressiveReceiver
from adaptivetokstream.playback import Playback
from adaptivetokstream.protocol import Hello, ProgressivePacket


def setup(backend, prepared, mode, sink=None):
    hello = Hello(9, backend.identity, backend.capabilities, 16, 12, Fraction(30),
                  prepared.pts_us[:3], mode, 100)
    rx = ProgressiveReceiver(backend.create_decoder(), backend.identity, backend.capabilities)
    play = Playback(hello, rx, sink)
    return play, backend.create_encoder()


def decode(play, now):
    job = play.decode_ready(now)
    assert job is not None
    result = job.run(play.receiver.decoder)
    play.decoded(job, result, now + 0.01)


def test_late_enhancement_cannot_revise_a_displayed_frame(prepared, fake_backend):
    backend = fake_backend(2)
    play, encoder = setup(backend, prepared, "live")
    unit = encoder.encode(prepared.batch(0, 2))
    play.begin_unit(unit.descriptor)
    play.receive(ProgressivePacket(9, 0, 0, unit.prefix(1)), 0.05)
    decode(play, 0.06)
    play.advance(0.10)
    play.receive(ProgressivePacket(9, 0, 2, unit.delta(1, 3)), 0.101)
    decode(play, 0.105)
    play.advance(0.134)
    assert [row.stage for row in play.rows] == [1, 3]
    play.receive(ProgressivePacket(9, 0, 2, unit.delta(1, 3)), 0.14)
    assert play.late_bytes == 4
    play.advance(0.167)
    assert play.rows[-1].displayed_from == 1 and play.rows[-1].stage == 0


def test_first_missing_frame_is_explicit_and_late_decode_satisfies_only_later_deadlines(prepared, fake_backend):
    displayed = []
    play, encoder = setup(fake_backend(2), prepared, "live", lambda rgb, pts: displayed.append((rgb, pts)))
    unit = encoder.encode(prepared.batch(0, 2))
    play.begin_unit(unit.descriptor)
    play.receive(ProgressivePacket(9, 0, 0, unit.prefix(1)), 0.08)
    job = play.decode_ready(0.095)
    play.advance(0.1)
    assert play.rows[0].displayed_from is None
    play.decoded(job, job.run(play.receiver.decoder), 0.12)
    play.advance(0.134)
    assert play.rows[1].stage == 1
    assert play.report()["frame_drops"] == 1
    assert [pts for _, pts in displayed] == list(prepared.pts_us[:2])
    assert not displayed[0][0].any() and displayed[1][0].any()


def test_vod_stall_preserves_nominal_deadline_and_shifts_playback(prepared, fake_backend):
    play, encoder = setup(fake_backend(2), prepared, "vod")
    unit = encoder.encode(prepared.batch(0, 2))
    play.begin_unit(unit.descriptor)
    play.advance(0.1)
    assert play.stall == 0.1 and not play.rows
    play.receive(ProgressivePacket(9, 0, 0, unit.prefix(1)), 0.115)
    decode(play, 0.125)
    play.advance(0.135)
    assert abs(play.stall_seconds - 0.035) < 1e-6
    assert play.rows[0].nominal == 0.1
    assert play.rows[0].missed and play.rows[0].stage == 1
    play.advance(0.16)
    assert len(play.rows) == 1


def test_decode_callback_after_deadline_cannot_backfill_an_already_due_frame(prepared, fake_backend):
    play, encoder = setup(fake_backend(2), prepared, "live")
    unit = encoder.encode(prepared.batch(0, 2))
    play.begin_unit(unit.descriptor)
    play.receive(ProgressivePacket(9, 0, 0, unit.prefix(1)), 0.08)
    job = play.decode_ready(0.095)
    play.decoded(job, job.run(play.receiver.decoder), 0.12)
    play.advance(0.135)
    assert [r.stage for r in play.rows] == [0, 1]
    assert play.rows[0].displayed_from is None


def test_unreceived_reference_expires_after_the_last_live_deadline(prepared, fake_backend):
    backend = fake_backend(1)
    capabilities = CodecCapabilities(1, 3, 1, (32,))
    hello = Hello(9, backend.identity, capabilities, prepared.width, prepared.height,
                  prepared.fps, prepared.pts_us[:1], "live", 100)
    receiver = ProgressiveReceiver(backend.create_decoder(), backend.identity, capabilities)
    play = Playback(hello, receiver)
    unit = make_unit(prepared.batch(0, 1), backend.identity, b"data", (PrefixPoint(1, 4),),
                     qp=32, reference_stage=1, reference_version=0)
    play.begin_unit(unit.descriptor)
    play.advance(0.1)
    assert play.done and receiver.reserved == 4
    assert play.next_wakeup() == pytest.approx(2.1)
    play.advance(play.next_wakeup())
    assert receiver.reserved == 0
    assert play.next_wakeup() == float("inf")
    assert play.rows[0].missed


def test_playback_lazy_render_policy() -> None:
    from adaptivetokstream.backends.contracts import (
        CodecIdentity,
        ReferenceDependency,
        UnitDescriptor,
    )

    class _DummyDecoder:
        def decode_fragment(self, *_a, **_kw):  # pragma: no cover
            raise AssertionError("not called")

        def retire(self, _uid: int) -> None:
            pass

        def reset(self) -> None:
            pass

        def close(self) -> None:
            pass

    ident = CodecIdentity("pht_ld", "a3-drec", "0" * 40, ("0" * 64,), "cfg")
    caps = CodecCapabilities(1, 8, 5, (32,), incremental_entropy_decode=True)
    hello = Hello(1, ident, caps, 16, 16, Fraction(30, 1), (0, 33333), "vod", 500)
    rx = ProgressiveReceiver(_DummyDecoder(), ident, caps)
    pb = Playback(hello, rx, lazy_render_lead_s=0.06)
    intra = UnitDescriptor(0, (0,), (0,), 16, 16, ident, (PrefixPoint(1, 10, 0),), 32, 0, 1, True, None)
    pb.begin_unit(intra)
    prefixes = tuple(PrefixPoint(s, s * 10, 0) for s in range(1, 9))
    desc = UnitDescriptor(
        1, (1,), (33333,), 16, 16, ident, prefixes, 32, 0, 5, False, ReferenceDependency(0, 0),
    )
    pb.begin_unit(desc)
    st = rx.states[1]
    assert pb._should_render(st, 3, now=0.0) is None
    assert pb._should_render(st, 5, now=0.0) is False
    assert pb._should_render(st, 8, now=0.0) is True
    assert pb._should_render(st, 5, now=0.50) is True


def test_atomic_policy_blocks_partial_stage_decode_and_logs_display_status(prepared, fake_backend):
    backend = fake_backend(2)
    hello = Hello(9, backend.identity, backend.capabilities, 16, 12, Fraction(30),
                  prepared.pts_us[:3], "live", 100)
    rx = ProgressiveReceiver(backend.create_decoder(), backend.identity, backend.capabilities)
    play = Playback(hello, rx, atomic_policy="full_only")
    unit = backend.create_encoder().encode(prepared.batch(0, 2))
    play.begin_unit(unit.descriptor)
    # Receiving Stage 1 & 2 (< full_stage=3) must NOT trigger decode under full_only
    play.receive(ProgressivePacket(9, 0, 0, unit.prefix(2)), 0.05)
    assert play.decode_ready(0.06) is None
    play.advance(0.10)
    assert play.rows[0].display_status == "black"
    # Once Stage 3 arrives, decode proceeds and status becomes normal
    play.receive(ProgressivePacket(9, 0, 4, unit.delta(2, 3)), 0.105)
    decode(play, 0.11)
    play.advance(0.135)
    assert play.rows[1].stage == 3 and play.rows[1].display_status == "normal"
    assert play.rows[1].decode_finish_time == pytest.approx(0.12)
    assert play.rows[1].received_bytes == 6
