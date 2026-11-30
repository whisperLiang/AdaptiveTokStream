import pytest

from adaptivetokstream.backends.contracts import (
    CodecCapabilities,
    CodecIdentity,
    DecodeCost,
    DecodeResult,
    PrefixPoint,
    ReferenceDependency,
    UnitDescriptor,
)
from adaptivetokstream.buffer import Backpressure, ProgressiveReceiver, ReferenceUnavailable

CODEC = CodecIdentity("test", "rx", "a" * 40, ("b" * 64,), "v1")
CAPS = CodecCapabilities(1, 3, 2, (32,), True, max_active_decode_sessions=1)


def unit(index, parent=None, version=0):
    intra = parent is None
    dep = None if intra else ReferenceDependency(parent, version)
    points = (PrefixPoint(1, 3),) if intra else (
        PrefixPoint(1, 3), PrefixPoint(2, 6), PrefixPoint(3, 9),
    )
    return UnitDescriptor(index, (index,), (index * 33_333,), 1920, 1080, CODEC, points,
                          32, version, 1 if intra else 2, intra, dep)


class FakeDecoder:
    def decode_fragment(self, descriptor, offset, payload, stage, *, render=True):
        return DecodeResult(descriptor.unit_id, stage, (offset, payload) if render else None,
                            stage >= descriptor.reference_stage, DecodeCost(2.5))

    def retire(self, unit_id):
        pass

    def reset(self):
        pass

    def close(self):
        pass


def test_receive_requires_contiguous_bytes_and_explicit_gpu_completion():
    rx = ProgressiveReceiver(FakeDecoder(), CODEC, CAPS)
    rx.begin_unit(unit(0))
    assert rx.append_bytes(0, 1, b"bc").received_stage == 0
    assert rx.append_bytes(0, 1, b"bc").duplicate_bytes == 2
    with pytest.raises(ValueError, match="conflicting"):
        rx.append_bytes(0, 1, b"zx")
    assert rx.append_bytes(0, 0, b"ab").received_stage == 1
    assert not rx.states[0].reference_committed
    job = rx.prepare_decode(0, 1)
    assert rx.states[0].decode_in_flight and rx.states[0].decoded_stage == 0
    result = job.run(rx.decoder)
    assert rx.committed is None
    rx.finish_decode(job, result)
    assert rx.committed == ReferenceDependency(0, 0)
    assert rx.states[0].frames == (0, b"abc")


def test_reference_commit_is_exact_and_old_enhancements_are_discarded():
    rx = ProgressiveReceiver(FakeDecoder(), CODEC, CAPS)
    for d in (unit(0), unit(1, 0), unit(2, 1)):
        rx.begin_unit(d)
        rx.append_bytes(d.unit_id, 0, b"abc")
    with pytest.raises(ReferenceUnavailable):
        rx.decode(2, 1)
    rx.decode(0, 1)
    rx.decode(1, 1)
    assert rx.committed.unit_id == 0
    rx.append_bytes(1, 3, b"def")
    assert rx.decode(1, 2).frames == (3, b"def")
    assert rx.committed.unit_id == 1
    rx.decode(2, 1)
    assert rx.append_bytes(1, 6, b"ghi").late_bytes == 3
    with pytest.raises(ReferenceUnavailable):
        rx.decode(1, 3)


def test_late_reference_completes_with_no_display_then_intra_recovers():
    rx = ProgressiveReceiver(FakeDecoder(), CODEC, CAPS, max_bytes=15)
    rx.begin_unit(unit(0))
    rx.begin_unit(unit(1, 0))
    with pytest.raises(Backpressure):
        rx.begin_unit(unit(2, 1))
    rx.append_bytes(0, 0, b"abc")
    rx.decode(0, 1)
    rx.retire(0)
    rx.freeze(1, 0)
    received = rx.append_bytes(1, 0, b"abcdefghi")
    assert (received.received_stage, received.new_bytes, received.late_bytes) == (2, 6, 3)
    job = rx.prepare_decode(1, 2, render=False)
    rx.finish_decode(job, job.run(rx.decoder))
    assert rx.states[1].frames is None
    assert rx.states[1].reference_committed
    with pytest.raises(ValueError):
        rx.begin_unit(unit(2, 0))
    rx.begin_unit(unit(2, version=1))
    rx.append_bytes(2, 0, b"new")
    assert rx.decode(2, 1).reference_committed
    assert rx.committed == ReferenceDependency(2, 1)
