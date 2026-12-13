"""Compact LD transmission and deadline-aware reference selection."""

import struct
import zlib
from dataclasses import replace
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
from adaptivetokstream.backends.ld_wire import compact_unit, native_fragment
from adaptivetokstream.backends.registry import BackendConfig
from adaptivetokstream.config import Config, StreamingConfig
from adaptivetokstream.estimator import StagePriorEstimator
from adaptivetokstream.protocol import (
    Hello,
    ProgressivePacket,
    data_wire_bytes,
    read_unit,
    write_unit,
)
from adaptivetokstream.scheduler import AdaptiveScheduler, Policy, SendState
from adaptivetokstream.streaming import StreamSender

CODEC = CodecIdentity("pht_ld", "drec", "a" * 40, ("b" * 64,), "test")
CAPS = CodecCapabilities(
    1, 8, 5, (16,), incremental_entropy_decode=True, max_active_decode_sessions=1
)
HELLO = Hello(1, CODEC, CAPS, 1920, 1080, Fraction(30), (0, 33333, 66667), "live", 400)


def native_p(ref=5, *, reset=False, large=False):
    # Independent PHT2 layout fixture. Two records make the first displayable prefix.
    header = struct.pack(
        ">4s8sIIIHHBBBB",
        b"PHT2",
        b"12345678",
        1,
        0,
        0,
        1080,
        1920,
        16,
        1,
        4 | (128 if reset else 0),
        ref,
    )
    buf = bytearray(header + struct.pack(">I", zlib.crc32(header)))
    pts = []
    for i in range(9):
        data = bytes([i]) * (67000 if large and i == 3 else 12 + i)
        buf.extend(struct.pack(">II", len(data), zlib.crc32(data, i + 1)))
        buf.extend(data)
        if i:
            pts.append(PrefixPoint(i, len(buf), 36 + 8 * (i + 1)))
    d = UnitDescriptor(
        1,
        (1,),
        (33333,),
        1920,
        1080,
        CODEC,
        tuple(pts),
        16,
        0,
        ref,
        False,
        ReferenceDependency(0, 0),
    )
    return EncodedUnit(d, bytes(buf))


@pytest.mark.parametrize("ref", [1, 2, 5])
@pytest.mark.parametrize("reset,large", [(False, False), (True, True)])
def test_compact_every_native_prefix_and_increment(ref, reset, large):
    raw = native_p(ref, reset=reset, large=large)
    packed = compact_unit(raw)
    desc = read_unit(write_unit(packed.descriptor)[5:], HELLO)
    assert desc == packed.descriptor and desc.compact_ld
    assert read_unit(write_unit(raw.descriptor)[5:], HELLO) == raw.descriptor
    for stage in range(1, 9):
        for previous in range(stage + 1):
            pos = desc.end_offset(previous)
            part = packed.payload[pos : desc.end_offset(stage)]
            restored, offset, data = native_fragment(desc, pos, part, stage)
            assert restored == raw.descriptor and offset == raw.descriptor.end_offset(previous)
            assert data == raw.payload[offset : restored.end_offset(stage)]
    if not large:
        assert len(write_unit(desc)) == 41
        assert (
            data_wire_bytes(raw.descriptor.end_offset(5)) - data_wire_bytes(desc.end_offset(5))
            == 67
        )
        assert len(write_unit(raw.descriptor)) - len(write_unit(desc)) == 8


@pytest.mark.parametrize("index", [0, 34, 38, 70, -1])
def test_compact_rejects_corrupted_native_stream(index):
    raw = native_p()
    corrupt = bytearray(raw.payload)
    corrupt[index] ^= 1
    with pytest.raises(ValueError):
        compact_unit(replace(raw, payload=bytes(corrupt)))


def test_compact_binds_wire_index_and_checks_data():
    packed = compact_unit(native_p())
    desc = packed.descriptor
    first = packed.prefix(1)
    for offset in [0, 9, 16]:
        buf = bytearray(first)
        buf[offset] ^= 1
        with pytest.raises(ValueError):
            native_fragment(desc, 0, bytes(buf), 1)
    with pytest.raises(ValueError, match="header or index"):
        native_fragment(replace(desc, qp=32), 0, first, 1)
    points = desc.prefixes[:-1] + (replace(desc.prefixes[-1], end_offset=desc.full_size + 1),)
    with pytest.raises(ValueError, match="header or index"):
        native_fragment(replace(desc, prefixes=points), 0, first, 1)
    with pytest.raises(ValueError):
        native_fragment(desc, 1, first[1:], 1)
    with pytest.raises(ValueError):
        read_unit(write_unit(desc)[5:], replace(HELLO, mode="vod"))
    packet = bytearray(ProgressivePacket(1, 1, 0, first).serialize())
    packet[-1] ^= 1
    with pytest.raises(ValueError):
        ProgressivePacket.deserialize(bytes(packet))


def scheduler():
    values = [(1, 1, 1800, 40), (1, 5, 2460, 46), (5, 5, 2300, 48), (5, 8, 2500, 47)]
    rows = [
        {
            "intra": False,
            "qp": 16,
            "reference_stage": ref,
            "stage": stage,
            "vmaf": quality,
            "decode_ms": 10,
            "wire_bytes_per_frame": wire,
        }
        for ref, stage, wire, quality in values
    ]
    prior = StagePriorEstimator([r for r in rows if r["reference_stage"] == 5], rows)
    return AdaptiveScheduler(Policy.MPC, prior, prior, vod=False)


@pytest.mark.parametrize("slack,stage", [(0.18, None), (0.21, 1), (0.25, 5), (0.4, 5)])
def test_deadline_feasibility_includes_encoding_propagation_and_decoder(slack, stage):
    s = scheduler()
    state = SendState(0, 0, 0, 10000, 0.005, unconfirmed_bytes=12000)
    pred = s.predict_reference(16, 1, 5, state, deadline=slack, encode_s=0.005, compact=False)
    assert (pred.reference if pred else None) == stage
    if pred:
        assert pred.display == stage and pred.finish <= slack
    for blocked in (replace(state, available=0.4), replace(state, decoder_available=0.4)):
        assert (
            s.predict_reference(16, 1, 5, blocked, deadline=slack, encode_s=0, compact=True) is None
        )


@pytest.mark.parametrize(
    "joint,compact", [(False, False), (False, True), (True, False), (True, True)]
)
def test_reference_and_packing_are_independent(joint, compact):
    cfg = Config(
        BackendConfig("pht_ld", layers=8),
        streaming=StreamingConfig(
            mode="live", policy="deadline_mpc", joint_reference=joint, compact_ld=compact
        ),
    ).validate()
    tx = StreamSender(HELLO, cfg, scheduler())
    tx.goodput.estimate = 10000
    qp, ref = tx.choose_encoding_plan(
        1, 1, intra=False, now=0.04, available=0.04, allow_dynamic_ref=True
    )
    assert qp == 16 and ref == (5 if joint else 1)
    event = tx.events[-1]
    assert event["reference_before_joint"] == 1 and bool(event["display_prediction"]) == joint
    tx.offer(native_p(ref), now=0.045)
    assert tx.pending[1].unit.descriptor.compact_ld == compact
    assert tx.choose_encoding_plan(
        2, 1, intra=False, now=0.45, available=0.45, allow_dynamic_ref=True
    ) == (16, 1)


def test_ld_flags_reject_wrong_mode_and_policy():
    with pytest.raises(ValueError):
        Config(streaming=StreamingConfig(compact_ld=True)).validate()
    with pytest.raises(ValueError):
        Config(
            BackendConfig("pht_ld", layers=8),
            streaming=StreamingConfig(mode="live", policy="stage5_only", joint_reference=True),
        ).validate()
    with pytest.raises(TypeError):
        StreamingConfig(joint_reference="false")
