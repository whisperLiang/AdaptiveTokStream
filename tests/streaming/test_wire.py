from dataclasses import replace
from fractions import Fraction

import pytest
from test_receiver import CAPS, CODEC, FakeDecoder, unit

from adaptivetokstream.buffer import ProgressiveReceiver
from adaptivetokstream.protocol import (
    ACK,
    DATA,
    DATA_LIMIT,
    HELLO,
    UNIT,
    Ack,
    Hello,
    ProgressivePacket,
    data_frames,
    data_wire_bytes,
    read_ack,
    read_hello,
    read_unit,
    write_ack,
    write_hello,
    write_unit,
)
from adaptivetokstream.transport import FrameReader


def test_complete_handshake_descriptor_and_compact_reverse_feedback():
    hello = Hello(17, CODEC, CAPS, 1920, 1080, Fraction(30000, 1001),
                  (0, 33_367, 66_733), "live", 250)
    assert read_hello(write_hello(hello)[5:]) == hello
    descriptor = replace(unit(2, 1), pts_us=(66_733,))
    assert read_unit(write_unit(descriptor)[5:], hello) == descriptor
    with pytest.raises(ValueError):
        hello.check_unit(unit(2, 1))
    records = (Ack(0, 393_200, 1, True), Ack(1, 12, 1, False))
    assert read_ack(write_ack(records)[5:]) == records
    assert len(write_ack(records)) < 40
    assert write_hello(hello)[4:5] == HELLO
    assert write_unit(descriptor)[4:5] == UNIT
    assert write_ack(records)[4:5] == ACK


def test_crc_binds_offset_stream_and_payload_and_truncation_is_rejected():
    pkt = ProgressivePacket(17, 9, 12, bytes(range(20)))
    wire = pkt.serialize()
    assert ProgressivePacket.deserialize(wire) == pkt
    for index in range(len(wire)):
        bad = bytearray(wire)
        bad[index] ^= 1
        with pytest.raises(ValueError):
            ProgressivePacket.deserialize(bytes(bad))
    with pytest.raises(ValueError):
        ProgressivePacket.deserialize(wire[:-1])
    with pytest.raises(ValueError):
        replace(pkt, byte_offset=-1).serialize()


def test_stream_framing_is_incremental_and_measures_actual_delta_bytes():
    start = 37
    payload = b'x' * (2 * DATA_LIMIT + 29)
    packets = tuple(data_frames(3, 1, start, payload))
    wire = b"".join(packets)
    assert len(wire) == data_wire_bytes(len(payload))
    reader = FrameReader()
    output = []
    for offset in range(0, len(wire), 119):
        output.extend(reader.feed(wire[offset:offset + 119]))
    reader.finish()
    assert len(output) == 3 and all(kind == DATA for kind, _, _ in output)
    decoded = [ProgressivePacket.deserialize(body) for _, body, _ in output]
    assert b"".join(frame.payload for frame in decoded) == payload
    assert [p.byte_offset for p in decoded] == [start, start + DATA_LIMIT, start + 2*DATA_LIMIT]
    with pytest.raises(ValueError):
        broken = FrameReader()
        broken.feed(wire[:-3])
        broken.finish()


def test_received_byte_ranges_converge_despite_fragment_order():
    d = unit(0)
    rx = ProgressiveReceiver(FakeDecoder(), CODEC, CAPS)
    rx.begin_unit(d)
    for byte_offset, data in ((2, b"c"), (1, b"bc"), (0, b"ab")):
        p = ProgressivePacket.deserialize(ProgressivePacket(2, 0, byte_offset, data).serialize())
        rx.append_bytes(p.unit_id, p.byte_offset, p.payload)
    assert rx.decode(0, 1).frames == (0, b"abc")


def test_ack_rejects_unknown_reference_flags():
    body = bytearray(write_ack((Ack(0, 0, 0, False),))[5:])
    body[-1] = 2
    with pytest.raises(ValueError, match="flags"):
        read_ack(bytes(body))
