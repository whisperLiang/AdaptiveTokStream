import random
from dataclasses import replace

import pytest

from adaptivetokstream.backends.contracts import MAX_ID, MAX_UNIT_BYTES
from adaptivetokstream.backends.token_ids import pack_ids, unpack_ids
from adaptivetokstream.protocol import DATA_LIMIT, ProgressivePacket


@pytest.mark.parametrize("n", [0, 1, 7, 8, 16, 31, 32, 64, 128, 256, 1024])
def test_lossless_13_bit_roundtrip(n):
    rng = random.Random(n)
    values = [rng.randrange(8192) for _ in range(n)]
    packed = pack_ids(values)
    assert len(packed) == (13 * n + 7) // 8
    assert unpack_ids(packed, n).tolist() == values


def test_wire_known_vector_and_padding():
    assert pack_ids([8191]) == b"\xff\xf8"
    assert pack_ids([1, 2]) == b"\x00\x08\x00\x80"
    with pytest.raises(ValueError):
        unpack_ids(b"\xff\xff", 1)


@pytest.mark.parametrize("values", [[-1], [8192], [1.5], [True]])
def test_reject_invalid_token(values):
    with pytest.raises(ValueError):
        pack_ids(values)


@pytest.mark.parametrize("data,count", [(b"", 1), (b"\x00" * 3, 1), (b"", -1), (b"", 1.0)])
def test_reject_noncanonical_payload(data, count):
    with pytest.raises(ValueError):
        unpack_ids(data, count)


@pytest.mark.parametrize("field,limit", [
    ("stream_id", 2**32), ("unit_id", MAX_ID + 1), ("byte_offset", MAX_UNIT_BYTES)
])
def test_header_integer_boundaries(field, limit):
    packet = ProgressivePacket(1, 0, 0, b"x")
    p = replace(packet, **{field: limit - 1})
    assert ProgressivePacket.deserialize(p.serialize()) == p
    for value in [limit, limit + 1, -1, True, 1.5]:
        with pytest.raises(ValueError):
            replace(packet, **{field: value}).serialize()


@pytest.mark.parametrize("fields", [{"flags": 1}, {"payload": b""}, {"payload": b"x" * (DATA_LIMIT + 1)}])
def test_packet_rejects_invalid_header(fields):
    with pytest.raises(ValueError):
        replace(ProgressivePacket(1, 0, 0, b"x"), **fields).serialize()


def test_truncated_header_rejected_before_unpack():
    wire = ProgressivePacket(1, 0, 0, b"x").serialize()
    for size in range(len(wire)):
        with pytest.raises(ValueError):
            ProgressivePacket.deserialize(wire[:size])
