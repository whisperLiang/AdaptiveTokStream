import random

import pytest

from adaptivetokstream.buffer import Backpressure, ByteRanges


def test_out_of_order_duplicates_and_prefix():
    body = bytes(range(100))
    ranges = ByteRanges(100)
    fragments = [(i, body[i:i + 5]) for i in range(0, len(body), 5)]
    random.Random(42).shuffle(fragments)
    for start, payload in fragments:
        assert ranges.write(start, payload) == 0
        assert ranges.write(start, payload) == len(payload)
    assert ranges.received_offset == 100
    assert ranges.data == body


def test_conflicting_overlap_is_atomic():
    ranges = ByteRanges(16)
    ranges.write(0, b"ABC")
    ranges.write(6, b"GHI")
    before = bytes(ranges.data)
    with pytest.raises(ValueError, match="conflicting"):
        ranges.write(2, b"CDEFzzz")
    assert ranges.ranges == [(0, 3), (6, 9)]
    assert bytes(ranges.data) == before
    assert ranges.write(2, b"CDEFGHIJ") == 4
    assert ranges.received_offset == 10


@pytest.mark.parametrize("offset,payload", [(-1, b"x"), (7, b"xy"), (8, b"x"), (True, b"x")])
def test_illegal_byte_range_rejected(offset, payload):
    ranges = ByteRanges(8)
    with pytest.raises(ValueError):
        ranges.write(offset, payload)
    assert not ranges.ranges


def test_reassembly_backpressure_does_not_hide_or_drop_existing_fragments():
    ranges = ByteRanges(14, max_ranges=2)
    ranges.write(2, b"abc")
    ranges.write(9, b"xyz")
    with pytest.raises(Backpressure):
        ranges.write(0, b"x")
    assert ranges.write(5, b"5678") == 0
    assert ranges.write(0, b"hi") == 0
    assert ranges.received_offset == 12
    assert ranges.data[:12] == b"hiabc5678xyz"
