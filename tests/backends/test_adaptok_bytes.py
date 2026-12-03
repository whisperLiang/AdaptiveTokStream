import itertools
from dataclasses import replace

import numpy as np
import pytest

from adaptivetokstream.backends.adaptok import (
    BUDGETS,
    deserialize_layers,
    deserialize_single_budget,
    serialize_layers,
    serialize_single_budget,
)
from adaptivetokstream.backends.token_ids import pack_ids, unpack_ids


@pytest.mark.parametrize("count", range(20))
def test_packer_keeps_canonical_msb_order(count):
    ids = [int(i) for i in np.random.default_rng(42).integers(0, 8192, count)]
    nbytes = (13 * count + 7) // 8
    bits = "".join(f"{i:013b}" for i in ids)
    expected = int(bits.ljust(nbytes * 8, "0") or "0", 2).to_bytes(nbytes, "big")
    assert pack_ids(ids) == expected
    np.testing.assert_array_equal(unpack_ids(expected, count), ids)


@pytest.mark.parametrize("stride,tiles", [(128, 135), (96, 220)])
def test_all_tiles_and_native_groups_share_one_prefix(stride, tiles):
    rng = np.random.default_rng(123)
    tokens = rng.integers(0, 8192, (tiles, 4, 512), dtype=np.uint16)
    payload, points = serialize_layers(tokens, stride, 1920, 1080, 1)
    assert len(points) == 7 and points[-1].end_offset == len(payload)
    for point, take in zip(points, (8, 16, 32, 64, 128, 256, 512), strict=True):
        prefix = payload[:point.end_offset]
        recovered = deserialize_layers(prefix, points[:point.stage], tiles, stride, 1920, 1080, 1)
        np.testing.assert_array_equal(recovered[..., :take], tokens[..., :take])
        assert not np.any(recovered[..., take:])
    for cut, replace_offset in itertools.product((points[0].end_offset, len(payload)), (0, -1)):
        prefix = bytearray(payload[:cut])
        prefix[replace_offset] ^= 1
        with pytest.raises(ValueError):
            count = 1 if cut == points[0].end_offset else len(points)
            deserialize_layers(bytes(prefix), points[:count], tiles, stride, 1920, 1080, 1)
    with pytest.raises(ValueError):
        deserialize_layers(payload, (*points[:-1], replace(points[-1], end_offset=len(payload)-1)),
                           tiles, stride, 1920, 1080, 1)


@pytest.mark.parametrize("level,budget", list(enumerate(BUDGETS, 1)))
def test_single_budget_atomic_container_roundtrip_and_crc(level, budget):
    rng = np.random.default_rng(level)
    tiles = 135
    tokens = rng.integers(0, 8192, (tiles, 4, 512), dtype=np.uint16)
    payload, points = serialize_single_budget(tokens, 128, 1920, 1080, 16, level)
    assert len(points) == 1 and points[0].end_offset == len(payload)
    recovered = deserialize_single_budget(payload, tiles, 128, 1920, 1080, 16, level)
    stop = budget // 4
    np.testing.assert_array_equal(recovered[..., :stop], tokens[..., :stop])
    assert not np.any(recovered[..., stop:])
    for pos in (0, -1):
        bad = bytearray(payload)
        bad[pos] ^= 1
        with pytest.raises(ValueError):
            deserialize_single_budget(bytes(bad), tiles, 128, 1920, 1080, 16, level)
    for bad_level in (0, 8, True):
        with pytest.raises(ValueError):
            serialize_single_budget(tokens, 128, 1920, 1080, 16, bad_level)
