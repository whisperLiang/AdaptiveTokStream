from dataclasses import replace

import numpy as np
import pytest

from adaptivetokstream.backends.contracts import (
    CodecIdentity,
    EncodedUnit,
    FrameBatch,
    PrefixPoint,
    ReferenceDependency,
    UnitDescriptor,
)

IDENTITY = CodecIdentity("test", "fixture", "1" * 40, ("2" * 64,), "test-v1")


def descriptor() -> UnitDescriptor:
    return UnitDescriptor(0, (0, 1), (0, 33_333), 1920, 1080, IDENTITY,
                          (PrefixPoint(1, 3, 1), PrefixPoint(2, 6, 1)),
                          qp=32, reference_version=0, reference_stage=1, is_intra=True)


def test_one_payload_yields_all_prefixes_and_deltas():
    d = descriptor()
    unit = EncodedUnit(d, b"abcdef")
    assert [unit.stage_for_bytes(n) for n in range(7)] == [0, 0, 0, 1, 1, 1, 2]
    assert unit.prefix(0) == b""
    assert unit.prefix(1) == b"abc"
    assert unit.prefix(1) + unit.delta(1, 2) == unit.prefix(2) == unit.payload
    assert d.valid_frames == 2 and d.key == ReferenceDependency(0, 0)
    assert unit.validate() is None
    for stage in (-1, 3, True, 1.0):
        with pytest.raises(ValueError):
            unit.prefix(stage)
    with pytest.raises(ValueError):
        unit.delta(2, 1)
    for n in (-1, 7, True):
        with pytest.raises(ValueError):
            unit.stage_for_bytes(n)
    with pytest.raises(ValueError):
        EncodedUnit(d, b"abcde")


@pytest.mark.parametrize("change", [
    {"frame_ids": (0, 2)}, {"pts_us": (33_333, 0)}, {"pts_us": (0,)},
    {"width": 0}, {"height": 8193}, {"qp": 64}, {"qp": True},
    {"prefixes": (PrefixPoint(2, 6),)},
    {"prefixes": (PrefixPoint(1, 3), PrefixPoint(2, 3))},
    {"prefixes": (PrefixPoint(1, 3, 2), PrefixPoint(2, 6, 1))},
    {"reference_stage": 3}, {"reference_stage": 0}, {"reference_version": None},
    {"is_intra": False}, {"dependency": ReferenceDependency(0, 0)},
])
def test_descriptor_rejects_invalid_state(change):
    with pytest.raises(ValueError):
        replace(descriptor(), **change)


def test_frame_batch_is_native_rgb_and_has_explicit_timeline():
    rgb = np.zeros((2, 3, 1080, 1920), dtype=np.uint8)
    frames = FrameBatch(rgb, (4, 5), (100, 33_433))
    assert frames.width == 1920 and frames.height == 1080
    for array in (rgb[:, 0], rgb.astype(np.float32), rgb[:1]):
        with pytest.raises(ValueError):
            FrameBatch(array, frames.frame_ids, frames.pts_us)
