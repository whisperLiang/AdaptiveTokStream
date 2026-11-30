from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from adaptivetokstream.backends.contracts import (
    CodecCapabilities,
    CodecIdentity,
    DecodeCost,
    DecodeResult,
    PrefixPoint,
    make_unit,
)
from adaptivetokstream.media import PreparedVideo


class FakeEndpoint:
    def __init__(self, backend):
        self.backend = backend

    def encode(self, frames, *, qp=None, force_intra=False):
        pixels = int(frames.frames[0, 0, 0, 0])
        points = (PrefixPoint(1, 2), PrefixPoint(2, 4), PrefixPoint(3, 6))
        return make_unit(frames, self.backend.identity, bytes([pixels, 1, pixels, 2, pixels, 3]), points)

    def decode_fragment(self, descriptor, offset, payload, stage, *, render=True):
        shape = (descriptor.valid_frames, 3, descriptor.height, descriptor.width)
        pixels = np.full(shape, payload[0] + stage, dtype=np.uint8) if render else None
        return DecodeResult(descriptor.unit_id, stage, pixels, False,
                            DecodeCost(self.backend.decode_ms))

    def retire(self, unit_id):
        pass

    def reset(self):
        pass

    def close(self):
        pass


@dataclass
class FakeBackend:
    frames_per_unit: int = 1
    decode_ms: float = 10.0

    @property
    def capabilities(self):
        return CodecCapabilities(self.frames_per_unit, 3)

    @property
    def identity(self):
        return CodecIdentity("fixture", str(self.frames_per_unit), "a" * 40, ("b" * 64,), "test")

    def create_encoder(self):
        return FakeEndpoint(self)

    def create_decoder(self, *, isolated=False):
        return FakeEndpoint(self)


@pytest.fixture
def fake_backend():
    return FakeBackend


@pytest.fixture
def prepared():
    rgb = np.arange(19, dtype=np.uint8)[:, None, None, None] + np.zeros((19, 3, 12, 16), np.uint8)
    pts = tuple(round(i * 1_000_000 / 30) for i in range(len(rgb)))
    return PreparedVideo(Path("."), rgb, pts, Fraction(30), {"frames_sha256": "c" * 64})
