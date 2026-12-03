"""Pre-encoded VOD storage. PCUs are read on demand and never expose source pixels."""

import hashlib
import json
import tempfile
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from .backends.contracts import EncodedUnit, ProgressiveBackend, UnitDescriptor
from .backends.upstream import ROOT, git, sha256
from .media import FrameAssembler, PreparedVideo, write_json
from .protocol import Hello, read_hello, read_unit, write_hello, write_unit

ASSET_SCHEMA = 2


def cache_key(data: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def repository_version() -> str:
    return git(ROOT, "rev-parse", "HEAD")


@dataclass(frozen=True, slots=True)
class AssetUnit:
    descriptor: UnitDescriptor
    offset: int
    encode_ms: float


class VideoAsset:
    def __init__(self, path: Path, hello: Hello, units: tuple[AssetUnit, ...], meta: dict):
        self.path, self.hello, self.units, self.metadata = path, hello, units, meta

    @classmethod
    def load(cls, path: Path) -> "VideoAsset":
        meta = json.loads((path / "asset.json").read_bytes())
        if meta["schema"] != ASSET_SCHEMA or cache_key(meta["effective_config"]) != meta["cache_key"]:
            raise ValueError("incompatible asset schema or cache identity")
        hello = read_hello((path / "hello.bin").read_bytes()[5:])
        units, length = cls._read_index(meta["units"], hello)
        if length != (path / "units.bin").stat().st_size:
            raise ValueError("asset index does not cover the expected payload length")
        if (sha256(path / "units.bin") != meta["payload_sha256"]
                or sha256(path / "hello.bin") != meta["hello_sha256"]):
            raise ValueError("asset file integrity check failed")
        return cls(path, hello, units, meta)

    @staticmethod
    def _read_index(entries, hello) -> tuple[tuple[AssetUnit, ...], int]:
        units = []
        offset = first = 0
        previous = None
        for packed, encode_ms in entries:
            descriptor = read_unit(bytes.fromhex(packed), hello)
            if descriptor.frame_ids[0] != first or (
                descriptor.dependency is not None and descriptor.dependency != previous
            ):
                raise ValueError("asset frame coverage or reference chain is broken")
            units.append(AssetUnit(descriptor, offset, encode_ms))
            offset += descriptor.full_size
            first += descriptor.valid_frames
            previous = descriptor.key
        if first != len(hello.pts_us):
            raise ValueError("asset frame index does not cover the timeline")
        return tuple(units), offset

    def __iter__(self) -> Iterator[EncodedUnit]:
        with (self.path / "units.bin").open("rb") as stream:
            for entry in self.units:
                yield EncodedUnit(entry.descriptor, stream.read(entry.descriptor.full_size))

    @property
    def fps(self) -> Fraction:
        return self.hello.fps


def _capability_identity(caps: Any) -> dict[str, Any]:
    data = asdict(caps)
    if (caps.intra_frames_per_unit, caps.intra_layers) == (1, 1):
        data.pop("intra_frames_per_unit", None)
        data.pop("intra_layers", None)
    return data


def encode_video(video: PreparedVideo, backend: ProgressiveBackend, output: Path, *,
                 qp: int | None, gop_frames: int, effective: dict[str, Any]) -> VideoAsset:
    backend.capabilities.check_qp(qp)
    gop_frames = backend.capabilities.effective_gop(gop_frames)
    identity = {
        "asset_schema": ASSET_SCHEMA, "source_sha256": video.metadata["frames_sha256"],
        "fps": str(video.fps), "pts_us": video.pts_us, "code": repository_version(),
        "codec": asdict(backend.identity), "capabilities": _capability_identity(backend.capabilities),
        "qp": qp, "gop_frames": gop_frames, "encoding_config": effective,
    }
    output.mkdir(parents=True, exist_ok=True)
    if (output / "asset.json").is_file():
        asset = VideoAsset.load(output)
        if asset.metadata["cache_key"] != cache_key(identity):
            raise ValueError("output already contains an asset with a different encoding identity")
        return asset
    hello = Hello(1, backend.identity, backend.capabilities, video.width, video.height,
                  video.fps, video.pts_us, "vod", 1000)
    assembly = FrameAssembler(video, backend.capabilities, gop_frames)
    with tempfile.TemporaryDirectory(prefix=".asset-", dir=output) as scratch:
        stage = Path(scratch)
        metadata = _write_asset(stage, hello, assembly, backend, qp)
        metadata.update(schema=ASSET_SCHEMA, effective_config=identity, cache_key=cache_key(identity))
        write_json(stage / "asset.json", metadata)
        for name in ("hello.bin", "units.bin", "asset.json"):
            (stage / name).replace(output / name)
    return VideoAsset.load(output)


def _write_asset(path, hello, assembly, backend, qp):
    (path / "hello.bin").write_bytes(write_hello(hello))
    began = time.perf_counter()
    encoder = backend.create_encoder()
    startup_ms = (time.perf_counter() - began) * 1000
    entries = []
    try:
        with (path / "units.bin").open("wb") as stream:
            while ready := assembly.take(len(hello.pts_us)):
                frames, intra = ready
                started = time.perf_counter()
                unit = encoder.encode(frames, qp=qp, force_intra=intra)
                encode_ms = (time.perf_counter() - started) * 1000
                hello.check_unit(unit.descriptor)
                entries.append((write_unit(unit.descriptor)[5:].hex(), encode_ms))
                stream.write(unit.payload)
    finally:
        encoder.close()
    return {"units": entries, "model_load_ms": startup_ms,
            "preencode_wall_ms": (time.perf_counter() - began) * 1000,
            "payload_sha256": sha256(path / "units.bin"), "hello_sha256": sha256(path / "hello.bin"),
            "storage_bytes": (path / "units.bin").stat().st_size + (path / "hello.bin").stat().st_size}
