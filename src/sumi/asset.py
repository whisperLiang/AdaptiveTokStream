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
from .protocol import Hello, data_wire_bytes, read_hello, read_unit, write_hello, write_unit

ASSET_SCHEMA = 2
LADDER_MANIFEST = "ladder.json"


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


@dataclass(frozen=True, slots=True)
class SegmentRungStats:
    """Wire-byte budget summary for one GOP under a single QP representation."""

    qp: int
    gop_index: int
    first_frame: int
    frames: int
    duration_s: float
    ref_wire_bytes: int
    full_wire_bytes: int


class VideoAssetLadder:
    """GOP-aligned family of single-QP VideoAsset representations for adaptive VOD."""

    def __init__(self, assets: dict[int, VideoAsset], *, path: Path | None = None) -> None:
        if not assets:
            raise ValueError("VideoAssetLadder requires at least one QP asset")
        self.path = path
        self.assets: dict[int, VideoAsset] = dict(sorted(assets.items()))
        self.qps: tuple[int, ...] = tuple(self.assets)
        first = self.assets[self.qps[0]]
        self.hello: Hello = first.hello
        self._gops: dict[int, list[list[AssetUnit]]] = {}
        for qp, asset in self.assets.items():
            if (asset.hello.width, asset.hello.height, asset.hello.fps, asset.hello.pts_us,
                    asset.hello.codec, asset.hello.capabilities) != (
                self.hello.width, self.hello.height, self.hello.fps, self.hello.pts_us,
                self.hello.codec, self.hello.capabilities,
            ):
                raise ValueError("ladder assets must share identical timeline and codec identity")
            grouped: list[list[AssetUnit]] = []
            for entry in asset.units:
                if entry.descriptor.is_intra:
                    grouped.append([entry])
                elif not grouped:
                    raise ValueError("ladder GOP must begin with an Intra unit")
                else:
                    grouped[-1].append(entry)
            self._gops[qp] = grouped

        self.num_gops = len(self._gops[self.qps[0]])
        for qp in self.qps[1:]:
            if len(self._gops[qp]) != self.num_gops:
                raise ValueError("ladder assets differ in GOP count")
            for g_idx in range(self.num_gops):
                ref_g = self._gops[self.qps[0]][g_idx]
                cur_g = self._gops[qp][g_idx]
                if len(ref_g) != len(cur_g):
                    raise ValueError("ladder assets differ in unit alignment within a GOP")
                for u_ref, u_cur in zip(ref_g, cur_g, strict=True):
                    if (u_ref.descriptor.unit_id, u_ref.descriptor.frame_ids,
                            u_ref.descriptor.is_intra, u_ref.descriptor.reference_version) != (
                        u_cur.descriptor.unit_id, u_cur.descriptor.frame_ids,
                        u_cur.descriptor.is_intra, u_cur.descriptor.reference_version,
                    ):
                        raise ValueError("ladder assets disagree on unit boundaries or reference versions")

        self._stats: list[tuple[SegmentRungStats, ...]] = []
        inv_fps = 1.0 / float(self.hello.fps)
        for g_idx in range(self.num_gops):
            rungs: list[SegmentRungStats] = []
            for qp in self.qps:
                g_units = self._gops[qp][g_idx]
                first_f = g_units[0].descriptor.frame_ids[0]
                last_f = g_units[-1].descriptor.frame_ids[-1]
                frames = sum(u.descriptor.valid_frames for u in g_units)
                dur_s = (self.hello.pts_us[last_f] - self.hello.pts_us[first_f]) / 1e6 + inv_fps
                ref_bytes = 0
                full_bytes = 0
                for u in g_units:
                    d = u.descriptor
                    hdr = len(write_unit(d))
                    ref_stg = 1 if d.is_intra else max(1, d.reference_stage)
                    ref_bytes += data_wire_bytes(d.end_offset(ref_stg)) + hdr
                    full_bytes += data_wire_bytes(d.full_size) + hdr
                rungs.append(SegmentRungStats(qp, g_idx, first_f, frames, dur_s, ref_bytes, full_bytes))
            self._stats.append(tuple(rungs))

        self.cache_key = cache_key({str(qp): asset.metadata["cache_key"] for qp, asset in self.assets.items()})
        self.storage_bytes = sum(a.metadata["storage_bytes"] for a in self.assets.values())
        self.preencode_wall_ms = sum(a.metadata["preencode_wall_ms"] for a in self.assets.values())
        self.metadata: dict[str, Any] = {
            "schema": ASSET_SCHEMA,
            "kind": "ladder",
            "qps": list(self.qps),
            "num_gops": self.num_gops,
            "cache_key": self.cache_key,
            "storage_bytes": self.storage_bytes,
            "preencode_wall_ms": self.preencode_wall_ms,
            "assets": {str(qp): a.metadata["cache_key"] for qp, a in self.assets.items()},
        }

    @classmethod
    def load(cls, path: Path) -> "VideoAssetLadder":
        manifest = path / LADDER_MANIFEST
        if manifest.is_file():
            meta = json.loads(manifest.read_bytes())
            qps = meta.get("qps")
            if meta.get("schema") != ASSET_SCHEMA or not isinstance(qps, list) or not qps:
                raise ValueError("incompatible ladder schema or cache identity")
            assets = {int(qp): VideoAsset.load(path / f"qp{int(qp)}") for qp in qps}
            ladder = cls(assets, path=path)
            if ladder.cache_key != meta.get("cache_key"):
                raise ValueError("incompatible ladder schema or cache identity")
            return ladder
        if path.is_dir():
            subs = sorted(
                (
                    sub for sub in path.iterdir()
                    if sub.is_dir() and sub.name.startswith("qp")
                    and sub.name[2:].isdigit() and (sub / "asset.json").is_file()
                ),
                key=lambda sub: int(sub.name[2:]),
            )
            if not subs:
                raise ValueError(f"no VideoAsset or VideoAssetLadder found at {path}")
            assets = {int(sub.name[2:]): VideoAsset.load(sub) for sub in subs}
            return cls(assets, path=path)
        raise FileNotFoundError(path)

    def gop_first_frame(self, gop_idx: int) -> int:
        return self._gops[self.qps[0]][gop_idx][0].descriptor.frame_ids[0]

    def gop_stats(self, gop_idx: int) -> tuple[SegmentRungStats, ...]:
        return self._stats[gop_idx]

    def gop_units(self, gop_idx: int, qp: int) -> list[EncodedUnit]:
        asset = self.assets[qp]
        entries = self._gops[qp][gop_idx]
        out: list[EncodedUnit] = []
        with (asset.path / "units.bin").open("rb") as stream:
            stream.seek(entries[0].offset)
            for entry in entries:
                out.append(EncodedUnit(entry.descriptor, stream.read(entry.descriptor.full_size)))
        return out


def encode_video_ladder(video: PreparedVideo, backend: ProgressiveBackend, output_root: Path, *,
                        qps: tuple[int, ...] | list[int] | None = None, gop_frames: int = 65,
                        effective: dict[str, Any]) -> VideoAssetLadder:
    """Encode or reuse GOP-aligned VideoAssets across all candidate QPs."""
    target_qps = tuple(qps) if qps is not None else backend.capabilities.qp_candidates
    if not target_qps:
        raise ValueError("encode_video_ladder requires at least one candidate QP")
    assets = {
        int(qp): encode_video(
            video, backend, output_root / f"qp{int(qp)}",
            qp=int(qp), gop_frames=gop_frames, effective=effective,
        )
        for qp in target_qps
    }
    ladder = VideoAssetLadder(assets, path=output_root)
    write_json(output_root / LADDER_MANIFEST, ladder.metadata)
    return ladder


def load_vod_asset(path: Path) -> tuple[VideoAsset | None, VideoAssetLadder | None]:
    if (path / "asset.json").is_file():
        return VideoAsset.load(path), None
    return None, VideoAssetLadder.load(path)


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
