"""Native RGB frames, an explicit microsecond timeline, and incremental video output."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from typing import Any

import av
import numpy as np
from numpy.typing import NDArray
from typing_extensions import Self

from .backends.contracts import CodecCapabilities, FrameBatch
from .backends.upstream import ROOT, sha256

TIME_BASE = Fraction(1, 1_000_000)


@dataclass(frozen=True, slots=True)
class PreparedVideo:
    path: Path
    frames: NDArray[np.uint8]
    pts_us: tuple[int, ...]
    fps: Fraction
    metadata: dict[str, Any]

    @property
    def width(self) -> int:
        return self.frames.shape[-1]

    @property
    def height(self) -> int:
        return self.frames.shape[-2]

    def batch(self, start: int, stop: int) -> FrameBatch:
        return FrameBatch(self.frames[start:stop], tuple(range(start, stop)), self.pts_us[start:stop])


@lru_cache(maxsize=4)
def _sealed_sources(manifest: Path, data_root: Path) -> tuple[Path, ...]:
    if not manifest.is_file():
        return ()
    records = json.loads(manifest.read_bytes())["records"]
    paths = [Path(row["path"]) for row in records]
    relocated = [data_root / str(p).rsplit("/data/", 1)[1] for p in paths if "/data/" in str(p)]
    return tuple(path.resolve() for path in (*paths, *relocated))


def _sealed_manifest_and_root() -> tuple[Path | None, Path | None]:
    explicit = os.environ.get("SUMI_SEALED_TEST_MANIFEST")
    if explicit:
        manifest = Path(explicit).resolve()
        data = Path(os.environ.get("CP_ADAPTOK_DATA_ROOT", manifest.parents[2] / "data"))
        return manifest, data
    pht_tok = Path(os.environ.get("SUMI_CP_PHT_TOK", ROOT / "third_party/CP-AdapTok-pht-tok")).resolve()
    manifest = pht_tok / "data/manifests/cpat_test.json"
    if not manifest.is_file():
        return None, None
    data = Path(os.environ.get("CP_ADAPTOK_DATA_ROOT", pht_tok / "data"))
    return manifest, data


def _check_pixel_path(source: Path) -> None:
    manifest, data = _sealed_manifest_and_root()
    if manifest is None or data is None:
        return
    sealed = _sealed_sources(manifest, data)
    if any(source.resolve().is_relative_to(path) for path in sealed):
        raise PermissionError("Test pixels are sealed")


def read_prepared_metadata(path: Path) -> dict[str, Any]:
    meta = json.loads((path / "video.json").read_bytes())
    if meta.get("split") == "test":
        raise PermissionError("Test pixels are sealed")
    if meta.get("source"):
        _check_pixel_path(Path(meta["source"]))
    return meta


def read_prepared(path: Path) -> PreparedVideo:
    meta = read_prepared_metadata(path)
    pts = tuple(meta["pts_us"])
    shape = (len(pts), 3, meta["height"], meta["width"])
    storage = meta.get("storage", "frames.npy")
    pixels = path / storage
    _check_pixel_path(pixels)
    frames = _prepared_rgb(pixels, storage, shape)
    fps = Fraction(str(meta["fps"]))
    if fps <= 0 or not len(pts) or any(b <= a for a, b in pairwise(pts)):
        raise ValueError("invalid source frame timeline")
    if frames.shape != shape or frames.dtype != np.uint8 or sha256(pixels) != meta["frames_sha256"]:
        raise ValueError("prepared RGB data differ from the manifest")
    return PreparedVideo(path, frames, pts, fps, meta)


def _prepared_rgb(path: Path, storage: str, shape: tuple[int, ...]) -> NDArray[np.uint8]:
    if storage == "frames.npy":
        return np.load(path, mmap_mode="c", allow_pickle=False)
    if storage == "frames.rgb":
        return np.memmap(path, mode="c", shape=shape, dtype=np.uint8)
    raise ValueError("unknown prepared video pixel representation")


def prepare_video(source: Path, directory: Path, limit_frames: int | None = None,
                  fps_override: str | None = None, *, start: int = 0) -> dict:
    _check_pixel_path(source)
    if limit_frames is not None and limit_frames < 1 or start < 0:
        raise ValueError("invalid source frame range")
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / "frames.tmp.rgb"
    with av.open(str(source)) as container, temporary.open("wb") as out:
        stream = container.streams.video[0]
        fps = _source_rate(stream, fps_override)
        width, height = stream.width, stream.height
        pts = _export_frames(container, stream, out, width, height, start, limit_frames)
    output_pts = _validate_timestamps(pts, fps if fps_override else None)
    metadata = {
        "source": str(source.resolve()), "input_sha256": sha256(source), "start": start,
        "width": width, "height": height, "fps": str(fps), "length": len(pts),
        "source_pts_us": pts, "pts_us": output_pts, "frames_sha256": sha256(temporary),
        "storage": "frames.rgb",
    }
    temporary.replace(directory / "frames.rgb")
    write_json(directory / "video.json", metadata)
    return metadata


def _source_rate(stream, override: str | None) -> Fraction:
    fps = Fraction(override) if override else stream.average_rate
    if fps is None or fps <= 0:
        raise ValueError("video FPS unavailable, supply --fps")
    return fps


def _validate_timestamps(pts: list[int], override: Fraction | None) -> list[int]:
    if not pts or any(b <= a for a, b in pairwise(pts)):
        raise ValueError("source video is empty or PTS are not strictly increasing")
    if override is None:
        return pts
    return [pts[0] + round(i * 1_000_000 / override) for i in range(len(pts))]


def _export_frames(container, stream, out, width, height, start, limit):
    pts = []
    for index, frame in enumerate(container.decode(stream)):
        if index < start:
            continue
        if (frame.width, frame.height) != (width, height) or frame.pts is None or frame.time_base is None:
            raise ValueError("input requires constant native geometry and explicit PTS")
        out.write(frame.to_ndarray(format="rgb24").transpose(2, 0, 1).tobytes())
        pts.append(round(frame.pts * frame.time_base / TIME_BASE))
        if limit is not None and len(pts) >= limit:
            break
    return pts


class FrameAssembler:
    """Only returns a plan whose last frame is already available to the encoder."""

    def __init__(self, video: PreparedVideo, capabilities: CodecCapabilities, gop_frames: int):
        intra_len = capabilities.intra_frames_per_unit
        if gop_frames and (gop_frames <= intra_len or (gop_frames - intra_len) % capabilities.frames_per_unit):
            raise ValueError("GOP must start with one I frame and fit whole native P units")
        self.video = video
        self.capabilities = capabilities
        self.gop_frames = gop_frames
        self.next_frame = 0
        self.last_intra = 0
        self.recover = False

    def is_deferrable_periodic(self, max_defer_frames: int) -> bool:
        start = self.next_frame
        if (start <= 0 or start >= len(self.video.pts_us) or self.recover
                or not self.gop_frames or not self.capabilities.stateful_reference
                or max_defer_frames <= 0):
            return False
        age = start - self.last_intra
        return self.gop_frames <= age < self.gop_frames + max_defer_frames

    def plan(self, *, defer_periodic: bool = False) -> tuple[int, int, bool] | None:
        start = self.next_frame
        if start == len(self.video.pts_us):
            return None
        periodic = self.gop_frames and start - self.last_intra >= self.gop_frames and not defer_periodic
        intra = self.capabilities.stateful_reference and (start == 0 or self.recover or bool(periodic))
        count = self.capabilities.intra_frames_per_unit if intra else self.capabilities.frames_per_unit
        return start, min(start + count, len(self.video.pts_us)), intra

    def take(self, captured_frames: int, *, defer_periodic: bool = False) -> tuple[FrameBatch, bool] | None:
        plan = self.plan(defer_periodic=defer_periodic)
        if plan is None or plan[1] > captured_frames:
            return None
        first, stop, intra = plan
        self.next_frame = stop
        if intra:
            self.last_intra = first
            self.recover = False
        return self.video.batch(first, stop), intra


class VideoWriter:
    def __init__(self, path: Path, width: int, height: int, fps: Fraction, *, uncompressed: bool = False):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.container = av.open(str(path), "w", format="nut")
        self.stream = self.container.add_stream("rawvideo" if uncompressed else "ffv1", rate=fps)
        self.stream.width, self.stream.height = width, height
        self.stream.pix_fmt = "rgb24" if uncompressed else "bgr0"
        self.stream.time_base = TIME_BASE
        self.stream.codec_context.time_base = TIME_BASE
        self.last_pts: int | None = None

    def write(self, rgb: NDArray[np.uint8], pts_us: int) -> None:
        if self.last_pts is not None and pts_us <= self.last_pts:
            raise ValueError("output PTS must strictly increase")
        frame = av.VideoFrame.from_ndarray(np.asarray(rgb, dtype=np.uint8), format="rgb24")
        frame.pts, frame.time_base = int(pts_us), TIME_BASE
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        self.last_pts = pts_us

    def close(self) -> None:
        try:
            for packet in self.stream.encode():
                self.container.mux(packet)
        finally:
            self.container.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args) -> None:
        self.close()


def write_video(path: Path, frames: Iterable[NDArray[np.uint8]], pts_us: Iterable[int],
                fps: Fraction) -> None:
    frames = iter(frames)
    first = next(frames)
    height, width = first.shape[:2]
    pts = iter(pts_us)
    with VideoWriter(path, width, height, fps) as writer:
        writer.write(first, int(next(pts)))
        for frame, stamp in zip(frames, pts, strict=True):
            writer.write(frame, int(stamp))


def to_uint8(frame: Any) -> NDArray[np.uint8]:
    if isinstance(frame, np.ndarray):
        if frame.dtype == np.uint8:
            return np.ascontiguousarray(frame.transpose(1, 2, 0))
        return np.ascontiguousarray(np.rint(np.clip(frame, 0, 1).transpose(1, 2, 0) * 255).astype(np.uint8))
    import torch

    pixels = frame.detach().clamp(0, 1).mul(255).round().to(dtype=torch.uint8)
    return pixels.permute(1, 2, 0).contiguous().cpu().numpy()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
