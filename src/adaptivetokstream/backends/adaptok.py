"""AdapTok main inference with row-major, layer-major serialization of native IDs."""

from __future__ import annotations

import time
from pathlib import Path
from struct import Struct
from typing import Any
from zlib import crc32

import numpy as np
from numpy.typing import NDArray

from .contracts import (
    CodecCapabilities,
    CodecIdentity,
    DecodeCost,
    DecodeResult,
    EncodedUnit,
    FrameBatch,
    PrefixPoint,
    UnitDescriptor,
    make_unit,
)
from .token_ids import pack_ids, unpack_ids
from .upstream import MAIN, activate, read_json, upstream_import, verify_hash

BUDGETS = (32, 64, 128, 256, 512, 1024, 2048)
BUDGET_LEVELS = tuple(range(1, len(BUDGETS) + 1))
GROUPS = 4
GROUP_WIDTH = 512
WINDOW = 16
TILE = 128
_HEADER = Struct(">4sHHBBBHBB")
_SINGLE_HEADER = Struct(">4sHHBBBHBB")
_LAYER = Struct(">II")


def _stream_header(stride: int, width: int, height: int, valid: int) -> bytes:
    return _HEADER.pack(b"ATV1", width, height, stride, valid, GROUPS, GROUP_WIDTH, WINDOW, len(BUDGETS))


def serialize_layers(tokens: NDArray[np.uint16], stride: int, width: int, height: int,
                     valid: int) -> tuple[bytes, tuple[PrefixPoint, ...]]:
    if tokens.ndim != 3 or tokens.shape[1:] != (GROUPS, GROUP_WIDTH):
        raise ValueError("expected row-major tiles of the complete native latent")
    payload = bytearray(_stream_header(stride, width, height, valid))
    points = []
    start = 0
    for stage, budget in enumerate(BUDGETS, 1):
        stop = budget // GROUPS
        body = pack_ids(tokens[..., start:stop])
        payload.extend(_LAYER.pack(len(body), crc32(body)))
        payload.extend(body)
        points.append(PrefixPoint(stage, len(payload), _HEADER.size + stage * _LAYER.size))
        start = stop
    return bytes(payload), tuple(points)


def deserialize_layers(payload: bytes, points: tuple[PrefixPoint, ...], tiles: int,
                       stride: int, width: int, height: int, valid: int) -> NDArray[np.uint16]:
    header = _stream_header(stride, width, height, valid)
    if not points or len(payload) != points[-1].end_offset or not payload.startswith(header):
        raise ValueError("AdapTok header or prefix length mismatch")
    tokens = np.zeros((tiles, GROUPS, GROUP_WIDTH), dtype=np.uint16)
    offset = len(header)
    start = 0
    for point, budget in zip(points, BUDGETS):
        stop = budget // GROUPS
        offset = _unpack_layer(payload, tokens[..., start:stop], offset, point.end_offset)
        start = stop
    return tokens


def _unpack_layer(payload: bytes, out: NDArray[np.uint16], offset: int, end: int) -> int:
    byte_start = offset + _LAYER.size
    if not byte_start <= end <= len(payload):
        raise ValueError("truncated AdapTok layer")
    length, expected = _LAYER.unpack_from(payload, offset)
    body = payload[byte_start:end]
    if len(body) != length or crc32(body) != expected:
        raise ValueError("AdapTok layer length or CRC mismatch")
    out[:] = unpack_ids(body, out.size).reshape(out.shape)
    return end


def _budget_for_level(level: int | None) -> int:
    if type(level) is not int or not 1 <= level <= len(BUDGETS):
        raise ValueError(f"AdapTok budget level must be in [1, {len(BUDGETS)}]")
    return BUDGETS[level - 1]


def serialize_single_budget(tokens: NDArray[np.uint16], stride: int, width: int, height: int,
                            valid: int, level: int) -> tuple[bytes, tuple[PrefixPoint, ...]]:
    budget = _budget_for_level(level)
    stop = budget // GROUPS
    if tokens.ndim != 3 or tokens.shape[1] != GROUPS or tokens.shape[2] < stop:
        raise ValueError("expected row-major tiles covering the selected AdapTok budget")
    header = _SINGLE_HEADER.pack(b"ATB1", width, height, stride, valid, GROUPS, stop, WINDOW, level)
    body = pack_ids(tokens[..., :stop])
    payload = header + _LAYER.pack(len(body), crc32(body, crc32(header))) + body
    return payload, (PrefixPoint(1, len(payload), _SINGLE_HEADER.size + _LAYER.size),)


def deserialize_single_budget(payload: bytes, tiles: int, stride: int, width: int, height: int,
                              valid: int, level: int) -> NDArray[np.uint16]:
    budget = _budget_for_level(level)
    stop = budget // GROUPS
    header = _SINGLE_HEADER.pack(b"ATB1", width, height, stride, valid, GROUPS, stop, WINDOW, level)
    offset = len(header) + _LAYER.size
    if len(payload) < offset or not payload.startswith(header):
        raise ValueError("AdapTok single-budget header mismatch")
    length, expected = _LAYER.unpack_from(payload, len(header))
    body = payload[offset:]
    if len(body) != length or crc32(body, crc32(header)) != expected:
        raise ValueError("AdapTok single-budget length or CRC mismatch")
    out = np.zeros((tiles, GROUPS, GROUP_WIDTH), dtype=np.uint16)
    out[..., :stop] = unpack_ids(body, tiles * GROUPS * stop).reshape(tiles, GROUPS, stop)
    return out


class AdapTokBackend:
    """Only the binary representation is defined here. Model and tiling are upstream."""

    capabilities = CodecCapabilities(WINDOW, len(BUDGETS))

    def __init__(self, stride: int, checkpoint: Path, device: str, tile_batch_size: int):
        self.stride = stride
        self.checkpoint = checkpoint
        self.device = device
        self.batch_size = tile_batch_size
        root = activate("adaptok")
        lock = read_json(root / "configs/baselines/adaptok_checkpoint.json")
        hashes = tuple(verify_hash(checkpoint / name, digest) for name, digest in lock["files"].items())
        self.identity = CodecIdentity("adaptok", f"s{stride}", MAIN, hashes, "adap-v1-layer-major")

    def create_encoder(self) -> AdapTokEndpoint:
        return AdapTokEndpoint(self)

    def create_decoder(self, *, isolated: bool = False) -> AdapTokEndpoint:
        return AdapTokEndpoint(self)


class AdapTokEndpoint:
    def __init__(self, backend: AdapTokBackend):
        import torch

        self.torch = torch
        self.last_serialize_ms = 0.0
        self.backend = backend
        self.tiling = upstream_import("baselines.adaptok.tiling")
        self.reader = upstream_import("baselines.adaptok.video_reader")
        adapter = upstream_import("baselines.adaptok.model_adapter")
        self.adapter = adapter.OfficialAdapter(backend.checkpoint, device=backend.device)
        if (self.adapter.input_size, self.adapter.frame_num, self.adapter.groups,
            self.adapter.tokens_per_group, self.adapter.model.codebook_size) != (
                TILE, WINDOW, GROUPS, GROUP_WIDTH, 8192
            ):
            raise ValueError("official checkpoint geometry differs from the native AdapTok layout")

    def _layout(self, width: int, height: int) -> Any:
        return self.tiling.TileLayout(height, width, TILE, self.backend.stride)

    def synchronize(self) -> None:
        if self.adapter.device.type == "cuda":
            self.torch.cuda.synchronize(self.adapter.device)

    def encode(self, frames: FrameBatch, *, qp: int | None = None,
               force_intra: bool = False) -> EncodedUnit:
        self.backend.capabilities.check_qp(qp)
        if len(frames.frame_ids) > WINDOW:
            raise ValueError("AdapTok requires at most 16 native frames per access unit")
        layout = self._layout(frames.width, frames.height)
        with self.torch.inference_mode():
            clip = self.torch.from_numpy(frames.frames).to(self.adapter.device, dtype=self.torch.float32)
            window = next(self.reader.temporal_windows(clip.div_(255), WINDOW))
            ids = self._encode_tiles(window.frames, layout)
        encode_done = time.perf_counter()
        payload, points = serialize_layers(ids, self.backend.stride, frames.width, frames.height,
                                           window.valid_frames)
        self.last_serialize_ms = (time.perf_counter() - encode_done) * 1000
        return make_unit(frames, self.backend.identity, payload, points)

    def _encode_tiles(self, window: Any, layout: Any) -> NDArray[np.uint16]:
        batches = self.tiling.extract_batches(window, layout, self.backend.batch_size)
        tokens = [self.adapter.encode(tiles)["bottleneck_rep"].reshape(len(tiles), GROUPS, GROUP_WIDTH)
                  for _, tiles in batches]
        return self.torch.cat(tokens).to(dtype=self.torch.int16).cpu().numpy().view(np.uint16)

    def decode_fragment(self, descriptor: UnitDescriptor, offset: int, payload: bytes,
                        stage: int, *, render: bool = True) -> DecodeResult:
        if offset != 0 or not render or descriptor.codec != self.backend.identity or not stage:
            raise ValueError("AdapTok decodes a complete available display prefix")
        layout = self._layout(descriptor.width, descriptor.height)
        began = time.perf_counter()
        tokens = deserialize_layers(payload, descriptor.prefixes[:stage], len(layout.coordinates),
                                    layout.stride, layout.width, layout.height, descriptor.valid_frames)
        unpacked = time.perf_counter()
        with self.torch.inference_mode():
            frames = self._reconstruct(descriptor, stage, tokens, layout)
        self.synchronize()
        return DecodeResult(descriptor.unit_id, stage, frames, False,
                            DecodeCost((time.perf_counter() - began) * 1000,
                                       (unpacked - began) * 1000))

    def _reconstruct(self, descriptor: UnitDescriptor, stage: int, tokens: NDArray[np.uint16],
                     layout: Any) -> Any:
        adapter = self.adapter
        ids = self.torch.from_numpy(tokens.view(np.int16)).to(adapter.device, dtype=self.torch.long)
        writer = self.tiling.Stitcher(layout, descriptor.valid_frames, 3, adapter.device)
        batch = self.backend.batch_size
        for start in range(0, len(ids), batch):
            coordinates = layout.coordinates[start:start + batch]
            encoded = adapter.model.bottleneck.decode(ids[start:start + batch].flatten(1))
            pixels = adapter.decode({"encoded": encoded}, BUDGETS[stage - 1])
            writer.add(coordinates, pixels[:, :, :descriptor.valid_frames])
        return writer.finish()

    def retire(self, unit_id: int) -> None:
        pass

    def reset(self) -> None:
        pass

    def close(self) -> None:
        self.adapter = None


class AdapTokBudgetBackend:
    """External AdapTok + Budget Adaptation baseline (atomic per-window budget selection)."""

    capabilities = CodecCapabilities(WINDOW, 1, qp_candidates=BUDGET_LEVELS)

    def __init__(self, stride: int, checkpoint: Path, device: str, tile_batch_size: int):
        self.stride = stride
        self.checkpoint = checkpoint
        self.device = device
        self.batch_size = tile_batch_size
        root = activate("adaptok")
        lock = read_json(root / "configs/baselines/adaptok_checkpoint.json")
        hashes = tuple(verify_hash(checkpoint / name, digest) for name, digest in lock["files"].items())
        self.identity = CodecIdentity("adaptok_budget", f"s{stride}", MAIN, hashes, "adap-b1-single-budget")

    def create_encoder(self) -> AdapTokBudgetEndpoint:
        return AdapTokBudgetEndpoint(self)

    def create_decoder(self, *, isolated: bool = False) -> AdapTokBudgetEndpoint:
        return AdapTokBudgetEndpoint(self)


class AdapTokBudgetEndpoint(AdapTokEndpoint):
    def __init__(self, backend: AdapTokBudgetBackend):
        super().__init__(backend)  # type: ignore[arg-type]

    def encode(self, frames: FrameBatch, *, qp: int | None = None,
               force_intra: bool = False) -> EncodedUnit:
        self.backend.capabilities.check_qp(qp)
        assert qp is not None
        if len(frames.frame_ids) > WINDOW:
            raise ValueError("AdapTok requires at most 16 native frames per access unit")
        layout = self._layout(frames.width, frames.height)
        with self.torch.inference_mode():
            clip = self.torch.from_numpy(frames.frames).to(self.adapter.device, dtype=self.torch.float32)
            window = next(self.reader.temporal_windows(clip.div_(255), WINDOW))
            ids = self._encode_tiles(window.frames, layout)
        encode_done = time.perf_counter()
        payload, points = serialize_single_budget(
            ids, self.backend.stride, frames.width, frames.height, window.valid_frames, qp,
        )
        self.last_serialize_ms = (time.perf_counter() - encode_done) * 1000
        return make_unit(frames, self.backend.identity, payload, points, qp=qp)

    def decode_fragment(self, descriptor: UnitDescriptor, offset: int, payload: bytes,
                        stage: int, *, render: bool = True) -> DecodeResult:
        if (offset != 0 or not render or descriptor.codec != self.backend.identity
                or stage != 1 or descriptor.qp is None or len(payload) != descriptor.full_size):
            raise ValueError("AdapTok budget baseline decodes one complete atomic window payload")
        layout = self._layout(descriptor.width, descriptor.height)
        began = time.perf_counter()
        tokens = deserialize_single_budget(
            payload, len(layout.coordinates), layout.stride, layout.width, layout.height,
            descriptor.valid_frames, descriptor.qp,
        )
        unpacked = time.perf_counter()
        with self.torch.inference_mode():
            frames = self._reconstruct(descriptor, descriptor.qp, tokens, layout)
        self.synchronize()
        return DecodeResult(descriptor.unit_id, 1, frames, False,
                            DecodeCost((time.perf_counter() - began) * 1000,
                                       (unpacked - began) * 1000))
