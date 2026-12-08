"""SF-AdapTok v5.2 progressive 4-frame chunk codec with strict SFT1 byte prefixes."""

from __future__ import annotations

import hashlib
import re
import time
from contextlib import nullcontext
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
    ReferenceDependency,
    UnitDecoder,
    UnitDescriptor,
    make_unit,
)
from .predictive import PredictiveTimeline
from .token_ids import pack_ids, unpack_ids
from .upstream import (
    SF_ADAPTOK,
    SF_ADAPTOK_LEGACY_V52_SHA256,
    SF_ADAPTOK_SHA256,
    SF_CONFIG_SHA256,
    activate,
    read_json,
    sha256,
    upstream_import,
    verify_hash,
)

WINDOW_FRAMES = 4
SLICE_TOKENS = 16
MAX_SLICES = 48
TIER_TOKENS = (16, 32, 64, 128, 256, 512, 768)
TIER_SLICES = tuple(t // SLICE_TOKENS for t in TIER_TOKENS)
_HEADER = Struct(">4sHHBBHBBB")
_LAYER = Struct(">II")
_U6_SHIFTS = np.array([18, 12, 6, 0], dtype=np.uint32)
_BYTE_SHIFTS = np.array([16, 8, 0], dtype=np.uint32)


def pack_u6(values: NDArray[np.integer]) -> bytes:
    arr = np.asarray(values, dtype=np.int64).ravel()
    if arr.size == 0:
        return b""
    if arr.min(axis=0) < 0 or arr.max(axis=0) >= 64:
        raise ValueError("6-bit slice delta values must be in [0, 64)")
    blocks = (arr.size + 3) // 4
    padded = np.zeros((blocks, 4), dtype=np.uint32)
    padded.ravel()[:arr.size] = arr
    words = np.empty(blocks, dtype=np.uint32)
    np.bitwise_or.reduce(padded << _U6_SHIFTS, axis=1, out=words)
    out = ((words[:, None] >> _BYTE_SHIFTS) & 0xFF).astype(np.uint8)
    return out.tobytes()[:(arr.size * 6 + 7) // 8]


def unpack_u6(payload: bytes, count: int) -> NDArray[np.uint8]:
    if type(count) is not int or count < 0 or len(payload) != (count * 6 + 7) // 8:
        raise ValueError("invalid 6-bit element count or payload length")
    if count == 0:
        return np.empty(0, dtype=np.uint8)
    pad_bits = (-count * 6) % 8
    if pad_bits and payload[-1] & ((1 << pad_bits) - 1):
        raise ValueError("nonzero 6-bit padding")
    blocks = (count + 3) // 4
    raw = np.zeros(blocks * 3, dtype=np.uint32)
    raw[:len(payload)] = np.frombuffer(payload, dtype=np.uint8)
    triples = raw.reshape(blocks, 3)
    words = (triples[:, 0] << 16) | (triples[:, 1] << 8) | triples[:, 2]
    vals = ((words[:, None] >> _U6_SHIFTS) & 0x3F).astype(np.uint8)
    return vals.ravel()[:count]


def _stream_header(width: int, height: int, valid: int, adaptive: bool, windows: int,
                   intra: bool) -> bytes:
    return _HEADER.pack(
        b"SFT1", width, height, valid, int(adaptive), windows,
        SLICE_TOKENS, len(TIER_TOKENS), int(intra),
    )


def _check_slice_schedule(slices_by_stage: NDArray[np.int64], windows: int) -> None:
    if slices_by_stage.shape != (len(TIER_SLICES), windows):
        raise ValueError("slice schedule shape does not match stage/window geometry")
    if not np.array_equal(slices_by_stage[0], np.ones(windows, dtype=np.int64)):
        raise ValueError("Stage 1 must equal the uniform 1-slice Base-Anchor")
    if not np.array_equal(slices_by_stage[-1], np.full(windows, MAX_SLICES, dtype=np.int64)):
        raise ValueError("final stage must cover all 48 slices per window")
    if np.any(np.diff(slices_by_stage, axis=0) < 0):
        raise ValueError("adaptive slice schedule must be elementwise non-decreasing")
    expected = np.asarray(TIER_SLICES, dtype=np.int64) * windows
    if not np.array_equal(slices_by_stage.sum(axis=1), expected):
        raise ValueError("stage slice totals disagree with SF-AdapTok tier budgets")


def _extract_delta_tokens(tokens: NDArray[np.uint16], prev_slices: NDArray[np.int64],
                          curr_slices: NDArray[np.int64]) -> NDArray[np.uint16]:
    pieces = [
        tokens[m, int(prev_slices[m]) * SLICE_TOKENS : int(curr_slices[m]) * SLICE_TOKENS]
        for m in range(len(tokens))
        if curr_slices[m] > prev_slices[m]
    ]
    return np.concatenate(pieces) if pieces else np.empty(0, dtype=np.uint16)


def serialize_sf_layers(
    tokens: NDArray[np.uint16],
    width: int,
    height: int,
    valid: int,
    *,
    adaptive: bool = False,
    slices_by_stage: NDArray[np.int64] | None = None,
    intra: bool = True,
) -> tuple[bytes, tuple[PrefixPoint, ...]]:
    windows = len(tokens)
    if tokens.ndim != 2 or tokens.shape != (windows, MAX_SLICES * SLICE_TOKENS) or windows < 1:
        raise ValueError("expected (windows, 768) uint16 token table")
    schedule = (
        np.broadcast_to(np.asarray(TIER_SLICES, dtype=np.int64)[:, None], (len(TIER_SLICES), windows))
        if not adaptive else np.asarray(slices_by_stage, dtype=np.int64)
    )
    _check_slice_schedule(schedule, windows)
    header = _stream_header(width, height, valid, adaptive, windows, intra)
    payload = bytearray(header)
    points: list[PrefixPoint] = []
    container = len(header)
    prev = np.zeros(windows, dtype=np.int64)
    for stage, curr in enumerate(schedule, 1):
        has_map = adaptive and 1 < stage < len(TIER_SLICES)
        map_bytes = pack_u6(curr - prev) if has_map else b""
        tok_bytes = pack_ids(_extract_delta_tokens(tokens, prev, curr))
        body = map_bytes + tok_bytes
        seed = crc32(header) if stage == 1 else stage
        payload.extend(_LAYER.pack(len(body), crc32(body, seed)))
        payload.extend(body)
        container += _LAYER.size + len(map_bytes)
        points.append(PrefixPoint(stage, len(payload), container))
        prev = curr
    return bytes(payload), tuple(points)


def _read_stage_delta(payload: bytes, offset: int, end: int, stage: int, seed: int,
                      windows: int, adaptive: bool,
                      prev: NDArray[np.int64]) -> tuple[NDArray[np.int64], NDArray[np.uint16]]:
    body_start = offset + _LAYER.size
    if not body_start <= end <= len(payload):
        raise ValueError("truncated SFT1 layer")
    length, expected = _LAYER.unpack_from(payload, offset)
    body = payload[body_start:end]
    if len(body) != length or crc32(body, seed) != expected:
        raise ValueError("SFT1 layer length or CRC32 mismatch")
    delta_slices, map_len = _stage_slice_deltas(body, stage, windows, adaptive, prev)
    curr = prev + delta_slices
    if np.any(curr > MAX_SLICES) or int(curr.sum()) != TIER_SLICES[stage - 1] * windows:
        raise ValueError("decoded SFT1 slice allocation violates tier budget")
    token_count = int(delta_slices.sum()) * SLICE_TOKENS
    tokens = unpack_ids(body[map_len:], token_count)
    return curr, tokens


def _stage_slice_deltas(body: bytes, stage: int, windows: int, adaptive: bool,
                        prev: NDArray[np.int64]) -> tuple[NDArray[np.int64], int]:
    if not adaptive:
        step = TIER_SLICES[stage - 1] - (0 if stage == 1 else TIER_SLICES[stage - 2])
        return np.full(windows, step, dtype=np.int64), 0
    if stage == 1:
        return np.ones(windows, dtype=np.int64), 0
    if stage == len(TIER_SLICES):
        if np.any(prev > MAX_SLICES):
            raise ValueError("prior slices exceed max_slices")
        return MAX_SLICES - prev, 0
    map_len = (windows * 6 + 7) // 8
    if len(body) < map_len:
        raise ValueError("truncated SFT1 adaptive slice map")
    return unpack_u6(body[:map_len], windows).astype(np.int64), map_len


def deserialize_sf_layers(
    payload: bytes,
    points: tuple[PrefixPoint, ...],
    windows: int,
    width: int,
    height: int,
    valid: int,
    *,
    adaptive: bool = False,
    intra: bool = True,
) -> tuple[NDArray[np.uint16], NDArray[np.int64]]:
    header = _stream_header(width, height, valid, adaptive, windows, intra)
    if not points or len(payload) != points[-1].end_offset or not payload.startswith(header):
        raise ValueError("SFT1 header or prefix length mismatch")
    tokens = np.zeros((windows, MAX_SLICES * SLICE_TOKENS), dtype=np.uint16)
    prev = np.zeros(windows, dtype=np.int64)
    offset = len(header)
    for point in points:
        seed = crc32(header) if point.stage == 1 else point.stage
        curr, delta = _read_stage_delta(
            payload, offset, point.end_offset, point.stage, seed, windows, adaptive, prev,
        )
        _scatter_delta_tokens(tokens, prev, curr, delta)
        prev, offset = curr, point.end_offset
    max_toks = int(prev.max(axis=0)) * SLICE_TOKENS
    return tokens[:, :max_toks], prev


def _scatter_delta_tokens(tokens: NDArray[np.uint16], prev: NDArray[np.int64],
                          curr: NDArray[np.int64], delta: NDArray[np.uint16]) -> None:
    cursor = 0
    for m in range(len(tokens)):
        add = int(curr[m] - prev[m]) * SLICE_TOKENS
        if add:
            start = int(prev[m]) * SLICE_TOKENS
            tokens[m, start : start + add] = delta[cursor : cursor + add]
            cursor += add


def _resolve_sf_checkpoint(checkpoint: Path) -> Path:
    candidate = checkpoint / "sf-adaptok.pt" if checkpoint.is_dir() else checkpoint
    if not candidate.is_file():
        raise FileNotFoundError(f"SF-AdapTok checkpoint missing: {candidate}")
    return candidate


def _expected_sf_digest(weights: Path) -> str:
    manifest_path = weights.parent / "custom_unsealed.json"
    if not manifest_path.is_file():
        if weights.is_file() and sha256(weights) == SF_ADAPTOK_LEGACY_V52_SHA256:
            return SF_ADAPTOK_LEGACY_V52_SHA256
        return SF_ADAPTOK_SHA256
    meta = read_json(manifest_path)
    expected = meta.get("sha256")
    if (
        meta.get("schema_version") != 1
        or meta.get("method") != "SF-AdapTok"
        or meta.get("sealed") is not False
        or not isinstance(expected, str)
        or re.fullmatch("[0-9a-f]{64}", expected) is None
    ):
        raise ValueError(f"Invalid SF-AdapTok custom_unsealed manifest: {manifest_path}")
    return expected


class SFAdapTokBackend:
    """Seamless 4-frame progressive video tokenizer with locked Base-Anchor reference."""

    capabilities = CodecCapabilities(
        WINDOW_FRAMES,
        len(TIER_TOKENS),
        reference_stage=1,
        intra_frames_per_unit=WINDOW_FRAMES,
        intra_layers=len(TIER_TOKENS),
    )

    def __init__(self, variant: str, checkpoint: Path, device: str):
        import torch

        if variant not in ("adaptive", "uniform"):
            raise ValueError("SF-AdapTok variant must be adaptive or uniform")
        self.torch = torch
        self.variant = variant
        self.adaptive = variant == "adaptive"
        self.device = torch.device(device)
        root = activate("sf_adaptok")
        cfg_path = root / "configs/sf_adaptok_1080p.yaml"
        verify_hash(cfg_path, SF_CONFIG_SHA256)
        self.weights = _resolve_sf_checkpoint(checkpoint)
        digest = verify_hash(self.weights, _expected_sf_digest(self.weights))
        self.sf = upstream_import("sf_adaptok")
        self.sf_tokens = upstream_import("sf_adaptok.tokens")
        self.sf_alloc = upstream_import("sf_adaptok.allocation")
        self.model_config = self.sf.SFAdapTokConfig.from_yaml(cfg_path)
        if (
            self.model_config.temporal_patch_size,
            self.model_config.slice_tokens,
            self.model_config.codebook_size,
            self.model_config.tier_tokens_per_window,
        ) != (WINDOW_FRAMES, SLICE_TOKENS, 8192, TIER_TOKENS):
            raise ValueError("upstream SF-AdapTok config differs from SFT1 wire geometry")
        stream_cfg = f"sft1-{variant}-l7-r1"
        self.identity = CodecIdentity("sf_adaptok", variant, SF_ADAPTOK, (digest,), stream_cfg)

    def load_model(self) -> Any:
        torch = self.torch
        model = self.sf.SFAdapTok(self.model_config, load_pretrained=False)
        state = torch.load(self.weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        return model.to(device=self.device).eval()

    def autocast_context(self) -> Any:
        if self.device.type == "cuda":
            return self.torch.autocast("cuda", dtype=self.torch.bfloat16)
        return nullcontext()

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def create_encoder(self) -> SFAdapTokEncoder:
        return SFAdapTokEncoder(self)

    def create_decoder(self, *, isolated: bool = False) -> UnitDecoder:
        if isolated:
            from .registry import BackendConfig
            from .worker import IsolatedDecoder

            cfg = BackendConfig("sf_adaptok", self.variant, checkpoint=self.weights,
                                device=str(self.device))
            return IsolatedDecoder(cfg)
        return SFAdapTokDecoder(self)


def _state_digest(torch: Any, state: Any) -> str:
    if state is None or state.base_ref is None:
        return "none"
    raw = state.base_ref.detach().float().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


class SFAdapTokEncoder:
    def __init__(self, backend: SFAdapTokBackend):
        self.backend = backend
        self.model = backend.load_model()
        self.timeline = PredictiveTimeline(backend.capabilities, reset_interval=0)
        self.state = backend.sf.StreamState()
        self.last_serialize_ms = 0.0

    def encode(self, frames: FrameBatch, *, qp: int | None = None,
               force_intra: bool = False) -> EncodedUnit:
        b = self.backend
        intra, _, version, parent = self.timeline.plan(frames, qp, force_intra)
        if intra:
            self.state = b.sf.StreamState()
        size = (frames.height, frames.width)
        windows = b.model_config.num_windows(size)
        with b.torch.inference_mode(), b.autocast_context():
            clip = (
                b.torch.from_numpy(frames.frames)
                .to(device=b.device, dtype=b.torch.float32)
                .div_(255.0)
                .permute(1, 0, 2, 3)
                .unsqueeze(0)
            )
            ids, schedule, next_state = self._encode_chunk(clip, windows)
        b.synchronize()
        encode_done = time.perf_counter()
        payload, points = serialize_sf_layers(
            ids, frames.width, frames.height, len(frames.frame_ids),
            adaptive=b.adaptive, slices_by_stage=schedule, intra=intra,
        )
        self.last_serialize_ms = (time.perf_counter() - encode_done) * 1000
        self.state = next_state
        self.timeline.commit(frames, version, intra)
        return make_unit(
            frames, b.identity, payload, points, qp=None, parent=parent,
            reference_stage=1, reference_version=version,
        )

    def _encode_chunk(self, clip: Any, windows: int) -> tuple[NDArray[np.uint16], NDArray[np.int64] | None, Any]:
        b = self.backend
        c = b.model_config
        _, _, win_codes, _, next_state, _, _, scorer_pair, _ = self.model._encode_windows(
            clip, self.state, c.max_tokens_per_window, alpha=1.0, diagnostics=False,
            need_scorer_inputs=b.adaptive,
        )
        ids = win_codes.to(dtype=b.torch.int16).cpu().numpy().view(np.uint16)
        if not b.adaptive:
            return ids, None, next_state
        assert scorer_pair is not None
        pre_all, vq_all = scorer_pair
        err = pre_all.float().norm(dim=-1, keepdim=True).to(pre_all.dtype)
        gains = self.model.scorer(pre_all, vq_all, err).reshape(1, windows, -1)
        rows = [
            b.sf_alloc.allocate_window_slices(
                gains, t * windows, num_windows=windows, slice_tokens=SLICE_TOKENS,
                max_slices=MAX_SLICES, tier_slices=TIER_SLICES,
            )[0]
            for t in TIER_TOKENS
        ]
        schedule = b.torch.stack(rows, dim=0).cpu().numpy().astype(np.int64)
        return ids, schedule, next_state

    def reference_digest(self) -> str:
        return _state_digest(self.backend.torch, self.state)

    def reset(self) -> None:
        self.timeline.reset()
        self.state = self.backend.sf.StreamState()

    def close(self) -> None:
        self.model = None
        self.state = None


class SFAdapTokDecoder:
    def __init__(self, backend: SFAdapTokBackend):
        self.backend = backend
        self.model = backend.load_model()
        self.committed_state: Any = None
        self.committed_key: ReferenceDependency | None = None
        self._entry_refs: dict[int, Any] = {}
        self._committed_units: set[int] = set()

    def _entry_state(self, d: UnitDescriptor) -> Any:
        if d.unit_id in self._entry_refs:
            return self._entry_refs[d.unit_id]
        if d.is_intra:
            state = self.backend.sf.StreamState()
        else:
            if d.dependency != self.committed_key or self.committed_state is None:
                raise ValueError("SF-AdapTok parent Base-Anchor reference is not committed")
            state = self.committed_state
        self._entry_refs[d.unit_id] = state
        return state

    def _build_packet(self, d: UnitDescriptor, win_tokens: NDArray[np.uint16],
                      slices: NDArray[np.int64]) -> Any:
        b = self.backend
        torch = b.torch
        size = (d.height, d.width)
        windows = len(slices)
        codes_bm = torch.from_numpy(win_tokens.view(np.int16)).to(device=b.device, dtype=torch.int32)
        if not b.adaptive:
            codes = b.sf_tokens._interleave_slices(codes_bm, 1, windows, SLICE_TOKENS)
            return b.sf.TokenPacket(codes, size, d.valid_frames)
        slices_t = torch.from_numpy(slices).unsqueeze(0).to(device=b.device, dtype=torch.int64)
        packed = b.sf_tokens._pack_adaptive_codes(codes_bm.unsqueeze(0), slices_t, SLICE_TOKENS)
        return b.sf.TokenPacket(packed, size, d.valid_frames, window_slices=slices_t)

    def _commit_only(self, d: UnitDescriptor, win_tokens: NDArray[np.uint16], entry: Any) -> Any:
        b = self.backend
        c = b.model_config
        codes_base = b.torch.from_numpy(win_tokens[:, :SLICE_TOKENS].view(np.int16)).to(
            device=b.device, dtype=b.torch.int32,
        )
        gh, gw = c.window_grid((d.height, d.width))
        work_dtype = b.torch.bfloat16 if b.device.type == "cuda" else self.model.stem.down4.project.weight.dtype
        prior_f8 = self.model.temporal_prior(
            entry.base_ref, (gh * c.f8_window_size, gw * c.f8_window_size), work_dtype,
        )
        vals_base = self.model.foundation.bottleneck.dequantize(codes_base).to(work_dtype)
        next_ref = self.model._locked_next_ref(vals_base, 1, gh, gw, prior_f8, entry.base_ref)
        return b.sf.StreamState(next_ref)

    def _run_decode(self, d: UnitDescriptor, win_tokens: NDArray[np.uint16],
                    slices: NDArray[np.int64], entry: Any, render: bool,
                    host_output: NDArray | None) -> tuple[Any, Any]:
        if not render:
            return None, self._commit_only(d, win_tokens, entry)
        packet = self._build_packet(d, win_tokens, slices)
        decoded = self.model.decode_block(packet, cache=entry)
        rgb = decoded.reconstruction[0].transpose(0, 1).float().clamp(0.0, 1.0).contiguous()
        if host_output is not None:
            self.backend.torch.from_numpy(host_output).copy_(rgb, non_blocking=True)
            return None, decoded.cache
        return rgb, decoded.cache

    def decode_fragment(self, descriptor: UnitDescriptor, offset: int, payload: bytes,
                        stage: int, *, render: bool = True,
                        host_output: NDArray | None = None) -> DecodeResult:
        b = self.backend
        if (offset != 0 or descriptor.codec != self.backend.identity or not stage
                or len(payload) != descriptor.end_offset(stage)):
            raise ValueError("SF-AdapTok decodes a complete legal SFT1 byte prefix")
        began = time.perf_counter()
        windows = b.model_config.num_windows((descriptor.height, descriptor.width))
        win_tokens, slices = deserialize_sf_layers(
            payload, descriptor.prefixes[:stage], windows, descriptor.width, descriptor.height,
            descriptor.valid_frames, adaptive=b.adaptive, intra=descriptor.is_intra,
        )
        unpacked = time.perf_counter()
        entry = self._entry_state(descriptor)
        with b.torch.inference_mode(), b.autocast_context():
            rgb, next_state = self._run_decode(
                descriptor, win_tokens, slices, entry, render, host_output,
            )
        b.synchronize()
        completed = time.perf_counter()
        if descriptor.unit_id not in self._committed_units:
            self.committed_state = next_state
            self.committed_key = descriptor.key
            self._committed_units.add(descriptor.unit_id)
        cost = DecodeCost(
            (completed - began) * 1000,
            (unpacked - began) * 1000,
            (completed - unpacked) * 1000,
            native_ms=(completed - began) * 1000,
        )
        return DecodeResult(descriptor.unit_id, stage, rgb, True, cost)

    def reference_digest(self) -> str:
        return _state_digest(self.backend.torch, self.committed_state)

    def retire(self, unit_id: int) -> None:
        self._entry_refs.pop(unit_id, None)
        self._committed_units.discard(unit_id)

    def reset(self) -> None:
        self.committed_state = None
        self.committed_key = None
        self._entry_refs = {}
        self._committed_units = set()

    def close(self) -> None:
        self.reset()
        self.model = None
