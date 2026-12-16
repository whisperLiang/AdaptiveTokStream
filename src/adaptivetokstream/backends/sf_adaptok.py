"""SF-AdapTok v5.2 progressive 4-frame chunk codec with strict SFT1 byte prefixes."""

from __future__ import annotations

import hashlib
import os
import re
import time
from contextlib import nullcontext
from dataclasses import dataclass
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
FINE_TIER_TOKENS = (16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 640, 768)
FINE_TIER_SLICES = tuple(t // SLICE_TOKENS for t in FINE_TIER_TOKENS)
_TIER_PROFILES: dict[int, tuple[tuple[int, ...], tuple[int, ...], int]] = {
    len(TIER_TOKENS): (TIER_TOKENS, TIER_SLICES, 5),
    len(FINE_TIER_TOKENS): (FINE_TIER_TOKENS, FINE_TIER_SLICES, 8),
}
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
                   intra: bool, *, tiers: int = len(TIER_TOKENS)) -> bytes:
    return _HEADER.pack(
        b"SFT1", width, height, valid, int(adaptive), windows,
        SLICE_TOKENS, tiers, int(intra),
    )


def _check_slice_schedule(slices_by_stage: NDArray[np.int64], windows: int,
                          tier_slices: tuple[int, ...] = TIER_SLICES,
                          full_tier_slices: tuple[int, ...] = TIER_SLICES) -> None:
    if slices_by_stage.shape != (len(tier_slices), windows):
        raise ValueError("slice schedule shape does not match stage/window geometry")
    if not np.array_equal(slices_by_stage[0], np.ones(windows, dtype=np.int64)):
        raise ValueError("Stage 1 must equal the uniform 1-slice Base-Anchor")
    if len(tier_slices) == len(full_tier_slices) and not np.array_equal(
        slices_by_stage[-1], np.full(windows, MAX_SLICES, dtype=np.int64),
    ):
        raise ValueError("final stage must cover all 48 slices per window")
    if np.any(slices_by_stage > MAX_SLICES) or np.any(slices_by_stage < 1):
        raise ValueError("adaptive slice allocation out of [1, 48] bounds")
    if np.any(np.diff(slices_by_stage, axis=0) < 0):
        raise ValueError("adaptive slice schedule must be elementwise non-decreasing")
    expected = np.asarray(tier_slices, dtype=np.int64) * windows
    if not np.array_equal(slices_by_stage.sum(axis=1), expected):
        raise ValueError("stage slice totals disagree with SF-AdapTok tier budgets")


def build_nested_slice_schedule(
    gains: NDArray[np.floating],
    windows: int,
    anchor_schedules: dict[int, NDArray[np.int64]],
    target_tokens: tuple[int, ...],
) -> NDArray[np.int64]:
    """Construct anchor-preserving nested slice allocations with zero drift on anchor tiers."""
    anchor_keys = sorted(anchor_schedules)
    rows: list[NDArray[np.int64]] = []
    for tok in target_tokens:
        if tok in anchor_schedules:
            rows.append(anchor_schedules[tok].copy())
            continue
        lo_t = max(a for a in anchor_keys if a < tok)
        hi_t = min(a for a in anchor_keys if a > tok)
        s_lo = anchor_schedules[lo_t]
        s_hi = anchor_schedules[hi_t]
        need_extra = (tok - lo_t) // SLICE_TOKENS * windows
        cands: list[tuple[float, int, int]] = []
        for w in range(windows):
            lo_s, hi_s = int(s_lo[w]), int(s_hi[w])
            if hi_s <= lo_s:
                continue
            seg_g = gains[w, lo_s - 1 : hi_s - 1]
            mono = np.minimum.accumulate(seg_g)
            for idx_off, sc in enumerate(mono):
                cands.append((float(sc) * (1.0 - 1e-6 * idx_off), w, lo_s + idx_off + 1))
        cands.sort(key=lambda x: (-x[0], x[1], x[2]))
        cur = s_lo.copy()
        for _, w, _ in cands[:need_extra]:
            cur[w] += 1
        rows.append(cur)
    return np.stack(rows, axis=0)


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
    max_stage: int | None = None,
    tier_slices: tuple[int, ...] = TIER_SLICES,
) -> tuple[bytes, tuple[PrefixPoint, ...]]:
    windows = len(tokens)
    full_tiers = len(tier_slices)
    num_tiers = full_tiers if max_stage is None else int(max_stage)
    if not 1 <= num_tiers <= full_tiers:
        raise ValueError(f"max_stage must be in [1, {full_tiers}]")
    active_slices = tier_slices[:num_tiers]
    min_cols = int(active_slices[-1]) * SLICE_TOKENS
    if tokens.ndim != 2 or tokens.shape[0] != windows or windows < 1 or tokens.shape[1] < min_cols:
        raise ValueError(f"expected (windows, >={min_cols}) uint16 token table")
    schedule = (
        np.broadcast_to(np.asarray(active_slices, dtype=np.int64)[:, None], (num_tiers, windows))
        if not adaptive else np.asarray(slices_by_stage, dtype=np.int64)
    )
    _check_slice_schedule(schedule, windows, active_slices, full_tier_slices=tier_slices)
    if int(schedule.max()) * SLICE_TOKENS > tokens.shape[1]:
        raise ValueError("token table width is narrower than scheduled slices")
    header = _stream_header(width, height, valid, adaptive, windows, intra, tiers=num_tiers)
    payload = bytearray(header)
    points: list[PrefixPoint] = []
    container = len(header)
    prev = np.zeros(windows, dtype=np.int64)
    for stage, curr in enumerate(schedule, 1):
        has_map = adaptive and 1 < stage < full_tiers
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
                      prev: NDArray[np.int64],
                      tier_slices: tuple[int, ...] = TIER_SLICES) -> tuple[NDArray[np.int64], NDArray[np.uint16]]:
    body_start = offset + _LAYER.size
    if not body_start <= end <= len(payload):
        raise ValueError("truncated SFT1 layer")
    length, expected = _LAYER.unpack_from(payload, offset)
    body = payload[body_start:end]
    if len(body) != length or crc32(body, seed) != expected:
        raise ValueError("SFT1 layer length or CRC32 mismatch")
    delta_slices, map_len = _stage_slice_deltas(body, stage, windows, adaptive, prev, tier_slices)
    curr = prev + delta_slices
    if np.any(curr > MAX_SLICES) or int(curr.sum()) != tier_slices[stage - 1] * windows:
        raise ValueError("decoded SFT1 slice allocation violates tier budget")
    token_count = int(delta_slices.sum()) * SLICE_TOKENS
    tokens = unpack_ids(body[map_len:], token_count)
    return curr, tokens


def _stage_slice_deltas(body: bytes, stage: int, windows: int, adaptive: bool,
                        prev: NDArray[np.int64],
                        tier_slices: tuple[int, ...] = TIER_SLICES) -> tuple[NDArray[np.int64], int]:
    if not adaptive:
        step = tier_slices[stage - 1] - (0 if stage == 1 else tier_slices[stage - 2])
        return np.full(windows, step, dtype=np.int64), 0
    if stage == 1:
        return np.ones(windows, dtype=np.int64), 0
    if stage == len(tier_slices):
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
    total_tiers: int = len(TIER_TOKENS),
    tier_slices: tuple[int, ...] = TIER_SLICES,
) -> tuple[NDArray[np.uint16], NDArray[np.int64]]:
    header = _stream_header(width, height, valid, adaptive, windows, intra, tiers=total_tiers)
    if not points or len(payload) != points[-1].end_offset or not payload.startswith(header):
        raise ValueError("SFT1 header or prefix length mismatch")
    tokens = np.zeros((windows, MAX_SLICES * SLICE_TOKENS), dtype=np.uint16)
    prev = np.zeros(windows, dtype=np.int64)
    offset = len(header)
    for point in points:
        seed = crc32(header) if point.stage == 1 else point.stage
        curr, delta = _read_stage_delta(
            payload, offset, point.end_offset, point.stage, seed, windows, adaptive, prev, tier_slices,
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

    def __init__(
        self,
        variant: str,
        checkpoint: Path,
        device: str,
        *,
        layers: int = len(TIER_TOKENS),
        fast_decode: bool | None = None,
    ):
        import torch

        if variant not in ("adaptive", "uniform"):
            raise ValueError("SF-AdapTok variant must be adaptive or uniform")
        if layers not in _TIER_PROFILES:
            raise ValueError("SF-AdapTok layers must be 7 or 12")
        self.torch = torch
        self.variant = variant
        self.adaptive = variant == "adaptive"
        self.device = torch.device(device)
        self.tier_tokens, self.tier_slices, self.stage_a_max_stage = _TIER_PROFILES[layers]
        self.capabilities = CodecCapabilities(
            WINDOW_FRAMES,
            layers,
            reference_stage=1,
            intra_frames_per_unit=WINDOW_FRAMES,
            intra_layers=layers,
        )
        self.fast_decode = (
            os.environ.get("ATS_SF_FAST_DECODE", "0") == "1"
            if fast_decode is None
            else bool(fast_decode)
        )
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
        stream_cfg = f"sft1-{variant}-l{layers}-r1"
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

            cfg = BackendConfig("sf_adaptok", self.variant, layers=self.capabilities.layers,
                                checkpoint=self.weights, device=str(self.device))
            return IsolatedDecoder(cfg)
        return SFAdapTokDecoder(self)


def _state_digest(torch: Any, state: Any) -> str:
    if state is None or state.base_ref is None:
        return "none"
    raw = state.base_ref.detach().float().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


class SFAdapTokEncoder:
    supports_stage_cap = True

    def __init__(self, backend: SFAdapTokBackend):
        self.backend = backend
        self.stage_a_max_stage = backend.stage_a_max_stage
        self.model = backend.load_model()
        self.timeline = PredictiveTimeline(backend.capabilities, reset_interval=0)
        self.state = backend.sf.StreamState()
        self.last_serialize_ms = 0.0
        self._h2d_buf: Any = None

    def _frames_to_clip(self, frames: FrameBatch) -> Any:
        b = self.backend
        src = b.torch.from_numpy(frames.frames)
        if b.device.type == "cuda":
            if self._h2d_buf is None or self._h2d_buf.shape != src.shape:
                self._h2d_buf = b.torch.empty(src.shape, dtype=b.torch.uint8, pin_memory=True)
            self._h2d_buf.copy_(src)
            clip = self._h2d_buf.to(device=b.device, non_blocking=True).to(dtype=b.torch.float32)
        else:
            clip = src.to(device=b.device, dtype=b.torch.float32)
        return clip.div_(255.0).permute(1, 0, 2, 3).unsqueeze(0)

    def encode(self, frames: FrameBatch, *, qp: int | None = None,
               force_intra: bool = False, max_stage: int | None = None) -> EncodedUnit:
        b = self.backend
        full_tiers = len(b.tier_tokens)
        num_tiers = full_tiers if max_stage is None else int(max_stage)
        if not 1 <= num_tiers <= full_tiers:
            raise ValueError(f"SF-AdapTok max_stage must be in [1, {full_tiers}]")
        intra, _, version, parent = self.timeline.plan(frames, qp, force_intra)
        if intra:
            self.state = b.sf.StreamState()
        size = (frames.height, frames.width)
        windows = b.model_config.num_windows(size)
        with b.torch.inference_mode(), b.autocast_context():
            clip = self._frames_to_clip(frames)
            ids, schedule, next_state = self._encode_chunk(clip, windows, max_stage=num_tiers)
        b.synchronize()
        encode_done = time.perf_counter()
        payload, points = serialize_sf_layers(
            ids, frames.width, frames.height, len(frames.frame_ids),
            adaptive=b.adaptive, slices_by_stage=schedule, intra=intra,
            max_stage=num_tiers, tier_slices=b.tier_slices,
        )
        self.last_serialize_ms = (time.perf_counter() - encode_done) * 1000
        self.state = next_state
        self.timeline.commit(frames, version, intra)
        return make_unit(
            frames, b.identity, payload, points, qp=None, parent=parent,
            reference_stage=1, reference_version=version,
        )

    def _encode_chunk(
        self, clip: Any, windows: int, *, max_stage: int | None = None,
    ) -> tuple[NDArray[np.uint16], NDArray[np.int64] | None, Any]:
        b = self.backend
        c = b.model_config
        target_tiers = len(b.tier_tokens) if max_stage is None else max_stage
        stage_a_only = target_tiers <= self.stage_a_max_stage
        if stage_a_only:
            found_toks = getattr(c, "foundation_tokens_per_window", TIER_TOKENS[4])
            max_slices = found_toks // SLICE_TOKENS if target_tiers > 1 else 1
            win_tokens_needed = max_slices * SLICE_TOKENS
            anchor_tokens = TIER_TOKENS[:5]
            alloc_tier_slices = TIER_SLICES[:5]
        else:
            max_slices = MAX_SLICES
            win_tokens_needed = c.max_tokens_per_window
            anchor_tokens = TIER_TOKENS
            alloc_tier_slices = TIER_SLICES
        need_scorer = b.adaptive and target_tiers > 1
        _, _, win_codes, _, next_state, _, _, scorer_pair, _ = self.model._encode_windows(
            clip, self.state, win_tokens_needed, alpha=1.0, diagnostics=False,
            need_scorer_inputs=need_scorer,
        )
        ids = win_codes.to(dtype=b.torch.int16).cpu().numpy().view(np.uint16)
        if not b.adaptive:
            return ids, None, next_state
        if target_tiers == 1:
            return ids, np.ones((1, windows), dtype=np.int64), next_state
        assert scorer_pair is not None
        pre_all, vq_all = scorer_pair
        err = pre_all.float().norm(dim=-1, keepdim=True).to(pre_all.dtype)
        gains = self.model.scorer(pre_all, vq_all, err).reshape(1, windows, -1)
        target_tokens = b.tier_tokens[:target_tiers]
        if target_tokens == anchor_tokens[:target_tiers]:
            rows = [
                b.sf_alloc.allocate_window_slices(
                    gains, t * windows, num_windows=windows, slice_tokens=SLICE_TOKENS,
                    max_slices=max_slices, tier_slices=alloc_tier_slices,
                )[0]
                for t in target_tokens
            ]
            schedule = b.torch.stack(rows, dim=0).cpu().numpy().astype(np.int64)
            return ids, schedule, next_state
        # Fine-grained nested mode: lock original 7-tier anchors exactly, then subdivide delta pools.
        anchors = {
            t: b.sf_alloc.allocate_window_slices(
                gains, t * windows, num_windows=windows, slice_tokens=SLICE_TOKENS,
                max_slices=max_slices, tier_slices=alloc_tier_slices,
            )[0].cpu().numpy().astype(np.int64)
            for t in anchor_tokens
        }
        gains_np = gains[0].float().cpu().numpy()
        schedule = build_nested_slice_schedule(gains_np, windows, anchors, target_tokens)
        return ids, schedule, next_state

    def reference_digest(self) -> str:
        return _state_digest(self.backend.torch, self.state)

    def reset(self) -> None:
        self.timeline.reset()
        self.state = self.backend.sf.StreamState()

    def close(self) -> None:
        self.model = None
        self.state = None


@dataclass
class SFDecodeSession:
    """Per-unit progressive decode session: incremental prefix parsing + Base-Anchor/prior reuse."""

    unit_id: int
    windows: int
    width: int
    height: int
    valid_frames: int
    adaptive: bool
    intra: bool
    total_tiers: int
    header: bytes
    header_crc: int
    entry_ref: Any
    token_buffer: NDArray[np.uint16]
    window_slices: NDArray[np.int64]
    tier_slices: tuple[int, ...] = TIER_SLICES
    parsed_stage: int = 0
    parsed_offset: int = 0
    reference_committed: bool = False
    rendered_stage: int = 0
    cached_prior: Any | None = None
    cached_base_state: Any | None = None

    def append_prefix(
        self,
        payload: bytes,
        points: tuple[PrefixPoint, ...],
        *,
        offset: int = 0,
    ) -> int:
        """Validate and scatter only newly arrived SFT1 layers without re-parsing prior stages."""
        if not points:
            raise ValueError("SFT1 prefix requires at least one stage")
        stage = points[-1].stage
        end_total = points[-1].end_offset
        if stage < self.parsed_stage:
            raise ValueError("SFDecodeSession cannot rewind to an earlier stage")
        if offset == 0:
            if len(payload) != end_total:
                raise ValueError("SFT1 header or prefix length mismatch")
            if self.parsed_stage == 0:
                if not payload.startswith(self.header):
                    raise ValueError("SFT1 header or prefix length mismatch")
                self.parsed_offset = len(self.header)
            if stage == self.parsed_stage:
                return 0
            local_base = 0
        elif offset == self.parsed_offset and self.parsed_stage > 0:
            if len(payload) != end_total - offset:
                raise ValueError("SFT1 incremental fragment length mismatch")
            if stage == self.parsed_stage:
                return 0
            local_base = offset
        else:
            raise ValueError("SF-AdapTok requires offset=0 or session.parsed_offset")

        parsed_now = 0
        prev = self.window_slices
        cur_off = self.parsed_offset
        for point in points[self.parsed_stage :]:
            seed = self.header_crc if point.stage == 1 else point.stage
            curr, delta = _read_stage_delta(
                payload,
                cur_off - local_base,
                point.end_offset - local_base,
                point.stage,
                seed,
                self.windows,
                self.adaptive,
                prev,
                self.tier_slices,
            )
            _scatter_delta_tokens(self.token_buffer, prev, curr, delta)
            prev = curr
            cur_off = point.end_offset
            parsed_now += 1
        self.window_slices = prev
        self.parsed_stage = stage
        self.parsed_offset = cur_off
        return parsed_now


class _SFDisplayAccelerator:
    """Decoupled BF16 + torch.compile display runtime with guaranteed zero Base-Anchor drift.

    Reference-critical modules (temporal_prior, foundation.bottleneck, motion_fusion) stay in
    untouched FP32+autocast so Base-Anchor next_ref SHA-256 digests remain bit-exact with
    pre-encoded VOD assets and unmodified encoders. Only display-only reconstruction modules
    (foundation decoder_blocks/final_norm/final_linear and SeamlessDetailDecoder) are cast to
    pure BF16 and compiled with dual static/dynamic bucket specializations + sparse Stage-B.
    """

    def __init__(self, backend: SFAdapTokBackend, model: Any):
        torch = backend.torch
        self.torch = torch
        self.backend = backend
        self.model = model
        self.config = backend.model_config

        # Cast display-only weights to pure BF16; never touch temporal_prior / bottleneck / motion_fusion.
        for name, child in model.foundation.named_children():
            if name in ("decoder_blocks", "final_norm", "final_linear"):
                child.to(dtype=torch.bfloat16)
        model.foundation.decoder_latent_pe.data = model.foundation.decoder_latent_pe.data.to(torch.bfloat16)
        model.foundation.decoder_patch_query_embed.data = (
            model.foundation.decoder_patch_query_embed.data.to(torch.bfloat16)
        )
        model.foundation.decoder_patch_query_token_type_embed.data = (
            model.foundation.decoder_patch_query_token_type_embed.data.to(torch.bfloat16)
        )
        model.decoder.to(dtype=torch.bfloat16)
        for mod in model.foundation.decoder_blocks.modules():
            if hasattr(mod, "_merged_cache"):
                mod._merged_cache = None

        # Dual bucket specialization using distinct wrapper functions so their TorchDynamo
        # __code__ caches never collide or evict each other:
        # - static path for uniform tiers (S1: [M, 16], S5-S7: [M, 256]) -> full static Inductor tuning
        # - dynamic path for adaptive mixed-length buckets (S2-S4) -> quantized batch sizes, zero plan misses
        def _run_bucket_static(z_lat: Any) -> Any:
            return model.foundation._decode_bucket(z_lat)

        def _run_bucket_dyn(z_lat: Any) -> Any:
            return model.foundation._decode_bucket(z_lat)

        self._bucket_static = torch.compile(_run_bucket_static, mode="default")
        self._bucket_dyn = torch.compile(_run_bucket_dyn, dynamic=True, mode="default")

        def _det_no_b(rgb_base: Any, win_dec_a: Any, counts: Any, prior_f8: Any, h: int, w: int, frames: int) -> Any:
            return model.decoder(rgb_base, win_dec_a, None, counts, prior_f8, (h, w), frames)

        def _det_with_b(
            rgb_base: Any, win_dec_a: Any, delta_f8_win: Any, counts: Any, prior_f8: Any, h: int, w: int, frames: int,
        ) -> Any:
            return model.decoder(rgb_base, win_dec_a, delta_f8_win, counts, prior_f8, (h, w), frames)

        self._det_no_b = torch.compile(_det_no_b, mode="default")
        self._det_with_b = torch.compile(_det_with_b, mode="default")
        self._warmed_sizes: set[tuple[int, int]] = set()

    _DYN_BATCH_BUCKETS = (4, 16, 32, 64, 100, 135)

    def _run_dyn_bucket(self, sub: Any) -> Any:
        torch = self.torch
        orig_b = sub.size(0)
        pad_b = next((b for b in self._DYN_BATCH_BUCKETS if b >= orig_b), orig_b)
        if pad_b > orig_b:
            # Zero-pad batch dimension to a quantized bucket size so cuBLASLt/Triton never
            # incurs ~95ms first-seen plan selection on arbitrary per-chunk window counts.
            pad = sub.new_zeros((pad_b - orig_b, sub.size(1), sub.size(2)))
            sub_in = torch.cat((sub, pad), dim=0).contiguous()
        else:
            sub_in = sub.contiguous()
        torch._dynamo.mark_dynamic(sub_in, 0)
        torch._dynamo.mark_dynamic(sub_in, 1)
        out = self._bucket_dyn(sub_in)
        return out[:orig_b]

    def warmup(self, height: int, width: int, frames: int = WINDOW_FRAMES) -> None:
        key = (height, width)
        if key in self._warmed_sizes:
            return
        torch = self.torch
        c = self.config
        gh, gw = c.window_grid((height, width))
        bm = gh * gw
        h8, w8 = gh * c.f8_window_size, gw * c.f8_window_size
        dev = self.backend.device
        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            # Warm static uniform buckets (S1:16, S5-S7:256).
            for k in (SLICE_TOKENS, c.foundation_tokens_per_window):
                _ = self._bucket_static(torch.zeros((bm, k, c.vit_dim), device=dev, dtype=torch.bfloat16))
            # Warm every quantized dynamic batch bucket across primary Stage-A token lengths
            # so cuBLASLt/Triton plan caches are 100% hot before streaming starts.
            dyn_batches = tuple(b for b in self._DYN_BATCH_BUCKETS if b <= bm)
            if bm not in dyn_batches:
                dyn_batches = (*dyn_batches, bm)
            for b_sub in dyn_batches:
                for k_sub in range(SLICE_TOKENS, c.foundation_tokens_per_window + 1, SLICE_TOKENS):
                    _ = self._run_dyn_bucket(torch.zeros((b_sub, k_sub, c.vit_dim), device=dev, dtype=torch.bfloat16))
            # Warm SeamlessDetailDecoder for both Stage-A-only and Stage-B, and both intra (prior=None) and inter.
            win_dec = torch.zeros((bm, c.patches_per_window, c.vit_dim), device=dev, dtype=torch.bfloat16)
            rgb_base = self.model.foundation.unpatchify_windows(win_dec, 1, gh, gw)
            counts_a = torch.full((bm,), SLICE_TOKENS, device=dev, dtype=torch.int64)
            counts_b = torch.full((bm,), c.max_tokens_per_window, device=dev, dtype=torch.int64)
            delta_b = torch.zeros((bm, c.width_f8, 2, c.f8_window_size, c.f8_window_size), device=dev, dtype=torch.bfloat16)
            prior_t = torch.zeros((1, c.width_f8, h8, w8), device=dev, dtype=torch.bfloat16)
            for prior in (None, prior_t):
                _ = self._det_no_b(rgb_base, win_dec, counts_a, prior, height, width, frames)
                _ = self._det_with_b(rgb_base, win_dec, delta_b, counts_b, prior, height, width, frames)
        self.backend.synchronize()
        self._warmed_sizes.add(key)

    def reconstruct(
        self,
        vals_a: Any,
        vals_b: Any,
        counts: Any,
        prior_f8: Any,
        output_size: tuple[int, int],
        frames: int,
        batch: int,
    ) -> Any:
        torch = self.torch
        c = self.config
        gh, gw = c.window_grid(output_size)
        k_f = c.foundation_tokens_per_window
        counts_a = counts.clamp(0, k_f)
        with torch.autocast("cuda", enabled=False):
            va = vals_a.to(torch.bfloat16)
            bm, k_max, d = va.shape
            clamped = counts_a.clamp(0, k_max)
            uniq_vals = clamped.unique()
            if uniq_vals.numel() == 1:
                k = int(uniq_vals[0].item())
                if k <= 0:
                    win_dec_a = va.new_zeros((bm, c.patches_per_window, d))
                elif k in (SLICE_TOKENS, k_f):
                    win_dec_a = self._bucket_static(va[:, :k].contiguous())
                else:
                    win_dec_a = self._run_dyn_bucket(va[:, :k])
            else:
                win_dec_a = va.new_zeros((bm, c.patches_per_window, d))
                for uq in uniq_vals:
                    k = int(uq.item())
                    if k <= 0:
                        continue
                    idx = torch.nonzero(clamped == uq, as_tuple=True)[0]
                    win_dec_a[idx] = self._run_dyn_bucket(va.index_select(0, idx)[:, :k])
            rgb_base = self.model.foundation.unpatchify_windows(win_dec_a, batch, gh, gw)
            counts_b = (counts - k_f).clamp_min(0)
            if vals_b is not None and int(counts_b.max().item()) > 0:
                # Keep fixed full-window batch shape (bm=135, ~1.5ms) to avoid per-chunk cuDNN retuning on S6.
                delta_f8_win = self.model.stage_b.decode(vals_b, counts_b, torch.bfloat16).contiguous()
                return self._det_with_b(
                    rgb_base, win_dec_a, delta_f8_win, counts, prior_f8, output_size[0], output_size[1], frames,
                )
            return self._det_no_b(
                rgb_base, win_dec_a, counts, prior_f8, output_size[0], output_size[1], frames,
            )


class SFAdapTokDecoder:
    def __init__(self, backend: SFAdapTokBackend, *, fast_decode: bool | None = None):
        self.backend = backend
        self.model = backend.load_model()
        self.committed_state: Any = None
        self.committed_key: ReferenceDependency | None = None
        self._entry_refs: dict[int, Any] = {}
        self._committed_units: set[int] = set()
        self._sessions: dict[int, SFDecodeSession] = {}
        self.last_parsed_layers: int = 0
        self.last_reused_reference: bool = False
        self._accelerator: _SFDisplayAccelerator | None = None
        use_fast = backend.fast_decode if fast_decode is None else bool(fast_decode)
        if use_fast:
            self.enable_fast_decode()

    def enable_fast_decode(self, *, warmup_hw: tuple[int, int] | None = None) -> None:
        if self._accelerator is None and self.backend.device.type == "cuda" and hasattr(self.model, "_reconstruct_from_values"):
            self._accelerator = _SFDisplayAccelerator(self.backend, self.model)
        if self._accelerator is not None and warmup_hw is not None:
            self._accelerator.warmup(warmup_hw[0], warmup_hw[1])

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

    def _get_or_create_session(self, d: UnitDescriptor) -> SFDecodeSession:
        session = self._sessions.get(d.unit_id)
        if session is not None:
            return session
        b = self.backend
        windows = b.model_config.num_windows((d.height, d.width))
        header = _stream_header(
            d.width, d.height, d.valid_frames, b.adaptive, windows, d.is_intra,
            tiers=d.full_stage,
        )
        max_slices = int(b.tier_slices[d.full_stage - 1]) if d.full_stage <= len(b.tier_slices) else MAX_SLICES
        buf_cols = max(max_slices, MAX_SLICES if d.full_stage > b.stage_a_max_stage else max_slices) * SLICE_TOKENS
        session = SFDecodeSession(
            unit_id=d.unit_id,
            windows=windows,
            width=d.width,
            height=d.height,
            valid_frames=d.valid_frames,
            adaptive=b.adaptive,
            intra=d.is_intra,
            total_tiers=d.full_stage,
            header=header,
            header_crc=crc32(header),
            entry_ref=self._entry_state(d),
            token_buffer=np.zeros((windows, buf_cols), dtype=np.uint16),
            window_slices=np.zeros(windows, dtype=np.int64),
            tier_slices=b.tier_slices,
        )
        self._sessions[d.unit_id] = session
        return session

    def _work_dtype(self) -> Any:
        b = self.backend
        if b.device.type == "cuda":
            return b.torch.bfloat16
        return self.model.stem.down4.project.weight.dtype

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
        prior_f8, next_state = self._compute_prior_and_ref(d, win_tokens, entry, cached_prior=None)
        _ = prior_f8
        return next_state

    def _compute_prior_and_ref(
        self, d: UnitDescriptor, win_tokens: NDArray[np.uint16], entry: Any, *,
        cached_prior: Any | None = None,
    ) -> tuple[Any, Any]:
        b = self.backend
        c = b.model_config
        gh, gw = c.window_grid((d.height, d.width))
        work_dtype = self._work_dtype()
        prior_f8 = (
            cached_prior
            if cached_prior is not None
            else self.model.temporal_prior(
                entry.base_ref, (gh * c.f8_window_size, gw * c.f8_window_size), work_dtype,
            )
        )
        codes_base = b.torch.from_numpy(win_tokens[:, :SLICE_TOKENS].view(np.int16)).to(
            device=b.device, dtype=b.torch.int32,
        )
        vals_base = self.model.foundation.bottleneck.dequantize(codes_base).to(work_dtype)
        next_ref = self.model._locked_next_ref(vals_base, 1, gh, gw, prior_f8, entry.base_ref)
        return prior_f8, b.sf.StreamState(next_ref)

    def commit_reference(self, session: SFDecodeSession, d: UnitDescriptor) -> Any:
        """Commit Base-Anchor reference from Stage-1 tokens and cache temporal prior + base state."""
        if session.reference_committed and session.cached_base_state is not None:
            self.last_reused_reference = True
            return session.cached_base_state
        self.last_reused_reference = False
        prior_f8, next_state = self._compute_prior_and_ref(
            d, session.token_buffer, session.entry_ref, cached_prior=session.cached_prior,
        )
        session.cached_prior = prior_f8
        session.cached_base_state = next_state
        session.reference_committed = True
        return next_state

    def render_latest(
        self, session: SFDecodeSession, d: UnitDescriptor, host_output: NDArray | None,
    ) -> tuple[Any, Any]:
        """Reconstruct display frames from the highest parsed prefix, reusing prior & Base-Anchor."""
        b = self.backend
        torch = b.torch
        c = b.model_config
        max_toks = int(session.window_slices.max(axis=0)) * SLICE_TOKENS
        win_tokens = session.token_buffer[:, :max_toks]

        # Direct zero-pack/unpack path on upstream SFAdapTok (bit-exact with decode_block).
        if hasattr(self.model, "_reconstruct_from_values") and hasattr(c, "foundation_tokens_per_window"):
            gh, gw = c.window_grid((d.height, d.width))
            work_dtype = self._work_dtype()
            win_codes = torch.from_numpy(win_tokens.view(np.int16)).to(device=b.device, dtype=torch.int32)
            counts = torch.from_numpy(session.window_slices * SLICE_TOKENS).to(device=b.device, dtype=torch.int64)
            if session.cached_prior is not None:
                prior_f8 = session.cached_prior
            else:
                prior_f8 = self.model.temporal_prior(
                    session.entry_ref.base_ref, (gh * c.f8_window_size, gw * c.f8_window_size), work_dtype,
                )
                session.cached_prior = prior_f8
            k_f = c.foundation_tokens_per_window
            k_a_pad = min(win_codes.size(1), k_f)
            vals_a = self.model.foundation.bottleneck.dequantize(win_codes[:, :k_a_pad]).to(work_dtype)
            if session.reference_committed and session.cached_base_state is not None:
                self.last_reused_reference = True
                next_state = session.cached_base_state
            else:
                self.last_reused_reference = False
                next_ref = self.model._locked_next_ref(
                    vals_a[:, : c.base_tokens_per_window], 1, gh, gw, prior_f8, session.entry_ref.base_ref,
                )
                next_state = b.sf.StreamState(next_ref)
                session.cached_base_state = next_state
                session.reference_committed = True
            if win_codes.size(1) > k_f and int((counts - k_f).max().item()) > 0:
                vals_b = self.model.stage_b.dequantize_codes(win_codes[:, k_f:]).to(work_dtype)
            else:
                vals_b = None
            if self._accelerator is not None:
                rec = self._accelerator.reconstruct(
                    vals_a, vals_b, counts, prior_f8, (d.height, d.width), d.valid_frames, 1,
                )
            else:
                rec = self.model._reconstruct_from_values(
                    vals_a, vals_b, counts, prior_f8, (d.height, d.width), d.valid_frames, 1,
                )
            rgb = rec[0].transpose(0, 1).float().clamp(0.0, 1.0).contiguous()
            session.rendered_stage = session.parsed_stage
            if host_output is not None:
                torch.from_numpy(host_output).copy_(rgb, non_blocking=True)
                return None, next_state
            return rgb, next_state

        # Fallback path for lightweight unit-test mock models implementing only decode_block.
        packet = self._build_packet(d, win_tokens, session.window_slices)
        decoded = self.model.decode_block(packet, cache=session.entry_ref)
        if session.reference_committed and session.cached_base_state is not None:
            self.last_reused_reference = True
            next_state = session.cached_base_state
        else:
            self.last_reused_reference = False
            next_state = decoded.cache
            session.cached_base_state = next_state
            session.reference_committed = True
        rgb = decoded.reconstruction[0].transpose(0, 1).float().clamp(0.0, 1.0).contiguous()
        session.rendered_stage = session.parsed_stage
        if host_output is not None:
            torch.from_numpy(host_output).copy_(rgb, non_blocking=True)
            return None, next_state
        return rgb, next_state

    def decode_fragment(self, descriptor: UnitDescriptor, offset: int, payload: bytes,
                        stage: int, *, render: bool = True,
                        host_output: NDArray | None = None) -> DecodeResult:
        b = self.backend
        if descriptor.codec != self.backend.identity or not stage or stage > descriptor.full_stage:
            raise ValueError("SF-AdapTok decodes a complete legal SFT1 byte prefix")
        began = time.perf_counter()
        session = self._get_or_create_session(descriptor)
        self.last_parsed_layers = session.append_prefix(payload, descriptor.prefixes[:stage], offset=offset)
        unpacked = time.perf_counter()
        with b.torch.inference_mode(), b.autocast_context():
            if not render:
                rgb = None
                next_state = self.commit_reference(session, descriptor)
            else:
                rgb, next_state = self.render_latest(session, descriptor, host_output)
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
        self._sessions.pop(unit_id, None)
        self._committed_units.discard(unit_id)

    def reset(self) -> None:
        self.committed_state = None
        self.committed_key = None
        self._entry_refs = {}
        self._sessions = {}
        self._committed_units = set()
        self.last_parsed_layers = 0
        self.last_reused_reference = False

    def close(self) -> None:
        self.reset()
        self.model = None
