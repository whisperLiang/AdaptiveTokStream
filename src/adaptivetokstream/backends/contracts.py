"""One native access unit, one immutable payload, and a table of legal cuts."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

MAX_UNIT_BYTES = 32 * 1024**2
MAX_FRAMES = 64
MAX_STAGE = 32
MAX_ID = 2**32 - 2


def require_int(value: int, low: int, high: int, name: str) -> None:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")


def require_digest(digest: str, length: int) -> None:
    if len(digest) != length or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError(f"expected a lowercase {length}-character hex digest")


def _timeline(frame_ids: tuple[int, ...], pts_us: tuple[int, ...]) -> None:
    if not isinstance(frame_ids, tuple) or not isinstance(pts_us, tuple):
        raise TypeError("frame IDs and PTS must be immutable tuples")
    require_int(len(frame_ids), 1, MAX_FRAMES, "valid frame count")
    if len(frame_ids) != len(pts_us):
        raise ValueError("frame IDs and PTS must have equal length")
    for index, (frame_id, pts) in enumerate(zip(frame_ids, pts_us, strict=True)):
        require_int(frame_id, 0, MAX_ID, "frame ID")
        require_int(pts, -(2**63), 2**63 - 1, "PTS")
        if frame_id != frame_ids[0] + index or (index and pts <= pts_us[index - 1]):
            raise ValueError("frame IDs must be consecutive and PTS must increase")


@dataclass(frozen=True, slots=True)
class CodecIdentity:
    backend: str
    variant: str
    upstream_commit: str
    weights_sha256: tuple[str, ...]
    bitstream_config: str

    def __post_init__(self) -> None:
        for name in (self.backend, self.variant, self.bitstream_config):
            if not isinstance(name, str) or not 1 <= len(name) <= 128:
                raise ValueError("codec identity fields require a nonempty name of at most 128 characters")
        require_digest(self.upstream_commit, 40)
        if not isinstance(self.weights_sha256, tuple) or not 1 <= len(self.weights_sha256) <= 4:
            raise ValueError("codec identity requires immutable hashes for the model files")
        for digest in self.weights_sha256:
            require_digest(digest, 64)


def _check_qp_candidates(candidates: tuple[int, ...]) -> None:
    if not isinstance(candidates, tuple):
        raise TypeError("QP candidates must be an immutable tuple")
    for qp in candidates:
        require_int(qp, 0, 63, "QP candidate")
    if len(set(candidates)) != len(candidates):
        raise ValueError("QP candidates must be unique")


@dataclass(frozen=True, slots=True)
class CodecCapabilities:
    frames_per_unit: int
    layers: int
    reference_stage: int = 0
    qp_candidates: tuple[int, ...] = ()
    incremental_entropy_decode: bool = False
    incremental_render: bool = False
    strict_byte_prefix: bool = True
    max_active_decode_sessions: int | None = None
    isolate_native_peers: bool = False
    intra_frames_per_unit: int = 1
    intra_layers: int = 1

    def __post_init__(self) -> None:
        require_int(self.frames_per_unit, 1, MAX_FRAMES, "frames per unit")
        require_int(self.layers, 1, MAX_STAGE, "layers")
        require_int(self.reference_stage, 0, self.layers, "reference stage")
        require_int(self.intra_frames_per_unit, 1, self.frames_per_unit, "intra frames per unit")
        require_int(self.intra_layers, 1, self.layers, "intra layers")
        _check_qp_candidates(self.qp_candidates)
        if self.max_active_decode_sessions is not None:
            require_int(self.max_active_decode_sessions, 1, MAX_FRAMES, "active decode sessions")

    @property
    def supports_qp(self) -> bool:
        return bool(self.qp_candidates)

    @property
    def default_qp(self) -> int | None:
        if not self.qp_candidates:
            return None
        return 32 if 32 in self.qp_candidates else self.qp_candidates[len(self.qp_candidates) // 2]

    @property
    def stateful_reference(self) -> bool:
        return self.reference_stage > 0

    @property
    def supports_intra_recovery(self) -> bool:
        return self.stateful_reference

    def effective_gop(self, gop_frames: int) -> int:
        if not self.stateful_reference or gop_frames == 0:
            return 0
        if gop_frames in (65, 129) and self.intra_frames_per_unit != 1:
            return gop_frames - 1
        return gop_frames

    def check_qp(self, qp: int | None) -> None:
        if qp is not None:
            require_int(qp, 0, 63, "QP")
        if self.supports_qp != (qp is not None):
            raise ValueError("supply a QP only for a backend with native QP support")

    def check_unit(self, descriptor: UnitDescriptor) -> None:
        intra = descriptor.is_intra and self.stateful_reference
        limit = self.intra_frames_per_unit if intra else self.frames_per_unit
        layers = self.intra_layers if intra else self.layers
        reference = min(self.reference_stage, layers) if intra else self.reference_stage
        if descriptor.valid_frames > limit:
            raise ValueError("unit exceeds the native frame count")
        valid_ref = (
            1 <= descriptor.reference_stage <= reference
            if (self.incremental_entropy_decode and not intra and reference > 1)
            else descriptor.reference_stage == reference
        )
        valid_layers = (
            reference <= descriptor.full_stage <= layers
            if (self.strict_byte_prefix and not self.supports_qp and layers > 1
                and descriptor.codec.backend == "sf_adaptok")
            else descriptor.full_stage == layers
        )
        if not valid_layers or not valid_ref:
            raise ValueError("unit layers or reference stage differ from the negotiated codec")
        self.check_qp(descriptor.qp)


@dataclass(frozen=True, slots=True)
class FrameBatch:
    frames: NDArray[np.uint8]
    frame_ids: tuple[int, ...]
    pts_us: tuple[int, ...]

    def __post_init__(self) -> None:
        _timeline(self.frame_ids, self.pts_us)
        if self.frames.ndim != 4 or self.frames.shape[:2] != (len(self.frame_ids), 3):
            raise ValueError("expected RGB frames in T,C,H,W layout")
        if self.frames.dtype != np.uint8:
            raise ValueError("source RGB frames must be unsigned eight-bit")
        require_int(self.height, 1, 8192, "height")
        require_int(self.width, 1, 8192, "width")

    @property
    def width(self) -> int:
        return self.frames.shape[3]

    @property
    def height(self) -> int:
        return self.frames.shape[2]


@dataclass(frozen=True, slots=True)
class PrefixPoint:
    stage: int
    end_offset: int
    container_bytes: int = 0

    def __post_init__(self) -> None:
        require_int(self.stage, 1, MAX_STAGE, "stage")
        require_int(self.end_offset, 1, MAX_UNIT_BYTES, "prefix offset")
        require_int(self.container_bytes, 0, self.end_offset, "container bytes")


@dataclass(frozen=True, slots=True)
class ReferenceDependency:
    unit_id: int
    version: int

    def __post_init__(self) -> None:
        require_int(self.unit_id, 0, MAX_ID, "reference unit ID")
        require_int(self.version, 0, MAX_ID, "reference version")


@dataclass(frozen=True, slots=True)
class UnitDescriptor:
    unit_id: int
    frame_ids: tuple[int, ...]
    pts_us: tuple[int, ...]
    width: int
    height: int
    codec: CodecIdentity
    prefixes: tuple[PrefixPoint, ...]
    qp: int | None = None
    reference_version: int | None = None
    reference_stage: int = 0
    is_intra: bool = True
    dependency: ReferenceDependency | None = None
    compact_ld: bool = False
    _offsets: tuple[int, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        require_int(self.unit_id, 0, MAX_ID, "unit ID")
        _timeline(self.frame_ids, self.pts_us)
        require_int(self.width, 1, 8192, "width")
        require_int(self.height, 1, 8192, "height")
        if not isinstance(self.codec, CodecIdentity) or type(self.is_intra) is not bool:
            raise ValueError("unit requires a codec identity and an explicit intra flag")
        self._validate_prefixes()
        self._validate_reference()
        if type(self.compact_ld) is not bool or self.compact_ld and (
            self.codec.backend != "pht_ld" or self.valid_frames != 1 or self.is_intra
            or self.full_stage != 8 or self.qp is None or not self.reference_stage
        ):
            raise ValueError("compact LD requires a predicted PHT-LD L8 unit")

    def _validate_prefixes(self) -> None:
        if not isinstance(self.prefixes, tuple) or not 1 <= len(self.prefixes) <= MAX_STAGE:
            raise ValueError("an immutable index of legal prefixes is required")
        prior_offset = prior_container = 0
        for stage, p in enumerate(self.prefixes, 1):
            if not isinstance(p, PrefixPoint) or p.stage != stage or p.end_offset <= prior_offset:
                raise ValueError("prefix stages and byte offsets must strictly increase")
            if not 0 <= p.container_bytes - prior_container <= p.end_offset - prior_offset:
                raise ValueError("invalid prefix container overhead")
            prior_offset, prior_container = p.end_offset, p.container_bytes
        object.__setattr__(self, "_offsets", (0, *(p.end_offset for p in self.prefixes)))

    def _validate_reference(self) -> None:
        if self.qp is not None:
            require_int(self.qp, 0, 63, "QP")
        require_int(self.reference_stage, 0, self.full_stage, "reference stage")
        if (self.reference_stage == 0) != (self.reference_version is None):
            raise ValueError("a reference stage requires a version")
        if self.reference_version is not None:
            require_int(self.reference_version, 0, MAX_ID, "reference version")
        if self.is_intra != (self.dependency is None):
            raise ValueError("predicted units require exactly one parent reference")
        if self.dependency is not None and (
            not isinstance(self.dependency, ReferenceDependency)
            or self.dependency.unit_id >= self.unit_id
            or self.dependency.version != self.reference_version
        ):
            raise ValueError("parent must precede the unit and match its reference version")

    @property
    def valid_frames(self) -> int:
        return len(self.frame_ids)

    @property
    def full_stage(self) -> int:
        return len(self.prefixes)

    @property
    def full_size(self) -> int:
        return self._offsets[-1]

    @property
    def key(self) -> ReferenceDependency | None:
        if self.reference_version is None:
            return None
        return ReferenceDependency(self.unit_id, self.reference_version)

    def end_offset(self, stage: int) -> int:
        require_int(stage, 0, self.full_stage, "stage")
        return self._offsets[stage]

    def stage_for_bytes(self, byte_count: int) -> int:
        require_int(byte_count, 0, self.full_size, "received byte count")
        return bisect_right(self._offsets, byte_count) - 1

    def container_bytes(self, stage: int) -> int:
        self.end_offset(stage)
        return self.prefixes[stage - 1].container_bytes if stage else 0


@dataclass(frozen=True, slots=True)
class EncodedUnit:
    descriptor: UnitDescriptor
    payload: bytes

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not isinstance(self.payload, bytes) or len(self.payload) != self.descriptor.full_size:
            raise ValueError("immutable payload length must equal the final legal prefix")

    def prefix(self, stage: int) -> bytes:
        return self.payload[:self.descriptor.end_offset(stage)]

    def delta(self, start_stage: int, target_stage: int) -> bytes:
        start = self.descriptor.end_offset(start_stage)
        end = self.descriptor.end_offset(target_stage)
        if start > end:
            raise ValueError("target precedes the existing prefix")
        return self.payload[start:end]

    def stage_for_bytes(self, byte_count: int) -> int:
        return self.descriptor.stage_for_bytes(byte_count)


@dataclass(frozen=True, slots=True)
class ReceiveResult:
    received_offset: int
    received_stage: int
    new_bytes: int
    duplicate_bytes: int = 0
    late_bytes: int = 0


@dataclass(frozen=True, slots=True)
class DecodeCost:
    elapsed_ms: float
    entropy_ms: float | None = None
    reconstruction_ms: float | None = None
    stitching_ms: float | None = None
    ipc_ms: float = 0.0
    ipc_bytes: int = 0
    shared_output_bytes: int = 0
    native_ms: float | None = None


@dataclass(frozen=True, slots=True)
class DecodeResult:
    unit_id: int
    stage: int
    frames: Any
    reference_committed: bool
    cost: DecodeCost


@dataclass(frozen=True, slots=True)
class QualityEstimate:
    utility: float
    decode_ms: float


class ProgressiveEncoder(Protocol):
    def encode(self, frames: FrameBatch, *, qp: int | None = None,
               force_intra: bool = False) -> EncodedUnit: ...
    def reset(self) -> None: ...
    def close(self) -> None: ...


class UnitDecoder(Protocol):
    """Native decode task. The shared receiver owns input buffering and scheduling."""

    def decode_fragment(self, descriptor: UnitDescriptor, offset: int, payload: bytes,
                        stage: int, *, render: bool = True) -> DecodeResult: ...
    def retire(self, unit_id: int) -> None: ...
    def reset(self) -> None: ...
    def close(self) -> None: ...


class ProgressiveBackend(Protocol):
    @property
    def identity(self) -> CodecIdentity: ...
    @property
    def capabilities(self) -> CodecCapabilities: ...
    def create_encoder(self) -> ProgressiveEncoder: ...
    def create_decoder(self, *, isolated: bool = False) -> UnitDecoder: ...


def make_unit(frames: FrameBatch, identity: CodecIdentity, payload: bytes,
              prefixes: tuple[PrefixPoint, ...], *, qp: int | None = None,
              reference_version: int | None = None, reference_stage: int = 0,
              parent: ReferenceDependency | None = None) -> EncodedUnit:
    descriptor = UnitDescriptor(
        frames.frame_ids[0], frames.frame_ids, frames.pts_us, frames.width, frames.height,
        identity, prefixes, qp, reference_version, reference_stage, parent is None, parent,
    )
    return EncodedUnit(descriptor, payload)
