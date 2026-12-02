"""Ordered LD and HT-S delegating FP16/DREC codec execution to upstream `pht_tok`."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from numpy.typing import NDArray

from .contracts import (
    CodecCapabilities,
    CodecIdentity,
    DecodeCost,
    DecodeResult,
    EncodedUnit,
    FrameBatch,
    PrefixPoint,
    UnitDecoder,
    UnitDescriptor,
    make_unit,
)
from .predictive import CudaLane, PredictiveRuntime, PredictiveTimeline, weight_directory
from .upstream import ORDERED, upstream_import


class PHTTokBackend(PredictiveRuntime):
    def __init__(self, name: str, variant: str, capabilities: CodecCapabilities,
                 checkpoint: Path, device: str):
        super().__init__("ordered", device)
        self.name = name
        self.mode_name = name.removeprefix("pht_")
        self.precision = "drec" if variant.endswith("-drec") else "fp16"
        base_variant = variant.removesuffix("-drec")
        self.capabilities = capabilities
        api = upstream_import("pht_tok.api")
        config = upstream_import("pht_tok.config")
        self.stream = upstream_import("pht_tok.bitstream")
        self.color = upstream_import("third_party.DCVC.src.utils.transforms")
        self.to_yuv = api.centered_yuv
        profile_name = {"a3": "psnr", "a4": "perceptual"}[base_variant]
        filenames = config.checkpoint_filenames(self.mode_name)
        directory = weight_directory(checkpoint, filenames[1])
        settings = api.official_settings()
        self.reset_interval = settings["reset_interval"]
        self.skip = settings["skip_threshold"]
        self.endpoint = api.PHTTok(
            backend=self.mode_name,
            checkpoint=directory,
            device=str(self.device),
            mode="progressive",
            precision=self.precision,
            profile=profile_name,
            layers=capabilities.layers,
            reference_layers=capabilities.reference_stage,
        )
        self.mode = self.endpoint.mode
        self.weights = self.endpoint.weights
        self.hashes = self.endpoint.weight_hashes
        self.native_id = self.endpoint.model_id
        if self.endpoint.drec_spec is not None:
            profile = (
                f"pht2-l{self.mode.layers}-r{capabilities.reference_stage}"
                f"-s{self.skip}-drec-{self.endpoint.drec_spec.spec_sha256[:12]}"
            )
        else:
            profile = f"pht2-l{self.mode.layers}-r{capabilities.reference_stage}-s{self.skip}"
        self.identity = CodecIdentity(name, variant, ORDERED, self.hashes, profile)

    def create_encoder(self) -> PHTEncoder:
        return PHTEncoder(self)

    def create_decoder(self, *, isolated: bool = False) -> UnitDecoder:
        if isolated:
            from .registry import BackendConfig
            from .worker import IsolatedDecoder

            config = BackendConfig(self.name, self.identity.variant, self.capabilities.layers,
                                   self.capabilities.reference_stage, self.weights, str(self.device))
            return IsolatedDecoder(config)
        return PHTDecoder(self)


class PHTEncoder:
    def __init__(self, backend: PHTTokBackend):
        self.backend = backend
        self.lane = CudaLane(backend.torch, backend.device)
        self.peer = backend.endpoint.create_pht_encoder()
        self.timeline = PredictiveTimeline(backend.capabilities, backend.reset_interval)

    def encode(self, frames: FrameBatch, *, qp: int | None = None,
               force_intra: bool = False) -> EncodedUnit:
        intra, reset, version, parent = self.timeline.plan(frames, qp, force_intra)
        b = self.backend
        start = frames.frame_ids[0]
        reference = 1 if intra else b.capabilities.reference_stage
        with self.lane.activate():
            yuv = b.to_yuv(b.torch.from_numpy(frames.frames), len(frames.frame_ids), b.device)
            chunk = (self.peer.encode_intra(yuv, qp, start) if intra else
                     self.peer.encode_chunk_once(yuv, qp, start, reference, mode=b.mode, reset=reset))
            self.lane.stream.synchronize()
        points = tuple(PrefixPoint(s, end, b.stream.HEADER_BYTES + (s + int(not intra)) * b.stream.RECORD.size)
                       for s, end in enumerate(chunk.prefix_boundaries, 1))
        self.timeline.commit(frames, version, intra)
        return make_unit(frames, b.identity, chunk.data, points, qp=qp, parent=parent,
                         reference_stage=reference, reference_version=version)

    def reference_digest(self) -> str:
        return self.peer.adapter.reference.digest()

    def reset(self) -> None:
        self.timeline.reset()
        self.peer.key = self.peer.layout = None

    def close(self) -> None:
        self.peer = None


class PHTDecoder:
    def __init__(self, backend: PHTTokBackend):
        self.backend = backend
        self.lane = CudaLane(backend.torch, backend.device)
        self.peer = backend.endpoint.create_pht_decoder()
        self.active: UnitDescriptor | None = None

    def _check_header(self, d: UnitDescriptor, payload: bytes) -> None:
        b = self.backend
        header = b.stream.ChunkHeader.unpack(payload[:b.stream.HEADER_BYTES])
        parent = b.stream.NO_REFERENCE if d.dependency is None else d.dependency.unit_id
        actual = (header.chunk_id, header.parent_id, header.reference_version, header.height,
                  header.width, header.qp, header.valid_frames, header.k_ref, header.mode.is_intra)
        expected = (d.unit_id, parent, d.reference_version, d.height, d.width, d.qp,
                    d.valid_frames, d.reference_stage, d.is_intra)
        if actual != expected or (not d.is_intra and header.mode != b.mode):
            raise ValueError("Ordered header disagrees with the received unit descriptor")
        self.peer.check_header(header)

    def decode_fragment(self, descriptor: UnitDescriptor, offset: int, payload: bytes,
                        stage: int, *, render: bool = True,
                        host_output: NDArray | None = None) -> DecodeResult:
        b = self.backend
        if descriptor.codec != b.identity or not stage or offset + len(payload) != descriptor.end_offset(stage):
            raise ValueError("Ordered decode requires a matching legal byte prefix")
        began = time.perf_counter()
        with self.lane.activate():
            session = self._append(descriptor, offset, payload)
            if session.decode_new_layers() != stage or session.parser.buffer:
                raise ValueError("Ordered layer index disagrees with native record boundaries")
            parsed = time.perf_counter()
            rgb = b.color.ycbcr2rgb(b.torch.cat(session.reconstruct()) + 0.5).float() if render else None
            self.lane.stream.synchronize()
            completed = time.perf_counter()
            rgb = self.lane.output(rgb, host_output)
        cost = DecodeCost((time.perf_counter() - began) * 1000, (parsed - began) * 1000,
                          (completed - parsed) * 1000, native_ms=(completed - began) * 1000)
        return DecodeResult(descriptor.unit_id, stage, rgb, session.reference_committed, cost)

    def _append(self, descriptor: UnitDescriptor, offset: int, payload: bytes) -> Any:
        if offset == 0:
            self._check_header(descriptor, payload)
            self.peer.begin_chunk()
            self.active = descriptor
        if self.active != descriptor or self.peer.session is None:
            raise ValueError("Ordered enhancement targets a superseded native session")
        self.peer.session.append_bytes(payload, offset=offset)
        return self.peer.session

    def reference_digest(self) -> str:
        return self.peer.adapter.reference.digest()

    def retire(self, unit_id: int) -> None:
        if self.active is not None and self.active.unit_id == unit_id:
            self.active = self.peer.session = None

    def reset(self) -> None:
        self.active = self.peer.session = self.peer.key = self.peer.layout = None

    def close(self) -> None:
        self.active = self.peer = None
