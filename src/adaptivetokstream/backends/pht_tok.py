"""Ordered LD and HT-S with unchanged PHT2 rANS records, fixed reference cuts, and optional DREC."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

from numpy.typing import NDArray

from ..drec.packer import install_drec_proxies
from ..drec.spec import DrecSpec, load_drec_spec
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
from .upstream import ORDERED, read_json, upstream_import, verify_hash


def _drec_native_id(base_id: bytes, spec_sha256: str) -> bytes:
    return hashlib.sha256(b"DREC-V1/" + base_id + b"/" + spec_sha256.encode()).digest()[:8]


class PHTTokBackend(PredictiveRuntime):
    def __init__(self, name: str, variant: str, capabilities: CodecCapabilities,
                 checkpoint: Path, device: str):
        super().__init__("ordered", device)
        self.name = name
        self.mode_name = name.removeprefix("pht_")
        self.use_drec = variant.endswith("-drec")
        base_variant = variant.removesuffix("-drec")
        self.drec_spec: DrecSpec | None = load_drec_spec() if self.use_drec else None
        self.capabilities = capabilities
        api = upstream_import("pht_tok.api")
        self.color = upstream_import("third_party.DCVC.src.utils.transforms")
        self.codec = upstream_import("pht_tok.codec")
        self.stream = upstream_import("pht_tok.bitstream")
        self.networks = upstream_import("baselines.dcvc_uf.native").NativeNetworks
        self.to_yuv = api.centered_yuv
        self.mode = api.PHTTok._mode(self.mode_name, capabilities.layers)
        manifest = read_json(self.root / "results/pht_tok/ordered/checkpoint_manifest.json")
        video = f"cvpr2026_video_{self.mode_name}.pth.tar"
        self.weights = weight_directory(checkpoint, video)
        lock = manifest["bundles"][base_variant]["files"]
        self.hashes = tuple(verify_hash(self.weights / file, lock[file]["sha256"])
                            for file in ("cvpr2026_image.pth.tar", video))
        settings = api.official_settings()
        self.reset_interval = settings["reset_interval"]
        self.skip = settings["skip_threshold"]
        base_id = self.codec.model_identifier(self.weights, self.skip, self.mode_name)
        if self.drec_spec is not None:
            self.native_id = _drec_native_id(base_id, self.drec_spec.spec_sha256)
            profile = (f"pht2-l{self.mode.layers}-r{capabilities.reference_stage}"
                       f"-s{self.skip}-drec-{self.drec_spec.spec_sha256[:12]}")
        else:
            self.native_id = base_id
            profile = f"pht2-l{self.mode.layers}-r{capabilities.reference_stage}-s{self.skip}"
        self.identity = CodecIdentity(name, variant, ORDERED, self.hashes, profile)

    def _peer(self, kind: Any) -> Any:
        networks = self.load_networks(self.networks, self.weights, self.mode_name, self.skip)
        with self.torch.cuda.device(self.device):
            if self.drec_spec is not None:
                install_drec_proxies(
                    networks, self.hashes[0], self.hashes[1],
                    self.mode_name, self.skip, self.drec_spec,
                )
            return kind(networks, self.native_id, backend=self.mode_name)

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
        self.peer = backend._peer(backend.codec.PHTEncoder)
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
        self.peer = backend._peer(backend.codec.PHTDecoder)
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
