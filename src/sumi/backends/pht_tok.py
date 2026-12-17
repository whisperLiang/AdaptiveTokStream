"""PHT-Tok-LD and PHT-Tok-HT-S delegating FP16/DREC codec execution to upstream `pht_tok`."""

from __future__ import annotations

import json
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
from .upstream import PHT_TOK, upstream_import


class PHTTokBackend(PredictiveRuntime):
    def __init__(self, name: str, variant: str, capabilities: CodecCapabilities,
                 checkpoint: Path, device: str):
        super().__init__("pht_tok", device)
        self.name = name
        self.mode_name = name.removeprefix("pht_")
        self.precision = variant
        self.capabilities = capabilities
        api = upstream_import("pht_tok.api")
        config = upstream_import("pht_tok.config")
        self.stream = upstream_import("pht_tok.bitstream")
        self.color = upstream_import("third_party.DCVC.src.utils.transforms")
        self.to_yuv = upstream_import("pht_tok.native.adapter").centered_yuv
        directory = weight_directory(checkpoint, config.CHECKPOINT_FILENAMES[self.mode_name])
        self.reset_interval = config.RESET_INTERVAL
        self.skip = config.SKIP_THRESHOLD
        manifest_path = directory / "manifest.json"
        orig_load_manifest = None
        if manifest_path.is_file():
            local_manifest = json.loads(manifest_path.read_bytes())
            if local_manifest.get("sealed") is False:
                header = local_manifest.get("schema_version"), local_manifest.get("method")
                files_map = local_manifest.get("files")
                if header != (1, "PHT-Tok") or not isinstance(files_map, dict):
                    raise ValueError(f"invalid PHT-Tok custom manifest: {manifest_path}")
                for role in ("image", self.mode_name):
                    config._validate_entry(
                        files_map.get(role, {}),
                        role,
                        config.CHECKPOINT_FILENAMES[role],
                        digest_required=True,
                    )
                orig_load_manifest = config.load_manifest
                config.load_manifest = lambda: local_manifest
        drec_spec_path = directory / "drec_spec_v1.json"
        drec_spec_mod = None
        orig_load_drec_spec = None
        if self.precision == "drec" and drec_spec_path.is_file():
            drec_spec_mod = upstream_import("pht_tok.drec.spec")
            orig_load_drec_spec = drec_spec_mod.load_drec_spec
            local_drec_spec = orig_load_drec_spec(drec_spec_path)
            drec_spec_mod.load_drec_spec = (
                lambda path=None, _s=local_drec_spec, _orig=orig_load_drec_spec: _s if path is None else _orig(path)
            )
        try:
            self.endpoint = api.PHTTok(
                backend=self.mode_name,
                checkpoint=directory,
                device=str(self.device),
                precision=self.precision,
                layers=capabilities.layers,
                reference_layers=capabilities.reference_stage,
            )
        finally:
            if orig_load_manifest is not None:
                config.load_manifest = orig_load_manifest
            if drec_spec_mod is not None and orig_load_drec_spec is not None:
                drec_spec_mod.load_drec_spec = orig_load_drec_spec
        self.mode = self.endpoint.mode
        self.weights = self.endpoint.weights
        self.hashes = self.endpoint.weight_hashes
        self.native_id = self.endpoint.model_id
        if self.endpoint.drec_spec is not None:
            bitstream_config = (
                f"pht2-l{self.mode.layers}-r{capabilities.reference_stage}"
                f"-s{self.skip}-drec-{self.endpoint.drec_spec.spec_sha256[:12]}"
            )
        else:
            bitstream_config = f"pht2-l{self.mode.layers}-r{capabilities.reference_stage}-s{self.skip}"
        self.identity = CodecIdentity(name, variant, PHT_TOK, self.hashes, bitstream_config)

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


def _attach_layout_cache(peer: Any, cache: dict[tuple[int, int], Any]) -> None:
    """Reuse stateless resolution-keyed PHT Layout across reset() calls to avoid Frame-0 stalls."""
    codec_mod = upstream_import("pht_tok.codec")
    layout_cls = codec_mod.Layout
    ref_key_cls = codec_mod.ReferenceKey

    def _install_cached(header: Any, reconstructed: Any) -> None:
        peer.adapter.initialize(reconstructed)
        peer.key = ref_key_cls(header.chunk_id, header.reference_version, header.height, header.width)
        dims = (header.height, header.width)
        layout = cache.get(dims)
        if layout is None:
            layout = layout_cls(peer.adapter)
            cache[dims] = layout
        else:
            layout.dense_gpu.zero_()
        peer.layout = layout

    peer.install = _install_cached


class PHTEncoder:
    supports_dynamic_reference = True

    def __init__(self, backend: PHTTokBackend):
        self.backend = backend
        self.lane = CudaLane(backend.torch, backend.device)
        self.peer = backend.endpoint.create_pht_encoder()
        self._layout_cache: dict[tuple[int, int], Any] = {}
        _attach_layout_cache(self.peer, self._layout_cache)
        self.timeline = PredictiveTimeline(backend.capabilities, backend.reset_interval)

    def encode(self, frames: FrameBatch, *, qp: int | None = None,
               force_intra: bool = False, reference_stage: int | None = None) -> EncodedUnit:
        intra, reset, version, parent = self.timeline.plan(frames, qp, force_intra)
        b = self.backend
        start = frames.frame_ids[0]
        default_ref = b.capabilities.reference_stage
        chosen_ref = default_ref if reference_stage is None else int(reference_stage)
        if not 1 <= chosen_ref <= default_ref:
            raise ValueError("per-unit reference_stage must lie in [1, capabilities.reference_stage]")
        reference = 1 if intra else chosen_ref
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
        self._layout_cache.clear()
        self.peer = None


class PHTDecoder:
    def __init__(self, backend: PHTTokBackend):
        self.backend = backend
        self.lane = CudaLane(backend.torch, backend.device)
        self.peer = backend.endpoint.create_pht_decoder()
        self._layout_cache: dict[tuple[int, int], Any] = {}
        _attach_layout_cache(self.peer, self._layout_cache)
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
            raise ValueError("PHT-Tok header disagrees with the received unit descriptor")
        self.peer.check_header(header)

    def decode_fragment(self, descriptor: UnitDescriptor, offset: int, payload: bytes,
                        stage: int, *, render: bool = True,
                        host_output: NDArray | None = None) -> DecodeResult:
        b = self.backend
        if descriptor.codec != b.identity or not stage or offset + len(payload) != descriptor.end_offset(stage):
            raise ValueError("PHT-Tok decode requires a matching legal byte prefix")
        began = time.perf_counter()
        with self.lane.activate():
            session = self._append(descriptor, offset, payload)
            if session.decode_new_layers() != stage or session.parser.buffer:
                raise ValueError("PHT-Tok layer index disagrees with native record boundaries")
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
            raise ValueError("PHT-Tok enhancement targets a superseded native session")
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
        self._layout_cache.clear()
        self.active = self.peer = None
