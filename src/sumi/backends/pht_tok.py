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
        local_manifest: dict[str, Any] | None = None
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
        self.band_interleaved: int = 0
        if drec_spec_path.is_file():
            drec_spec_mod = upstream_import("pht_tok.drec.spec")
            orig_load_drec_spec = drec_spec_mod.load_drec_spec
            local_drec_spec = orig_load_drec_spec(drec_spec_path)
            if self.mode_name == "ld":
                active_ld_sha = (
                    local_manifest.get("files", {}).get("ld", {}).get("sha256")
                    if isinstance(local_manifest, dict)
                    else None
                )
                target_model = (
                    local_drec_spec.models.get(active_ld_sha)
                    if isinstance(active_ld_sha, str)
                    else None
                )
                candidates = (
                    [target_model]
                    if target_model is not None
                    else [m for m in local_drec_spec.models.values() if m.kind.endswith("ld")]
                )
                for m in candidates:
                    bi_val = int(m.activation_bits.get("band_interleaved", 0))
                    if bi_val != 0:
                        self.band_interleaved = bi_val
            if self.precision == "drec":
                drec_spec_mod.load_drec_spec = (
                    lambda path=None, _s=local_drec_spec, _orig=orig_load_drec_spec: _s if path is None else _orig(path)
                )
                if self.band_interleaved:
                    packer_mod: Any = upstream_import("pht_tok.drec.packer")
                    if not getattr(packer_mod.pack_dmc_ld_drec, "_bi_wrapped", False):
                        _orig_pack_ld = packer_mod.pack_dmc_ld_drec

                        def _pack_ld_with_bi(sd: Any, spec: Any, skip_th: float, dev: Any) -> Any:
                            tensors, ints = _orig_pack_ld(sd, spec, skip_th, dev)
                            bi_val = int(spec.activation_bits.get("band_interleaved", 0))
                            if bi_val != 0:
                                ints["band_interleaved"] = bi_val
                            return tensors, ints

                        _pack_ld_with_bi._bi_wrapped = True  # type: ignore[attr-defined]
                        packer_mod.pack_dmc_ld_drec = _pack_ld_with_bi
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


def _attach_layout_cache(
    peer: Any,
    cache: dict[tuple[int, int], Any],
    *,
    band_interleaved: int = 0,
    torch_mod: Any = None,
) -> None:
    """Reuse stateless resolution-keyed PHT Layout across reset() calls to avoid Frame-0 stalls."""
    import numpy as np

    codec_mod = upstream_import("pht_tok.codec")
    layout_cls = codec_mod.Layout
    ref_key_cls = codec_mod.ReferenceKey
    bi_order = (0, 4, 1, 5, 2, 6, 3, 7)

    def _patch_bi_layout(layout: Any) -> None:
        assert torch_mod is not None
        bi_mode = int(band_interleaved)

        def _bi_layer_order(layers: int) -> tuple[Any, Any]:
            if layers != 8:
                raise ValueError("band_interleaved layout requires layers=8")
            key = ("bi", bi_mode, layers)
            cached = layout._layer_orders.get(key)
            if cached is not None:
                return cached
            order_np, bounds_np = layout.plan.flat_order(layers)
            grp = [order_np[bounds_np[i] : bounds_np[i + 1]] for i in range(8)]
            if bi_mode == 2:
                # BI-Split-L8: S1/S2=M0/M1 [0..7] (r=2), S3/S4=M0/M1 [8..15] (r=4 = exact BI-v1 B0),
                # S5/S6=M0/M1 [16..31] (B1), S7/S8=M0/M1 [32..63] (B2+B3).
                g0, g4 = grp[0], grp[4]
                g0_c = (g0 % layout.channels) % 64
                g4_c = (g4 % layout.channels) % 64
                slices = [
                    g0[g0_c < 8],
                    g4[g4_c < 8],
                    g0[(g0_c >= 8) & (g0_c < 16)],
                    g4[(g4_c >= 8) & (g4_c < 16)],
                    grp[1],
                    grp[5],
                    np.concatenate([grp[2], grp[3]]),
                    np.concatenate([grp[6], grp[7]]),
                ]
            else:
                slices = [grp[i] for i in bi_order]
            bi_order_np = np.concatenate(slices)
            bi_bounds_np = np.array([0, *np.cumsum([len(s) for s in slices])], dtype=np.int64)
            order_gpu = torch_mod.from_numpy(bi_order_np).to(device=layout.device, dtype=torch_mod.int64)
            bounds_gpu = torch_mod.from_numpy(bi_bounds_np).to(device=layout.device, dtype=torch_mod.int64)
            cached = (order_gpu, bounds_gpu)
            layout._layer_orders[key] = cached
            return cached

        def _bi_spatial_mask(layers: int, k_ref: int) -> Any:
            if layers != 8:
                raise ValueError("band_interleaved layout requires layers=8")
            key = ("bi", bi_mode, layers, k_ref)
            cached = layout._spatial_masks.get(key)
            if cached is not None:
                return cached
            ch_idx = torch_mod.arange(layout.channels, device=layout.device).view(1, layout.channels, 1, 1)
            ch64 = ch_idx % 64
            acc = torch_mod.zeros_like(layout.masks[0], dtype=torch_mod.float16)
            if bi_mode == 2:
                stage_specs = (
                    (0, ch64 < 8),
                    (1, ch64 < 8),
                    (0, (ch64 >= 8) & (ch64 < 16)),
                    (1, (ch64 >= 8) & (ch64 < 16)),
                    (0, (ch64 >= 16) & (ch64 < 32)),
                    (1, (ch64 >= 16) & (ch64 < 32)),
                    (0, ch64 >= 32),
                    (1, ch64 >= 32),
                )
                for st in range(k_ref):
                    m_idx, ch_m = stage_specs[st]
                    acc = acc + (layout.masks[m_idx] & ch_m).to(torch_mod.float16)
            else:
                band_of_ch = ch64 // 16
                for st in range(k_ref):
                    m_idx, b_idx = divmod(bi_order[st], 4)
                    acc = acc + (layout.masks[m_idx] & (band_of_ch == b_idx)).to(torch_mod.float16)
            cached = acc.contiguous(memory_format=torch_mod.channels_last)
            layout._spatial_masks[key] = cached
            return cached

        layout.layer_order = _bi_layer_order
        layout.spatial_mask = _bi_spatial_mask

    def _install_cached(header: Any, reconstructed: Any) -> None:
        peer.adapter.initialize(reconstructed)
        peer.key = ref_key_cls(header.chunk_id, header.reference_version, header.height, header.width)
        dims = (header.height, header.width)
        layout = cache.get(dims)
        if layout is None:
            layout = layout_cls(peer.adapter)
            if band_interleaved:
                _patch_bi_layout(layout)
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
        if backend.band_interleaved and hasattr(self.peer.adapter.proxy, "set_band_interleaved"):
            self.peer.adapter.proxy.set_band_interleaved(int(backend.band_interleaved))
        self._layout_cache: dict[tuple[int, int], Any] = {}
        _attach_layout_cache(
            self.peer, self._layout_cache,
            band_interleaved=backend.band_interleaved,
            torch_mod=backend.torch,
        )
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
            rgb = b.torch.from_numpy(frames.frames).to(b.device).float().div_(255)
            yuv = b.to_yuv(rgb, len(frames.frame_ids), b.device)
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
        if backend.band_interleaved and hasattr(self.peer.adapter.proxy, "set_band_interleaved"):
            self.peer.adapter.proxy.set_band_interleaved(int(backend.band_interleaved))
        self._layout_cache: dict[tuple[int, int], Any] = {}
        _attach_layout_cache(
            self.peer, self._layout_cache,
            band_interleaved=backend.band_interleaved,
            torch_mod=backend.torch,
        )
        self._install_fast_display_suffix()
        self.active: UnitDescriptor | None = None
        self._pending_async_predecode = False

    def _install_fast_display_suffix(self) -> None:
        """Use the FP16 TensorCore display-only suffix decoder when rendering k > k_ref.

        Leaves INT16 DREC reference buffers (m_memory, m_feature_p, m_feature_i)
        completely untouched (bit-exact zero drift) while cutting extra suffix GPU
        latency from ~4.1 ms (second INT16 decoder) to <0.8 ms (FP16 TensorCore).
        """
        adapter = self.peer.adapter
        if self.backend.mode_name == "ld" and hasattr(adapter.proxy, "pht_render_display"):
            orig_render = adapter.render

            def _fast_display_render(header: Any, stage: int, residuals: Any, *, display: bool) -> list[Any]:
                if display and stage > header.k_ref:
                    return [adapter.proxy.pht_render_display(residuals, header.qp, stage, header.mode.layers)]
                return orig_render(header, stage, residuals, display=display)

            adapter.render = _fast_display_render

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

    def _flush_async_predecode(self) -> None:
        if self._pending_async_predecode:
            self.lane.stream.synchronize()
            self._pending_async_predecode = False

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
            if render or session.reference_committed:
                rgb = b.color.ycbcr2rgb(b.torch.cat(session.reconstruct()) + 0.5).float() if render else None
                self.lane.stream.synchronize()
                self._pending_async_predecode = False
                completed = time.perf_counter()
                rgb = self.lane.output(rgb, host_output)
            else:
                # Zero-sync Pass-1 pre-decode (stage < k_ref, render=False): keep GPU extract_context
                # + index_put_ running asynchronously on self.lane.stream while the receiver ingests
                # S2..S8 packets and runs Pass-2 CPU entropy decode on the disjoint host slice.
                rgb = None
                self._pending_async_predecode = True
                completed = parsed
        cost = DecodeCost((time.perf_counter() - began) * 1000, (parsed - began) * 1000,
                          (completed - parsed) * 1000, native_ms=(completed - began) * 1000)
        return DecodeResult(descriptor.unit_id, stage, rgb, session.reference_committed, cost)

    def _append(self, descriptor: UnitDescriptor, offset: int, payload: bytes) -> Any:
        if offset == 0:
            self._flush_async_predecode()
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
            self._flush_async_predecode()
            self.active = self.peer.session = None

    def reset(self) -> None:
        self._flush_async_predecode()
        self.active = self.peer.session = self.peer.key = self.peer.layout = None

    def close(self) -> None:
        self._flush_async_predecode()
        self._layout_cache.clear()
        self.active = self.peer = None
