"""Stock official DCVC-UF (CP-AdapTok main) and upstream DREC Native DCVC-UF (pht_tok)."""

from __future__ import annotations

import importlib
import time
from functools import partial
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
from .upstream import MAIN, PHT_TOK, read_json, upstream_import, verify_hash

_DREC_VARIANTS = ("drec", "matched-drec")
_PHT_TOK_VARIANTS = ("fp16", "drec", "matched-drec")


def _official_stock_weights(root: Path, mode: str, checkpoint: Path) -> tuple[Path, tuple[str, ...]]:
    lock = read_json(root / "configs/baselines/dcvc_uf.json")["weights"]
    weights = weight_directory(checkpoint, lock[mode]["filename"])
    hashes = tuple(verify_hash(weights / lock[x]["filename"], lock[x]["sha256"]) for x in ("intra", mode))
    return weights, hashes


class NativeDCVCBackend(PredictiveRuntime):
    def __init__(self, name: str, capabilities: CodecCapabilities, checkpoint: Path, device: str,
                 *, variant: str | None = None):
        self.mode = name.removeprefix("native_")
        self.variant = variant
        self.use_drec = variant in _DREC_VARIANTS
        self.use_pht_tok = variant in _PHT_TOK_VARIANTS
        family = "pht_tok" if self.use_pht_tok else "native"
        super().__init__(family, device)
        self.capabilities = capabilities
        if self.use_pht_tok:
            self._configure_pht_tok(name, checkpoint, variant)
        else:
            self.native = upstream_import("baselines.dcvc_uf.native")
            self.nal_type = upstream_import("baselines.dcvc_uf.official").NativeNAL
            self.unit_type = upstream_import("baselines.dcvc_uf.units").Unit
            spec = read_json(self.root / "configs/baselines/dcvc_profiles.json")["official"]
            self.weights, self.hashes = _official_stock_weights(self.root, self.mode, checkpoint)
            self.skip = spec["skip_threshold"]
            self.reset_interval = spec["reset_interval"]
            if spec["temporal_delay"][self.mode] != capabilities.frames_per_unit:
                raise ValueError("DCVC capability does not match the locked native unit size")
            self.identity = CodecIdentity(name, "official", MAIN, self.hashes, f"dcvc-uf-nal-s{self.skip}")

    def _configure_pht_tok(self, name: str, checkpoint: Path, variant: str | None) -> None:
        config = upstream_import("pht_tok.config")
        self.native = upstream_import("pht_tok.native.adapter")
        self.nal_type = upstream_import("pht_tok.native.wire").NativeNAL
        self.unit_type = upstream_import("pht_tok.native.units").Unit
        self.skip = config.SKIP_THRESHOLD
        self.reset_interval = config.RESET_INTERVAL
        if config.NATIVE_FRAMES[self.mode] != self.capabilities.frames_per_unit:
            raise ValueError("DCVC capability does not match the locked native unit size")
        if variant == "fp16":
            filename = config.official_video_filename(self.mode)
            self.weights, self.hashes = _official_stock_weights(self.root, self.mode, checkpoint)
            self.drec_networks = partial(
                self.native.NativeNetworks, video_filename=filename, precision="fp16",
                weight_hashes=self.hashes,
            )
            bitstream_config = f"dcvc-uf-nal-s{self.skip}-fp16"
            self.identity = CodecIdentity(name, "fp16", PHT_TOK, self.hashes, bitstream_config)
            return
        spec = upstream_import("pht_tok.drec.spec").load_drec_spec()
        filename = None
        if variant == "matched-drec":
            weights = weight_directory(checkpoint, config.CHECKPOINT_FILENAMES[self.mode])
            self.weights, _, self.hashes = config.resolve_checkpoint_bundle(
                weights, self.mode, self.skip, precision="drec", drec_spec=spec,
            )
        else:
            filename = config.official_video_filename(self.mode)
            self.weights, self.hashes = _official_stock_weights(self.root, self.mode, checkpoint)
            for digest in self.hashes:
                spec.for_checkpoint(digest)
        self.drec_networks = partial(
            self.native.NativeNetworks, video_filename=filename, precision="drec",
            weight_hashes=self.hashes, drec_spec=spec,
        )
        bitstream_config = f"dcvc-uf-nal-s{self.skip}-drec-{spec.spec_sha256[:12]}"
        self.identity = CodecIdentity(name, variant or "drec", PHT_TOK, self.hashes, bitstream_config)

    def networks(self) -> Any:
        factory = self.drec_networks if self.use_pht_tok else self.native.NativeNetworks
        return self.load_networks(factory, self.weights, self.mode, self.skip)

    def reference_digest(self, peer: Any, reset_or_intra: bool) -> str:
        proxy = peer.video.proxy
        if proxy is None or not hasattr(proxy, "audit_reference"):
            return ""
        reference = proxy.audit_reference(reset_or_intra)
        if self.use_drec:
            # The Native DREC encoder prepares memory for the next unit before the decoder does.
            reference = reference[-1:]
        return f"{int(reset_or_intra)}:{self.native.tensor_digest(reference)}"

    def create_encoder(self) -> NativeEncoder:
        return NativeEncoder(self)

    def create_decoder(self, *, isolated: bool = False) -> UnitDecoder:
        if isolated:
            from .registry import BackendConfig
            from .worker import IsolatedDecoder

            config = BackendConfig(self.identity.backend, variant=self.variant,
                                   checkpoint=self.weights, device=str(self.device))
            return IsolatedDecoder(config)
        return NativeDecoder(self)


class NativeEncoder:
    def __init__(self, backend: NativeDCVCBackend):
        self.backend = backend
        self.lane = CudaLane(backend.torch, backend.device)
        self.peer = backend.networks()
        self.timeline = PredictiveTimeline(backend.capabilities, backend.reset_interval)
        self.last_serialize_ms = 0.0
        self.last_reset_ref = False
        self.nal = backend.nal_type()

    def encode(self, frames: FrameBatch, *, qp: int | None = None,
               force_intra: bool = False) -> EncodedUnit:
        intra, reset, version, parent = self.timeline.plan(frames, qp, force_intra)
        b = self.backend
        plan = b.unit_type(0, len(frames.frame_ids), 1 if intra else b.capabilities.frames_per_unit,
                           intra, reset)
        if intra:
            self.nal = b.nal_type()
        with self.lane.activate():
            rgb = b.torch.from_numpy(frames.frames).to(b.device).float().div_(255)
            packet = self.peer.encode(rgb, plan, qp)
            self.lane.stream.synchronize()
        encoded = time.perf_counter()
        payload = self.nal.encode(packet)
        self.last_serialize_ms = (time.perf_counter() - encoded) * 1000
        self.last_reset_ref = intra or reset
        self.timeline.commit(frames, version, intra)
        cut = PrefixPoint(1, len(payload), len(payload) - len(packet.payload))
        return make_unit(frames, b.identity, payload, (cut,), qp=qp, parent=parent,
                         reference_version=version, reference_stage=1)

    def reference_digest(self) -> str:
        return self.backend.reference_digest(self.peer, self.last_reset_ref)

    def reset(self) -> None:
        self.timeline.reset()
        self.nal = self.backend.nal_type()

    def close(self) -> None:
        self.peer = None


class NativeDecoder:
    def __init__(self, backend: NativeDCVCBackend):
        self.backend = backend
        self.lane = CudaLane(backend.torch, backend.device)
        self.peer = backend.networks()
        self.nal = backend.nal_type()
        self.last_reset_ref = False
        if not backend.use_drec:
            with self.lane.activate():
                model = self.peer.intra
                cuda = importlib.import_module("inference_extensions_cuda")
                model.proxy = cuda.DMCIProxy()
                model.proxy.set_param(model.add_cdf_to_state_dict(model.state_dict()),
                                      model.gaussian_encoder.skip_thres)

    def decode_fragment(self, descriptor: UnitDescriptor, offset: int, payload: bytes,
                        stage: int, *, render: bool = True,
                        host_output: NDArray | None = None) -> DecodeResult:
        b = self.backend
        if (descriptor.codec != b.identity or offset or stage != 1
                or len(payload) != descriptor.full_size):
            raise ValueError("DCVC-UF requires one complete native NAL access unit")
        began = time.perf_counter()
        nal, packet = self._read_packet(descriptor, payload)
        info = packet.info
        with self.lane.activate():
            decoded = self.peer.decode(packet)
            plan = b.unit_type(0, descriptor.valid_frames,
                               1 if info.intra else b.capabilities.frames_per_unit,
                               info.intra, info.reset)
            rgb = b.native.restore_native_rgb(decoded, plan, info.height, info.width) if render else None
            self.lane.stream.synchronize()
            native_ms = (time.perf_counter() - began) * 1000
            rgb = self.lane.output(rgb, host_output)
        self.nal = nal
        self.last_reset_ref = bool(info.intra or info.reset)
        return DecodeResult(descriptor.unit_id, stage, rgb, True,
                            DecodeCost((time.perf_counter() - began) * 1000, native_ms=native_ms))

    def _read_packet(self, descriptor: UnitDescriptor, payload: bytes):
        nal = self.backend.nal_type() if descriptor.is_intra else self.nal
        packet = nal.decode(payload, descriptor.frame_ids[0])
        info = packet.info
        if (info.width, info.height, info.qp, info.intra) != (
            descriptor.width, descriptor.height, descriptor.qp, descriptor.is_intra
        ):
            raise ValueError("native NAL disagrees with the received unit descriptor")
        return nal, packet

    def reference_digest(self) -> str:
        return self.backend.reference_digest(self.peer, self.last_reset_ref)

    def retire(self, unit_id: int) -> None:
        pass

    def reset(self) -> None:
        self.nal = self.backend.nal_type()

    def close(self) -> None:
        self.peer = None
