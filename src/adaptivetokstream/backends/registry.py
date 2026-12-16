"""Backend selection and capabilities stay outside the streaming engine."""

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .contracts import CodecCapabilities, ProgressiveBackend, require_int

QP_GRID = (16, 32, 48, 63)
QP_GRID_LD = tuple(range(8, 64))
BUDGET_GRID = (1, 2, 3, 4, 5, 6, 7)
SF_VARIANTS = (None, "adaptive", "uniform")
PHT_PRECISIONS = (None, "fp16", "drec")
NATIVE_VARIANTS = (None, "drec", "matched-drec")


@dataclass(frozen=True, slots=True)
class BackendConfig:
    backend: str = "sf_adaptok"
    variant: str | None = None
    layers: int | None = None
    reference_stage: int | None = None
    checkpoint: Path | None = None
    device: str = "cuda:0"
    tile_batch_size: int = 8


@dataclass(frozen=True, slots=True)
class _Spec:
    family: str
    frames: int
    layers: int

    def capabilities(self, config: BackendConfig) -> CodecCapabilities:
        if self.family == "sf_adaptok":
            return _sf_adaptok_capabilities(config)
        if self.family == "adaptok":
            return _adaptok_capabilities(config, atomic=self.layers == 1)
        if self.family == "native":
            return _native_capabilities(config, self.frames)
        return _pht_tok_capabilities(config, self.frames, self.layers)


def _sf_adaptok_capabilities(config: BackendConfig) -> CodecCapabilities:
    layers = 7 if config.layers is None else config.layers
    if type(layers) is not int or layers not in (7, 12):
        raise ValueError("SF-AdapTok supports 7 (standard) or 12 (fine nested) progressive tiers")
    if config.reference_stage is not None:
        raise ValueError("SF-AdapTok uses a locked Stage-1 Base-Anchor")
    if config.variant not in SF_VARIANTS:
        raise ValueError("SF-AdapTok variant must be adaptive or uniform")
    require_int(config.tile_batch_size, 1, 135, "tile batch size")
    return CodecCapabilities(4, layers, reference_stage=1, intra_frames_per_unit=4, intra_layers=layers)


def _adaptok_capabilities(config: BackendConfig, *, atomic: bool = False) -> CodecCapabilities:
    if config.layers is not None or config.reference_stage is not None:
        raise ValueError("AdapTok uses native token budgets without a reference stage")
    if config.variant not in (None, "s128", "s96"):
        raise ValueError("AdapTok variant must be s128 or s96")
    require_int(config.tile_batch_size, 1, 135, "tile batch size")
    if atomic:
        return CodecCapabilities(16, 1, qp_candidates=BUDGET_GRID)
    return CodecCapabilities(16, 7)


def _native_capabilities(config: BackendConfig, frames: int) -> CodecCapabilities:
    if config.variant not in NATIVE_VARIANTS or config.layers is not None or config.reference_stage is not None:
        raise ValueError("Native DCVC has one full prefix and only optional drec variants")
    qps = QP_GRID_LD if frames == 1 else QP_GRID
    return CodecCapabilities(frames, 1, 1, qps, max_active_decode_sessions=1,
                             isolate_native_peers=True)


def _pht_tok_capabilities(config: BackendConfig, frames: int, nominal: int) -> CodecCapabilities:
    if config.variant not in PHT_PRECISIONS:
        raise ValueError("PHT-Tok precision must be fp16 or drec")
    layers = nominal if config.layers is None else config.layers
    defaults = {(1, 8): 5, (1, 16): 10, (8, 8): 4, (8, 16): 8}
    if type(layers) is not int or (frames, layers) not in defaults:
        raise ValueError("PHT-Tok supports eight or sixteen progressive layers")
    reference = defaults[frames, layers] if config.reference_stage is None else config.reference_stage
    require_int(reference, 1, layers, "PHT-Tok reference stage")
    qps = QP_GRID_LD if frames == 1 else QP_GRID
    return CodecCapabilities(frames, layers, reference, qps,
                             incremental_entropy_decode=True, max_active_decode_sessions=1)


_REGISTRY = {
    "sf_adaptok": _Spec("sf_adaptok", 4, 7),
    "pht_ld": _Spec("pht_tok", 1, 8),
    "pht_hts": _Spec("pht_tok", 8, 8),
    "native_ld": _Spec("native", 1, 1),
    "native_hts": _Spec("native", 8, 1),
    "adaptok_budget": _Spec("adaptok", 16, 1),
    "adaptok": _Spec("adaptok", 16, 7),
}


def backends() -> tuple[str, ...]:
    return tuple(_REGISTRY)


def spec_for(config: BackendConfig) -> _Spec:
    try:
        return _REGISTRY[config.backend]
    except KeyError as exc:
        raise ValueError(f"unknown codec backend {config.backend!r}") from exc


def capabilities(config: BackendConfig) -> CodecCapabilities:
    return spec_for(config).capabilities(config)


def _default_checkpoint(family: str) -> Path | None:
    from .upstream import ROOT

    if family == "sf_adaptok":
        override = os.environ.get("ATS_SF_ADAPTOK_WEIGHTS")
        return Path(override) if override else ROOT / "artifacts/weights/SF-AdapTok"
    if family == "pht_tok":
        override = os.environ.get("ATS_PHT_TOK_WEIGHTS")
        return Path(override) if override else ROOT / "artifacts/weights/PHT-Tok"
    return None


def build_backend(config: BackendConfig) -> ProgressiveBackend:
    spec = spec_for(config)
    caps = spec.capabilities(config)
    checkpoint = config.checkpoint
    if checkpoint is None:
        checkpoint = _default_checkpoint(spec.family)
    if checkpoint is None:
        raise ValueError(f"supply --checkpoint for {config.backend}")
    factories: dict[str, Callable[..., ProgressiveBackend]] = {
        "sf_adaptok": _sf_adaptok,
        "adaptok": _adaptok,
        "pht_tok": _pht_tok,
        "native": _native,
    }
    return factories[spec.family](config, caps, checkpoint.resolve())


def _sf_adaptok(config: BackendConfig, caps: CodecCapabilities, checkpoint: Path) -> ProgressiveBackend:
    from .sf_adaptok import SFAdapTokBackend

    return SFAdapTokBackend(
        config.variant or "adaptive", checkpoint, config.device, layers=caps.layers,
    )


def _adaptok(config: BackendConfig, caps: CodecCapabilities, checkpoint: Path) -> ProgressiveBackend:
    from .adaptok import AdapTokBackend, AdapTokBudgetBackend

    stride = 96 if config.variant == "s96" else 128
    if config.backend == "adaptok_budget":
        return AdapTokBudgetBackend(stride, checkpoint, config.device, config.tile_batch_size)
    return AdapTokBackend(stride, checkpoint, config.device, config.tile_batch_size)


def _pht_tok(config: BackendConfig, caps: CodecCapabilities, checkpoint: Path) -> ProgressiveBackend:
    from .pht_tok import PHTTokBackend

    return PHTTokBackend(config.backend, config.variant or "fp16", caps, checkpoint, config.device)


def _native(config: BackendConfig, caps: CodecCapabilities, checkpoint: Path) -> ProgressiveBackend:
    from .native_dcvc import NativeDCVCBackend

    return NativeDCVCBackend(config.backend, caps, checkpoint, config.device, variant=config.variant)
