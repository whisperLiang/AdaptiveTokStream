"""Strict settings for a single codec environment and a single streaming run."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from .backends.registry import BackendConfig, capabilities
from .backends.upstream import ROOT


@dataclass(frozen=True, slots=True)
class NetworkConfig:
    bandwidth_mbps: float = 8.0
    initial_estimate_mbps: float = 3.0
    rtt_ms: float = 20.0
    jitter_ms: float = 0.0
    ewma_alpha: float = 0.3
    trace_path: Path | None = None
    swift_path: Path = ROOT / "third_party/swift"
    pacing: str = "trace"
    bandwidth_bias: float = 0.0

    def __post_init__(self) -> None:
        _positive(self.bandwidth_mbps, "bandwidth")
        _positive(self.initial_estimate_mbps, "initial goodput")
        _positive(self.rtt_ms, "RTT", zero=True)
        _positive(self.jitter_ms, "jitter", zero=True)
        if not 0 < self.ewma_alpha <= 1:
            raise ValueError("EWMA alpha must be in (0, 1]")
        if self.pacing not in ("trace", "kernel"):
            raise ValueError("pacing must be trace or kernel")
        if not math.isfinite(self.bandwidth_bias) or self.bandwidth_bias <= -0.95:
            raise ValueError("bandwidth_bias must exceed -0.95")


@dataclass(frozen=True, slots=True)
class StreamingConfig:
    mode: str = "vod"
    policy: str = "joint"
    delay_ms: int = 1000
    fixed_stage: int | None = None
    qp: int | None = None
    gop_frames: int = 129
    feedback_ms: int = 100
    max_units: int = 8
    max_bytes: int = 32 * 1024**2
    horizon_ms: int = 500
    shared_gpu: bool = True
    buffer_max_s: float | None = None
    vod_safe_buffer_s: float = 4.0
    content_scaling: bool = True

    def __post_init__(self) -> None:
        from .scheduler import Policy

        if self.mode not in ("vod", "live"):
            raise ValueError("mode must be vod or live")
        Policy(self.policy)
        for name in ("delay_ms", "feedback_ms", "max_units", "max_bytes", "horizon_ms", "vod_safe_buffer_s"):
            _positive(getattr(self, name), name)
        if self.buffer_max_s is not None:
            _positive(self.buffer_max_s, "buffer_max_s")
        _positive(self.gop_frames, "GOP", zero=True)

    def effective_max_units(self, fps: float, frames_per_unit: int) -> int:
        if self.buffer_max_s is None:
            return self.max_units
        return max(self.max_units, int(math.ceil(self.buffer_max_s * float(fps) / max(1, frames_per_unit))))


@dataclass(frozen=True, slots=True)
class Config:
    codec: BackendConfig = field(default_factory=BackendConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    streaming: StreamingConfig = field(default_factory=StreamingConfig)
    seed: int = 42

    def validate(self) -> Config:
        caps = capabilities(self.codec)
        fixed = self.streaming.fixed_stage
        if fixed is not None and not 1 <= fixed <= caps.layers:
            raise ValueError("fixed stage must be legal for the chosen backend")
        if self.streaming.qp is not None:
            caps.check_qp(self.streaming.qp)
        if self.streaming.mode == "live" and self.streaming.policy == "oracle":
            raise ValueError("the restricted oracle is an offline VOD policy")
        return self

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        for section in ("codec", "network"):
            result[section] = {key: str(value) if isinstance(value, Path) else value
                               for key, value in result[section].items()}
        return result


def _positive(x: float, name: str, *, zero: bool = False) -> None:
    if type(x) not in (int, float) or not math.isfinite(x) or x < 0 or (not zero and x == 0):
        raise ValueError(f"invalid {name}")


def _paths(section: dict, base: Path, *keys: str) -> dict:
    return {key: (base / value).resolve() if key in keys and value is not None else value
            for key, value in section.items()}


def load_config(path: Path | None, *, validate: bool = True) -> Config:
    if path is None:
        return Config()
    fields = yaml.safe_load(path.read_text())
    if not isinstance(fields, dict) or set(fields) - {"codec", "network", "streaming", "seed"}:
        raise ValueError("invalid configuration keys")
    base = path.resolve().parent
    try:
        cfg = Config(
            BackendConfig(**_paths(fields.get("codec", {}), base, "checkpoint")),
            NetworkConfig(**_paths(fields.get("network", {}), base, "trace_path", "swift_path")),
            StreamingConfig(**fields.get("streaming", {})),
            fields.get("seed", 42),
        )
    except TypeError as exc:
        raise ValueError(f"invalid configuration: {exc}") from exc
    return cfg.validate() if validate else cfg


def set_config(config: Config, *, codec: dict, network: dict, streaming: dict,
               seed: int | None = None) -> Config:
    return Config(replace(config.codec, **codec), replace(config.network, **network),
                  replace(config.streaming, **streaming),
                  config.seed if seed is None else seed).validate()
