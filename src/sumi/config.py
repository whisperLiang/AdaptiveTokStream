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
    transport: str = "tcp"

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
        if self.transport not in ("tcp", "udp"):
            raise ValueError("transport must be tcp or udp")


@dataclass(frozen=True, slots=True)
class StreamingConfig:
    mode: str = "vod"
    policy: str = "joint"
    delay_ms: int = 1000
    fixed_stage: int | None = None
    qp: int | None = None
    gop_frames: int = 129
    feedback_ms: int = 100
    max_units: int | None = None
    max_bytes: int = 32 * 1024**2
    horizon_ms: int = 500
    shared_gpu: bool = True
    buffer_max_s: float | None = None
    vod_safe_buffer_s: float = 4.0
    content_scaling: bool = True
    immediate_retire: bool = True
    live_catch_up: bool = True
    joint_reference: bool = False
    compact_ld: bool = False
    selective_prefix_split: bool = False
    defer_periodic_intra: bool = False
    cancel_post_encode_opt: bool = False
    overlap_pre_decode: bool = False
    adaptive_suffix: bool = False
    leaky_bucket_budget: bool = False
    unified_rd_planner: bool = False
    risk_aware_qp: bool = False
    mae_rate_control: bool = False
    suffix_probe: bool = False
    opportunistic_suffix: bool = False
    decoupled_ref_planner: bool = False
    opt_continuous_throttle: bool = False
    max_reference_stage: int | None = None
    ref_budget_share: float | None = None
    max_useful_stage: int | None = None

    def __post_init__(self) -> None:
        from .scheduler import Policy

        if self.mode not in ("vod", "live"):
            raise ValueError("mode must be vod or live")
        Policy(self.policy)
        for name in ("delay_ms", "feedback_ms", "max_bytes", "horizon_ms", "vod_safe_buffer_s"):
            _positive(getattr(self, name), name)
        if self.max_units is not None and (type(self.max_units) is not int or not 1 <= self.max_units <= 1024):
            raise ValueError("invalid max_units")
        if not isinstance(self.immediate_retire, bool) or not isinstance(self.live_catch_up, bool):
            raise TypeError("live feedback and recovery switches must be booleans")
        if (type(self.joint_reference) is not bool or type(self.compact_ld) is not bool
                or type(self.selective_prefix_split) is not bool
                or type(self.defer_periodic_intra) is not bool
                or type(self.cancel_post_encode_opt) is not bool
                or type(self.overlap_pre_decode) is not bool
                or type(self.adaptive_suffix) is not bool
                or type(self.leaky_bucket_budget) is not bool
                or type(self.unified_rd_planner) is not bool
                or type(self.risk_aware_qp) is not bool
                or type(self.mae_rate_control) is not bool
                or type(self.suffix_probe) is not bool
                or type(self.opportunistic_suffix) is not bool
                or type(self.decoupled_ref_planner) is not bool
                or type(self.opt_continuous_throttle) is not bool):
            raise TypeError("LD optimization switches must be booleans")
        if self.max_reference_stage is not None and (
            type(self.max_reference_stage) is not int or not 1 <= self.max_reference_stage <= 32
        ):
            raise ValueError("invalid max_reference_stage")
        if self.ref_budget_share is not None and (
            type(self.ref_budget_share) not in (int, float)
            or not math.isfinite(self.ref_budget_share)
            or not 0.1 <= float(self.ref_budget_share) <= 1.0
        ):
            raise ValueError("ref_budget_share must lie in [0.1, 1.0]")
        if self.max_useful_stage is not None and (
            type(self.max_useful_stage) is not int or not 1 <= self.max_useful_stage <= 32
        ):
            raise ValueError("invalid max_useful_stage")
        if self.buffer_max_s is not None:
            _positive(self.buffer_max_s, "buffer_max_s")
        _positive(self.gop_frames, "GOP", zero=True)

    def effective_max_units(self, fps: float, frames_per_unit: int, rtt_ms: float = 0) -> int:
        """Size both endpoints once. An explicit count preserves fixed-window runs."""
        units_per_s = float(fps) / max(1, frames_per_unit)
        limit = self.max_units or 8
        if self.mode == "live" and self.max_units is None:
            # HELLO forward path, playout and return credit. Leave two slots for
            # rounding/short I units and an independent recovery point.
            seconds = (self.delay_ms + self.feedback_ms + rtt_ms) / 1000
            limit = min(1024, max(limit, math.ceil(seconds * units_per_s) + 2))
        if self.buffer_max_s is not None:
            limit = max(limit, math.ceil(self.buffer_max_s * units_per_s))
        if limit > 1024:
            raise ValueError("buffer_max_s exceeds receiver unit capacity")
        return limit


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
        if self.streaming.defer_periodic_intra and self.streaming.mode != "live":
            raise ValueError("defer_periodic_intra requires live mode")
        if self.streaming.compact_ld and (
            self.streaming.mode != "live" or self.codec.backend != "pht_ld"
            or caps.layers != 8 or caps.reference_stage not in (2, 5, 8)
        ):
            raise ValueError("compact_ld requires live PHT-LD L8 with reference stage 2, 5, or 8")
        if (self.streaming.joint_reference or self.streaming.selective_prefix_split
                or self.streaming.cancel_post_encode_opt):
            if (self.streaming.mode != "live" or self.codec.backend != "pht_ld"
                    or caps.layers != 8 or caps.reference_stage not in (1, 2, 5, 8)):
                raise ValueError("LD optimizations require live PHT-LD L8 with reference stage 1, 2, 5, or 8")
            if self.streaming.policy != "deadline_mpc":
                raise ValueError("LD optimizations require deadline_mpc")
        if self.streaming.overlap_pre_decode and (
            self.streaming.mode != "live"
            or not caps.incremental_entropy_decode
            or caps.reference_stage <= 1
            or self.streaming.policy not in ("stage5_only", "deadline_mpc")
        ):
            raise ValueError(
                "overlap_pre_decode requires live incremental-entropy backend with reference_stage > 1 "
                "and stage5_only or deadline_mpc"
            )
        if self.streaming.adaptive_suffix and (
            self.streaming.mode != "live"
            or self.streaming.policy != "deadline_mpc"
            or not self.streaming.cancel_post_encode_opt
            or (
                caps.layers < caps.reference_stage
                if self.streaming.unified_rd_planner
                else caps.layers <= caps.reference_stage
            )
        ):
            raise ValueError(
                "adaptive_suffix requires live deadline_mpc with cancel_post_encode_opt and suffix stages"
            )
        if self.streaming.suffix_probe and (
            not self.streaming.adaptive_suffix or not self.streaming.cancel_post_encode_opt
        ):
            raise ValueError("suffix_probe requires adaptive_suffix and cancel_post_encode_opt")
        if self.streaming.opportunistic_suffix and (
            not self.streaming.adaptive_suffix or not self.streaming.cancel_post_encode_opt
        ):
            raise ValueError("opportunistic_suffix requires adaptive_suffix and cancel_post_encode_opt")
        if self.streaming.max_reference_stage is not None and (
            not 1 <= self.streaming.max_reference_stage <= caps.reference_stage
        ):
            raise ValueError("max_reference_stage must be in [1, reference_stage]")
        if self.streaming.unified_rd_planner and (
            self.streaming.mode != "live"
            or self.streaming.policy != "deadline_mpc"
            or self.codec.backend != "pht_ld"
            or caps.reference_stage != 8
        ):
            raise ValueError("unified_rd_planner requires live deadline_mpc PHT-LD with reference_stage=8")
        if self.streaming.risk_aware_qp and (
            self.streaming.mode != "live"
            or self.streaming.policy not in ("qp_only", "full_only")
        ):
            raise ValueError("risk_aware_qp requires live qp_only or full_only policy")
        if self.streaming.mae_rate_control and (
            self.streaming.mode != "live"
            or self.streaming.policy not in ("qp_only", "full_only", "deadline_mpc")
            or self.streaming.risk_aware_qp
        ):
            raise ValueError(
                "mae_rate_control requires live qp_only, full_only, or deadline_mpc without risk_aware_qp"
            )
        if self.streaming.leaky_bucket_budget and self.streaming.mode != "live":
            raise ValueError("leaky_bucket_budget requires live mode")
        if self.streaming.max_useful_stage is not None and not 1 <= self.streaming.max_useful_stage <= caps.layers:
            raise ValueError("max_useful_stage must be in [1, layers]")
        if self.streaming.policy == "stage5_only" and (
            self.streaming.mode != "live" or self.codec.backend != "pht_ld"
            or caps.reference_stage != 5 or caps.layers != 8 or fixed is not None
        ):
            raise ValueError("stage5_only requires live PHT-LD L8 with reference stage 5")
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
