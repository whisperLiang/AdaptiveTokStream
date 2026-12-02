"""Frozen DREC fixed-point quantization specification and manifest verification."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def default_spec_path() -> Path:
    return Path(__file__).resolve().parents[3] / "configs/drec_spec_v1.json"


@dataclass(frozen=True, slots=True)
class DrecModelSpec:
    kind: str
    checkpoint_sha256: str
    z_cdf_sha256: str
    z_lengths_sha256: str
    activation_bits: dict[str, int]
    observed_max: dict[str, float]


@dataclass(frozen=True, slots=True)
class DrecSpec:
    version: str
    headroom_multiplier: float
    min_frac_bits: int
    max_frac_bits: int
    wsilu_lut_sha256: str
    gaussian_cdf_sha256: str
    gaussian_lengths_sha256: str
    scale_lut_sha256: dict[str, str]
    calibration_audit: dict[str, Any]
    models: dict[str, DrecModelSpec]
    spec_sha256: str

    def for_checkpoint(self, checkpoint_sha256: str) -> DrecModelSpec:
        if checkpoint_sha256 not in self.models:
            raise KeyError(f"no DREC calibration spec for checkpoint {checkpoint_sha256}")
        return self.models[checkpoint_sha256]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "headroom_multiplier": self.headroom_multiplier,
            "min_frac_bits": self.min_frac_bits,
            "max_frac_bits": self.max_frac_bits,
            "wsilu_lut_sha256": self.wsilu_lut_sha256,
            "gaussian_cdf_sha256": self.gaussian_cdf_sha256,
            "gaussian_lengths_sha256": self.gaussian_lengths_sha256,
            "scale_lut_sha256": dict(self.scale_lut_sha256),
            "calibration_audit": dict(self.calibration_audit),
            "models": {
                sha: {
                    "kind": m.kind,
                    "checkpoint_sha256": m.checkpoint_sha256,
                    "z_cdf_sha256": m.z_cdf_sha256,
                    "z_lengths_sha256": m.z_lengths_sha256,
                    "activation_bits": dict(m.activation_bits),
                    "observed_max": dict(m.observed_max),
                }
                for sha, m in sorted(self.models.items())
            },
        }


def save_drec_spec(spec: DrecSpec, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(spec.to_dict(), indent=2, sort_keys=True) + "\n"
    path.write_text(payload, encoding="utf-8")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_drec_spec(path: Path | None = None) -> DrecSpec:
    resolved = default_spec_path() if path is None else path
    raw = resolved.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw)
    models = {
        sha: DrecModelSpec(
            kind=item["kind"],
            checkpoint_sha256=item["checkpoint_sha256"],
            z_cdf_sha256=item["z_cdf_sha256"],
            z_lengths_sha256=item["z_lengths_sha256"],
            activation_bits={k: int(v) for k, v in item["activation_bits"].items()},
            observed_max={k: float(v) for k, v in item["observed_max"].items()},
        )
        for sha, item in data["models"].items()
    }
    return DrecSpec(
        version=str(data["version"]),
        headroom_multiplier=float(data["headroom_multiplier"]),
        min_frac_bits=int(data["min_frac_bits"]),
        max_frac_bits=int(data["max_frac_bits"]),
        wsilu_lut_sha256=str(data["wsilu_lut_sha256"]),
        gaussian_cdf_sha256=str(data["gaussian_cdf_sha256"]),
        gaussian_lengths_sha256=str(data["gaussian_lengths_sha256"]),
        scale_lut_sha256={str(k): str(v) for k, v in data["scale_lut_sha256"].items()},
        calibration_audit=dict(data["calibration_audit"]),
        models=models,
        spec_sha256=digest,
    )
