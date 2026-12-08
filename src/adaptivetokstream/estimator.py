"""Measured rate, quality, and decode cost priors kept outside codec payloads."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

from .backends.contracts import CodecIdentity, QualityEstimate, UnitDescriptor


class QualityEstimator(Protocol):
    def estimate(self, unit: UnitDescriptor, stage: int, *, content: bool = False) -> QualityEstimate: ...


class StagePriorEstimator:
    """Frozen Calibration rows keyed by prediction mode, QP, and native stage."""

    def __init__(self, rows: list[dict] | None = None):
        self.rows = rows or []
        self.priors = {(r["intra"], r["qp"], r["stage"]): QualityEstimate(r["quality"], r["decode_ms"])
                       for r in self.rows}

    @classmethod
    def load(cls, path: Path | None, codec: CodecIdentity | None = None) -> StagePriorEstimator:
        if path is None:
            return cls()
        manifest = json.loads(path.read_bytes())
        if manifest.get("cohort") != "calibration":
            raise ValueError("Live priors require frozen Train Calibration results")
        _check_codec(manifest, codec)
        return cls(manifest["rows"])

    def estimate(self, unit: UnitDescriptor, stage: int, *, content: bool = False) -> QualityEstimate:
        if not stage:
            return QualityEstimate(0, 0)
        # The fallback powers manual demos. Formal comparisons require measured priors.
        fallback = QualityEstimate(stage / unit.full_stage, 0)
        return self.priors.get((unit.is_intra, unit.qp, stage), fallback)

    def choose_qp(self, *, intra: bool, count: int, budget_bytes: float, candidates: tuple[int, ...],
                  reference_stage: int, full: bool) -> int:
        stage = 1 if intra else reference_stage
        points = self._rate_points(intra, candidates, stage, full)
        if points.keys() != set(candidates):
            raise ValueError("dynamic QP requires a complete measured Calibration rate model")
        feasible = [p for p in points.values() if p["wire_bytes_per_frame"] * count <= budget_bytes]
        if feasible:
            return int(max(feasible, key=lambda p: (p["quality"], -p["wire_bytes_per_frame"]))["qp"])
        return int(min(points.values(), key=lambda p: p["wire_bytes_per_frame"])["qp"])


    def _rate_points(self, intra, candidates, stage, full) -> dict[int, dict]:
        points: dict[int, dict] = {}
        for row in self.rows:
            if row["intra"] != intra or row["qp"] not in candidates:
                continue
            qp = row["qp"]
            if full:
                eligible = qp not in points or row["stage"] > points[qp]["stage"]
            else:
                eligible = row["stage"] == stage
            if eligible:
                points[qp] = row
        return points


class OfflineRDEstimator:
    def __init__(self, prior: StagePriorEstimator, rows: list[dict]):
        self.prior = prior
        self.by_unit_qp = {
            (r["unit_id"], r.get("qp"), r["stage"]): QualityEstimate(r["quality"], r["decode_ms"])
            for r in rows
        }
        self.by_unit_legacy = {
            (r["unit_id"], r["stage"]): QualityEstimate(r["quality"], r["decode_ms"])
            for r in rows
            if "qp" not in r
        }

    def estimate(self, unit: UnitDescriptor, stage: int, *, content: bool = False) -> QualityEstimate:
        decoded = self.by_unit_qp.get((unit.unit_id, unit.qp, stage))
        if decoded is None:
            decoded = self.by_unit_legacy.get((unit.unit_id, stage))
        if decoded is None:
            return self.prior.estimate(unit, stage)
        if content:
            return decoded
        return QualityEstimate(self.prior.estimate(unit, stage).utility, decoded.decode_ms)

    @classmethod
    def load(cls, prior: StagePriorEstimator, path: Path, codec: CodecIdentity | None = None,
             asset_key: str | None = None) -> OfflineRDEstimator:
        rd = json.loads(path.read_bytes())
        _check_codec(rd, codec)
        if asset_key is not None and rd.get("asset_key") != asset_key:
            raise ValueError("offline RD table belongs to a different pre-encoded asset")
        return cls(prior, rd["rows"])


class OracleEstimator(OfflineRDEstimator):
    """The restricted VOD oracle reads exact per-unit offline quality."""

    def estimate(self, unit: UnitDescriptor, stage: int, *, content: bool = False) -> QualityEstimate:
        return super().estimate(unit, stage, content=True)


def _check_codec(document: dict, codec: CodecIdentity | None) -> None:
    if codec is not None and document.get("codec") != json.loads(json.dumps(asdict(codec))):
        raise ValueError("prediction table belongs to a different backend or checkpoint")
