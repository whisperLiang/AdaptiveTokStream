"""Measured rate, quality, and decode cost priors kept outside codec payloads."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

from .backends.contracts import CodecIdentity, QualityEstimate, UnitDescriptor


class QualityEstimator(Protocol):
    def estimate(self, unit: UnitDescriptor, stage: int, *, content: bool = False) -> QualityEstimate: ...


class StagePriorEstimator:
    """Frozen Calibration rows keyed by prediction mode, QP, and native stage."""

    def __init__(self, rows: list[dict] | None = None, ref_tier_rows: list[dict] | None = None):
        self.rows = rows or []
        self.ref_tier_rows = ref_tier_rows or []
        self.priors = {
            (r["intra"], r["qp"], r["stage"]): QualityEstimate(
                (r["vmaf"] / 2.5) if "vmaf" in r else r["quality"], r["decode_ms"]
            )
            for r in self.rows
        }
        self.ref_tier_priors = {
            (r["intra"], r["qp"], int(r["reference_stage"]), r["stage"]): QualityEstimate(
                (r["vmaf"] / 2.5) if "vmaf" in r else r["quality"], r["decode_ms"]
            )
            for r in self.ref_tier_rows
        }

    @classmethod
    def load(cls, path: Path | None, codec: CodecIdentity | None = None) -> StagePriorEstimator:
        if path is None:
            return cls()
        manifest = json.loads(path.read_bytes())
        if manifest.get("cohort") != "calibration":
            raise ValueError("Live priors require frozen Train Calibration results")
        _check_codec(manifest, codec)
        return cls(manifest["rows"], manifest.get("ref_tier_rows"))

    def estimate(self, unit: UnitDescriptor, stage: int, *, content: bool = False) -> QualityEstimate:
        if not stage:
            return QualityEstimate(0, 0)
        # The fallback powers manual demos. Formal comparisons require measured priors.
        if self.ref_tier_priors and (hit := self.ref_tier_priors.get(
            (unit.is_intra, unit.qp, int(unit.reference_stage), stage)
        )) is not None:
            return hit
        fallback = QualityEstimate(stage / unit.full_stage, 0)
        return self.priors.get((unit.is_intra, unit.qp, stage), fallback)

    def expected_ref_bytes(
        self,
        *,
        intra: bool,
        qp: int,
        reference_stage: int,
        count: int,
        full: bool = False,
    ) -> float | None:
        if not full and not intra and self.ref_tier_rows:
            for row in self.ref_tier_rows:
                if (
                    bool(row["intra"]) == intra
                    and int(row["qp"]) == qp
                    and int(row["reference_stage"]) == reference_stage
                    and int(row["stage"]) == reference_stage
                ):
                    return float(row["wire_bytes_per_frame"]) * count
        target_stage = 1 if intra else reference_stage
        candidates = [
            row for row in self.rows
            if bool(row["intra"]) == intra and int(row["qp"]) == qp
        ]
        if not candidates:
            return None
        if full:
            chosen = max(candidates, key=lambda r: int(r["stage"]))
        else:
            exact = [r for r in candidates if int(r["stage"]) == target_stage]
            chosen = exact[0] if exact else max(candidates, key=lambda r: int(r["stage"]))
        return float(chosen["wire_bytes_per_frame"]) * count

    def choose_qp(self, *, intra: bool, count: int, budget_bytes: float, candidates: tuple[int, ...],
                  reference_stage: int, full: bool, complexity_scale: float = 1.0) -> int:
        stage = 1 if intra else reference_stage
        points = self._rate_points(intra, candidates, stage, full)
        if points.keys() != set(candidates):
            raise ValueError("dynamic QP requires a complete measured Calibration rate model")
        scale = 1.0 if intra else max(0.25, float(complexity_scale))
        feasible = [p for p in points.values() if p["wire_bytes_per_frame"] * count * scale <= budget_bytes]
        if feasible:
            return int(max(feasible, key=lambda p: (
                (p["vmaf"] / 2.5) if "vmaf" in p else p["quality"], -p["wire_bytes_per_frame"]
            ))["qp"])
        return int(min(points.values(), key=lambda p: p["wire_bytes_per_frame"])["qp"])

    def choose_encoding_plan(
        self,
        *,
        intra: bool,
        count: int,
        budget_bytes: float,
        sustained_budget_bytes: float | None = None,
        candidates: tuple[int, ...],
        reference_stage: int,
        full: bool,
        allow_dynamic_ref: bool = False,
        complexity_scale: float = 1.0,
    ) -> tuple[int, int]:
        scale = 1.0 if intra else max(0.25, float(complexity_scale))
        if intra or full or not allow_dynamic_ref or not self.ref_tier_rows:
            qp = self.choose_qp(
                intra=intra, count=count, budget_bytes=budget_bytes,
                candidates=candidates, reference_stage=reference_stage, full=full,
                complexity_scale=scale,
            )
            return qp, (1 if intra else reference_stage)

        grouped: dict[tuple[int, int], dict[int, dict]] = {}
        for row in self.ref_tier_rows:
            if row["intra"] or row["qp"] not in candidates:
                continue
            key = (int(row["qp"]), int(row["reference_stage"]))
            grouped.setdefault(key, {})[int(row["stage"])] = row
        if not grouped:
            qp = self.choose_qp(
                intra=intra, count=count, budget_bytes=budget_bytes,
                candidates=candidates, reference_stage=reference_stage, full=full,
                complexity_scale=scale,
            )
            return qp, reference_stage

        sustained = budget_bytes if sustained_budget_bytes is None else sustained_budget_bytes

        ref_costs: dict[tuple[int, int], float] = {}
        feasible: list[tuple[int, int]] = []
        min_qp = min(candidates)
        min_qp_full_row = grouped.get((min_qp, reference_stage), {}).get(reference_stage)
        min_qp_full_cost = (
            float(min_qp_full_row["wire_bytes_per_frame"]) * count * scale
            if min_qp_full_row is not None else None
        )
        allow_min_qp_survival = (min_qp_full_cost is None) or (sustained < min_qp_full_cost)
        for (qp, k_ref), stages_map in grouped.items():
            # Preserve full spatial checkerboard reference integrity for all QP > min_qp, and decouple
            # min_qp partial-ref survival from transient unconfirmed_bytes bursts on uncongested links.
            if k_ref < reference_stage and (qp > min_qp or not allow_min_qp_survival):
                continue
            ref_row = stages_map.get(k_ref)
            if ref_row is None:
                continue
            ref_cost = float(ref_row["wire_bytes_per_frame"]) * count * scale
            ref_costs[(qp, k_ref)] = ref_cost
            if ref_cost <= budget_bytes:
                feasible.append((qp, k_ref))
        if not feasible:
            best_pair = min(ref_costs, key=lambda k: (ref_costs[k], -k[1]))
            return best_pair
        feasible_full_ref_qps = {qp for (qp, k_ref) in feasible if k_ref == reference_stage}
        feasible = [
            (qp, k_ref)
            for (qp, k_ref) in feasible
            if k_ref == reference_stage or qp not in feasible_full_ref_qps
        ]

        best_key: tuple[float, int, float] | None = None
        best_plan = feasible[0]
        for (qp, k_ref) in feasible:
            stages_map = grouped[(qp, k_ref)]
            best_vmaf = max(
                _row_vmaf(r)
                for stg, r in stages_map.items()
                if stg >= k_ref and float(r["wire_bytes_per_frame"]) * count * scale <= budget_bytes
            )
            rank_key = (best_vmaf, int(k_ref == reference_stage), -ref_costs[(qp, k_ref)])
            if best_key is None or rank_key > best_key:
                best_key = rank_key
                best_plan = (qp, k_ref)
        return best_plan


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


def _row_vmaf(row: dict) -> float:
    return float(row["vmaf"]) if "vmaf" in row else float(row["quality"]) * 2.5


def _check_codec(document: dict, codec: CodecIdentity | None) -> None:
    if codec is not None and document.get("codec") != json.loads(json.dumps(asdict(codec))):
        raise ValueError("prediction table belongs to a different backend or checkpoint")
