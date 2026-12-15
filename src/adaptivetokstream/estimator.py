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
        scale = 1.0 if intra else max(0.12, float(complexity_scale))
        feasible = [p for p in points.values() if p["wire_bytes_per_frame"] * count * scale <= budget_bytes]
        if feasible:
            return int(max(feasible, key=lambda p: (
                (p["vmaf"] / 2.5) if "vmaf" in p else p["quality"], -p["wire_bytes_per_frame"]
            ))["qp"])
        return int(min(points.values(), key=lambda p: p["wire_bytes_per_frame"])["qp"])

    def choose_progressive_qp(
        self,
        *,
        intra: bool,
        count: int,
        budget_bytes: float,
        sustained_budget_bytes: float,
        candidates: tuple[int, ...],
        reference_stage: int,
        complexity_scale: float = 1.0,
    ) -> int:
        """Select QP for k_ref=1 where base meets instant slack and best prefix meets sustained rate."""
        if intra or reference_stage > 1:
            return self.choose_qp(
                intra=intra, count=count, budget_bytes=budget_bytes,
                candidates=candidates, reference_stage=reference_stage, full=False,
                complexity_scale=complexity_scale,
            )
        scale = max(0.12, float(complexity_scale))
        base_points = self._rate_points(False, candidates, 1, False)
        if base_points.keys() != set(candidates):
            raise ValueError("dynamic QP requires a complete measured Calibration rate model")
        by_qp: dict[int, list[dict]] = {int(q): [] for q in candidates}
        if self.ref_tier_rows:
            for r in self.ref_tier_rows:
                if not r["intra"] and r["qp"] in by_qp and int(r["reference_stage"]) == 1:
                    by_qp[int(r["qp"])].append(r)
        for q, rows in by_qp.items():
            if not rows:
                by_qp[q] = [r for r in self.rows if not r["intra"] and r["qp"] == q]

        eff_budget = min(sustained_budget_bytes, max(0.0, budget_bytes))
        sustained_feasible: list[tuple[float, float, int]] = []
        base_feasible: list[tuple[float, float, int]] = []
        for qp in candidates:
            base_row = base_points[qp]
            base_cost = float(base_row["wire_bytes_per_frame"]) * count * scale
            if base_cost > budget_bytes:
                continue
            rows = by_qp.get(int(qp), [])
            s5_exact = [r for r in rows if int(r["stage"]) == 5]
            if s5_exact:
                s5_row = s5_exact[0]
            else:
                le5 = [r for r in rows if int(r["stage"]) <= 5]
                s5_row = max(le5, key=lambda r: int(r["stage"])) if le5 else base_row
            s5_cost = float(s5_row["wire_bytes_per_frame"]) * count * scale
            feasible_rows = [
                r for r in rows
                if float(r["wire_bytes_per_frame"]) * count * scale <= eff_budget
            ]
            if feasible_rows:
                best_row = max(feasible_rows, key=lambda r: (_row_vmaf(r), -float(r["wire_bytes_per_frame"])))
            else:
                best_row = base_row
            entry = (_row_vmaf(best_row), -base_cost, int(qp))
            base_feasible.append(entry)
            if s5_cost <= 1.05 * eff_budget:
                sustained_feasible.append(entry)
        if sustained_feasible:
            return max(sustained_feasible)[2]
        if base_feasible:
            return max(base_feasible)[2]
        return int(min(base_points.values(), key=lambda p: p["wire_bytes_per_frame"])["qp"])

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
        scale = 1.0 if intra else max(0.12, float(complexity_scale))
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

    def choose_adaptive_kref_plan(
        self,
        *,
        count: int,
        budget_bytes: float,
        sustained_budget_bytes: float,
        optimistic_budget_bytes: float,
        candidates: tuple[int, ...],
        full_reference_stage: int,
        max_stage: int | None = None,
        complexity_scale: float = 1.0,
        volatile_or_stressed: bool = False,
        severely_congested: bool = False,
    ) -> tuple[int, int]:
        """Select per-frame (qp, k_ref): k_ref=full on calm links, k_ref=1 on stressed/volatile links."""
        if not self.ref_tier_rows or full_reference_stage <= 1:
            qp = self.choose_qp(
                intra=False,
                count=count,
                budget_bytes=budget_bytes,
                candidates=candidates,
                reference_stage=full_reference_stage,
                full=False,
                complexity_scale=complexity_scale,
            )
            return qp, full_reference_stage

        grouped: dict[tuple[int, int], dict[int, dict]] = {}
        for row in self.ref_tier_rows:
            if row["intra"] or row["qp"] not in candidates:
                continue
            stg = int(row["stage"])
            if max_stage is not None and stg > max_stage:
                continue
            grouped.setdefault((int(row["qp"]), int(row["reference_stage"])), {})[stg] = row

        scale = max(0.12, float(complexity_scale))
        eff_budget = min(sustained_budget_bytes, max(0.0, budget_bytes))

        if not volatile_or_stressed:
            calm_best: tuple[float, float, int] | None = None
            calm_fallback: tuple[float, int] | None = None
            calm_limit = max(0.0, budget_bytes)
            for qp in candidates:
                smap = grouped.get((int(qp), full_reference_stage))
                if not smap or full_reference_stage not in smap:
                    continue
                ref_row = smap[full_reference_stage]
                ref_cost = float(ref_row["wire_bytes_per_frame"]) * count * scale
                fb_item = (ref_cost, int(qp))
                if calm_fallback is None or fb_item < calm_fallback:
                    calm_fallback = fb_item
                if ref_cost <= calm_limit:
                    score = (_row_vmaf(ref_row), -ref_cost, int(qp))
                    if calm_best is None or score > calm_best:
                        calm_best = score
            if calm_best is not None:
                return calm_best[2], full_reference_stage
            if calm_fallback is not None and calm_fallback[0] <= max(0.0, sustained_budget_bytes):
                return calm_fallback[1], full_reference_stage

        # Volatile, stressed, or calm-budget-tight fallback -> switch to k_ref=1
        # Dual-anchor C1 rule: S1 <= instant budget and S5 <= 0.95 * sustained budget (prevents self-congestion).
        _ = (optimistic_budget_bytes, severely_congested)
        s_cap_limit = 0.95 * eff_budget
        opt_budget = eff_budget
        cap_feasible: list[tuple[float, float, int]] = []
        base_feasible: list[tuple[float, float, int]] = []
        fallback_costs: list[tuple[float, int]] = []

        for qp in candidates:
            smap = grouped.get((int(qp), 1))
            if not smap or 1 not in smap:
                continue
            s1_row = smap[1]
            s1_cost = float(s1_row["wire_bytes_per_frame"]) * count * scale
            fallback_costs.append((s1_cost, int(qp)))
            if s1_cost > max(0.0, budget_bytes):
                continue
            cap_stg = max(smap)
            cap_row = smap[cap_stg]
            cap_cost = float(cap_row["wire_bytes_per_frame"]) * count * scale
            feasible_rows = [
                r for r in smap.values() if float(r["wire_bytes_per_frame"]) * count * scale <= opt_budget
            ]
            best_row = (
                max(feasible_rows, key=lambda r: (_row_vmaf(r), -float(r["wire_bytes_per_frame"])))
                if feasible_rows
                else s1_row
            )
            entry = (_row_vmaf(best_row), -s1_cost, int(qp))
            base_feasible.append(entry)
            if cap_cost <= s_cap_limit:
                cap_feasible.append(entry)

        if cap_feasible:
            return max(cap_feasible)[2], 1
        if base_feasible:
            return max(base_feasible)[2], 1
        if fallback_costs:
            return min(fallback_costs)[1], 1
        qp = self.choose_qp(
            intra=False,
            count=count,
            budget_bytes=budget_bytes,
            candidates=candidates,
            reference_stage=1,
            full=False,
            complexity_scale=complexity_scale,
        )
        return qp, 1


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
