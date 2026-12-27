"""Measured rate, quality, and decode cost priors kept outside codec payloads."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

from .backends.contracts import CodecIdentity, QualityEstimate, UnitDescriptor
from .backends.ld_wire import LD_OVERHEAD, native_overhead


def _row_cost(row: dict, count: int, scale: float, *, compact_ld: bool = False) -> float:
    cost = float(row["wire_bytes_per_frame"]) * count * scale
    if compact_ld and not row["intra"]:
        saving = native_overhead(int(row["stage"])) - LD_OVERHEAD
        if saving > 0:
            cost = max(float(LD_OVERHEAD + 8) * count, cost - saving * count)
    return cost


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
                  reference_stage: int, full: bool, complexity_scale: float = 1.0,
                  compact_ld: bool = False) -> int:
        stage = 1 if intra else reference_stage
        points = self._rate_points(intra, candidates, stage, full)
        if points.keys() != set(candidates):
            raise ValueError("dynamic QP requires a complete measured Calibration rate model")
        scale = 1.0 if intra else max(0.12, float(complexity_scale))
        feasible = [
            p for p in points.values()
            if _row_cost(p, count, scale, compact_ld=compact_ld) <= budget_bytes
        ]
        if feasible:
            return int(max(feasible, key=lambda p: (
                (p["vmaf"] / 2.5) if "vmaf" in p else p["quality"], -p["wire_bytes_per_frame"]
            ))["qp"])
        return int(min(points.values(), key=lambda p: p["wire_bytes_per_frame"])["qp"])

    def choose_risk_aware_qp(
        self,
        *,
        count: int,
        budget_bytes: float,
        sustained_budget_bytes: float,
        candidates: tuple[int, ...],
        reference_stage: int,
        full: bool,
        complexity_scale: float = 1.0,
        compact_ld: bool = False,
        rttvar_ms: float = 2.0,
        queue_ms: float = 0.0,
        loss_ewma: float = 0.0,
        one_way_s: float = 0.018,
        slack_s: float = 0.080,
        frame_period_s: float = 1.0 / 30.0,
        effective_bytes_s: float = 0.0,
        mss_bytes: int = 1140,
    ) -> int:
        """Select monolithic QP using the exact Cantelli + geometric-NACK utility objective.

        Specializes ``choose_unified_bi_plan(..., opportunistic_suffix=True)`` to a single-tier
        monolithic frame (no optional enhancement suffix):
            E[U(q)] = P_dl(c(q)) * P_q(c(q)) * V(q)
        subject to ``c(q) <= budget_bytes`` and ``c(q) <= sustained_budget_bytes``.
        """
        points = self._rate_points(False, candidates, reference_stage, full)
        if points.keys() != set(candidates):
            raise ValueError("dynamic QP requires a complete measured Calibration rate model")
        scale = max(0.12, float(complexity_scale))
        tau_s = max(1e-3, float(frame_period_s))
        rv_s = max(1e-4, float(rttvar_ms) / 1000.0)
        dq_s = max(0.0, float(queue_ms) / 1000.0)
        p_loss = min(0.5, max(0.0, float(loss_ewma)))
        rtt_s = max(0.002, 2.0 * float(one_way_s))
        rate_bps = max(
            1.0,
            float(effective_bytes_s) if effective_bytes_s > 0.0 else sustained_budget_bytes / tau_s,
        )
        mss = max(1.0, float(mss_bytes))

        all_costs: dict[int, float] = {}
        feasible: list[tuple[int, float, float]] = []  # (qp, util, cost)
        for qp in candidates:
            row = points[qp]
            ck = _row_cost(row, count, scale, compact_ld=compact_ld)
            all_costs[int(qp)] = ck
            if ck > budget_bytes or ck > sustained_budget_bytes:
                continue
            p_dl, p_q = _cantelli_nack_survival(
                ck,
                slack_s=slack_s,
                rate_bps=rate_bps,
                tau_s=tau_s,
                rv_s=rv_s,
                dq_s=dq_s,
                p_loss=p_loss,
                rtt_s=rtt_s,
                mss_bytes=mss,
            )
            util = p_dl * p_q * _row_vmaf(row)
            feasible.append((int(qp), util, ck))
        if not feasible:
            return min(all_costs, key=lambda q: all_costs[q])
        best = max(feasible, key=lambda item: (item[1], -item[2]))
        return best[0]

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
        compact_ld: bool = False,
    ) -> tuple[int, int]:
        scale = 1.0 if intra else max(0.12, float(complexity_scale))
        if intra or full or not allow_dynamic_ref or not self.ref_tier_rows:
            qp = self.choose_qp(
                intra=intra, count=count, budget_bytes=budget_bytes,
                candidates=candidates, reference_stage=reference_stage, full=full,
                complexity_scale=scale, compact_ld=compact_ld,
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
                complexity_scale=scale, compact_ld=compact_ld,
            )
            return qp, reference_stage

        sustained = budget_bytes if sustained_budget_bytes is None else sustained_budget_bytes

        ref_costs: dict[tuple[int, int], float] = {}
        feasible: list[tuple[int, int]] = []
        min_qp = min(candidates)
        min_qp_full_row = grouped.get((min_qp, reference_stage), {}).get(reference_stage)
        min_qp_full_cost = (
            _row_cost(min_qp_full_row, count, scale, compact_ld=compact_ld)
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
            ref_cost = _row_cost(ref_row, count, scale, compact_ld=compact_ld)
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
                if stg >= k_ref and _row_cost(r, count, scale, compact_ld=compact_ld) <= budget_bytes
            )
            rank_key = (best_vmaf, int(k_ref == reference_stage), -ref_costs[(qp, k_ref)])
            if best_key is None or rank_key > best_key:
                best_key = rank_key
                best_plan = (qp, k_ref)
        return best_plan

    def expected_suffix_ratio(self, *, qp: int, reference_stage: int = 2) -> float | None:
        """Return calibration (stage8 - stage2) / stage2 byte ratio at the given QP."""
        r2 = None
        r8 = None
        for row in self.ref_tier_rows:
            if row["intra"] or int(row["qp"]) != qp:
                continue
            kr = int(row["reference_stage"])
            st = int(row["stage"])
            if kr == 2 and st == 2:
                r2 = float(row["wire_bytes_per_frame"])
            if kr == reference_stage and st == 8:
                r8 = float(row["wire_bytes_per_frame"])
        if r8 is None:
            for row in self.ref_tier_rows:
                if not row["intra"] and int(row["qp"]) == qp and int(row["reference_stage"]) == 2 and int(row["stage"]) == 8:
                    r8 = float(row["wire_bytes_per_frame"])
                    break
        if r2 is None or r8 is None or r2 <= 0.0:
            return None
        return max(0.02, (r8 - r2) / r2)

    def choose_unified_bi_plan(
        self,
        *,
        count: int,
        budget_bytes: float,
        sustained_budget_bytes: float,
        enh_budget_bytes: float | None = None,
        candidates: tuple[int, ...],
        complexity_scale: float = 1.0,
        suffix_scale: float = 1.0,
        prev_ref_stage: int = 2,
        clean_for_enh: bool = True,
        allow_ref_up: bool = True,
        compact_ld: bool = False,
        max_ref_stage: int = 8,
        ref_budget_share: float = 1.0,
        opportunistic_suffix: bool = False,
        opt_window_survival: bool = False,
        rttvar_ms: float = 2.0,
        queue_ms: float = 0.0,
        loss_ewma: float = 0.0,
        one_way_s: float = 0.018,
        slack_s: float = 0.080,
        frame_period_s: float = 1.0 / 30.0,
        effective_bytes_s: float = 0.0,
        mss_bytes: int = 1140,
    ) -> tuple[int, int]:
        """Unified joint (QP, k_ref in {1,2,4,8}) RD optimizer.

        When ``opportunistic_suffix=True``, eliminates all hand-tuned regime gates and piecewise
        budget shares by maximizing distribution-free Cantelli expected displayed quality:
            E[U(q, r)] = P_dl(q, r) * P_q(q, r) * (V_ref(q, r) + P_opt * (V_disp(q, r, s*) - V_ref))
        where P_dl models deadline survival under RTT jitter + geometric NACK retransmission
        variance, P_q models single-frame queue-stability survival, and P_opt models unreliable
        scavenger suffix survival.
        """
        scale = max(0.12, float(complexity_scale))
        gamma = min(2.0, max(0.25, float(suffix_scale)))
        gain_gamma = min(1.0, gamma)
        grouped: dict[tuple[int, int], dict[int, dict]] = {}
        for row in self.ref_tier_rows:
            if row["intra"] or row["qp"] not in candidates:
                continue
            key = (int(row["qp"]), int(row["reference_stage"]))
            grouped.setdefault(key, {})[int(row["stage"])] = row
        if not grouped:
            qp = self.choose_qp(
                intra=False, count=count, budget_bytes=budget_bytes,
                candidates=candidates, reference_stage=2, full=False,
                complexity_scale=scale, compact_ld=compact_ld,
            )
            return qp, 2

        min_qp = min(candidates)
        min_r2_row = grouped.get((min_qp, 2), {}).get(2)
        min_r2_cost = (
            _row_cost(min_r2_row, count, scale, compact_ld=compact_ld)
            if min_r2_row is not None else None
        )
        allow_min_r1 = (min_r2_cost is None) or (sustained_budget_bytes < min_r2_cost)
        prev_kr = prev_ref_stage if prev_ref_stage in (2, 4, 8) else 2
        if prev_kr > max_ref_stage:
            prev_kr = min(max_ref_stage, 2)
        switch_hysteresis_vmaf = 0.25
        ref_cap_bytes = (
            budget_bytes
            if ref_budget_share >= 1.0
            else min(
                budget_bytes,
                max(
                    min_r2_cost or 0.0,
                    float(ref_budget_share) * min(budget_bytes, sustained_budget_bytes),
                ),
            )
        )
        tau_s = max(1e-3, float(frame_period_s))
        rv_s = max(1e-4, float(rttvar_ms) / 1000.0)
        dq_s = max(0.0, float(queue_ms) / 1000.0)
        p_loss = min(0.5, max(0.0, float(loss_ewma)))
        rtt_s = max(0.002, 2.0 * float(one_way_s))
        rate_bps = max(
            1.0,
            float(effective_bytes_s) if effective_bytes_s > 0.0 else sustained_budget_bytes / tau_s,
        )
        mss = max(1.0, float(mss_bytes))
        b_tot_opt = min(budget_bytes, sustained_budget_bytes * (1.0 - p_loss))

        all_costs: dict[tuple[int, int], float] = {}
        feasible: list[tuple[int, int, float, float]] = []  # (qp, kr, util, cost)
        feasible_clean_r4: list[tuple[int, int, float, float]] = []
        for qp in candidates:
            stages_r2 = grouped.get((qp, 2), {})
            row2 = stages_r2.get(2)
            c2 = _row_cost(row2, count, scale, compact_ld=compact_ld) if row2 is not None else None
            v2 = _row_vmaf(row2) if row2 is not None else None
            row2_full = stages_r2.get(8)
            row4_full = grouped.get((qp, 4), {}).get(8)
            r4_closed_loop_wire_dom = bool(
                opt_window_survival
                and allow_ref_up
                and row2_full is not None
                and row4_full is not None
                and float(row4_full["wire_bytes_per_frame"]) < 0.96 * float(row2_full["wire_bytes_per_frame"])
            )

            for kr in (1, 2, 4, 8):
                if kr > max_ref_stage:
                    continue
                if kr == 1 and (qp > min_qp or not allow_min_r1):
                    continue
                if not opportunistic_suffix and kr > 2 and not clean_for_enh:
                    continue
                if opt_window_survival:
                    if kr > 2 and not allow_ref_up:
                        continue
                elif kr > max(2, prev_kr) and not allow_ref_up:
                    continue
                stages_k = grouped.get((qp, kr), {})
                row_k = stages_k.get(kr)
                if row_k is None:
                    continue
                raw_ck = _row_cost(row_k, count, scale, compact_ld=compact_ld)
                if kr > 2 and c2 is not None:
                    ck = c2 + gamma * max(0.0, raw_ck - c2)
                else:
                    ck = raw_ck
                all_costs[(qp, kr)] = ck
                vk = _row_vmaf(row_k)

                if opportunistic_suffix:
                    if ck > budget_bytes or ck > sustained_budget_bytes:
                        continue
                    if ref_budget_share < 1.0 and kr >= 2 and ck > ref_cap_bytes:
                        continue
                    p_dl, p_q = _cantelli_nack_survival(
                        ck,
                        slack_s=slack_s,
                        rate_bps=rate_bps,
                        tau_s=tau_s,
                        rv_s=rv_s,
                        dq_s=dq_s,
                        p_loss=p_loss,
                        rtt_s=rtt_s,
                        mss_bytes=mss,
                    )
                    v_disp = vk
                    dn_opt = 0
                    for stg, r_stg in stages_k.items():
                        if stg <= kr:
                            continue
                        raw_cs = _row_cost(r_stg, count, scale, compact_ld=compact_ld)
                        cs = (c2 + gamma * max(0.0, raw_cs - c2)) if c2 is not None else raw_cs
                        if cs <= b_tot_opt:
                            vs = _row_vmaf(r_stg)
                            if vs > v_disp:
                                v_disp = vs
                                dn_opt = max(0, math.ceil((cs - ck) / mss))
                    p_opt = ((1.0 - p_loss) ** dn_opt) * (tau_s / (tau_s + dq_s))
                    vk_eff = (v2 + gain_gamma * max(0.0, vk - v2)) if (kr > 2 and v2 is not None) else vk
                    v_disp_eff = (
                        (v2 + gain_gamma * max(0.0, v_disp - v2))
                        if (v2 is not None and v_disp > v2)
                        else v_disp
                    )
                    v_eff = vk_eff + p_opt * max(0.0, v_disp_eff - vk_eff)
                    if opt_window_survival:
                        # Asymmetric hysteresis: zero inertia to drop mandatory risk (kr < prev_kr);
                        # gentle inertia on clean links when upgrading to r=4.
                        if kr > prev_kr and kr >= 2:
                            hyst = 0.05 if (p_loss < 0.005 and dq_s < 0.002) else switch_hysteresis_vmaf
                            v_eff = max(0.0, v_eff - hyst)
                    elif kr != prev_kr and kr >= 2:
                        v_eff = max(0.0, v_eff - switch_hysteresis_vmaf)
                    util = p_dl * p_q * v_eff
                    item = (qp, kr, util, ck)
                    feasible.append(item)
                    if kr == 4 and r4_closed_loop_wire_dom and (clean_for_enh or p_dl >= 0.90):
                        feasible_clean_r4.append(item)
                    continue

                enh_cap = sustained_budget_bytes if enh_budget_bytes is None else enh_budget_bytes
                if kr > 2:
                    if ck > budget_bytes or ck > enh_cap:
                        continue
                elif kr == 2:
                    if ck > ref_cap_bytes:
                        continue
                else:
                    if ck > budget_bytes:
                        continue
                if kr > 2 and v2 is not None:
                    util = v2 + gain_gamma * max(0.0, vk - v2)
                else:
                    util = vk
                if kr != prev_kr and kr >= 2:
                    util -= switch_hysteresis_vmaf
                feasible.append((qp, kr, util, ck))

        if not feasible:
            if not all_costs:
                return min_qp, 2
            return min(all_costs, key=lambda k: (all_costs[k], -k[1]))
        if feasible_clean_r4:
            # On clean, zero-loss, stable-trendline links where the codec's own closed-loop prior
            # shows r=4 saves >=4% total S8 wire bytes over weak-reference r=2 (e.g. BI-Split-L8
            # at QP>=28, never BI-v1 or low-QP crises), prefer the wire-optimal r=4 tier.
            best = max(feasible_clean_r4, key=lambda item: (item[2], -item[3]))
            return best[0], best[1]
        feas_ge2_qps = {q for (q, kr, _, _) in feasible if kr >= 2}
        feasible = [item for item in feasible if item[1] >= 2 or item[0] not in feas_ge2_qps]
        best = max(feasible, key=lambda item: (item[2], int(item[1] >= 2), -item[3]))
        return best[0], best[1]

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


def _cantelli_nack_survival(
    cost_bytes: float,
    *,
    slack_s: float,
    rate_bps: float,
    tau_s: float,
    rv_s: float,
    dq_s: float,
    p_loss: float,
    rtt_s: float,
    mss_bytes: float = 1140.0,
) -> tuple[float, float]:
    """Return (P_dl, P_q) under Cantelli + stateful P-frame chain geometric-NACK variance.

    In a sequential P-frame chain with frame interval ``tau_s``, a mandatory NACK stall on
    any of the ``K_chain = 1 + rtt_s / tau_s`` in-flight dependent frames blocks downstream
    reference decoding. By additivity of expectation and variance across the ``K_chain``
    dependent frames (and identically zero when ``p_loss == 0``),
        mu_rtx  = K_chain * q1 / (1 - p) * RTT
        var_rtx = K_chain * q1 * (1 - q1 + p) / (1 - p)^2 * RTT^2
    """
    inv_1mp = 1.0 / max(0.5, 1.0 - p_loss)
    n_ref = max(1, math.ceil(cost_bytes / max(1.0, mss_bytes)))
    q1 = 1.0 - ((1.0 - p_loss) ** n_ref)
    k_chain = 1.0 + rtt_s / max(1e-3, tau_s)
    mu_rtx = k_chain * q1 * inv_1mp * rtt_s
    var_rtx = k_chain * q1 * (1.0 - q1 + p_loss) * (inv_1mp * inv_1mp) * (rtt_s * rtt_s)
    m_dl = max(0.0, float(slack_s) - cost_bytes / max(1.0, rate_bps) - mu_rtx)
    var_dl = rv_s * rv_s + var_rtx
    p_dl = (m_dl * m_dl) / (var_dl + m_dl * m_dl) if (var_dl + m_dl * m_dl) > 0.0 else 0.0
    m_tau = max(0.0, tau_s - dq_s - cost_bytes / max(1.0, rate_bps * (1.0 - p_loss)))
    p_q = (m_tau * m_tau) / (rv_s * rv_s + m_tau * m_tau)
    return p_dl, p_q


def _row_vmaf(row: dict) -> float:
    return float(row["vmaf"]) if "vmaf" in row else float(row["quality"]) * 2.5


def _check_codec(document: dict, codec: CodecIdentity | None) -> None:
    if codec is not None and document.get("codec") != json.loads(json.dumps(asdict(codec))):
        raise ValueError("prediction table belongs to a different backend or checkpoint")
