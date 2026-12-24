"""Unit tests for the primary Sumi-BI-DynRef scheme (dynamic k_ref + zero-opportunity-cost suffix)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from benchmarks import run_bi_rtc_eval as bi_eval
from benchmarks import run_rtc_phase2_verify as p2v
from sumi.backends.contracts import (
    CodecCapabilities,
    CodecIdentity,
    PrefixPoint,
    ReferenceDependency,
    make_unit,
)
from sumi.backends.registry import BackendConfig
from sumi.config import Config, NetworkConfig, StreamingConfig, load_config
from sumi.estimator import StagePriorEstimator
from sumi.media import FrameBatch
from sumi.protocol import Hello
from sumi.scheduler import AdaptiveScheduler, Policy, SendState, UnitView
from sumi.streaming import StreamSender

ROOT = Path(__file__).resolve().parents[2]


def _bi_dynref_prior() -> StagePriorEstimator:
    """Synthetic calibrated BI dynamic-reference prior with k_ref in {1, 2, 4, 8}."""
    rows: list[dict] = []
    ref_tier_rows: list[dict] = []
    specs = {
        8: {
            1: [(1, 1_500, 56.0), (2, 2_200, 58.0)],
            2: [(1, 1_500, 55.5), (2, 2_200, 60.0), (4, 2_600, 60.8), (8, 3_000, 61.2)],
        },
        32: {
            2: [(1, 2_400, 74.0), (2, 3_600, 79.0), (4, 4_500, 80.0), (8, 5_200, 80.5)],
            4: [(4, 4_600, 80.6), (6, 5_000, 80.9), (8, 5_300, 81.1)],
            8: [(8, 5_400, 81.3)],
        },
        48: {
            2: [(1, 4_200, 83.0), (2, 6_500, 88.5), (4, 8_200, 89.2), (8, 9_500, 89.5)],
            4: [(4, 8_300, 89.7), (6, 9_100, 90.0), (8, 9_700, 90.2)],
            8: [(8, 9_800, 90.5)],
        },
        63: {
            2: [(1, 7_000, 88.0), (2, 10_500, 93.0), (4, 13_200, 93.6), (8, 15_500, 94.0)],
            4: [(4, 13_000, 94.0), (6, 14_400, 94.6), (8, 15_200, 95.0)],
            8: [(8, 15_400, 95.3)],
        },
    }
    for qp, tiers in specs.items():
        intra_row = {
            "intra": True, "qp": qp, "stage": 1,
            "wire_bytes_per_frame": 12_000 + qp * 150, "vmaf": 70.0 + qp * 0.35, "decode_ms": 20.0,
        }
        rows.append(intra_row)
        ref_tier_rows.append({**intra_row, "reference_stage": 1})
        for kref, stage_pts in tiers.items():
            for stg, wb, vmaf in stage_pts:
                row = {
                    "intra": False, "qp": qp, "reference_stage": kref, "stage": stg,
                    "wire_bytes_per_frame": wb, "vmaf": vmaf, "decode_ms": 13.0,
                }
                ref_tier_rows.append(row)
                if kref == 2:
                    rows.append({k: v for k, v in row.items() if k != "reference_stage"})
    return StagePriorEstimator(rows=rows, ref_tier_rows=ref_tier_rows)


def test_sumi_bi_dynref_config_preset_validates() -> None:
    cfg = load_config(ROOT / "configs/sumi_bi_dynref.yaml")
    assert cfg.codec.backend == "pht_ld"
    assert cfg.codec.variant == "drec"
    assert cfg.codec.layers == 8
    assert cfg.codec.reference_stage == 8
    assert cfg.network.transport == "udp"
    assert cfg.network.udp_fec is True
    assert cfg.streaming.mode == "live"
    assert cfg.streaming.policy == "deadline_mpc"
    assert cfg.streaming.delay_ms == 150
    assert cfg.streaming.compact_ld is True
    assert cfg.streaming.overlap_pre_decode is True
    assert cfg.streaming.cancel_post_encode_opt is True
    assert cfg.streaming.adaptive_suffix is True
    assert cfg.streaming.budget_aware_suffix is True

    with pytest.raises(ValueError, match="budget_aware_suffix requires adaptive_suffix"):
        Config(
            codec=BackendConfig("pht_ld", variant="drec", layers=8, reference_stage=8),
            streaming=StreamingConfig(
                mode="live",
                policy="deadline_mpc",
                cancel_post_encode_opt=True,
                adaptive_suffix=False,
                budget_aware_suffix=True,
            ),
        ).validate()


def test_choose_bi_dynamic_plan_promotion_and_zero_opportunity_cost() -> None:
    prior = _bi_dynref_prior()
    candidates = (8, 32, 48, 63)

    # Constrained/lossy link (allow_promo=False): never promotes beyond k_ref=2 even at max QP.
    qp, kref = prior.choose_bi_dynamic_plan(
        count=1, budget_bytes=40_000.0, sustained_budget_bytes=40_000.0,
        eff_bytes_s=1_200_000.0, candidates=candidates, allow_promo=False, compact_ld=True,
    )
    assert (qp, kref) == (63, 2)

    # Severe bandwidth starvation below min_qp k_ref=2 cost falls back to emergency k_ref=1.
    qp, kref = prior.choose_bi_dynamic_plan(
        count=1, budget_bytes=1_600.0, sustained_budget_bytes=1_600.0,
        eff_bytes_s=50_000.0, candidates=candidates, allow_promo=False, compact_ld=True,
    )
    assert (qp, kref) == (8, 1)

    # Zero-opportunity-cost rule: below QP_max (budget fits QP=48 r=2, not QP=63 r=2), stay at r=2.
    qp, kref = prior.choose_bi_dynamic_plan(
        count=1, budget_bytes=9_000.0, sustained_budget_bytes=9_000.0,
        eff_bytes_s=600_000.0, candidates=candidates, allow_promo=True, compact_ld=True,
    )
    assert (qp, kref) == (48, 2)

    # Clean headroom saturating QP=63 promotes k_ref=2 -> 4 when r=4 fits within cushion but r=8 does not.
    qp, kref = prior.choose_bi_dynamic_plan(
        count=1, budget_bytes=20_000.0, sustained_budget_bytes=24_000.0,
        eff_bytes_s=750_000.0, candidates=candidates, allow_promo=True, compact_ld=True,
    )
    assert (qp, kref) == (63, 4)

    # High headroom saturating QP=63 promotes all the way to k_ref=8.
    qp, kref = prior.choose_bi_dynamic_plan(
        count=1, budget_bytes=35_000.0, sustained_budget_bytes=35_000.0,
        eff_bytes_s=1_200_000.0, candidates=candidates, allow_promo=True, compact_ld=True,
    )
    assert (qp, kref) == (63, 8)


def test_budget_aware_suffix_options_gating() -> None:
    prior = _bi_dynref_prior()
    sched = AdaptiveScheduler(
        Policy.MPC, prior, prior, vod=False, adaptive_suffix=True, budget_aware_suffix=True,
    )
    codec_id = CodecIdentity("pht_ld", "drec", "a" * 40, ("b" * 64,), "pht2-l8-r8-bi-test")
    batch = FrameBatch(np.zeros((1, 3, 64, 64), dtype=np.uint8), (1,), (33_333,))
    pts = tuple(PrefixPoint(s, 3_000 + s * 1_500) for s in range(1, 9))
    unit = make_unit(
        batch, codec_id, b"\x00" * pts[-1].end_offset, pts, qp=63,
        parent=ReferenceDependency(0, 1), reference_stage=4, reference_version=1,
    )
    d = unit.descriptor
    clean_state = SendState(
        now=0.10, available=0.10, decoder_available=0.10,
        goodput=1_200_000.0, harmonic_goodput=1_200_000.0, one_way=0.015,
        unconfirmed_bytes=0, observed_decode_ms=13.0, loss_ewma=0.0,
        congestion_alpha=0.0, queue_ms=0.0, rttvar_ms=1.0, recent_rtx=False,
        frame_period_s=1.0 / 30.0, notsent_bytes=0,
    )

    # Mandatory base prefix [0, end(4)) is always emitted first.
    v_base = UnitView(d, 0, 0, 0, deadline=0.25, reference_needed=True, budget_bytes=30_000.0, qp_capped=True)
    dec_base = sched.choose((v_base,), clean_state)
    assert dec_base is not None and dec_base.stage == 4

    # Not QP-capped: suffix is strictly suppressed.
    v_uncapped = UnitView(
        d, d.end_offset(4), 0, 0, deadline=0.25, reference_needed=True, budget_bytes=30_000.0, qp_capped=False,
    )
    assert sched.choose((v_uncapped,), clean_state) is None

    # QP-capped on congested/queued link: suffix is suppressed.
    queued_state = SendState(
        now=0.10, available=0.10, decoder_available=0.10,
        goodput=1_200_000.0, harmonic_goodput=1_200_000.0, one_way=0.015,
        unconfirmed_bytes=0, observed_decode_ms=13.0, loss_ewma=0.0,
        congestion_alpha=0.0, queue_ms=5.0, rttvar_ms=1.0, recent_rtx=False,
        frame_period_s=1.0 / 30.0, notsent_bytes=0,
    )
    v_capped = UnitView(
        d, d.end_offset(4), 0, 0, deadline=0.25, reference_needed=True, budget_bytes=30_000.0, qp_capped=True,
    )
    assert sched.choose((v_capped,), queued_state) is None

    # QP-capped on clean high-headroom link: admits calibrated suffix stages (> 4).
    dec_suf = sched.choose((v_capped,), clean_state)
    assert dec_suf is not None and dec_suf.stage > 4


def test_stream_sender_bi_dynref_guards_and_qp_capped() -> None:
    prior = _bi_dynref_prior()
    caps = CodecCapabilities(
        1, 8, reference_stage=8, qp_candidates=(8, 32, 48, 63),
        incremental_entropy_decode=True, max_active_decode_sessions=1,
    )
    codec_id = CodecIdentity("pht_ld", "drec", "a" * 40, ("b" * 64,), "pht2-l8-r8-bi-test")
    cfg = Config(
        codec=BackendConfig("pht_ld", variant="drec", layers=8, reference_stage=8),
        network=NetworkConfig(
            bandwidth_mbps=10.0, initial_estimate_mbps=10.0, rtt_ms=20.0, pacing="kernel", transport="udp",
        ),
        streaming=StreamingConfig(
            mode="live", policy="deadline_mpc", delay_ms=150, gop_frames=10,
            compact_ld=True, cancel_post_encode_opt=True, overlap_pre_decode=True,
            adaptive_suffix=True, budget_aware_suffix=True,
        ),
    ).validate()
    pts_us = tuple(i * 33_333 for i in range(20))
    hello = Hello(1, codec_id, caps, 64, 64, 30.0, pts_us, "live", 150)
    sched = AdaptiveScheduler(
        Policy.MPC, prior, prior, vod=False, adaptive_suffix=True, budget_aware_suffix=True,
    )
    tx = StreamSender(hello, cfg, sched)
    tx._last_intra_frame = 0

    # Clean high-headroom frame away from periodic intra promotes k_ref to 8.
    qp, kref = tx.choose_encoding_plan(2, 1, intra=False, now=0.06, available=0.06, allow_dynamic_ref=True)
    assert (qp, kref) == (63, 8)
    assert tx._pending_plan_meta[2][1] is True

    # Near periodic I-frame (gop=10, frame=8 >= 10 - 3) clamps k_ref back to 2 and disables qp_capped.
    _qp_near, kref_near = tx.choose_encoding_plan(8, 1, intra=False, now=0.26, available=0.26, allow_dynamic_ref=True)
    assert kref_near == 2
    assert tx._pending_plan_meta[8][1] is False

    # Dense-QP upward slew cap clamps promoted k_ref back to 2 and disables qp_capped.
    dense_caps = CodecCapabilities(
        1, 8, reference_stage=8, qp_candidates=tuple(range(8, 64)),
        incremental_entropy_decode=True, max_active_decode_sessions=1,
    )
    dense_hello = Hello(1, codec_id, dense_caps, 64, 64, 30.0, pts_us, "live", 150)
    tx_dense = StreamSender(dense_hello, cfg, sched)
    tx_dense._last_intra_frame = 0
    tx_dense._last_encoded_qp = 40
    qp_slew, kref_slew = tx_dense.choose_encoding_plan(
        2, 1, intra=False, now=0.06, available=0.06, allow_dynamic_ref=True,
    )
    assert qp_slew == 46
    assert kref_slew == 2
    assert tx_dense._pending_plan_meta[2][1] is False


def test_benchmark_specs_promote_bi_dynref_and_drop_intermediates() -> None:
    assert "pht_ld_bi_kref8" in p2v.CODEC_WORKERS
    assert "pht_ld_bi_kref2" not in p2v.CODEC_WORKERS
    assert "PHT_bi_dynref" in p2v.METHOD_SPECS
    for removed in ("PHT_bi_k2_Only", "PHT_bi_k2_AdaptiveSuffix", "PHT_bi_k2_AdaptiveSuffix_v2"):
        assert removed not in p2v.METHOD_SPECS
        assert removed not in bi_eval.DEFAULT_METHODS
        assert removed not in bi_eval.METHOD_REF_STAGE
    assert "PHT_bi_dynref" in bi_eval.DEFAULT_METHODS
    assert bi_eval.DEFAULT_OUT.name == "rtc_eval_dynref"
