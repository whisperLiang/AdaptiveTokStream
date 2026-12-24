"""Unit tests for the primary Sumi scheme and matched Native baseline.

Covers:
  - configs/sumi.yaml and configs/native.yaml preset validation & config invariants
  - Scheme 1a: Leaky-bucket amortization + strict congestion revert + phase-aware scaling
  - Scheme 1b: Unified joint (QP, k_ref in {1, 2, 4, 8}) RD planner with suffix energy
    scaling (gamma), jitter-adjusted enhancement capacity, switching hysteresis, and slew cap
  - Scheme 2: Cancelable Suffix-as-a-Probe (credit, delivery unlock, TIER_OPT decoupling)
  - Benchmark method registry: Sumi & Native promoted; transitional variants removed
"""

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
from sumi.udp_transport import (
    FeedbackPayload,
    TIER_BASE,
    TIER_OPT,
    UdpCongestionControl,
    UdpSendScheduler,
)

ROOT = Path(__file__).resolve().parents[2]


def _bi_prior() -> StagePriorEstimator:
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


def test_sumi_and_native_config_presets_validate() -> None:
    sumi_cfg = load_config(ROOT / "configs/sumi.yaml")
    assert sumi_cfg.codec.backend == "pht_ld"
    assert sumi_cfg.codec.variant == "drec"
    assert sumi_cfg.codec.layers == 8
    assert sumi_cfg.codec.reference_stage == 8
    assert sumi_cfg.network.transport == "udp"
    assert sumi_cfg.network.udp_fec is True
    assert sumi_cfg.streaming.mode == "live"
    assert sumi_cfg.streaming.policy == "deadline_mpc"
    assert sumi_cfg.streaming.delay_ms == 150
    assert sumi_cfg.streaming.compact_ld is True
    assert sumi_cfg.streaming.overlap_pre_decode is True
    assert sumi_cfg.streaming.cancel_post_encode_opt is True
    assert sumi_cfg.streaming.adaptive_suffix is True
    assert sumi_cfg.streaming.leaky_bucket_budget is True
    assert sumi_cfg.streaming.unified_rd_planner is True
    assert sumi_cfg.streaming.suffix_probe is True

    native_cfg = load_config(ROOT / "configs/native.yaml")
    assert native_cfg.codec.backend == "native_ld"
    assert native_cfg.network.transport == "udp"
    assert native_cfg.network.udp_fec is True
    assert native_cfg.streaming.mode == "live"
    assert native_cfg.streaming.policy == "qp_only"
    assert native_cfg.streaming.leaky_bucket_budget is True
    assert native_cfg.streaming.unified_rd_planner is False
    assert native_cfg.streaming.suffix_probe is False

    with pytest.raises(ValueError, match="suffix_probe requires adaptive_suffix"):
        Config(
            codec=BackendConfig("pht_ld", variant="drec", layers=8, reference_stage=8),
            streaming=StreamingConfig(
                mode="live",
                policy="deadline_mpc",
                cancel_post_encode_opt=True,
                adaptive_suffix=False,
                suffix_probe=True,
            ),
        ).validate()

    with pytest.raises(ValueError, match="unified_rd_planner requires"):
        Config(
            codec=BackendConfig("pht_ld", variant="drec", layers=8, reference_stage=5),
            streaming=StreamingConfig(
                mode="live",
                policy="deadline_mpc",
                unified_rd_planner=True,
            ),
        ).validate()

    with pytest.raises(ValueError, match="leaky_bucket_budget requires live mode"):
        Config(
            codec=BackendConfig("native_ld", variant="drec"),
            streaming=StreamingConfig(mode="vod", policy="qp_only", leaky_bucket_budget=True),
        ).validate()


def test_leaky_bucket_amortizes_clean_overshoot_and_reverts_on_congestion() -> None:
    clean_state = SendState(
        now=1.0, available=1.0, decoder_available=1.0, goodput=639_000.0, one_way=0.008,
        unconfirmed_bytes=23_800, observed_decode_ms=14.0, harmonic_goodput=639_000.0,
        queue_ms=0.0, loss_ewma=0.0, recent_rtx=False,
    )
    deadline = 1.0 + 0.150
    dur = 1.0 / 30.0
    strict = AdaptiveScheduler.encoding_budget(clean_state, deadline, dur, intra_boost=False, leaky_bucket=False)
    leaky = AdaptiveScheduler.encoding_budget(clean_state, deadline, dur, intra_boost=False, leaky_bucket=True)
    assert strict.budget_bytes == 0.0
    assert leaky.budget_bytes > 5_000.0
    assert leaky.budget_bytes + clean_state.unconfirmed_bytes <= 0.50 * leaky.slack_s * leaky.effective_bytes_s + 1.0

    # Under real standing queue (q_ms >= 8.0), leaky bucket reverts strictly to single-frame drain.
    cong_state = SendState(
        now=1.0, available=1.0, decoder_available=1.0, goodput=639_000.0, one_way=0.008,
        unconfirmed_bytes=23_800, observed_decode_ms=14.0, harmonic_goodput=639_000.0,
        queue_ms=12.0, loss_ewma=0.0, recent_rtx=False,
    )
    leaky_cong = AdaptiveScheduler.encoding_budget(cong_state, deadline, dur, intra_boost=False, leaky_bucket=True)
    assert leaky_cong.budget_bytes == 0.0


def test_unified_bi_plan_adapts_by_suffix_energy_jitter_and_hysteresis() -> None:
    prior = _bi_prior()
    cands = (8, 32, 48, 63)

    # Low suffix-energy content (gamma=0.35): stays at r=2 when budget only covers r=2,
    # promotes to r=4 at 12 kB, and r=8 at 18 kB.
    assert prior.choose_unified_bi_plan(
        count=1, budget_bytes=10_800.0, sustained_budget_bytes=10_800.0,
        candidates=cands, complexity_scale=1.0, suffix_scale=0.35, prev_ref_stage=2,
        clean_for_enh=True, compact_ld=True,
    ) == (63, 2)
    assert prior.choose_unified_bi_plan(
        count=1, budget_bytes=12_000.0, sustained_budget_bytes=12_000.0,
        candidates=cands, complexity_scale=1.0, suffix_scale=0.35, prev_ref_stage=2,
        clean_for_enh=True, compact_ld=True,
    ) == (63, 4)
    assert prior.choose_unified_bi_plan(
        count=1, budget_bytes=18_000.0, sustained_budget_bytes=18_000.0,
        candidates=cands, complexity_scale=1.0, suffix_scale=0.35, prev_ref_stage=2,
        clean_for_enh=True, compact_ld=True,
    ) == (63, 8)

    # High suffix-energy content (gamma=1.6) never overflows a tight 14 kB budget.
    _, kr_tight = prior.choose_unified_bi_plan(
        count=1, budget_bytes=14_000.0, sustained_budget_bytes=14_000.0,
        candidates=cands, complexity_scale=1.0, suffix_scale=1.6, prev_ref_stage=2,
        clean_for_enh=True, compact_ld=True,
    )
    assert kr_tight == 2

    # Jitter-adjusted enh_budget_bytes suppresses k_ref > 2 promotion without triggering emergency k_ref=1.
    assert prior.choose_unified_bi_plan(
        count=1, budget_bytes=20_000.0, sustained_budget_bytes=20_000.0,
        enh_budget_bytes=1_000.0, candidates=cands, complexity_scale=1.0, suffix_scale=1.0,
        prev_ref_stage=2, clean_for_enh=True, compact_ld=True,
    ) == (63, 2)

    # Severe bandwidth starvation below min_qp k_ref=2 falls back to emergency k_ref=1.
    assert prior.choose_unified_bi_plan(
        count=1, budget_bytes=1_600.0, sustained_budget_bytes=1_600.0,
        candidates=cands, complexity_scale=1.0, suffix_scale=1.0, prev_ref_stage=2,
        clean_for_enh=False, compact_ld=True,
    ) == (8, 1)

    # Congested link never promotes above r=2.
    assert prior.choose_unified_bi_plan(
        count=1, budget_bytes=30_000.0, sustained_budget_bytes=30_000.0,
        candidates=cands, complexity_scale=1.0, suffix_scale=1.0, prev_ref_stage=2,
        clean_for_enh=False, compact_ld=True,
    ) == (63, 2)


def test_stream_sender_unified_slew_and_jitter_guard() -> None:
    prior = _bi_prior()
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
            mode="live", policy="deadline_mpc", delay_ms=150, gop_frames=129,
            compact_ld=True, cancel_post_encode_opt=True, overlap_pre_decode=True,
            adaptive_suffix=True, leaky_bucket_budget=True, unified_rd_planner=True, suffix_probe=True,
        ),
    ).validate()
    pts_us = tuple(i * 33_333 for i in range(20))
    hello = Hello(1, codec_id, caps, 64, 64, 30.0, pts_us, "live", 150)
    sched = AdaptiveScheduler(
        Policy.MPC, prior, prior, vod=False,
        adaptive_suffix=True, leaky_bucket_budget=True, unified_rd_planner=True, suffix_probe=True,
    )
    tx = StreamSender(hello, cfg, sched)

    # Clean low-jitter 10 Mbps link promotes k_ref to 8.
    tx.kernel_rttvar_ms = 1.0
    assert tx.choose_encoding_plan(2, 1, intra=False, now=0.06, available=0.06, allow_dynamic_ref=True) == (63, 8)

    # High jitter (rttvar=18 ms -> 2*rttvar > frame period) keeps committed k_ref at 2 without dropping QP.
    tx.kernel_rttvar_ms = 18.0
    assert tx.choose_encoding_plan(3, 1, intra=False, now=0.09, available=0.09, allow_dynamic_ref=True) == (63, 2)


def test_suffix_probe_credit_delivery_unlock_and_scheduler_options() -> None:
    cc = UdpCongestionControl(6.0, 15.0, suffix_probe=True)
    init_bps = cc.pacing_bps
    cc.observe_queue_state(0.05, queued_bytes=0, inflight_bytes=0)
    credit = cc.probe_credit_bytes(0.30, queued_bytes=0, inflight_bytes=2_000)
    assert credit >= 4_000

    # Clean probe delivery at >= 80% pacing_bps with zero queue unlocks upward pacing step.
    cc._last_fb_at = 0.27
    cc._last_fb_acked = 0
    fb = FeedbackPayload(
        echo_ts_us=int(0.285 * 1e6),
        cum_ack_seq=20,
        highest_seq=20,
        sack_mask=0,
        rx_acked_bytes=int(0.03 * init_bps * 0.95),
        rx_rate_bps=int(init_bps * 0.90),
        loss_permille=0,
        missing_seqs=(),
        reverse_frames=(),
    )
    cc.on_feedback(fb, 0.30, inflight_bytes=6_000, queued_bytes=0)
    assert cc.pacing_bps > init_bps

    # Mandatory inflight accounting excludes TIER_OPT probe packets.
    udp = UdpSendScheduler(enable_fec=False, unit_ordered_opt=True)
    udp.enqueue_data_span(1, 0, b"a" * 2000, tier=TIER_BASE, protect_fec=False)
    udp.enqueue_data_span(1, 2000, b"b" * 3000, tier=TIER_OPT, protect_fec=False)
    while udp.pop_next(0.1) is not None:
        pass
    assert udp.inflight_bytes() > udp.mandatory_inflight_bytes() > 0

    # Scheduler emits suffix probe only when probe_credit_bytes > 0 and link is clean.
    prior = _bi_prior()
    sched = AdaptiveScheduler(
        Policy.MPC, prior, prior, vod=False, adaptive_suffix=True, suffix_probe=True,
    )
    codec_id = CodecIdentity("pht_ld", "drec", "a" * 40, ("b" * 64,), "pht2-l8-r8-bi-test")
    batch = FrameBatch(np.zeros((1, 3, 64, 64), dtype=np.uint8), (1,), (33_333,))
    pts = tuple(PrefixPoint(s, 3_000 + s * 1_500) for s in range(1, 9))
    unit = make_unit(
        batch, codec_id, b"\x00" * pts[-1].end_offset, pts, qp=63,
        parent=ReferenceDependency(0, 1), reference_stage=2, reference_version=1,
    )
    d = unit.descriptor
    v_post_base = UnitView(d, d.end_offset(2), 0, 0, deadline=0.25, reference_needed=True)
    no_credit = SendState(
        now=0.10, available=0.10, decoder_available=0.10, goodput=1_000_000.0,
        harmonic_goodput=1_000_000.0, one_way=0.010, observed_decode_ms=13.0,
        probe_credit_bytes=0,
    )
    with_credit = SendState(
        now=0.10, available=0.10, decoder_available=0.10, goodput=1_000_000.0,
        harmonic_goodput=1_000_000.0, one_way=0.010, observed_decode_ms=13.0,
        probe_credit_bytes=12_000,
    )
    assert sched.choose((v_post_base,), no_credit) is None
    dec = sched.choose((v_post_base,), with_credit)
    assert dec is not None and dec.stage > 2


def test_benchmark_specs_promote_sumi_and_native_and_drop_transitional_variants() -> None:
    assert "pht_ld_bi_kref8" in p2v.CODEC_WORKERS
    assert "native_ld" in p2v.CODEC_WORKERS
    assert "Sumi" in p2v.METHOD_SPECS
    assert "Native" in p2v.METHOD_SPECS
    assert "Sumi-Seq (r=5)" in p2v.METHOD_SPECS
    assert p2v.METHOD_SPECS["Sumi"]["unified_rd_planner"] is True
    assert p2v.METHOD_SPECS["Sumi"]["leaky_bucket_budget"] is True
    assert p2v.METHOD_SPECS["Sumi"]["suffix_probe"] is True
    assert p2v.METHOD_SPECS["Native"]["leaky_bucket_budget"] is True

    for removed in (
        "PHT_bi_dynref",
        "PHT_bi_unified",
        "PHT_v3_k5_AdaptiveSuffix",
        "Native_Leaky",
        "Native_Dynamic_QP_Plus",
        "Native_Dynamic_QP",
        "PHT_v2_FullOnly",
        "SUMI_PHT_v2_kref1",
        "PHT_v3_k5_Overlap",
    ):
        assert removed not in p2v.METHOD_SPECS
        assert removed not in bi_eval.DEFAULT_METHODS
        assert removed not in bi_eval.METHOD_REF_STAGE

    assert "Sumi" in bi_eval.DEFAULT_METHODS
    assert "Native" in bi_eval.DEFAULT_METHODS
    assert "Sumi-Seq (r=5)" in bi_eval.DEFAULT_METHODS
    assert bi_eval.DEFAULT_OUT.name == "rtc_eval_sumi"
