"""Unit tests for the primary Sumi scheme and matched Native baseline.

Covers:
  - configs/sumi.yaml and configs/native_mae.yaml preset validation & config invariants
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
    TIER_BASE,
    TIER_OPT,
    FeedbackPayload,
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
    assert sumi_cfg.codec.checkpoint.name == "pht_tok_ld_bi_split_v1"
    assert sumi_cfg.network.transport == "udp"
    assert sumi_cfg.streaming.mode == "live"
    assert sumi_cfg.streaming.policy == "deadline_mpc"
    assert sumi_cfg.streaming.delay_ms == 150
    assert sumi_cfg.streaming.compact_ld is True
    assert sumi_cfg.streaming.overlap_pre_decode is True
    assert sumi_cfg.streaming.cancel_post_encode_opt is True
    assert sumi_cfg.streaming.adaptive_suffix is True
    assert sumi_cfg.streaming.leaky_bucket_budget is True
    assert sumi_cfg.streaming.unified_rd_planner is True
    assert sumi_cfg.streaming.mae_rate_control is True
    assert sumi_cfg.streaming.suffix_probe is True
    assert sumi_cfg.streaming.opportunistic_suffix is True
    assert sumi_cfg.streaming.decoupled_ref_planner is True
    assert sumi_cfg.streaming.opt_continuous_throttle is True
    assert sumi_cfg.streaming.max_reference_stage is None
    assert sumi_cfg.streaming.ref_budget_share is None

    assert not (ROOT / "configs/native.yaml").exists()
    assert not (ROOT / "configs/sumi_mae.yaml").exists()
    assert not (ROOT / "configs/native_risk_aware.yaml").exists()
    mae_cfg = load_config(ROOT / "configs/native_mae.yaml")
    assert mae_cfg.codec.backend == "native_ld"
    assert mae_cfg.network.transport == "udp"
    assert mae_cfg.streaming.mode == "live"
    assert mae_cfg.streaming.policy == "qp_only"
    assert mae_cfg.streaming.leaky_bucket_budget is True
    assert mae_cfg.streaming.mae_rate_control is True
    assert mae_cfg.streaming.unified_rd_planner is False
    assert mae_cfg.streaming.opportunistic_suffix is False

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
    udp = UdpSendScheduler(unit_ordered_opt=True)
    udp.enqueue_data_span(1, 0, b"a" * 2000, tier=TIER_BASE)
    udp.enqueue_data_span(1, 2000, b"b" * 3000, tier=TIER_OPT)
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
    assert "pht_ld_bi_split_kref8" in p2v.CODEC_WORKERS
    assert "native_ld" in p2v.CODEC_WORKERS
    assert "pht_ld_bi_kref8" not in p2v.CODEC_WORKERS
    assert "pht_ld_v3_kref5" not in p2v.CODEC_WORKERS
    assert "Sumi" in p2v.METHOD_SPECS
    assert "Native-MAE" in p2v.METHOD_SPECS
    assert p2v.METHOD_SPECS["Sumi"]["codec_key"] == "pht_ld_bi_split_kref8"
    assert p2v.METHOD_SPECS["Sumi"]["unified_rd_planner"] is True
    assert p2v.METHOD_SPECS["Sumi"]["mae_rate_control"] is True
    assert p2v.METHOD_SPECS["Sumi"]["leaky_bucket_budget"] is True
    assert p2v.METHOD_SPECS["Sumi"]["suffix_probe"] is True
    assert p2v.METHOD_SPECS["Sumi"]["opportunistic_suffix"] is True
    assert p2v.METHOD_SPECS["Sumi"]["decoupled_ref_planner"] is True
    assert p2v.METHOD_SPECS["Sumi"]["opt_continuous_throttle"] is True
    assert p2v.METHOD_SPECS["Native-MAE"]["mae_rate_control"] is True

    for removed in (
        "Sumi-MAE",
        "Native-RiskAware",
        "Native",
        "Sumi-Seq (r=5)",
        "Sumi-Full",
        "Sumi-Wait",
        "Sumi-Early",
        "PHT_bi_dynref",
        "PHT_bi_unified",
        "PHT_v3_k5_AdaptiveSuffix",
        "Native_Leaky",
        "Native_Dynamic_QP_Plus",
        "Native_Dynamic_QP",
        "PHT_v2_FullOnly",
        "SUMI_PHT_v2_kref1",
        "PHT_v3_k5_Overlap",
        "Sumi-Legacy",
        "Sumi-a75",
        "Sumi-a85",
        "Sumi-a92",
    ):
        assert removed not in p2v.METHOD_SPECS
        assert removed not in bi_eval.DEFAULT_METHODS
        assert removed not in bi_eval.METHOD_REF_STAGE

    assert set(bi_eval.DEFAULT_METHODS) == {"Sumi", "Native-MAE"}
    assert bi_eval.DEFAULT_OUT.name == "rtc_eval_sumi"


def test_opportunistic_r2_budget_split_and_playback_suffix_coalescing() -> None:
    """Verify r=2 mandatory budget cap, routine enhancement admission without probe credit,
    fixed-QP max_reference_stage safety, and slack-bounded receiver suffix coalescing (r3=0).
    """
    from fractions import Fraction

    from sumi.backends.contracts import DecodeCost, DecodeResult, UnitDescriptor
    from sumi.buffer import ProgressiveReceiver
    from sumi.playback import Playback
    from sumi.protocol import ProgressivePacket

    prior = _bi_prior()
    caps = CodecCapabilities(
        1, 8, reference_stage=8, qp_candidates=(8, 32, 48, 63),
        incremental_entropy_decode=True, max_active_decode_sessions=1,
    )
    sched = AdaptiveScheduler(
        Policy.MPC, prior, prior, vod=False,
        adaptive_suffix=True, leaky_bucket_budget=True, unified_rd_planner=True,
        suffix_probe=True, opportunistic_suffix=True, max_reference_stage=2, ref_budget_share=0.70,
    )
    st = SendState(
        now=0.10, available=0.10, decoder_available=0.10,
        goodput=330_000.0, harmonic_goodput=330_000.0,  # ~11,000 B/frame sustained
        one_way=0.012, observed_decode_ms=13.0, frame_period_s=1.0 / 30.0,
        probe_credit_bytes=0, notsent_bytes=6_600,
    )
    # 1) Fixed QP with max_reference_stage=2 must NEVER promote mandatory reference to 8
    assert sched.choose_encoding_plan(
        caps, 48, intra=False, count=1, state=st, deadline=0.25, duration=1.0 / 30.0, allow_dynamic_ref=True,
    ) == (48, 2)

    # 2) Dynamic QP caps mandatory r=2 at 0.70 * 11,000 = 7,700 B -> picks (48, 2) (6,500 B base, 9,500 B S8)
    #    instead of eating the whole 11,000 B pipe with non-cancelable QP=63 r=2 (10,500 B base)!
    assert sched.choose_encoding_plan(
        caps, None, intra=False, count=1, state=st, deadline=0.25, duration=1.0 / 30.0,
        allow_dynamic_ref=True, compact_ld=True,
    ) == (48, 2)

    # 3) Routine enhancement admits S8 on TIER_OPT even with probe_credit_bytes == 0 and base in pacer queue
    codec_id = CodecIdentity("pht_ld", "drec", "a" * 40, ("b" * 64,), "pht2-l8-r8-bi-test")
    pts = (
        PrefixPoint(1, 4_200), PrefixPoint(2, 6_500), PrefixPoint(3, 7_400), PrefixPoint(4, 8_200),
        PrefixPoint(5, 8_600), PrefixPoint(6, 9_000), PrefixPoint(7, 9_300), PrefixPoint(8, 9_500),
    )
    batch = FrameBatch(np.zeros((1, 3, 64, 64), dtype=np.uint8), (1,), (33_333,))
    unit = make_unit(
        batch, codec_id, b"\x00" * 9_500, pts, qp=48,
        parent=ReferenceDependency(0, 1), reference_stage=2, reference_version=1,
    )
    v_after_base = UnitView(unit.descriptor, 6_500, 0, 0, deadline=0.25, reference_needed=True)
    # Little's-Law spare capacity: 255_000 / 30 - 6_600 = 1_900 B -> admits S4 (+1,700 B)
    st_mid = SendState(
        now=0.10, available=0.10, decoder_available=0.10,
        goodput=255_000.0, harmonic_goodput=255_000.0,
        one_way=0.012, observed_decode_ms=13.0, frame_period_s=1.0 / 30.0,
        probe_credit_bytes=0, notsent_bytes=6_600,
    )
    dec_opt = sched.choose((v_after_base,), st_mid)
    assert dec_opt is not None and dec_opt.stage == 4 and dec_opt.offset == 6_500
    # With ample empty-queue spare capacity (330_000/30 - 6_600 = 4,400 B), admits full S8 (+3,000 B)
    st_clean = SendState(
        now=0.10, available=0.10, decoder_available=0.10,
        goodput=330_000.0, harmonic_goodput=330_000.0,
        one_way=0.012, observed_decode_ms=13.0, frame_period_s=1.0 / 30.0,
        probe_credit_bytes=0, notsent_bytes=6_600,
    )
    dec_s8 = sched.choose((v_after_base,), st_clean)
    assert dec_s8 is not None and dec_s8.stage == 8 and dec_s8.offset == 6_500
    # Under non-congestive wireless loss (q_ms=0.5, loss=0.05, empty backlog), unreliable TIER_OPT stays active!
    st_wloss = SendState(
        now=0.10, available=0.10, decoder_available=0.10,
        goodput=330_000.0, harmonic_goodput=330_000.0,
        one_way=0.012, observed_decode_ms=13.0, frame_period_s=1.0 / 30.0,
        probe_credit_bytes=0, notsent_bytes=6_600, queue_ms=0.5, loss_ewma=0.05, recent_rtx=True,
    )
    dec_wloss = sched.choose((v_after_base,), st_wloss)
    assert dec_wloss is not None and dec_wloss.stage > 2
    # When pacing probes above measured_delivery_bps, Little's-Law scavenger caps at measured delivery
    st_deliv = SendState(
        now=0.10, available=0.10, decoder_available=0.10,
        goodput=330_000.0, harmonic_goodput=330_000.0,
        measured_delivery_bps=190_000.0,  # 6,333 B/frame < base_wire
        one_way=0.012, observed_decode_ms=13.0, frame_period_s=1.0 / 30.0,
        probe_credit_bytes=0, notsent_bytes=6_600,
    )
    assert sched.choose((v_after_base,), st_deliv) is None
    # Standing bottleneck queue (R * d_q = 4,950 B at 15 ms) leaves zero spare capacity -> halts TIER_OPT
    st_q = SendState(
        now=0.10, available=0.10, decoder_available=0.10,
        goodput=330_000.0, harmonic_goodput=330_000.0,
        one_way=0.012, observed_decode_ms=13.0, frame_period_s=1.0 / 30.0,
        probe_credit_bytes=0, notsent_bytes=6_600, queue_ms=15.0,
    )
    assert sched.choose((v_after_base,), st_q) is None

    # Parameter-free Cantelli + geometric-NACK planner: high-headroom clean wired promotes r>=4
    # naturally, whereas jittery or lossy links stay strictly at r=2 without manual regime gates.
    sched_adapt = AdaptiveScheduler(
        Policy.MPC, prior, prior, vod=False,
        adaptive_suffix=True, leaky_bucket_budget=True, unified_rd_planner=True,
        suffix_probe=True, opportunistic_suffix=True, max_reference_stage=None, ref_budget_share=None,
    )
    st_wired = SendState(
        now=0.10, available=0.10, decoder_available=0.10,
        goodput=900_000.0, harmonic_goodput=900_000.0,
        one_way=0.006, observed_decode_ms=13.0, frame_period_s=1.0 / 30.0, rttvar_ms=1.0,
    )
    st_jitter = SendState(
        now=0.10, available=0.10, decoder_available=0.10,
        goodput=450_000.0, harmonic_goodput=450_000.0,
        one_way=0.018, observed_decode_ms=13.0, frame_period_s=1.0 / 30.0, rttvar_ms=8.0,
    )
    st_lossy = SendState(
        now=0.10, available=0.10, decoder_available=0.10,
        goodput=450_000.0, harmonic_goodput=450_000.0,
        one_way=0.018, observed_decode_ms=13.0, frame_period_s=1.0 / 30.0, rttvar_ms=2.5, loss_ewma=0.03,
    )
    assert sched_adapt.choose_encoding_plan(
        caps, None, intra=False, count=1, state=st_wired, deadline=0.25, duration=1.0 / 30.0,
        allow_dynamic_ref=True, compact_ld=True,
    )[1] >= 4
    assert sched_adapt.choose_encoding_plan(
        caps, None, intra=False, count=1, state=st_jitter, deadline=0.25, duration=1.0 / 30.0,
        allow_dynamic_ref=True, compact_ld=True,
    )[1] == 2
    assert sched_adapt.choose_encoding_plan(
        caps, None, intra=False, count=1, state=st_lossy, deadline=0.25, duration=1.0 / 30.0,
        allow_dynamic_ref=True, compact_ld=True,
    )[1] == 2

    # 4) Pass-1 overlap on r=2 + self-tuning causal suffix coalescing (uses measured inter-arrival gap,
    #    0 ms when idle) + online deadline-inequality progressive catch-up & dead-frame guard!
    class _FakeDec:
        def __init__(self) -> None:
            self.calls: list[tuple[int, int, bool]] = []
            self.renders: list[int] = []

        def decode_fragment(self, d, offset, payload, stage, *, render=True):
            self.calls.append((d.unit_id, stage, render))
            if render:
                self.renders.append(stage)
            frames = np.zeros((1, 3, 16, 16), dtype=np.float32) if render else None
            ms = 24.0 if (offset == 0 and stage > d.reference_stage) else (15.0 if offset == 0 else 8.0)
            return DecodeResult(d.unit_id, stage, frames, 0 < d.reference_stage <= stage, DecodeCost(ms, 2.0, 3.0))

        def retire(self, _uid: int) -> None:
            pass

        def reset(self) -> None:
            pass

    fdec = _FakeDec()
    hello = Hello(1, codec_id, caps, 16, 16, Fraction(30), (0, 33_333, 66_666, 99_999, 133_332, 166_665), "live", 150)
    rx = ProgressiveReceiver(fdec, codec_id, caps)
    pb = Playback(
        hello, rx, lazy_render_lead_s=0.032,
        overlap_pre_decode=True, adaptive_suffix=True, opportunistic_suffix=True,
    )
    intra = UnitDescriptor(0, (0,), (0,), 16, 16, codec_id, (PrefixPoint(1, 100),), 48, 0, 1, True, None)
    u1 = UnitDescriptor(
        1, (1,), (33_333,), 16, 16, codec_id, tuple(PrefixPoint(s, s * 100) for s in range(1, 9)),
        48, 0, 2, False, ReferenceDependency(0, 0),
    )
    u2 = UnitDescriptor(
        2, (2,), (66_666,), 16, 16, codec_id, tuple(PrefixPoint(s, s * 100) for s in range(1, 9)),
        48, 0, 2, False, ReferenceDependency(1, 0),
    )
    u3 = UnitDescriptor(
        3, (3,), (99_999,), 16, 16, codec_id, tuple(PrefixPoint(s, s * 100) for s in range(1, 9)),
        48, 0, 2, False, ReferenceDependency(2, 0),
    )
    u4 = UnitDescriptor(
        4, (4,), (133_332,), 16, 16, codec_id, tuple(PrefixPoint(s, s * 100) for s in range(1, 9)),
        48, 0, 2, False, ReferenceDependency(3, 0),
    )
    u5 = UnitDescriptor(
        5, (5,), (166_665,), 16, 16, codec_id, tuple(PrefixPoint(s, s * 100) for s in range(1, 9)),
        48, 0, 2, False, ReferenceDependency(4, 0),
    )
    pb.begin_unit(intra)
    pb.receive(ProgressivePacket(1, 0, 0, b"i" * 100), now=0.005)
    j0 = pb.decode_ready(0.005)
    assert j0 is not None
    pb.decoded(j0, j0.run(fdec), now=0.015)

    # r=2 runs Pass-1 overlap on S1 (render=False); before any suffix is seen, S2 decodes immediately (0 ms wait!)
    pb.begin_unit(u1)
    pb.receive(ProgressivePacket(1, 1, 0, b"a" * 100), now=0.035)
    j1_p1 = pb.decode_ready(0.035)
    assert j1_p1 is not None and (j1_p1.stage, j1_p1.render) == (1, False)
    pb.receive(ProgressivePacket(1, 1, 100, b"b" * 100), now=0.038)
    pb.decoded(j1_p1, j1_p1.run(fdec), now=0.042)
    j1 = pb.decode_ready(0.042)
    assert j1 is not None and (j1.stage, j1.render) == (2, True)
    pb.decoded(j1, j1.run(fdec), now=0.050)
    # Trailing suffix arrives 7 ms after ref_ready (0.038 -> 0.045) -> measures 7 ms arrival gap!
    pb.receive(ProgressivePacket(1, 1, 200, b"c" * 600), now=0.045)

    # u2 arrives at t=0.070s -> self-tuning hold waits measured 7 ms (0.077s) and fuses trailing TIER_OPT into S8!
    pb.begin_unit(u2)
    pb.receive(ProgressivePacket(1, 2, 0, b"d" * 200), now=0.070)
    assert pb.decode_ready(0.070) is None
    assert pb.next_wakeup(0.070) == pytest.approx(0.077)
    pb.receive(ProgressivePacket(1, 2, 200, b"e" * 600), now=0.074)
    j2 = pb.decode_ready(0.074)
    assert j2 is not None and (j2.stage, j2.render) == (8, True)
    pb.decoded(j2, j2.run(fdec), now=0.098)

    # u3 single-pass S2 sample (15 ms) so single-pass tracker has p50=15 ms, p95=24 ms
    pb.begin_unit(u3)
    pb.receive(ProgressivePacket(1, 3, 0, b"f" * 200), now=0.110)
    j3 = pb.decode_ready(0.118)
    assert j3 is not None and (j3.stage, j3.render) == (2, True)
    pb.decoded(j3, j3.run(fdec), now=0.133)

    # Tight arrival on u4 (due=0.2833s, arrives at 0.265s -> 18.3 ms slack: > 15 ms p50, < 24 ms p95):
    # progressive catch-up clamps S8 -> S2 (render=True) to beat the deadline!
    pb.begin_unit(u4)
    pb.receive(ProgressivePacket(1, 4, 0, b"g" * 800), now=0.265)
    j4 = pb.decode_ready(0.265)
    assert j4 is not None and (j4.stage, j4.render) == (2, True)
    pb.decoded(j4, j4.run(fdec), now=0.280)

    # Dead-frame arrival on u5 (due=0.3167s, arrives at 0.305s -> 11.7 ms slack < 15 ms p50):
    # dead-frame guard downgrades to commit_only (render=False) AND clamps target to k_ref=2!
    pb.begin_unit(u5)
    pb.receive(ProgressivePacket(1, 5, 0, b"h" * 800), now=0.305)
    j5 = pb.decode_ready(0.305)
    assert j5 is not None and (j5.stage, j5.render) == (2, False)
    assert fdec.renders == [1, 2, 8, 2, 2]

    # 5) Fairness guard: an 80 ms I-frame decode must NEVER pollute P-frame DecodeServiceTracker
    #    or downgrade on-time monolithic Native P-frames to render=False!
    native_id = CodecIdentity("native_ld", "drec", "a" * 40, ("b" * 64,), "dcvc-uf-nal-test")
    native_caps = CodecCapabilities(
        1, 1, reference_stage=1, qp_candidates=(8, 32, 48, 63),
        incremental_entropy_decode=False, max_active_decode_sessions=1,
    )

    class _SlowIntraDec:
        def decode_fragment(self, d, offset, payload, stage, *, render=True):
            ms = 80.0 if d.is_intra else 15.0
            frames = np.zeros((1, 3, 16, 16), dtype=np.float32) if render else None
            return DecodeResult(d.unit_id, stage, frames, True, DecodeCost(ms, 0.0, ms))

        def retire(self, _uid: int) -> None:
            pass

        def reset(self) -> None:
            pass

    ndec = _SlowIntraDec()
    nhello = Hello(2, native_id, native_caps, 16, 16, Fraction(30), (0, 33_333, 66_666), "live", 150)
    npb = Playback(nhello, ProgressiveReceiver(ndec, native_id, native_caps))
    ni = UnitDescriptor(0, (0,), (0,), 16, 16, native_id, (PrefixPoint(1, 100),), 48, 0, 1, True, None)
    np1 = UnitDescriptor(1, (1,), (33_333,), 16, 16, native_id, (PrefixPoint(1, 100),), 48, 0, 1, False, ReferenceDependency(0, 0))
    npb.begin_unit(ni)
    npb.receive(ProgressivePacket(2, 0, 0, b"i" * 100), now=0.050)
    nj0 = npb.decode_ready(0.050)
    assert nj0 is not None
    npb.decoded(nj0, nj0.run(ndec), now=0.130)
    assert npb.service_tracker.single_pass_render_ms() == 0.0
    npb.begin_unit(np1)
    npb.receive(ProgressivePacket(2, 1, 0, b"p" * 100), now=0.150)  # 33 ms before due=0.1833s
    nj1 = npb.decode_ready(0.150)
    assert nj1 is not None and nj1.render is True


def test_native_mae_rate_control_components_and_validation():
    """Verify NSDI'26 MAE Trendline + RobustThroughput + AIMD + config validation."""
    from sumi.mae_rc import (
        BW_NORMAL,
        BW_OVERUSING,
        MAE_FB_HDR,
        MaeAimdRateController,
        MaeShortWindowBitrateEstimator,
        MaeTrendlineEstimator,
    )

    trend = MaeTrendlineEstimator()
    bwe = MaeShortWindowBitrateEstimator()
    # Feed rising queueing delay deltas -> should detect overuse & lift aggressive_state > 1.0
    send_us = 1_000_000
    arr_s = 1.0
    for i in range(40):
        send_ms = trend.observe_packet(send_us, arr_s)
        bwe.observe(arr_s, 1200, send_ms / 1000.0 if send_ms is not None else None)
        send_us += 10_000  # 10 ms send spacing
        arr_s += 0.015  # 15 ms arrival spacing (+5 ms queuing per packet!)
    assert trend.hypothesis == BW_OVERUSING or trend.hypothesis_aggressive > 1.5
    assert (bwe.bitrate_bps() or 0.0) > 0.0

    aimd = MaeAimdRateController(4_000_000.0)
    t_after_overuse = aimd.update(1.0, BW_OVERUSING, 1_500_000.0, 0.0, rtt_s=0.05)
    assert t_after_overuse < 4_000_000.0
    assert aimd.overuse_events >= 1
    t_after_loss = aimd.update(2.0, BW_NORMAL, 1_500_000.0, 0.20, rtt_s=0.05)
    assert t_after_loss < t_after_overuse

    packed = MAE_FB_HDR.pack(b"M", trend.hypothesis, float(trend.hypothesis_aggressive), 1_500_000.0)
    assert len(packed) == MAE_FB_HDR.size and packed.startswith(b"M")

    # Config validation: allowed on live qp_only & deadline_mpc (Sumi), rejected on VOD
    cfg_ok = Config(streaming=StreamingConfig(mode="live", policy="qp_only", mae_rate_control=True)).validate()
    assert cfg_ok.streaming.mae_rate_control is True
    sumi_cfg = load_config(ROOT / "configs/sumi.yaml")
    assert sumi_cfg.streaming.mae_rate_control is True
    assert sumi_cfg.streaming.opportunistic_suffix is True
    assert sumi_cfg.streaming.unified_rd_planner is True
    assert sumi_cfg.streaming.decoupled_ref_planner is True
    assert sumi_cfg.streaming.opt_continuous_throttle is True
    assert sumi_cfg.codec.checkpoint.name == "pht_tok_ld_bi_split_v1"
    assert "Sumi" in p2v.METHOD_SPECS
    assert p2v.METHOD_SPECS["Sumi"]["codec_key"] == "pht_ld_bi_split_kref8"
    assert "pht_ld_bi_split_kref8" in p2v.CODEC_WORKERS
    with pytest.raises(ValueError, match="mae_rate_control"):
        Config(
            streaming=StreamingConfig(mode="vod", policy="qp_only", mae_rate_control=True)
        ).validate()

    # Verify MAE aggressive_state > 1.5 immediately blocks new TIER_OPT admission in scheduler,
    # while clean zero-queue link allows TIER_OPT to scavenge measured_delivery_bps > MAE target.
    prior = _bi_prior()
    sched = AdaptiveScheduler(
        Policy.MPC, prior, prior, vod=False,
        adaptive_suffix=True, opportunistic_suffix=True, mae_rate_control=True,
    )
    codec_id = CodecIdentity("pht_ld", "drec", "a" * 40, ("b" * 64,), "pht2-l8-r8-bi-test")
    batch = FrameBatch(np.zeros((1, 3, 64, 64), dtype=np.uint8), (1,), (33_333,))
    pts = tuple(PrefixPoint(s, 1_500 + s * 600) for s in range(1, 9))
    unit = make_unit(
        batch, codec_id, b"\x00" * pts[-1].end_offset, pts, qp=48,
        parent=ReferenceDependency(0, 1), reference_stage=2, reference_version=1,
    )
    d = unit.descriptor
    view = UnitView(d, d.end_offset(2), 0, 0, deadline=0.25, reference_needed=True)
    st_overuse = SendState(
        now=0.10, available=0.10, decoder_available=0.10, goodput=100_000.0,
        harmonic_goodput=100_000.0, one_way=0.020, observed_decode_ms=13.0,
        measured_delivery_bps=450_000.0, mae_aggressive_state=2.2,
    )
    assert sched.choose((view,), st_overuse) is None
    st_clean = SendState(
        now=0.10, available=0.10, decoder_available=0.10, goodput=100_000.0,
        harmonic_goodput=100_000.0, one_way=0.020, observed_decode_ms=13.0,
        measured_delivery_bps=450_000.0, queue_ms=0.0, mae_aggressive_state=1.0,
    )
    dec_clean = sched.choose((view,), st_clean)
    assert dec_clean is not None and dec_clean.stage > 2

    # Verify passing unbiased delivery capacity clears stale MAE link_cap_kbps after false I-frame overuse
    aimd_rec = MaeAimdRateController(6_000_000.0)
    aimd_rec.update(1.0, BW_OVERUSING, 900_000.0, 0.0, rtt_s=0.02)
    assert aimd_rec.target_bps < 1_000_000.0 and aimd_rec.link_cap_kbps is not None
    aimd_rec.update(1.05, BW_NORMAL, 5_100_000.0, 0.0, rtt_s=0.02)
    assert aimd_rec.link_cap_kbps is None

    # Verify UdpSenderRuntime._read_feedback clean-link recovery fires on sustained 0-loss links
    # and stays strictly suppressed when FeedbackPayload.missing_seqs / loss_permille reports loss.
    import socket as _sock
    import tempfile as _tf
    import time as _time
    from fractions import Fraction as _Fraction

    from sumi.udp_runtime import UdpSenderRuntime
    from sumi.udp_transport import PKT_FEEDBACK, TIER_BASE, FeedbackPayload, UdpPacket

    def _make_sender_rt():
        s_a, s_b = _sock.socketpair(_sock.AF_UNIX, _sock.SOCK_DGRAM)
        s_a.setblocking(False)
        s_b.setblocking(False)
        caps = CodecCapabilities(1, 8, reference_stage=2, qp_candidates=(16, 32, 48))
        h = Hello(1, codec_id, caps, 64, 64, _Fraction(30), (0, 33_333), "live", 150)
        sc = Config(
            streaming=StreamingConfig(
                mode="live", policy="deadline_mpc", mae_rate_control=True,
                suffix_probe=True, opportunistic_suffix=True, unified_rd_planner=True,
            )
        )
        tx_s = StreamSender(h, sc, sched)
        rt = UdpSenderRuntime(
            sc, s_a, tx_s, video=None, encoder=None, timeout=5.0, output=Path(_tf.mkdtemp()),
        )
        rt.cc.delivery_bps = 6_000_000.0 / 8.0
        rt.cc.srtt_ms = 20.0
        rt.cc.min_rtt_ms = 20.0
        return rt, s_a, s_b

    # Case 1: sustained clean link after false I-frame overuse -> recovers target_bps
    rt_clean, sa1, sb1 = _make_sender_rt()
    try:
        assert rt_clean._mae_aimd is not None
        rt_clean._mae_aimd.update(0.1, BW_OVERUSING, 800_000.0, 0.0, rtt_s=0.02)
        rt_clean._mae_last_overuse_at = 0.1
        rt_clean.start = _time.monotonic() - 1.0  # now ~= 1.0s (>= 0.35s after overuse, zero loss)
        mae_rev = (MAE_FB_HDR.pack(b"M", BW_NORMAL, 1.0, 800_000.0),)
        fb = FeedbackPayload(0, 10, 10, 0, 12_000, 750_000, 0, (), mae_rev)
        sb1.send(UdpPacket(PKT_FEEDBACK, TIER_BASE, 1, 0, 0, 1, 0, 0, fb.pack()).pack())
        rt_clean._read_feedback(1.0)
        assert rt_clean._mae_probe_recover_events == 1
        assert rt_clean._mae_aimd.target_bps > 1_000_000.0
    finally:
        sa1.close()
        sb1.close()

    # Case 2: lossy link (missing_seqs / loss_permille > 0) -> never fires clean probe recovery
    rt_loss, sa2, sb2 = _make_sender_rt()
    try:
        assert rt_loss._mae_aimd is not None
        rt_loss._mae_aimd.update(0.1, BW_OVERUSING, 800_000.0, 0.0, rtt_s=0.02)
        rt_loss._mae_last_overuse_at = 0.1
        rt_loss.start = _time.monotonic() - 1.0
        mae_rev = (MAE_FB_HDR.pack(b"M", BW_NORMAL, 1.0, 800_000.0),)
        fb_loss = FeedbackPayload(0, 8, 10, 0, 9_600, 750_000, 40, (9,), mae_rev)
        sb2.send(UdpPacket(PKT_FEEDBACK, TIER_BASE, 1, 0, 0, 1, 0, 0, fb_loss.pack()).pack())
        rt_loss._read_feedback(1.0)
        assert rt_loss._mae_probe_recover_events == 0
    finally:
        sa2.close()
        sb2.close()


def test_p0_decoupled_ref_planner_allows_r4_under_qp_slew_cap() -> None:
    """P0: decoupled_ref_planner must decouple r=4 promotion from max_qp_slew < 63 and cap r <= 4."""
    rows: list[dict] = []
    # Build synthetic BI prior where r=4 has strictly higher VMAF and lower S8 cost than r=2 on clean links
    for qp in (24, 30, 36, 42, 48, 56, 63):
        base = 2000.0 + qp * 180.0
        rows.append({"intra": False, "qp": qp, "reference_stage": 2, "stage": 2, "quality": 30.0 + qp * 0.1, "vmaf": 55.0 + qp * 0.5, "decode_ms": 10.0, "wire_bytes_per_frame": base})
        rows.append({"intra": False, "qp": qp, "reference_stage": 2, "stage": 8, "quality": 32.0 + qp * 0.1, "vmaf": 62.0 + qp * 0.5, "decode_ms": 12.0, "wire_bytes_per_frame": base * 1.45})
        rows.append({"intra": False, "qp": qp, "reference_stage": 4, "stage": 4, "quality": 31.8 + qp * 0.1, "vmaf": 61.5 + qp * 0.5, "decode_ms": 10.5, "wire_bytes_per_frame": base * 1.08})
        rows.append({"intra": False, "qp": qp, "reference_stage": 4, "stage": 8, "quality": 32.5 + qp * 0.1, "vmaf": 63.2 + qp * 0.5, "decode_ms": 12.0, "wire_bytes_per_frame": base * 1.32})
        rows.append({"intra": False, "qp": qp, "reference_stage": 8, "stage": 8, "quality": 33.0 + qp * 0.1, "vmaf": 64.0 + qp * 0.5, "decode_ms": 12.0, "wire_bytes_per_frame": base * 1.28})
    prior = StagePriorEstimator([r for r in rows if r["reference_stage"] == 2], ref_tier_rows=rows)
    caps = CodecCapabilities(
        frames_per_unit=1, layers=8, reference_stage=8,
        qp_candidates=(24, 30, 36, 42, 48, 56, 63),
    )
    state = SendState(
        now=1.0, available=1.0, decoder_available=1.0, goodput=500_000.0,
        one_way=0.010, unconfirmed_bytes=0, offered_credit=10_000_000,
        observed_decode_ms=10.0, harmonic_goodput=500_000.0, complexity_scale=1.0,
        loss_ewma=0.0, queue_ms=0.0, rttvar_ms=1.5, frame_period_s=1.0 / 30.0,
        measured_delivery_bps=500_000.0, prev_ref_stage=2, mae_aggressive_state=1.0,
    )
    sched_legacy = AdaptiveScheduler(
        Policy("deadline_mpc"), prior, prior, vod=False,
        unified_rd_planner=True, mae_rate_control=True, opportunistic_suffix=True,
        decoupled_ref_planner=False,
    )
    sched_p0 = AdaptiveScheduler(
        Policy("deadline_mpc"), prior, prior, vod=False,
        unified_rd_planner=True, mae_rate_control=True, opportunistic_suffix=True,
        decoupled_ref_planner=True,
    )
    # max_qp_slew=42 < max(qp_candidates)=63 previously hard-blocked r=4!
    qp_leg, ref_leg = sched_legacy.choose_encoding_plan(
        caps, None, intra=False, count=1, state=state, deadline=1.15, duration=1.0 / 30.0,
        allow_dynamic_ref=True, compact_ld=True, max_qp_slew=42,
    )
    qp_p0, ref_p0 = sched_p0.choose_encoding_plan(
        caps, None, intra=False, count=1, state=state, deadline=1.15, duration=1.0 / 30.0,
        allow_dynamic_ref=True, compact_ld=True, max_qp_slew=42,
    )
    assert qp_leg is not None and qp_leg <= 42
    assert ref_leg == 2  # legacy bound slew_limited to allow_ref_up=False
    assert qp_p0 is not None and qp_p0 <= 42
    assert ref_p0 == 4   # continuous closed-loop E_cl unlocks r=4 on clean measured links while capping r <= 4

    # Without hard thresholds: cold-start, high-RTT heavy loss, and tight congested links
    # naturally prefer survival r=2 via continuous Cantelli P_dl * P_q * E_cl!
    from dataclasses import replace
    for stress_state, dl in (
        (replace(state, measured_delivery_bps=0.0), 1.15),
        (replace(state, loss_ewma=0.08, one_way=0.035), 1.10),
        (replace(state, goodput=350_000.0, measured_delivery_bps=350_000.0, queue_ms=14.0, mae_aggressive_state=3.0), 1.15),
    ):
        _, ref_bad = sched_p0.choose_encoding_plan(
            caps, None, intra=False, count=1, state=stress_state, deadline=dl, duration=1.0 / 30.0,
            allow_dynamic_ref=True, compact_ld=True, max_qp_slew=42,
        )
        assert ref_bad == 2


def test_p1_opt_continuous_throttle_tapers_between_1_and_1p5() -> None:
    """P1: <=1.0 preserves full TIER_OPT budget, (1.0, 1.5] tapers smoothly, >1.5 hard-blocks."""
    from sumi.backends.contracts import UnitDescriptor

    rows = [
        {"intra": False, "qp": 40, "reference_stage": 2, "stage": st, "quality": 30.0 + st, "vmaf": 70.0 + 3.0 * st, "decode_ms": 10.0, "wire_bytes_per_frame": 4000.0 + 1500.0 * st}
        for st in range(1, 9)
    ]
    prior = StagePriorEstimator(rows, ref_tier_rows=rows)
    codec = CodecIdentity("pht_ld", "drec", "0" * 40, ("0" * 64,), "cfg")
    prefixes = tuple(PrefixPoint(st, 4000 + 1500 * st, 60) for st in range(1, 9))
    desc = UnitDescriptor(
        unit_id=1, frame_ids=(1,), pts_us=(33333,), codec=codec, qp=40,
        is_intra=False, dependency=ReferenceDependency(0, 1), reference_stage=2, reference_version=1,
        width=1920, height=1080, prefixes=prefixes,
    )
    view = UnitView(desc, queued_offset=desc.end_offset(2), acked_offset=0, decoded_stage=0, deadline=1.15, reference_needed=True)
    sched = AdaptiveScheduler(
        Policy("deadline_mpc"), prior, prior, vod=False,
        adaptive_suffix=True, unified_rd_planner=True, mae_rate_control=True,
        opportunistic_suffix=True, opt_continuous_throttle=True,
    )

    def _picked_stage(agg: float, queue_ms: float) -> int:
        st = SendState(
            now=1.0, available=1.0, decoder_available=1.0, goodput=450_000.0,
            one_way=0.015, unconfirmed_bytes=0, offered_credit=10_000_000,
            observed_decode_ms=10.0, harmonic_goodput=450_000.0,
            queue_ms=queue_ms, rttvar_ms=2.0, frame_period_s=1.0 / 30.0,
            notsent_bytes=0, total_queued_bytes=0, measured_delivery_bps=600_000.0,
            mae_aggressive_state=agg,
        )
        opts = sched._opportunistic_suffix_options(view, st, 1.0, 1.0, 2, 8, 2)
        return opts[0].stage if opts else 2

    st_normal = _picked_stage(1.0, 0.0)
    st_mid = _picked_stage(1.30, 0.0)
    st_high = _picked_stage(1.55, 0.0)
    st_q_mid = _picked_stage(1.0, 10.0)
    st_q_hi = _picked_stage(1.0, 25.0)
    assert st_normal == 8               # agg <= 1.0 & q == 0: full TIER_OPT budget preserved
    assert 2 < st_mid < st_normal       # 1.0 < agg <= 1.5: continuously tapered
    assert st_high == 2                 # agg > 1.5: hard-blocked
    assert 2 < st_q_mid < st_normal     # q > 0: smoothly tapered by parameter-free tau/(tau+dq)
    assert st_q_hi < st_q_mid           # monotonically decreases with queue delay


def test_symmetric_periodic_intra_deferral_uses_clock_exact_deadline() -> None:
    """Stage C: periodic I-frame deferral checks physical finish > due symmetrically without
    penalizing higher BWE on clean links via the old network_stressed gate."""
    from fractions import Fraction

    from sumi.protocol import Hello
    from sumi.streaming import StreamSender

    rows = [
        {"intra": True, "qp": 8, "stage": 1, "wire_bytes_per_frame": 10_000.0, "vmaf": 72.0, "decode_ms": 55.0},
        {"intra": False, "qp": 32, "stage": 2, "wire_bytes_per_frame": 4_000.0, "vmaf": 85.0, "decode_ms": 11.0},
    ]
    prior = StagePriorEstimator(rows)
    codec = CodecIdentity("pht_ld", "drec", "0" * 40, ("0" * 64,), "cfg")
    caps = CodecCapabilities(1, 8, reference_stage=8, qp_candidates=(8, 32), incremental_entropy_decode=True)
    pts = tuple(round(i * 1_000_000 / 30) for i in range(160))
    hello = Hello(1, codec, caps, 1920, 1080, Fraction(30), pts, "live", 150)
    cfg = Config(
        BackendConfig("pht_ld", layers=8, reference_stage=8),
        network=NetworkConfig(rtt_ms=26.0, initial_estimate_mbps=8.0),
        streaming=StreamingConfig(mode="live", policy="deadline_mpc", delay_ms=150, defer_periodic_intra=True),
    ).validate()
    tx = StreamSender(hello, cfg, AdaptiveScheduler(Policy.MPC, prior, prior, vod=False))
    tx._intra_encode_s = 0.055  # observed cold-start I-frame encode time
    # Clean 8 Mbps link (alpha=0, wire_wait=10ms << 33.3ms), yet 55ms enc + 10ms wire + 26ms RTT + 74ms dec = 165ms > 150ms!
    t129 = 129.0 / 30.0
    defer, finish = tx._should_defer_periodic_intra(129, t129, t129)
    assert defer is True and finish > tx.deadline(129)

    # Under 400ms SLA on the exact same link, periodic I-frame fits comfortably -> does NOT defer.
    hello_400 = Hello(1, codec, caps, 1920, 1080, Fraction(30), pts, "live", 400)
    cfg_400 = Config(
        BackendConfig("pht_ld", layers=8, reference_stage=8),
        network=NetworkConfig(rtt_ms=26.0, initial_estimate_mbps=8.0),
        streaming=StreamingConfig(mode="live", policy="deadline_mpc", delay_ms=400, defer_periodic_intra=True),
    ).validate()
    tx_400 = StreamSender(hello_400, cfg_400, AdaptiveScheduler(Policy.MPC, prior, prior, vod=False))
    tx_400._intra_encode_s = 0.055
    defer_400, _ = tx_400._should_defer_periodic_intra(129, t129, t129)
    assert defer_400 is False


def test_mae_probe_controller_prober_and_udp_probe_id() -> None:
    """Verify WebRTC/MAE ProbeController + BitrateProber + ProbeBitrateEstimator + UdpPacket probe_id."""
    from sumi.mae_rc import (
        BW_OVERUSING,
        MAE_PROBE_FB_HDR,
        MaeAimdRateController,
        MaeAlrDetector,
        MaeBitrateProber,
        MaeProbeBitrateEstimator,
        MaeProbeController,
    )
    from sumi.udp_transport import (
        PKT_DATA,
        PKT_PROBE_PAD,
        TIER_BASE,
        TIER_OPT,
        UDP_HDR_SIZE,
        UdpPacket,
    )

    # 1. UdpPacket probe_id bit-packing preserves tier and zero extra header bytes
    for tier in (TIER_BASE, TIER_OPT):
        for pid in (0, 1, 17, 63):
            raw = UdpPacket(PKT_DATA, tier, 7, 3, 0, 1, 0, 12345, b"abc", probe_id=pid).pack()
            assert len(raw) == UDP_HDR_SIZE + 3
            p = UdpPacket.unpack(raw)
            assert p.tier == tier and p.probe_id == pid and p.payload == b"abc"
    pad_raw = UdpPacket(PKT_PROBE_PAD, TIER_OPT, 0, 0, 0, 1, 0, 99, b"\x00" * 300, probe_id=5).pack()
    pad_p = UdpPacket.unpack(pad_raw)
    assert pad_p.kind == PKT_PROBE_PAD and pad_p.tier == TIER_OPT and pad_p.probe_id == 5

    # 2. MaeAlrDetector enters ALR when sending well below 65% of target bitrate, exits under full load
    alr = MaeAlrDetector()
    alr.set_estimated_bitrate(4_000_000.0)
    alr.on_bytes_sent(100, 0.0)
    for step in range(1, 20):
        alr.on_bytes_sent(100, step * 0.05)  # ~16 kbps << 65% of 4 Mbps
    assert alr.alr_start_s is not None
    t_now = 1.0
    for step in range(1, 20):
        alr.on_bytes_sent(25_000, t_now + step * 0.05)  # 4 Mbps
    assert alr.alr_start_s is None

    # 3. MaeProbeBitrateEstimator accurately measures unsaturated vs saturated bottlenecks
    est = MaeProbeBitrateEstimator()
    # Unsaturated 4 Mbps probe (5 packets x 1000 B spaced 2 ms -> send_rate == recv_rate == 4 Mbps)
    for i in range(5):
        est.handle_probe(1, 1.0 + i * 0.002, 1.02 + i * 0.002, 1000)
    res1 = est.fetch_latest()
    assert res1 is not None
    cid1, n1, sat1, b1, bps1 = res1
    assert cid1 == 1 and n1 == 5 and sat1 is False and b1 == 5000
    assert abs(bps1 - 4_000_000.0) < 1e-3

    # Saturated 1 Mbps bottleneck (sent at 4 Mbps = 2 ms spacing, received at 1 Mbps = 8 ms spacing)
    for i in range(5):
        est.handle_probe(2, 2.0 + i * 0.002, 2.02 + i * 0.008, 1000)
    res2 = est.fetch_latest()
    assert res2 is not None and res2[2] is True and abs(res2[4] - 950_000.0) < 1e-3  # 0.95 * 1.0 Mbps

    # 4. MaeProbeController + MaeBitrateProber post-drop rapid recovery + further exponential chain
    aimd = MaeAimdRateController(5_000_000.0)
    ctrl = MaeProbeController(5_000_000.0, max_bps=12_000_000.0)
    prober = MaeBitrateProber()
    aimd.update(1.0, BW_OVERUSING, 900_000.0, 0.0, rtt_s=0.03)
    assert aimd.target_bps < 1_000_000.0 and aimd.link_cap_kbps is not None
    ctrl.set_estimated_bitrate(aimd.target_bps, 1.0)

    # Blocked while congested/lossy
    assert ctrl.request_probe(1.5, delay_increased=True, loss_limited=False) == []
    assert ctrl.request_probe(1.5, delay_increased=False, loss_limited=True) == []

    # Fires cleanly once queue drains
    clusters = ctrl.request_probe(1.6, delay_increased=False, loss_limited=False)
    assert len(clusters) == 1
    c1 = clusters[0]
    assert aimd.target_bps < c1.target_bps <= 2.5 * aimd.target_bps + 1.0
    prober.create_cluster(c1)
    prober.on_incoming_packet(1000, 1.6)
    assert prober.is_probing(1.6)
    for i in range(c1.min_probes + 2):
        if not prober.is_probing(1.6 + i * 0.004):
            break
        prober.probe_sent(1.6 + i * 0.004, max(600, c1.min_bytes // c1.min_probes + 100))

    # Validating probe feedback lifts AIMD estimate, clears stale link_cap_kbps, and chains further probe
    valid = prober.validate_feedback(c1.cluster_id, c1.min_probes, c1.min_bytes, c1.target_bps, 1.7)
    assert valid is not None
    # Deduplicated on duplicate feedback
    assert prober.validate_feedback(c1.cluster_id, c1.min_probes, c1.min_bytes, c1.target_bps, 1.71) is None
    new_t = aimd.set_estimate(valid, 1.7)
    assert new_t > 1_500_000.0 and aimd.link_cap_kbps is None
    chained = ctrl.set_estimated_bitrate(new_t, 1.7, is_probe_result=True)
    assert len(chained) == 1 and chained[0].target_bps > new_t

    packed_q = MAE_PROBE_FB_HDR.pack(b"Q", c1.cluster_id, 5, 0, 4500, 2_000_000.0)
    assert len(packed_q) == MAE_PROBE_FB_HDR.size and packed_q.startswith(b"Q")


