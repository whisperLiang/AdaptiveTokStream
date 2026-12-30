"""Unit tests for kernel TCP pacing, VMAF resolution, and traditional real-time baselines."""

from __future__ import annotations

import socket
from fractions import Fraction
from pathlib import Path

import numpy as np

from benchmarks.baselines.realtime_traditional import simulate_traditional_live
from sumi.backends.contracts import (
    CodecCapabilities,
    EncodedUnit,
    PrefixPoint,
    ReferenceDependency,
    UnitDescriptor,
)
from sumi.config import Config, NetworkConfig, StreamingConfig
from sumi.estimator import StagePriorEstimator
from sumi.media import PreparedVideo
from sumi.metrics import compute_vmaf
from sumi.network import BandwidthTrace
from sumi.playback import Playback
from sumi.protocol import CodecIdentity, Hello, data_wire_bytes
from sumi.scheduler import AdaptiveScheduler, Policy
from sumi.socket_runtime import _linux_tcp_telemetry
from sumi.streaming import StreamSender


def test_network_config_pacing_and_bias() -> None:
    cfg = Config(network=NetworkConfig(pacing="kernel", bandwidth_bias=-0.2)).validate()
    assert cfg.network.pacing == "kernel"
    assert cfg.network.bandwidth_bias == -0.2


def test_linux_tcp_telemetry_on_loopback() -> None:
    with (
        socket.create_server(("127.0.0.1", 0)) as srv,
        socket.create_connection(srv.getsockname(), timeout=5) as cli,
    ):
        acc, _ = srv.accept()
        with acc:
            cli.sendall(b"hello" * 2048)
            acc.recv(10240)
            ti = _linux_tcp_telemetry(cli)
            assert ti is not None
            assert ti["bytes_sent"] >= 10240
            assert ti["rtt_ms"] >= 0.0


def test_compute_vmaf_returns_scores() -> None:
    ref = np.full((4, 3, 288, 352), 120, dtype=np.uint8)
    dis = np.full((4, 3, 288, 352), 124, dtype=np.uint8)
    scores = compute_vmaf(ref, dis)
    assert scores is not None
    assert len(scores) == 4
    assert all(0.0 <= s <= 100.0 for s in scores)


def test_realtime_traditional_h264_mae_and_h265_ll() -> None:
    rng = np.random.default_rng(7)
    frames = rng.integers(0, 255, size=(12, 3, 240, 320), dtype=np.uint8)
    pts = tuple(round(i * 1_000_000 / 30) for i in range(12))
    video = PreparedVideo(Path("."), frames, pts, Fraction(30, 1), {})
    trace = BandwidthTrace([0.0, 10.0], [2.5, 2.5])
    for kind in ("h264_mae", "h265_ll"):
        res = simulate_traditional_live(
            video, trace, kind=kind, delay_ms=400, rtt_ms=25.0,
            metrics=None, compute_vmaf_flag=False,
        )
        assert res["frames"] == 12
        assert res["forward_application_bytes"] > 0
        assert 0.0 <= res["deadline_miss_rate"] <= 1.0


def test_choose_encoding_plan_survival_and_no_max_qp_partial_ref() -> None:
    ref_tier_rows = [
        # QP 16: k_ref=1 (1824B) and k_ref=5 (2289B -> 2327B)
        {"intra": False, "qp": 16, "reference_stage": 1, "stage": 1, "wire_bytes_per_frame": 1824, "vmaf": 40.0, "decode_ms": 11.2},
        {"intra": False, "qp": 16, "reference_stage": 1, "stage": 8, "wire_bytes_per_frame": 2494, "vmaf": 45.1, "decode_ms": 9.4},
        {"intra": False, "qp": 16, "reference_stage": 5, "stage": 5, "wire_bytes_per_frame": 2289, "vmaf": 47.7, "decode_ms": 8.8},
        {"intra": False, "qp": 16, "reference_stage": 5, "stage": 8, "wire_bytes_per_frame": 2327, "vmaf": 46.8, "decode_ms": 9.3},
        # QP 48: k_ref=5 (18458B -> 19484B)
        {"intra": False, "qp": 48, "reference_stage": 5, "stage": 5, "wire_bytes_per_frame": 18458, "vmaf": 91.4, "decode_ms": 10.2},
        {"intra": False, "qp": 48, "reference_stage": 5, "stage": 8, "wire_bytes_per_frame": 19484, "vmaf": 91.0, "decode_ms": 11.0},
        # QP 63: k_ref=2 (26753B -> 48540B) and k_ref=5 (42321B -> 48035B)
        {"intra": False, "qp": 63, "reference_stage": 2, "stage": 2, "wire_bytes_per_frame": 26753, "vmaf": 77.7, "decode_ms": 10.6},
        {"intra": False, "qp": 63, "reference_stage": 2, "stage": 8, "wire_bytes_per_frame": 48540, "vmaf": 99.3, "decode_ms": 13.2},
        {"intra": False, "qp": 63, "reference_stage": 5, "stage": 5, "wire_bytes_per_frame": 42321, "vmaf": 99.2, "decode_ms": 12.2},
        {"intra": False, "qp": 63, "reference_stage": 5, "stage": 8, "wire_bytes_per_frame": 48035, "vmaf": 99.5, "decode_ms": 13.3},
    ]
    est = StagePriorEstimator([], ref_tier_rows)
    cands = (16, 48, 63)
    # Starvation -> (16, 1)
    assert est.choose_encoding_plan(
        intra=False, count=1, budget_bytes=2000, candidates=cands,
        reference_stage=5, full=False, allow_dynamic_ref=True,
    ) == (16, 1)
    # When (16, 5) fits comfortably -> (16, 5)
    assert est.choose_encoding_plan(
        intra=False, count=1, budget_bytes=3000, candidates=cands,
        reference_stage=5, full=False, allow_dynamic_ref=True,
    ) == (16, 5)
    # k_ref < 5 is never chosen on max_qp=63 (falls back to (48, 5))
    qp, k_ref = est.choose_encoding_plan(
        intra=False, count=1, budget_bytes=35000, candidates=cands,
        reference_stage=5, full=False, allow_dynamic_ref=True,
    )
    assert not (qp == 63 and k_ref < 5)
    assert (qp, k_ref) == (48, 5)


def test_live_incremental_decode_renders_single_pass() -> None:
    from fractions import Fraction

    from sumi.backends.contracts import CodecIdentity
    from sumi.buffer import ByteRanges, ProgressiveReceiver, UnitState
    from sumi.protocol import Hello

    class _NoopDec:
        def decode_prefix(self, *a, **kw):
            raise NotImplementedError

        def commit(self, *a, **kw):
            pass

        def close(self) -> None:
            pass

    caps = CodecCapabilities(1, 8, 5, (16, 32, 48, 63), incremental_entropy_decode=True)
    cid = CodecIdentity("pht_ld", "drec", "0" * 40, ("0" * 64,), "cfg")
    hello_live = Hello(1, cid, caps, 1920, 1080, Fraction(30), (0, 33_333), "live", 400)
    pb_live = Playback(hello_live, ProgressiveReceiver(_NoopDec(), cid, caps), lazy_render=True)
    # Warmed up with 65 ms edge GPU (e.g., Orin NX) decode latency: lead adapts automatically (> 85 ms)
    for _ in range(4):
        pb_live.service_tracker.record(5, render=True, elapsed_ms=65.0, single_pass=True)
    desc = UnitDescriptor(
        unit_id=1, frame_ids=(1,), pts_us=(33_333,), codec=cid, qp=32,
        is_intra=False, dependency=ReferenceDependency(0, 1), reference_stage=2, reference_version=1,
        width=1920, height=1080, prefixes=(PrefixPoint(1, 2000, 0), PrefixPoint(2, 4000, 0)),
    )
    st = UnitState(desc, ByteRanges(4000))
    # Cold-start: live playback never holds frames back (lead == full delay_s)
    pb_cold = Playback(hello_live, ProgressiveReceiver(_NoopDec(), cid, caps), lazy_render=True)
    assert pb_cold._effective_lazy_lead_s(st, 2) == 0.4
    assert pb_cold._emergency_partial_lead_s(st) == 0.4
    # Warmed up with 65 ms edge GPU (e.g., Orin NX): leads adapt dynamically (> 85 ms)
    assert pb_live._effective_lazy_lead_s(st, 2) >= 0.085
    assert pb_live._emergency_partial_lead_s(st) >= 0.075
    assert pb_live._effective_partial_prefix_lead_s(st, 2) >= 0.085


def test_choose_encoding_plan_decouples_min_qp_survival_from_transient_unconfirmed() -> None:
    ref_tier_rows = [
        {"intra": False, "qp": 16, "reference_stage": 1, "stage": 1, "wire_bytes_per_frame": 1824, "vmaf": 40.0, "decode_ms": 11.2},
        {"intra": False, "qp": 16, "reference_stage": 5, "stage": 5, "wire_bytes_per_frame": 2289, "vmaf": 47.7, "decode_ms": 8.8},
        {"intra": False, "qp": 32, "reference_stage": 2, "stage": 2, "wire_bytes_per_frame": 4883, "vmaf": 57.1, "decode_ms": 8.9},
        {"intra": False, "qp": 32, "reference_stage": 5, "stage": 5, "wire_bytes_per_frame": 6525, "vmaf": 70.6, "decode_ms": 9.3},
        {"intra": False, "qp": 48, "reference_stage": 2, "stage": 2, "wire_bytes_per_frame": 12608, "vmaf": 70.7, "decode_ms": 9.4},
        {"intra": False, "qp": 48, "reference_stage": 5, "stage": 5, "wire_bytes_per_frame": 18458, "vmaf": 91.4, "decode_ms": 10.2},
    ]
    est = StagePriorEstimator([], ref_tier_rows)
    # Transiently low budget due to unconfirmed_bytes, but sustained capacity comfortably fits (16, 5)
    assert est.choose_encoding_plan(
        intra=False, count=1, budget_bytes=2000, sustained_budget_bytes=4000,
        candidates=(16, 32, 48), reference_stage=5, full=False, allow_dynamic_ref=True,
    ) == (16, 5)
    # Genuine sustained starvation -> allows (16, 1) survival fallback
    assert est.choose_encoding_plan(
        intra=False, count=1, budget_bytes=2000, sustained_budget_bytes=2000,
        candidates=(16, 32, 48), reference_stage=5, full=False, allow_dynamic_ref=True,
    ) == (16, 1)
    # k_ref < 5 is never selected on any qp > min_qp (32 or 48)
    qp_mid, kr_mid = est.choose_encoding_plan(
        intra=False, count=1, budget_bytes=5600, sustained_budget_bytes=5600,
        candidates=(16, 32, 48), reference_stage=5, full=False, allow_dynamic_ref=True,
    )
    assert (qp_mid, kr_mid) == (16, 5)
    qp_hi, kr_hi = est.choose_encoding_plan(
        intra=False, count=1, budget_bytes=14000, sustained_budget_bytes=14000,
        candidates=(16, 32, 48), reference_stage=5, full=False, allow_dynamic_ref=True,
    )
    assert (qp_hi, kr_hi) == (32, 5)


def test_kernel_telemetry_lifts_app_limited_goodput_and_respects_congestion() -> None:
    caps = CodecCapabilities(1, 8, 5, (16, 32, 48, 63), incremental_entropy_decode=True)
    ident = CodecIdentity("pht_ld", "drec", "0" * 40, ("0" * 64,), "cfg")
    hello = Hello(1, ident, caps, 1920, 1080, Fraction(30, 1), (0, 33333), "live", 400)
    cfg = Config(network=NetworkConfig(initial_estimate_mbps=0.4), streaming=StreamingConfig(mode="live", policy="deadline_mpc", delay_ms=400))
    prior = StagePriorEstimator([])
    sched = AdaptiveScheduler(Policy.MPC, prior, prior, vod=False)
    tx = StreamSender(hello, cfg, sched)

    # Simulate app-limited receiver feedback (0.4 Mbps = 50_000 B/s) while TCP_INFO sees 4.0 Mbps uncongested
    tx.goodput.observe(50_000, 1.0)
    tx.observe_kernel_telemetry(
        {
            "rtt_ms": 22.0, "min_rtt_ms": 20.0, "rttvar_ms": 1.0, "snd_mss": 1448,
            "notsent_bytes": 0, "total_retrans": 0, "bytes_acked": 40_000, "delivery_rate_mbps": 4.0,
        },
        now=1.0,
    )
    st_free = tx.state(1.0, 1.0)
    # Default GradTCP uncongested floor = 0.80 * 4.0 Mbps * 125_000 = 400_000 B/s (3.2 Mbps)
    assert st_free.goodput >= 390_000

    # When congested (notsent_bytes=8192, RTT inflated, recent retransmission), must NOT lift above feedback
    tx.observe_kernel_telemetry(
        {
            "rtt_ms": 120.0, "min_rtt_ms": 20.0, "rttvar_ms": 1.0, "snd_mss": 1448,
            "notsent_bytes": 8192, "total_retrans": 2, "bytes_acked": 80_000, "delivery_rate_mbps": 4.0,
        },
        now=1.2,
    )
    st_cong = tx.state(1.2, 1.2)
    assert st_cong.goodput <= 60_000


def test_gradient_tcp_estimator_continuous_monotonicity() -> None:
    assert StreamingConfig().content_scaling is True
    caps = CodecCapabilities(1, 8, 5, (16, 32, 48, 63), incremental_entropy_decode=True)
    ident = CodecIdentity("pht_ld", "drec", "0" * 40, ("0" * 64,), "cfg")
    hello = Hello(1, ident, caps, 1920, 1080, Fraction(30, 1), (0, 33333), "live", 400)
    prior = StagePriorEstimator([])
    sched = AdaptiveScheduler(Policy.MPC, prior, prior, vod=False)
    cfg = Config(
        network=NetworkConfig(initial_estimate_mbps=0.5),
        streaming=StreamingConfig(mode="live", policy="deadline_mpc", delay_ms=400),
    )

    # Benign rttvar jitter (min_rtt + 2*rttvar = 24ms) must NOT throttle uncongested 0.80 * C_tcp floor
    tx_jitter = StreamSender(hello, cfg, sched)
    tx_jitter.goodput.observe(62_500, 1.0)
    tx_jitter.observe_kernel_telemetry(
        {
            "rtt_ms": 24.0, "min_rtt_ms": 20.0, "rttvar_ms": 2.0, "snd_mss": 1448,
            "notsent_bytes": 0, "total_retrans": 0, "bytes_acked": 40_000, "delivery_rate_mbps": 8.0,
        },
        now=1.0,
    )
    assert tx_jitter.state(1.0, 1.0).goodput >= 799_000

    # Uncongested vs intermediate queue vs heavy congestion across BDP
    gps: list[float] = []
    for rtt_ms, notsent in ((20.0, 0), (32.0, 4500), (50.0, 18000)):
        tx = StreamSender(hello, cfg, sched)
        tx.goodput.observe(62_500, 1.0)
        tx.observe_kernel_telemetry(
            {
                "rtt_ms": rtt_ms,
                "min_rtt_ms": 20.0,
                "rttvar_ms": 2.0,
                "snd_mss": 1448,
                "notsent_bytes": notsent,
                "total_retrans": 0,
                "bytes_acked": 40_000,
                "delivery_rate_mbps": 8.0,
            },
            now=1.0,
        )
        gps.append(tx.state(1.0, 1.0).goodput)
    assert gps[0] > gps[1] > gps[2]
    assert gps[0] >= 750_000  # 0.80 * 8.0 Mbps = 6.4 Mbps = 800 KB/s

    # Retransmission pulse decays smoothly rather than hard zeroing after 0.5s
    tx_rtx = StreamSender(hello, cfg, sched)
    tx_rtx.goodput.observe(62_500, 1.0)
    tx_rtx.observe_kernel_telemetry(
        {
            "rtt_ms": 20.0, "min_rtt_ms": 20.0, "rttvar_ms": 1.0, "snd_mss": 1448, "notsent_bytes": 0,
            "total_retrans": 1, "bytes_acked": 40_000, "delivery_rate_mbps": 8.0,
        },
        now=1.0,
    )
    gp_at_0 = tx_rtx.state(1.0, 1.0).goodput
    gp_at_05 = tx_rtx.state(1.5, 1.5).goodput
    gp_at_20 = tx_rtx.state(3.0, 3.0).goodput
    assert gp_at_0 < gp_at_05 < gp_at_20


def test_content_complexity_scaling_causal_update() -> None:
    rows = [
        {"intra": True, "qp": 32, "stage": 1, "vmaf": 70.0, "decode_ms": 40.0, "wire_bytes_per_frame": 30000.0},
        {"intra": False, "qp": 16, "stage": 1, "vmaf": 45.0, "decode_ms": 8.0, "wire_bytes_per_frame": 2500.0},
        {"intra": False, "qp": 32, "stage": 1, "vmaf": 70.0, "decode_ms": 8.0, "wire_bytes_per_frame": 6500.0},
        {"intra": False, "qp": 48, "stage": 1, "vmaf": 90.0, "decode_ms": 8.0, "wire_bytes_per_frame": 18000.0},
    ]
    prior = StagePriorEstimator(rows)
    caps = CodecCapabilities(1, 1, 1, (16, 32, 48), incremental_entropy_decode=False)
    ident = CodecIdentity("native_ld", "drec", "0" * 40, ("0" * 64,), "cfg")
    pts = tuple(i * 33333 for i in range(20))
    hello = Hello(1, ident, caps, 1920, 1080, Fraction(30, 1), pts, "live", 400)
    cfg = Config(streaming=StreamingConfig(mode="live", policy="qp_only", delay_ms=400, content_scaling=True))
    sched = AdaptiveScheduler(Policy.QP_ONLY, prior, prior, vod=False)
    tx = StreamSender(hello, cfg, sched)

    def _make_unit(uid: int, *, intra: bool, payload_len: int) -> EncodedUnit:
        d = UnitDescriptor(
            uid, (uid,), (uid * 33333,), 1920, 1080, ident,
            (PrefixPoint(1, payload_len, payload_len),), qp=32,
            reference_version=1, reference_stage=1, is_intra=intra,
            dependency=(None if intra else ReferenceDependency(uid - 1, 1)),
        )
        return EncodedUnit(d, b"x" * payload_len)

    # Single-frame scene-cut impulse after two steady frames must be damped by 3-frame median (< 1.15)
    tx.offer(_make_unit(1, intra=False, payload_len=6500))
    tx.offer(_make_unit(2, intra=False, payload_len=6500))
    tx.offer(_make_unit(3, intra=False, payload_len=16250))
    assert tx.complexity_scale < 1.15

    # Sustained heavy inter frames (~2.4x prior -> gamma rises above 1.4, downgrading 8KB budget to QP=16)
    for uid in (4, 5, 6, 7):
        tx.offer(_make_unit(uid, intra=False, payload_len=15600))
    assert tx.complexity_scale > 1.4
    qp_heavy = prior.choose_qp(
        intra=False, count=1, budget_bytes=8000, candidates=(16, 32, 48),
        reference_stage=1, full=True, complexity_scale=tx.complexity_scale,
    )
    assert qp_heavy == 16

    # Soft-reset on intra refresh pulls gamma back toward 1.0
    before_intra = tx.complexity_scale
    tx.offer(_make_unit(8, intra=True, payload_len=30000))
    assert abs(tx.complexity_scale - (0.5 * before_intra + 0.5)) < 1e-6

    # Simple inter frames (~0.45x prior -> gamma drops below 0.7, allowing 13KB budget to reach QP=48)
    for uid in range(9, 17):
        tx.offer(_make_unit(uid, intra=False, payload_len=2800))
    assert tx.complexity_scale < 0.7
    assert data_wire_bytes(2800) < 6500
    qp_simple = prior.choose_qp(
        intra=False, count=1, budget_bytes=13000, candidates=(16, 32, 48),
        reference_stage=1, full=True, complexity_scale=tx.complexity_scale,
    )
    assert qp_simple == 48
