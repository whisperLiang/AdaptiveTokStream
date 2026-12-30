"""Unit tests for LD-P2 estimator cliff guard, selective Stage-1 split, and periodic I-frame deferral."""

from __future__ import annotations

from fractions import Fraction

import pytest

from sumi.backends.contracts import (
    CodecCapabilities,
    CodecIdentity,
    EncodedUnit,
    PrefixPoint,
    ReferenceDependency,
    UnitDescriptor,
)
from sumi.backends.registry import BackendConfig
from sumi.config import Config, NetworkConfig, StreamingConfig
from sumi.estimator import StagePriorEstimator
from sumi.media import FrameAssembler
from sumi.protocol import DATA, UNIT, Hello, ProgressivePacket
from sumi.scheduler import AdaptiveScheduler, Policy
from sumi.socket_runtime import SenderRuntime
from sumi.streaming import StreamSender

CODEC = CodecIdentity("pht_ld", "drec", "a" * 40, ("b" * 64,), "p2")
CAPS = CodecCapabilities(
    1, 8, 5, (16, 32, 48, 63), incremental_entropy_decode=True, max_active_decode_sessions=1
)


def _prior() -> StagePriorEstimator:
    rows = [
        {"intra": True, "qp": 16, "stage": 1, "wire_bytes_per_frame": 17_235.0, "vmaf": 58.0, "decode_ms": 51.0},
        {"intra": True, "qp": 32, "stage": 1, "wire_bytes_per_frame": 37_626.0, "vmaf": 77.8, "decode_ms": 51.0},
        {"intra": False, "qp": 16, "stage": 1, "wire_bytes_per_frame": 1_704.0, "vmaf": 42.2, "decode_ms": 11.1},
        {"intra": False, "qp": 16, "stage": 5, "wire_bytes_per_frame": 2_289.0, "vmaf": 47.7, "decode_ms": 8.5},
        {"intra": False, "qp": 32, "stage": 1, "wire_bytes_per_frame": 4_263.0, "vmaf": 57.6, "decode_ms": 11.1},
        {"intra": False, "qp": 32, "stage": 5, "wire_bytes_per_frame": 6_525.0, "vmaf": 70.6, "decode_ms": 8.9},
        {"intra": False, "qp": 48, "stage": 1, "wire_bytes_per_frame": 10_074.0, "vmaf": 67.0, "decode_ms": 11.2},
        {"intra": False, "qp": 48, "stage": 5, "wire_bytes_per_frame": 18_458.0, "vmaf": 91.5, "decode_ms": 9.8},
        {"intra": False, "qp": 63, "stage": 1, "wire_bytes_per_frame": 19_152.0, "vmaf": 68.8, "decode_ms": 11.2},
        {"intra": False, "qp": 63, "stage": 5, "wire_bytes_per_frame": 42_321.0, "vmaf": 99.2, "decode_ms": 11.9},
    ]
    return StagePriorEstimator(rows)


def _make_unit(
    pts_us: tuple[int, ...],
    index: int,
    *,
    intra: bool,
    qp: int = 48,
    s1_bytes: int = 10_000,
    s5_bytes: int = 18_500,
) -> EncodedUnit:
    if intra:
        pts = (PrefixPoint(1, s5_bytes),)
        dep = None
    else:
        step = max(1, (s5_bytes - s1_bytes) // 4)
        offs = [s1_bytes, s1_bytes + step, s1_bytes + 2 * step, s1_bytes + 3 * step, s5_bytes]
        offs.extend([s5_bytes + 20, s5_bytes + 40, s5_bytes + 60])
        pts = tuple(PrefixPoint(i + 1, off) for i, off in enumerate(offs))
        dep = ReferenceDependency(index - 1, 0)
    d = UnitDescriptor(
        index,
        (index,),
        (pts_us[index],),
        1920,
        1080,
        CODEC,
        pts,
        qp,
        0,
        1 if intra else 5,
        intra,
        dep,
    )
    return EncodedUnit(d, b"p" * d.full_size)


def test_notsent_lowat_matches_kernel_queue_limit() -> None:
    assert SenderRuntime.KERNEL_NOTSENT_LOWAT == SenderRuntime.KERNEL_QUEUE_LIMIT_BYTES == 24_576


def test_p2_config_validation() -> None:
    cfg = Config(
        BackendConfig("pht_ld", layers=8),
        streaming=StreamingConfig(
            mode="live",
            policy="deadline_mpc",
            joint_reference=True,
            compact_ld=True,
            selective_prefix_split=True,
            defer_periodic_intra=True,
        ),
    ).validate()
    assert cfg.streaming.selective_prefix_split and cfg.streaming.defer_periodic_intra

    # defer_periodic_intra is common and valid on stage5_only and native_ld in live mode
    Config(
        BackendConfig("native_ld"),
        streaming=StreamingConfig(mode="live", policy="qp_only", defer_periodic_intra=True),
    ).validate()
    Config(
        BackendConfig("pht_ld", layers=8),
        streaming=StreamingConfig(mode="live", policy="stage5_only", defer_periodic_intra=True),
    ).validate()

    # selective_prefix_split requires live PHT-LD L8 deadline_mpc
    with pytest.raises(ValueError):
        Config(
            BackendConfig("pht_ld", layers=8),
            streaming=StreamingConfig(mode="live", policy="stage5_only", selective_prefix_split=True),
        ).validate()
    with pytest.raises(ValueError):
        Config(
            BackendConfig("native_ld"),
            streaming=StreamingConfig(mode="vod", policy="qp_only", defer_periodic_intra=True),
        ).validate()
    with pytest.raises(TypeError):
        StreamingConfig(selective_prefix_split=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        StreamingConfig(defer_periodic_intra="yes")  # type: ignore[arg-type]


def test_cliff_rttvar_cap_and_congestion_memory_prevent_stale_ctcp_snap_up() -> None:
    """Reproduce cliff150 r01/r03: high rttvar + brief encode pause must NOT snap to stale 8 Mbps c_tcp."""
    pts = tuple(round(i * 1_000_000 / 30) for i in range(10))
    hello = Hello(1, CODEC, CAPS, 1920, 1080, Fraction(30), pts, "live", 150)
    cfg = Config(
        BackendConfig("pht_ld", layers=8),
        network=NetworkConfig(rtt_ms=35.0, initial_estimate_mbps=3.0),
        streaming=StreamingConfig(mode="live", policy="deadline_mpc", delay_ms=150),
    ).validate()
    prior = _prior()
    tx = StreamSender(hello, cfg, AdaptiveScheduler(Policy.MPC, prior, prior, vod=False))

    # Establish pre-cliff 8 Mbps delivery_rate at min_rtt=31ms
    tx.goodput.observe(800_000.0, 1.0)
    tx.observe_kernel_telemetry(
        {
            "rtt_ms": 35.0,
            "min_rtt_ms": 31.0,
            "rttvar_ms": 2.0,
            "snd_mss": 1448,
            "notsent_bytes": 0,
            "total_retrans": 0,
            "bytes_acked": 50_000,
            "delivery_rate_mbps": 8.0,
            "delivery_rate_app_limited": False,
        },
        now=4.9,
    )
    assert tx.state(4.9, 4.9).goodput >= 790_000.0

    # Cliff hits: receiver goodput falls to 1.0 Mbps (125_000 B/s), RTT rises to 147 ms AND rttvar inflates to 55 ms,
    # while stale app-limited delivery_rate still reports 8.0 Mbps!
    tx.goodput.estimate = 125_000.0
    tx.goodput.recent.append(125_000.0)
    tx.observe_kernel_telemetry(
        {
            "rtt_ms": 147.0,
            "min_rtt_ms": 31.0,
            "rttvar_ms": 55.0,
            "snd_mss": 1448,
            "notsent_bytes": 0,
            "total_retrans": 0,
            "bytes_acked": 65_000,
            "delivery_rate_mbps": 8.0,
            "delivery_rate_app_limited": True,
        },
        now=5.4,
    )
    st_cliff = tx.state(5.4, 5.4)
    assert tx.kernel_congestion_alpha == 1.0
    assert st_cliff.goodput <= 130_000.0

    # 85 ms later (after an I-frame encode pause), RTT briefly drops to 69 ms and unconfirmed=0:
    # congestion memory + capped rttvar must keep goodput near 1 Mbps, NOT snap to 5+ Mbps!
    tx.observe_kernel_telemetry(
        {
            "rtt_ms": 69.0,
            "min_rtt_ms": 31.0,
            "rttvar_ms": 30.0,
            "snd_mss": 1448,
            "notsent_bytes": 0,
            "total_retrans": 0,
            "bytes_acked": 70_000,
            "delivery_rate_mbps": 8.0,
            "delivery_rate_app_limited": True,
        },
        now=5.485,
    )
    st_pause = tx.state(5.485, 5.485)
    assert st_pause.goodput <= 160_000.0

    # Even if RTT completely recovers to 35 ms 100 ms later, congestion memory still damps sudden snap-up
    tx.observe_kernel_telemetry(
        {
            "rtt_ms": 35.0,
            "min_rtt_ms": 31.0,
            "rttvar_ms": 2.0,
            "snd_mss": 1448,
            "notsent_bytes": 0,
            "total_retrans": 0,
            "bytes_acked": 80_000,
            "delivery_rate_mbps": 8.0,
            "delivery_rate_app_limited": False,
        },
        now=5.585,
    )
    st_recovering = tx.state(5.585, 5.585)
    assert st_recovering.goodput < 350_000.0


def test_selective_prefix_split_avoids_16k_chop_and_splits_at_stage1_only_on_risk() -> None:
    pts = tuple(round(i * 1_000_000 / 30) for i in range(6))
    prior = _prior()

    # 1. Comfortable 400 ms uncongested run: large 19 KB QP=48 P-frame must NOT be chopped at 16 KiB
    hello_400 = Hello(1, CODEC, CAPS, 1920, 1080, Fraction(30), pts, "live", 400)
    cfg_400 = Config(
        BackendConfig("pht_ld", layers=8),
        network=NetworkConfig(rtt_ms=35.0, initial_estimate_mbps=20.0),
        streaming=StreamingConfig(
            mode="live", policy="deadline_mpc", delay_ms=400, selective_prefix_split=True
        ),
    ).validate()
    tx = StreamSender(hello_400, cfg_400, AdaptiveScheduler(Policy.MPC, prior, prior, vod=False))
    tx.hello_sent = True
    u1 = _make_unit(pts, 1, intra=False, qp=48, s1_bytes=10_000, s5_bytes=19_000)
    tx.offer(u1)
    assert tx.message(0.04, 0.04)[4:5] == UNIT  # type: ignore[index]
    wire = tx.message(0.04, 0.04)
    assert wire is not None and wire[4:5] == DATA
    pkt = ProgressivePacket.deserialize(wire[5:])
    assert pkt.byte_offset == 0 and len(pkt.payload) == 19_000
    assert "split_reason" not in tx.events[-1]

    # 2. Small QP=16 frame even at 150 ms must NOT split (delta < 1536 B)
    hello_150 = Hello(1, CODEC, CAPS, 1920, 1080, Fraction(30), pts, "live", 150)
    cfg_150 = Config(
        BackendConfig("pht_ld", layers=8),
        network=NetworkConfig(rtt_ms=35.0, initial_estimate_mbps=20.0),
        streaming=StreamingConfig(
            mode="live", policy="deadline_mpc", delay_ms=150, selective_prefix_split=True
        ),
    ).validate()
    tx_small = StreamSender(hello_150, cfg_150, AdaptiveScheduler(Policy.MPC, prior, prior, vod=False))
    tx_small.hello_sent = True
    u_small = _make_unit(pts, 1, intra=False, qp=16, s1_bytes=1_200, s5_bytes=1_800)
    tx_small.offer(u_small)
    assert tx_small.message(0.04, 0.04)[4:5] == UNIT  # type: ignore[index]
    wire_s = tx_small.message(0.04, 0.04)
    assert wire_s is not None and len(ProgressivePacket.deserialize(wire_s[5:]).payload) == 1_800

    # 3. Tight 150 ms budget with large 19 KB QP=48 frame MUST split cleanly at Stage-1 boundary (10_000 B)
    tx_tight = StreamSender(hello_150, cfg_150, AdaptiveScheduler(Policy.MPC, prior, prior, vod=False))
    tx_tight.hello_sent = True
    tx_tight.offer(u1)
    assert tx_tight.message(0.04, 0.04)[4:5] == UNIT  # type: ignore[index]
    wire1 = tx_tight.message(0.04, 0.04)
    assert wire1 is not None and wire1[4:5] == DATA
    pkt1 = ProgressivePacket.deserialize(wire1[5:])
    assert pkt1.byte_offset == 0 and len(pkt1.payload) == 10_000
    assert tx_tight.events[-1]["split_reason"] == "tight_large"
    # Second packet delivers the remainder straight to Stage 5 in one shot (no 16 KiB chop)
    wire2 = tx_tight.message(0.045, 0.045)
    assert wire2 is not None and wire2[4:5] == DATA
    pkt2 = ProgressivePacket.deserialize(wire2[5:])
    assert pkt2.byte_offset == 10_000 and len(pkt2.payload) == 9_000


def test_defer_periodic_intra_defers_under_congestion_and_fires_when_clear(prepared) -> None:
    hello = Hello(1, CODEC, CAPS, 16, 12, Fraction(30), prepared.pts_us, "live", 200)
    cfg = Config(
        BackendConfig("pht_ld", layers=8),
        network=NetworkConfig(rtt_ms=35.0, initial_estimate_mbps=1.0),
        streaming=StreamingConfig(
            mode="live", policy="deadline_mpc", delay_ms=200, gop_frames=5, defer_periodic_intra=True
        ),
    ).validate()
    prior = _prior()
    tx = StreamSender(hello, cfg, AdaptiveScheduler(Policy.MPC, prior, prior, vod=False))
    asm = FrameAssembler(prepared, CAPS, gop_frames=5)

    # Frame 0 MUST remain an intra frame (never deferred)
    b0, intra0 = tx.take_live(asm, 10, 0.0, 0.0)
    assert intra0 and b0.frame_ids == (0,)

    # Advance P-frames 1..4
    for f in range(1, 5):
        bf, intraf = tx.take_live(asm, 10, f / 30.0, f / 30.0)
        assert not intraf and bf.frame_ids == (f,)

    # At frame 5 (periodic due): bandwidth is 1.0 Mbps (125 KB/s), so 17.2 KB I-frame takes ~138 ms + 51 ms decode
    # + 17.5 ms prop = 206.5 ms > 200 ms deadline -> MUST defer periodic I-frame!
    t5 = 5 / 30.0
    b5, intra5 = tx.take_live(asm, 10, t5, t5)
    assert not intra5 and b5.frame_ids == (5,)
    assert tx.events[-1]["kind"] == "DEFER_PERIODIC_INTRA" and tx.events[-1]["unit"] == 5

    # Once bandwidth recovers to 10 Mbps (1.25 MB/s) at frame 6, deferred periodic I-frame fires immediately!
    tx.goodput.estimate = 1_250_000.0
    t6 = 6 / 30.0
    b6, intra6 = tx.take_live(asm, 10, t6, t6)
    assert intra6 and b6.frame_ids == (6,)
    assert asm.last_intra == 6


def test_defer_periodic_intra_does_not_defer_uncongested_tight_budget(prepared) -> None:
    hello = Hello(1, CODEC, CAPS, 16, 12, Fraction(30), prepared.pts_us, "live", 150)
    cfg = Config(
        BackendConfig("pht_ld", layers=8),
        network=NetworkConfig(rtt_ms=35.0, initial_estimate_mbps=4.5),
        streaming=StreamingConfig(
            mode="live", policy="deadline_mpc", delay_ms=150, gop_frames=5, defer_periodic_intra=True
        ),
    ).validate()
    prior = _prior()
    tx = StreamSender(hello, cfg, AdaptiveScheduler(Policy.MPC, prior, prior, vod=False))
    asm = FrameAssembler(prepared, CAPS, gop_frames=5)
    for f in range(5):
        tx.take_live(asm, 10, f / 30.0, f / 30.0)
    t5 = 5 / 30.0
    b5, intra5 = tx.take_live(asm, 10, t5, t5)
    assert intra5 and b5.frame_ids == (5,)
    assert not any(e["kind"] == "DEFER_PERIODIC_INTRA" for e in tx.events)


def test_playback_partial_prefix_lead_holds_early_stage1_until_lead_or_ref() -> None:
    from sumi.buffer import ProgressiveReceiver
    from sumi.playback import Playback

    class _DummyDecoder:
        def decode_fragment(self, *_a, **_kw):  # pragma: no cover
            raise AssertionError("not called")

        def retire(self, _uid: int) -> None:
            pass

        def reset(self) -> None:
            pass

        def close(self) -> None:
            pass

    pts = (0, 33333)
    hello = Hello(1, CODEC, CAPS, 1920, 1080, Fraction(30), pts, "live", 150)
    rx = ProgressiveReceiver(_DummyDecoder(), CODEC, CAPS)
    pb = Playback(hello, rx, lazy_render=False, defer_partial_prefix=True)
    for _ in range(2):
        pb.service_tracker.record(5, render=True, elapsed_ms=20.0, single_pass=True)
    expected_lead = 1.25 * 0.020 + 0.25 / 30.0
    u0 = _make_unit(pts, 0, intra=True, qp=16, s1_bytes=100, s5_bytes=100)
    pb.begin_unit(u0.descriptor)
    rx.states[0].reference_committed = True
    rx.committed = ReferenceDependency(0, 0)
    u1 = _make_unit(pts, 1, intra=False, qp=48, s1_bytes=6000, s5_bytes=14000)
    pb.begin_unit(u1.descriptor)
    pb.receive(ProgressivePacket(1, 1, 0, u1.payload[:6000]), 0.05)
    due = pb.nominal(1)
    # 100 ms before deadline: Stage 1 (< reference_stage 5) must wait, and wakeup aligns to measured lead
    assert pb.decode_ready(due - 0.10) is None
    assert pb._lazy_render_wakeup() == pytest.approx(due - expected_lead)
    # Within measured lead of deadline: Stage 1 MUST decode to rescue playback
    job_s1 = pb.decode_ready(due - expected_lead)
    assert job_s1 is not None and job_s1.stage == 1 and job_s1.render is True

    # Separate receiver where Stage 5 arrives early (-95 ms): decodes Stage 5 IMMEDIATELY in one shot
    rx2 = ProgressiveReceiver(_DummyDecoder(), CODEC, CAPS)
    pb2 = Playback(hello, rx2, lazy_render=False, defer_partial_prefix=True)
    for _ in range(2):
        pb2.service_tracker.record(5, render=True, elapsed_ms=20.0, single_pass=True)
    pb2.begin_unit(u0.descriptor)
    rx2.states[0].reference_committed = True
    rx2.committed = ReferenceDependency(0, 0)
    pb2.begin_unit(u1.descriptor)
    pb2.receive(ProgressivePacket(1, 1, 0, u1.payload[:6000]), due - 0.10)
    assert pb2.decode_ready(due - 0.10) is None
    pb2.receive(ProgressivePacket(1, 1, 6000, u1.payload[6000:14000]), due - 0.095)
    job_s5 = pb2.decode_ready(due - 0.095)
    assert job_s5 is not None and job_s5.stage == 5 and job_s5.render is True


def test_app_limited_standing_queue_does_not_corrupt_kernel_delivery_bps() -> None:
    pts = tuple(round(i * 1_000_000 / 30) for i in range(6))
    hello = Hello(1, CODEC, CAPS, 1920, 1080, Fraction(30), pts, "live", 400)
    cfg = Config(
        BackendConfig("pht_ld", layers=8),
        network=NetworkConfig(rtt_ms=40.0, initial_estimate_mbps=3.0),
        streaming=StreamingConfig(mode="live", policy="deadline_mpc", delay_ms=400),
    ).validate()
    prior = _prior()
    tx = StreamSender(hello, cfg, AdaptiveScheduler(Policy.MPC, prior, prior, vod=False))
    # App-limited low-bitrate video (~0.16 Mbps receive goodput) under competing iperf3 queueing
    tx.goodput.estimate = 20_000.0
    tx.goodput.observe(20_000.0, 1)
    tx.observe_kernel_telemetry(
        {
            "rtt_ms": 150.0,
            "min_rtt_ms": 40.0,
            "rttvar_ms": 30.0,
            "snd_mss": 1448,
            "notsent_bytes": 0,
            "total_retrans": 0,
            "bytes_acked": 10_000,
            "delivery_rate_mbps": 1.9,
            "delivery_rate_app_limited": True,
        },
        now=1.0,
    )
    # Kernel delivery_bps must NOT collapse to app-limited 20 KB/s during queue spikes
    assert tx.kernel_delivery_bps is not None and tx.kernel_delivery_bps > 200_000.0
    # Once queue clears (rtt back to 45 ms), state goodput must recover well above 20 KB/s
    tx.observe_kernel_telemetry(
        {
            "rtt_ms": 45.0,
            "min_rtt_ms": 40.0,
            "rttvar_ms": 4.0,
            "snd_mss": 1448,
            "notsent_bytes": 0,
            "total_retrans": 0,
            "bytes_acked": 20_000,
            "delivery_rate_mbps": 1.9,
            "delivery_rate_app_limited": True,
        },
        now=2.5,
    )
    assert tx.state(2.5, 2.5).goodput > 150_000.0


def test_defer_periodic_intra_does_not_defer_when_feasible_under_400ms(prepared) -> None:
    hello = Hello(1, CODEC, CAPS, 16, 12, Fraction(30), prepared.pts_us, "live", 400)
    cfg = Config(
        BackendConfig("pht_ld", layers=8),
        network=NetworkConfig(rtt_ms=35.0, initial_estimate_mbps=2.0),
        streaming=StreamingConfig(
            mode="live", policy="deadline_mpc", delay_ms=400, gop_frames=5, defer_periodic_intra=True
        ),
    ).validate()
    prior = _prior()
    tx = StreamSender(hello, cfg, AdaptiveScheduler(Policy.MPC, prior, prior, vod=False))
    tx.kernel_congestion_alpha = 0.8  # e.g. mild loss or competing traffic, yet I-frame easily fits in 400 ms
    asm = FrameAssembler(prepared, CAPS, gop_frames=5)
    for f in range(5):
        tx.take_live(asm, 10, f / 30.0, f / 30.0)
    t5 = 5 / 30.0
    b5, intra5 = tx.take_live(asm, 10, t5, t5)
    assert intra5 and b5.frame_ids == (5,)
    assert not any(e["kind"] == "DEFER_PERIODIC_INTRA" for e in tx.events)


