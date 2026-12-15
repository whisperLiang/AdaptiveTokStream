"""Tests for cancelable post-encode UDP transport, CC fixes, and k_ref=1 progressive QP selection."""

from __future__ import annotations

import select as _select
import socket
import threading
from pathlib import Path

import numpy as np

from adaptivetokstream.backends.contracts import (
    CodecCapabilities,
    CodecIdentity,
    DecodeCost,
    DecodeResult,
    PrefixPoint,
    make_unit,
)
from adaptivetokstream.backends.registry import BackendConfig
from adaptivetokstream.buffer import ProgressiveReceiver
from adaptivetokstream.config import Config, NetworkConfig, StreamingConfig
from adaptivetokstream.estimator import StagePriorEstimator
from adaptivetokstream.protocol import Hello, read_hello
from adaptivetokstream.scheduler import AdaptiveScheduler, Policy
from adaptivetokstream.streaming import StreamSender
from adaptivetokstream.udp_runtime import UdpReceiverRuntime, UdpSenderRuntime, wait_udp_hello
from adaptivetokstream.udp_transport import (
    MAX_CHUNK_BYTES,
    TIER_BASE,
    TIER_OPT,
    FeedbackPayload,
    UdpCongestionControl,
    UdpPacket,
    UdpSendScheduler,
    encode_ts_us,
)


def test_udp_cc_iw10_loss_clamp_and_clean_ramp() -> None:
    # 1. Cold-start max_inflight_bytes allows a full 64 KB frame-0 burst without 5-RTT IW10 choke
    cc0 = UdpCongestionControl(initial_mbps=4.0, rtt_ms=30.0)
    assert cc0.max_inflight_bytes() >= 24 * MAX_CHUNK_BYTES

    # 2. Under 5% random loss with a 1.37 Mbps bottleneck (~171 KB/s), pacing/telemetry must NOT stick at 3.8 Mbps
    cc_loss = UdpCongestionControl(initial_mbps=3.0, rtt_ms=35.0)
    t = 0.0
    acked = 0
    for _ in range(22):
        t += 0.04
        acked += 6_850  # 171.25 KB/s = 1.37 Mbps
        fb = FeedbackPayload(encode_ts_us(t - 0.036), 100, 100, 0, acked, 171_250, 50, (), ())
        cc_loss.on_feedback(fb, t, inflight_bytes=12_000)
    assert 130_000.0 <= cc_loss.delivery_bps <= 200_000.0
    assert cc_loss.pacing_bps <= 220_000.0
    ti = cc_loss.telemetry_dict(0, 2)
    assert float(ti["delivery_rate_mbps"]) <= 1.76

    # 3. On a clean 0%-loss link, upward probing ramps to >= 6 Mbps (750 KB/s) within 1.5 s
    cc_clean = UdpCongestionControl(initial_mbps=2.0, rtt_ms=30.0)
    t = 0.0
    acked = 0
    for _ in range(36):
        t += 0.04
        acked += int(cc_clean.pacing_bps * 0.04)
        fb = FeedbackPayload(encode_ts_us(t - 0.030), 200, 200, 0, acked, round(cc_clean.pacing_bps), 0, (), ())
        cc_clean.on_feedback(fb, t, inflight_bytes=max(8_000, int(0.5 * cc_clean.max_inflight_bytes())))
    assert cc_clean.pacing_bps >= 750_000.0


def test_udp_scheduler_tier_opt_band_unreliable_and_cancelable() -> None:
    sched = UdpSendScheduler(enable_fec=True)
    # Unit 1 has TIER_BASE (1500 B) + TIER_OPT (4000 B); Unit 2 has TIER_BASE (1500 B)
    sched.enqueue_data_span(1, 0, b"A" * 1500, tier=TIER_BASE, protect_fec=True, fec_block_k=4)
    sched.enqueue_data_span(1, 1500, b"O" * 4000, tier=TIER_OPT, protect_fec=True, fec_block_k=4)
    sched.enqueue_data_span(2, 0, b"B" * 1500, tier=TIER_BASE, protect_fec=True, fec_block_k=4)

    # mandatory_queued_bytes() must exclude TIER_OPT
    mand_b = sched.mandatory_queued_bytes()
    tot_b = sched.queued_bytes()
    assert tot_b - mand_b > 4000

    # Band 1 (Unit 1 BASE, Unit 2 BASE) must strictly preempt Band 2 (Unit 1 OPT)
    popped: list[UdpPacket] = []
    for _ in range(7):
        item = sched.pop_next(0.05)
        if item is not None:
            popped.append(item.pkt)
    base_pkts = [p for p in popped if p.tier == TIER_BASE]
    assert len(base_pkts) >= 4
    # First popped packets must all be TIER_BASE of unit 1 & 2 before ANY TIER_OPT of unit 1!
    first_opt_idx = next((i for i, p in enumerate(popped) if p.tier == TIER_OPT), len(popped))
    assert all(p.tier == TIER_BASE for p in popped[:first_opt_idx])
    assert all(p.fec_k == 0 for p in popped if p.tier == TIER_OPT)

    # NACK and PTO must NEVER retransmit an unreliable TIER_OPT packet
    opt_pkt = next(p for p in popped if p.tier == TIER_OPT)
    fb = FeedbackPayload(0, 0, opt_pkt.seq, 0, 0, 0, 100, (opt_pkt.seq,), ())
    sched.on_feedback(fb, 0.20, 30.0)
    sched.schedule_timeouts(0.60, 30.0, 5.0)
    assert opt_pkt.seq not in sched.unacked

    # Prune remaining overdue TIER_OPT packets on unit 1
    cancelled = sched.prune_expired_optional({1: 0.10, 2: 0.50}, now=0.09, pacing_bps=100_000.0,
                                             one_way_s=0.015, decode_s=0.015)
    assert cancelled and cancelled[0][0] == 1 and cancelled[0][2] > 0
    assert sched.cancelled_opt_bytes == cancelled[0][2]
    remaining = []
    while (item := sched.pop_next(0.10)) is not None:
        remaining.append(item.pkt)
    assert all(p.tier != TIER_OPT for p in remaining)


def test_udp_scheduler_single_session_unit_ordered_opt_and_downstream_cancel() -> None:
    sched = UdpSendScheduler(enable_fec=False, unit_ordered_opt=True)
    sched.enqueue_data_span(1, 0, b"A" * 1500, tier=TIER_BASE)
    sched.enqueue_data_span(1, 1500, b"O" * 3500, tier=TIER_OPT)
    sched.enqueue_data_span(2, 0, b"B" * 1500, tier=TIER_BASE)

    # With unit_ordered_opt=True and ample deadline, Unit 1 TIER_BASE -> Unit 1 TIER_OPT -> Unit 2 TIER_BASE
    cancelled_none = sched.prune_expired_optional(
        {1: 0.50, 2: 0.55}, now=0.05, pacing_bps=500_000.0, one_way_s=0.01, decode_s=0.01
    )
    assert cancelled_none == []
    popped_order = []
    while (it := sched.pop_next(0.05)) is not None:
        popped_order.append((it.unit_id, it.pkt.tier))
    assert popped_order == [
        (1, TIER_BASE), (1, TIER_BASE),
        (1, TIER_OPT), (1, TIER_OPT), (1, TIER_OPT), (1, TIER_OPT),
        (2, TIER_BASE), (2, TIER_BASE),
    ]

    # When Unit 1 TIER_OPT would push Unit 2 past deadline[2] - 15 ms, prune_expired_optional cancels Unit 1 TIER_OPT
    sched2 = UdpSendScheduler(enable_fec=False, unit_ordered_opt=True)
    sched2.enqueue_data_span(1, 0, b"A" * 1500, tier=TIER_BASE)
    sched2.enqueue_data_span(1, 1500, b"O" * 3500, tier=TIER_OPT)
    sched2.enqueue_data_span(2, 0, b"B" * 1500, tier=TIER_BASE)
    cancelled = sched2.prune_expired_optional(
        {1: 0.50, 2: 0.14}, now=0.05, pacing_bps=80_000.0, one_way_s=0.015, decode_s=0.015
    )
    assert cancelled and cancelled[0][0] == 1 and cancelled[0][2] == 3500
    after_cancel = []
    while (it := sched2.pop_next(0.05)) is not None:
        after_cancel.append((it.unit_id, it.pkt.tier))
    assert after_cancel == [(1, TIER_BASE), (1, TIER_BASE), (2, TIER_BASE), (2, TIER_BASE)]


def test_choose_progressive_qp_prefers_higher_sustained_vmaf_for_kref1() -> None:
    rows = []
    # Synthetic calibration table mirroring PHT-LD k_ref=1 RD points:
    # At 3.2 Mbps (13,333 B/frame @ 30fps): QP 48 stage 5 fits and beats QP 63 stage 1!
    specs = {
        16: [(1, 1000, 60.0), (5, 1600, 63.0)],
        32: [(1, 2500, 75.0), (5, 4200, 81.0)],
        48: [(1, 5600, 84.0), (2, 7000, 86.5), (5, 11000, 92.5), (8, 12000, 92.6)],
        63: [(1, 10500, 87.5), (2, 15000, 90.0), (5, 25000, 96.5), (8, 29000, 96.8)],
    }
    for qp, stgs in specs.items():
        for stg, wb, vmaf in stgs:
            rows.append({
                "intra": False, "qp": qp, "reference_stage": 1, "stage": stg,
                "wire_bytes_per_frame": wb, "vmaf": vmaf, "decode_ms": 14.0,
            })
    prior = StagePriorEstimator(rows=rows, ref_tier_rows=rows)
    qp = prior.choose_progressive_qp(
        intra=False,
        count=1,
        budget_bytes=13_333.0,
        sustained_budget_bytes=13_333.0,
        candidates=(16, 32, 48, 63),
        reference_stage=1,
    )
    assert qp == 48


class _FakeKRef1Backend:
    """Fake PHT-LD L8 k_ref=1 backend with large cancelable stage 2..8 optional enhancements."""

    def __init__(self, decode_ms: float = 8.0) -> None:
        self.decode_ms = decode_ms
        self._caps = CodecCapabilities(
            1, 8, reference_stage=1, qp_candidates=(16, 32, 48, 63),
            incremental_entropy_decode=True, max_active_decode_sessions=1,
        )
        self._id = CodecIdentity("pht_ld", "drec", "a" * 40, ("b" * 64,), "fake-kref1")

    @property
    def capabilities(self) -> CodecCapabilities:
        return self._caps

    @property
    def identity(self) -> CodecIdentity:
        return self._id

    def create_encoder(self):
        return _FakeKRef1Endpoint(self)

    def create_decoder(self, *, isolated=False):
        return _FakeKRef1Endpoint(self)


class _FakeKRef1Endpoint:
    def __init__(self, backend: _FakeKRef1Backend) -> None:
        self.backend = backend
        self._ref_ver = 0
        self._prev_dep = None

    def encode(self, frames, *, qp=None, force_intra=False, reference_stage=None):
        pix = int(frames.frames[0, 0, 0, 0])
        is_intra = force_intra or self._prev_dep is None
        if is_intra:
            self._ref_ver += 1
            payload = bytes([pix % 251]) * 4000
            points = (PrefixPoint(1, 4000),)
            unit = make_unit(frames, self.backend.identity, payload, points, qp=qp or 32,
                             reference_stage=1, reference_version=self._ref_ver)
        else:
            # Stage 1 = 1500 B (k_ref=1), Stages 2..8 = +1000 B each (total 8500 B, 7000 B TIER_OPT)
            points = tuple(PrefixPoint(s, 1500 + (s - 1) * 1000) for s in range(1, 9))
            payload = bytes([pix % 251]) * 8500
            unit = make_unit(frames, self.backend.identity, payload, points, qp=qp or 48,
                             reference_stage=1, reference_version=self._ref_ver,
                             parent=self._prev_dep)
        self._prev_dep = unit.descriptor.key
        return unit

    def decode_fragment(self, descriptor, offset, payload, stage, *, render=True):
        shape = (descriptor.valid_frames, 3, descriptor.height, descriptor.width)
        seed = payload[0] if payload else descriptor.unit_id
        pixels = np.full(shape, (seed + stage) % 255, dtype=np.uint8) if render else None
        ref_committed = 0 < descriptor.reference_stage <= stage
        return DecodeResult(
            descriptor.unit_id, stage, pixels, ref_committed, DecodeCost(self.backend.decode_ms)
        )

    def retire(self, unit_id):
        pass

    def reset(self):
        pass

    def close(self):
        pass


def test_udp_loopback_kref1_cancel_post_encode_opt(prepared, tmp_path: Path) -> None:
    """Verify k_ref=1 post-encode TIER_OPT cancellation preserves ACK invariants & zero frame drops."""
    rows = []
    for qp, mult in ((16, 0.5), (32, 0.8), (48, 1.0), (63, 1.5)):
        rows.append({"intra": True, "qp": qp, "stage": 1, "wire_bytes_per_frame": 4000 * mult, "vmaf": 80.0, "decode_ms": 8.0})
        for s in range(1, 9):
            rows.append({
                "intra": False, "qp": qp, "reference_stage": 1, "stage": s,
                "wire_bytes_per_frame": (1500 + (s - 1) * 1000) * mult,
                "vmaf": 70.0 + qp * 0.2 + s * 1.5, "decode_ms": 8.0,
            })
    prior = StagePriorEstimator(rows=rows, ref_tier_rows=[r for r in rows if not r["intra"]])
    backend = _FakeKRef1Backend()
    cfg = Config(
        BackendConfig("pht_ld", variant="drec", layers=8, reference_stage=1),
        NetworkConfig(
            bandwidth_mbps=4.0,
            initial_estimate_mbps=3.5,
            rtt_ms=25.0,
            pacing="kernel",
            transport="udp",
            udp_fec=True,
        ),
        StreamingConfig(mode="live", policy="deadline_mpc", delay_ms=220, cancel_post_encode_opt=True),
        seed=13,
    ).validate()
    n_frames = 12
    hello = Hello(
        1, backend.identity, backend.capabilities, prepared.width, prepared.height,
        prepared.fps, prepared.pts_us[:n_frames], "live", 220,
    )
    small_video = type(prepared)(
        prepared.path, prepared.frames[:n_frames], prepared.pts_us[:n_frames], prepared.fps, prepared.metadata
    )
    rx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx_sock.bind(("127.0.0.1", 0))
    rx_addr = rx_sock.getsockname()
    proxy_tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    proxy_tx.bind(("127.0.0.1", 0))
    proxy_rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    proxy_rx.bind(("127.0.0.1", 0))
    tx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    tx_sock.connect(proxy_tx.getsockname())

    stop_proxy = threading.Event()

    def _throttled_proxy() -> None:
        # Start at ~4 Mbps so TIER_OPT is enqueued, then drop to ~1.0 Mbps (125 KB/s) so TIER_OPT is cancelled
        tx_addr = None
        next_free = 0.0
        import time as _time
        t_start = _time.monotonic()
        while not stop_proxy.is_set():
            ready, _, _ = _select.select([proxy_tx, proxy_rx], [], [], 0.002)
            for s in ready:
                data, addr = s.recvfrom(4096)
                if s is proxy_tx:
                    tx_addr = addr
                    now = _time.monotonic()
                    rate_bps = 500_000.0 if (now - t_start) < 0.14 else 125_000.0
                    next_free = max(now, next_free) + len(data) / rate_bps
                    if next_free > now:
                        _time.sleep(min(next_free - now, 0.025))
                    proxy_rx.sendto(data, rx_addr)
                elif tx_addr is not None:
                    proxy_tx.sendto(data, tx_addr)

    rx_result: dict = {}
    rx_err: list[Exception] = []

    def _run_rx() -> None:
        try:
            body, hbytes, peer = wait_udp_hello(rx_sock, 15.0)
            h = read_hello(body)
            rx = ProgressiveReceiver(backend.create_decoder(), backend.identity, backend.capabilities)
            rx_result.update(
                UdpReceiverRuntime(cfg, rx_sock, peer, rx, tmp_path / "rx", h, 15.0, 1.0).run(hbytes)
            )
        except (OSError, RuntimeError, ValueError, TimeoutError) as exc:  # pragma: no cover
            rx_err.append(exc)

    p_th = threading.Thread(target=_throttled_proxy, daemon=True)
    r_th = threading.Thread(target=_run_rx, daemon=True)
    p_th.start()
    r_th.start()
    try:
        sched = AdaptiveScheduler(Policy.MPC, prior, prior, vod=False)
        tx = StreamSender(hello, cfg, sched)
        tx_rep = UdpSenderRuntime(
            cfg, tx_sock, tx, video=small_video, encoder=backend.create_encoder(),
            timeout=15.0, output=tmp_path / "tx",
        ).run()
        r_th.join(timeout=2.0)
        assert not rx_err, rx_err
        assert not r_th.is_alive()
        assert len(rx_result["playback"]) == n_frames
        assert rx_result["frame_drops"] == 0
        assert tx_rep["udp_cancelled_opt_bytes"] > 0
        assert len(tx_rep["timeseries"]) > 0
        assert len(tx_rep["unit_timings"]) > 0
        assert rx_result["l_e2e_on_time_p95_ms"] is not None
        assert rx_result["l_e2e_age_p95_ms"] is not None
    finally:
        stop_proxy.set()
        p_th.join(timeout=2.0)
        for s in (tx_sock, rx_sock, proxy_tx, proxy_rx):
            s.close()


def test_choose_encoding_plan_honors_fixed_qp_under_dynamic_policies() -> None:
    backend = _FakeKRef1Backend()
    rows = []
    for intra in (True, False):
        for qp in (16, 32, 48, 63):
            for s in range(1, 9):
                rows.append({
                    "intra": intra, "qp": qp, "reference_stage": 1, "stage": s,
                    "wire_bytes_per_frame": 1000 + (64 - qp) * 40 + s * 300,
                    "vmaf": 70.0 + qp * 0.2 + s * 1.5, "decode_ms": 8.0,
                })
    prior = StagePriorEstimator(rows=rows, ref_tier_rows=[r for r in rows if not r["intra"]])
    from adaptivetokstream.scheduler import SendState

    st = SendState(
        now=0.1, available=0.1, decoder_available=0.1, goodput=400_000.0, one_way=0.015,
    )
    for pol, opt_flag in ((Policy.FULL_ONLY, False), (Policy.MPC, True)):
        sched = AdaptiveScheduler(pol, prior, prior, vod=False)
        qp, k_ref = sched.choose_encoding_plan(
            backend.capabilities, 48, intra=False, count=1, state=st,
            deadline=0.2, duration=1.0 / 30.0, progressive_opt_qp=opt_flag,
        )
        assert (qp, k_ref) == (48, 1)


def test_udp_reasm_window_aging_and_cc_app_limited_no_collapse() -> None:
    from adaptivetokstream.udp_transport import UdpReceiverReassembler

    reasm = UdpReceiverReassembler()
    # Receive seq 1..20 with 3 losses at t=0.0..0.05
    for seq in range(1, 21):
        if seq in (5, 6, 7):
            continue
        reasm.observe_packet(UdpPacket(0, TIER_BASE, seq, 1, 0, 1, 0, 0, 0, 1000 + seq, b"x"), 1200, 0.02 + seq * 0.001)
    fb_lost = reasm.build_feedback(0.10, [])
    assert fb_lost.loss_permille > 100
    assert reasm.loss_permille(0.10) > 100
    # After 0.60 s of clean low-rate packets, old cliff losses age out cleanly
    reasm.observe_packet(UdpPacket(0, TIER_BASE, 21, 1, 0, 1, 0, 0, 0, 2000, b"x"), 1200, 0.70)
    assert reasm.loss_permille(0.70) == 0

    # App-limited CC must NOT drag delivery_bps down when inflight < 3 * MAX_CHUNK_BYTES
    cc = UdpCongestionControl(initial_mbps=2.0, rtt_ms=30.0)
    cc.delivery_bps = 250_000.0
    cc.pacing_bps = 240_000.0
    acked = 50_000
    t = 1.0
    for _ in range(10):
        t += 0.04
        acked += 2_000  # 50 KB/s app-limited stream (below bottleneck)
        fb = FeedbackPayload(encode_ts_us(t - 0.030), 100, 100, 0, acked, 50_000, 140, (), ())
        cc.on_feedback(fb, t, inflight_bytes=2_000)
    assert cc.delivery_bps >= 200_000.0
    assert cc.pacing_bps >= 150_000.0


def test_progressive_qp_sustained_core_guard_and_opt_unconfirmed_weight() -> None:
    from adaptivetokstream.scheduler import SendState

    backend = _FakeKRef1Backend()
    rows = []
    for intra in (True, False):
        for qp in (16, 32, 48, 63):
            for s in range(1, 9):
                if qp == 63:
                    w = 18_000 + (s - 1) * 6_000
                    v = 91.0 + s
                elif qp == 48:
                    w = 10_000 + (s - 1) * 2_250
                    v = 65.0 + s * 6.0  # S5 = 89.0
                elif qp == 32:
                    w = 4_500 + (s - 1) * 650
                    v = 55.0 + s * 2.0  # S5 = 63.0
                else:
                    w = 1_800 + (s - 1) * 160
                    v = 40.0 + s
                rows.append({
                    "intra": intra, "qp": qp, "reference_stage": 1, "stage": s,
                    "wire_bytes_per_frame": w, "vmaf": v, "decode_ms": 8.0,
                })
    prior = StagePriorEstimator(rows=rows, ref_tier_rows=[r for r in rows if not r["intra"]])
    # S5(63)=42_000 > 1.15 * 22_000 (25_300), whereas S5(48)=19_000 <= 25_300 -> must pick 48, not 63!
    chosen = prior.choose_progressive_qp(
        intra=False, count=1, budget_bytes=22_000, sustained_budget_bytes=22_000,
        candidates=(16, 32, 48, 63), reference_stage=1,
    )
    assert chosen == 48

    # StreamSender.state() weights unconfirmed TIER_OPT at 0.25 when cancel_post_encode_opt=True
    from fractions import Fraction

    from adaptivetokstream.config import Config, NetworkConfig, StreamingConfig
    from adaptivetokstream.protocol import Hello

    cfg = Config(
        BackendConfig("pht_ld", variant="drec", layers=8, reference_stage=1),
        NetworkConfig(bandwidth_mbps=4.0, transport="udp", udp_fec=True),
        StreamingConfig(mode="live", policy="deadline_mpc", delay_ms=200, cancel_post_encode_opt=True),
    ).validate()
    hello = Hello(1, backend.identity, backend.capabilities, 1920, 1080,
                  Fraction(30), tuple(i * 33_333 for i in range(4)), "live", 200)
    sched = AdaptiveScheduler(Policy.MPC, prior, prior, vod=False)
    tx = StreamSender(hello, cfg, sched)
    from adaptivetokstream.backends.contracts import FrameBatch
    from adaptivetokstream.streaming import Pending

    enc = backend.create_encoder()
    _ = enc.encode(FrameBatch(np.zeros((1, 3, 16, 16), dtype=np.uint8), (0,), (0,)), qp=16, force_intra=True)
    batch = FrameBatch(np.zeros((1, 3, 16, 16), dtype=np.uint8), (1,), (33_333,))
    unit = enc.encode(batch, qp=48, force_intra=False)
    ref_end = unit.descriptor.end_offset(1)
    full_end = unit.descriptor.end_offset(8)
    tx.pending[unit.descriptor.unit_id] = Pending(unit, queued_offset=full_end, acked_offset=0)
    st = tx.state(0.1, 0.1)
    assert st.unconfirmed_bytes == ref_end + round(0.25 * (full_end - ref_end))
    # Verify SendState sanity
    _ = SendState(0.1, 0.1, 0.1, 400_000.0, 0.015)


def test_playback_lazy_render_skips_intermediate_kref1_stages() -> None:
    from fractions import Fraction

    from adaptivetokstream.backends.contracts import FrameBatch
    from adaptivetokstream.playback import Playback
    from adaptivetokstream.protocol import Hello, ProgressivePacket

    class _DummyDec:
        def __init__(self) -> None:
            self.calls: list[tuple[int, int]] = []

        def decode_fragment(self, d, offset, data, target, *, render=True):
            self.calls.append((target, int(render)))
            frames = np.zeros((1, 3, 16, 16), dtype=np.uint8) if render else None
            return DecodeResult(d.unit_id, target, frames, 0 < d.reference_stage <= target, DecodeCost(2.0, 1.0, 0.0))

        def retire(self, unit_id: int) -> None:
            pass

        def reset(self) -> None:
            pass

    backend = _FakeKRef1Backend()
    enc = backend.create_encoder()
    pts = (0, 33_333)
    hello = Hello(1, backend.identity, backend.capabilities, 16, 16, Fraction(30), pts, "live", 200)
    dec = _DummyDec()
    rx = ProgressiveReceiver(dec, backend.identity, backend.capabilities)
    pb = Playback(hello, rx, lazy_render_lead_s=0.032)

    u_intra = enc.encode(FrameBatch(np.zeros((1, 3, 16, 16), dtype=np.uint8), (0,), (0,)), qp=16, force_intra=True)
    u_inter = enc.encode(FrameBatch(np.zeros((1, 3, 16, 16), dtype=np.uint8), (1,), (33_333,)), qp=48, force_intra=False)
    d_inter = u_inter.descriptor
    pb.begin_unit(u_intra.descriptor)
    rx.states[0].reference_committed = True
    rx.states[0].decoded_stage = 1
    rx.states[0].frames = np.zeros((1, 3, 16, 16), dtype=np.uint8)
    rx.committed = u_intra.descriptor.key
    pb.begin_unit(d_inter)

    # Arrival of Stage 1 early (due=0.233s, now=0.05s): must commit DPB with render=False
    s1_end = d_inter.end_offset(1)
    s7_end = d_inter.end_offset(7)
    s8_end = d_inter.end_offset(8)
    pb.receive(ProgressivePacket(1, 1, 0, u_inter.payload[:s1_end], 0.05), 0.05)
    job1 = pb.decode_ready(0.05)
    assert job1 is not None and job1.stage == 1 and job1.render is False
    rx.finish_decode(job1, dec.decode_fragment(d_inter, 0, u_inter.payload[:s1_end], 1, render=False))

    # Stages 2..7 arrive early (now=0.08s): NO redundant GPU renders!
    pb.receive(ProgressivePacket(1, 1, s1_end, u_inter.payload[s1_end:s7_end], 0.08), 0.08)
    assert pb.decode_ready(0.08) is None

    # Stage 8 arrives -> triggers ONE single render=True!
    pb.receive(ProgressivePacket(1, 1, s7_end, u_inter.payload[s7_end:s8_end], 0.10), 0.10)
    job8 = pb.decode_ready(0.10)
    assert job8 is not None and job8.stage == 8 and job8.render is True
    assert dec.calls == [(1, 0)]


def test_choose_progressive_qp_respects_budget_bytes_prevents_qp63_overshoot() -> None:
    rows = []
    # Exact calibration-like PHT-LD k_ref=1 RD table (bytes/frame and VMAF for S1/S5/S8)
    specs = {
        16: [(1, 1824.9, 40.65), (5, 2458.3, 45.58), (8, 2497.5, 45.46)],
        32: [(1, 4602.0, 55.65), (5, 7102.0, 68.02), (8, 7224.4, 67.98)],
        48: [(1, 10607.3, 64.94), (5, 19353.2, 89.26), (8, 20373.1, 89.75)],
        63: [(1, 19885.2, 66.55), (5, 43216.1, 98.87), (8, 48360.1, 99.31)],
    }
    for qp, stgs in specs.items():
        for stg, wb, vmaf in stgs:
            rows.append({
                "intra": False, "qp": qp, "reference_stage": 1, "stage": stg,
                "wire_bytes_per_frame": wb, "vmaf": vmaf, "decode_ms": 11.2,
            })
    prior = StagePriorEstimator(rows=rows, ref_tier_rows=rows)
    # Beauty-like pre-cliff: cscale=0.35, budget_bytes=10261, sustained=21151 -> must pick 48, not 63
    assert prior.choose_progressive_qp(
        intra=False,
        count=1,
        budget_bytes=10_261.0,
        sustained_budget_bytes=21_151.0,
        candidates=(16, 32, 48, 63),
        reference_stage=1,
        complexity_scale=0.35,
    ) == 48
    # Cliff-like pressure: cscale=0.70, budget_bytes=2000, sustained=3300 -> must pick 16
    assert prior.choose_progressive_qp(
        intra=False,
        count=1,
        budget_bytes=2_000.0,
        sustained_budget_bytes=3_300.0,
        candidates=(16, 32, 48, 63),
        reference_stage=1,
        complexity_scale=0.70,
    ) == 16


def test_playback_lazy_render_yields_when_rendered_and_next_unit_decodable() -> None:
    from fractions import Fraction

    from adaptivetokstream.backends.contracts import FrameBatch
    from adaptivetokstream.playback import Playback
    from adaptivetokstream.protocol import Hello, ProgressivePacket

    class _DummyDec:
        def decode_fragment(self, d, offset, data, target, *, render=True):
            frames = np.zeros((1, 3, 16, 16), dtype=np.uint8) if render else None
            return DecodeResult(d.unit_id, target, frames, 0 < d.reference_stage <= target, DecodeCost(2.0, 1.0, 0.0))

        def retire(self, unit_id: int) -> None:
            pass

        def reset(self) -> None:
            pass

    backend = _FakeKRef1Backend()
    enc = backend.create_encoder()
    pts = (0, 33_333, 66_666)
    hello = Hello(1, backend.identity, backend.capabilities, 16, 16, Fraction(30), pts, "live", 200)
    dec = _DummyDec()
    rx = ProgressiveReceiver(dec, backend.identity, backend.capabilities)
    pb = Playback(hello, rx, lazy_render_lead_s=0.032)

    u0 = enc.encode(FrameBatch(np.zeros((1, 3, 16, 16), dtype=np.uint8), (0,), (0,)), qp=16, force_intra=True)
    u1 = enc.encode(FrameBatch(np.zeros((1, 3, 16, 16), dtype=np.uint8), (1,), (33_333,)), qp=48, force_intra=False)
    u2 = enc.encode(FrameBatch(np.zeros((1, 3, 16, 16), dtype=np.uint8), (2,), (66_666,)), qp=48, force_intra=False)
    pb.begin_unit(u0.descriptor)
    rx.states[0].reference_committed = True
    rx.states[0].decoded_stage = 1
    rx.states[0].frames = np.zeros((1, 3, 16, 16), dtype=np.uint8)
    rx.committed = u0.descriptor.key
    pb.begin_unit(u1.descriptor)
    pb.begin_unit(u2.descriptor)

    s1_end = u1.descriptor.end_offset(1)
    s5_end = u1.descriptor.end_offset(5)
    s7_end = u1.descriptor.end_offset(7)
    # Unit 1 has Stage 1 DPB committed
    pb.receive(ProgressivePacket(1, 1, 0, u1.payload[:s1_end], 0.05), 0.05)
    j1 = pb.decode_ready(0.05)
    assert j1 is not None and j1.descriptor.unit_id == 1 and j1.stage == 1 and j1.render is False
    rx.finish_decode(j1, dec.decode_fragment(u1.descriptor, 0, u1.payload[:s1_end], 1, render=False))

    # Partial undecodable bytes (< Stage 1) on unit 2 must NOT force unit 1 to render early
    pb.receive(ProgressivePacket(1, 1, s1_end, u1.payload[s1_end:s5_end], 0.08), 0.08)
    pb.receive(ProgressivePacket(1, 2, 0, u2.payload[:100], 0.08), 0.08)
    assert pb.decode_ready(0.08) is None

    # Once unit 1 has already been rendered (e.g. stage 5) and unit 2 reaches stage >= 1,
    # single-session decoder must yield to unit 2 instead of re-rendering unit 1 for stage 7.
    st1 = rx.states[1]
    st1.decoded_stage = 5
    st1.frames = np.zeros((1, 3, 16, 16), dtype=np.uint8)
    pb.receive(ProgressivePacket(1, 1, s5_end, u1.payload[s5_end:s7_end], 0.12), 0.12)
    u2_s1 = u2.descriptor.end_offset(1)
    pb.receive(ProgressivePacket(1, 2, 100, u2.payload[100:u2_s1], 0.12), 0.12)
    j_next = pb.decode_ready(0.12)
    assert j_next is not None and j_next.descriptor.unit_id == 2 and j_next.stage == 1


def test_udp_cc_telemetry_ignores_idle_jitter_qms_without_lock() -> None:
    cc = UdpCongestionControl(initial_mbps=2.0, rtt_ms=24.0)
    cc.bytes_acked = 50_000
    cc.pacing_bps = 250_000.0
    cc.delivery_bps = 35_000.0
    cc.srtt_ms = 33.5
    cc.min_rtt_ms = 24.0
    cc.rttvar_ms = 0.5
    cc.loss_ewma = 0.0

    idle_ti = cc.telemetry_dict(0, 1)
    assert float(idle_ti["delivery_rate_mbps"]) >= 1.9

    loaded_ti = cc.telemetry_dict(0, 4)
    assert float(loaded_ti["delivery_rate_mbps"]) <= 0.4


def test_udp_eos_retries_and_post_playback_retire_bypass_queue_limit(tmp_path: Path) -> None:
    from fractions import Fraction

    from adaptivetokstream.config import Config
    from adaptivetokstream.media import PreparedVideo
    from adaptivetokstream.protocol import Hello
    from adaptivetokstream.streaming import StreamSender
    from adaptivetokstream.udp_runtime import UdpSenderRuntime
    from adaptivetokstream.udp_transport import PKT_DATA, PKT_EOS, TIER_BASE, UdpSendScheduler

    sched = UdpSendScheduler(enable_fec=False, unit_ordered_opt=True)
    sched.enqueue_unit_control(0, b"u0")
    sched.enqueue_data_span(0, 0, b"A" * 600, tier=TIER_BASE)
    p_u = sched.pop_next(0.0)
    p_d = sched.pop_next(0.0)
    assert p_u is not None and p_d is not None
    # Simulate UNIT ACKed and 12 prior sends on data packet -> no 13th retry allowed
    p_u.acked = True
    p_d.send_count = 12
    p_d.last_sent = 0.0
    sched.schedule_timeouts(1.0, srtt_ms=30.0, rttvar_ms=5.0)
    assert sched.pop_next(1.0) is None

    # Enqueue EOS and verify it retries past send_count == 12 while stale UNIT/DATA are retired
    sched.enqueue_eos()
    p_eos = sched.pop_next(1.1)
    assert p_eos is not None and p_eos.pkt.kind == PKT_EOS
    p_eos.send_count = 12
    p_eos.last_sent = 1.1
    sched.retire_through(0xFFFFFFFE)
    assert p_d.seq not in sched.unacked and p_eos.seq in sched.unacked
    sched.enqueue_unit_control(1, b"u1")
    sched.enqueue_data_span(1, 0, b"B" * 600, tier=TIER_BASE)
    sched.schedule_timeouts(2.0, srtt_ms=30.0, rttvar_ms=5.0)
    nxt = sched.pop_next(2.0)
    assert nxt is not None and nxt.pkt.kind == PKT_EOS
    assert sched.pop_next(2.0) is None
    assert not any(v.pkt.kind == PKT_DATA for v in sched.unacked.values())

    # Verify UdpSenderRuntime._enqueue_stream_messages clears stale queue & emits EOS once playback finishes
    backend = _FakeKRef1Backend()
    cfg = Config()
    pts = (0, 33_333, 66_666)
    hello = Hello(1, backend.identity, backend.capabilities, 16, 16, Fraction(30), pts, "live", 150)
    prior = StagePriorEstimator([])
    tx = StreamSender(hello, cfg, AdaptiveScheduler(Policy.MPC, prior, prior, vod=False))
    tx.hello_sent = True
    tx.playback_frame = len(pts)
    video = PreparedVideo(
        path=tmp_path / "dummy.mp4",
        frames=np.zeros((3, 3, 16, 16), dtype=np.uint8),
        pts_us=pts,
        fps=Fraction(30),
        metadata={},
    )
    rt = UdpSenderRuntime(cfg, object(), tx, video=video, encoder=None, timeout=10.0, output=tmp_path)
    rt.udp.enqueue_data_span(0, 0, b"Z" * 30_000, tier=TIER_BASE)
    assert rt.udp.queued_bytes() > rt.QUEUE_LIMIT_BYTES
    rt._enqueue_stream_messages(1.0)
    assert tx.eos is True
    emitted = []
    while (item := rt.udp.pop_next(1.0)) is not None:
        emitted.append(item.pkt.kind)
    assert emitted == [PKT_EOS]


def test_udp_receiver_reannounces_status_post_playback_after_last_status_interval(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from fractions import Fraction

    from adaptivetokstream.config import Config
    from adaptivetokstream.playback import Playback
    from adaptivetokstream.protocol import EOS, STATUS, Hello, read_status
    from adaptivetokstream.udp_transport import PKT_EOS, TIER_BASE, FeedbackPayload, UdpPacket

    backend = _FakeKRef1Backend()
    cfg = Config()
    pts = (0, 33_333, 66_666)
    hello = Hello(1, backend.identity, backend.capabilities, 16, 16, Fraction(30), pts, "live", 150)
    rx = ProgressiveReceiver(backend.create_decoder(), backend.identity, backend.capabilities)
    pb = Playback(hello, rx)
    pb.advance(0.25)
    assert pb.done is True and pb.eos is False

    sock_rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock_peer = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock_rx.bind(("127.0.0.1", 0))
    sock_peer.bind(("127.0.0.1", 0))
    sock_rx.setblocking(False)
    sock_peer.settimeout(2.0)

    seen_status: list[int] = []
    seen_eos: list[bool] = []
    rx_addr = sock_rx.getsockname()

    def _peer() -> None:
        while True:
            raw, _ = sock_peer.recvfrom(4096)
            pkt = UdpPacket.unpack(raw)
            fb = FeedbackPayload.unpack(pkt.payload)
            for frame in fb.reverse_frames:
                if frame[4:5] == STATUS:
                    pf = read_status(frame[5:]).playback_frame
                    seen_status.append(pf)
                    if pf == len(pts):
                        sock_peer.sendto(
                            UdpPacket(PKT_EOS, TIER_BASE, 11, 0xFFFFFFFF, 0, 1, 0, 0, 0, 0, b"").pack(),
                            rx_addr,
                        )
                elif frame[4:5] == EOS:
                    seen_eos.append(True)
                    return

    t = threading.Thread(target=_peer, daemon=True)
    t.start()
    try:
        rx_rt = UdpReceiverRuntime(cfg, sock_rx, sock_peer.getsockname(), rx, tmp_path, hello, 1.5, 1.0)
        rx_rt.reasm.highest_seq = 10
        # Simulate recent keepalive (_last_fb_at = 0.025s ago) while last STATUS was 0.15s ago
        now0 = rx_rt.now()
        rx_rt._last_fb_at = now0 - 0.025
        rx_rt.feedback.last_status = now0 - 0.15
        rx_rt.feedback.playback_frame = len(pts)
        with ThreadPoolExecutor(max_workers=1) as pool:
            rx_rt._loop(pb, pool)
        t.join(timeout=2.0)
        assert seen_status and all(pf == len(pts) for pf in seen_status)
        assert seen_eos == [True]
        assert rx_rt.feedback.last_status >= now0
    finally:
        sock_rx.close()
        sock_peer.close()


def test_adaptive_kref_selects_kref5_calm_and_kref1_volatile_with_optimistic_qp() -> None:
    rows = []
    specs = {
        (16, 1): [(1, 1825.0, 40.6), (5, 2458.0, 45.6), (8, 2497.0, 45.5)],
        (32, 1): [(1, 4602.0, 55.7), (5, 7102.0, 68.0), (8, 7224.0, 68.0)],
        (48, 1): [(1, 10607.0, 64.9), (5, 19353.0, 89.3), (8, 20373.0, 89.7)],
        (63, 1): [(1, 19885.0, 66.5), (5, 43216.0, 98.9), (8, 48360.0, 99.3)],
        (16, 5): [(1, 1759.0, 43.2), (5, 2374.0, 47.9), (8, 2414.0, 47.8)],
        (32, 5): [(1, 4470.0, 58.4), (5, 6976.0, 71.1), (8, 7110.0, 71.0)],
        (48, 5): [(1, 10425.0, 67.0), (5, 19593.0, 91.7), (8, 20836.0, 92.3)],
        (63, 5): [(1, 19412.0, 68.6), (5, 43492.0, 99.3), (8, 49721.0, 99.7)],
    }
    for (qp, kr), stgs in specs.items():
        for stg, wb, vmaf in stgs:
            rows.append({
                "intra": False, "qp": qp, "reference_stage": kr, "stage": stg,
                "wire_bytes_per_frame": wb, "vmaf": vmaf, "decode_ms": 12.0,
            })
    prior = StagePriorEstimator(rows=rows, ref_tier_rows=rows)

    # 1. Calm network -> selects k_ref=5 with QP=48 (matches Native budget rule)
    assert prior.choose_adaptive_kref_plan(
        count=1, budget_bytes=22_000.0, sustained_budget_bytes=22_000.0,
        optimistic_budget_bytes=22_000.0, candidates=(16, 32, 48, 63),
        full_reference_stage=5, max_stage=5, complexity_scale=1.0,
        volatile_or_stressed=False, severely_congested=False,
    ) == (48, 5)

    # 2. Volatile/stressed network -> switches to k_ref=1 and avoids QP=48 overshoot
    # (eff_budget=10KB -> s5=19.3KB exceeds 1.05*eff_budget, whereas QP=32 has s5=7.1KB <= 10.5KB)
    assert prior.choose_adaptive_kref_plan(
        count=1, budget_bytes=12_000.0, sustained_budget_bytes=10_000.0,
        optimistic_budget_bytes=18_500.0, candidates=(16, 32, 48, 63),
        full_reference_stage=5, max_stage=5, complexity_scale=1.0,
        volatile_or_stressed=True, severely_congested=False,
    ) == (32, 1)

    # 3. Severely congested network -> strict survival cap (s5 <= 1.05 * 6000) selects QP=16, k_ref=1
    assert prior.choose_adaptive_kref_plan(
        count=1, budget_bytes=6_000.0, sustained_budget_bytes=6_000.0,
        optimistic_budget_bytes=18_500.0, candidates=(16, 32, 48, 63),
        full_reference_stage=5, max_stage=5, complexity_scale=1.0,
        volatile_or_stressed=True, severely_congested=True,
    ) == (16, 1)

    # 4. Transient zero instant budget on a calm link keeps k_ref=5 if sustained >= min_k5_cost;
    # ultra-low sustained (< 2374B) falls back to k_ref=1
    assert prior.choose_adaptive_kref_plan(
        count=1, budget_bytes=0.0, sustained_budget_bytes=5_000.0,
        optimistic_budget_bytes=5_000.0, candidates=(16, 32, 48, 63),
        full_reference_stage=5, max_stage=5, complexity_scale=1.0,
        volatile_or_stressed=False, severely_congested=False,
    ) == (16, 5)
    assert prior.choose_adaptive_kref_plan(
        count=1, budget_bytes=0.0, sustained_budget_bytes=2_000.0,
        optimistic_budget_bytes=2_000.0, candidates=(16, 32, 48, 63),
        full_reference_stage=5, max_stage=5, complexity_scale=1.0,
        volatile_or_stressed=False, severely_congested=False,
    ) == (16, 1)

    # 5. StreamSender calm link with local w_b alpha=0.85 + netem jitter stays k_ref=5;
    # genuine network queue spike (rtt=56, q_ms=29.7 > 20) latches k_ref=1 for 0.40s causal holdover
    from fractions import Fraction

    from adaptivetokstream.backends.contracts import FrameBatch
    from adaptivetokstream.streaming import Pending

    caps = CodecCapabilities(1, 8, 5, (16, 32, 48, 63), incremental_entropy_decode=True, max_active_decode_sessions=1)
    ident = CodecIdentity("pht_ld", "drec", "a" * 40, ("b" * 64,), "fake-adapt")
    pts = tuple(i * 33_333 for i in range(40))
    hello = Hello(1, ident, caps, 16, 16, Fraction(30), pts, "live", 150)
    cfg = Config(
        BackendConfig("pht_ld", variant="drec", layers=8, reference_stage=5),
        NetworkConfig(bandwidth_mbps=5.28, initial_estimate_mbps=5.28, rtt_ms=30.0, transport="udp", pacing="kernel"),
        StreamingConfig(mode="live", policy="deadline_mpc", delay_ms=150, adaptive_kref=True, max_useful_stage=5),
    )
    sender = StreamSender(hello, cfg, AdaptiveScheduler(Policy.MPC, prior, prior, vod=False, max_useful_stage=5))
    u0 = _FakeKRef1Backend().create_encoder().encode(
        FrameBatch(np.zeros((1, 3, 16, 16), dtype=np.uint8), (0,), (0,)), qp=32, force_intra=True
    )
    sender.pending[0] = Pending(unit=u0, queued_offset=4000, sent_offset=4000, acked_offset=0)
    sender.kernel_delivery_bps = 660_000.0
    sender.kernel_min_rtt_ms = 26.3
    sender.observe_kernel_telemetry(
        {
            "rtt_ms": 36.0, "min_rtt_ms": 26.3, "rttvar_ms": 2.0, "loss_ewma": 0.0,
            "bytes_acked": 50_000, "delivery_rate_mbps": 5.28,
        },
        now=0.100,
    )
    sender.kernel_congestion_alpha = 0.85
    assert sender.choose_encoding_plan(1, 1, intra=False, now=0.100, available=0.100, allow_dynamic_ref=True) == (32, 5)
    # Genuine queuing delay (rtt=56 vs min=26.3, idle_rttvar=2.0 -> q_ms=15.3; rtt=62 -> q_ms=21.3 > 16ms)
    # latches k_ref=1 for 0.18s fast-recovery causal holdover!
    sender.last_tcp = {"rtt_ms": 62.0, "min_rtt_ms": 26.3, "rttvar_ms": 2.0, "idle_rttvar_ms": 2.0, "loss_ewma": 0.0}
    assert sender.choose_encoding_plan(1, 1, intra=False, now=0.100, available=0.100, allow_dynamic_ref=True) == (32, 1)
    assert abs(sender._adaptive_k1_until - 0.280) < 1e-9
    # Calm again inside 0.18s holdover (now=0.200 < 0.280) -> still holds k_ref=1
    sender.last_tcp = {"rtt_ms": 32.0, "min_rtt_ms": 26.3, "rttvar_ms": 2.0, "idle_rttvar_ms": 2.0, "loss_ewma": 0.0}
    sender.kernel_congestion_alpha = 0.10
    assert sender.choose_encoding_plan(6, 1, intra=False, now=0.200, available=0.200, allow_dynamic_ref=True) == (32, 1)
    # After 0.18s holdover expires (now=0.350 > 0.280) -> cleanly returns to k_ref=5
    assert sender.choose_encoding_plan(10, 1, intra=False, now=0.350, available=0.350, allow_dynamic_ref=True) == (32, 5)

    # 6. FEC-aware burst-loss survival gate (G_survival > C_ref):
    # Moderate 4.5% random loss with ample slack stays k_ref=5 (XOR-FEC handles it without -3 VMAF tax);
    # severe burst loss (12% + active NACK) switches multi-packet frames (8000 B) to k_ref=1 + UEP
    # while small 1-2 packet frames (1800 B) still stay k_ref=5!
    sender.last_tcp = {"rtt_ms": 32.0, "min_rtt_ms": 30.0, "rttvar_ms": 2.0, "idle_rttvar_ms": 2.0, "loss_ewma": 0.045}
    sender._last_inter_bytes = 8000.0
    assert sender.choose_encoding_plan(12, 1, intra=False, now=0.450, available=0.450, allow_dynamic_ref=True)[1] == 5
    sender.last_tcp = {"rtt_ms": 32.0, "min_rtt_ms": 30.0, "rttvar_ms": 2.0, "idle_rttvar_ms": 2.0, "loss_ewma": 0.12}
    sender._kernel_last_retrans = 4
    sender._kernel_last_retrans_at = 0.480
    sender._last_inter_bytes = 1800.0
    assert sender.choose_encoding_plan(13, 1, intra=False, now=0.500, available=0.500, allow_dynamic_ref=True)[1] == 5
    sender._last_inter_bytes = 8000.0
    assert sender.choose_encoding_plan(14, 1, intra=False, now=0.520, available=0.520, allow_dynamic_ref=True)[1] == 1


def test_scheduler_max_useful_stage_caps_tail_stages() -> None:
    from adaptivetokstream.backends.contracts import FrameBatch
    from adaptivetokstream.scheduler import SendState, UnitView

    backend = _FakeKRef1Backend()
    enc = backend.create_encoder()
    enc.encode(FrameBatch(np.zeros((1, 3, 16, 16), dtype=np.uint8), (0,), (0,)), qp=48, force_intra=True)
    u = enc.encode(FrameBatch(np.zeros((1, 3, 16, 16), dtype=np.uint8), (1,), (33_333,)), qp=48, force_intra=False)
    prior = StagePriorEstimator([])
    sched_capped = AdaptiveScheduler(Policy.MPC, prior, prior, vod=False, max_useful_stage=5)
    sched_open = AdaptiveScheduler(Policy.MPC, prior, prior, vod=False, max_useful_stage=None)

    view = UnitView(
        descriptor=u.descriptor,
        queued_offset=u.descriptor.end_offset(5),
        acked_offset=0,
        decoded_stage=0,
        deadline=5.0,
        reference_needed=False,
    )
    st = SendState(now=0.0, available=0.0, decoder_available=0.0, goodput=1_000_000.0, one_way=0.015)
    assert sched_capped.choose((view,), st) is None
    dec_open = sched_open.choose((view,), st)
    assert dec_open is not None and dec_open.stage > 5


def test_udp_prune_expired_optional_stage_atomic_and_low_delivery_rate() -> None:
    sched = UdpSendScheduler(enable_fec=False, unit_ordered_opt=True)
    # Enqueue 3 chunks (1140 B each = 3420 B payload, 3498 B wire) representing one Stage-2 enhancement
    sched.enqueue_data_span(1, 1140, b"X" * 3420, tier=TIER_OPT, protect_fec=False)
    # Deadline slack = 0.141 - 0.100 - 0.029 = 0.012s; at 250 KB/s link can carry 3000 B (2 pkts) < 3498 B (full stage).
    # Without stage_bounds, pkts 1 & 2 would transmit and waste bandwidth; with stage_bounds, ALL 3 cancel atomically.
    cancelled = sched.prune_expired_optional(
        {1: 0.141},
        now=0.100,
        pacing_bps=250_000.0,
        one_way_s=0.015,
        decode_s=0.014,
        stage_bounds={1: (1140, 4560)},
    )
    assert cancelled == [(1, 1140, 3420)]
    assert sched.queued_bytes() == 0
    assert sched.cancelled_opt_packets == 3


def test_playback_lazy_render_fuses_commit_and_render_for_kref5() -> None:
    from fractions import Fraction

    from adaptivetokstream.backends.contracts import (
        CodecIdentity,
        ReferenceDependency,
        UnitDescriptor,
    )
    from adaptivetokstream.playback import Playback

    class _DummyDec:
        def decode_fragment(self, *_a, **_kw):  # pragma: no cover
            raise AssertionError("not called")

        def retire(self, _uid: int) -> None:
            pass

        def reset(self) -> None:
            pass

    ident = CodecIdentity("pht_ld", "drec", "0" * 40, ("0" * 64,), "cfg")
    caps = CodecCapabilities(1, 8, 5, (32,), incremental_entropy_decode=True)
    hello = Hello(1, ident, caps, 16, 16, Fraction(30), (0, 33_333), "live", 200)
    rx = ProgressiveReceiver(_DummyDec(), ident, caps)
    pb = Playback(hello, rx, lazy_render_lead_s=0.032)

    intra = UnitDescriptor(0, (0,), (0,), 16, 16, ident, (PrefixPoint(1, 10, 0),), 32, 0, 1, True, None)
    pb.begin_unit(intra)
    prefixes = tuple(PrefixPoint(s, s * 10, 0) for s in range(1, 9))
    u_k5 = UnitDescriptor(1, (1,), (33_333,), 16, 16, ident, prefixes, 32, 0, 5, False, ReferenceDependency(0, 0))
    pb.begin_unit(u_k5)
    assert pb._should_render(rx.states[1], 5, now=0.0) is True

    # Dynamic per-frame k_ref=1 with large slack still defers RGB render (render=False)
    hello3 = Hello(1, ident, caps, 16, 16, Fraction(30), (0, 33_333, 66_666), "live", 200)
    rx3 = ProgressiveReceiver(_DummyDec(), ident, caps)
    pb3 = Playback(hello3, rx3, lazy_render_lead_s=0.032)
    pb3.begin_unit(intra)
    pb3.begin_unit(u_k5)
    u_k1 = UnitDescriptor(2, (2,), (66_666,), 16, 16, ident, prefixes, 32, 0, 1, False, ReferenceDependency(1, 0))
    pb3.begin_unit(u_k1)
    assert pb3._should_render(rx3.states[2], 1, now=0.0) is False


def test_mandatory_tier_enh_gets_symmetric_fec_while_opt_stays_unprotected() -> None:
    from adaptivetokstream.udp_transport import TIER_ENH

    sched = UdpSendScheduler(enable_fec=True)
    # Simulate _enqueue_mandatory_span split for k_ref=5 with loss_active=True
    s1_end = 1500
    payload = b"M" * 4500
    cut = s1_end
    sched.enqueue_data_span(1, 0, payload[:cut], tier=TIER_BASE, protect_fec=True, fec_block_k=4)
    sched.enqueue_data_span(1, s1_end, payload[cut:], tier=TIER_ENH, protect_fec=True, fec_block_k=4)
    sched.enqueue_data_span(1, 4500, b"O" * 3000, tier=TIER_OPT, protect_fec=False, fec_block_k=4)

    pkts: list[UdpPacket] = []
    while True:
        item = sched.pop_next(0.05)
        if item is None:
            break
        pkts.append(item.pkt)
    assert any(p.tier == TIER_BASE and p.fec_k > 0 for p in pkts)
    assert any(p.tier == TIER_ENH and p.fec_k > 0 for p in pkts)
    assert all(p.fec_k == 0 for p in pkts if p.tier == TIER_OPT)


def test_cancel_opt_mtu_packing_and_single_mtu_xfec(tmp_path: Path) -> None:
    from fractions import Fraction

    from adaptivetokstream.backends.contracts import (
        CodecIdentity,
        PrefixPoint,
        ReferenceDependency,
        UnitDescriptor,
    )
    from adaptivetokstream.media import PreparedVideo
    from adaptivetokstream.protocol import ProgressivePacket
    from adaptivetokstream.scheduler import Decision, SendState
    from adaptivetokstream.udp_transport import PKT_FEC

    # _packet_end emits [ref_end, stop) as one MTU-packed span (not 7 tiny stage packets),
    # and keeps single-MTU frames (<= 1140 B) atomic on TIER_BASE with symmetric cross-frame XOR-FEC.
    backend = _FakeKRef1Backend()
    cfg = Config(
        BackendConfig("pht_ld", variant="drec", layers=8, reference_stage=1),
        NetworkConfig(bandwidth_mbps=3.0, transport="udp", udp_fec=True),
        StreamingConfig(mode="live", policy="deadline_mpc", delay_ms=150, cancel_post_encode_opt=True),
    ).validate()
    pts = (0, 33_333)
    hello = Hello(1, backend.identity, backend.capabilities, 16, 16, Fraction(30), pts, "live", 150)
    prior = StagePriorEstimator([])
    tx = StreamSender(hello, cfg, AdaptiveScheduler(Policy.MPC, prior, prior, vod=False))
    st = SendState(0.1, 0.1, 0.1, 300_000.0, 0.015)

    ident = CodecIdentity("pht_ld", "fp16", "0" * 40, ("0" * 64,), "cfg")
    # Large frame: S1=1500, S2..S8=+200 each -> total 2900 B; enhancement span [1500, 2900) emitted in ONE call
    d_big = UnitDescriptor(
        1, (1,), (33_333,), 16, 16, ident,
        tuple(PrefixPoint(s, 1500 + (s - 1) * 200, 0) for s in range(1, 9)),
        32, 0, 1, False, ReferenceDependency(0, 0),
    )
    end_ref, _ = tx._packet_end(d_big, Decision(1, 8, 0, 2900, 0.15, 1.0), st)
    assert end_ref == 1500
    end_opt, _ = tx._packet_end(d_big, Decision(1, 8, 1500, 2900, 0.15, 1.0), st)
    assert end_opt == 2900

    # Tiny single-MTU frame <= 1140 B -> single atomic packet on TIER_BASE
    d_tiny = UnitDescriptor(
        2, (1,), (33_333,), 16, 16, ident,
        tuple(PrefixPoint(s, 600 + (s - 1) * 60, 0) for s in range(1, 9)),
        16, 0, 1, False, ReferenceDependency(1, 0),
    )
    end_tiny, _ = tx._packet_end(d_tiny, Decision(2, 8, 0, 1020, 0.15, 1.0), st)
    assert end_tiny == 1020

    video = PreparedVideo(
        path=tmp_path / "dummy.mp4",
        frames=np.zeros((2, 3, 16, 16), dtype=np.uint8),
        pts_us=pts, fps=Fraction(30), metadata={},
    )
    rt = UdpSenderRuntime(cfg, object(), tx, video=video, encoder=None, timeout=10.0, output=tmp_path)
    rt._enqueue_data_packet(
        ProgressivePacket(1, 2, 0, b"T" * 1020), d_tiny,
        progressive=True, cancel_opt=True, loss_active=True,
    )
    rt._enqueue_data_packet(
        ProgressivePacket(1, 1, 0, b"M" * 1500), d_big,
        progressive=True, cancel_opt=True, loss_active=True,
    )
    rt._enqueue_data_packet(
        ProgressivePacket(1, 1, 1500, b"O" * 1400), d_big,
        progressive=True, cancel_opt=True, loss_active=True,
    )
    big_pkts = []
    while (item := rt.udp.pop_next(0.2)) is not None:
        big_pkts.append(item.pkt)
    assert any(p.unit_id == 2 and p.tier == TIER_BASE and p.fec_k == 2 for p in big_pkts)
    assert any(p.kind == PKT_FEC and p.tier == TIER_BASE for p in big_pkts)
    assert any(p.tier == TIER_OPT and p.fec_k == 0 for p in big_pkts)
    assert len([p for p in big_pkts if p.tier == TIER_OPT]) == 2  # 1400 B packed into 2 chunks (1140 + 260)


def test_cross_frame_xor_fec_recovers_single_packet_base_frames_symmetrically() -> None:
    """Single-packet TIER_BASE frames get burst-interleaved cross-frame XOR-FEC (K=2) under loss."""
    from adaptivetokstream.udp_transport import (
        MAX_CHUNK_BYTES,
        PKT_DATA,
        PKT_FEC,
        TIER_BASE,
        TIER_OPT,
        FeedbackPayload,
        UdpPacket,
        UdpReceiverReassembler,
        UdpSendScheduler,
    )

    # 1. Burst-interleaved emission order + max-size MTU safety (< 1200 B) + drop u0 recovery
    sched = UdpSendScheduler(enable_fec=True, unit_ordered_opt=True)
    p0 = bytes((i * 17) & 0xFF for i in range(MAX_CHUNK_BYTES))
    p1 = bytes((i * 31 + 7) & 0xFF for i in range(733))
    p2 = bytes((i * 13 + 3) & 0xFF for i in range(900))
    sched.enqueue_data_span(0, 0, p0, tier=TIER_BASE, protect_fec=True)
    sched.enqueue_data_span(1, 0, p1, tier=TIER_BASE, protect_fec=True)
    # Before unit 2 arrives, parity for (0, 1) is deferred for burst interleaving
    emitted_01 = []
    while (item := sched.pop_next(0.01)) is not None:
        emitted_01.append(item.pkt)
    assert [p.kind for p in emitted_01] == [PKT_DATA, PKT_DATA]
    assert all(p.frag_count == 1 and p.fec_k == 2 for p in emitted_01)
    # Unit 2 flushes deferred parity AFTER unit 2's own TIER_BASE packet
    sched.enqueue_data_span(2, 0, p2, tier=TIER_BASE, protect_fec=True)
    sched.enqueue_data_span(2, 900, b"O" * 500, tier=TIER_OPT, protect_fec=True)  # TIER_OPT never gets FEC
    emitted_2 = []
    while (item := sched.pop_next(0.04)) is not None:
        emitted_2.append(item.pkt)
    assert [p.kind for p in emitted_2] == [PKT_DATA, PKT_FEC, PKT_DATA]
    assert emitted_2[0].unit_id == 2 and emitted_2[0].tier == TIER_BASE
    parity_pkt = emitted_2[1]
    assert parity_pkt.kind == PKT_FEC and parity_pkt.frag_count == 1 and parity_pkt.fec_k == 2
    assert len(parity_pkt.pack()) <= 1200  # strictly MTU-safe even at MAX_CHUNK_BYTES (1140 B -> 1192 B)
    assert emitted_2[2].tier == TIER_OPT and emitted_2[2].fec_k == 0

    # Drop unit 0 completely; receiver must recover p0 byte-for-byte via (u1 + parity)
    rx = UdpReceiverReassembler()
    delivered: list[tuple[int, int, bytes]] = []
    for pkt in (emitted_01[1], emitted_2[0], parity_pkt):
        wire = pkt.pack()
        _, _, ready, _ = rx.observe_packet(UdpPacket.unpack(wire), len(wire), 0.05)
        delivered.extend(ready)
    assert (0, 0, p0) in delivered
    assert rx.fec_recovered_packets == 1
    # Recovered seq is removed from missing_seqs (no redundant NACK) yet recorded in confirmed_lost_seqs
    assert emitted_01[0].seq not in rx.missing_seqs
    assert emitted_01[0].seq in rx.confirmed_lost_seqs

    # 2. Drop unit 1 completely (2nd member) + EOS flush when no unit 2 exists
    sched2 = UdpSendScheduler(enable_fec=True, unit_ordered_opt=True)
    sched2.enqueue_data_span(10, 0, p0[:512], tier=TIER_BASE, protect_fec=True)
    sched2.enqueue_data_span(11, 0, p1, tier=TIER_BASE, protect_fec=True)
    sched2.enqueue_eos()
    pkts2 = []
    while (item := sched2.pop_next(0.1)) is not None:
        pkts2.append(item.pkt)
    data10 = next(p for p in pkts2 if p.kind == PKT_DATA and p.unit_id == 10)
    fec1011 = next(p for p in pkts2 if p.kind == PKT_FEC)
    rx2 = UdpReceiverReassembler()
    delivered2: list[tuple[int, int, bytes]] = []
    for pkt in (data10, fec1011):
        wire = pkt.pack()
        _, _, ready, _ = rx2.observe_packet(UdpPacket.unpack(wire), len(wire), 0.12)
        delivered2.extend(ready)
    assert (11, 0, p1) in delivered2
    assert rx2.fec_recovered_packets == 1

    # 3. Early-ACK skip: when both members are already ACKed before parity pops, skip parity (0 wasted bytes)
    sched3 = UdpSendScheduler(enable_fec=True, unit_ordered_opt=True)
    sched3.enqueue_data_span(0, 0, b"X" * 600, tier=TIER_BASE, protect_fec=True)
    sched3.enqueue_data_span(1, 0, b"Y" * 600, tier=TIER_BASE, protect_fec=True)
    s0 = sched3.pop_next(0.01)
    s1 = sched3.pop_next(0.04)
    assert s0 is not None and s1 is not None
    fb = FeedbackPayload(0, s1.seq, s1.seq, 0x3, 1200, 4_000_000, 50, (), ())
    sched3.on_feedback(fb, 0.06, 30.0)
    sched3.enqueue_data_span(2, 0, b"Z" * 600, tier=TIER_BASE, protect_fec=True)
    emitted3 = []
    while (item := sched3.pop_next(0.07)) is not None:
        emitted3.append(item.pkt)
    assert [p.kind for p in emitted3] == [PKT_DATA]  # parity skipped because both u0 and u1 were ACKed!

    # 4. Gap guard: unit_id gap > 2 must not pair stale frame across distant frames
    sched4 = UdpSendScheduler(enable_fec=True, unit_ordered_opt=True)
    sched4.enqueue_data_span(0, 0, b"A" * 500, tier=TIER_BASE, protect_fec=True)
    sched4.enqueue_data_span(5, 0, b"B" * 500, tier=TIER_BASE, protect_fec=True)
    sched4.enqueue_eos()
    pkts4 = []
    while (item := sched4.pop_next(0.2)) is not None:
        pkts4.append(item.pkt)
    assert not any(p.kind == PKT_FEC for p in pkts4)


def test_udp_cc_app_limited_wireless_loss_preserves_capacity_and_shallow_buffer_backs_off() -> None:
    # 1. App-limited 0.6 Mbps video on a 4.0 Mbps link with 5% random wireless loss (zero queueing):
    # CC must NOT ratchet pacing_bps or effective_rate_bps down to the 0.6 Mbps app send rate!
    cc_app = UdpCongestionControl(initial_mbps=4.0, rtt_ms=30.0)
    t = 0.0
    acked = 0
    for step in range(40):
        t += 0.033
        acked += 2_500  # ~75 KB/s = 0.6 Mbps app-limited send rate
        # Between frames, queue empties and inflight is < 0.70 * BDP; even when a new 3 KB frame
        # momentarily lands in queued_bytes right before feedback arrives, the 250 ms window is still app-limited!
        cc_app.observe_queue_state(t - 0.010, queued_bytes=0, inflight_bytes=1_200)
        fb = FeedbackPayload(encode_ts_us(t - 0.030), step + 1, step + 1, 0, acked, 75_000, 50, (), ())
        cc_app.on_feedback(fb, t, inflight_bytes=2_500, queued_bytes=2_500 if step % 2 == 0 else 0)
    assert cc_app.pacing_bps >= 480_000.0  # stays near 4.0 Mbps (500 KB/s)
    assert cc_app.pacing_bps <= 520_000.0  # does NOT blindly inflate above 4.0 Mbps on an empty pipe
    eff = cc_app.effective_rate_bps(2_500, 2, inflight_bytes=2_500, now=t)
    assert eff >= 320_000.0  # >= 2.56 Mbps payload budget (discounted for loss+FEC, not collapsed to 0.6 Mbps!)

    # 2. Saturated shallow-buffer bottleneck (0 ms queueing delay, continuous queue backlog + 5% loss at 1.2 Mbps):
    # CC MUST still back off cleanly to ~1.2 Mbps!
    cc_sat = UdpCongestionControl(initial_mbps=4.0, rtt_ms=30.0)
    t = 0.0
    acked = 0
    for step in range(30):
        t += 0.033
        acked += 5_000  # 150 KB/s = 1.2 Mbps true bottleneck
        cc_sat.observe_queue_state(t - 0.010, queued_bytes=6_000, inflight_bytes=12_000)
        fb = FeedbackPayload(encode_ts_us(t - 0.030), step + 1, step + 1, 0, acked, 150_000, 50, (), ())
        cc_sat.on_feedback(fb, t, inflight_bytes=12_000, queued_bytes=6_000)
    assert cc_sat.delivery_bps <= 180_000.0
    assert cc_sat.pacing_bps <= 200_000.0

    # 3. StreamSender.state() must not collapse est_gp to app-limited FeedbackState.goodput
    # merely because wireless NACK retransmissions happened on an uncongested app-limited pipe.
    from adaptivetokstream.scheduler import AdaptiveScheduler, Policy
    from adaptivetokstream.streaming import StreamSender

    caps = CodecCapabilities(1, 1, 1, (16, 32, 48, 63))
    ident = CodecIdentity("native_ld", "drec", "a" * 40, ("b" * 64,), "native-test")
    hello = Hello(1, ident, caps, 1920, 1080, 30.0, tuple(i * 33_333 for i in range(60)), "live", 150)
    cfg = Config(
        BackendConfig("native_ld", variant="drec"),
        NetworkConfig(bandwidth_mbps=4.0, initial_estimate_mbps=4.0, rtt_ms=30.0, transport="udp", udp_fec=True),
        StreamingConfig(mode="live", policy="qp_only", delay_ms=150),
    ).validate()
    prior = StagePriorEstimator()
    sender = StreamSender(hello, cfg, AdaptiveScheduler(Policy.QP_ONLY, prior, prior, vod=False))
    for _ in range(8):
        sender.goodput.observe(50_000, 1.0)  # 0.4 Mbps app-limited wall-clock goodput
    ti = {
        "rtt_ms": 31.0, "min_rtt_ms": 30.0, "rttvar_ms": 2.0, "idle_rttvar_ms": 2.0,
        "snd_cwnd": 20, "snd_mss": 1140, "unacked": 1, "notsent_bytes": 0,
        "total_retrans": 3, "bytes_retrans": 3420, "bytes_acked": 80_000,
        "delivery_rate_mbps": 3.0, "delivery_rate_app_limited": True,
        "rto_ms": 60.0, "backoff": 0, "loss_ewma": 0.05,
    }
    sender.observe_kernel_telemetry(ti, 1.0)
    st = sender.state(1.05, 1.05)
    assert st.goodput >= 300_000.0  # >= 2.4 Mbps, NOT pulled down to 0.4 Mbps!
    assert st.harmonic_goodput >= 300_000.0


def test_udp_cc_time_bucketed_p10_rtt_invariant_to_packet_rate_and_high_jitter() -> None:
    import random

    # Simulate a high-jitter mobile link (base 65 ms, std 9 ms, with occasional ~43 ms left-tail outliers)
    # observed at 1x feedback rate (Native+) vs 4x feedback rate (ATS progressive).
    rng1 = random.Random(2026)
    rng4 = random.Random(2026)
    cc_1x = UdpCongestionControl(initial_mbps=4.0, rtt_ms=65.0)
    cc_4x = UdpCongestionControl(initial_mbps=4.0, rtt_ms=65.0)
    acked_1x = acked_4x = 0
    for bucket in range(100):  # 5.0 seconds = 100 x 50 ms buckets
        t_base = bucket * 0.050 + 0.005
        rtt1 = max(42.0, min(95.0, rng1.gauss(65.0, 9.0)))
        acked_1x += 3_000
        cc_1x.observe_queue_state(t_base, queued_bytes=0, inflight_bytes=2_000)
        cc_1x.on_feedback(
            FeedbackPayload(encode_ts_us(t_base - rtt1 / 1000.0), bucket + 1, bucket + 1, 0, acked_1x, 60_000, 0, (), ()),
            t_base,
            inflight_bytes=2_000,
            queued_bytes=0,
        )
        for sub in range(4):
            t_sub = t_base + sub * 0.010
            rtt4 = max(42.0, min(95.0, rng4.gauss(65.0, 9.0)))
            acked_4x += 800
            cc_4x.observe_queue_state(t_sub, queued_bytes=0, inflight_bytes=2_000)
            cc_4x.on_feedback(
                FeedbackPayload(
                    encode_ts_us(t_sub - rtt4 / 1000.0), bucket * 4 + sub + 1, bucket * 4 + sub + 1, 0,
                    acked_4x, 64_000, 0, (), (),
                ),
                t_sub,
                inflight_bytes=2_000,
                queued_bytes=0,
            )
    # Neither baseline plunges to the 42 ms outlier, both converge tightly to ~P10 (53 ms),
    # and neither phantom-drains pacing to 320 kbps!
    assert cc_1x.min_rtt_ms >= 50.0
    assert cc_4x.min_rtt_ms >= 50.0
    assert abs(cc_1x.min_rtt_ms - cc_4x.min_rtt_ms) <= 4.0
    assert cc_1x.pacing_bps >= 450_000.0
    assert cc_4x.pacing_bps >= 450_000.0


def test_fec_and_xfec_skip_expired_parity_past_deadline() -> None:
    from adaptivetokstream.udp_transport import PKT_DATA

    # 1. Cross-frame XFEC parity skipped when both member frames are already far past deadline
    sched = UdpSendScheduler(enable_fec=True, unit_ordered_opt=True)
    sched.enqueue_data_span(0, 0, b"A" * 600, tier=TIER_BASE, protect_fec=True)
    sched.enqueue_data_span(1, 0, b"B" * 600, tier=TIER_BASE, protect_fec=True)
    assert sched.pop_next(0.01) is not None
    assert sched.pop_next(0.04) is not None
    sched.enqueue_data_span(2, 0, b"C" * 600, tier=TIER_BASE, protect_fec=True)
    # At now=0.50, units 0 and 1 had deadlines 0.15 and 0.18 -> parity is uselessly expired
    emitted = []
    while (item := sched.pop_next(
        0.50, unit_deadlines={0: 0.15, 1: 0.18, 2: 0.65}, pacing_bps=100_000.0, one_way_s=0.015, decode_s=0.014
    )) is not None:
        emitted.append(item.pkt)
    assert [p.kind for p in emitted] == [PKT_DATA]  # u2 data sent; expired XFEC parity skipped!

    # 2. Intra-unit FEC parity skipped when unit is already far overdue
    sched2 = UdpSendScheduler(enable_fec=True, unit_ordered_opt=True)
    sched2.enqueue_data_span(0, 0, b"D" * 2_400, tier=TIER_BASE, protect_fec=True, fec_block_k=4)
    emitted2 = []
    while (item := sched2.pop_next(
        0.50, unit_deadlines={0: 0.15}, pacing_bps=100_000.0, one_way_s=0.015, decode_s=0.014
    )) is not None:
        emitted2.append(item.pkt)
    assert all(p.kind == PKT_DATA for p in emitted2)  # data sent for DPB continuity, stale parity skipped


def test_dense_qp_registry_and_low_complexity_scale_symmetry() -> None:
    from adaptivetokstream.backends.registry import QP_GRID_LD, BackendConfig, capabilities

    nat_caps = capabilities(BackendConfig("native_ld", variant="drec"))
    pht_caps = capabilities(BackendConfig("pht_ld", variant="drec", layers=8, reference_stage=5))
    assert nat_caps.qp_candidates == QP_GRID_LD == tuple(range(8, 64))
    assert pht_caps.qp_candidates == QP_GRID_LD == tuple(range(8, 64))

    # Synthetic Dense-QP prior matching ~1.5 KB @ QP8 .. ~45 KB @ QP63:
    # A quiet video with complexity_scale=0.14 on a 2 Mbps (~8,333 B/frame) link must pick high QP,
    # NOT stay artificially capped by the old 0.35 complexity_scale clamp!
    rows = [
        {
            "intra": False, "qp": qp, "reference_stage": 5, "stage": 5,
            "wire_bytes_per_frame": 1500.0 * (1.064 ** (qp - 8)),
            "vmaf": 34.0 + 1.15 * (qp - 8),
            "decode_ms": 14.0,
        }
        for qp in QP_GRID_LD
    ]
    prior = StagePriorEstimator(rows=rows, ref_tier_rows=rows)
    qp_low_c = prior.choose_qp(
        intra=False, count=1, budget_bytes=8_333.0, candidates=QP_GRID_LD,
        reference_stage=5, full=False, complexity_scale=0.14,
    )
    qp_unit_c = prior.choose_qp(
        intra=False, count=1, budget_bytes=8_333.0, candidates=QP_GRID_LD,
        reference_stage=5, full=False, complexity_scale=1.0,
    )
    assert qp_low_c == 63  # 45 KB * 0.14 = 6.3 KB <= 8.3 KB
    assert 33 <= qp_unit_c <= 37  # picks exact intermediate QP (~35) rather than 32/48 cliff!

    # Symmetric upward QP slew limit (+6/frame) prevents post-Intra QP8 -> QP45 residual spikes
    # while allowing instant downward drops on congestion.
    from adaptivetokstream.scheduler import AdaptiveScheduler, Policy
    from adaptivetokstream.streaming import StreamSender

    hello = Hello(
        1, CodecIdentity("native_ld", "drec", "a" * 40, ("b" * 64,), "native-dense"),
        nat_caps, 1920, 1080, 30.0, tuple(i * 33_333 for i in range(30)), "live", 150,
    )
    cfg = Config(
        BackendConfig("native_ld", variant="drec"),
        NetworkConfig(bandwidth_mbps=5.0, initial_estimate_mbps=5.0, rtt_ms=30.0, transport="udp"),
        StreamingConfig(mode="live", policy="qp_only", delay_ms=150),
    ).validate()
    dense_rows = [
        {
            "intra": False, "qp": qp, "stage": 1,
            "wire_bytes_per_frame": 1500.0 * (1.064 ** (qp - 8)),
            "vmaf": 34.0 + 1.15 * (qp - 8), "decode_ms": 14.0,
        }
        for qp in QP_GRID_LD
    ] + [
        {
            "intra": True, "qp": qp, "stage": 1,
            "wire_bytes_per_frame": 10_000.0 * (1.045 ** (qp - 8)),
            "vmaf": 46.0 + 0.85 * (qp - 8), "decode_ms": 45.0,
        }
        for qp in QP_GRID_LD
    ]
    dprior = StagePriorEstimator(rows=dense_rows)
    tx = StreamSender(hello, cfg, AdaptiveScheduler(Policy.QP_ONLY, dprior, dprior, vod=False))
    tx._last_encoded_qp = 8  # just encoded a QP 8 Intra frame
    qp_up, _ = tx.choose_encoding_plan(1, 1, intra=False, now=0.05, available=0.05)
    assert qp_up == 14  # slew-capped at 8 + 6, NOT jumping to QP 45!
    tx._last_encoded_qp = 50
    tx.goodput.observe(50_000, 1.0)
    for _ in range(10):
        tx.goodput.observe(50_000, 1.0)  # sudden crash to 0.4 Mbps
    qp_down, _ = tx.choose_encoding_plan(2, 1, intra=False, now=0.10, available=0.10)
    assert qp_down <= 12  # downward drop is completely unconstrained!


def test_playback_lazy_render_fuses_at_max_useful_stage_and_waits_for_kref5_tail() -> None:
    from fractions import Fraction

    from adaptivetokstream.backends.contracts import (
        CodecIdentity,
        ReferenceDependency,
        UnitDescriptor,
    )
    from adaptivetokstream.playback import Playback

    class _DummyDec:
        def decode_fragment(self, *_a, **_kw):  # pragma: no cover
            raise AssertionError("not called")

        def retire(self, _uid: int) -> None:
            pass

        def reset(self) -> None:
            pass

    ident = CodecIdentity("pht_ld", "drec", "0" * 40, ("0" * 64,), "cfg")
    caps = CodecCapabilities(1, 8, 5, (32,), incremental_entropy_decode=True)
    hello = Hello(1, ident, caps, 16, 16, Fraction(30), (0, 33_333, 66_666), "live", 200)
    rx = ProgressiveReceiver(_DummyDec(), ident, caps)
    pb = Playback(hello, rx, lazy_render_lead_s=0.032, max_useful_stage=5)

    intra = UnitDescriptor(0, (0,), (0,), 16, 16, ident, (PrefixPoint(1, 10, 0),), 32, 0, 1, True, None)
    prefixes = tuple(PrefixPoint(s, s * 10, 0) for s in range(1, 9))
    u_k1 = UnitDescriptor(1, (1,), (33_333,), 16, 16, ident, prefixes, 32, 0, 1, False, ReferenceDependency(0, 0))
    u_k5 = UnitDescriptor(2, (2,), (66_666,), 16, 16, ident, prefixes, 32, 0, 5, False, ReferenceDependency(1, 0))
    pb.begin_unit(intra)
    pb.begin_unit(u_k1)
    pb.begin_unit(u_k5)

    # 1) k_ref=1 at target==max_useful_stage==5 with huge slack fuses commit+render (render=True),
    # eliminating redundant ((5, False), (5, True)) double-decodes.
    assert pb._should_render(rx.states[1], 5, now=0.0) is True
    # Stage 1 alone with large slack still commits DPB lazily (render=False).
    assert pb._should_render(rx.states[1], 1, now=0.0) is False

    # 2) k_ref=5 with max_useful_stage=5 has all useful stages mandatory: must wait for S5
    # rather than triggering a premature two-pass decode (S4 render + S5 commit).
    due2 = pb.nominal(2)
    assert pb._should_render(rx.states[2], 4, now=due2 - 0.025) is None
    assert pb._should_render(rx.states[2], 4, now=due2 - 0.010) is None
    # Once mandatory S5 arrives, single-pass commit+render fires immediately.
    assert pb._should_render(rx.states[2], 5, now=due2 - 0.080) is True






