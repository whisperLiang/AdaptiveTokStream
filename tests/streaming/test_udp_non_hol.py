"""Unit and real loopback UDP tests for non-HOL progressive transport, XOR-FEC/UEP, and CC."""

from __future__ import annotations

import socket
import threading
from pathlib import Path

import pytest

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
    PKT_DATA,
    PKT_FEC,
    TIER_BASE,
    TIER_ENH,
    FeedbackPayload,
    UdpCongestionControl,
    UdpPacket,
    UdpReceiverReassembler,
    UdpSendScheduler,
    encode_ts_us,
    encode_xor_parity,
    recover_xor_parity,
)


def test_xor_fec_recovers_any_single_variable_length_chunk() -> None:
    for k in (1, 2, 4, 6):
        chunks = [bytes([(i * 37 + j) % 251 for j in range(1140 if i < k - 1 else 317)]) for i in range(k)]
        parity = encode_xor_parity(chunks)
        for drop in range(k):
            present = [c for i, c in enumerate(chunks) if i != drop]
            assert recover_xor_parity(present, parity) == chunks[drop]


def test_non_hol_stage1_delivers_despite_lost_enhancement_and_uep_recovers_in_zero_rtt() -> None:
    sched = UdpSendScheduler(enable_fec=True)
    reasm = UdpReceiverReassembler()

    # Unit 1: Tier-0 (Stage 1 = 5000 B -> 5 chunks, k=4 -> blocks of 4 and 1) + Tier-1 (Stage 2..5 = 4000 B)
    s1 = bytes(range(256)) * 20
    s1 = s1[:5000]
    s2 = bytes(reversed(range(256))) * 16
    s2 = s2[:4000]
    sched.enqueue_data_span(1, 0, s1, tier=TIER_BASE, protect_fec=True, fec_block_k=4)
    sched.enqueue_data_span(1, 5000, s2, tier=TIER_ENH, protect_fec=False)

    sent: list[UdpPacket] = []
    while (item := sched.pop_next(0.1)) is not None:
        sent.append(item.pkt)

    # Drop: 1 chunk from Stage-1 group 0 (rel=2), 1 chunk from Stage-1 group 1 (rel=0, single-chunk block!),
    # AND 1 chunk from Stage 2..5 enhancement!
    delivered: dict[int, bytes] = {}
    dropped_base_seqs: set[int] = set()
    dropped_enh_seqs: set[int] = set()
    for pkt in sent:
        if pkt.kind == PKT_DATA and pkt.tier == TIER_BASE and pkt.fec_group_id == 0 and pkt.frag_idx == 2:
            dropped_base_seqs.add(pkt.seq)
            continue  # dropped! must recover via XOR parity in 0 RTT
        if pkt.kind == PKT_DATA and pkt.tier == TIER_BASE and pkt.fec_group_id == 1 and pkt.frag_idx == 0:
            dropped_base_seqs.add(pkt.seq)
            continue  # dropped! must recover via single-chunk XOR parity in 0 RTT
        if pkt.kind == PKT_DATA and pkt.tier == TIER_ENH and pkt.frag_idx == 0:
            dropped_enh_seqs.add(pkt.seq)
            continue  # dropped enhancement! must NOT block Stage-1 delivery!
        raw = pkt.pack()
        _, _, ready_data, _ = reasm.observe_packet(UdpPacket.unpack(raw), len(raw), 0.12)
        for uid, off, chunk in ready_data:
            assert uid == 1
            delivered[off] = chunk

    assert reasm.fec_recovered_packets == 2
    # 0-RTT NACK suppression: FEC-recovered base packets are NOT NACKed, while unprotected enh drop IS NACKed
    assert not (dropped_base_seqs & set(reasm.missing_seqs))
    assert dropped_enh_seqs <= set(reasm.missing_seqs)
    assert reasm.loss_permille() > 0
    # Entire Stage-1 prefix [0..5000) MUST be intact despite BOTH Stage-1 drops and the Tier-1 drop!
    rebuilt_s1 = bytearray(5000)
    for off, chunk in delivered.items():
        if off < 5000:
            rebuilt_s1[off : off + len(chunk)] = chunk
    assert bytes(rebuilt_s1) == s1
    # And later Tier-1 chunks beyond the dropped chunk ALSO arrived immediately (non-HOL!)
    assert any(off > 5000 for off in delivered)
    assert any(p.kind == PKT_FEC for p in sent)


def test_abandon_unit_purges_unacked_and_prevents_stale_retransmissions() -> None:
    sched = UdpSendScheduler(enable_fec=False)
    sched.enqueue_data_span(5, 0, b"A" * 3000, tier=TIER_BASE)
    sched.enqueue_data_span(6, 0, b"B" * 3000, tier=TIER_BASE)
    # Send first two packets of unit 5
    p1 = sched.pop_next(0.1)
    p2 = sched.pop_next(0.1)
    assert p1 is not None and p2 is not None and p1.unit_id == 5 and p2.unit_id == 5
    # Abandon unit 5 (as on CATCH_UP_INTRA after outage)
    purged = sched.abandon_unit(5)
    assert purged == len(p1.pkt.payload) + len(p2.pkt.payload)
    # Next popped packet must belong to unit 6, NEVER unit 5
    nxt = sched.pop_next(0.15)
    assert nxt is not None and nxt.unit_id == 6
    # Even a NACK for unit 5's dropped seq must NOT re-enqueue unit 5
    fb = FeedbackPayload(0, 0, p2.seq, 0, 0, 0, 100, (p1.seq,), ())
    sched.on_feedback(fb, 0.2, 35.0)
    remaining = []
    while (item := sched.pop_next(0.25)) is not None:
        remaining.append(item.unit_id)
    assert all(u == 6 for u in remaining)


def test_cum_ack_and_sack_never_falsely_acks_dropped_packet_while_clearing_received() -> None:
    sched = UdpSendScheduler(enable_fec=True)
    reasm = UdpReceiverReassembler()
    # Two separate multi-chunk TIER_BASE spans on the SAME unit must never collide on fec_group_id!
    sched.enqueue_data_span(7, 0, b"A" * 2400, tier=TIER_BASE, protect_fec=True, fec_block_k=4)
    sched.enqueue_data_span(7, 2400, b"B" * 2000, tier=TIER_BASE, protect_fec=True, fec_block_k=4)
    pkts = []
    while (item := sched.pop_next(0.10)) is not None:
        pkts.append(item)
    data_pkts = [p for p in pkts if p.pkt.kind == PKT_DATA]
    assert len(data_pkts) == 5
    # Drop seq=1, deliver seq=2 (and no parity) immediately at t=0.12
    raw2 = data_pkts[1].pkt.pack()
    reasm.observe_packet(UdpPacket.unpack(raw2), len(raw2), 0.12)
    # Immediate feedback at t=0.12 (before reorder guard expires -> missing_seqs=[]!)
    fb_early = reasm.build_feedback(0.12, [])
    assert fb_early.cum_ack_seq == 0 and fb_early.highest_seq == data_pkts[1].seq and fb_early.missing_seqs == ()
    # Backward 64-bit SACK anchored at highest_seq=2: bit 0 (seq=2) is 1, bit 1 (seq=1) is 0!
    assert (fb_early.sack_mask & 1) != 0 and (fb_early.sack_mask & (1 << 1)) == 0
    sched.on_feedback(fb_early, 0.13, 35.0)
    # seq=1 MUST remain in sched.unacked while SACKed seq=2 IS immediately cleared!
    assert data_pkts[0].seq in sched.unacked
    assert data_pkts[1].seq not in sched.unacked
    # After 20ms reorder guard expires, NACK includes seq=1 and loss_permille() > 0!
    fb_mature = reasm.build_feedback(0.145, [])
    assert data_pkts[0].seq in fb_mature.missing_seqs and fb_mature.loss_permille > 0


def test_priority_preemption_assigns_monotonic_wire_seqs_with_zero_phantom_gaps() -> None:
    sched = UdpSendScheduler(enable_fec=False)
    reasm = UdpReceiverReassembler()
    sched.enqueue_data_span(0, 0, b"X" * 5000, tier=TIER_BASE)
    p1 = sched.pop_next(0.10)
    assert p1 is not None and p1.seq == 1
    # UNIT(1) arrives with higher PRIO_CTRL while DATA of unit 0 is still queued!
    sched.enqueue_unit_control(1, b"UNIT1_BODY")
    sent = [p1.pkt]
    while (item := sched.pop_next(0.11)) is not None:
        sent.append(item.pkt)
    # Wire seqs MUST be strictly 1, 2, 3, ... with ZERO phantom gaps at receiver!
    assert [p.seq for p in sent] == list(range(1, len(sent) + 1))
    assert sent[1].unit_id == 1  # UNIT(1) preempted cleanly at wire_seq=2!
    for p in sent:
        raw = p.pack()
        reasm.observe_packet(UdpPacket.unpack(raw), len(raw), 0.12)
    assert not reasm.missing_seqs and reasm.loss_permille() == 0 and reasm.cum_ack_seq == len(sent)


def test_udp_cc_backs_off_on_queueing_without_collapsing_on_random_wireless_loss() -> None:
    cc = UdpCongestionControl(initial_mbps=4.0, rtt_ms=35.0)
    # 1. Under 8% random channel loss with EMPTY queue (rtt == min_rtt == 35 ms): must NOT collapse rate!
    t = 0.1
    acked = 0
    for _ in range(10):
        t += 0.04
        acked += 18_000
        fb = FeedbackPayload(encode_ts_us(t - 0.035), 100, 100, 0, acked, 450_000, 80, (), ())
        cc.on_feedback(fb, t, inflight_bytes=20_000)
    assert cc.pacing_bps >= 400_000.0
    assert cc.loss_ewma > 0.05

    # 2. Under real bandwidth cliff queueing (rtt jumps to 120 ms, rx_rate drops to 125 KB/s = 1 Mbps):
    # delay-based CC MUST quickly decrease pacing_bps toward ~1 Mbps!
    for _ in range(12):
        t += 0.05
        acked += 6_250
        fb = FeedbackPayload(encode_ts_us(t - 0.120), 200, 200, 0, acked, 125_000, 0, (), ())
        cc.on_feedback(fb, t, inflight_bytes=25_000)
    assert cc.pacing_bps <= 180_000.0


@pytest.mark.parametrize("fec", [False, True])
def test_udp_loopback_live_end_to_end_with_fake_codec(
    prepared, fake_backend, tmp_path: Path, fec: bool
) -> None:
    out = tmp_path / f"fec_{int(fec)}"
    backend = fake_backend(1)
    cfg = Config(
        BackendConfig(backend.identity.backend, variant=backend.identity.variant, layers=backend.capabilities.layers),
        NetworkConfig(
            bandwidth_mbps=5.0,
            initial_estimate_mbps=3.0,
            rtt_ms=10.0,
            pacing="kernel",
            transport="udp",
            udp_fec=fec,
        ),
        StreamingConfig(mode="live", policy="deadline_mpc", delay_ms=200),
        seed=7,
    )
    hello = Hello(
        1, backend.identity, backend.capabilities, prepared.width, prepared.height,
        prepared.fps, prepared.pts_us[:6], "live", 200,
    )
    small_video = type(prepared)(
        prepared.path, prepared.frames[:6], prepared.pts_us[:6], prepared.fps, prepared.metadata
    )
    rx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx_sock.bind(("127.0.0.1", 0))
    port = rx_sock.getsockname()[1]
    tx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    tx_sock.connect(("127.0.0.1", port))

    rx_result: dict = {}
    rx_err: list[Exception] = []

    def _run_rx() -> None:
        try:
            body, hbytes, peer = wait_udp_hello(rx_sock, 10.0)
            h = read_hello(body)
            rx = ProgressiveReceiver(backend.create_decoder(), backend.identity, backend.capabilities)
            rx_result.update(
                UdpReceiverRuntime(cfg, rx_sock, peer, rx, out / "receiver", h, 10.0, 1.0).run(hbytes)
            )
        except (OSError, RuntimeError, ValueError, TimeoutError) as exc:  # pragma: no cover
            rx_err.append(exc)

    th = threading.Thread(target=_run_rx, daemon=True)
    th.start()
    try:
        prior = StagePriorEstimator()
        sched = AdaptiveScheduler(Policy.MPC, prior, prior, vod=False)
        tx = StreamSender(hello, cfg, sched)
        tx_rep = UdpSenderRuntime(
            cfg, tx_sock, tx, video=small_video, encoder=backend.create_encoder(),
            timeout=10.0, output=out / "sender",
        ).run()
        th.join(timeout=10.0)
        assert not th.is_alive() and not rx_err, rx_err
        assert tx_rep["transport"] == "udp" and rx_result["transport"] == "udp"
        assert rx_result["frame_drops"] == 0
        assert len(rx_result["playback"]) == 6
        assert tx_rep["udp_wire_bytes_sent"] > 0 and rx_result["udp_wire_bytes_received"] > 0
        assert MAX_CHUNK_BYTES == 1140
    finally:
        tx_sock.close()
        rx_sock.close()


def test_udp_loopback_recovers_cleanly_under_15pct_loss_proxy(prepared, fake_backend, tmp_path: Path) -> None:
    """Real OS UDP sockets through a deterministic 15% fwd / 10% rev packet-dropping proxy."""
    import random
    import select as _select

    out = tmp_path / "lossy_udp"
    backend = fake_backend(1)
    cfg = Config(
        BackendConfig(backend.identity.backend, variant=backend.identity.variant, layers=backend.capabilities.layers),
        NetworkConfig(
            bandwidth_mbps=5.0,
            initial_estimate_mbps=3.0,
            rtt_ms=15.0,
            pacing="kernel",
            transport="udp",
            udp_fec=True,
        ),
        StreamingConfig(mode="live", policy="deadline_mpc", delay_ms=300),
        seed=19,
    )
    hello = Hello(
        1, backend.identity, backend.capabilities, prepared.width, prepared.height,
        prepared.fps, prepared.pts_us[:8], "live", 300,
    )
    small_video = type(prepared)(
        prepared.path, prepared.frames[:8], prepared.pts_us[:8], prepared.fps, prepared.metadata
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
    drops = {"fwd": 0, "rev": 0}

    def _proxy() -> None:
        rng = random.Random(2026)
        tx_addr: tuple[str, int] | None = None
        while not stop_proxy.is_set():
            ready, _, _ = _select.select([proxy_tx, proxy_rx], [], [], 0.01)
            for s in ready:
                data, addr = s.recvfrom(4096)
                if s is proxy_tx:
                    tx_addr = addr
                    if rng.random() < 0.15:
                        drops["fwd"] += 1
                        continue
                    proxy_rx.sendto(data, rx_addr)
                elif tx_addr is not None:
                    if rng.random() < 0.10:
                        drops["rev"] += 1
                        continue
                    proxy_tx.sendto(data, tx_addr)

    rx_result: dict = {}
    rx_err: list[Exception] = []

    def _run_rx() -> None:
        try:
            body, hbytes, peer = wait_udp_hello(rx_sock, 15.0)
            h = read_hello(body)
            rx = ProgressiveReceiver(backend.create_decoder(), backend.identity, backend.capabilities)
            rx_result.update(
                UdpReceiverRuntime(cfg, rx_sock, peer, rx, out / "receiver", h, 15.0, 1.0).run(hbytes)
            )
        except (OSError, RuntimeError, ValueError, TimeoutError) as exc:  # pragma: no cover
            rx_err.append(exc)

    p_th = threading.Thread(target=_proxy, daemon=True)
    r_th = threading.Thread(target=_run_rx, daemon=True)
    p_th.start()
    r_th.start()
    try:
        prior = StagePriorEstimator()
        sched = AdaptiveScheduler(Policy.MPC, prior, prior, vod=False)
        tx = StreamSender(hello, cfg, sched)
        tx_rep = UdpSenderRuntime(
            cfg, tx_sock, tx, video=small_video, encoder=backend.create_encoder(),
            timeout=15.0, output=out / "sender",
        ).run()
        r_th.join(timeout=15.0)
        assert not r_th.is_alive() and not rx_err, rx_err
        assert len(rx_result["playback"]) == 8
        assert rx_result["frame_drops"] == 0
        assert drops["fwd"] > 0
        assert tx_rep["udp_retrans_packets"] + rx_result["udp_fec_recovered_packets"] > 0
    finally:
        stop_proxy.set()
        p_th.join(timeout=2.0)
        for s in (tx_sock, rx_sock, proxy_tx, proxy_rx):
            s.close()
