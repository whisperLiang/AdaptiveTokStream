"""Non-HOL-blocking UDP datagram framing, XOR-FEC/UEP, receiver reassembly, and paced CC.

Designed for real Linux kernel UDP sockets across tc/netem namespaces:
- MTU-safe (<= 1200 B payload) datagrams with zero IP fragmentation.
- Independent per-unit, per-tier delivery: a lost enhancement fragment never blocks
  Stage-1 base prefix delivery or subsequent units.
- Fair adaptive XOR-FEC: protects Stage-1 base blocks (UEP) for progressive streams
  and whole-frame blocks for atomic streams under the exact same causal loss gate.
- Causal delay-and-loss-aware paced congestion control bridging directly into
  StreamSender.observe_kernel_telemetry().
"""

from __future__ import annotations

import heapq
import math
from bisect import bisect_right
from collections import deque
from dataclasses import dataclass, field
from struct import Struct

UDP_MAGIC = b"SU"
UDP_HDR = Struct(">2sBBIIHHBBII")
UDP_HDR_SIZE = UDP_HDR.size  # 26 bytes
MAX_CHUNK_BYTES = 1140  # 26 + 1140 = 1166 B UDP payload (< 1200 B safe MTU)

PKT_HELLO = 1
PKT_UNIT = 2
PKT_DATA = 3
PKT_FEC = 4
PKT_EOS = 5
PKT_FEEDBACK = 6
PKT_HELLO_ACK = 7

TIER_BASE = 0  # Control, I-frame, Stage-1 base prefix, or atomic frame
TIER_ENH = 1  # Stage 2..k_ref reference completion
TIER_OPT = 2  # Optional post-reference enhancement

_FB_HDR = Struct(">IIIQQIHHH")  # echo_ts_us, cum_ack_seq, highest_seq, sack_mask, rx_acked_bytes, rx_rate_bps, loss_permille, n_nacks, n_frames
_U32 = Struct(">I")
_U16 = Struct(">H")
_XFEC_MEMBER = Struct(">III")  # (unit_id, payload_offset, first_wire_seq) per cross-frame FEC member
_TS_MOD = 1 << 32


def encode_ts_us(now_s: float) -> int:
    return round(now_s * 1_000_000.0) & 0xFFFFFFFF


def decode_rtt_ms(now_s: float, echo_ts_us: int) -> float | None:
    if echo_ts_us == 0:
        return None
    now_us = encode_ts_us(now_s)
    diff = (now_us - echo_ts_us) & 0xFFFFFFFF
    if diff > 10_000_000:  # > 10 s wrap/stale guard
        return None
    return diff / 1000.0


@dataclass(frozen=True, slots=True)
class UdpPacket:
    kind: int
    tier: int
    seq: int
    unit_id: int
    frag_idx: int
    frag_count: int
    fec_group_id: int
    fec_k: int
    payload_offset: int
    ts_us: int
    payload: bytes

    def pack(self) -> bytes:
        return (
            UDP_HDR.pack(
                UDP_MAGIC,
                self.kind,
                self.tier,
                self.seq & 0xFFFFFFFF,
                self.unit_id & 0xFFFFFFFF,
                self.frag_idx,
                self.frag_count,
                self.fec_group_id,
                self.fec_k,
                self.payload_offset & 0xFFFFFFFF,
                self.ts_us & 0xFFFFFFFF,
            )
            + self.payload
        )

    @classmethod
    def unpack(cls, raw: bytes) -> UdpPacket:
        if len(raw) < UDP_HDR_SIZE:
            raise ValueError("truncated UDP packet")
        magic, kind, tier, seq, unit_id, frag_idx, frag_count, fec_gid, fec_k, offset, ts_us = (
            UDP_HDR.unpack_from(raw)
        )
        if magic != UDP_MAGIC:
            raise ValueError("invalid UDP magic")
        return cls(
            kind=kind,
            tier=tier,
            seq=seq,
            unit_id=unit_id,
            frag_idx=frag_idx,
            frag_count=frag_count,
            fec_group_id=fec_gid,
            fec_k=fec_k,
            payload_offset=offset,
            ts_us=ts_us,
            payload=raw[UDP_HDR_SIZE:],
        )


def encode_xor_parity(chunks: list[bytes]) -> bytes:
    """Compute a single XOR parity payload recovering any 1 missing variable-length chunk."""
    if not chunks:
        raise ValueError("empty FEC group")
    max_len = max(len(c) for c in chunks)
    len_xor = 0
    buf = bytearray(max_len)
    for c in chunks:
        len_xor ^= len(c)
        for i, b in enumerate(c):
            buf[i] ^= b
    return _U16.pack(len_xor) + bytes(buf)


def recover_xor_parity(present: list[bytes], parity: bytes) -> bytes:
    """Recover the single missing chunk given (K-1) chunks and the XOR parity payload."""
    if len(parity) < 2:
        raise ValueError("truncated XOR parity payload")
    len_xor = _U16.unpack_from(parity)[0]
    buf = bytearray(parity[2:])
    for c in present:
        len_xor ^= len(c)
        for i, b in enumerate(c):
            buf[i] ^= b
    if not 0 <= len_xor <= len(buf):
        raise ValueError(f"corrupt XOR recovery length: {len_xor} vs {len(buf)}")
    return bytes(buf[:len_xor])


@dataclass(frozen=True, slots=True)
class FeedbackPayload:
    echo_ts_us: int
    cum_ack_seq: int
    highest_seq: int
    sack_mask: int
    rx_acked_bytes: int
    rx_rate_bps: int
    loss_permille: int
    missing_seqs: tuple[int, ...]
    reverse_frames: tuple[bytes, ...]

    def pack(self) -> bytes:
        nacks = self.missing_seqs[:40]
        out = bytearray(
            _FB_HDR.pack(
                self.echo_ts_us & 0xFFFFFFFF,
                self.cum_ack_seq & 0xFFFFFFFF,
                self.highest_seq & 0xFFFFFFFF,
                self.sack_mask & 0xFFFFFFFFFFFFFFFF,
                self.rx_acked_bytes,
                min(0xFFFFFFFF, max(0, self.rx_rate_bps)),
                min(1000, max(0, self.loss_permille)),
                len(nacks),
                len(self.reverse_frames),
            )
        )
        for s in nacks:
            out.extend(_U32.pack(s & 0xFFFFFFFF))
        for frame in self.reverse_frames:
            out.extend(_U16.pack(len(frame)))
            out.extend(frame)
        return bytes(out)

    @classmethod
    def unpack(cls, raw: bytes) -> FeedbackPayload:
        if len(raw) < _FB_HDR.size:
            raise ValueError("truncated UDP feedback")
        echo_ts, cum_ack, high_seq, sack_mask, acked_b, rate_bps, loss_pm, n_nacks, n_frames = (
            _FB_HDR.unpack_from(raw)
        )
        cursor = _FB_HDR.size
        nacks = []
        for _ in range(n_nacks):
            nacks.append(_U32.unpack_from(raw, cursor)[0])
            cursor += 4
        frames = []
        for _ in range(n_frames):
            flen = _U16.unpack_from(raw, cursor)[0]
            cursor += 2
            frames.append(raw[cursor : cursor + flen])
            cursor += flen
        return cls(
            echo_ts_us=echo_ts,
            cum_ack_seq=cum_ack,
            highest_seq=high_seq,
            sack_mask=sack_mask,
            rx_acked_bytes=acked_b,
            rx_rate_bps=rate_bps,
            loss_permille=loss_pm,
            missing_seqs=tuple(nacks),
            reverse_frames=tuple(frames),
        )


@dataclass(slots=True)
class _FecBlockState:
    fec_k: int
    base_frag_idx: int
    base_offset: int
    data_chunks: dict[int, tuple[int, bytes]] = field(default_factory=dict)  # rel_idx -> (offset, bytes)
    parity: bytes | None = None
    data_seqs: tuple[int, ...] = ()
    recovered: bool = False


@dataclass(slots=True)
class _XFecBlockState:
    fec_k: int
    max_unit_id: int
    data_chunks: dict[int, tuple[int, int, bytes]] = field(default_factory=dict)  # rel_idx -> (unit_id, offset, bytes)
    parity: bytes | None = None
    members: tuple[tuple[int, int, int], ...] = ()  # rel_idx -> (unit_id, offset, wire_seq)
    recovered: bool = False


class UdpReceiverReassembler:
    """Non-HOL receiver reassembly with 0-RTT XOR-FEC recovery and NACK tracking."""

    def __init__(self) -> None:
        self.hello_frags: dict[int, bytes] = {}
        self.hello_count: int | None = None
        self.hello_body: bytes | None = None
        self.eos_received = False

        # Control descriptors wait in a map so out-of-order UNITs announce cleanly
        # while DATA fragments are never HOL-blocked behind missing packets.
        self.pending_units: dict[int, bytes] = {}
        self.announced_units: set[int] = set()
        self.highest_announced_unit: int = -1
        self.buffered_data: dict[int, list[tuple[int, bytes]]] = {}

        # FEC recovery per (unit_id, tier, fec_group_id) for intra-unit blocks,
        # and per (tier, fec_group_id) for cross-frame 1-packet TIER_BASE blocks.
        self.fec_blocks: dict[tuple[int, int, int], _FecBlockState] = {}
        self.xfec_blocks: dict[tuple[int, int], _XFecBlockState] = {}
        self.fec_recovered_packets = 0
        self.fec_parity_received = 0

        # Sequence / loss / rate telemetry
        self.cum_ack_seq = 0
        self.highest_seq = 0
        self.received_seqs: set[int] = set()
        self.missing_seqs: dict[int, float] = {}  # seq -> first_missing_time
        self.confirmed_lost_seqs: set[int] = set()
        self.rx_data_bytes = 0
        self.rx_wire_bytes = 0
        self.last_echo_ts_us = 0
        self.last_echo_rx_time = 0.0
        self._rate_window: deque[tuple[float, int]] = deque()
        self._seq_window: deque[tuple[float, int]] = deque(maxlen=120)
        self._nack_dirty = False
        self._last_nack_sent = -1.0
        self._jitter_s = 0.0
        self._last_pkt_rx_t: float | None = None
        self._last_pkt_tx_us: int | None = None

    def _reord_wait(self) -> float:
        return max(0.020, min(0.060, 0.015 + self._jitter_s))

    def _advance_cum_ack(self) -> None:
        while (self.cum_ack_seq + 1) in self.received_seqs:
            self.cum_ack_seq += 1
            self.missing_seqs.pop(self.cum_ack_seq, None)

    def observe_packet(
        self, pkt: UdpPacket, wire_len: int, now: float
    ) -> tuple[bytes | None, list[tuple[int, bytes]], list[tuple[int, int, bytes]], bool]:
        """Process one UDP packet.

        Returns (hello_ready, ready_units, ready_data_chunks, eos_now).
        """
        self.rx_wire_bytes += wire_len
        if pkt.ts_us:
            self.last_echo_ts_us = pkt.ts_us
            self.last_echo_rx_time = now
            if self._last_pkt_rx_t is not None and self._last_pkt_tx_us is not None:
                tx_delta_us = (pkt.ts_us - self._last_pkt_tx_us) & 0xFFFFFFFF
                if tx_delta_us < 1_000_000:
                    rx_delta = now - self._last_pkt_rx_t
                    transit_diff = abs(rx_delta - tx_delta_us / 1_000_000.0)
                    self._jitter_s = max(0.0, min(0.045, self._jitter_s + (transit_diff - self._jitter_s) / 16.0))
            self._last_pkt_rx_t = now
            self._last_pkt_tx_us = pkt.ts_us

        reord_wait = self._reord_wait()
        if pkt.seq > 0:
            if pkt.seq > self.highest_seq:
                for gap in range(self.highest_seq + 1, pkt.seq):
                    if gap not in self.received_seqs and gap not in self.missing_seqs:
                        self.missing_seqs[gap] = now
                        self._nack_dirty = True
                        self._seq_window.append((now, gap))
                self.highest_seq = pkt.seq
                self.received_seqs.add(pkt.seq)
                self._seq_window.append((now, pkt.seq))
            elif pkt.seq not in self.received_seqs:
                self.received_seqs.add(pkt.seq)
                first_miss = self.missing_seqs.pop(pkt.seq, None)
                # Only count as genuine channel loss if delayed past jitter-scaled reorder window
                if first_miss is not None and now - first_miss >= reord_wait:
                    self.confirmed_lost_seqs.add(pkt.seq)
            self._advance_cum_ack()
            # Mark any gap still missing after reord_wait as genuinely lost (for causal FEC activation)
            for s, t in list(self.missing_seqs.items()):
                if now - t >= reord_wait:
                    self.confirmed_lost_seqs.add(s)
            # Prune expired missing wire_seqs (> 64 behind or > 0.08s old: retransmissions get fresh wire_seqs!)
            cutoff = self.highest_seq - 64
            pruned = False
            for old in [s for s, t in self.missing_seqs.items() if s < cutoff or now - t > 0.12]:
                del self.missing_seqs[old]
                pruned = True
            if pruned:
                self._advance_cum_ack()
            if len(self.confirmed_lost_seqs) > 512:
                self.confirmed_lost_seqs = {s for s in self.confirmed_lost_seqs if s >= cutoff}

        while self._seq_window and now - self._seq_window[0][0] > 0.50:
            self._seq_window.popleft()
        self._rate_window.append((now, wire_len))
        while self._rate_window and now - self._rate_window[0][0] > 0.25:
            self._rate_window.popleft()

        hello_ready: bytes | None = None
        ready_units: list[tuple[int, bytes]] = []
        ready_data: list[tuple[int, int, bytes]] = []
        eos_now = False

        if pkt.kind == PKT_HELLO:
            if self.hello_body is None:
                self.hello_count = pkt.frag_count
                self.hello_frags[pkt.frag_idx] = pkt.payload
                if len(self.hello_frags) == self.hello_count:
                    self.hello_body = b"".join(self.hello_frags[i] for i in range(self.hello_count))
                    hello_ready = self.hello_body
        elif pkt.kind == PKT_UNIT:
            if pkt.unit_id not in self.announced_units and pkt.unit_id not in self.pending_units:
                self.pending_units[pkt.unit_id] = pkt.payload
                ready_units.append((pkt.unit_id, pkt.payload))
        elif pkt.kind == PKT_DATA:
            self.rx_data_bytes += len(pkt.payload)
            ready_data.append((pkt.unit_id, pkt.payload_offset, pkt.payload))
            if pkt.fec_k > 0:
                if pkt.frag_count == 1 and pkt.fec_k >= 2:
                    recovered = self._record_xfec_data(pkt)
                else:
                    recovered = self._record_fec_data(pkt)
                if recovered is not None:
                    ready_data.append(recovered)
        elif pkt.kind == PKT_FEC:
            self.fec_parity_received += 1
            if pkt.fec_k > 0:
                if pkt.frag_count == 1 and pkt.fec_k >= 2:
                    recovered = self._record_xfec_parity(pkt)
                else:
                    recovered = self._record_fec_parity(pkt)
                if recovered is not None:
                    ready_data.append(recovered)
        elif pkt.kind == PKT_EOS and not self.eos_received:
            self.eos_received = True
            eos_now = True

        return hello_ready, ready_units, ready_data, eos_now

    def _record_fec_data(self, pkt: UdpPacket) -> tuple[int, int, bytes] | None:
        key = (pkt.unit_id, pkt.tier, pkt.fec_group_id)
        rel = pkt.frag_idx
        base_offset = pkt.payload_offset - rel * MAX_CHUNK_BYTES
        block = self.fec_blocks.get(key)
        if block is None:
            block = _FecBlockState(pkt.fec_k, 0, base_offset)
            self.fec_blocks[key] = block
        if 0 <= rel < block.fec_k and rel not in block.data_chunks:
            block.data_chunks[rel] = (pkt.payload_offset, pkt.payload)
        return self._try_recover(key, block)

    def _record_fec_parity(self, pkt: UdpPacket) -> tuple[int, int, bytes] | None:
        hdr_len = 4 * pkt.fec_k
        if pkt.fec_k <= 0 or len(pkt.payload) < hdr_len + 2:
            return None
        data_seqs = tuple(_U32.unpack_from(pkt.payload, 4 * i)[0] for i in range(pkt.fec_k))
        parity_body = pkt.payload[hdr_len:]
        key = (pkt.unit_id, pkt.tier, pkt.fec_group_id)
        block = self.fec_blocks.get(key)
        if block is None:
            block = _FecBlockState(pkt.fec_k, 0, pkt.payload_offset)
            self.fec_blocks[key] = block
        else:
            block.base_offset = pkt.payload_offset
        block.parity = parity_body
        block.data_seqs = data_seqs
        return self._try_recover(key, block)

    def _try_recover(
        self, key: tuple[int, int, int], block: _FecBlockState
    ) -> tuple[int, int, bytes] | None:
        if block.recovered or block.parity is None or len(block.data_chunks) != block.fec_k - 1:
            return None
        missing_rel = next(i for i in range(block.fec_k) if i not in block.data_chunks)
        present = [chunk for _, chunk in block.data_chunks.values()]
        recovered_bytes = recover_xor_parity(present, block.parity)
        # Reconstruct exact byte offset: every non-last chunk in a group is MAX_CHUNK_BYTES.
        offset = block.base_offset + missing_rel * MAX_CHUNK_BYTES
        block.data_chunks[missing_rel] = (offset, recovered_bytes)
        block.recovered = True
        self.fec_recovered_packets += 1
        self.rx_data_bytes += len(recovered_bytes)
        # Suppress redundant NACK/retransmission for the already-recovered data packet in 0 RTT,
        # while recording the true underlying packet loss so causal FEC stays informed!
        if missing_rel < len(block.data_seqs) and block.data_seqs[missing_rel] > 0:
            rec_seq = block.data_seqs[missing_rel]
            self.missing_seqs.pop(rec_seq, None)
            self.received_seqs.add(rec_seq)
            self.confirmed_lost_seqs.add(rec_seq)
            self._advance_cum_ack()
        return (key[0], offset, recovered_bytes)

    def _record_xfec_data(self, pkt: UdpPacket) -> tuple[int, int, bytes] | None:
        key = (pkt.tier, pkt.fec_group_id)
        rel = pkt.frag_idx
        block = self.xfec_blocks.get(key)
        if block is None or block.fec_k != pkt.fec_k or pkt.unit_id > block.max_unit_id + 16:
            block = _XFecBlockState(pkt.fec_k, pkt.unit_id)
            self.xfec_blocks[key] = block
        elif pkt.unit_id > block.max_unit_id:
            block.max_unit_id = pkt.unit_id
        if 0 <= rel < block.fec_k and rel not in block.data_chunks:
            block.data_chunks[rel] = (pkt.unit_id, pkt.payload_offset, pkt.payload)
        return self._try_recover_xfec(block)

    def _record_xfec_parity(self, pkt: UdpPacket) -> tuple[int, int, bytes] | None:
        hdr_len = _XFEC_MEMBER.size * pkt.fec_k
        if pkt.fec_k < 2 or len(pkt.payload) < hdr_len + 2:
            return None
        members = tuple(
            _XFEC_MEMBER.unpack_from(pkt.payload, _XFEC_MEMBER.size * i) for i in range(pkt.fec_k)
        )
        parity_body = pkt.payload[hdr_len:]
        max_uid = max((m[0] for m in members), default=pkt.unit_id)
        key = (pkt.tier, pkt.fec_group_id)
        block = self.xfec_blocks.get(key)
        if block is None or block.fec_k != pkt.fec_k or max_uid > block.max_unit_id + 16:
            block = _XFecBlockState(pkt.fec_k, max_uid)
            self.xfec_blocks[key] = block
        elif max_uid > block.max_unit_id:
            block.max_unit_id = max_uid
        block.parity = parity_body
        block.members = members
        return self._try_recover_xfec(block)

    def _try_recover_xfec(self, block: _XFecBlockState) -> tuple[int, int, bytes] | None:
        if (
            block.recovered
            or block.parity is None
            or len(block.data_chunks) != block.fec_k - 1
            or len(block.members) != block.fec_k
        ):
            return None
        missing_rel = next(i for i in range(block.fec_k) if i not in block.data_chunks)
        for rel_idx, (uid, off, _) in block.data_chunks.items():
            m_uid, m_off, _ = block.members[rel_idx]
            if uid != m_uid or off != m_off:
                return None
        present = [chunk for _, _, chunk in block.data_chunks.values()]
        recovered_bytes = recover_xor_parity(present, block.parity)
        rec_uid, rec_off, rec_seq = block.members[missing_rel]
        block.data_chunks[missing_rel] = (rec_uid, rec_off, recovered_bytes)
        block.recovered = True
        self.fec_recovered_packets += 1
        self.rx_data_bytes += len(recovered_bytes)
        if rec_seq > 0:
            self.missing_seqs.pop(rec_seq, None)
            self.received_seqs.add(rec_seq)
            self.confirmed_lost_seqs.add(rec_seq)
            self._advance_cum_ack()
        return (rec_uid, rec_off, recovered_bytes)

    def prune_unit(self, retired_through: int) -> None:
        for uid in [u for u in self.pending_units if u <= retired_through]:
            del self.pending_units[uid]
        for uid in [u for u in self.buffered_data if u <= retired_through]:
            del self.buffered_data[uid]
        for key in [k for k in self.fec_blocks if k[0] <= retired_through]:
            del self.fec_blocks[key]
        for key in [k for k, blk in self.xfec_blocks.items() if blk.max_unit_id <= retired_through]:
            del self.xfec_blocks[key]

    def rx_rate_bps(self, now: float) -> int:
        if len(self._rate_window) < 2:
            return 0
        span = max(0.02, now - self._rate_window[0][0])
        total = sum(b for _, b in self._rate_window)
        return round(total / span)

    def loss_permille(self, now: float | None = None) -> int:
        if now is not None:
            while self._seq_window and now - self._seq_window[0][0] > 0.50:
                self._seq_window.popleft()
        if not self._seq_window:
            return 0
        recent = {s for _, s in self._seq_window}
        lost = sum(1 for s in recent if s in self.confirmed_lost_seqs)
        return round(1000.0 * lost / len(recent))

    def _nack_eligible(self, seq: int, first_miss: float, now: float) -> bool:
        age = now - first_miss
        reord_wait = self._reord_wait()
        # Jitter-immune threshold: wait >= reord_wait OR (>= 3 packets ahead AND >= 6ms + jitter)
        return age >= max(0.016, reord_wait * 0.85) or (
            self.highest_seq - seq >= 3 and age >= 0.006 + 0.5 * self._jitter_s
        )

    def should_send_nack(self, now: float) -> bool:
        if not self.missing_seqs:
            return False
        if not any(self._nack_eligible(s, t, now) for s, t in self.missing_seqs.items()):
            return False
        if self._nack_dirty and now - self._last_nack_sent >= 0.008:
            return True
        return now - self._last_nack_sent >= 0.022

    def build_feedback(self, now: float, reverse_frames: list[bytes]) -> FeedbackPayload:
        # Advance confirmed losses for gaps still missing >= reord_wait
        reord_wait = self._reord_wait()
        for s, t in self.missing_seqs.items():
            if now - t >= reord_wait:
                self.confirmed_lost_seqs.add(s)
        nacks = tuple(sorted(s for s, t in self.missing_seqs.items() if self._nack_eligible(s, t, now))[:40])
        self._nack_dirty = any(not self._nack_eligible(s, t, now) for s, t in self.missing_seqs.items())
        if nacks:
            self._last_nack_sent = now
        # Echo timestamp AT MOST ONCE and subtract receiver hold time (RFC 9002 ack_delay)
        # so periodic feedbacks during idle/outage periods NEVER corrupt sender RTT!
        echo_ts = 0
        if self.last_echo_ts_us:
            hold_s = max(0.0, now - self.last_echo_rx_time)
            if hold_s < 0.25:
                echo_ts = (self.last_echo_ts_us + round(hold_s * 1_000_000.0)) & 0xFFFFFFFF
            self.last_echo_ts_us = 0
        # Build QUIC-style 64-bit SACK bitmap anchored backward from highest_seq:
        # bit i == 1 iff (highest_seq - i) was received or 0-RTT FEC recovered!
        # Never stalls when a dropped wire_seq is retransmitted under a fresh monotonic wire_seq.
        sack_mask = 0
        for bit in range(64):
            seq = self.highest_seq - bit
            if seq <= 0:
                break
            if seq in self.received_seqs:
                sack_mask |= 1 << bit
        return FeedbackPayload(
            echo_ts_us=echo_ts,
            cum_ack_seq=self.cum_ack_seq,
            highest_seq=self.highest_seq,
            sack_mask=sack_mask,
            rx_acked_bytes=self.rx_wire_bytes,
            rx_rate_bps=self.rx_rate_bps(now),
            loss_permille=self.loss_permille(now),
            missing_seqs=nacks,
            reverse_frames=tuple(reverse_frames),
        )


@dataclass(slots=True)
class _QueuedUdp:
    priority: int
    unit_id: int
    seq: int
    pkt: UdpPacket
    wire_bytes: bytes
    send_count: int = 0
    last_sent: float = -1.0
    acked: bool = False
    is_retrans: bool = False
    cancelled: bool = False
    first_seq: int = 0
    xfec_members: tuple[_QueuedUdp, ...] = ()


class UdpCongestionControl:
    """Causal delay-and-loss-aware paced congestion controller for real kernel UDP."""

    MIN_RATE_BPS = 40_000.0  # 320 kbps floor
    MAX_RATE_BPS = 4_000_000.0  # 32 Mbps ceiling

    def __init__(
        self,
        initial_mbps: float,
        rtt_ms: float,
        *,
        loss_backoff_thresh: float = 0.025,
        suffix_probe: bool = False,
    ) -> None:
        self.pacing_bps = max(self.MIN_RATE_BPS, min(self.MAX_RATE_BPS, min(initial_mbps, 6.0) * 125_000.0))
        self._initial_bps = self.pacing_bps
        self.suffix_probe = bool(suffix_probe)
        self._probe_window_start = -1e9
        self._probe_active_until = -1e9
        self.srtt_ms = max(5.0, float(rtt_ms))
        self.min_rtt_ms = self.srtt_ms
        self.rttvar_ms = 2.0
        self._idle_rttvar_ms = 2.0
        self._rtt_bucket_id = -1
        self._rtt_buckets: deque[tuple[int, float]] = deque()
        self.delivery_bps = self.pacing_bps
        self._delivery_measured = False
        self._delivery_hist: deque[tuple[float, float]] = deque()
        self.max_delivery_bps = self.pacing_bps
        self.loss_ewma = 0.0
        self.loss_backoff_thresh = float(loss_backoff_thresh)
        self.bytes_acked = 0
        self.retrans_packets = 0
        self.retrans_bytes = 0
        self._next_send_at = 0.0
        self._last_decrease_at = -1.0
        self._last_increase_at = -1.0
        self._last_fb_at = -1.0
        self._last_fb_acked = 0
        self._min_rtt_updated_at = 0.0
        self._last_app_limited_at = -1e9

    def _record_rtt_bucket(self, rtt_ms: float, now: float) -> None:
        """Sample at most one RTT per fixed 50 ms time bucket and take rolling 6 s P10.

        Taking exactly one observation per 50 ms bucket yields an identical marginal
        distribution and sample count regardless of codec packet/feedback frequency.
        """
        bid = int(now / 0.050)
        if bid != self._rtt_bucket_id:
            self._rtt_bucket_id = bid
            self._rtt_buckets.append((bid, rtt_ms))
            while self._rtt_buckets and bid - self._rtt_buckets[0][0] > 120:
                self._rtt_buckets.popleft()
        samples = sorted(v for _, v in self._rtt_buckets)
        if len(samples) >= 5:
            p10_idx = max(0, int(0.10 * (len(samples) - 1)))
            self.min_rtt_ms = samples[p10_idx]
        elif samples:
            self.min_rtt_ms = min(self.min_rtt_ms, samples[0])
        self._min_rtt_updated_at = now

    def _jitter_guard_ms(self) -> float:
        """Adaptive jitter margin: absorbs true link jitter without masking sudden queue cliffs."""
        return min(self.rttvar_ms, max(8.0, 1.8 * self._idle_rttvar_ms))

    def observe_queue_state(self, now: float, *, queued_bytes: int, inflight_bytes: int) -> None:
        """Record app-limited windows whenever the sender runs out of data on an uncongested pipe."""
        q_ms = max(0.0, self.srtt_ms - (self.min_rtt_ms + 1.8 * self._jitter_guard_ms()))
        bdp = self.pacing_bps * max(self.min_rtt_ms, 15.0) / 1000.0
        if queued_bytes == 0 and q_ms <= 8.0 and inflight_bytes < max(4 * MAX_CHUNK_BYTES, 0.70 * bdp):
            self._last_app_limited_at = now

    def _is_window_saturated(self, now: float, *, queued_bytes: int, inflight_bytes: int) -> bool:
        """True iff the recent delivery-rate window was continuously network-limited rather than app-limited."""
        bdp = self.pacing_bps * max(self.min_rtt_ms, 15.0) / 1000.0
        sat_thresh = max(4 * MAX_CHUNK_BYTES, 0.65 * bdp)
        loaded_now = queued_bytes >= 2 * MAX_CHUNK_BYTES or inflight_bytes >= sat_thresh
        if not loaded_now:
            return False
        if self._last_app_limited_at > -1e8:
            rtt_s = max(0.025, self.srtt_ms / 1000.0)
            # Receiver rx_rate_bps averages over up to 0.25 s; require continuous saturation
            # across the window so a 3 KB frame-arrival transient cannot pollute delivery_bps.
            sat_window_s = max(0.18, 2.5 * rtt_s)
            return (now - self._last_app_limited_at) >= sat_window_s
        return True

    def _record_delivery(self, rate_bps: float, now: float) -> None:
        if rate_bps <= 0.0:
            return
        self._delivery_measured = True
        self._delivery_hist.append((now, rate_bps))
        while self._delivery_hist and now - self._delivery_hist[0][0] > 2.0:
            self._delivery_hist.popleft()
        self.max_delivery_bps = max(r for _, r in self._delivery_hist)

    def on_feedback(
        self, fb: FeedbackPayload, now: float, *, inflight_bytes: int, queued_bytes: int = 0
    ) -> None:
        rtt = decode_rtt_ms(now, fb.echo_ts_us)
        if rtt is not None and 0.5 < rtt < 1500.0:
            diff = abs(rtt - self.srtt_ms)
            self.rttvar_ms = 0.75 * self.rttvar_ms + 0.25 * diff
            self.srtt_ms = 0.875 * self.srtt_ms + 0.125 * rtt
            self._record_rtt_bucket(rtt, now)

        window_saturated = self._is_window_saturated(
            now, queued_bytes=queued_bytes, inflight_bytes=inflight_bytes
        )
        jitter_guard = self._jitter_guard_ms()
        q_ms = max(0.0, self.srtt_ms - (self.min_rtt_ms + 1.8 * jitter_guard))
        pipe_congested = q_ms > 10.0 and (queued_bytes > 0 or inflight_bytes >= 2 * MAX_CHUNK_BYTES)
        if not window_saturated and not pipe_congested and queued_bytes == 0 and inflight_bytes < 4 * MAX_CHUNK_BYTES:
            self._idle_rttvar_ms = min(18.0, 0.80 * self._idle_rttvar_ms + 0.20 * self.rttvar_ms)

        loss_now = fb.loss_permille / 1000.0
        # App-limited samples are right-censored lower bounds on capacity: only allow downward
        # delivery_bps updates when the pipe is genuinely saturated or actively building bottleneck queue.
        allow_down = window_saturated or pipe_congested

        if fb.rx_acked_bytes > self.bytes_acked:
            if self._last_fb_at >= 0 and now - self._last_fb_at >= 0.020:
                delta_acked = fb.rx_acked_bytes - self._last_fb_acked
                inst = delta_acked / (now - self._last_fb_at)
                if inst > 0:
                    probe_recent = (
                        self.suffix_probe
                        and now <= self._probe_active_until + max(0.08, 2.5 * max(0.020, self.srtt_ms / 1000.0))
                    )
                    if (
                        probe_recent
                        and q_ms < 3.0
                        and loss_now < 0.005
                        and delta_acked >= 4 * MAX_CHUNK_BYTES
                        and inst >= 0.72 * self.pacing_bps
                    ):
                        # Useful suffix-probe burst arrived cleanly without queueing: update delivery estimate.
                        self.delivery_bps = max(self.delivery_bps, 0.50 * self.delivery_bps + 0.50 * inst)
                        self._record_delivery(inst, now)
                    elif allow_down or inst > self.delivery_bps:
                        alpha = 0.40 if inst < self.delivery_bps else 0.25
                        self.delivery_bps = (1.0 - alpha) * self.delivery_bps + alpha * inst
                        self._record_delivery(self.delivery_bps, now)
                    elif not self._delivery_measured and inst >= 0.72 * self.pacing_bps:
                        self._record_delivery(inst, now)
            self._last_fb_at = now
            self._last_fb_acked = fb.rx_acked_bytes
            self.bytes_acked = fb.rx_acked_bytes
        if fb.rx_rate_bps > 0:
            r = float(fb.rx_rate_bps)
            if allow_down or r > self.delivery_bps:
                if r < self.delivery_bps:
                    self.delivery_bps = 0.6 * self.delivery_bps + 0.4 * r
                else:
                    self.delivery_bps = 0.8 * self.delivery_bps + 0.2 * r
                self._record_delivery(self.delivery_bps, now)
            elif not self._delivery_measured and r >= 0.72 * self.pacing_bps:
                self._record_delivery(self.delivery_bps, now)

        self.loss_ewma = 0.70 * self.loss_ewma + 0.30 * loss_now

        rtt_s = max(0.025, self.srtt_ms / 1000.0)
        if (
            q_ms > 16.0
            and (window_saturated or queued_bytes > 0 or inflight_bytes >= 2 * MAX_CHUNK_BYTES)
            and now - self._last_decrease_at >= rtt_s
        ):
            # Delay-based queue drain (pipe_congested already permits delivery_bps tracking on real cliffs)
            target = min(self.pacing_bps * 0.84, max(self.MIN_RATE_BPS, 0.94 * self.delivery_bps))
            self.pacing_bps = max(self.MIN_RATE_BPS, target)
            self._last_decrease_at = now
        elif (
            window_saturated
            and loss_now > self.loss_backoff_thresh
            and self.bytes_acked > 20_000
            and self.pacing_bps > 1.22 * max(self.delivery_bps, self.MIN_RATE_BPS)
            and now - self._last_decrease_at >= rtt_s
        ):
            # Saturated-pipe loss backoff (handles shallow-buffer/AQM bottlenecks without single-step collapse)
            if loss_now >= 0.20:
                target = min(self.pacing_bps * 0.85, 1.10 * self.delivery_bps)
            else:
                target = min(self.pacing_bps * 0.85, max(self.pacing_bps * 0.72, 1.05 * self.delivery_bps))
            self.pacing_bps = max(self.MIN_RATE_BPS, target)
            self._last_decrease_at = now
        elif (
            loss_now > 0.04
            and q_ms > 10.0
            and (window_saturated or inflight_bytes >= 3 * MAX_CHUNK_BYTES)
            and now - self._last_decrease_at >= rtt_s
        ):
            # Congestive queue-tail drop backoff (preserves capacity on non-congestive wireless loss)
            if window_saturated:
                target = min(self.pacing_bps * 0.85, max(self.MIN_RATE_BPS, 0.94 * self.delivery_bps))
            else:
                target = self.pacing_bps * 0.85
            self.pacing_bps = max(self.MIN_RATE_BPS, target)
            self._last_decrease_at = now
        elif (
            q_ms < 6.0
            and self.loss_ewma < 0.01
            and now - self._last_increase_at >= rtt_s
            and self._delivery_measured
            and self.delivery_bps >= 0.72 * self.pacing_bps
            and (
                inflight_bytes >= 0.40 * self.max_inflight_bytes()
                or (
                    self.delivery_bps >= 0.82 * self.pacing_bps
                    and (queued_bytes > 0 or inflight_bytes >= 2 * MAX_CHUNK_BYTES)
                )
                or (
                    self.suffix_probe
                    and q_ms < 3.0
                    and loss_now < 0.005
                    and self.delivery_bps >= 0.80 * self.pacing_bps
                    and now <= self._probe_active_until + max(0.08, 2.5 * rtt_s)
                )
            )
        ):
            # Fast clean-link upward probe bounded within BBR 1.25x measured max delivery
            probe_cap = min(self.MAX_RATE_BPS, max(self._initial_bps, 1.25 * self.max_delivery_bps))
            self.pacing_bps = min(probe_cap, self.pacing_bps * 1.18 + 18_000.0)
            self._last_increase_at = now
        elif (
            q_ms < 8.0
            and now - self._last_increase_at >= rtt_s
            and (self.loss_ewma < 0.02 or self.pacing_bps < 1.15 * self.delivery_bps)
            and self._delivery_measured
            and self.delivery_bps >= 0.72 * self.pacing_bps
            and (
                inflight_bytes >= 0.40 * self.max_inflight_bytes()
                or (
                    self.delivery_bps >= 0.82 * self.pacing_bps
                    and (queued_bytes > 0 or inflight_bytes >= 2 * MAX_CHUNK_BYTES)
                )
            )
        ):
            # Probe upward cleanly when queue is shallow and pipe is utilized
            probe_cap = min(self.MAX_RATE_BPS, max(self._initial_bps, 1.25 * self.max_delivery_bps))
            cap = probe_cap if self.loss_ewma < 0.02 else max(self.pacing_bps, 1.15 * self.delivery_bps)
            self.pacing_bps = min(cap, self.pacing_bps * 1.12 + 12_000.0)
            self._last_increase_at = now
        elif (
            q_ms < 6.0
            and (inflight_bytes >= MAX_CHUNK_BYTES or (self.bytes_acked > 0 and self.loss_ewma < 0.015))
            and self.pacing_bps < min(750_000.0, max(self._initial_bps, self.max_delivery_bps))
            and now - self._last_decrease_at >= 0.45
            and now - self._last_increase_at >= max(0.20, 4.0 * rtt_s)
        ):
            # Gentle post-cliff recovery probe with post-decrease cooldown so encoder climbs back
            # once capacity returns without repeatedly crashing into a sustained low-rate bottleneck.
            rec_cap = min(750_000.0, max(self._initial_bps, self.max_delivery_bps))
            if self._last_decrease_at >= 0 and now - self._last_decrease_at < 3.0:
                rec_cap = min(rec_cap, max(self.pacing_bps, 1.35 * self.delivery_bps + 25_000.0))
            self.pacing_bps = min(rec_cap, self.pacing_bps * 1.08 + 8_000.0)
            self._last_increase_at = now

    def probe_credit_bytes(self, now: float, *, queued_bytes: int, inflight_bytes: int) -> int:
        """Periodic app-limited probe credit fulfilled by useful, cancelable progressive suffixes."""
        if not self.suffix_probe or self.pacing_bps >= self.MAX_RATE_BPS:
            return 0
        jitter_guard = self._jitter_guard_ms()
        q_ms = max(0.0, self.srtt_ms - (self.min_rtt_ms + 1.8 * jitter_guard))
        if (
            queued_bytes > 0
            or q_ms >= 3.0
            or self.rttvar_ms >= 10.0
            or self.loss_ewma >= 0.005
            or (self._last_decrease_at >= 0.0 and now - self._last_decrease_at < 0.45)
        ):
            self._probe_active_until = -1e9
            return 0
        # Only emit probe suffixes when delivery_bps is actually under-measured relative to pacing_bps.
        if self._delivery_measured and self.delivery_bps >= 0.78 * self.pacing_bps:
            return 0
        if self._is_window_saturated(now, queued_bytes=queued_bytes, inflight_bytes=inflight_bytes):
            return 0
        if now > self._probe_active_until and now - self._probe_window_start >= 0.25:
            self._probe_window_start = now
            self._probe_active_until = now + 0.070
        if now <= self._probe_active_until:
            return int(min(18_000, max(4_000, 0.55 * self.pacing_bps / 30.0)))
        return 0

    def max_inflight_bytes(self) -> float:
        if self.bytes_acked == 0:
            # Allow paced initial BDP burst so frame-0 I-frame does not stall 5-6 RTTs
            bdp0 = self.pacing_bps * max(self.srtt_ms, 20.0) / 1000.0
            return max(24.0 * MAX_CHUNK_BYTES, 1.50 * bdp0)
        bdp = self.pacing_bps * max(self.srtt_ms, 20.0) / 1000.0
        return max(8.0 * MAX_CHUNK_BYTES, 1.50 * bdp)

    def can_send(
        self, now: float, inflight_bytes: int, *, bypass_cc: bool = False, bypass_cwnd: bool = False
    ) -> bool:
        if bypass_cc:
            return True
        if now < self._next_send_at:
            return False
        if bypass_cwnd:
            return True
        return inflight_bytes <= self.max_inflight_bytes()

    def on_sent(self, wire_bytes: int, now: float, *, is_retrans: bool = False) -> None:
        if is_retrans:
            self.retrans_packets += 1
            self.retrans_bytes += wire_bytes
        # Smooth token-bucket pacing (capped burst allowance of 2 ms)
        start = max(now - 0.002, self._next_send_at)
        self._next_send_at = start + wire_bytes / max(self.MIN_RATE_BPS, self.pacing_bps)

    def effective_rate_bps(
        self,
        queued_bytes: int,
        inflight_packets: int,
        *,
        inflight_bytes: int | None = None,
        now: float | None = None,
    ) -> float:
        """Return effective payload rate: never clamps to app-limited rate on idle or non-congestive lossy links."""
        jitter_guard = self._jitter_guard_ms()
        q_ms = max(0.0, self.srtt_ms - (self.min_rtt_ms + 2.0 * jitter_guard))
        inf_b = inflight_packets * MAX_CHUNK_BYTES if inflight_bytes is None else int(inflight_bytes)
        if now is not None:
            window_saturated = self._is_window_saturated(now, queued_bytes=queued_bytes, inflight_bytes=inf_b)
            app_limited = not window_saturated and q_ms <= 8.0
        else:
            app_limited = queued_bytes == 0 and inf_b < 3 * MAX_CHUNK_BYTES
        pipe_congested = q_ms > 8.0 and (inf_b >= 2 * MAX_CHUNK_BYTES or queued_bytes > 0)
        if pipe_congested and self.bytes_acked > 8_000:
            return min(self.pacing_bps, max(self.delivery_bps * 1.05, self.MIN_RATE_BPS))
        if not app_limited and self.bytes_acked > 20_000 and self.loss_ewma >= 0.02:
            return min(self.pacing_bps, max(self.delivery_bps * 1.05, self.MIN_RATE_BPS))
        if app_limited and self.loss_ewma >= 0.015 and q_ms <= 8.0:
            # Non-congestive wireless loss on an app-limited pipe: discount capacity by loss & FEC overhead only.
            fec_oh = 0.25 if self.loss_ewma >= 0.025 else 0.0
            eff_factor = max(0.55, (1.0 - min(0.35, self.loss_ewma)) / (1.0 + fec_oh))
            return max(self.MIN_RATE_BPS, self.pacing_bps * eff_factor)
        return self.pacing_bps

    def telemetry_dict(
        self,
        queued_bytes: int,
        inflight_packets: int,
        *,
        inflight_bytes: int | None = None,
        now: float | None = None,
    ) -> dict[str, int | float | bool]:
        """Bridge into StreamSender.observe_kernel_telemetry()."""
        cwnd_pkts = max(2, round(self.max_inflight_bytes() / MAX_CHUNK_BYTES))
        rto_ms = max(60.0, self.srtt_ms + 4.0 * max(5.0, self.rttvar_ms))
        jitter_guard = self._jitter_guard_ms()
        q_ms = max(0.0, self.srtt_ms - (self.min_rtt_ms + 2.0 * jitter_guard))
        inf_b = inflight_packets * MAX_CHUNK_BYTES if inflight_bytes is None else int(inflight_bytes)
        reported_bps = self.effective_rate_bps(
            queued_bytes, inflight_packets, inflight_bytes=inf_b, now=now
        )
        if now is not None:
            app_limited = not self._is_window_saturated(now, queued_bytes=queued_bytes, inflight_bytes=inf_b)
        else:
            app_limited = inf_b < 2 * MAX_CHUNK_BYTES and q_ms < 10.0
        return {
            "rtt_ms": self.srtt_ms,
            "min_rtt_ms": self.min_rtt_ms,
            "rttvar_ms": self.rttvar_ms,
            "idle_rttvar_ms": self._idle_rttvar_ms,
            "snd_cwnd": cwnd_pkts,
            "snd_mss": MAX_CHUNK_BYTES,
            "unacked": inflight_packets,
            "inflight_bytes": inf_b,
            "notsent_bytes": queued_bytes,
            "total_retrans": self.retrans_packets,
            "bytes_retrans": self.retrans_bytes,
            "bytes_acked": self.bytes_acked,
            "delivery_rate_mbps": reported_bps / 125_000.0,
            "delivery_rate_app_limited": app_limited and q_ms < 10.0,
            "rto_ms": rto_ms,
            "backoff": 0,
            "loss_ewma": self.loss_ewma,
        }


class UdpSendScheduler:
    """Priority-ordered non-HOL UDP packetizer with selective NACK/PTO, XOR-FEC, and cancelable TIER_OPT."""

    # Lower number = higher priority
    PRIO_CTRL = 0
    PRIO_RETX = 1
    PRIO_BASE = 2
    PRIO_ENH = 3
    PRIO_OPT = 4

    def __init__(self, *, enable_fec: bool = False, unit_ordered_opt: bool = False) -> None:
        self.enable_fec = enable_fec
        self.unit_ordered_opt = unit_ordered_opt
        self._seq = 0
        self._order = 0
        self._heap: list[tuple[int, int, int, int, int, _QueuedUdp]] = []
        self.unacked: dict[int, _QueuedUdp] = {}
        self.abandoned_units: set[int] = set()
        self.retired_through = -1
        self._next_fec_gid: dict[tuple[int, int], int] = {}
        self._fec_sent_seqs: dict[tuple[int, int, int], dict[int, int]] = {}
        self._next_xfec_gid = 0
        self._xfec_pending: tuple[int, int, _QueuedUdp] | None = None  # (gid, unit_id, item0)
        self._xfec_deferred: list[tuple[int, _QueuedUdp]] = []  # (release_after_unit_id, parity_item)
        self.fec_packets_sent = 0
        self.fec_bytes_sent = 0
        self.wire_bytes_sent = 0
        self.data_bytes_queued = 0
        self.cancelled_opt_bytes = 0
        self.cancelled_opt_packets = 0
        self.cancelled_opt_units: set[int] = set()
        self._cancelled_opt_map: dict[int, int] = {}

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _push(self, item: _QueuedUdp) -> None:
        self._order += 1
        # Control & retransmissions (band 0) preempt data.
        # For single-session codecs (unit_ordered_opt=True), TIER_OPT stays in band 1 behind
        # the same unit's mandatory tiers so healthy links finish unit u before unit u+1 starts.
        # For multi-session codecs (unit_ordered_opt=False), TIER_OPT drops to band 2.
        if item.priority <= self.PRIO_RETX:
            band = 0
            heapq.heappush(self._heap, (band, item.priority, item.unit_id, item.seq, self._order, item))
        elif item.priority <= self.PRIO_ENH or self.unit_ordered_opt:
            band = 1
            heapq.heappush(self._heap, (band, item.unit_id, item.priority, item.seq, self._order, item))
        else:
            band = 2
            heapq.heappush(self._heap, (band, item.unit_id, item.priority, item.seq, self._order, item))

    def enqueue_unit_control(self, unit_id: int, unit_body: bytes, *, duplicate: bool = False) -> int:
        # Wire sequence numbers are assigned at transmission time in pop_next() (QUIC RFC 9000)
        # so priority preemption NEVER creates phantom sequence gaps!
        pkt = UdpPacket(PKT_UNIT, TIER_BASE, 0, unit_id, 0, 1, 0, 0, 0, 0, unit_body)
        self._push(_QueuedUdp(self.PRIO_CTRL, unit_id, 0, pkt, b""))
        if duplicate:
            # Tiny 41-byte control protection under active loss (symmetric for all codecs)
            pkt2 = UdpPacket(PKT_UNIT, TIER_BASE, 0, unit_id, 0, 1, 0, 0, 0, 0, unit_body)
            self._push(_QueuedUdp(self.PRIO_CTRL, unit_id, 0, pkt2, b""))
        return self._order

    def enqueue_data_span(
        self,
        unit_id: int,
        base_offset: int,
        payload: bytes,
        *,
        tier: int,
        protect_fec: bool = False,
        fec_block_k: int = 4,
    ) -> list[int]:
        """Packetize one tier span into MTU-safe chunks with optional XOR-FEC parity blocks."""
        if not payload:
            return []
        chunks: list[tuple[int, bytes]] = []
        for off in range(0, len(payload), MAX_CHUNK_BYTES):
            chunks.append((base_offset + off, payload[off : off + MAX_CHUNK_BYTES]))
        n = len(chunks)
        if tier == TIER_BASE:
            prio = self.PRIO_BASE
        elif tier == TIER_ENH:
            prio = self.PRIO_ENH
        else:
            prio = self.PRIO_OPT
        orders: list[int] = []
        # Never attach FEC to unreliable TIER_OPT.
        # Multi-chunk mandatory spans (n >= 2) get intra-unit XOR-FEC; single-chunk TIER_BASE
        # spans (n == 1) get burst-interleaved cross-frame XOR-FEC (K=2) symmetrically across codecs.
        use_fec = self.enable_fec and protect_fec and tier != TIER_OPT and n >= 2
        use_xfec = self.enable_fec and protect_fec and tier == TIER_BASE and n == 1
        k_size = max(2, min(fec_block_k, n)) if use_fec else 0

        if use_fec:
            gid_key = (unit_id, tier)
            base_gid = self._next_fec_gid.get(gid_key, 0)
            n_blocks = math.ceil(n / k_size)
            self._next_fec_gid[gid_key] = (base_gid + n_blocks) & 0xFF
            for b_idx in range(n_blocks):
                gid = (base_gid + b_idx) & 0xFF
                start_idx = b_idx * k_size
                group_chunks = chunks[start_idx : start_idx + k_size]
                group_k = len(group_chunks)
                for rel_idx, (abs_off, chunk) in enumerate(group_chunks):
                    pkt = UdpPacket(PKT_DATA, tier, 0, unit_id, rel_idx, n, gid, group_k, abs_off, 0, chunk)
                    self._push(_QueuedUdp(prio, unit_id, 0, pkt, b""))
                    orders.append(self._order)
                    self.data_bytes_queued += len(chunk)
                parity = encode_xor_parity([c for _, c in group_chunks])
                # Unnumbered (seq=0); exact wire seqs of its group_k data packets are prepended in pop_next()!
                ppkt = UdpPacket(
                    PKT_FEC, tier, 0, unit_id, 0, n, gid, group_k, group_chunks[0][0], 0, parity
                )
                self._push(_QueuedUdp(prio, unit_id, 0, ppkt, b""))
        elif use_xfec:
            abs_off, chunk = chunks[0]
            pend = self._xfec_pending
            if pend is not None:
                _, p_uid, _ = pend
                if (
                    unit_id - p_uid > 2
                    or p_uid <= self.retired_through
                    or p_uid in self.abandoned_units
                ):
                    pend = None
                    self._xfec_pending = None
            if pend is None:
                gid = self._next_xfec_gid
                self._next_xfec_gid = (gid + 1) & 0xFF
                pkt = UdpPacket(PKT_DATA, tier, 0, unit_id, 0, 1, gid, 2, abs_off, 0, chunk)
                item0 = _QueuedUdp(prio, unit_id, 0, pkt, b"")
                self._push(item0)
                orders.append(self._order)
                self.data_bytes_queued += len(chunk)
                self._xfec_pending = (gid, unit_id, item0)
            else:
                gid, _, item0 = pend
                self._xfec_pending = None
                pkt = UdpPacket(PKT_DATA, tier, 0, unit_id, 1, 1, gid, 2, abs_off, 0, chunk)
                item1 = _QueuedUdp(prio, unit_id, 0, pkt, b"")
                self._push(item1)
                orders.append(self._order)
                self.data_bytes_queued += len(chunk)
                parity = encode_xor_parity([item0.pkt.payload, chunk])
                ppkt = UdpPacket(PKT_FEC, tier, 0, unit_id, 0, 1, gid, 2, 0, 0, parity)
                pitem = _QueuedUdp(self.PRIO_ENH, unit_id, 0, ppkt, b"", xfec_members=(item0, item1))
                # Defer parity until next unit's base data so UNIT+DATA interleave against GE burst loss
                self._xfec_deferred.append((unit_id + 1, pitem))
        else:
            for idx, (abs_off, chunk) in enumerate(chunks):
                pkt = UdpPacket(PKT_DATA, tier, 0, unit_id, idx, n, 0, 0, abs_off, 0, chunk)
                self._push(_QueuedUdp(prio, unit_id, 0, pkt, b""))
                orders.append(self._order)
                self.data_bytes_queued += len(chunk)
        self._flush_deferred_xfec(up_to_unit=unit_id)
        return orders

    def _flush_deferred_xfec(self, *, up_to_unit: int | None) -> None:
        if not self._xfec_deferred:
            return
        remaining: list[tuple[int, _QueuedUdp]] = []
        for release_uid, pitem in self._xfec_deferred:
            if up_to_unit is None or release_uid <= up_to_unit:
                if up_to_unit is not None and up_to_unit > pitem.unit_id:
                    pitem.unit_id = up_to_unit
                self._push(pitem)
            else:
                remaining.append((release_uid, pitem))
        self._xfec_deferred = remaining

    def flush_xfec(self) -> None:
        """Flush any deferred cross-frame XOR-FEC parity packets into the transmit heap."""
        self._flush_deferred_xfec(up_to_unit=None)

    def enqueue_eos(self) -> int:
        self.flush_xfec()
        pkt = UdpPacket(PKT_EOS, TIER_BASE, 0, 0xFFFFFFFF, 0, 1, 0, 0, 0, 0, b"")
        self._push(_QueuedUdp(self.PRIO_CTRL, 0xFFFFFFFF, 0, pkt, b""))
        return self._order

    def abandon_unit(self, unit_id: int) -> int:
        """Immediately purge unsent and unacked packets of an expired/abandoned unit."""
        self.abandoned_units.add(unit_id)
        purged = 0
        for s in [k for k, v in self.unacked.items() if v.unit_id == unit_id and v.pkt.kind in (PKT_DATA, PKT_FEC)]:
            purged += len(self.unacked[s].pkt.payload)
            del self.unacked[s]
        return purged

    def retire_through(self, retired_through: int) -> None:
        if retired_through <= self.retired_through:
            return
        self.retired_through = retired_through
        for s in [k for k, v in self.unacked.items() if v.unit_id <= retired_through and v.pkt.kind != PKT_EOS]:
            del self.unacked[s]
        for key in [k for k in self._fec_sent_seqs if k[0] <= retired_through]:
            del self._fec_sent_seqs[key]

    def on_feedback(self, fb: FeedbackPayload, now: float, srtt_ms: float) -> None:
        # Remove contiguously ACKed packets (<= cum_ack_seq) AND individually SACKed packets
        # in the 64-packet backward window [highest_seq - 63 .. highest_seq] (QUIC RFC 9000 style)!
        # Never falsely deletes a dropped packet (its bit is 0 in sack_mask).
        for s in list(self.unacked):
            if s <= fb.cum_ack_seq:
                self.unacked[s].acked = True
                del self.unacked[s]
            else:
                bit = fb.highest_seq - s
                if 0 <= bit < 64 and ((fb.sack_mask >> bit) & 1):
                    self.unacked[s].acked = True
                    del self.unacked[s]
        # Clean out any older transmit-seq aliases of items that were already ACKed on a retransmission,
        # and expire ghost unreliable TIER_OPT entries once 4+ newer packets have arrived (no longer in flight).
        for s in [
            k for k, v in self.unacked.items()
            if v.acked or (v.pkt.tier == TIER_OPT and fb.highest_seq - k >= 4)
        ]:
            del self.unacked[s]
        # Selective NACK fast retransmission (only for latest wire_seq of live non-TIER_OPT packets)
        retx_guard = max(0.015, 0.75 * srtt_ms / 1000.0)
        for s in fb.missing_seqs:
            item = self.unacked.get(s)
            if item is None or item.acked or item.cancelled or item.pkt.kind == PKT_FEC or item.seq != s:
                continue
            if item.pkt.tier == TIER_OPT:
                del self.unacked[s]
                continue
            if item.unit_id in self.abandoned_units or item.unit_id <= self.retired_through:
                del self.unacked[s]
                continue
            if now - item.last_sent >= retx_guard:
                item.priority = self.PRIO_CTRL if item.pkt.kind in (PKT_UNIT, PKT_EOS) else self.PRIO_RETX
                item.is_retrans = True
                item.last_sent = now
                self._push(item)

    def schedule_timeouts(self, now: float, srtt_ms: float, rttvar_ms: float) -> None:
        """RFC-9002-style tail-loss probe (PTO) avoiding false bursts during transient queue cliffs."""
        pto = min(0.350, max(0.110, (2.0 * srtt_ms + 4.0 * min(40.0, max(10.0, rttvar_ms)) + 30.0) / 1000.0))
        probed = 0
        seen_items: set[int] = set()
        for s, item in list(self.unacked.items()):
            if item.acked or item.cancelled:
                del self.unacked[s]
                continue
            if item.pkt.tier == TIER_OPT:
                if now - item.last_sent >= pto:
                    del self.unacked[s]
                continue
            if item.unit_id in self.abandoned_units or item.unit_id <= self.retired_through:
                del self.unacked[s]
                continue
            if id(item) in seen_items or item.seq != s:
                continue
            seen_items.add(id(item))
            if now - item.last_sent >= pto and item.send_count < (1000 if item.pkt.kind == PKT_EOS else 12):
                item.priority = self.PRIO_CTRL if item.pkt.kind in (PKT_UNIT, PKT_EOS) else self.PRIO_RETX
                item.is_retrans = True
                item.last_sent = now
                self._push(item)
                probed += 1
                if probed >= 4:
                    break

    def cancel_unit_optional(self, unit_id: int, min_offset: int = 0) -> int:
        """Cancel queued TIER_OPT packets for unit_id at or above min_offset."""
        cancelled = 0
        count = 0
        for _, _, _, _, _, item in self._heap:
            if (
                not item.acked
                and not item.cancelled
                and item.unit_id == unit_id
                and item.pkt.tier == TIER_OPT
                and item.pkt.payload_offset >= min_offset
            ):
                item.cancelled = True
                cancelled += len(item.pkt.payload)
                count += 1
        for s in [
            k for k, v in self.unacked.items()
            if v.unit_id == unit_id and v.pkt.tier == TIER_OPT and v.pkt.payload_offset >= min_offset
        ]:
            del self.unacked[s]
        if cancelled > 0:
            self.cancelled_opt_units.add(unit_id)
            prev = self._cancelled_opt_map.get(unit_id)
            self._cancelled_opt_map[unit_id] = min_offset if prev is None else min(prev, min_offset)
            self.cancelled_opt_bytes += cancelled
            self.cancelled_opt_packets += count
        return cancelled

    def prune_expired_optional(
        self,
        unit_deadlines: dict[int, float],
        now: float,
        pacing_bps: float,
        one_way_s: float,
        decode_s: float,
        *,
        stage_bounds: dict[int, tuple[int, ...]] | None = None,
        cancel_when_next_queued: bool = False,
        self_slack_margin_s: float = 0.0,
    ) -> list[tuple[int, int, int]]:
        """Causally cancel queued TIER_OPT packets whose finish time would violate unit deadlines."""
        rate = max(1e4, pacing_bps)
        cancelled_units_now: set[int] = set()
        cancelled_summary: dict[int, tuple[int, int, int]] = {}  # uid -> (min_offset, bytes, pkts)

        def _stage_of(uid: int, off: int) -> int:
            if not stage_bounds or uid not in stage_bounds:
                return -1
            bounds = stage_bounds[uid]
            return min(len(bounds) - 1, bisect_right(bounds, off)) if bounds else -1

        def _mark_cancel(item: _QueuedUdp) -> None:
            uid = item.unit_id
            item.cancelled = True
            cancelled_units_now.add(uid)
            if uid in cancelled_summary:
                prev_off, prev_b, prev_n = cancelled_summary[uid]
                cancelled_summary[uid] = (
                    min(prev_off, item.pkt.payload_offset),
                    prev_b + len(item.pkt.payload),
                    prev_n + 1,
                )
            else:
                cancelled_summary[uid] = (item.pkt.payload_offset, len(item.pkt.payload), 1)

        if self.unit_ordered_opt:
            live_entries = sorted(
                (
                    (band, uid_or_prio, prio_or_uid, seq, order, item)
                    for band, uid_or_prio, prio_or_uid, seq, order, item in self._heap
                    if not item.acked
                    and not item.cancelled
                    and item.unit_id not in self.abandoned_units
                    and item.unit_id > self.retired_through
                ),
                key=lambda e: (e[0], e[1], e[2], e[3], e[4]),
            )
            if not any(e[5].priority == self.PRIO_OPT for e in live_entries):
                return []
            # Precompute remaining mandatory bytes per unit in band 1 and stage totals for atomic pruning
            mand_by_unit: dict[int, int] = {}
            stage_rem_bytes: dict[tuple[int, int], int] = {}
            for band, _, _, _, _, item in live_entries:
                w = len(item.pkt.payload) + UDP_HDR_SIZE
                if band == 1 and item.priority < self.PRIO_OPT:
                    mand_by_unit[item.unit_id] = mand_by_unit.get(item.unit_id, 0) + w
                elif item.priority == self.PRIO_OPT:
                    stg = _stage_of(item.unit_id, item.pkt.payload_offset)
                    if stg >= 0:
                        stage_rem_bytes[(item.unit_id, stg)] = stage_rem_bytes.get((item.unit_id, stg), 0) + w
            mand_units = sorted(mand_by_unit)
            admitted_stages: set[tuple[int, int]] = set()
            cum_bytes = self.inflight_bytes()
            for band, _, _, _, _, item in live_entries:
                wire_sz = len(item.pkt.payload) + UDP_HDR_SIZE
                uid = item.unit_id
                if item.priority != self.PRIO_OPT:
                    cum_bytes += wire_sz
                    continue
                if uid in cancelled_units_now:
                    _mark_cancel(item)
                    continue
                stg = _stage_of(uid, item.pkt.payload_offset)
                if stg >= 0 and (uid, stg) in admitted_stages:
                    cum_bytes += wire_sz
                    continue
                check_bytes = stage_rem_bytes.get((uid, stg), wire_sz) if stg >= 0 else wire_sz
                due_u = unit_deadlines.get(uid)
                est_u = now + (cum_bytes + check_bytes) / rate + one_way_s + decode_s
                violates_self = due_u is not None and est_u > due_u - self_slack_margin_s
                later_mand_units = [v for v in mand_units if v > uid]
                violates_downstream = bool(cancel_when_next_queued and later_mand_units)
                if later_mand_units and not violates_downstream:
                    mand_between = 0
                    for v in later_mand_units:
                        mand_between += mand_by_unit[v]
                        due_v = unit_deadlines.get(v)
                        if due_v is not None:
                            est_v = now + (cum_bytes + check_bytes + mand_between) / rate + one_way_s + decode_s
                            if est_v > due_v - 0.015:
                                violates_downstream = True
                                break
                severe_queue = (
                    bool(later_mand_units)
                    and due_u is not None
                    and (cum_bytes + check_bytes) / rate > 0.65 * max(0.0, due_u - now)
                )
                if violates_self or violates_downstream or severe_queue:
                    _mark_cancel(item)
                    continue
                if stg >= 0:
                    admitted_stages.add((uid, stg))
                cum_bytes += wire_sz
        else:
            base_ahead_bytes = self.inflight_bytes() + sum(
                len(item.pkt.payload) + UDP_HDR_SIZE
                for _, _, _, _, _, item in self._heap
                if not item.acked
                and not item.cancelled
                and item.priority < self.PRIO_OPT
                and item.unit_id not in self.abandoned_units
            )
            opt_items = sorted(
                (
                    item
                    for _, _, _, _, _, item in self._heap
                    if not item.acked
                    and not item.cancelled
                    and item.priority == self.PRIO_OPT
                    and item.unit_id not in self.abandoned_units
                    and item.unit_id > self.retired_through
                ),
                key=lambda it: (it.unit_id, it.pkt.payload_offset),
            )
            if not opt_items:
                return []
            stage_rem_bytes = {}
            for item in opt_items:
                stg = _stage_of(item.unit_id, item.pkt.payload_offset)
                if stg >= 0:
                    w = len(item.pkt.payload) + UDP_HDR_SIZE
                    stage_rem_bytes[(item.unit_id, stg)] = stage_rem_bytes.get((item.unit_id, stg), 0) + w
            admitted_stages = set()
            opt_cum_bytes = 0
            for item in opt_items:
                uid = item.unit_id
                if uid in cancelled_units_now:
                    _mark_cancel(item)
                    continue
                wire_sz = len(item.pkt.payload) + UDP_HDR_SIZE
                stg = _stage_of(uid, item.pkt.payload_offset)
                if stg >= 0 and (uid, stg) in admitted_stages:
                    opt_cum_bytes += wire_sz
                    continue
                check_bytes = stage_rem_bytes.get((uid, stg), wire_sz) if stg >= 0 else wire_sz
                due = unit_deadlines.get(uid)
                if due is not None:
                    est_finish = now + (base_ahead_bytes + opt_cum_bytes + check_bytes) / rate + one_way_s + decode_s
                    if est_finish > due:
                        _mark_cancel(item)
                        continue
                if stg >= 0:
                    admitted_stages.add((uid, stg))
                opt_cum_bytes += wire_sz

        result: list[tuple[int, int, int]] = []
        for uid, (min_off, nbytes, npkts) in cancelled_summary.items():
            self.cancelled_opt_units.add(uid)
            prev = self._cancelled_opt_map.get(uid)
            self._cancelled_opt_map[uid] = min_off if prev is None else min(prev, min_off)
            self.cancelled_opt_bytes += nbytes
            self.cancelled_opt_packets += npkts
            result.append((uid, min_off, nbytes))
        return result

    def pop_next(
        self,
        now: float,
        *,
        unit_deadlines: dict[int, float] | None = None,
        pacing_bps: float = 0.0,
        one_way_s: float = 0.0,
        decode_s: float = 0.0,
    ) -> _QueuedUdp | None:
        while self._heap:
            _, _, _, _, _, item = heapq.heappop(self._heap)
            if item.acked or item.cancelled:
                continue
            is_xfec_parity = item.pkt.kind == PKT_FEC and item.pkt.frag_count == 1 and bool(item.xfec_members)
            if is_xfec_parity:
                # Skip parity if all member packets are already ACKed/retired/abandoned, or any member was never sent.
                if any(m.first_seq == 0 for m in item.xfec_members):
                    continue
                live_members = [
                    m for m in item.xfec_members
                    if not (m.acked or m.unit_id <= self.retired_through or m.unit_id in self.abandoned_units)
                ]
                if not live_members:
                    continue
                if unit_deadlines and pacing_bps > 0.0:
                    est_done = now + (len(item.pkt.payload) + UDP_HDR_SIZE + 24) / max(1e4, pacing_bps) + one_way_s + decode_s
                    if all(
                        (due := unit_deadlines.get(m.unit_id)) is not None and est_done > due + 0.067
                        for m in live_members
                    ):
                        continue
                hdr = b"".join(
                    _XFEC_MEMBER.pack(
                        m.pkt.unit_id & 0xFFFFFFFF,
                        m.pkt.payload_offset & 0xFFFFFFFF,
                        m.first_seq & 0xFFFFFFFF,
                    )
                    for m in item.xfec_members
                )
                payload = hdr + item.pkt.payload
                wire_seq = 0
            elif (
                item.pkt.kind in (PKT_DATA, PKT_FEC)
                and (item.unit_id in self.abandoned_units or item.unit_id <= self.retired_through)
            ) or (item.pkt.kind == PKT_UNIT and self.retired_through >= 0xFFFFFFFE):
                self.unacked.pop(item.seq, None)
                continue
            elif item.pkt.kind == PKT_FEC:
                if unit_deadlines and pacing_bps > 0.0:
                    due = unit_deadlines.get(item.unit_id)
                    if due is not None:
                        est_done = (
                            now + (len(item.pkt.payload) + UDP_HDR_SIZE + 4 * item.pkt.fec_k) / max(1e4, pacing_bps)
                            + one_way_s + decode_s
                        )
                        grace = 0.067 if item.pkt.tier == TIER_BASE else 0.033
                        if est_done > due + grace:
                            continue
                # Unnumbered (seq=0) parity packet carrying exact wire seqs of its group_k data packets
                seq_map = self._fec_sent_seqs.pop((item.unit_id, item.pkt.tier, item.pkt.fec_group_id), {})
                hdr = b"".join(_U32.pack(seq_map.get(i, 0) & 0xFFFFFFFF) for i in range(item.pkt.fec_k))
                payload = hdr + item.pkt.payload
                wire_seq = 0
            else:
                # QUIC RFC 9000 monotonic transmit-time packet number -> ZERO priority-inversion phantom gaps!
                wire_seq = self._next_seq()
                if item.first_seq == 0:
                    item.first_seq = wire_seq
                payload = item.pkt.payload
                if item.pkt.kind == PKT_DATA and item.pkt.fec_k > 0 and item.pkt.frag_count > 1 and item.send_count == 0:
                    self._fec_sent_seqs.setdefault((item.unit_id, item.pkt.tier, item.pkt.fec_group_id), {})[
                        item.pkt.frag_idx
                    ] = wire_seq
            stamped = UdpPacket(
                item.pkt.kind,
                item.pkt.tier,
                wire_seq,
                item.pkt.unit_id,
                item.pkt.frag_idx,
                item.pkt.frag_count,
                item.pkt.fec_group_id,
                item.pkt.fec_k,
                item.pkt.payload_offset,
                encode_ts_us(now),
                payload,
            )
            item.seq = wire_seq
            item.pkt = stamped
            item.wire_bytes = stamped.pack()
            item.send_count += 1
            item.last_sent = now
            self.wire_bytes_sent += len(item.wire_bytes)
            if stamped.kind == PKT_FEC:
                self.fec_packets_sent += 1
                self.fec_bytes_sent += len(item.wire_bytes)
            else:
                self.unacked[wire_seq] = item
            return item
        return None

    def queued_bytes(self) -> int:
        return sum(
            len(item.pkt.payload) + UDP_HDR_SIZE
            for _, _, _, _, _, item in self._heap
            if not item.acked and not item.cancelled and item.unit_id not in self.abandoned_units
        )

    def mandatory_queued_bytes(self) -> int:
        return sum(
            len(item.pkt.payload) + UDP_HDR_SIZE
            for _, _, _, _, _, item in self._heap
            if not item.acked
            and not item.cancelled
            and item.priority < self.PRIO_OPT
            and item.unit_id not in self.abandoned_units
        )

    def inflight_bytes(self) -> int:
        return sum(len(item.wire_bytes) for s, item in self.unacked.items() if item.seq == s)

    def mandatory_inflight_bytes(self) -> int:
        return sum(
            len(item.wire_bytes)
            for s, item in self.unacked.items()
            if item.seq == s and item.pkt.tier != TIER_OPT
        )
