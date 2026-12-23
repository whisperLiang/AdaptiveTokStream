"""Loopback UDP relay inside an unshared network namespace. All timestamps are monotonic ns.

Service is in bit/s * ns, before propagation. A capacity change consumes service
through the actual clock read, leaving the partly serviced head in the queue.
"""

import os
import select
import socket
import struct
from collections import deque
from time import monotonic_ns as clock

from ..config import BASE_BPS

NS = 10**9
BYTE = 8 * NS
PROP = 15_000_000
RATE = BASE_BPS
FIFO = 32 * 1024**2
PAYLOAD = 1128
# Seq, frame, capture, model, z or AVC chunks, mv count, residual count, slice index.
HEADER = struct.Struct("!IIQHHHHH")
ACK = struct.Struct("!cIQ")
IPUDP = 28
TX, RX, LINK = [("127.0.0.1", p) for p in (36101, 36102, 36103)]
FIELDS = "seq fid index size send enter begin end forward arrive ack".split()


def udp(address):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    for key in [socket.SO_RCVBUF, socket.SO_SNDBUF]:
        sock.setsockopt(socket.SOL_SOCKET, key, 8 << 20)
    sock.bind(address)
    return sock


def relay(pipe):
    os.sched_setaffinity(0, {52})
    with udp(LINK) as s:
        pipe.send("listening")
        while True:
            spec = pipe.recv()
            if spec is None:
                return
            pipe.send("ready")
            pipe.send(route(s, pipe, **spec))


def route(s, pipe, steps, erase=False):
    q, transit, reverse = deque(), deque(), deque()
    s.settimeout(30)
    hello, src = s.recvfrom(128)
    if src != TX or not hello.startswith(b"T"):
        raise ValueError("clock handshake")
    t0 = struct.unpack("!Q", hello[1:])[0]
    schedule = deque((t0 + dt, bps) for dt, bps in steps)
    effective = [[t0, RATE]]
    lines = []
    state = []
    cursor = t0
    busy_bytes = peak = 0
    rate = RATE
    erased = None
    until = t0 + 40 * NS
    s.setblocking(False)
    while True:
        now = clock()
        if now > until:
            raise TimeoutError("relay")
        # Advance an uninterrupted busy period at the previous capacity.
        while q:
            datagram, left, row = q[0]
            if (now - cursor) * rate < left:
                q[0][1] -= (now - cursor) * rate
                cursor = now
                break
            cursor += (left + rate - 1) // rate
            q.popleft()
            busy_bytes -= len(datagram) + IPUDP
            row[2] = cursor
            transit.append((cursor + PROP, datagram, row))
            if q:
                # select() can wake for a new datagram just after service finished.
                # Never credit idle time between completion and the next arrival.
                cursor = max(cursor, q[0][2][0])
                q[0][2][1] = cursor
        while schedule and schedule[0][0] <= now:
            requested, rate = schedule.popleft()
            effective.append([now, rate])
            state.append([requested, now, busy_bytes, len(q), q[0][1] if q else 0])
        while transit and transit[0][0] <= now:
            _, datagram, row = transit.popleft()
            row[3] = clock()
            if erase and erased is None:
                seq, fid, _, _, nz, nm, nr, idx = HEADER.unpack_from(datagram)
                if fid and nr >= 2 and idx == nz + nm + nr - 1:
                    erased = seq
                    continue
            s.sendto(datagram, RX)
        while reverse and reverse[0][0] <= now:
            s.sendto(reverse.popleft()[1], TX)
        next_tick = min(
            schedule[0][0] if schedule else until,
            transit[0][0] if transit else until,
            reverse[0][0] if reverse else until,
            cursor + (q[0][1] + rate - 1) // rate if q else until,
        )
        if not select.select([s, pipe], [], [], max(0, (next_tick - clock()) / NS))[0]:
            continue
        if pipe.poll():
            if pipe.recv() != "finish" or q or transit or schedule:
                raise ValueError("incomplete service")
            if reverse:
                raise ValueError("unread feedback")
            return dict(
                rows=lines,
                effective=effective,
                events=state,
                peak=peak,
                overflow=0,
                erased=erased,
            )
        raw, src = s.recvfrom(2048)
        t = clock()
        if src == RX:
            reverse.append((t + PROP, raw))
        elif src == TX:
            size = len(raw) + IPUDP
            seq = HEADER.unpack_from(raw)[0]
            if seq != len(lines) or size > 1200 or busy_bytes + size > FIFO:
                raise ValueError(f"packet discontinuity or overflow at {seq}/{len(lines)}")
            row = [t, None, None, None]
            lines.append(row)
            if not q:
                cursor = t
                row[1] = t
            q.append([raw, size * BYTE, row])
            busy_bytes += size
            peak = max(peak, busy_bytes)
        else:
            raise ValueError("foreign datagram")


def start(sock):
    t0 = clock()
    sock.sendto(b"T" + struct.pack("!Q", t0), LINK)
    return t0


def probe(pipe):
    """Known 600 x 1000 B UDP train, traversing two capacity boundaries while busy."""
    with udp(TX) as tx, udp(RX) as rx:
        pipe.send(dict(steps=[(80_000_000, 2_000_000), (200_000_000, RATE)]))
        assert pipe.recv() == "ready"
        t0 = start(tx)
        arrivals = []
        for i in range(600):
            tx.sendto(HEADER.pack(i, 0, t0, 0, 600, 0, 0, i).ljust(1000 - IPUDP, b"p"), LINK)
        rx.settimeout(3)
        for i in range(600):
            raw, _ = rx.recvfrom(2048)
            arrivals.append(clock())
            assert len(raw) + IPUDP == 1000 and HEADER.unpack_from(raw)[0] == i
        pipe.send("finish")
        data = pipe.recv()
        a, b = data["rows"][0][1], data["rows"][-1][2]
        path = data["effective"]
        bits = ((b - a) * RATE - (path[2][0] - path[1][0]) * (RATE - path[1][1])) / NS
        if abs(bits - 4_800_000) > 1 or not all(row[3] for row in data["events"]):
            raise ValueError("probe service or queue reset")
        data.update(
            arrivals=arrivals,
            bytes=600000,
            served_bits=bits,
            max_delivery_lag_ns=max(t - row[2] - PROP for row, t in zip(data["rows"], arrivals)),
        )
        return data


def decision(newer, age, queued, target):
    if newer:
        return "newer_capture"
    if age >= 95_000_000:
        return "age_limit"
    if queued > 16384 and queued * 8 / target > 0.06:
        return "pacer_backlog"
    return None
