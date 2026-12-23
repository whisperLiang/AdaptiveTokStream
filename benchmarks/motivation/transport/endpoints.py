"""Live media paths. No forward link capacity or future step times are passed to the endpoints."""

import hashlib
import os
import queue
import select
import struct
import threading
from collections import deque
from time import monotonic_ns as clock

import av
import numpy as np
import torch

from benchmarks.baselines import grace_webrtc as gw
from benchmarks.baselines import realtime_traditional as base

from ..config import DEADLINE, TARGET_BPS
from ..records import require
from . import gcc
from .grace import Grace
from .network import ACK, HEADER, IPUDP, LINK, NS, PAYLOAD, RX, decision, start, udp

AVC = 65535
TARGET = TARGET_BPS
LIMIT = DEADLINE


def chunks(b):
    return [b[i : i + PAYLOAD] for i in range(0, len(b), PAYLOAD)]


def decoder():
    dec = av.CodecContext.create("h264", "r")
    dec.thread_count = 1
    dec.open()
    return dec


def av_decode(dec, b):
    frame = base._decode_packet(dec, b)
    if frame is None or frame.shape != (3, 1080, 1920):
        raise ValueError("invalid AVC decode")
    return frame


def grace_decode(bank, fid, head, slices, ref):
    mid, nz, nm, nr = head
    coder = bank.banks[mid]
    scale = gw.GRACE_LADDER[mid][1]
    mv = {i - nz: b for i, b in slices.items() if nz <= i < nz + nm}
    res = {i - nz - nm: b for i, b in slices.items() if i >= nz + nm}
    motion = coder.decode_mv_subset(
        fid, round(1088 * scale) // 16, round(1920 * scale) // 16, nm, mv
    )
    if all(i in slices for i in range(nz)):
        z = coder.decode_z(b"".join(slices[i] for i in range(nz)), 17, 30)
        sigma = bank.sigma_from_z(mid, z)
        residual = coder.decode_res_subset(fid, sigma, nr, res)
    else:
        residual = np.zeros((1, 96, 68, 120), np.float32)
    return bank.decode_p(mid, ref, motion, residual)


def pixels(ref):
    return gw.crop_tensor_to_u8(ref, 1080, 1920)


def receive(s, method, bank, check):
    # Socket IO and decode are separate. The worker never sees future input slots.
    work = queue.Queue()
    errors = []
    arrivals = {}
    decoded = []

    def ingest():
        pending = {}
        active = None

        def dispatch():
            work.put((active, head, pending, clock()))

        try:
            while True:
                raw, _ = s.recvfrom(2048)
                t = clock()
                if raw == b"END":
                    if pending:
                        dispatch()
                    break
                seq, i, _c, mid, nz, nm, nr, j = HEADER.unpack_from(raw)
                s.sendto(ACK.pack(b"A", seq, t), LINK)
                arrivals[seq] = t
                if active != i:
                    if pending:
                        dispatch()
                    active = i
                    head = (mid, nz, nm, nr)
                    pending = {}
                if head != (mid, nz, nm, nr) or j in pending:
                    raise ValueError("bad media header")
                pending[j] = (seq, raw[HEADER.size :])
                if len(pending) == nz + nm + nr:
                    dispatch()
                    pending = {}
        except BaseException as exc:
            errors.append(exc)
        finally:
            work.put(None)

    dec = decoder()
    ref = None
    thread = threading.Thread(target=ingest, daemon=True)
    thread.start()
    ready = None
    while (job := work.get()) is not None:
        i, head, parts, released = job
        mid, nz, nm, nr = head
        missing = sorted(set(range(nz + nm + nr)) - parts.keys())
        if missing and (mid == AVC or not any(j >= nz for j in parts)):
            raise ValueError("missing required media")
        then = clock()
        slices = {j: pair[1] for j, pair in parts.items()}
        if mid == AVC:
            img = av_decode(dec, b"".join(slices[j] for j in range(nz)))
            if method == "GRACE":
                ref = gw.pad_rgb_u8_to_mod64(img, bank.device)
                torch.cuda.synchronize()
        else:
            ref = grace_decode(bank, i, head, slices, ref)
            img = pixels(ref)
            torch.cuda.synchronize()
        now = clock()
        if missing:
            s.sendto(struct.pack(f"!cI{len(missing)}H", b"R", i, *missing), LINK)
        used = [
            v[0] for j, v in parts.items() if not (j >= nz + nm and any(a < nz for a in missing))
        ]
        decoded.append(
            dict(
                fid=i,
                ref_ready=ready,
                release=released,
                decode=then,
                R=now,
                used=used,
                current=True,
                partial=bool(missing),
                missing=missing,
                checksum=hashlib.sha256(img).hexdigest() if check else None,
            )
        )
        ready = now
    thread.join()
    if errors:
        raise errors[0]
    return arrivals, decoded


def fingerprint(ref):
    return hashlib.sha256(ref.contiguous().cpu().numpy().tobytes()).hexdigest()


def receiver(conn):
    os.sched_setaffinity(0, {44, 45, 46, 47})
    torch.set_num_threads(1)
    bank = Grace()
    bank.warmup(role="rx")
    conn.send(bank.grid_hash)
    while (item := conn.recv()) is not None:
        with udp(RX) as sock:
            sock.settimeout(35)
            conn.send("ready")
            bank.verify_history = [] if item[1] else None
            bank.last_reference = None
            arrivals, decoded = receive(sock, item[0], bank, item[1])
            if item[0] == "GRACE":
                refs = bank.verify_history if item[1] else [bank.last_reference]
                ps = [f for f in decoded if f["fid"]]
                if ps:
                    for f, ref in zip(ps if item[1] else ps[-1:], refs, strict=True):
                        f["rx_fp16"] = fingerprint(ref)
                bank.verify_history = bank.last_reference = None
            conn.send((arrivals, decoded))


class Live:
    """FIFO pacer plus receiver feedback and real capture callbacks, on one session clock."""

    def __init__(self, method, n, erase):
        self.method = method
        self.n = n
        self.erase = erase
        self.pending = deque()
        self.queued = 0
        self.tx = []
        self.capture = queue.Queue()
        self.feedback = []
        self.requests = deque()
        self.estimator = gcc.Trend(gcc.library())
        self.throughput = base.MaeShortWindowBitrateEstimator()
        self.aimd = base.MaeAimdRateController(TARGET)
        self.cc = (TARGET, 1.0, 30_000_000, -1)
        self.done = False
        self.error = None

    def run(self, s):
        try:
            self.loop(s)
        except BaseException as exc:
            self.error = exc
            self.capture.put(None)
        finally:
            self.estimator.close()

    def loop(self, s):
        os.sched_setaffinity(0, {50})
        t0 = start(s)
        self.capture.put((0, t0))
        slot = 1
        last = t0
        count = 0
        due = t0
        while True:
            now = clock()
            if now - t0 > 35 * NS:
                raise TimeoutError(f"ACKs {count} / {len(self.tx)}")
            if slot < self.n and now >= t0 + round(slot * NS / 30):
                self.capture.put((slot, now))
                slot += 1
            if self.pending and now >= due:
                batch = self.pending[0]
                i, c, head, j, part = batch.popleft()
                seq = len(self.tx)
                pkt = HEADER.pack(seq, i, c, *head, j) + part
                sent = clock()
                s.sendto(pkt, LINK)
                size = len(pkt) + IPUDP
                self.queued -= size
                self.tx.append([seq, i, j, size, sent, None])
                if not batch:
                    self.pending.popleft()
                due = max(sent - 200_000, due) + round(size * 8 * NS / (2.5 * self.cc[0]))
            if self.done and not self.pending and count == len(self.tx) - int(self.erase):
                return
            timeout = min(
                t0 + round(slot * NS / 30) if slot < self.n else now + 1_000_000,
                due if self.pending else now + 300_000,
            )
            if not select.select([s], [], [], max(0, (timeout - clock()) / NS))[0]:
                continue
            data, _ = s.recvfrom(2048)
            now = clock()
            if data.startswith(b"R"):
                fid, *missing = struct.unpack("!I" + "H" * ((len(data) - 5) // 2), data[1:])
                self.requests.append((fid, missing, now))
                continue
            _, seq, arrival = ACK.unpack(data)
            row = self.tx[seq]
            row[5] = now
            count += 1
            self.estimator.observe_packet(1 + (row[4] - t0) // 1000, (arrival - t0) / NS)
            self.throughput.observe((arrival - t0) / NS, row[3], (row[4] - t0) / NS)
            if now - last >= 10_000_000:
                last = now
                rtt = now - row[4]
                acked = self.throughput.bitrate_bps()
                state = self.estimator.hypothesis
                score = self.estimator.hypothesis_aggressive
                target = self.aimd.update(
                    (now - t0) / NS, state, acked, loss_ratio=0.0, rtt_s=rtt / NS
                )
                self.feedback.append([now, seq, acked, state, score, target, rtt])
                self.cc = (target, score, rtt, len(self.feedback) - 1)


def send(s, method, frames, bank, erase, check, ladder=False):
    encoder = gcc.Encoder(method)
    grace = method == "GRACE"
    local = decoder() if grace else None
    n = len(frames)
    live = Live(method, n, erase)
    records = []
    history = {}
    corrections = []
    saved = []
    ref = None
    p_count = 0
    scale = 1.0
    enc_ns = 25_000_000
    worker = threading.Thread(target=live.run, args=(s,), daemon=True)
    worker.start()
    try:
        while len(records) < n:
            slot = live.capture.get(timeout=10)
            if slot is None:
                raise live.error
            i, c = slot
            target, score, rtt, fb = live.cc
            queued = live.queued
            row = dict(
                fid=i,
                c=c,
                feedback=fb,
                pacer_B=queued,
                target_bps=target,
                score=score,
                kind="skip",
                reason=None,
            )
            records.append(row)
            neural = grace and i > 0
            drain = queued * 8 / target
            if neural:
                newer = not live.capture.empty()
                row.update(decision_ns=clock(), newer=newer)
                row["reason"] = decision(newer, row["decision_ns"] - c, queued, target)
                if row["reason"]:
                    continue
            elif i > 0 and queued > max(512000, target / 4):
                row["reason"] = "outage_backlog"
                continue
            row["start"] = clock()
            if not neural:
                b, key, params = encoder.encode(frames[i], i, target, score)
                parts = chunks(b)
                head = (AVC, len(parts), 0, 0)
                row.update(x264=params, kind="I" if key else "P")
                if grace:
                    ref = gw.pad_rgb_u8_to_mod64(av_decode(local, b), bank.device)
                    torch.cuda.synchronize()
            else:
                while live.requests:
                    fid, missing, ts = live.requests.popleft()
                    before = clock()
                    ref = history[fid][0]
                    count = 0
                    for j in sorted(idx for idx in history if idx >= fid):
                        _, old, packets = history[j]
                        history[j][0] = ref
                        if j == fid:
                            for lost in missing:
                                packets.pop(lost)
                        ref = grace_decode(bank, j, old, packets, ref)
                        count += 1
                    torch.cuda.synchronize()
                    corrections.append(
                        dict(
                            fid=fid,
                            feedback=ts,
                            start=before,
                            end=clock(),
                            frames=count,
                            through=j,
                            checksum=hashlib.sha256(pixels(ref)).hexdigest() if check else None,
                        )
                    )
                slack = max(
                    0.006,
                    (LIMIT - (clock() - c) - enc_ns - max(20_000_000, 0.72 * enc_ns) - rtt) / NS
                    - drain,
                )
                mid = gw._select_grace_model(target, scale, instant_frame_bytes=target * slack / 8)
                if ladder:
                    mid = p_count % len(gw.GRACE_LADDER)
                p_count += 1
                before = bank.reconstructions, bank.repredictions
                cur = gw.pad_rgb_u8_to_mod64(frames[i], bank.device)
                mv, z, res, sigma, rec = bank.encode_p(mid, cur, ref)
                zstream, m, r = bank.banks[mid].encode_frame_packets(
                    i, mv, z, res, sigma, max_slices=1024
                )
                zz = chunks(zstream)
                head = (mid, len(zz), len(m), len(r))
                parts = zz + m + r
                history[i] = [ref, head, dict(enumerate(parts))]
                if len(history) > 32:
                    history.pop(min(history))
                ref = rec
                row.update(
                    reconstructions=bank.reconstructions - before[0],
                    motion_recomputed=bank.repredictions - before[1],
                )
                require(row["reconstructions"] == 1, "TX reconstruction")
                if check:
                    saved.append((row, ref))
                else:
                    saved[:] = [(row, ref)]
                torch.cuda.synchronize()
                row.update(
                    kind="P",
                    model=gw.GRACE_LADDER[mid][0],
                    z=len(zz),
                    mv=len(m),
                    res=len(r),
                )
            if not parts or max(map(len, parts)) > PAYLOAD:
                raise ValueError("invalid packetization")
            sizes = [len(x) + HEADER.size + IPUDP for x in parts]
            batch = deque((i, c, head, j, p) for j, p in enumerate(parts))
            row.update(S=sum(sizes), sizes=sizes)
            row["e"] = clock()
            live.queued += row["S"]
            row["enqueue"] = clock()
            live.pending.append(batch)
            if neural:
                enc_ns = 0.75 * enc_ns + 0.25 * (row["e"] - row["start"])
                ratio = row["S"] * 240 / 1e6 / gw.GRACE_LADDER[mid][2]
                scale = 0.8 * scale + 0.2 * max(0.35, min(3.5, ratio))
            if grace and check:
                row["checksum"] = hashlib.sha256(pixels(ref)).hexdigest()
        live.done = True
        worker.join(timeout=35)
        if live.error:
            raise live.error
        if worker.is_alive():
            raise TimeoutError("pacer stalled")
        for frame, ref in saved:
            frame["tx_fp16"] = fingerprint(ref)
        return records, live.tx, live.feedback, corrections
    finally:
        encoder.close()
