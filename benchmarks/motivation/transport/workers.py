"""Real-time sender, relay and receiver process lifecycle."""

import multiprocessing as mp
import os
from pathlib import Path

import torch

from ..records import hashes, require
from . import endpoints as app
from . import gcc
from . import network as net
from .grace import Grace


def take(pipe):
    if not pipe.poll(120):
        raise TimeoutError("session worker")
    return pipe.recv()


class Workers:
    def __init__(self):
        ctx = mp.get_context("spawn")
        self.children = []
        self.link = self.spawn(ctx, net.relay)
        require(take(self.link) == "listening", "link handshake")
        self.probe = net.probe(self.link)
        self.rx = self.spawn(ctx, app.receiver)
        os.sched_setaffinity(0, {40, 41, 42, 43})
        torch.set_num_threads(1)
        self.bank = Grace()
        self.bank.warmup(role="tx")
        require(
            self.rx.poll(900) and self.rx.recv() == self.bank.grid_hash,
            "warping grid parity",
        )

    def spawn(self, ctx, fn, *args):
        a, b = ctx.Pipe()
        p = ctx.Process(target=fn, args=(b, *args), daemon=True)
        p.start()
        b.close()
        self.children.append((a, p))
        return a

    def close(self):
        for conn, p in self.children:
            if p.is_alive():
                try:
                    conn.send(None)
                except (EOFError, BrokenPipeError):
                    pass
                p.join(2)
                if p.is_alive():
                    p.terminate()
                    p.join()
            conn.close()

    def session(self, method, frames, trace, drop, erase=False, check=False, ladder=False):
        self.rx.send((method, check))
        self.link.send(dict(steps=trace, erase=erase))
        if take(self.rx) != "ready" or take(self.link) != "ready":
            raise RuntimeError("handshake")
        with net.udp(net.TX) as s:
            records, tx, feedback, resync = app.send(
                s, method, frames, self.bank, erase, check, ladder
            )
            s.sendto(b"END", net.RX)
            arrivals, decoded = take(self.rx)
            self.link.send("finish")
            link = take(self.link)
        for event in decoded:
            i = event["fid"]
            a = records[i]
            if check and method == "GRACE" and not erase and a["checksum"] != event["checksum"]:
                raise ValueError(f"GRACE history divergence at {i}")
            a["tx_checksum"] = a.pop("checksum", None)
            a.update(event)
            if not erase and "rx_fp16" in a:
                require(a["rx_fp16"] == a["tx_fp16"], f"FP16 reference divergence {i}")
        if method == "GRACE" and not erase and any(a["kind"] == "P" for a in records):
            require(any("rx_fp16" in a for a in records), "missing FP16 verification")
        path = link.pop("rows")
        packets = [
            row[:5] + route + [arrivals.get(row[0]), row[5]]
            for row, route in zip(tx, path, strict=True)
        ]
        raw = dict(
            method=method,
            n=len(frames),
            drop=drop,
            frames=records,
            feedback=feedback,
            packet_fields=net.FIELDS,
            packets=packets,
            link=link,
            resync=resync,
        )
        return raw


def inputs():
    return hashes(
        [
            Path("benchmarks/baselines/realtime_traditional.py"),
            Path("benchmarks/baselines/grace_webrtc.py"),
            gcc.TREND,
            gcc.TREND.with_suffix(".h"),
            gcc.H264,
            gcc.HEADER,
            gcc.X264,
            gcc.LIB,
            *Path("third_party/grace/grace").rglob("*.py"),
            *Path(app.gw.EXT_DUAL).glob("*.so"),
        ]
    )
