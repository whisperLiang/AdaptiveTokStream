"""Check reference alignment and throughput at a fixed 8 Mbps before any drop runs."""

import os
import socket
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from ..config import BASE_BPS, CAL, TARGET_BPS, VIDEOS
from ..records import audit, digest, dump, freeze, hashes, load, require, table, video, write
from ..runtime import source
from ..transport.replay import validate


def isolated(parent):
    require(
        os.readlink("/proc/self/ns/net") != parent
        and [name for _, name in socket.if_nameindex()] == ["lo"],
        "expected private loopback",
    )


def summarize(raw):
    slots = raw["frames"]
    p = [f for f in slots if f["kind"] == "P"]
    n = len(slots)
    skips = Counter(f["reason"] for f in slots if f["kind"] == "skip")
    ready = sum(
        f["kind"] != "skip" and f["current"] and f["R"] - f["c"] <= 150000000 for f in slots
    )
    out = dict(
        video=raw["video"],
        slots=n,
        encoded=n - sum(skips.values()),
        P=len(p),
        skipped=sum(skips.values()),
        newer=skips["newer_capture"],
        aged=skips["age_limit"],
        queued=skips["pacer_backlog"],
        ready=ready,
        missed=n - ready,
        late_P=sum(f["R"] - f["c"] > 150000000 for f in p),
        captured_fps=(n - 1) * 1e9 / (slots[-1]["c"] - slots[0]["c"]),
        encoded_per_s=(n - sum(skips.values())) * 30 / n,
        on_time_per_s=ready * 30 / n,
        meets_all_slots=ready == n,
    )
    for a, b, name in [
        ("start", "e", "encode"),
        ("decode", "R", "decode"),
        ("c", "R", "e2e"),
    ]:
        q = np.percentile([f[b] - f[a] for f in p], [50, 95]) / 1e6
        out[name + "_median_ms"], out[name + "_p95_ms"] = map(float, q)
    return out


def run(root, dst):
    root.mkdir(parents=True, exist_ok=True)
    data = audit(root)
    dst.mkdir(exist_ok=False)
    plan = freeze(
        dst / "plan.json",
        dict(
            inputs=digest(root / "inputs.json"),
            source=source(),
            initial=TARGET_BPS,
            rate=BASE_BPS,
            fps=30,
            frames=300,
            deadline_ms=150,
            width=1920,
            height=1080,
            jobs=list(VIDEOS),
            calibration=CAL,
            criterion="No skipped slots for full rate. Every current frame including initial I ready <=150 ms from capture for strict deadline. Count late frames and skips separately. Same network, two processes, one H100. No tuning on these clips.",
            checks="All 11 levels in forced cycle on calibration only. Full reference hashes for every P there and final P per live run. One forced packet loss on calibration only.",
        ),
    )
    from ..transport.workers import Workers

    w = Workers()
    try:
        cal = video(data, CAL).copy()
        write(dst / "grid.json", w.bank.grid_hash)
        write(dst / "probe.json", w.probe)
        for name in ("warm", "ladder", "loss", *VIDEOS):
            print("begin", name, flush=True)
            pre = name not in VIDEOS
            frames = cal if pre else video(data, name)[:300].copy()
            if name == "ladder":
                frames = np.concatenate([cal] * 4)
            raw = w.session(
                "GRACE",
                frames,
                [],
                0,
                erase=name == "loss",
                check=pre,
                ladder=name == "ladder",
            )
            raw.update(video=name, plan=plan)
            dump(dst / (name + ".json.gz"), raw)
            validate(raw)
            if name == "ladder":
                require(
                    len({f["model"] for f in raw["frames"] if f["kind"] == "P"}) == 11,
                    "ladder coverage",
                )
            if name == "loss":
                require(len(raw["resync"]) == 1, "loss resync")
                correction = raw["resync"][0]
                require(
                    correction["checksum"] == raw["frames"][correction["through"]]["checksum"],
                    "checksum after correction",
                )
            print(summarize(raw), flush=True)
        rows = [summarize(load(dst / (v + ".json.gz"))) for v in VIDEOS]
        table(dst / "qualification.csv", rows)
        write(
            dst / "done.json",
            dict(
                plan=plan,
                files=hashes(dst.glob("*.json.gz")),
                pass_all=all(r["meets_all_slots"] for r in rows),
            ),
        )
    finally:
        w.close()


if __name__ == "__main__":
    isolated(sys.argv[3])
    root = Path(sys.argv[1])
    run(root, root / sys.argv[2])
