"""Audit the encoded prefixes and aggregate throughput for Figure 2(b)."""

import hashlib
import itertools
import re
from collections import Counter

import numpy as np

from ..config import VIDEOS
from ..records import THROUGHPUT_TABLE, digest, hashes, read, require, table
from ..runtime import frozen
from . import hevc
from .run import SETTINGS


def completed(root, method, smoke):
    """Resume without starting another GPU process when the stage is already complete."""
    directory = root / "codec" / method
    path = directory / "manifest.json"
    if not path.exists():
        return False
    cfg = frozen(path, root)
    plan = digest(path)
    todo = [("smoke", k, cfg["cal"], 0) for k in cfg["k"]]
    if not smoke:
        todo.extend(("runs", *entry) for entry in cfg["order"])
    for stage, k, clip, r in todo:
        base = directory / stage / f"{k}-{clip}-{r}"
        if not (base / "result.json").exists():
            return False
        n = cfg["n"] if stage == "runs" else read(base / "result.json")["frames"]
        verify_codec_run(base, plan, method, k, n, clip, r)
    print("verified existing", method, len(todo), "records")
    return True


def verify_codec_run(base, plan, name, k, n, clip, repeat):
    result = read(base / "result.json")
    run = base / result["attempt"]
    require(
        (
            result["method"],
            result["k"],
            result["video"],
            result["repeat"],
            result["frames"],
            result["manifest"],
        )
        == (name, k, clip, repeat, n, plan),
        "codec sample",
    )
    require(hashes(run.glob("*")) == result["files"], "altered codec logs")
    bits = (run / "stream.bin").read_bytes()
    require(result["stream_sha256"] == hashlib.sha256(bits).hexdigest(), "codec stream")
    levels = result["levels"]
    require(
        [level["k"] for level in levels] == list(range(1, k + 1))
        and len({level["recon_sha256"] for level in levels}) == k,
        "layer count or duplicates",
    )
    for i, level in enumerate(levels):
        prev = levels[i - 1] if i else None
        require(
            level["bytes"] > (prev["bytes"] if prev else 0)
            and level["reversal"] == bool(prev and level["psnr_db"] < prev["psnr_db"])
            and abs(level["mbps"] - level["bytes"] * 240 / (n * 1e6)) < 1e-8,
            "prefix size, rate or quality flag",
        )
    if name == "Swift":
        timing = read(run / "timing.json")
        secs = (timing["t1_ns"] - timing["t0_ns"]) / 1e9
        require(
            timing["p_iterations"] == k
            and timing["icodec_iterations"] == k + 2
            and sorted(q[0] for q in timing["order"]) == list(range(n)),
            "iteration or anchor count",
        )
        prefix_length = 0
        for level in levels:
            length = int.from_bytes(bits[prefix_length : prefix_length + 4], "big")
            prefix_length += length + 4
            require(
                prefix_length == level["bytes"]
                and length > 0
                and hashlib.sha256(bits[:prefix_length]).hexdigest() == level["bits_sha256"],
                "bad neural prefix",
            )
    else:
        log = (run / "encode.log").read_text()
        if name == "SHVC":
            start, end = map(int, re.search(r"ENC_NS (\d+) (\d+)", log).groups())
            secs = (end - start) / 1e9
            require(
                (run / "layers.cfg").read_text() == hevc.layer_cfg(k) and "12.4 (HM-16.10)" in log,
                "SHM config",
            )
        else:
            secs = float(re.search(r"Encoding wall time: ([0-9.]+)", log).group(1))
            require(
                f"Processed {n} frames over 2 layer(s)" in log and k == 2,
                "Kvazaar frame count",
            )
        units = list(hevc.nals(bits))
        require({i for i, _, _ in units} == set(range(k)), "unexpected HEVC layers")
        for j, level in enumerate(levels):
            dec = (run / f"dec{j}.log").read_text()
            part = b"".join(b for layer, _, b in units if layer <= j)
            nal = Counter(str(t) for lid, t, _ in units if lid == j)
            require(
                nal == level["nal_counts"]
                and (j or nal["32"])
                and nal["33"]
                and nal["34"]
                and sum(size for t, size in nal.items() if int(t) < 32) >= n,
                "NAL layer data",
            )
            lines = [
                line for line in dec.splitlines() if re.search(rf"POC\s+\d+ LId:\s*{j} ", line)
            ]
            require(
                sum("1.00, 1.00" in line for line in lines) == level["ilr_frames"],
                "inter-layer references",
            )
            require(
                len(part) == level["bytes"]
                and hashlib.sha256(part).hexdigest() == level["bits_sha256"],
                "bad SHVC prefix",
            )
            require(
                len(re.findall(rf"POC\s+\d+ LId:\s*{j} .*\(OK\)", dec)) == n
                and (not j or level["ilr_frames"] > 0),
                "decoder or ILR evidence",
            )
    require(
        abs(result["seconds"] - secs) < 1e-9 and secs > 0 and levels[-1]["bytes"] == len(bits),
        "timer mismatch",
    )
    return result, secs


def codec_point(name, k, group):
    timings = np.array([[group[v, r] for r in range(3)] for v in VIDEOS])
    medians = np.median(timings, axis=1)
    rng = np.random.default_rng(724)
    seconds = sum(np.median(rng.choice(clip, size=(10000, 3)), axis=1) for clip in timings)
    count = 60 * len(VIDEOS)
    lo, hi = np.percentile(count / seconds, [2.5, 97.5])
    return dict(
        method=name,
        version=SETTINGS[name][0],
        K=k,
        runs=timings.size,
        frames_per_run=60,
        source_frames=count,
        median_seconds_sum=medians.sum(),
        fps=count / medians.sum(),
        fps_lo95=lo,
        fps_hi95=hi,
        **{f"{v}_median_s": t for v, t in zip(VIDEOS, medians)},
    )


def analyze_codec(root):
    points = []
    timings = []
    levels = []
    for name in SETTINGS:
        directory = root / "codec" / name
        path = directory / "manifest.json"
        config = frozen(path, root)
        plan = digest(path)
        for k in config["k"]:
            group = {}
            for clip, r in itertools.product(VIDEOS, range(3)):
                base = directory / "runs" / f"{k}-{clip}-{r}"
                row, secs = verify_codec_run(base, plan, name, k, 60, clip, r)
                group[clip, r] = secs
                meta = dict(method=name, K=k, video=clip, repeat=r)
                timings.append(
                    dict(
                        **meta,
                        frames=row["frames"],
                        seconds=secs,
                        fps=60 / secs,
                        cores=row["cores"],
                        attempt=row["attempt"],
                        input_sha256=row["input_sha256"],
                        stream_sha256=row["stream_sha256"],
                        index=str(base / "result.json"),
                    )
                )
                for level in row["levels"]:
                    levels.append(
                        dict(
                            **meta,
                            level=level["k"],
                            bytes=level["bytes"],
                            mbps=level["mbps"],
                            psnr_db=level["psnr_db"],
                            reversal=level["reversal"],
                            bits_sha256=level["bits_sha256"],
                            recon_sha256=level["recon_sha256"],
                        )
                    )
            points.append(codec_point(name, k, group))
    require(len(timings) == 117 and len(points) == 13, "codec coverage")
    for clip in VIDEOS:
        require(
            len(
                {
                    r["input_sha256"]
                    for r in timings
                    if r["video"] == clip and r["method"] != "Swift"
                }
            )
            == 1,
            "color mismatch",
        )
    table(root / "timings.csv", timings)
    table(root / "layers.csv", levels)
    table(root / THROUGHPUT_TABLE, points)
    return points
