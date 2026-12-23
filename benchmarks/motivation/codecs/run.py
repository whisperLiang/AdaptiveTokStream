"""Time each independently encoded operating point, then decode every cumulative prefix."""

import concurrent.futures
import fcntl
import hashlib
import random
import traceback
from pathlib import Path

import cv2

from .. import config, records
from ..config import CAL, VIDEOS
from ..records import digest, freeze, hashes, read, video, write
from . import hevc

HERE = Path(__file__).parent

CORES = (6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18)
SETTINGS = {
    "SHVC": (
        "SHM 12.4 (HM-16.10)",
        "Low-delay P, GOP1 P, one previous frame, no QP offsets, early CU/skip, depth 2, TZ enhanced range 16, FIS off; full default 2-frame K1 calibration 13.86 s, FIS crashes at layer 3. Separate pinned physical cores, one thread per process.",
    ),
    "Kvazaar": ("Scalable Kvazaar b97b6a9", "ultrafast, GOP0, 16 threads, 32-47, no PSNR"),
    "Swift": (
        "Swift 622d125 restoration",
        "BF16 cells, FP32 entropy, base references, icodec 3..8, P 1..6, GOP30 with final anchor 59, DIS motion side data, 8 CPU threads and one H100",
    ),
}


def prepared(data, name, n, neural):
    x = video(data, name)[:n].transpose(0, 2, 3, 1).copy()
    if neural:
        return x
    return b"".join(cv2.cvtColor(a, cv2.COLOR_RGB2YUV_I420).tobytes() for a in x)


def measure(folder, name, k, n, raw, cores, swift):
    if swift:
        t, bits, levels = swift.measure(raw, k, folder)
    else:
        t, bits = hevc.encode(name, k, n, raw, folder, cores)
        levels = hevc.decode(bits, k, n, raw, folder, cores)
    (folder / "stream.bin").write_bytes(bits)
    if [level["k"] for level in levels] != list(range(1, k + 1)) or levels[-1]["bytes"] != len(
        bits
    ):
        raise ValueError("incomplete scalable stream")
    for i, level in enumerate(levels):
        level["reversal"] = i > 0 and level["psnr_db"] < levels[i - 1]["psnr_db"]
        if (i and levels[i - 1]["bytes"] >= level["bytes"]) or not level["bytes"]:
            raise ValueError("empty quality layer")
    if len(set(level["recon_sha256"] for level in levels)) != k:
        raise ValueError("duplicate reconstruction")
    return dict(
        seconds=t,
        levels=levels,
        stream_sha256=hashlib.sha256(bits).hexdigest(),
        input_sha256=hashlib.sha256(raw).hexdigest(),
        cores=cores,
        frames=n,
        k=k,
        method=name,
    )


def suite(root, data, name, smoke, resume):
    neural = name == "Swift"
    directory = root / "codec" / name
    directory.mkdir(exist_ok=True, parents=True)
    paths = [Path(__file__), Path(records.__file__), Path(config.__file__)]
    if neural:
        from .swift import Swift

        paths += [
            HERE / "swift.py",
            Path("benchmarks/baselines/swift_official.py"),
            Path("benchmarks/baselines/swift_cabac.py"),
        ]
        swift = Swift()
    else:
        paths += [HERE / "hevc.py", HERE / "build.sh", hevc.ENC, hevc.DEC, hevc.BASE, hevc.KVZ]
        swift = None
    ks = [2] if name == "Kvazaar" else list(range(1, 7))
    lanes = (
        [str(c) for c in CORES] if name == "SHVC" else ["32-47" if name == "Kvazaar" else "32-39"]
    )
    order = [(k, v, r) for k in ks for v in VIDEOS for r in range(3)]
    random.Random(724).shuffle(order)
    if name == "SHVC":
        order.sort(key=lambda job: -job[0])
    plan = freeze(
        directory / "manifest.json",
        dict(
            inputs=digest(root / "inputs.json"),
            source=hashes(paths),
            methods=SETTINGS[name],
            lanes=lanes,
            k=ks,
            clips=VIDEOS,
            order=order,
            repeat=3,
            n=60,
            cal=CAL,
            color="prepared RGB24; HEVC OpenCV RGB to I420 BT.601 limited; score luma (Swift RGB)",
            qps=None if neural else hevc.QPS,
            retry="one automatic retry after exception, no speed filtering",
            aggregate="sum frames / sum per-clip median seconds; 10000 within-clip bootstrap median times seed 724",
        ),
    )
    nc = 16 if neural else (5 if name == "Kvazaar" else 2)
    calibration = prepared(data, CAL, nc, neural)

    def job(step, k, v, r, cores, src, n):
        base = directory / step / f"{k}-{v}-{r}"
        base.mkdir(exist_ok=True, parents=True)
        done = base / "result.json"
        if done.exists():
            row = read(done)
            if (
                not resume
                or row["manifest"] != plan
                or row["stream_sha256"] != digest(base / row["attempt"] / "stream.bin")
            ):
                raise ValueError(f"cannot resume {base}")
            return
        for trial in range(2):
            child = base / f"attempt{len(list(base.glob('attempt*')))}"
            child.mkdir()
            try:
                print("start", child, cores, flush=True)
                row = measure(child, name, k, n, src, cores, swift)
                row.update(
                    video=v,
                    repeat=r,
                    manifest=plan,
                    attempt=child.name,
                    files=hashes(child.glob("*")),
                )
                write(done, row)
                print("done", child, "seconds", row["seconds"], flush=True)
                return
            except Exception:
                (child / "error.txt").write_text(traceback.format_exc())
                traceback.print_exc()
                if trial:
                    raise

    def execute(jobs, step, samples, n):
        def lane(i):
            for k, v, r in jobs[i :: len(lanes)]:
                job(step, k, v, r, lanes[i], samples[v], n)

        with concurrent.futures.ThreadPoolExecutor(len(lanes)) as pool:
            list(pool.map(lane, range(len(lanes))))

    execute([(k, CAL, 0) for k in ks], "smoke", {CAL: calibration}, nc)
    if not smoke:
        execute(order, "runs", {v: prepared(data, v, 60, neural) for v in VIDEOS}, 60)


def run(root, data, method, smoke, resume):
    cv2.setNumThreads(1)
    for name in [method] if method else SETTINGS:
        with (root / f"{name}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with open(
                "/tmp/cp-adaptok-h100.lock" if name == "Swift" else root / f"{name}.cpu", "a"
            ) as device:
                fcntl.flock(device, fcntl.LOCK_EX)
                suite(root, data, name, smoke, resume)
