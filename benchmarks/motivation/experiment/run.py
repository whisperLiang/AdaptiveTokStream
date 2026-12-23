"""Serial collection with a separately frozen event-level protocol and independent clocks."""

import sys
import traceback
from pathlib import Path

import numpy as np

from ..config import CAL, FRAME_COUNT, METHODS, PROTECTED, VIDEOS
from ..records import (
    audit,
    digest,
    dump,
    freeze,
    hashes,
    job_folder,
    read,
    require,
    success,
    video,
    write,
)
from ..runtime import frozen
from ..transport.replay import cross_check, replay, validate
from ..transport.workers import Workers
from .calibration import prepare
from .design import check_path, protocol
from .qualification import isolated


def run(root):
    require(
        root.name not in PROTECTED,
        "use a fresh run directory",
    )
    data = audit(root)
    folder = root / "rtc"
    folder.mkdir(exist_ok=True)
    config = protocol(root)
    freeze(folder / "protocol.json", config)
    total = config["expected_sessions"]
    if (folder / "manifest.json").exists():
        old = frozen(folder / "manifest.json", root)
        require(all(old[k] == v for k, v in config.items()), "changed settings")
        plan = digest(folder / "manifest.json")
        require(
            hashes((folder / old["calibration"]).glob("*")) == old["calibration_files"],
            "changed calibration",
        )
        if all(success(job_folder(folder, b, m), plan) for b in config["jobs"] for m in b["order"]):
            print("verified all", total, "sessions")
            return
    cal = video(data, CAL).copy()
    clips = {v: video(data, v)[:FRAME_COUNT].copy() for v in VIDEOS}
    w = Workers()
    try:
        plan = prepare(w, root, config, cal)
        reserve = config["decoder_p95_ns"]
        common = int(np.median(list(reserve.values())))
        for i, b in enumerate(config["jobs"]):
            for k, m in enumerate(b["order"]):
                job = job_folder(folder, b, m)
                job.mkdir(parents=True, exist_ok=True)
                if success(job, plan):
                    continue
                num = len(METHODS) * i + k + 1
                failures = len(list(job.glob("*.failure")))
                require(failures < 2, "exhausted retry budget")
                for trial in range(failures, 2):
                    # Interrupted records are not complete unless done.json was committed.
                    name = f"attempt{len(list(job.glob('attempt*.start')))}"
                    path = job / (name + ".json.gz")
                    write(
                        job / (name + ".start"),
                        {"plan": plan, "position": num, "trial": trial},
                    )
                    print("begin", num, f"/{total}", job, flush=True)
                    try:
                        raw = w.session(m, clips[b["video"]], b["steps"], b["drop"])
                        raw.update(
                            video=b["video"],
                            seed=b["seed"],
                            after_mbps=b["after_mbps"],
                            plan=plan,
                        )
                        dump(path, raw)
                        check_path(raw, b)
                        rr = replay(raw, reserve[m], common)
                        cross_check(raw, reserve[m], common, rr)
                        write(
                            job / "done.json",
                            {
                                "plan": plan,
                                "file": path.name,
                                "sha256": digest(path),
                                "packets": len(raw["packets"]),
                                "n": sum(r["kind"] == "P" for r in rr),
                                "slots": len(rr),
                            },
                        )
                        print("complete", num, f"/{total}", m, flush=True)
                        break
                    except Exception:
                        (job / (name + ".failure")).write_text(traceback.format_exc())
                        traceback.print_exc()
                        if trial:
                            raise
                        w.close()
                        w = Workers()
                        require(
                            w.bank.grid_hash == read(root / "qualification/grid.json"),
                            "grid changed",
                        )
                        for method in METHODS:
                            validate(w.session(method, cal, [], 0, check=True))
    finally:
        w.close()


if __name__ == "__main__":
    isolated(sys.argv[2])
    run(Path(sys.argv[1]))
