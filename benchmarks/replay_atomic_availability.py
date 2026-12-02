"""Replay atomic display from one real-measured Live run with an identical send schedule."""

import argparse
from pathlib import Path

import av
import numpy as np
import yaml

from adaptivetokstream.asset import cache_key
from adaptivetokstream.backends.registry import build_backend
from adaptivetokstream.cli import _seed
from adaptivetokstream.config import load_config, set_config
from adaptivetokstream.evaluation import evaluate_reconstruction
from adaptivetokstream.media import (
    TIME_BASE,
    VideoWriter,
    read_prepared,
    read_prepared_metadata,
    write_json,
)
from adaptivetokstream.network import BandwidthTrace
from adaptivetokstream.simulator import Simulation, make_hello, scheduler_for
from benchmarks.replay_batch import warm_live


def atomic_playback(log: dict, fps: float) -> dict:
    if log["mode"] != "live":
        raise ValueError("atomic display replay requires Live deadlines")
    full = {e["unit"]: e["full_stage"] for e in log["events"] if e["kind"] == "ENCODE_DONE"}
    progressive = log["playback"]
    rows = []
    previous = None
    for frame, row in enumerate(progressive):
        if row["frame"] != frame:
            raise ValueError("the display must cover the continuous source frame range")
        complete = bool(row["stage"] and row["stage"] == full[row["unit_id"]])
        previous = frame if complete else previous
        duration = (progressive[frame + 1]["pts_us"] - row["pts_us"]) / 1e6 if frame + 1 < len(progressive) else 1 / fps
        rows.append({**row, "stage": row["stage"] if complete else 0, "missed": not complete,
                     "displayed_from": previous, "freeze_seconds": 0.0 if complete else duration})
    missed = sum(row["missed"] for row in rows)
    return {"mode": "live", "frames": len(rows), "playback": rows, "stall_seconds": 0.0,
            "deadline_misses": missed, "frame_drops": missed,
            "freeze_seconds": sum(row["freeze_seconds"] for row in rows)}


def _atomic_video(video, rows, progressive, output):
    with (av.open(str(progressive)) as container,
          VideoWriter(output, video.width, video.height, video.fps, uncompressed=True) as writer):
        last = np.zeros((video.height, video.width, 3), dtype=np.uint8)
        for frame, row in zip(container.decode(video=0), rows, strict=True):
            if round(frame.pts * frame.time_base / TIME_BASE) != row["pts_us"]:
                raise ValueError("display replay did not preserve the capture PTS")
            if row["stage"]:
                last = frame.to_ndarray(format="rgb24")
            writer.write(last, row["pts_us"])


def _observe(video, backend, config, trace, output):
    media = output / "live"
    hello = make_hello(config, backend, None, video)
    encoder, decoder = backend.create_encoder(), backend.create_decoder(isolated=True)
    progressive_video = media / "reconstruction.nut"
    try:
        warmup = warm_live(backend, video, encoder, decoder)
        scheduler = scheduler_for(config, None, None, hello=hello)
        with VideoWriter(progressive_video, video.width, video.height, video.fps, uncompressed=True) as writer:
            log = Simulation(config, hello, backend, scheduler, trace, None, video, writer.write,
                             encoder=encoder, decoder=decoder).run()
        log.update(warmup=warmup, trace={"time_seconds": trace.times, "mbps": trace.mbps})
        write_json(media / "simulation.json", log)
    finally:
        encoder.close()
        decoder.close()
    atomic = atomic_playback(log, float(video.fps))
    atomic_log = output / "atomic.json"
    write_json(atomic_log, atomic)
    atomic_video = output / "atomic.nut"
    _atomic_video(video, atomic["playback"], progressive_video, atomic_video)
    scores = {}
    for mode, path, receipt in (("progressive", progressive_video, media / "simulation.json"),
                                ("atomic", atomic_video, atomic_log)):
        scores[mode] = evaluate_reconstruction(video, path, receipt, output / mode, device="cuda:0", perceptual=True)
    return {"source_sha256": video.metadata["frames_sha256"],
            "forward_schedule_sha256": cache_key({"events": log["sender_events"]}),
            "forward_application_bytes_each": log["sender"]["forward_application_bytes"],
            "reverse_application_bytes_each": log["sender"]["reverse_application_bytes"],
            "frames": log["frames"], "saved_frames": atomic["frame_drops"] - log["frame_drops"],
            "same_decode_and_reference_events": True, "display": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--backend", choices=("pht_ld", "pht_hts"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if read_prepared_metadata(args.prepared)["split"] != "train":
        raise ValueError("use the calibration cohort for the availability diagnostic")
    video = read_prepared(args.prepared)
    plan = yaml.safe_load(args.plan.read_bytes())["calibration_availability"]
    config = set_config(load_config(None), codec={"backend": args.backend, "checkpoint": args.checkpoint},
                        network={"rtt_ms": plan["rtt_ms"], "initial_estimate_mbps": plan["initial_estimate_mbps"]},
                        streaming={"mode": "live", "policy": "prefix_only", "qp": plan["qp"],
                                   "delay_ms": plan["delay_ms"][args.backend]}, seed=plan["seed"])
    _seed(config.seed)
    backend = build_backend(config.codec)
    for name, values in plan["traces"].items():
        observation = _observe(video, backend, config, BandwidthTrace(*values), args.output / name)
        write_json(args.output / name / "comparison.json", observation)


if __name__ == "__main__":
    main()
