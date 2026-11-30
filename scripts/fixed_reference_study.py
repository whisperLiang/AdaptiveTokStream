"""Measure Ordered prefixes with fixed official history and a closed reference loop."""

import argparse
from pathlib import Path

import torch

from adaptivetokstream.backends.registry import BackendConfig, build_backend
from adaptivetokstream.backends.upstream import (
    MAIN,
    checkout,
    read_json,
    upstream_import,
    verify_hash,
)
from adaptivetokstream.cli import _seed
from adaptivetokstream.experiments import verify_source_metadata
from adaptivetokstream.media import read_prepared, read_prepared_metadata, write_json
from adaptivetokstream.metrics import QualityMetrics, aggregate_quality
from adaptivetokstream.profiling import write_csv


class Score:
    def __init__(self, color):
        self.color = color
        self.metrics = QualityMetrics("cuda:0")

    def score(self, original, decoded):
        pixels = self.color.ycbcr2rgb(torch.cat(decoded)[..., :1080, :1920] + 0.5)
        return self.metrics.frames(original, pixels)


def measure(args):
    verify_source_metadata(read_prepared_metadata(args.prepared), "historical")
    video = read_prepared(args.prepared)
    _seed(args.seed)
    backend = build_backend(BackendConfig(args.backend, "a3", checkpoint=args.checkpoint))
    family = args.backend.removeprefix("pht_")
    locks = read_json(checkout("adaptok") / "configs/baselines/dcvc_uf.json")["weights"]
    native_hashes = [verify_hash(args.native / locks[key]["filename"], locks[key]["sha256"])
                     for key in ("intra", family)]
    study = upstream_import("experiments.pht_tok.study")
    experiment = upstream_import("experiments.pht_tok.ablation_eval")
    color = upstream_import("third_party.DCVC.src.utils.transforms")
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        rgb = torch.from_numpy(video.frames).cuda().float().div_(255)
        sample = study.Source(video.metadata["video"], float(video.fps), rgb,
                              color.rgb2ycbcr(rgb).half() - 0.5)
        quality = Score(color)
        result, raw = [], []
        for regime, fixed in (("fixed_official", True), ("closed_loop", False)):
            rows, _ = experiment.evaluate_progressive_method(
                backend.weights, args.native, "a3", family, backend.capabilities.layers,
                backend.capabilities.reference_stage, [sample], [32], quality,
                fixed_official_ref=fixed)
            raw.extend(dict(row, reference_history=regime) for row in rows)
            result.extend(aggregate(rows, regime, video))
    write_csv(args.output / "comparison.csv", result)
    write_json(args.output / "units.json", {"source_sha256": video.metadata["frames_sha256"],
                                            "native_checkpoint_hashes": native_hashes,
                                            "codec_downstream": backend.identity.bitstream_config,
                                            "native_upstream_commit": MAIN, "rows": raw})


def aggregate(rows, reference, video):
    for stage in sorted({row["stage"] for row in rows}):
        sample = [row for row in rows if row["stage"] == stage]
        frames = [q for row in sample for q in row["frame_metrics"]]
        size = sum(row["bytes"] for row in sample)
        yield {"reference_history": reference, "stage": stage, "frames": len(frames),
               "bytes": size, "mbps": 8 * size / (len(frames) / float(video.fps)) / 1e6,
               **aggregate_quality(frames)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("pht_ld", "pht_hts"), required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--native", type=Path, required=True)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=272026)
    measure(p.parse_args())


if __name__ == "__main__":
    main()
