"""B5: Swift (NSDI 2022) 3-layer residual neural codec trainer & VOD ABR evaluator.

Implements Swift's layered residual architecture (Base layer + 2 residual enhancement
layers with binary STE quantization and zlib-compressed bitstreams) in modern PyTorch 2.x,
trained strictly on the Train calibration split (zero Validation/Test pixel access).
"""

from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from adaptivetokstream.media import PreparedVideo, read_prepared, write_json
from adaptivetokstream.metrics import QualityMetrics
from adaptivetokstream.network import BandwidthTrace
from adaptivetokstream.profiling import write_csv
from benchmarks.baselines.abr import SegmentManifest, SegmentRep, simulate_vod_abr
from benchmarks.portable_statistics import display_qoe


class _STEQuant(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output.clamp(-1.0, 1.0)


class _LayerAutoencoder(nn.Module):
    """Single Swift residual layer: 16x spatial downsampling -> binary latent -> reconstruction."""

    def __init__(self, bits: int = 24):
        super().__init__()
        self.bits = bits
        self.enc = nn.Sequential(
            nn.Conv2d(3, 64, 5, stride=2, padding=2), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 192, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(192, bits, 3, stride=2, padding=1), nn.Tanh(),
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(bits, 192, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(192, 128, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 3, 4, stride=2, padding=1),
        )

    def encode_bits(self, x: torch.Tensor) -> torch.Tensor:
        return _STEQuant.apply(self.enc(x))

    def decode_bits(self, b: torch.Tensor) -> torch.Tensor:
        return self.dec(b)


class SwiftLayeredCodec(nn.Module):
    """3-layer residual neural codec matching Swift (NSDI 2022) layered design."""

    def __init__(self, layer_bits: tuple[int, ...] = (16, 32, 48)):
        super().__init__()
        self.layer_bits = layer_bits
        self.layers = nn.ModuleList([_LayerAutoencoder(bits) for bits in layer_bits])

    def forward(self, x: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        residual = x
        recon = torch.zeros_like(x)
        recons: list[torch.Tensor] = []
        codes: list[torch.Tensor] = []
        for layer in self.layers:
            b = layer.encode_bits(residual)
            delta = layer.decode_bits(b)
            recon = recon + delta
            residual = x - recon.detach()
            recons.append(recon.clamp(0.0, 1.0))
            codes.append(b)
        return recons, codes


def _pad16(x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    _, _, h, w = x.shape
    ph = (16 - h % 16) % 16
    pw = (16 - w % 16) % 16
    return (F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x), h, w


def train_swift_codec(
    cal_root: Path,
    train_videos: list[str],
    ckpt_path: Path,
    *,
    steps: int = 1200,
    batch_size: int = 16,
    crop: int = 256,
    device: str = "cuda:0",
) -> Path:
    """Train 3-layer Swift residual codec strictly on Train split frames."""
    if ckpt_path.exists():
        return ckpt_path
    torch.manual_seed(272026)
    rng = np.random.default_rng(272026)
    clips = [read_prepared(cal_root / name).frames for name in train_videos]
    model = SwiftLayeredCodec((16, 32, 48)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-5)

    t0 = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        patches = []
        for _ in range(batch_size):
            clip = clips[int(rng.integers(0, len(clips)))]
            frame = clip[int(rng.integers(0, len(clip)))]
            _, h, w = frame.shape
            y0 = int(rng.integers(0, h - crop + 1))
            x0 = int(rng.integers(0, w - crop + 1))
            patches.append(frame[:, y0 : y0 + crop, x0 : x0 + crop])
        x = torch.from_numpy(np.stack(patches)).to(device=device, dtype=torch.float32).div_(255.0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            recons, _ = model(x)
            loss = sum(F.mse_loss(r, x) + 0.1 * F.l1_loss(r, x) for r in recons) / len(recons)
        loss.backward()
        opt.step()
        sched.step()
        if step % 300 == 0 or step == steps:
            print(f"[swift-train] step={step}/{steps} loss={loss.item():.5f} elapsed={time.perf_counter()-t0:.1f}s",
                  flush=True)

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "layer_bits": model.layer_bits,
        "train_videos": train_videos,
        "steps": steps,
    }, ckpt_path)
    return ckpt_path


def _pack_binary_bytes(code: torch.Tensor) -> int:
    bits = (code.detach().cpu().numpy() > 0).astype(np.uint8).ravel()
    return len(zlib.compress(np.packbits(bits).tobytes(), level=6))


@torch.inference_mode()
def build_swift_ladder(
    video: PreparedVideo,
    ckpt_path: Path,
    metrics: QualityMetrics,
    output: Path,
    *,
    segment_frames: int = 32,
    device: str = "cuda:0",
) -> list[SegmentManifest]:
    """Encode a video with trained Swift 3-layer codec and cache cumulative segment manifest."""
    manifest_path = output / "swift_ladder.json"
    if manifest_path.exists():
        data = json.loads(manifest_path.read_bytes())
        return [
            SegmentManifest(
                s["index"], s["duration_s"], s["frames"],
                tuple(SegmentRep(**r) for r in s["reps"]),
            )
            for s in data["segments"]
        ]
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = SwiftLayeredCodec(tuple(state["layer_bits"])).to(device)
    model.load_state_dict(state["state_dict"])
    model.eval()

    fps = float(video.fps)
    n_layers = len(model.layer_bits)
    segments: list[SegmentManifest] = []
    for seg_idx, start in enumerate(range(0, len(video.frames), segment_frames)):
        chunk = video.frames[start : start + segment_frames]
        layer_bytes = [0] * n_layers
        layer_recons: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
        for frame in chunk:
            x = torch.from_numpy(frame).unsqueeze(0).to(device=device, dtype=torch.float32).div_(255.0)
            xp, h, w = _pad16(x)
            recons, codes = model(xp)
            cum = 0
            for lvl in range(n_layers):
                cum += _pack_binary_bytes(codes[lvl])
                layer_bytes[lvl] += cum
                rec = recons[lvl][0, :, :h, :w].mul(255.0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
                layer_recons[lvl].append(rec)
        reps: list[SegmentRep] = []
        for lvl in range(n_layers):
            rows = metrics.frames(chunk, np.stack(layer_recons[lvl]))
            psnr = float(np.mean([r["psnr"] for r in rows]))
            lpips = float(np.mean([r.get("lpips", 0.0) for r in rows]))
            dists = float(np.mean([r.get("dists", 0.0) for r in rows]))
            msssim = float(np.mean([r.get("ms_ssim", 0.0) for r in rows]))
            reps.append(SegmentRep(
                level=lvl, bytes=layer_bytes[lvl], psnr_db=psnr,
                lpips=lpips, dists=dists, ms_ssim=msssim, utility=psnr / 35.0 - 0.5 * lpips,
            ))
        segments.append(SegmentManifest(seg_idx, len(chunk) / fps, len(chunk), tuple(reps)))

    output.mkdir(parents=True, exist_ok=True)
    write_json(manifest_path, {
        "codec": "swift_3layer_residual",
        "checkpoint": str(ckpt_path),
        "segments": [
            {
                "index": s.index, "duration_s": s.duration_s, "frames": s.frames,
                "reps": [
                    {"level": r.level, "bytes": r.bytes, "psnr_db": r.psnr_db,
                     "lpips": r.lpips, "dists": r.dists, "ms_ssim": r.ms_ssim, "utility": r.utility}
                    for r in s.reps
                ],
            }
            for s in segments
        ],
    })
    return segments


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cal-root", type=Path, default=Path("artifacts/data/calibration"))
    parser.add_argument("--panel-dir", type=Path, default=Path("artifacts/paper/panel"))
    parser.add_argument("--qoe-cal", type=Path, required=True)
    parser.add_argument("--videos", type=Path, nargs="+", default=[
        Path("artifacts/data/long/soapbox"),
        Path("artifacts/data/long/dance-twirl"),
    ])
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    train_videos = ["car-turn", "surf", "train", "mallard-fly"]
    ckpt = train_swift_codec(args.cal_root, train_videos, args.output / "swift_3layer.pt", steps=args.steps)
    qoe_cal = json.loads(args.qoe_cal.read_bytes())
    panel = json.loads((args.panel_dir / "panel_manifest.json").read_bytes())
    traces = [(item["name"], Path(item["path"])) for item in panel["formal_20_traces"]]
    metrics = QualityMetrics("cuda:0", perceptual=True)

    rows: list[dict[str, Any]] = []
    for vpath in args.videos:
        video = read_prepared(vpath)
        segs = build_swift_ladder(video, ckpt, metrics, args.output / "ladders" / vpath.name)
        for tname, tpath in traces:
            trace = BandwidthTrace.from_swift(tpath, Path("third_party/swift"))
            res = simulate_vod_abr(segs, trace, strategy="grad", layered_delta=True)
            qoe = display_qoe(res, qoe_cal, qoe_cal["weights"])
            dq = res["actual_displayed_quality"]
            rows.append({
                "method": "B5_swift_3layer",
                "video": vpath.name,
                "trace": tname,
                "mode": "vod",
                "qoe": round(qoe, 4),
                "psnr_db": round(dq["pooled_psnr"], 3),
                "ms_ssim": round(dq["ms_ssim"], 4),
                "lpips": round(dq["lpips"], 4),
                "dists": round(dq["dists"], 4),
                "playback_fps": round(res["playback_fps"], 2),
                "miss_rate": 0.0,
                "freeze_ratio": round(res["freeze_ratio"], 4),
                "stall_s": round(res["stall_seconds"], 3),
                "forward_bytes": int(res["forward_bytes"]),
            })
    write_csv(args.output / "swift_vod_summary.csv", rows)
    agg = {
        "method": "B5_swift_3layer",
        "runs": len(rows),
        "qoe_mean": round(float(np.mean([r["qoe"] for r in rows])), 4),
        "qoe_median": round(float(np.median([r["qoe"] for r in rows])), 4),
        "psnr_mean": round(float(np.mean([r["psnr_db"] for r in rows])), 3),
        "ms_ssim_mean": round(float(np.mean([r["ms_ssim"] for r in rows])), 4),
        "lpips_mean": round(float(np.mean([r["lpips"] for r in rows])), 4),
        "fps_mean": round(float(np.mean([r["playback_fps"] for r in rows])), 2),
        "stall_mean_s": round(float(np.mean([r["stall_s"] for r in rows])), 3),
    }
    write_json(args.output / "swift_vod_aggregate.json", agg)
    print("SWIFT B5 AGGREGATE:", json.dumps(agg, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
