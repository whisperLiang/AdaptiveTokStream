"""Large-scale training of SF-AdapTok on the full CPAT-Scale HD/1080p corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class NVMeVideoCropDataset(Dataset):
    """Stream random spatio-temporal crops directly from disk without buffering frames in RAM."""

    def __init__(
        self,
        runs: list[dict],
        frames: int,
        crop_h: int,
        crop_w: int,
        num_samples: int,
    ) -> None:
        self.runs = [
            r for r in runs
            if r["num_frames"] >= frames and r["height"] >= crop_h and r["width"] >= crop_w
        ]
        if not self.runs:
            raise RuntimeError(f"No runs eligible for ({frames}, {crop_h}, {crop_w})")
        self.frames = frames
        self.crop_h = crop_h
        self.crop_w = crop_w
        self.num_samples = num_samples

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tensor:
        run = self.runs[random.randrange(len(self.runs))]
        paths = run["frame_paths"]
        t_off = random.randrange(len(paths) - self.frames + 1)
        h, w = int(run["height"]), int(run["width"])
        y0 = 0 if h == self.crop_h else random.randrange(h - self.crop_h + 1)
        x0 = 0 if w == self.crop_w else random.randrange(w - self.crop_w + 1)
        flip = random.random() < 0.5

        seq = np.empty((3, self.frames, self.crop_h, self.crop_w), dtype=np.uint8)
        for i in range(self.frames):
            bgr = cv2.imread(paths[t_off + i], cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"Failed to read frame {paths[t_off + i]}")
            crop = bgr[y0 : y0 + self.crop_h, x0 : x0 + self.crop_w, ::-1]
            if flip:
                crop = crop[:, ::-1, :]
            seq[:, i] = np.transpose(crop, (2, 0, 1))
        return torch.from_numpy(seq)


def _seed_worker(worker_id: int, base_seed: int) -> None:
    s = base_seed + worker_id
    random.seed(s)
    np.random.seed(s)


def _make_loader(
    runs: list[dict],
    batch_size: int,
    frames: int,
    crop_h: int,
    crop_w: int,
    steps: int,
    num_workers: int,
    seed: int,
) -> DataLoader:
    ds = NVMeVideoCropDataset(runs, frames, crop_h, crop_w, steps * batch_size)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
        worker_init_fn=lambda wid: _seed_worker(wid, seed),
    )


def _set_group_lrs(optimizer: torch.optim.Optimizer, base_lrs: tuple[float, float], mult: float) -> None:
    for group, b_lr in zip(optimizer.param_groups, base_lrs, strict=True):
        group["lr"] = b_lr * mult


def _arguments() -> argparse.Namespace:
    default_cpat = Path(os.environ.get("CPAT_ROOT", str(Path.home() / "CP-AdapTok")))
    default_pretrained = (
        default_cpat
        / "checkpoints/original_adaptok_official/c514b22615a140c06f4c9792e93cbef9e5c79f32/model.safetensors"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sf-root", type=Path, default=ROOT / "third_party/CP-AdapTok-sf")
    parser.add_argument("--manifest", type=Path, default=ROOT / "artifacts/scale_data/scale_manifest.json")
    parser.add_argument("--pretrained-foundation", type=Path, default=default_pretrained)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/weights/sf_adaptok_scale_7k")
    parser.add_argument("--stage1-steps", type=int, default=4800)
    parser.add_argument("--stage2-steps", type=int, default=2000)
    parser.add_argument("--scorer-steps", type=int, default=300)
    parser.add_argument("--freeze-foundation-steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--lr-new", type=float, default=9.0e-4)
    parser.add_argument("--lr-foundation", type=float, default=1.0e-4)
    parser.add_argument("--lpips-weight", type=float, default=0.85)
    parser.add_argument("--gan-start-step", type=int, default=800)
    parser.add_argument("--gan-weight", type=float, default=0.06)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    sf_root = args.sf_root.resolve()
    if str(sf_root) not in sys.path:
        sys.path.insert(0, str(sf_root))

    import lpips
    from sf_adaptok import SFAdapTok, SFAdapTokConfig
    from sf_adaptok.adversarial import LeCamEMA, PatchVideoDiscriminator
    from sf_adaptok.losses import SFProgressiveLoss, calibrate_sf_scorer_step, sf_train_step

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)

    manifest = json.loads(args.manifest.read_text())
    if manifest["disjoint_verification"]["overlap_count"] != 0:
        raise RuntimeError("Scale manifest failed disjointness audit")

    runs = manifest["runs"]
    runs_1080p = [r for r in runs if r["width"] == 1920 and r["height"] == 1080]
    total_frames = sum(r["num_frames"] for r in runs)
    frames_1080p = sum(r["num_frames"] for r in runs_1080p)
    print(
        f"[SF-AdapTok:full_scale] Loaded manifest: {len(runs)} runs ({total_frames} frames; "
        f"{len(runs_1080p)} runs / {frames_1080p} frames at 1920x1080)",
        flush=True,
    )

    cfg = SFAdapTokConfig.from_yaml(sf_root / "configs/sf_adaptok_1080p.yaml")
    cfg = replace(cfg, pretrained_checkpoint=str(args.pretrained_foundation.resolve()))
    model = SFAdapTok(cfg, load_pretrained=True).cuda()

    criterion_s1 = SFProgressiveLoss(lpips_weight=args.lpips_weight, lpips_net="both", lpips_max_side=512).cuda()
    criterion_s2 = SFProgressiveLoss(
        lpips_weight=args.lpips_weight * 1.10, lpips_net="both", lpips_max_side=1920, lpips_crop_size=640
    ).cuda()
    disc = PatchVideoDiscriminator(base_ch=48, multiscale=True).cuda()
    lecam = LeCamEMA(decay=0.99).cuda()

    found_ids = {id(p) for p in model.foundation.parameters()}
    found_params = [p for p in model.foundation.parameters() if p.requires_grad]
    new_params = [p for p in model.parameters() if p.requires_grad and id(p) not in found_ids]
    base_lrs = (args.lr_new, args.lr_foundation)
    optimizer = torch.optim.AdamW(
        [
            {"params": new_params, "lr": args.lr_new, "weight_decay": 0.01},
            {"params": found_params, "lr": args.lr_foundation, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.95),
        fused=True,
    )
    d_optimizer = torch.optim.AdamW(disc.parameters(), lr=2.5e-4, betas=(0.5, 0.9), fused=True)

    args.output.mkdir(parents=True, exist_ok=True)
    rng_tier = random.Random(args.seed + 1)
    rows: list[dict] = []
    total_steps = args.stage1_steps + args.stage2_steps

    # Stage 1 loaders
    s1_even_steps = args.stage1_steps // 2
    s1_odd_steps = args.stage1_steps - s1_even_steps
    s1_odd_loader = iter(_make_loader(runs, args.batch_size, 4, 384, 512, s1_odd_steps, args.num_workers, args.seed + 10))
    s1_even_loader = iter(
        _make_loader(runs, max(1, args.batch_size - 1), 8, 384, 512, s1_even_steps, args.num_workers, args.seed + 20)
    )

    torch.cuda.synchronize()
    t_start = perf_counter()
    model.train()
    model.set_grad_checkpointing(False)

    for s in range(1, args.stage1_steps + 1):
        cosine = 0.5 * (1.0 + math.cos(math.pi * (s - 1) / max(1, total_steps)))
        _set_group_lrs(optimizer, base_lrs, 0.12 + 0.88 * cosine)
        if s <= args.freeze_foundation_steps:
            optimizer.param_groups[1]["lr"] = 0.0

        u8_clip = next(s1_even_loader if (s % 2 == 0) else s1_odd_loader)
        clip = u8_clip.cuda(non_blocking=True).to(torch.float32).div_(255.0)
        gan_w = (
            args.gan_weight * min(1.0, (s - args.gan_start_step) / 400.0)
            if s > args.gan_start_step
            else 0.0
        )
        diag = s % args.log_every == 0 or s == 1 or s == args.stage1_steps
        res = sf_train_step(
            model, criterion_s1, optimizer, clip,
            step=s, rng=rng_tier,
            discriminator=disc if gan_w > 0 else None,
            d_optimizer=d_optimizer if gan_w > 0 else None,
            lecam=lecam if gan_w > 0 else None,
            gan_weight=gan_w, diagnostics=diag,
        )
        if not math.isfinite(res.loss):
            raise RuntimeError(f"Non-finite Stage 1 loss at step {s}: {res.loss}")
        if diag:
            elapsed = perf_counter() - t_start
            row = {
                "phase": "stage1",
                "step": s,
                "loss": res.loss,
                "d_loss": res.d_loss,
                "grad_norm": res.grad_norm,
                "mean_tokens": res.mean_tokens,
                "min_unique_codes": list(res.min_unique_codes),
                "elapsed_s": elapsed,
            }
            rows.append(row)
            print(
                f"[S1 {s:4d}/{args.stage1_steps}] g_loss={res.loss:.4f} d_loss={res.d_loss:.4f} "
                f"grad={res.grad_norm:.3f} codes={list(res.min_unique_codes)} ({elapsed:.0f}s)",
                flush=True,
            )

    del s1_odd_loader, s1_even_loader
    torch.save(model.state_dict(), args.output / "sf-adaptok-after-s1.pt")

    # Stage 2 loaders
    s2_even_steps = args.stage2_steps // 2
    s2_odd_steps = args.stage2_steps - s2_even_steps
    s2_1080_loader = iter(_make_loader(runs_1080p, 1, 4, 1080, 1920, s2_even_steps, max(2, args.num_workers // 2), args.seed + 30))
    s2_crop_loader = iter(_make_loader(runs, 2, 8, 512, 768, s2_odd_steps, max(2, args.num_workers // 2), args.seed + 40))

    model.set_grad_checkpointing(True)
    for s2 in range(1, args.stage2_steps + 1):
        g_step = args.stage1_steps + s2
        cosine = 0.5 * (1.0 + math.cos(math.pi * (g_step - 1) / max(1, total_steps)))
        _set_group_lrs(optimizer, base_lrs, 0.08 + 0.55 * cosine)

        u8_clip = next(s2_1080_loader if (s2 % 2 == 0) else s2_crop_loader)
        clip = u8_clip.cuda(non_blocking=True).to(torch.float32).div_(255.0)
        diag = s2 % args.log_every == 0 or s2 == args.stage2_steps
        res = sf_train_step(
            model, criterion_s2, optimizer, clip,
            step=g_step, rng=rng_tier,
            discriminator=disc, d_optimizer=d_optimizer, lecam=lecam,
            gan_weight=args.gan_weight, diagnostics=diag,
        )
        if not math.isfinite(res.loss):
            raise RuntimeError(f"Non-finite Stage 2 loss at step {g_step}: {res.loss}")
        if diag:
            elapsed = perf_counter() - t_start
            row = {
                "phase": "stage2",
                "step": g_step,
                "loss": res.loss,
                "d_loss": res.d_loss,
                "grad_norm": res.grad_norm,
                "mean_tokens": res.mean_tokens,
                "min_unique_codes": list(res.min_unique_codes),
                "elapsed_s": elapsed,
            }
            rows.append(row)
            print(
                f"[S2 {s2:4d}/{args.stage2_steps}] g_loss={res.loss:.4f} d_loss={res.d_loss:.4f} "
                f"grad={res.grad_norm:.3f} codes={list(res.min_unique_codes)} ({elapsed:.0f}s)",
                flush=True,
            )

    del s2_1080_loader, s2_crop_loader

    # Stage 3: Scorer calibration
    model.eval()
    model.set_grad_checkpointing(False)
    model.requires_grad_(False)
    model.scorer.requires_grad_(True)
    model.scorer.train()
    spatial_lpips = lpips.LPIPS(net="alex", spatial=True, verbose=False).cuda().eval().requires_grad_(False)
    scorer_opt = torch.optim.AdamW(model.scorer.parameters(), lr=1.5e-3, weight_decay=1e-4)
    s3_loader = iter(_make_loader(runs_1080p, 1, 8, 1080, 1920, args.scorer_steps, 4, args.seed + 50))
    scorer_losses: list[float] = []
    for sc in range(1, args.scorer_steps + 1):
        clip = next(s3_loader).cuda(non_blocking=True).to(torch.float32).div_(255.0)
        sl = calibrate_sf_scorer_step(model, scorer_opt, clip, spatial_lpips=spatial_lpips)
        scorer_losses.append(sl)
        if sc % 50 == 0 or sc == args.scorer_steps:
            print(f"[Scorer {sc:3d}/{args.scorer_steps}] loss={sl:.5f}", flush=True)

    model.eval()
    ckpt_out = args.output / "sf-adaptok.pt"
    torch.save(model.state_dict(), ckpt_out)
    ckpt_sha = _sha256_file(ckpt_out)
    unsealed_meta = {
        "schema_version": 1,
        "method": "SF-AdapTok",
        "sealed": False,
        "sha256": ckpt_sha,
        "corpus_mode": "full_scale",
    }
    (args.output / "custom_unsealed.json").write_text(json.dumps(unsealed_meta, indent=2))
    summary = {
        "config": asdict(cfg),
        "corpus_mode": "full_scale",
        "checkpoint_sha256": ckpt_sha,
        "total_train_runs": len(runs),
        "total_train_frames": total_frames,
        "native_1080p_runs": len(runs_1080p),
        "native_1080p_frames": frames_1080p,
        "stage1_steps": args.stage1_steps,
        "stage2_steps": args.stage2_steps,
        "scorer_steps": args.scorer_steps,
        "final_scorer_loss": scorer_losses[-1] if scorer_losses else None,
        "total_elapsed_s": perf_counter() - t_start,
        "history": rows,
    }
    (args.output / "training.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved {ckpt_out} (sha256={ckpt_sha[:12]}...) in {summary['total_elapsed_s']:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
