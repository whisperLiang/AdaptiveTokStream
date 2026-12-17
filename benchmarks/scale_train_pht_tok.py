"""Backbone-protected large-scale channel permutation & prefix training for PHT-Tok."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict
from functools import partial
from itertools import chain, islice
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import Tensor
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class ScaleCropDataset(Dataset):
    """Random spatio-temporal crop dataset backed by NVMe JPEG/PNG frames from scale_manifest."""

    def __init__(self, runs: list[dict], seq_len: int, patch_h: int, patch_w: int, steps_per_epoch: int) -> None:
        self.runs = [r for r in runs if r["num_frames"] >= seq_len]
        if not self.runs:
            raise RuntimeError(f"No scale runs with num_frames >= {seq_len}")
        self.seq_len = seq_len
        self.patch_h = patch_h
        self.patch_w = patch_w
        self.steps = steps_per_epoch

    def __len__(self) -> int:
        return self.steps

    def __getitem__(self, idx: int) -> Tensor:
        run = self.runs[random.randrange(len(self.runs))]
        paths = run["frame_paths"]
        start = random.randint(0, len(paths) - self.seq_len)
        flip = random.random() < 0.5

        first = cv2.imread(paths[start], cv2.IMREAD_COLOR)
        if first is None:
            raise RuntimeError(f"Failed to read {paths[start]}")
        first_rgb = first[:, :, ::-1]
        h, w, _ = first_rgb.shape
        y0 = random.randint(0, max(0, h - self.patch_h))
        x0 = random.randint(0, max(0, w - self.patch_w))

        crops = []
        for offset in range(self.seq_len):
            arr = first_rgb if offset == 0 else cv2.imread(paths[start + offset], cv2.IMREAD_COLOR)[:, :, ::-1]
            patch = arr[y0 : y0 + self.patch_h, x0 : x0 + self.patch_w]
            if patch.shape[0] < self.patch_h or patch.shape[1] < self.patch_w:
                pad_b = max(0, self.patch_h - patch.shape[0])
                pad_r = max(0, self.patch_w - patch.shape[1])
                patch = np.pad(patch, ((0, pad_b), (0, pad_r), (0, 0)), mode="edge")
            if flip:
                patch = patch[:, ::-1, :]
            crops.append(torch.from_numpy(np.ascontiguousarray(patch)).permute(2, 0, 1))
        return torch.stack(crops, dim=0)


def _select_diverse_1080p_clips(runs: list[dict], total_clips: int, frames_per_clip: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    eligible = [
        r for r in runs
        if r["width"] == 1920 and r["height"] == 1080 and r["num_frames"] >= frames_per_clip
    ]
    by_src: dict[str, list[dict]] = {}
    for r in eligible:
        by_src.setdefault(r["source"], []).append(r)
    for bucket in by_src.values():
        rng.shuffle(bucket)

    selected: list[dict] = []
    sources = sorted(by_src.keys())
    while len(selected) < total_clips and any(by_src.values()):
        for src in sources:
            if by_src[src] and len(selected) < total_clips:
                selected.append(by_src[src].pop())
    return selected


def _load_clip_tensor(run: dict, frames: int) -> Tensor:
    paths = run["frame_paths"]
    start = max(0, (len(paths) - frames) // 2)
    stack = []
    for p in paths[start : start + frames]:
        bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read {p}")
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        stack.append(torch.from_numpy(rgb).permute(2, 0, 1))
    return torch.stack(stack, dim=0).cuda(non_blocking=True).float().div_(255.0).contiguous(
        memory_format=torch.channels_last
    )


def _protected_phases(backend: str, steps: int) -> tuple:
    from experiments.pht_tok.train import TrainingPhase

    k_ref = 10 if backend == "ld" else 8
    return (
        TrainingPhase(
            "prefix-mod-only",
            max(200, steps),
            2.0e-4 if backend == "ld" else 3.0e-4,
            k_ref,
            24 if backend == "ld" else 3,
            6 if backend == "ld" else 2,
            patch_low=256,
            patch_high=384,
            joint=False,
            w_ref=0.35,
            w_full=0.10,
            tau=0.85,
            eta0=0.0,
        ),
    )


def _build_scale_ordered_init(
    base_weights: Path,
    backend: str,
    runs: list[dict],
    target: Path,
    *,
    num_clips: int,
    frames_per_clip: int,
    seed: int,
) -> dict:
    from experiments.pht_tok.checkpoints import write_checkpoint
    from experiments.pht_tok.permutation import permute_video_state_dict, rank_quadrant_channels
    from pht_tok.config import official_video_filename
    from third_party.DCVC.src.utils.common import get_state_dict, set_torch_env

    selected = _select_diverse_1080p_clips(runs, num_clips, frames_per_clip, seed)
    print(f"[PHT-Tok {backend}] Fitting channel permutation on {len(selected)} diverse 1080p clips...", flush=True)
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    t0 = time.time()
    try:
        set_torch_env()
        clips = [_load_clip_tensor(r, frames_per_clip) for r in selected]
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            permutation, summary = rank_quadrant_channels(base_weights, backend, clips)
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic)
        if workspace is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        else:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = workspace
    del clips
    torch.cuda.empty_cache()

    state = get_state_dict(base_weights / official_video_filename(backend))
    ordered = permute_video_state_dict(state, permutation, backend)
    write_checkpoint(target, lambda stream: torch.save({"state_dict": ordered}, stream))
    print(
        f"[PHT-Tok {backend}] Permutation completed on {summary['evaluated_p_units']} P-units "
        f"in {time.time() - t0:.1f}s.",
        flush=True,
    )
    return {
        "fit_runs": [r["run_id"] for r in selected],
        "fit_clip_count": len(selected),
        "permutation": summary,
    }


def _optimize_scale_phase(
    backend: str,
    phase,
    base_weights: Path,
    init_ckpt: Path,
    target: Path,
    runs: list[dict],
    *,
    seed: int,
    num_workers: int,
    log_every: int,
) -> dict:
    from experiments.pht_tok.train import (
        SmoothPrefixMod,
        attach_prefix_mod,
        build_prefix_weights_and_schedule,
        enforce_neutral_full_prefix_mod,
        forward_ordered_unit,
        save_video_checkpoint,
        seed_worker,
    )
    from pht_tok.config import CHECKPOINT_FILENAMES, NATIVE_FRAMES
    from third_party.DCVC.src.models.image_model import DMCI
    from third_party.DCVC.src.models.video_model_ht import DMC as HT
    from third_party.DCVC.src.models.video_model_ld import DMC as LD
    from third_party.DCVC.src.utils.common import (
        ModelStructure,
        get_state_dict,
        get_training_lambdas,
    )
    from third_party.DCVC.src.utils.transforms import rgb2ycbcr

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda")
    delay = NATIVE_FRAMES[backend]
    seq_len = 1 + phase.cascade_units * delay
    eligible_runs = [r for r in runs if r["num_frames"] >= seq_len]

    i_net = DMCI().to(device).eval().requires_grad_(False)
    i_net.load_state_dict(get_state_dict(base_weights / CHECKPOINT_FILENAMES["image"]), strict=True)

    p_net = LD() if backend == "ld" else HT(ModelStructure.HTS)
    init_sd = get_state_dict(init_ckpt)
    attach_prefix_mod(p_net, backend)
    for k in ("pht_prefix_bias", "pht_prefix_scale"):
        if k not in init_sd:
            init_sd[k] = getattr(p_net, k).detach().clone()
    p_net.load_state_dict(init_sd, strict=True)
    p_net.prefix_mod_helper = SmoothPrefixMod(p_net.pht_prefix_bias.detach(), p_net.pht_prefix_scale.detach())
    p_net = p_net.to(device).float().train()
    enforce_neutral_full_prefix_mod(p_net)

    p_net.requires_grad_(False)
    params = [p.requires_grad_(True) for p in p_net.prefix_mod_helper.parameters()]
    param_groups = [{"params": params, "lr": phase.lr, "weight_decay": 0.0}]
    optimizer = torch.optim.AdamW(param_groups)
    warmup = min(80, max(1, phase.steps // 10))

    def lr_scale(s: int) -> float:
        if s < warmup:
            return 0.2 + 0.8 * (s / warmup)
        prog = min(max(s - warmup, 0), max(phase.steps - warmup, 1)) / max(phase.steps - warmup, 1)
        return 0.08 + 0.46 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)

    all_lambdas = torch.tensor(get_training_lambdas([1.0, 768.0], 64), dtype=torch.float32, device=device)
    omega, weights_3, mid_cands, mid_probs, alphas, etas = build_prefix_weights_and_schedule(
        phase.layers, phase.k_ref, tau=phase.tau, w_ref=phase.w_ref, w_full=phase.w_full,
        eta0=phase.eta0, eta_pow=phase.eta_pow, eta_min_ratio=phase.eta_min_ratio,
    )
    omega = omega.to(device)
    rng = np.random.default_rng(seed)

    split_step = int(phase.steps * 0.65)
    high_batch_size = max(1, phase.batch_size // 2)
    ds_low = ScaleCropDataset(
        eligible_runs, seq_len, phase.patch_low, phase.patch_low, max(split_step, 1) * phase.batch_size
    )
    ds_high = ScaleCropDataset(
        eligible_runs, seq_len, phase.patch_high, phase.patch_high,
        max(phase.steps - split_step, 1) * high_batch_size,
    )
    loader_low = DataLoader(
        ds_low, batch_size=phase.batch_size, num_workers=num_workers, pin_memory=True, drop_last=True,
        worker_init_fn=partial(seed_worker, seed=seed), generator=torch.Generator().manual_seed(seed),
    )
    loader_high = DataLoader(
        ds_high, batch_size=high_batch_size, num_workers=num_workers, pin_memory=True, drop_last=True,
        worker_init_fn=partial(seed_worker, seed=seed + num_workers + 1),
        generator=torch.Generator().manual_seed(seed + 1),
    )

    history = []
    updates = 0
    t0 = time.time()
    n_mids = min(phase.num_mids, len(mid_cands))
    for step, batch in enumerate(chain(islice(loader_low, split_step), loader_high), 1):
        if step == split_step + 1 and phase.patch_high > 384:
            p_net.set_use_ckpt(True)
            torch.cuda.empty_cache()
        rgb_u8 = batch.to(device, non_blocking=True)
        bsz, total_t, _, h, w = rgb_u8.shape
        yuv = rgb2ycbcr(rgb_u8.view(-1, 3, h, w).float().div_(255.0)).view(bsz, total_t, 3, h, w) - 0.5

        qp = torch.randint(0, 64, (bsz,), device=device, dtype=torch.long)
        lambdas_q = all_lambdas.index_select(0, qp)
        with torch.no_grad():
            ref_frame = i_net.forward_one_frame(yuv[:, 0], qp, recon_only=True)

        p_net.clear_dpb()
        p_net.add_ref_feature_from_frame(ref_frame, apply_feature_adaptor=False)
        optimizer.zero_grad(set_to_none=True)
        chunk_losses: list[Tensor] = []
        step_stats: dict[str, float] = {}
        tbptt = max(1, phase.tbptt_chunk)
        for u_idx in range(phase.cascade_units):
            f_start = 1 + u_idx * delay
            x_unit = yuv[:, f_start : f_start + delay].reshape(bsz, 3 * delay, h, w)
            sampled = rng.choice(mid_cands, size=n_mids, replace=False, p=mid_probs)
            k_mids = sorted(int(x) for x in sampled)
            u_loss, u_stats = forward_ordered_unit(
                p_net, backend, x_unit, qp, lambdas_q,
                layers=phase.layers, k_ref=phase.k_ref, k_mids=k_mids,
                omega=omega, weights_3=weights_3, alphas=alphas,
                poc_idx=u_idx + 1, rgb_weight=phase.rgb_weight,
                lpips_net=None, etas=etas, mono_gamma=phase.mono_gamma,
            )
            chunk_losses.append(u_loss)
            for k, v in u_stats.items():
                step_stats[k] = step_stats.get(k, 0.0) + v / phase.cascade_units
            is_chunk_end = ((u_idx + 1) % tbptt == 0) or (u_idx + 1 == phase.cascade_units)
            if is_chunk_end:
                scaled_chunk_loss = torch.stack(chunk_losses).sum() / phase.cascade_units
                scaled_chunk_loss.backward()
                chunk_losses.clear()
                if u_idx + 1 < phase.cascade_units:
                    if p_net.ref_feature is not None:
                        p_net.ref_feature = p_net.ref_feature.detach()
                    if p_net.memory is not None:
                        p_net.memory = p_net.memory.detach()

        grad_norm = float(clip_grad_norm_(params, max_norm=0.3, error_if_nonfinite=False).item())
        if math.isfinite(grad_norm):
            optimizer.step()
            updates += 1
            enforce_neutral_full_prefix_mod(p_net)
        scheduler.step()

        if step == 1 or step % log_every == 0 or step == phase.steps:
            elapsed = time.time() - t0
            record = {
                "step": step,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "grad_norm": grad_norm,
                "elapsed_s": round(elapsed, 2),
                **{k: round(v, 6) for k, v in step_stats.items()},
            }
            history.append(record)
            print(
                f"[{phase.name} {backend}] step {step}/{phase.steps} "
                f"loss={record['loss']:.4f} bpp_ref={record['bpp_ref']:.4f} bpp_full={record['bpp_full']:.4f} "
                f"d_ref={record['d_ref']:.5f} d_mid={record['d_mid']:.5f} d_full={record['d_full']:.5f} "
                f"lp_mid={record['lp_mid']:.4f} lr={record['lr']:.2e} ({elapsed:.1f}s)",
                flush=True,
            )

    if not updates:
        raise RuntimeError(f"{backend}/{phase.name} completed without a finite optimizer update")
    save_video_checkpoint(p_net, target)
    return {
        "recipe": asdict(phase),
        "seed": seed,
        "optimizer_updates": updates,
        "eligible_runs": len(eligible_runs),
        "history": history,
    }


def _update_bundle_manifest(output: Path, base_weights: Path, backend: str, target_ckpt: Path, provenance: dict) -> None:
    from experiments.pht_tok.checkpoints import copy_checkpoint, directory_lock
    from pht_tok.config import CHECKPOINT_FILENAMES

    with directory_lock(output):
        img_name = CHECKPOINT_FILENAMES["image"]
        img_out = output / img_name
        if not img_out.is_file():
            copy_checkpoint(base_weights / img_name, img_out)
        video_out = output / CHECKPOINT_FILENAMES[backend]
        copy_checkpoint(target_ckpt, video_out)
        (output / f"provenance_{backend}.json").write_text(json.dumps(provenance, indent=2))

        manifest_path = output / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text())
        else:
            manifest = {
                "schema_version": 1,
                "method": "PHT-Tok",
                "sealed": False,
                "files": {
                    role: {"filename": fname, "sha256": None}
                    for role, fname in CHECKPOINT_FILENAMES.items()
                },
            }
        manifest["sealed"] = False
        manifest["files"]["image"] = {"filename": img_name, "sha256": _sha256_file(img_out)}
        manifest["files"][backend] = {"filename": CHECKPOINT_FILENAMES[backend], "sha256": _sha256_file(video_out)}
        manifest_path.write_text(json.dumps(manifest, indent=2))


def main() -> None:
    default_cpat = Path(os.environ.get("CPAT_ROOT", str(Path.home() / "CP-AdapTok")))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pht-root", type=Path, default=ROOT / "third_party/CP-AdapTok-pht-tok")
    parser.add_argument("--manifest", type=Path, default=ROOT / "artifacts/scale_data/scale_manifest.json")
    parser.add_argument("--base-weights", type=Path, default=default_cpat / "checkpoints")
    parser.add_argument("--backend", choices=("hts", "ld"), default="hts")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/weights/pht_tok_scale_protected")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "artifacts/weights/pht_tok_protected_work")
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--perm-clips", type=int, default=48)
    parser.add_argument("--perm-frames", type=int, default=17)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--log-every", type=int, default=100)
    args = parser.parse_args()

    pht_root = args.pht_root.resolve()
    if str(pht_root) not in sys.path:
        sys.path.insert(0, str(pht_root))

    from experiments.pht_tok.checkpoints import directory_lock, verify_base_weights

    os.environ.setdefault("SUMI_EXTENSION_DIR", str(args.base_weights.parent / ".build/pht-tok/dual/site"))
    ext_dir = os.environ["SUMI_EXTENSION_DIR"]
    if ext_dir not in sys.path:
        sys.path.insert(0, ext_dir)

    cv2.setNumThreads(1)
    manifest = json.loads(args.manifest.read_text())
    if manifest["disjoint_verification"]["overlap_count"] != 0:
        raise RuntimeError("Scale manifest failed disjointness audit")
    runs = manifest["runs"]

    base_hashes = verify_base_weights(args.base_weights, "image", args.backend)
    work = args.work_dir / args.backend
    with directory_lock(work):
        perm_ckpt = work / "ordered-latents.pth"
        perm_receipt = perm_ckpt.with_suffix(".json")
        if perm_ckpt.is_file() and perm_receipt.is_file():
            perm_meta = json.loads(perm_receipt.read_text())["metadata"]
            print(f"[PHT-Tok {args.backend}] Resuming from cached {perm_ckpt.name}", flush=True)
        else:
            perm_meta = _build_scale_ordered_init(
                args.base_weights, args.backend, runs, perm_ckpt,
                num_clips=args.perm_clips, frames_per_clip=args.perm_frames, seed=args.seed,
            )
            perm_receipt.write_text(json.dumps({
                "checkpoint_sha256": _sha256_file(perm_ckpt),
                "metadata": perm_meta,
            }, indent=2))

        prev_ckpt = perm_ckpt
        phase_records = [perm_meta]
        phases = _protected_phases(args.backend, args.steps)
        for phase in phases:
            out_ckpt = work / f"{phase.name}.pth"
            phase_seed = args.seed + phase.seed_offset
            meta = _optimize_scale_phase(
                args.backend, phase, args.base_weights, prev_ckpt, out_ckpt, runs,
                seed=phase_seed, num_workers=args.num_workers, log_every=args.log_every,
            )
            phase_records.append(meta)
            prev_ckpt = out_ckpt

        provenance = {
            "backend": args.backend,
            "recipe": "prefix_protected",
            "base_weights": base_hashes,
            "steps": args.steps,
            "scale_manifest_runs": manifest["total_runs"],
            "scale_manifest_frames": manifest["total_frames"],
            "checkpoint_sha256": _sha256_file(prev_ckpt),
            "phases": phase_records,
        }
        _update_bundle_manifest(args.output, args.base_weights, args.backend, prev_ckpt, provenance)
    print(f"Published scaled PHT-Tok-{args.backend} bundle to {args.output}.", flush=True)


if __name__ == "__main__":
    main()
