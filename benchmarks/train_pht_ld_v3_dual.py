"""Stage 2 teacher-anchored dual-k_ref (k_ref in {1, 5} & switching) training + DREC calibration."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from functools import partial
from itertools import chain, islice, pairwise
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
CPAT_ROOT = Path(os.environ.get("CP_ADAPTOK_ROOT", Path.home() / "CP-AdapTok"))
PHT_REPO = ROOT / "third_party/CP-AdapTok-pht-tok"
os.environ.setdefault("CP_ADAPTOK_DATA_ROOT", str(CPAT_ROOT / "data"))
if str(PHT_REPO) not in sys.path:
    sys.path.insert(0, str(PHT_REPO))

from common.artifacts import write_json
from experiments.pht_tok.train import (
    SmoothPrefixMod,
    attach_prefix_mod,
    build_stage_band_masks,
    enforce_neutral_full_prefix_mod,
    hybrid_distortion,
    save_video_checkpoint,
    seed_worker,
)
from pht_tok.config import CHECKPOINT_FILENAMES
from pht_tok.integrity import sha256_file
from third_party.DCVC.src.layers.layers import QuantFunc
from third_party.DCVC.src.models.image_model import DMCI
from third_party.DCVC.src.models.video_model_ld import DMC as LD
from third_party.DCVC.src.utils.common import get_state_dict
from third_party.DCVC.src.utils.transforms import rgb2ycbcr

from benchmarks.scale_train_pht_tok import ScaleCropDataset
from benchmarks.train_pht_ld_v2 import (
    _decode_with_prefix,
    _sample_qps,
    _y_grad_loss,
    calibrate_drec_bundle,
)

FROZEN_ENCODER_PREFIXES = ("encoder.", "hyper_encoder.", "y_prior_fusion.", "y_spatial_prior.")


@dataclass(frozen=True, slots=True)
class DualKRefL8Config:
    steps: int = 1200
    lr_decoder: float = 1.0e-5
    lr_recon: float = 5.0e-5
    lr_prefix: float = 3.0e-4
    cascade_units: int = 16
    tbptt_chunk: int = 4
    patch_low: int = 256
    patch_high: int = 384
    batch_size: int = 4
    w_s1: float = 0.35
    w_s5: float = 0.35
    w_mid: float = 0.15
    w_full: float = 0.15
    beta_feat_s1: float = 6.0
    beta_feat_s5: float = 6.0
    beta_feat_full: float = 6.0
    w_grad_y: float = 0.08
    rgb_weight: float = 0.45
    mono_gamma: float = 0.05
    train_decoder: bool = True


def _sample_rollout_schedule(units: int, rng: np.random.Generator) -> tuple[str, list[int]]:
    u = float(rng.random())
    if u < 0.35:
        return "k5", [5] * units
    if u < 0.70:
        sched = [5] * units
        n_bursts = int(rng.integers(1, 3))
        for _ in range(n_bursts):
            blen = int(rng.integers(2, min(7, units)))
            start = int(rng.integers(0, max(1, units - blen + 1)))
            for idx in range(start, min(units, start + blen)):
                sched[idx] = 1
        return "switch", sched
    return "k1", [1] * units


def _verify_frozen_encoder_parity(teacher_sd: dict[str, Tensor], init_sd: dict[str, Tensor]) -> None:
    checked = 0
    for key, t_val in teacher_sd.items():
        if not key.startswith(FROZEN_ENCODER_PREFIXES):
            continue
        if key not in init_sd:
            raise RuntimeError(f"Missing encoder parameter {key!r} in init checkpoint")
        diff = float((t_val.float() - init_sd[key].float()).abs().max().item())
        if diff != 0.0:
            raise RuntimeError(f"Frozen encoder mismatch on {key!r}: max_abs_diff={diff}")
        checked += 1
    if checked == 0:
        raise RuntimeError("No frozen encoder parameters verified")


def _forward_dual_kref_unit(
    p_net: Any,
    t_net: Any,
    x_unit: Tensor,
    qp: Tensor,
    unit_kref: int,
    k_mid: int,
    cfg: DualKRefL8Config,
) -> tuple[Tensor, dict[str, float]]:
    layers = 8
    bsz, _, _, _ = x_unit.shape
    device = x_unit.device

    q_encoder = p_net.index_select_dim0(p_net.q_encoder, qp)
    q_decoder = p_net.index_select_dim0(p_net.q_decoder, qp)
    q_feature = p_net.index_select_dim0(p_net.q_feature, qp)
    p_net.apply_feature_adaptor()

    y = p_net.encoder(x_unit, p_net.ctx, q_encoder)
    z = p_net.hyper_encoder(y)
    z_hat = QuantFunc.apply(z)
    common_params = p_net.res_prior_param_decoder(z_hat, p_net.memory, q_feature)

    q_enc, q_dec, scales, means_0 = p_net.separate_prior_video(common_params)
    y_scaled = y * q_enc
    _, ch_y, h16, w16 = y.shape
    native_masks, _, cum_masks = build_stage_band_masks(p_net, "ld", bsz, ch_y, h16, w16, layers, device)

    m0, m1 = native_masks
    _, y_q_0, y_hat_0, _ = p_net.process_with_mask(y_scaled, scales, means_0, m0)
    means_1 = p_net.y_spatial_prior(y_hat_0, common_params)
    _, y_q_1, _, _ = p_net.process_with_mask(y_scaled, scales, means_1, m1)
    y_q_eff = y_q_0 + y_q_1

    with torch.no_grad():
        t_net.ctx = p_net.ctx.detach()
        x_teacher, feat_teacher = _decode_with_prefix(
            t_net,
            y_q_eff.detach(),
            means_0.detach(),
            common_params.detach(),
            q_dec.detach(),
            q_decoder.detach(),
            qp,
            native_masks,
            cum_masks,
            stage=layers,
            layers=layers,
            use_prefix_mod=False,
        )
        d_teacher, _ = hybrid_distortion(p_net, x_unit, x_teacher, cfg.rgb_weight, None, 0.0)
        d_scale = (d_teacher.detach() + 2.0e-5).reciprocal()
        g_teacher = _y_grad_loss(x_unit, x_teacher).detach()
        g_scale = (g_teacher + 1.0e-3).reciprocal()
        feat_energy = feat_teacher.square().mean(dim=(1, 2, 3)) + 1.0e-4

    xh_s1, feat_s1 = _decode_with_prefix(
        p_net, y_q_eff, means_0, common_params, q_dec, q_decoder, qp, native_masks, cum_masks, 1, layers
    )
    xh_mid, _ = _decode_with_prefix(
        p_net, y_q_eff, means_0, common_params, q_dec, q_decoder, qp, native_masks, cum_masks, k_mid, layers
    )
    xh_s5, feat_s5 = _decode_with_prefix(
        p_net, y_q_eff, means_0, common_params, q_dec, q_decoder, qp, native_masks, cum_masks, 5, layers
    )
    xh_full, feat_full = _decode_with_prefix(
        p_net, y_q_eff, means_0, common_params, q_dec, q_decoder, qp, native_masks, cum_masks, layers, layers
    )

    feat_commit = feat_s5 if unit_kref == 5 else feat_s1
    p_net.set_ref_feature(feat_commit.detach(), reset_feature_memory=False)

    d_s1, _ = hybrid_distortion(p_net, x_unit, xh_s1, cfg.rgb_weight, None, 0.0)
    d_mid, _ = hybrid_distortion(p_net, x_unit, xh_mid, cfg.rgb_weight, None, 0.0)
    d_s5, _ = hybrid_distortion(p_net, x_unit, xh_s5, cfg.rgb_weight, None, 0.0)
    d_full, _ = hybrid_distortion(p_net, x_unit, xh_full, cfg.rgb_weight, None, 0.0)

    pixel_loss = d_scale * (
        cfg.w_s1 * d_s1 + cfg.w_s5 * d_s5 + cfg.w_mid * d_mid + cfg.w_full * d_full
    )
    grad_loss = g_scale * (
        cfg.w_s1 * _y_grad_loss(x_unit, xh_s1)
        + cfg.w_s5 * _y_grad_loss(x_unit, xh_s5)
        + cfg.w_mid * _y_grad_loss(x_unit, xh_mid)
        + cfg.w_full * _y_grad_loss(x_unit, xh_full)
    )
    f_s1_loss = (feat_s1 - feat_teacher).square().mean(dim=(1, 2, 3)) / feat_energy
    f_s5_loss = (feat_s5 - feat_teacher).square().mean(dim=(1, 2, 3)) / feat_energy
    f_full_loss = (feat_full - feat_teacher).square().mean(dim=(1, 2, 3)) / feat_energy

    ordered = sorted([(1, d_s1), (k_mid, d_mid), (5, d_s5), (layers, d_full)], key=lambda x: x[0])
    mono = torch.zeros_like(d_full)
    for (_, d_lo), (_, d_hi) in pairwise(ordered):
        mono = mono + F.relu(d_hi - d_lo)

    total = (
        pixel_loss
        + cfg.w_grad_y * grad_loss
        + cfg.beta_feat_s1 * f_s1_loss
        + cfg.beta_feat_s5 * f_s5_loss
        + cfg.beta_feat_full * f_full_loss
        + cfg.mono_gamma * d_scale * mono
    )
    loss = total.mean()
    stats = {
        "loss": float(loss.detach().item()),
        "rel_s1": float((d_s1 * d_scale).detach().mean().item()),
        "rel_s5": float((d_s5 * d_scale).detach().mean().item()),
        "rel_full": float((d_full * d_scale).detach().mean().item()),
        "f_s1": float(f_s1_loss.detach().mean().item()),
        "f_s5": float(f_s5_loss.detach().mean().item()),
        "f_full": float(f_full_loss.detach().mean().item()),
    }
    return loss, stats


def train_dual_kref_l8(
    cfg: DualKRefL8Config,
    manifest_path: Path,
    intra_ckpt: Path,
    teacher_ld_ckpt: Path,
    init_ld_ckpt: Path,
    target_ckpt: Path,
    *,
    seed: int,
    num_workers: int,
    log_every: int,
) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    manifest = json.loads(manifest_path.read_text())
    if manifest["disjoint_verification"]["overlap_count"] != 0:
        raise RuntimeError("Scale manifest failed disjointness audit!")
    runs = manifest["runs"]

    device = torch.device("cuda")
    seq_len = 1 + cfg.cascade_units
    eligible_runs = [r for r in runs if r["num_frames"] >= seq_len]

    i_net = DMCI().to(device).eval().requires_grad_(False)
    i_net.load_state_dict(get_state_dict(intra_ckpt), strict=True)

    teacher_sd = get_state_dict(teacher_ld_ckpt)
    init_sd = get_state_dict(init_ld_ckpt)
    _verify_frozen_encoder_parity(teacher_sd, init_sd)

    t_net = LD()
    attach_prefix_mod(t_net, "ld")
    for k in ("pht_prefix_bias", "pht_prefix_scale"):
        if k not in teacher_sd:
            teacher_sd[k] = getattr(t_net, k).detach().clone()
    t_net.load_state_dict(teacher_sd, strict=True)
    t_net = t_net.to(device).float().eval().requires_grad_(False)

    p_net = LD()
    attach_prefix_mod(p_net, "ld")
    for k in ("pht_prefix_bias", "pht_prefix_scale"):
        if k not in init_sd:
            init_sd[k] = getattr(p_net, k).detach().clone()
    p_net.load_state_dict(init_sd, strict=True)
    p_net.prefix_mod_helper = SmoothPrefixMod(p_net.pht_prefix_bias.detach(), p_net.pht_prefix_scale.detach())
    p_net = p_net.to(device).float().train()
    enforce_neutral_full_prefix_mod(p_net)

    p_net.requires_grad_(False)
    param_groups: list[dict[str, Any]] = [
        {
            "params": [p.requires_grad_(True) for p in p_net.prefix_mod_helper.parameters()],
            "lr": cfg.lr_prefix,
            "weight_decay": 0.0,
        }
    ]
    if cfg.train_decoder:
        dec_params = [p.requires_grad_(True) for n, p in p_net.named_parameters() if n.startswith("decoder.")]
        rec_params = [p.requires_grad_(True) for n, p in p_net.named_parameters() if n.startswith("recon_head.")]
        param_groups.append({"params": dec_params, "lr": cfg.lr_decoder, "weight_decay": 1.0e-6})
        param_groups.append({"params": rec_params, "lr": cfg.lr_recon, "weight_decay": 1.0e-6})
    params = [p for g in param_groups for p in g["params"]]
    optimizer = torch.optim.AdamW(param_groups)

    warmup = min(60, max(1, cfg.steps // 10))

    def lr_scale(s: int) -> float:
        if s < warmup:
            return 0.2 + 0.8 * (s / warmup)
        prog = min(max(s - warmup, 0), max(cfg.steps - warmup, 1)) / max(cfg.steps - warmup, 1)
        return 0.05 + 0.475 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)

    other_mids = [2, 3, 4]
    raw_other = np.array([1.0 / math.sqrt(k) for k in other_mids], dtype=np.float64)
    other_probs = (raw_other / raw_other.sum()).tolist()
    rng = np.random.default_rng(seed)

    split_step = int(cfg.steps * 0.65)
    high_bsz = max(1, cfg.batch_size // 2)
    ds_low = ScaleCropDataset(eligible_runs, seq_len, cfg.patch_low, cfg.patch_low, max(split_step, 1) * cfg.batch_size)
    ds_high = ScaleCropDataset(
        eligible_runs, seq_len, cfg.patch_high, cfg.patch_high, max(cfg.steps - split_step, 1) * high_bsz
    )
    loader_low = DataLoader(
        ds_low, batch_size=cfg.batch_size, num_workers=num_workers, pin_memory=True, drop_last=True,
        worker_init_fn=partial(seed_worker, seed=seed), generator=torch.Generator().manual_seed(seed),
    )
    loader_high = DataLoader(
        ds_high, batch_size=high_bsz, num_workers=num_workers, pin_memory=True, drop_last=True,
        worker_init_fn=partial(seed_worker, seed=seed + num_workers + 1), generator=torch.Generator().manual_seed(seed + 1),
    )

    history = []
    regime_counts = {"k5": 0, "switch": 0, "k1": 0}
    updates = 0
    t0 = time.time()
    for step, batch in enumerate(chain(islice(loader_low, split_step), loader_high), 1):
        rgb_u8 = batch.to(device, non_blocking=True)
        bsz, total_t, _, h, w = rgb_u8.shape
        yuv = rgb2ycbcr(rgb_u8.view(-1, 3, h, w).float().div_(255.0)).view(bsz, total_t, 3, h, w) - 0.5
        qp = _sample_qps(bsz, device, rng)
        regime, kref_schedule = _sample_rollout_schedule(cfg.cascade_units, rng)
        regime_counts[regime] += 1

        with torch.no_grad():
            ref_frame = i_net.forward_one_frame(yuv[:, 0], qp, recon_only=True)

        p_net.clear_dpb()
        p_net.add_ref_feature_from_frame(ref_frame, apply_feature_adaptor=False)
        optimizer.zero_grad(set_to_none=True)
        chunk_losses: list[Tensor] = []
        step_stats: dict[str, float] = {}
        tbptt = max(1, cfg.tbptt_chunk)

        for u_idx in range(cfg.cascade_units):
            x_unit = yuv[:, 1 + u_idx]
            k_mid = int(rng.choice(other_mids, p=other_probs))
            u_loss, u_stats = _forward_dual_kref_unit(
                p_net, t_net, x_unit, qp, kref_schedule[u_idx], k_mid, cfg
            )
            chunk_losses.append(u_loss)
            for k, v in u_stats.items():
                step_stats[k] = step_stats.get(k, 0.0) + v / cfg.cascade_units
            if ((u_idx + 1) % tbptt == 0) or (u_idx + 1 == cfg.cascade_units):
                (torch.stack(chunk_losses).sum() / cfg.cascade_units).backward()
                chunk_losses.clear()
                if u_idx + 1 < cfg.cascade_units:
                    if p_net.ref_feature is not None:
                        p_net.ref_feature = p_net.ref_feature.detach()
                    if p_net.memory is not None:
                        p_net.memory = p_net.memory.detach()

        grad_norm = float(clip_grad_norm_(params, max_norm=0.5, error_if_nonfinite=False).item())
        if math.isfinite(grad_norm):
            optimizer.step()
            updates += 1
            enforce_neutral_full_prefix_mod(p_net)
        else:
            raise RuntimeError(f"Non-finite grad_norm at step {step}")
        if not math.isfinite(step_stats["loss"]):
            raise RuntimeError(f"NaN/Inf loss at step {step}")
        scheduler.step()

        if step == 1 or step % log_every == 0 or step == cfg.steps:
            elapsed = time.time() - t0
            rec = {
                "step": step,
                "regime": regime,
                "lr_prefix": float(optimizer.param_groups[0]["lr"]),
                "grad_norm": round(grad_norm, 6),
                "elapsed_s": round(elapsed, 2),
                **{k: round(v, 6) for k, v in step_stats.items()},
            }
            history.append(rec)
            print(
                f"[dual-kref-l8] step {step}/{cfg.steps} reg={regime:6s} loss={rec['loss']:.4f} "
                f"rel_s1={rec['rel_s1']:.4f} rel_s5={rec['rel_s5']:.4f} rel_full={rec['rel_full']:.4f} "
                f"f_s1={rec['f_s1']:.4f} f_s5={rec['f_s5']:.4f} f_full={rec['f_full']:.4f} "
                f"lr={rec['lr_prefix']:.2e} ({elapsed:.1f}s)",
                flush=True,
            )

    if not updates:
        raise RuntimeError("No finite updates completed")
    target_ckpt.parent.mkdir(parents=True, exist_ok=True)
    save_video_checkpoint(p_net, target_ckpt)
    return {
        "recipe": asdict(cfg),
        "seed": seed,
        "optimizer_updates": updates,
        "regime_counts": regime_counts,
        "scale_manifest_runs": len(eligible_runs),
        "scale_manifest_frames": manifest["total_frames"],
        "disjoint_overlap_count": manifest["disjoint_verification"]["overlap_count"],
        "checkpoint_sha256": sha256_file(target_ckpt),
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "artifacts/scale_data/scale_manifest.json")
    parser.add_argument("--teacher-weights", type=Path, default=ROOT / "artifacts/weights/pht_tok_scale_protected")
    parser.add_argument("--init-weights", type=Path, default=ROOT / "artifacts/weights/pht_tok_ld_v2_joint")
    parser.add_argument("--official-ld", type=Path, default=CPAT_ROOT / "checkpoints/cvpr2026_video_ld.pth.tar")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/weights/pht_tok_ld_v3_dual")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "artifacts/weights/_work_pht_ld_v3_dual")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--lr-decoder", type=float, default=1.0e-5)
    parser.add_argument("--lr-recon", type=float, default=5.0e-5)
    parser.add_argument("--lr-prefix", type=float, default=3.0e-4)
    parser.add_argument("--calibrate-only", action="store_true")
    parser.add_argument("--seed", type=int, default=202614)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args()

    cfg = DualKRefL8Config(
        steps=args.steps,
        lr_decoder=args.lr_decoder,
        lr_recon=args.lr_recon,
        lr_prefix=args.lr_prefix,
    )
    intra_ckpt = args.init_weights / CHECKPOINT_FILENAMES["image"]
    teacher_ld = args.teacher_weights / CHECKPOINT_FILENAMES["ld"]
    init_ld = args.init_weights / CHECKPOINT_FILENAMES["ld"]
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    target_ckpt = work / "dual-kref-l8.pth.tar"

    if args.calibrate_only:
        rep = {"resumed_checkpoint": str(target_ckpt), "recipe": asdict(cfg)}
    else:
        rep = train_dual_kref_l8(
            cfg,
            args.manifest.resolve(),
            intra_ckpt,
            teacher_ld,
            init_ld,
            target_ckpt,
            seed=args.seed,
            num_workers=args.num_workers,
            log_every=args.log_every,
        )
    spec_sha = calibrate_drec_bundle(args.out.resolve(), intra_ckpt, target_ckpt, args.official_ld)
    provenance = {
        "backend": "ld",
        "recipe": "dual_kref_teacher_anchored_closed_loop_l8",
        "teacher_ld_sha256": sha256_file(teacher_ld),
        "init_ld_sha256": sha256_file(init_ld),
        "intra_sha256": sha256_file(intra_ckpt),
        "final_ld_sha256": sha256_file(args.out.resolve() / CHECKPOINT_FILENAMES["ld"]),
        "drec_spec_sha256": spec_sha,
        "training": rep,
    }
    write_json(args.out.resolve() / "provenance_ld.json", provenance)
    print("PHT_LD_V3_DUAL_TRAINING_AND_DREC_CALIBRATION_DONE", flush=True)


if __name__ == "__main__":
    main()
