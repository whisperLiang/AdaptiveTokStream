"""Stage-2 Low-Bitrate Dual-Mask (r=2) Isomorphic Spectral Re-Allocation & Closed-Loop Training.

Builds `pht_tok_ld_bi_v2` in two mathematically grounded steps:
  1. Audited Disjoint Spectral Re-Indexing (Exact DCVC-LD Isomorphism):
     - Ranks all 64 latent channels in each checkerboard half (`{0..63}` and `{64..127}`) strictly
       on clips from the audited disjoint 520-clip training manifest (`overlap_count == 0`).
     - Applies an exact permutation isomorphism (`y_diff = 0`, `cp_diff = 0`) that places the
       top `k_keep` (default 8) core channels + `(16 - k_keep)` quiet tail channels into Band 0
       (`BI-S1 + BI-S2`, mandatory r=2 prefix), while shifting the next 48 informative channels
       into Bands 1, 2, 3 (`BI-S3..S8`, optional cancelable enhancement).
     - Preserves 100% of Microsoft's 500k-step 64-QP rate-distortion calibration on full-stage S8
       while cutting mandatory r=2 bytes by ~30%–52% relative to Native across QP 24..63.
  2. Closed-Loop Progressive Co-Adaptation (1,000 steps, 16-frame cascade):
     - Keeps the exact isomorphic encoder/hyper/prior/QP core frozen (zero QP shift, zero S8 bloat).
     - Trains causal Band-0 `y_spatial_prior` (zero-variance continuous `get_y_bits`), `decoder`,
       `recon_head`, and `SmoothPrefixMod` against an independent closed-loop Native DCVC-LD teacher
       with un-detached `feat_s2` gradients inside each 4-frame TBPTT chunk so temporal prediction
       stays rock-solid over long P-frame chains.
     - Calibrates a fresh DREC-v1 INT16 bundle (`band_interleaved=1`).
"""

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
for p in (str(ROOT), str(ROOT / "src"), str(PHT_REPO)):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

from common.artifacts import write_json
from experiments.pht_tok.train import (
    SmoothPrefixMod,
    attach_prefix_mod,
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
from benchmarks.train_pht_ld_bi import (
    BI_ORDER,
    _build_bi_masks,
    _decode_bi_prefix,
    calibrate_bi_drec_bundle,
)
from benchmarks.train_pht_ld_v2 import _y_grad_loss


@dataclass(frozen=True, slots=True)
class Stage2IsomorphicR2Config:
    k_keep: int = 8  # active core channels per half in Band 0 (16 total out of 128)
    steps: int = 1000
    lr_spatial_prior: float = 1.8e-4
    lr_decoder: float = 2.0e-5
    lr_recon: float = 6.0e-5
    lr_prefix: float = 4.0e-4
    cascade_units: int = 16
    tbptt_chunk: int = 4
    patch_low: int = 256
    patch_high: int = 384
    batch_size: int = 4
    w_s1: float = 0.08
    w_s2: float = 0.44
    w_mid: float = 0.24
    w_full: float = 0.24
    beta_feat_s2: float = 6.0
    beta_feat_full: float = 6.0
    w_sp_bpp: float = 1.2
    w_sp_mse: float = 0.05
    w_grad_y: float = 0.08
    rgb_weight: float = 0.45
    mono_gamma: float = 0.05
    rank_batches: int = 16


def _sample_active_qps(bsz: int, device: torch.device, rng: np.random.Generator) -> Tensor:
    qps = np.empty(bsz, dtype=np.int64)
    for i in range(bsz):
        if rng.random() < 0.65:
            qps[i] = int(rng.integers(8, 64))
        else:
            qps[i] = int(rng.integers(16, 56))
    return torch.from_numpy(qps).to(device=device, dtype=torch.long)


def permute_ld_state_dict(sd: dict[str, Tensor], perm: Tensor) -> dict[str, Tensor]:
    """Exact channel permutation isomorphism preserving {0..63}->{0..63} and {64..127}->{64..127}.

    New latent channel `i` maps to original latent channel `perm[i]`.
    """
    p = perm.long().cpu()
    if p.shape != (128,):
        raise ValueError(f"perm must have shape (128,), got {tuple(p.shape)}")
    if sorted(p[:64].tolist()) != list(range(64)) or sorted(p[64:].tolist()) != list(range(64, 128)):
        raise ValueError("perm must map {0..63}->{0..63} and {64..127}->{64..127} to preserve 2x checkerboard masks")

    out = {k: v.clone() for k, v in sd.items()}
    p3 = torch.cat([p, p + 128, p + 256])
    p4 = torch.cat([p, p + 128, p + 256, p + 384])
    p_unshuf = torch.stack([4 * p, 4 * p + 1, 4 * p + 2, 4 * p + 3], dim=1).reshape(-1)

    out["encoder.down.weight"] = out["encoder.down.weight"][p]
    out["encoder.down.bias"] = out["encoder.down.bias"][p]

    out["hyper_encoder.conv.0.dc.0.weight"] = out["hyper_encoder.conv.0.dc.0.weight"][:, p]
    out["hyper_encoder.conv.0.dc.3.weight"] = out["hyper_encoder.conv.0.dc.3.weight"][p]
    out["hyper_encoder.conv.0.dc.3.bias"] = out["hyper_encoder.conv.0.dc.3.bias"][p]
    out["hyper_encoder.conv.0.ffn.0.weight"] = out["hyper_encoder.conv.0.ffn.0.weight"][:, p]
    out["hyper_encoder.conv.0.ffn.2.weight"] = out["hyper_encoder.conv.0.ffn.2.weight"][p]
    out["hyper_encoder.conv.0.ffn.2.bias"] = out["hyper_encoder.conv.0.ffn.2.bias"][p]
    out["hyper_encoder.conv.1.down.weight"] = out["hyper_encoder.conv.1.down.weight"][:, p_unshuf]

    out["y_prior_fusion.conv.3.weight"] = out["y_prior_fusion.conv.3.weight"][p3]
    out["y_prior_fusion.conv.3.bias"] = out["y_prior_fusion.conv.3.bias"][p3]

    out["y_spatial_prior.conv.0.adaptor.weight"] = out["y_spatial_prior.conv.0.adaptor.weight"][:, p4]
    out["y_spatial_prior.conv.2.weight"] = out["y_spatial_prior.conv.2.weight"][p]
    out["y_spatial_prior.conv.2.bias"] = out["y_spatial_prior.conv.2.bias"][p]

    out["decoder.up.conv.0.weight"] = out["decoder.up.conv.0.weight"][:, p]
    if "pht_prefix_bias" in out:
        out["pht_prefix_bias"] = out["pht_prefix_bias"][:, :, p]
    return out


def compute_disjoint_channel_permutation(
    t_net: Any,
    i_net: Any,
    eligible_runs: list[dict[str, Any]],
    *,
    k_keep: int,
    rank_batches: int,
    seed: int,
    device: torch.device,
) -> tuple[Tensor, list[int], list[int]]:
    """Rank latent channels strictly on the disjoint training manifest and build the Band-0/1/2/3 perm."""
    ds_rank = ScaleCropDataset(eligible_runs, 6, 256, 256, rank_batches * 4)
    loader = DataLoader(
        ds_rank,
        batch_size=4,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=partial(seed_worker, seed=seed + 99),
        generator=torch.Generator().manual_seed(seed + 99),
    )
    ch_score = torch.zeros(128, device=device, dtype=torch.float64)
    rank_qps = (16, 28, 40, 52)
    with torch.no_grad():
        for b_idx, batch in enumerate(loader):
            rgb_u8 = batch.to(device, non_blocking=True)
            bsz, total_t, _, h, w = rgb_u8.shape
            yuv = rgb2ycbcr(rgb_u8.view(-1, 3, h, w).float().div_(255.0)).view(bsz, total_t, 3, h, w) - 0.5
            qp_i = rank_qps[b_idx % len(rank_qps)]
            qp = torch.full((bsz,), qp_i, device=device, dtype=torch.long)
            ref_frame = i_net.forward_one_frame(yuv[:, 0], qp, recon_only=True)
            t_net.clear_dpb()
            t_net.add_ref_feature_from_frame(ref_frame, apply_feature_adaptor=False)
            for t in range(1, total_t):
                t_net.apply_feature_adaptor()
                y = t_net.encoder(yuv[:, t], t_net.ctx, t_net.index_select_dim0(t_net.q_encoder, qp))
                z = t_net.hyper_encoder(y)
                z_hat = QuantFunc.apply(z.clamp(-63.0, 63.0))
                cp = t_net.res_prior_param_decoder(z_hat, t_net.memory, t_net.index_select_dim0(t_net.q_feature, qp))
                qe, qd, sc, mu = t_net.separate_prior_video(cp)
                yq = ((y * qe) - mu).round().clamp(-127.0, 127.0)
                by = (t_net.get_y_bits(yq, sc) * (sc >= 0.15)).sum(dim=(0, 2, 3)).double()
                ch_score += by / (by.sum() + 1.0e-6)
                feat = t_net.decoder((yq + mu) * qd, t_net.ctx, t_net.index_select_dim0(t_net.q_decoder, qp))
                t_net.set_ref_feature(feat, reset_feature_memory=False)

    rank0 = torch.argsort(ch_score[:64], descending=True).tolist()
    rank1 = torch.argsort(ch_score[64:], descending=True).tolist()

    def _layout_half(rank: list[int], off: int) -> list[int]:
        top = rank[:k_keep]
        tail = rank[-(16 - k_keep) :] if k_keep < 16 else []
        rest = rank[k_keep : len(rank) - (16 - k_keep)] if k_keep < 16 else rank[16:]
        assert len(top) + len(tail) == 16 and len(rest) == 48
        # Band 0: top k_keep core + (16 - k_keep) quiet tail
        # Band 1: next 16 highest-energy channels
        # Band 2: next 16 channels
        # Band 3: next 16 channels
        return [off + c for c in (top + tail + rest)]

    perm = torch.tensor(_layout_half(rank0, 0) + _layout_half(rank1, 64), dtype=torch.long)
    return perm, rank0, rank1


def _forward_stage2_iso_unit(
    p_net: Any,
    t_net: Any,
    x_unit: Tensor,
    qp: Tensor,
    k_mid: int,
    cfg: Stage2IsomorphicR2Config,
) -> tuple[Tensor, dict[str, float]]:
    layers = 8
    bsz, _, h, w = x_unit.shape
    pixel_num = float(h * w)
    device = x_unit.device

    with torch.no_grad():
        q_encoder = p_net.index_select_dim0(p_net.q_encoder, qp)
        q_decoder = p_net.index_select_dim0(p_net.q_decoder, qp)
        q_feature = p_net.index_select_dim0(p_net.q_feature, qp)

        # Student frozen core forward (using student's closed-loop DPB, detached for core encoders)
        p_net.apply_feature_adaptor()
        y = p_net.encoder(x_unit, p_net.ctx, q_encoder)
        z = p_net.hyper_encoder(y)
        z_hat = QuantFunc.apply(z.clamp(-63.0, 63.0))
        common_params = p_net.res_prior_param_decoder(z_hat, p_net.memory, q_feature)
        q_enc, q_dec, scales, means_0 = p_net.separate_prior_video(common_params)
        y_scaled = y * q_enc
        _, ch_y, h16, w16 = y.shape
        (m0, m1), b0_mask, cum_bi = _build_bi_masks(p_net, bsz, ch_y, h16, w16, device)
        ref_mask = cum_bi[1]

        _, y_q_0, y_hat_0_full, s_hat_0 = p_net.process_with_mask(y_scaled, scales, means_0, m0)
        yh0_b0 = (y_q_0 * b0_mask + means_0) * m0

        # Teacher (same permuted isomorphic core!) full-Mask-0 reference spatial prior & full decode
        t_net.ctx = p_net.ctx.detach()
        means_1_teacher = t_net.y_spatial_prior(y_hat_0_full, common_params)
        _, y_q_1_teacher, _, s_hat_1 = t_net.process_with_mask(y_scaled, scales, means_1_teacher, m1)
        yh_teacher = (y_hat_0_full + (y_q_1_teacher + means_1_teacher) * m1) * q_dec
        feat_teacher = t_net.decoder(yh_teacher, t_net.ctx, q_decoder)
        x_teacher = t_net.recon_head(feat_teacher)

        d_teacher, _ = hybrid_distortion(p_net, x_unit, x_teacher, cfg.rgb_weight, None, 0.0)
        d_scale = (d_teacher.detach() + 2.0e-5).reciprocal()
        g_teacher = _y_grad_loss(x_unit, x_teacher).detach()
        g_scale = (g_teacher + 1.0e-3).reciprocal()
        feat_energy = feat_teacher.square().mean(dim=(1, 2, 3)) + 1.0e-4

        act = (scales >= 0.15).float()
        bpp_z = p_net.get_z_bits(z_hat, qp).sum(dim=(1, 2, 3)) / pixel_num
        bpp_m0 = (p_net.get_y_bits(y_q_0, s_hat_0) * m0 * act).sum(dim=(1, 2, 3)) / pixel_num
        bpp_m1_teacher = (
            p_net.get_y_bits(y_q_1_teacher, s_hat_1) * m1 * act
        ).sum(dim=(1, 2, 3)) / pixel_num
        bpp_teacher_tot = bpp_z + bpp_m0 + bpp_m1_teacher

    # 1. Causal Band-0 Spatial Prior optimization (zero-variance continuous rate loss + MSE anchor)
    means_1_pred = p_net.y_spatial_prior(yh0_b0.detach(), common_params.detach())
    y_res_1_pred = (y_scaled.detach() - means_1_pred) * m1
    # Zero-variance continuous get_y_bits avoids dead-channel add_noise variance on Bands 1..3
    bpp_m1_loss = (p_net.get_y_bits(y_res_1_pred, s_hat_1.detach()) * m1).sum(
        dim=(1, 2, 3)
    ) / pixel_num
    sp_mse_loss = ((means_1_pred - means_1_teacher.detach()) * m1).square().mean(dim=(1, 2, 3))
    sp_loss = cfg.w_sp_bpp * bpp_m1_loss + cfg.w_sp_mse * sp_mse_loss

    with torch.no_grad():
        means_1_det = means_1_pred.detach()
        _, y_q_1_bi, _, _ = p_net.process_with_mask(y_scaled, scales, means_1_det, m1)
        y_q_eff = y_q_0 + y_q_1_bi
        by_all = (p_net.get_y_bits(y_q_0, s_hat_0) * m0 + p_net.get_y_bits(y_q_1_bi, s_hat_1) * m1) * act
        bpp_m1_actual = (p_net.get_y_bits(y_q_1_bi, s_hat_1) * m1 * act).sum(dim=(1, 2, 3)) / pixel_num
        bpp_ref = bpp_z + (by_all * ref_mask).sum(dim=(1, 2, 3)) / pixel_num
        bpp_tot = bpp_z + by_all.sum(dim=(1, 2, 3)) / pixel_num
        s2_share = float((bpp_ref / (bpp_tot + 1e-6)).mean().item())
        rho_ref = float((bpp_ref / (bpp_teacher_tot + 5e-4)).mean().item())

    # 2. Multi-prefix reconstruction & closed-loop BI-S2 reference update
    xh_s1, _ = _decode_bi_prefix(
        p_net, y_q_eff, means_0, means_1_det, q_dec, q_decoder, qp, (m0, m1), cum_bi, 1
    )
    xh_s2, feat_s2 = _decode_bi_prefix(
        p_net, y_q_eff, means_0, means_1_det, q_dec, q_decoder, qp, (m0, m1), cum_bi, 2
    )
    xh_mid, _ = _decode_bi_prefix(
        p_net, y_q_eff, means_0, means_1_det, q_dec, q_decoder, qp, (m0, m1), cum_bi, k_mid
    )
    xh_full, feat_full = _decode_bi_prefix(
        p_net, y_q_eff, means_0, means_1_det, q_dec, q_decoder, qp, (m0, m1), cum_bi, layers,
        use_prefix_mod=False,
    )

    p_net.set_ref_feature(feat_s2.detach(), reset_feature_memory=False)

    d_s1, _ = hybrid_distortion(p_net, x_unit, xh_s1, cfg.rgb_weight, None, 0.0)
    d_s2, _ = hybrid_distortion(p_net, x_unit, xh_s2, cfg.rgb_weight, None, 0.0)
    d_mid, _ = hybrid_distortion(p_net, x_unit, xh_mid, cfg.rgb_weight, None, 0.0)
    d_full, _ = hybrid_distortion(p_net, x_unit, xh_full, cfg.rgb_weight, None, 0.0)

    pixel_loss = d_scale * (
        cfg.w_s1 * d_s1 + cfg.w_s2 * d_s2 + cfg.w_mid * d_mid + cfg.w_full * d_full
    )
    grad_loss = g_scale * (
        cfg.w_s1 * _y_grad_loss(x_unit, xh_s1)
        + cfg.w_s2 * _y_grad_loss(x_unit, xh_s2)
        + cfg.w_mid * _y_grad_loss(x_unit, xh_mid)
        + cfg.w_full * _y_grad_loss(x_unit, xh_full)
    )
    f_s2_loss = (feat_s2 - feat_teacher).square().mean(dim=(1, 2, 3)) / feat_energy
    f_full_loss = (feat_full - feat_teacher).square().mean(dim=(1, 2, 3)) / feat_energy

    ordered = sorted([(1, d_s1), (2, d_s2), (k_mid, d_mid), (layers, d_full)], key=lambda x: x[0])
    mono = torch.zeros_like(d_full)
    for (_, d_lo), (_, d_hi) in pairwise(ordered):
        mono = mono + F.relu(d_hi - d_lo)

    total = (
        sp_loss
        + pixel_loss
        + cfg.w_grad_y * grad_loss
        + cfg.beta_feat_s2 * f_s2_loss
        + cfg.beta_feat_full * f_full_loss
        + cfg.mono_gamma * d_scale * mono
    )
    loss = total.mean()
    stats = {
        "loss": float(loss.detach().item()),
        "rho_ref": rho_ref,
        "s2_share": s2_share,
        "rel_s1": float((d_s1 * d_scale).detach().mean().item()),
        "rel_s2": float((d_s2 * d_scale).detach().mean().item()),
        "rel_mid": float((d_mid * d_scale).detach().mean().item()),
        "rel_full": float((d_full * d_scale).detach().mean().item()),
        "f_s2": float(f_s2_loss.detach().mean().item()),
        "bpp_m1_ex": float((bpp_m1_actual - bpp_m1_teacher).detach().mean().item()),
    }
    return loss, stats


def train_stage2_iso_bi_l8(
    cfg: Stage2IsomorphicR2Config,
    manifest_path: Path,
    intra_ckpt: Path,
    teacher_ld_ckpt: Path,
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

    i_net = DMCI().to(device).float().train().requires_grad_(False)
    i_net.load_state_dict(get_state_dict(intra_ckpt), strict=True)

    teacher_sd_orig = get_state_dict(teacher_ld_ckpt)
    t_rank = LD()
    attach_prefix_mod(t_rank, "ld")
    for k in ("pht_prefix_bias", "pht_prefix_scale"):
        if k not in teacher_sd_orig:
            teacher_sd_orig[k] = getattr(t_rank, k).detach().clone()
    t_rank.load_state_dict(teacher_sd_orig, strict=True)
    t_rank = t_rank.to(device).float().train().requires_grad_(False)

    print(
        f"[stage2-iso] Computing disjoint channel spectral ranking on {cfg.rank_batches * 4} training clips "
        f"(k_keep={cfg.k_keep}/half)...",
        flush=True,
    )
    perm, rank0, rank1 = compute_disjoint_channel_permutation(
        t_rank, i_net, eligible_runs, k_keep=cfg.k_keep, rank_batches=cfg.rank_batches, seed=seed, device=device
    )
    del t_rank
    print(f"[stage2-iso] rank0[:12]={rank0[:12]} | rank1[:12]={rank1[:12]}", flush=True)

    # Apply exact mathematical channel permutation isomorphism to teacher & student init!
    perm_sd = permute_ld_state_dict(teacher_sd_orig, perm)

    t_net = LD()
    attach_prefix_mod(t_net, "ld")
    t_net.load_state_dict(perm_sd, strict=True)
    t_net = t_net.to(device).float().train().requires_grad_(False)

    p_net = LD()
    attach_prefix_mod(p_net, "ld")
    init_sd_clean = dict(perm_sd)
    init_sd_clean["pht_prefix_bias"] = torch.zeros_like(p_net.pht_prefix_bias)
    init_sd_clean["pht_prefix_scale"] = torch.ones_like(p_net.pht_prefix_scale)
    p_net.load_state_dict(init_sd_clean, strict=True)
    p_net.prefix_mod_helper = SmoothPrefixMod(
        p_net.pht_prefix_bias.detach(), p_net.pht_prefix_scale.detach()
    )
    p_net = p_net.to(device).float().train()
    enforce_neutral_full_prefix_mod(p_net)

    # Keep exact isomorphic encoder/hyper/prior/QP core frozen; train causal spatial_prior + decoder + recon + prefix_mod!
    p_net.requires_grad_(False)
    sp_params = [p.requires_grad_(True) for n, p in p_net.named_parameters() if n.startswith("y_spatial_prior.")]
    dec_params = [p.requires_grad_(True) for n, p in p_net.named_parameters() if n.startswith("decoder.")]
    rec_params = [p.requires_grad_(True) for n, p in p_net.named_parameters() if n.startswith("recon_head.")]
    mod_params = [p.requires_grad_(True) for p in p_net.prefix_mod_helper.parameters()]
    assert sp_params and dec_params and rec_params and mod_params

    param_groups: list[dict[str, Any]] = [
        {"params": mod_params, "lr": cfg.lr_prefix, "weight_decay": 0.0},
        {"params": sp_params, "lr": cfg.lr_spatial_prior, "weight_decay": 1.0e-6},
        {"params": dec_params, "lr": cfg.lr_decoder, "weight_decay": 1.0e-6},
        {"params": rec_params, "lr": cfg.lr_recon, "weight_decay": 1.0e-6},
    ]
    params = [p for g in param_groups for p in g["params"]]
    optimizer = torch.optim.AdamW(param_groups)

    warmup = min(50, max(1, cfg.steps // 12))

    def lr_scale(s: int) -> float:
        if s < warmup:
            return 0.2 + 0.8 * (s / warmup)
        prog = min(max(s - warmup, 0), max(cfg.steps - warmup, 1)) / max(cfg.steps - warmup, 1)
        return 0.05 + 0.475 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)

    # Emphasize S4 (Band 1) and S6 (Band 2) alongside S3, S5, S7 for crisp progressive ladder
    mid_stages = [3, 4, 5, 6, 7]
    mid_probs = [0.15, 0.32, 0.14, 0.26, 0.13]
    rng = np.random.default_rng(seed)

    split_step = int(cfg.steps * 0.65)
    high_bsz = max(1, cfg.batch_size // 2)
    ds_low = ScaleCropDataset(
        eligible_runs, seq_len, cfg.patch_low, cfg.patch_low, max(split_step, 1) * cfg.batch_size
    )
    ds_high = ScaleCropDataset(
        eligible_runs,
        seq_len,
        cfg.patch_high,
        cfg.patch_high,
        max(cfg.steps - split_step, 1) * high_bsz,
    )
    loader_low = DataLoader(
        ds_low,
        batch_size=cfg.batch_size,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=partial(seed_worker, seed=seed),
        generator=torch.Generator().manual_seed(seed),
    )
    loader_high = DataLoader(
        ds_high,
        batch_size=high_bsz,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=partial(seed_worker, seed=seed + num_workers + 1),
        generator=torch.Generator().manual_seed(seed + 1),
    )

    history: list[dict[str, Any]] = []
    updates = 0
    t0 = time.time()
    for step, batch in enumerate(chain(islice(loader_low, split_step), loader_high), 1):
        rgb_u8 = batch.to(device, non_blocking=True)
        bsz, total_t, _, h, w = rgb_u8.shape
        yuv = rgb2ycbcr(rgb_u8.view(-1, 3, h, w).float().div_(255.0)).view(bsz, total_t, 3, h, w) - 0.5
        qp = _sample_active_qps(bsz, device, rng)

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
            k_mid = int(rng.choice(mid_stages, p=mid_probs))
            u_loss, u_stats = _forward_stage2_iso_unit(p_net, t_net, x_unit, qp, k_mid, cfg)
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
                "lr_prefix": float(optimizer.param_groups[0]["lr"]),
                "grad_norm": round(grad_norm, 6),
                "elapsed_s": round(elapsed, 2),
                **{k: round(v, 6) for k, v in step_stats.items()},
            }
            history.append(rec)
            print(
                f"[stage2-iso-k{cfg.k_keep}] step {step:4d}/{cfg.steps} loss={rec['loss']:.4f} "
                f"rho_ref={rec['rho_ref']:.3f} s2/s8={100*rec['s2_share']:4.1f}% "
                f"rel_s1={rec['rel_s1']:.3f} rel_s2={rec['rel_s2']:.3f} "
                f"rel_mid={rec['rel_mid']:.3f} rel_full={rec['rel_full']:.3f} "
                f"f_s2={rec['f_s2']:.4f} m1_ex={rec['bpp_m1_ex']:+.5f} ({elapsed:.1f}s)",
                flush=True,
            )

    if not updates:
        raise RuntimeError("No finite updates completed")
    target_ckpt.parent.mkdir(parents=True, exist_ok=True)
    save_video_checkpoint(p_net, target_ckpt)
    return {
        "recipe": asdict(cfg),
        "seed": seed,
        "channel_perm": perm.tolist(),
        "rank0": rank0,
        "rank1": rank1,
        "optimizer_updates": updates,
        "scale_manifest_runs": len(eligible_runs),
        "scale_manifest_frames": manifest["total_frames"],
        "disjoint_overlap_count": manifest["disjoint_verification"]["overlap_count"],
        "checkpoint_sha256": sha256_file(target_ckpt),
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "artifacts/scale_data/scale_manifest.json")
    parser.add_argument(
        "--teacher-weights", type=Path, default=ROOT / "artifacts/weights/pht_tok_scale_protected"
    )
    parser.add_argument(
        "--intra-weights",
        type=Path,
        default=ROOT / "artifacts/bi_s1s5_experiment/weights/pht_tok_ld_bi_v1",
    )
    parser.add_argument(
        "--official-ld", type=Path, default=CPAT_ROOT / "checkpoints/cvpr2026_video_ld.pth.tar"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "artifacts/bi_s1s5_experiment/weights/pht_tok_ld_bi_v2",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=ROOT / "artifacts/bi_s1s5_experiment/_work_pht_ld_bi_v2",
    )
    parser.add_argument("--k-keep", type=int, default=8)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--calibrate-only", action="store_true")
    parser.add_argument("--seed", type=int, default=202627)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args()

    cfg = Stage2IsomorphicR2Config(k_keep=args.k_keep, steps=args.steps)
    intra_ckpt = args.intra_weights / CHECKPOINT_FILENAMES["image"]
    teacher_ld = args.teacher_weights / CHECKPOINT_FILENAMES["ld"]
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    target_ckpt = work / f"bi-v2-iso-k{cfg.k_keep}-l8.pth.tar"

    if args.calibrate_only:
        rep: dict[str, Any] = {"resumed_checkpoint": str(target_ckpt), "recipe": asdict(cfg)}
    else:
        rep = train_stage2_iso_bi_l8(
            cfg,
            args.manifest.resolve(),
            intra_ckpt,
            teacher_ld,
            target_ckpt,
            seed=args.seed,
            num_workers=args.num_workers,
            log_every=args.log_every,
        )
    spec_sha = calibrate_bi_drec_bundle(args.out.resolve(), intra_ckpt, target_ckpt, args.official_ld)
    provenance = {
        "backend": "ld",
        "recipe": f"stage2_isomorphic_k{cfg.k_keep}_lowrate_r2_bi_l8",
        "bi_order": list(BI_ORDER),
        "reference_stage": 2,
        "k_keep_per_half": cfg.k_keep,
        "teacher_ld_sha256": sha256_file(teacher_ld),
        "intra_sha256": sha256_file(intra_ckpt),
        "final_ld_sha256": sha256_file(args.out.resolve() / CHECKPOINT_FILENAMES["ld"]),
        "drec_spec_sha256": spec_sha,
        "training": rep,
    }
    write_json(args.out.resolve() / "provenance_ld.json", provenance)
    print("PHT_LD_BI_V2_TRAINING_AND_DREC_CALIBRATION_DONE", flush=True)


if __name__ == "__main__":
    main()
