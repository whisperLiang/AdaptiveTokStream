"""P2 Dual-Regime Split Band-0 Progressive Codec (BI-Split-L8, band_interleaved=2).

Builds `pht_tok_ld_bi_split_v1` in two mathematically grounded steps:
  1. Audited Disjoint Pure-Descending Spectral Isomorphism:
     - Ranks all 64 latent channels in each checkerboard half (`{0..63}` and `{64..127}`) strictly
       on clips from the audited disjoint 520-clip training manifest (`overlap_count == 0`).
     - Applies an exact permutation isomorphism (`y_diff = 0`, `cp_diff = 0`) sorting each half
       in pure descending rate-distortion energy order (zero dead tail stuffing):
         - S1/S2 (`r = 2`): M0/M1 `ch % 64 in [0..7]`   (top 8 core channels/half, -36% ~ -51% vs Native)
         - S3/S4 (`r = 4`): M0/M1 `ch % 64 in [8..15]`  (`S1..S4` = exact top 16 core channels = exact BI-v1 Band 0!)
         - S5/S6:           M0/M1 `ch % 64 in [16..31]` (Band 1)
         - S7/S8:           M0/M1 `ch % 64 in [32..63]` (Bands 2+3)
     - Preserves 100% of Microsoft's 500k-step 64-QP calibration on full S8 while offering BOTH
       an ultra-small loss-resilient `r=2` core AND a clean-link exact Band-0 `r=4` core in ONE bitstream.
  2. Dual-Reference Closed-Loop Progressive Co-Adaptation (1,200 steps, 16-frame cascade):
     - Keeps the exact isomorphic encoder/hyper/prior/QP core frozen (zero QP shift).
     - Trains causal `B0a` (`ch % 64 < 8`) `y_spatial_prior` (zero-variance continuous `get_y_bits`),
       `decoder`, `recon_head`, and 16-slot `SmoothPrefixMod` against an independent closed-loop
       Native DCVC-LD teacher, mixing 55% `r=2` (`feat_s2`) and 45% `r=4` (`feat_s4`) un-detached
       4-frame TBPTT chains so both operating regimes stay drift-free and sharp.
     - Calibrates a standalone DREC-v1 INT16 bundle with `band_interleaved = 2`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from functools import partial
from itertools import chain, islice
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
from experiments.pht_tok.drec import calibrate as drec_cal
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
from pht_tok.drec.spec import DrecModelSpec, DrecSpec, save_drec_spec
from pht_tok.drec.tables import (
    canonical_gaussian_cdf,
    scale_lut_u8,
    tensor_bytes_sha256,
    wsilu_lut_q2_13,
)
from pht_tok.integrity import sha256_file
from third_party.DCVC.src.layers.layers import QuantFunc
from third_party.DCVC.src.models.image_model import DMCI
from third_party.DCVC.src.models.video_model_ld import DMC as LD
from third_party.DCVC.src.utils.common import get_state_dict
from third_party.DCVC.src.utils.transforms import rgb2ycbcr

from benchmarks.scale_train_pht_tok import ScaleCropDataset
from benchmarks.train_pht_ld_bi import _verify_frozen_core_parity
from benchmarks.train_pht_ld_v2 import _y_grad_loss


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


@dataclass(frozen=True, slots=True)
class Stage2SplitL8Config:
    steps: int = 1200
    lr_spatial_prior: float = 1.8e-4
    lr_decoder: float = 2.0e-5
    lr_recon: float = 6.0e-5
    lr_prefix: float = 4.0e-4
    cascade_units: int = 16
    tbptt_chunk: int = 4
    patch_low: int = 256
    patch_high: int = 384
    batch_size: int = 4
    r2_prob: float = 0.55  # 55% r=2 (top 8ch/half) chains, 45% r=4 (exact BI-v1 16ch/half) chains
    w_s1: float = 0.06
    w_s2: float = 0.34
    w_s4: float = 0.26
    w_mid: float = 0.12
    w_full: float = 0.22
    beta_feat_s2: float = 6.0
    beta_feat_s4: float = 5.5
    beta_feat_full: float = 5.5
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


def compute_pure_descending_permutation(
    t_net: Any,
    i_net: Any,
    eligible_runs: list[dict[str, Any]],
    *,
    rank_batches: int,
    seed: int,
    device: torch.device,
) -> tuple[Tensor, list[int], list[int]]:
    """Rank all 64 channels per half in pure descending rate-distortion energy on disjoint clips."""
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
            if isinstance(ref_frame, dict):
                ref_frame = ref_frame["x_hat"]
            t_net.clear_dpb()
            t_net.add_ref_feature_from_frame(ref_frame, apply_feature_adaptor=False)
            for t in range(1, total_t):
                t_net.apply_feature_adaptor()
                y = t_net.encoder(yuv[:, t], t_net.ctx, t_net.index_select_dim0(t_net.q_encoder, qp))
                z = t_net.hyper_encoder(y)
                z_hat = QuantFunc.apply(z.clamp(-63.0, 63.0))
                cp = t_net.res_prior_param_decoder(
                    z_hat, t_net.memory, t_net.index_select_dim0(t_net.q_feature, qp)
                )
                qe, qd, sc, mu = t_net.separate_prior_video(cp)
                yq = ((y * qe) - mu).round().clamp(-127.0, 127.0)
                by = (t_net.get_y_bits(yq, sc) * (sc >= 0.15)).sum(dim=(0, 2, 3)).double()
                ch_score += by / (by.sum() + 1.0e-6)
                feat = t_net.decoder(
                    (yq + mu) * qd, t_net.ctx, t_net.index_select_dim0(t_net.q_decoder, qp)
                )
                t_net.set_ref_feature(feat, reset_feature_memory=False)

    rank0 = torch.argsort(ch_score[:64], descending=True).tolist()
    rank1 = torch.argsort(ch_score[64:], descending=True).tolist()
    perm = torch.tensor(rank0 + [64 + c for c in rank1], dtype=torch.long)
    return perm, rank0, rank1


def _build_split_masks(
    net: Any, bsz: int, ch_y: int, h16: int, w16: int, device: torch.device
) -> dict[str, Any]:
    native_masks, _, _ = build_stage_band_masks(net, "ld", bsz, ch_y, h16, w16, 8, device)
    m0, m1 = native_masks
    ch64 = torch.arange(ch_y, device=device).view(1, ch_y, 1, 1) % 64
    is_b0a = (ch64 < 8).float()
    is_b0b = ((ch64 >= 8) & (ch64 < 16)).float()
    is_b0 = (ch64 < 16).float()
    is_b1 = ((ch64 >= 16) & (ch64 < 32)).float()
    is_b23 = (ch64 >= 32).float()

    # Exact received / unreceived masks matching DREC ensure_prefix_masks_common (band_interleaved=2)
    m0_f = m0.float()
    rec = {
        1: m0_f * is_b0a,
        2: is_b0a.expand_as(m0_f),
        3: (is_b0a + m0_f * is_b0b).clamp(0.0, 1.0),
        4: is_b0.expand_as(m0_f),
        5: (is_b0 + m0_f * is_b1).clamp(0.0, 1.0),
        6: (is_b0 + is_b1).clamp(0.0, 1.0).expand_as(m0_f),
        7: (is_b0 + is_b1 + m0_f * is_b23).clamp(0.0, 1.0),
        8: torch.ones_like(m0_f),
    }
    unrec = {s: 1.0 - r for s, r in rec.items()}
    return {
        "m0": m0,
        "m1": m1,
        "is_b0a": is_b0a,
        "is_b0": is_b0,
        "rec": rec,
        "unrec": unrec,
    }


def _decode_split_stage(
    net: Any,
    y_q_full: Tensor,
    means_0: Tensor,
    means_1: Tensor,
    q_dec: Tensor,
    q_decoder: Tensor,
    qp: Tensor,
    masks: dict[str, Any],
    stage: int,
    *,
    use_prefix_mod: bool = True,
) -> tuple[Tensor, Tensor]:
    m0, m1 = masks["m0"], masks["m1"]
    yq_k = y_q_full * masks["rec"][stage]
    yh_k = ((yq_k * m0 + means_0 * m0) + (yq_k * m1 + means_1 * m1)) * q_dec
    slot = stage * 2 - 1
    if use_prefix_mod and slot < 15:
        b_tbl, s_tbl = net.prefix_mod_helper.tables()
        bias = b_tbl.index_select(0, qp)[:, slot, :, None, None]
        scale = s_tbl.index_select(0, qp)[:, slot, :, None, None]
        yh_in = yh_k + masks["unrec"][stage] * bias
        q_dec_eff = q_decoder * scale
    else:
        yh_in = yh_k
        q_dec_eff = q_decoder
    feat = net.decoder(yh_in, net.ctx, q_dec_eff)
    x_hat = net.recon_head(feat)
    return x_hat, feat


def _forward_split_unit(
    p_net: Any,
    t_net: Any,
    x_unit: Tensor,
    qp: Tensor,
    k_mid: int,
    ref_is_r2: bool,
    cfg: Stage2SplitL8Config,
) -> tuple[Tensor, dict[str, float]]:
    bsz, _, h, w = x_unit.shape
    pixel_num = float(h * w)
    device = x_unit.device

    q_encoder = p_net.index_select_dim0(p_net.q_encoder, qp)
    q_decoder = p_net.index_select_dim0(p_net.q_decoder, qp)
    q_feature = p_net.index_select_dim0(p_net.q_feature, qp)
    p_net.apply_feature_adaptor()

    with torch.no_grad():
        y = p_net.encoder(x_unit, p_net.ctx.detach(), q_encoder)
        z = p_net.hyper_encoder(y)
        z_hat = QuantFunc.apply(z)
        common_params = p_net.res_prior_param_decoder(z_hat, p_net.memory.detach(), q_feature)
        q_enc, q_dec, scales, means_0 = p_net.separate_prior_video(common_params)
        y_scaled = y * q_enc
        _, ch_y, h16, w16 = y.shape
        masks = _build_split_masks(p_net, bsz, ch_y, h16, w16, device)
        m0, m1 = masks["m0"], masks["m1"]

        _, y_q_0_full, y_hat_0_full, _ = p_net.process_with_mask(y_scaled, scales, means_0, m0)
        # Causal S1 (`B0a = ch%64 < 8`, Mask 0) input to y_spatial_prior — matches DREC m_band_interleaved=2!
        yh0_b0a = (y_q_0_full * masks["is_b0a"] + means_0) * m0

        # Independent closed-loop Native DCVC-LD teacher (same isomorphic channel permutation)
        t_net.apply_feature_adaptor()
        y_t = t_net.encoder(x_unit, t_net.ctx, q_encoder)
        z_t = t_net.hyper_encoder(y_t)
        z_hat_t = QuantFunc.apply(z_t)
        cp_t = t_net.res_prior_param_decoder(z_hat_t, t_net.memory, q_feature)
        qe_t, qd_t, sc_t, m0_t = t_net.separate_prior_video(cp_t)
        ys_t = y_t * qe_t
        _, _, yh0_t, _ = t_net.process_with_mask(ys_t, sc_t, m0_t, m0)
        m1_t = t_net.y_spatial_prior(yh0_t, cp_t)
        _, yq1_t, _, _ = t_net.process_with_mask(ys_t, sc_t, m1_t, m1)
        feat_teacher = t_net.decoder((yh0_t + (yq1_t + m1_t) * m1) * qd_t, t_net.ctx, q_decoder)
        x_teacher = t_net.recon_head(feat_teacher)
        t_net.set_ref_feature(feat_teacher.detach(), False)

        # Student-context teacher spatial prior target
        means_1_oracle = t_net.y_spatial_prior(y_hat_0_full, common_params)
        _, _, _, s_hat_1 = p_net.process_with_mask(y_scaled, scales, means_1_oracle, m1)
        bpp_m1_oracle = (
            p_net.get_y_bits((y_scaled - means_1_oracle).round() * m1, s_hat_1) * m1
        ).sum(dim=(1, 2, 3)) / pixel_num

        d_teacher, _ = hybrid_distortion(p_net, x_unit, x_teacher, cfg.rgb_weight, None, 0.0)
        d_scale = (d_teacher.detach() + 2.0e-5).reciprocal()
        g_teacher = _y_grad_loss(x_unit, x_teacher).detach()
        g_scale = (g_teacher + 1.0e-3).reciprocal()
        feat_energy = feat_teacher.square().mean(dim=(1, 2, 3)) + 1.0e-4

    # 1. Causal B0a (ch%64 < 8) Spatial Prior (zero-variance continuous get_y_bits)
    means_1_pred = p_net.y_spatial_prior(yh0_b0a.detach(), common_params.detach())
    y_res_1_pred = (y_scaled.detach() - means_1_pred) * m1
    bpp_m1_loss = (p_net.get_y_bits(y_res_1_pred, s_hat_1.detach()) * m1).sum(dim=(1, 2, 3)) / pixel_num
    sp_mse_loss = ((means_1_pred - means_1_oracle.detach()) * m1).square().mean(dim=(1, 2, 3))
    sp_loss = cfg.w_sp_bpp * bpp_m1_loss + cfg.w_sp_mse * sp_mse_loss

    with torch.no_grad():
        means_1_det = means_1_pred.detach()
        _, y_q_1_full, _, _ = p_net.process_with_mask(y_scaled, scales, means_1_det, m1)
        y_q_full = y_q_0_full * m0 + y_q_1_full * m1
        bpp_m1_actual = (
            p_net.get_y_bits((y_scaled - means_1_det).round() * m1, s_hat_1) * m1
        ).sum(dim=(1, 2, 3)) / pixel_num

    # 2. Multi-stage decode: S1, S2 (r=2: 8ch/half), S4 (r=4: 16ch/half), S_mid, S8 (full)
    xh_s1, _ = _decode_split_stage(p_net, y_q_full, means_0, means_1_det, q_dec, q_decoder, qp, masks, 1)
    xh_s2, feat_s2 = _decode_split_stage(p_net, y_q_full, means_0, means_1_det, q_dec, q_decoder, qp, masks, 2)
    xh_s4, feat_s4 = _decode_split_stage(p_net, y_q_full, means_0, means_1_det, q_dec, q_decoder, qp, masks, 4)
    xh_mid, _ = _decode_split_stage(p_net, y_q_full, means_0, means_1_det, q_dec, q_decoder, qp, masks, k_mid)
    xh_full, feat_full = _decode_split_stage(
        p_net, y_q_full, means_0, means_1_det, q_dec, q_decoder, qp, masks, 8, use_prefix_mod=False
    )

    d_s1, _ = hybrid_distortion(p_net, x_unit, xh_s1, cfg.rgb_weight, None, 0.0)
    d_s2, _ = hybrid_distortion(p_net, x_unit, xh_s2, cfg.rgb_weight, None, 0.0)
    d_s4, _ = hybrid_distortion(p_net, x_unit, xh_s4, cfg.rgb_weight, None, 0.0)
    d_mid, _ = hybrid_distortion(p_net, x_unit, xh_mid, cfg.rgb_weight, None, 0.0)
    d_full, _ = hybrid_distortion(p_net, x_unit, xh_full, cfg.rgb_weight, None, 0.0)

    g_s2 = _y_grad_loss(x_unit, xh_s2)
    g_s4 = _y_grad_loss(x_unit, xh_s4)
    g_full = _y_grad_loss(x_unit, xh_full)

    n_s1, n_s2, n_s4, n_mid, n_full = (
        d_s1 * d_scale,
        d_s2 * d_scale,
        d_s4 * d_scale,
        d_mid * d_scale,
        d_full * d_scale,
    )

    feat_loss_s2 = (feat_s2 - feat_teacher.detach()).square().mean(dim=(1, 2, 3)) / feat_energy
    feat_loss_s4 = (feat_s4 - feat_teacher.detach()).square().mean(dim=(1, 2, 3)) / feat_energy
    feat_loss_full = (feat_full - feat_teacher.detach()).square().mean(dim=(1, 2, 3)) / feat_energy

    mono_pairs = [(n_s1, n_s2), (n_s2, n_s4), (n_s4, n_full)]
    if k_mid == 3:
        mono_pairs.extend([(n_s2, n_mid), (n_mid, n_s4)])
    else:
        mono_pairs.extend([(n_s4, n_mid), (n_mid, n_full)])
    mono_loss = sum(F.relu(hi - lo) for lo, hi in mono_pairs)

    loss_vec = (
        cfg.w_s1 * n_s1
        + cfg.w_s2 * n_s2
        + cfg.w_s4 * n_s4
        + cfg.w_mid * n_mid
        + cfg.w_full * n_full
        + cfg.w_grad_y * (0.40 * g_s2 + 0.30 * g_s4 + 0.30 * g_full) * g_scale
        + cfg.beta_feat_s2 * feat_loss_s2
        + cfg.beta_feat_s4 * feat_loss_s4
        + cfg.beta_feat_full * feat_loss_full
        + cfg.mono_gamma * mono_loss
        + sp_loss
    )

    p_net.set_ref_feature(feat_s2 if ref_is_r2 else feat_s4, False)

    metrics = {
        "loss": float(loss_vec.mean().item()),
        "n_s2": float(n_s2.mean().item()),
        "n_s4": float(n_s4.mean().item()),
        "n_full": float(n_full.mean().item()),
        "feat_s2": float(feat_loss_s2.mean().item()),
        "feat_s4": float(feat_loss_s4.mean().item()),
        "bpp_m1_excess": float((bpp_m1_actual - bpp_m1_oracle).mean().item()),
    }
    return loss_vec.mean(), metrics


def train_bi_split_l8(
    cfg: Stage2SplitL8Config,
    manifest_path: Path,
    intra_ckpt: Path,
    teacher_ld: Path,
    init_ld: Path,
    target_ckpt: Path,
    *,
    seed: int = 202640,
    num_workers: int = 4,
    log_every: int = 50,
) -> dict[str, Any]:
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("disjoint_verification", {}).get("overlap_count", -1) != 0:
        raise RuntimeError("Scale manifest failed disjoint verification")

    seq_len = 1 + cfg.cascade_units
    eligible_runs = [r for r in manifest["runs"] if r["num_frames"] >= seq_len]
    if not eligible_runs:
        raise RuntimeError(f"No manifest clips with >= {seq_len} frames")

    intra = DMCI().to(device).float().train().requires_grad_(False)
    intra.load_state_dict(get_state_dict(intra_ckpt), strict=True)

    # 1. Rank channels strictly on disjoint training manifest using base teacher
    base_t_sd = get_state_dict(teacher_ld)
    base_init_sd = get_state_dict(init_ld)
    _verify_frozen_core_parity(base_t_sd, base_init_sd)

    rank_net = LD()
    attach_prefix_mod(rank_net, "ld")
    rank_sd = dict(base_t_sd)
    for k in ("pht_prefix_bias", "pht_prefix_scale"):
        if k not in rank_sd:
            rank_sd[k] = getattr(rank_net, k).detach().clone()
    rank_net.load_state_dict(rank_sd, strict=True)
    rank_net.update(0.12)
    rank_net = rank_net.to(device).float().train().requires_grad_(False)

    perm, rank0, rank1 = compute_pure_descending_permutation(
        rank_net, intra, eligible_runs, rank_batches=cfg.rank_batches, seed=seed, device=device
    )
    del rank_net
    torch.cuda.empty_cache()

    # 2. Build exact isomorphic teacher and student in pure descending spectral order
    iso_t_sd = permute_ld_state_dict(rank_sd, perm)
    iso_init_sd = permute_ld_state_dict(base_init_sd, perm)
    _verify_frozen_core_parity(iso_t_sd, iso_init_sd)

    t_net = LD()
    attach_prefix_mod(t_net, "ld")
    t_net.load_state_dict(iso_t_sd, strict=True)
    t_net.update(0.12)
    t_net = t_net.to(device).float().train().requires_grad_(False)

    p_net = LD()
    attach_prefix_mod(p_net, "ld")
    iso_init_sd["pht_prefix_bias"] = torch.zeros_like(p_net.pht_prefix_bias)
    iso_init_sd["pht_prefix_scale"] = torch.ones_like(p_net.pht_prefix_scale)
    p_net.load_state_dict(iso_init_sd, strict=True)
    p_net.update(0.12)
    p_net.prefix_mod_helper = SmoothPrefixMod(
        p_net.pht_prefix_bias.detach(), p_net.pht_prefix_scale.detach()
    )
    p_net = p_net.to(device).float().train()
    enforce_neutral_full_prefix_mod(p_net)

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
    trainable_params = [p for g in param_groups for p in g["params"]]
    opt = torch.optim.AdamW(param_groups)

    warmup = min(50, max(1, cfg.steps // 12))

    def lr_scale(s: int) -> float:
        if s < warmup:
            return 0.2 + 0.8 * (s / warmup)
        prog = min(max(s - warmup, 0), max(cfg.steps - warmup, 1)) / max(cfg.steps - warmup, 1)
        return 0.05 + 0.475 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)

    split_step = int(cfg.steps * 0.65)
    high_bsz = max(1, cfg.batch_size // 2)
    ds_low = ScaleCropDataset(
        eligible_runs, seq_len, cfg.patch_low, cfg.patch_low, max(split_step, 1) * cfg.batch_size
    )
    ds_high = ScaleCropDataset(
        eligible_runs, seq_len, cfg.patch_high, cfg.patch_high, max(cfg.steps - split_step, 1) * high_bsz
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

    rng = np.random.default_rng(seed + 17)
    started = time.perf_counter()
    history: list[dict[str, float]] = []
    updates = 0
    mid_pool = (3, 5, 6, 7)

    for step, batch in enumerate(chain(islice(loader_low, split_step), loader_high), 1):
        rgb_u8 = batch.to(device, non_blocking=True)
        bsz, total_t, _, h, w = rgb_u8.shape
        frames_yuv = rgb2ycbcr(rgb_u8.view(-1, 3, h, w).float().div_(255.0)).view(bsz, total_t, 3, h, w) - 0.5
        qp_p = _sample_active_qps(bsz, device, rng)
        with torch.no_grad():
            x0_hat = intra.forward_one_frame(frames_yuv[:, 0], qp_p, recon_only=True)
            if isinstance(x0_hat, dict):
                x0_hat = x0_hat["x_hat"]

        p_net.clear_dpb()
        p_net.add_ref_feature_from_frame(x0_hat, apply_feature_adaptor=False)
        t_net.clear_dpb()
        t_net.add_ref_feature_from_frame(x0_hat, apply_feature_adaptor=False)

        ref_is_r2 = bool(rng.random() < cfg.r2_prob)
        opt.zero_grad(set_to_none=True)
        chunk_losses: list[Tensor] = []
        step_metrics: dict[str, float] = {}
        tbptt = max(1, cfg.tbptt_chunk)

        for u_idx in range(cfg.cascade_units):
            k_mid = int(mid_pool[int(rng.integers(0, len(mid_pool)))])
            loss_u, m_u = _forward_split_unit(
                p_net, t_net, frames_yuv[:, 1 + u_idx], qp_p, k_mid, ref_is_r2, cfg
            )
            chunk_losses.append(loss_u)
            for k, v in m_u.items():
                step_metrics[k] = step_metrics.get(k, 0.0) + v / cfg.cascade_units
            if ((u_idx + 1) % tbptt == 0) or (u_idx + 1 == cfg.cascade_units):
                (torch.stack(chunk_losses).sum() / cfg.cascade_units).backward()
                chunk_losses.clear()
                if u_idx + 1 < cfg.cascade_units:
                    if p_net.ref_feature is not None:
                        p_net.ref_feature = p_net.ref_feature.detach()
                    if p_net.memory is not None:
                        p_net.memory = p_net.memory.detach()

        grad_norm = float(clip_grad_norm_(trainable_params, max_norm=0.5, error_if_nonfinite=False).item())
        if math.isfinite(grad_norm):
            opt.step()
            updates += 1
            enforce_neutral_full_prefix_mod(p_net)
        else:
            raise RuntimeError(f"Non-finite grad_norm at step {step}")
        scheduler.step()

        if step == 1 or step % log_every == 0 or step == cfg.steps:
            rec = {"step": float(step), **step_metrics}
            history.append(rec)
            elapsed = time.perf_counter() - started
            print(
                f"[p2-bi-split] step {step:4d}/{cfg.steps} "
                f"loss={rec['loss']:.4f} n_s2={rec['n_s2']:.3f} n_s4={rec['n_s4']:.3f} "
                f"n_full={rec['n_full']:.3f} f_s2={rec['feat_s2']:.4f} f_s4={rec['feat_s4']:.4f} "
                f"m1_ex={rec['bpp_m1_excess']:+.5f} ({elapsed:.1f}s)",
                flush=True,
            )

    if not updates:
        raise RuntimeError("No finite updates completed")
    with torch.no_grad():
        b_tbl, s_tbl = p_net.prefix_mod_helper.tables()
        p_net.pht_prefix_bias.copy_(b_tbl)
        p_net.pht_prefix_scale.copy_(s_tbl)
        enforce_neutral_full_prefix_mod(p_net)
    target_ckpt.parent.mkdir(parents=True, exist_ok=True)
    save_video_checkpoint(p_net, target_ckpt)
    return {
        "recipe": asdict(cfg),
        "seed": seed,
        "optimizer_updates": updates,
        "rank0_top16": rank0[:16],
        "rank1_top16": rank1[:16],
        "scale_manifest_runs": len(eligible_runs),
        "scale_manifest_frames": manifest["total_frames"],
        "disjoint_overlap_count": manifest["disjoint_verification"]["overlap_count"],
        "checkpoint_sha256": sha256_file(target_ckpt),
        "history": history,
    }


def _run_split_ld_cal_step(model: Any, yuv: torch.Tensor, qp: int, reset: bool, rec: Any) -> None:
    qp_t = torch.tensor([qp], device=yuv.device, dtype=torch.int32)
    q_enc = model.index_select_dim0(model.q_encoder, qp_t)
    q_dec = model.index_select_dim0(model.q_decoder, qp_t)
    q_feat = model.index_select_dim0(model.q_feature, qp_t)
    rec.record_tensor("q_decoder", q_dec)
    rec.record_tensor("q_feature", q_feat)
    if model.memory is None:
        model.memory = model.feature_adaptor_i(model.ref_feature)
    else:
        model.memory = model.feature_adaptor_m(model.memory, model.ref_feature)
    rec.record_tensor("memory", model.memory)
    model.ctx = model.feature_extractor(model.memory)
    rec.record_tensor("ctx", model.ctx)
    y = model.encoder(yuv, model.ctx, q_enc)
    z = model.hyper_encoder(drec_cal._pad_multiple(y, 4))
    z_hat = torch.round(z).clamp(-64.0, 63.0)
    rec.record_tensor("z_hat", z_hat)
    tp = model.temporal_prior_encoder(model.memory)
    rec.record_tensor("temporal_params", tp)
    tp_q = tp * q_feat
    rec.record_tensor("temporal_params_q", tp_q)
    hp = model.hyper_decoder(z_hat)[:, :, : tp.shape[2], : tp.shape[3]]
    common = model.y_prior_fusion.conv(torch.cat((hp, tp_q), dim=1))
    q_step, scales, means = common.chunk(3, 1)
    rec.record_tensor("common.q_dec", q_step)
    rec.record_tensor("common.scales", scales)
    rec.record_tensor("common.means", means)
    q_clamped = torch.clamp(q_step, min=0.5)
    y_norm = y / q_clamped
    m0 = torch.zeros_like(y_norm, dtype=torch.bool)
    m0[:, : y_norm.shape[1] // 2, 0::2, 0::2] = True
    m0[:, : y_norm.shape[1] // 2, 1::2, 1::2] = True
    m0[:, y_norm.shape[1] // 2 :, 0::2, 1::2] = True
    m0[:, y_norm.shape[1] // 2 :, 1::2, 0::2] = True
    m1 = ~m0
    ch64 = torch.arange(y_norm.shape[1], device=yuv.device).view(1, -1, 1, 1) % 64
    is_b0a = ch64 < 8
    is_b0 = ch64 < 16

    yq0 = torch.round((y_norm - means) * m0).clamp(-128, 127)
    yh0_b0a = (yq0 * is_b0a + means) * m0
    yh0_b0 = (yq0 * is_b0 + means) * m0
    yh0_full = (yq0 + means) * m0
    rec.record_tensor("y_hat_part", yh0_b0a)
    rec.record_tensor("y_hat_part", yh0_full)

    means1 = model.y_spatial_prior(yh0_b0a, common)
    yq1 = torch.round((y_norm - means1) * m1).clamp(-128, 127)
    yh_pre_s2 = yh0_b0a + (yq1 * is_b0a + means1) * m1
    yh_pre_s4 = yh0_b0 + (yq1 * is_b0 + means1) * m1
    yh_pre_full = yh0_full + (yq1 + means1) * m1
    rec.record_tensor("y_hat_pre_mul", yh_pre_s2)
    rec.record_tensor("y_hat_pre_mul", yh_pre_s4)
    rec.record_tensor("y_hat_pre_mul", yh_pre_full)

    feat_commit = None
    for yh_pre, slot, unrec in (
        (yh_pre_full, 15, None),
        (yh_pre_s4, 7, ~is_b0),
        (yh_pre_s2, 3, ~is_b0a),
    ):
        y_hat = yh_pre * q_clamped
        if slot < 15 and hasattr(model, "pht_prefix_bias") and unrec is not None:
            b_slot = model.pht_prefix_bias[qp, slot].view(1, -1, 1, 1)
            s_slot = model.pht_prefix_scale[qp, slot].view(1, -1, 1, 1)
            y_hat = y_hat + unrec.float() * b_slot
            q_dec_eff = q_dec * s_slot
        else:
            q_dec_eff = q_dec
        rec.record_tensor("y_hat_final", y_hat)
        feat = model.decoder(y_hat, model.ctx, q_dec_eff)
        rec.record_tensor("feature_p", feat)
        if slot == 3:
            feat_commit = feat

    assert feat_commit is not None
    if reset:
        feat_i = model.recon_head(feat_commit, for_reset=True)
        rec.record_tensor("feature_i_reset", feat_i)
        model.ref_feature = feat_i
        model.memory = None
    else:
        model.ref_feature = feat_commit


def calibrate_split_drec_bundle(
    out_dir: Path, intra_ckpt: Path, ld_ckpt: Path, official_ld: Path
) -> str:
    """Produce a standalone unsealed BI-Split-L8 weight directory with calibrated DREC spec."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dst_intra = out_dir / CHECKPOINT_FILENAMES["image"]
    dst_ld = out_dir / CHECKPOINT_FILENAMES["ld"]
    if not dst_intra.exists() or sha256_file(dst_intra) != sha256_file(intra_ckpt):
        shutil.copy2(intra_ckpt, dst_intra)
    shutil.copy2(ld_ckpt, dst_ld)

    clips, audit = drec_cal.calibration_inputs()
    m_intra = drec_cal._calibrate_intra(dst_intra, clips, "cuda")
    m_off = drec_cal._calibrate_video("official_ld", official_ld, clips, "cuda")

    orig_step = drec_cal._run_ld_step
    drec_cal._run_ld_step = _run_split_ld_cal_step
    try:
        m_sp = drec_cal._calibrate_video("pht_ld", dst_ld, clips, "cuda")
    finally:
        drec_cal._run_ld_step = orig_step

    m_sp = DrecModelSpec(
        kind=m_sp.kind,
        checkpoint_sha256=m_sp.checkpoint_sha256,
        z_cdf_sha256=m_sp.z_cdf_sha256,
        z_lengths_sha256=m_sp.z_lengths_sha256,
        activation_bits={
            **m_sp.activation_bits,
            "band_interleaved": 2,
        },
        observed_max=m_sp.observed_max,
    )

    g_cdf, g_len = canonical_gaussian_cdf()
    models = [m_intra, m_off, m_sp]
    spec = DrecSpec(
        version="drec-v1",
        headroom_multiplier=drec_cal.HEADROOM,
        min_frac_bits=drec_cal.MIN_BITS,
        max_frac_bits=drec_cal.MAX_BITS,
        wsilu_lut_sha256=tensor_bytes_sha256(wsilu_lut_q2_13()),
        scale_lut_sha256={
            str(bits): tensor_bytes_sha256(scale_lut_u8(bits))
            for bits in range(drec_cal.MIN_BITS, drec_cal.MAX_BITS + 1)
        },
        gaussian_cdf_sha256=tensor_bytes_sha256(g_cdf),
        gaussian_lengths_sha256=tensor_bytes_sha256(g_len),
        calibration_audit=audit,
        models={m.checkpoint_sha256: m for m in models},
        spec_sha256="",
    )
    spec_path = out_dir / "drec_spec_v1.json"
    save_drec_spec(spec, spec_path)
    spec_sha = sha256_file(spec_path)
    manifest = {
        "schema_version": 1,
        "method": "PHT-Tok",
        "sealed": False,
        "files": {
            "image": drec_cal.checkpoint_record(dst_intra),
            "ld": drec_cal.checkpoint_record(dst_ld),
        },
        "drec_spec": {"filename": "drec_spec_v1.json", "sha256": spec_sha},
    }
    write_json(out_dir / "manifest.json", manifest)
    print(
        f"Calibrated P2 BI-Split-L8 DREC bundle at {out_dir} "
        f"(spec_sha256={spec_sha[:12]}, band_interleaved=2)",
        flush=True,
    )
    return spec_sha


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "artifacts/scale_data/scale_manifest.json")
    parser.add_argument("--teacher-weights", type=Path, default=ROOT / "artifacts/weights/pht_tok_scale_protected")
    parser.add_argument("--official-ld", type=Path, default=CPAT_ROOT / "checkpoints/cvpr2026_video_ld.pth.tar")
    parser.add_argument("--init-weights", type=Path, default=ROOT / "artifacts/bi_s1s5_experiment/weights/pht_tok_ld_bi_v1")
    parser.add_argument(
        "--out", type=Path, default=ROOT / "artifacts/bi_s1s5_experiment/weights/pht_tok_ld_bi_split_v1"
    )
    parser.add_argument(
        "--work-dir", type=Path, default=ROOT / "artifacts/bi_s1s5_experiment/_work_pht_ld_bi_split_v1"
    )
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--calibrate-only", action="store_true")
    parser.add_argument("--seed", type=int, default=202640)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args()

    cfg = Stage2SplitL8Config(steps=args.steps)
    intra_ckpt = args.init_weights / CHECKPOINT_FILENAMES["image"]
    teacher_ld = args.teacher_weights / CHECKPOINT_FILENAMES["ld"]
    init_ld = args.init_weights / CHECKPOINT_FILENAMES["ld"]
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    target_ckpt = work / "bi-split-l8.pth.tar"

    if args.calibrate_only:
        rep = {"resumed_checkpoint": str(target_ckpt), "recipe": asdict(cfg)}
    else:
        rep = train_bi_split_l8(
            cfg,
            args.manifest.resolve(),
            intra_ckpt,
            teacher_ld.resolve(),
            init_ld,
            target_ckpt,
            seed=args.seed,
            num_workers=args.num_workers,
            log_every=args.log_every,
        )
    spec_sha = calibrate_split_drec_bundle(
        args.out.resolve(), intra_ckpt, target_ckpt, args.official_ld.resolve()
    )
    provenance = {
        "backend": "ld",
        "recipe": "p2_bi_split_l8_pure_descending_8_8_16_32",
        "band_interleaved": 2,
        "reference_stages_supported": [1, 2, 3, 4, 5, 6, 7, 8],
        "teacher_ld_sha256": sha256_file(teacher_ld),
        "official_ld_sha256": sha256_file(args.official_ld),
        "init_ld_sha256": sha256_file(init_ld),
        "intra_sha256": sha256_file(intra_ckpt),
        "final_ld_sha256": sha256_file(args.out.resolve() / CHECKPOINT_FILENAMES["ld"]),
        "drec_spec_sha256": spec_sha,
        "training": rep,
    }
    write_json(args.out.resolve() / "provenance_ld.json", provenance)
    print("PHT_LD_BI_SPLIT_L8_TRAINING_AND_DREC_CALIBRATION_DONE", flush=True)


if __name__ == "__main__":
    main()
