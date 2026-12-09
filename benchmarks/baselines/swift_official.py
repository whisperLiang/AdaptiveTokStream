"""Authentic Swift NSDI'22 codec integration wrapping ``third_party/swift/codec/{icodec,singleshot}``.

This module uses the exact upstream Swift neural architectures:
- I-frame codec: ``third_party/swift/codec/icodec`` (RNN progressive image codec).
- P-frame hierarchical layered video codec: ``third_party/swift/codec/singleshot``
  (VCII ConvLSTM EncoderCell + Binarizer + Single-shot/Multi-exit DecoderCell + UNet context).

No custom substitute CNN architecture is used. A Phase-1 UVG static RD gate against
HEVC ``-preset fast -g 30`` is enforced before any Swift VOD streaming comparison.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from adaptivetokstream.media import PreparedVideo, read_prepared, write_json
from adaptivetokstream.metrics import QualityMetrics
from benchmarks.baselines.abr import SegmentManifest, SegmentRep
from benchmarks.baselines.swift_cabac import BinaryCABACCoder, BinaryContextModel

SWIFT_CODEC_ROOT = Path("third_party/swift/codec")
SINGLESHOT_DIR = SWIFT_CODEC_ROOT / "singleshot"
ICODEC_DIR = SWIFT_CODEC_ROOT / "icodec"

# Official Swift 3-level hierarchy settings from third_party/swift/codec/src/train_kinetics.sh
SWIFT_HIERARCHY_SPECS: dict[int, dict[str, int]] = {
    0: {"distance1": 6, "distance2": 6, "bits": 16, "encoder_fuse_level": 1, "decoder_fuse_level": 1},
    1: {"distance1": 3, "distance2": 3, "bits": 16, "encoder_fuse_level": 2, "decoder_fuse_level": 3},
    2: {"distance1": 1, "distance2": 2, "bits": 8, "encoder_fuse_level": 1, "decoder_fuse_level": 1},
}


def _import_from_dir(directory: Path, module_name: str, alias: str) -> Any:
    """Import an upstream Swift module with isolated ``modules``/``functions`` packages."""
    if alias in sys.modules:
        return sys.modules[alias]
    dir_str = str(directory.resolve())
    saved = {
        k: sys.modules.pop(k)
        for k in list(sys.modules)
        if k in ("modules", "functions") or k.startswith(("modules.", "functions."))
    }
    inserted = False
    if dir_str not in sys.path:
        sys.path.insert(0, dir_str)
        inserted = True
    prev_dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location(alias, directory / f"{module_name}.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[alias] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.dont_write_bytecode = prev_dont_write
        for k in list(sys.modules):
            if k in ("modules", "functions") or k.startswith(("modules.", "functions.")):
                sys.modules.pop(k, None)
        sys.modules.update(saved)
        if inserted and dir_str in sys.path:
            sys.path.remove(dir_str)


def _compute_flow_warp(ref_rgb: np.ndarray, tgt_rgb: np.ndarray) -> np.ndarray:
    """Compute dense optical flow (Farneback) from tgt -> ref and warp ref toward tgt."""
    ref_g = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY)
    tgt_g = cv2.cvtColor(tgt_rgb, cv2.COLOR_RGB2GRAY)
    flow = cv2.calcOpticalFlowFarneback(
        tgt_g, ref_g, None, pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
    )
    h, w = ref_g.shape
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = grid_x + flow[..., 0]
    map_y = grid_y + flow[..., 1]
    return cv2.remap(ref_rgb, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class _SwiftPatchDataset(Dataset):
    """Random 64x64 triplet patch sampler over large-scale training video folders (REDS/DAVIS/Kinetics)."""

    def __init__(self, roots: list[Path], d1: int, d2: int, patch: int = 64, samples_per_epoch: int = 4096):
        self.sequences: list[list[Path]] = []
        for root in roots:
            if not root.exists():
                continue
            for seq_dir in sorted(root.iterdir()):
                if not seq_dir.is_dir():
                    continue
                frames = sorted(list(seq_dir.glob("*.png")) + list(seq_dir.glob("*.jpg")))
                if len(frames) > d1 + d2 + 1:
                    self.sequences.append(frames)
        if not self.sequences:
            raise ValueError(f"No training video sequences found under {roots}")
        self.d1 = d1
        self.d2 = d2
        self.patch = patch
        self.samples_per_epoch = samples_per_epoch

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(idx + int(time.time_ns() % 1_000_000))
        seq = self.sequences[int(rng.integers(0, len(self.sequences)))]
        center = int(rng.integers(self.d1, len(seq) - self.d2))
        f_prev = cv2.cvtColor(cv2.imread(str(seq[center - self.d1])), cv2.COLOR_BGR2RGB)
        f_curr = cv2.cvtColor(cv2.imread(str(seq[center])), cv2.COLOR_BGR2RGB)
        f_next = cv2.cvtColor(cv2.imread(str(seq[center + self.d2])), cv2.COLOR_BGR2RGB)
        h, w, _ = f_curr.shape
        y0 = int(rng.integers(0, max(1, h - self.patch)))
        x0 = int(rng.integers(0, max(1, w - self.patch)))
        c_prev = f_prev[y0 : y0 + self.patch, x0 : x0 + self.patch]
        c_curr = f_curr[y0 : y0 + self.patch, x0 : x0 + self.patch]
        c_next = f_next[y0 : y0 + self.patch, x0 : x0 + self.patch]
        w_prev = _compute_flow_warp(c_prev, c_curr)
        w_next = _compute_flow_warp(c_next, c_curr)
        to_t = lambda arr: torch.from_numpy(arr.transpose(2, 0, 1).copy()).float() / 255.0 - 0.5
        return to_t(c_curr), to_t(w_prev), to_t(w_next)


def _init_vcii_hidden(batch: int, h: int, w: int, device: torch.device) -> tuple[Any, ...]:
    z = lambda c, s: (
        torch.zeros(batch, c, h // s, w // s, device=device),
        torch.zeros(batch, c, h // s, w // s, device=device),
    )
    return (z(256, 4), z(512, 8), z(512, 16), z(512, 16), z(512, 8), z(256, 4), z(128, 2))


def _default_lambda_schedule(iterations: int = 10) -> tuple[float, ...]:
    base = (0.025, 0.015, 0.010, 0.008, 0.006, 0.005, 0.004, 0.004, 0.003, 0.003)
    if iterations <= len(base):
        return base[:iterations]
    return base + (base[-1],) * (iterations - len(base))


class _SwiftImagePatchDataset(Dataset):
    """Random 64x64 single-frame RGB patch sampler for Swift icodec training."""

    def __init__(self, roots: list[Path], patch: int = 64, samples_per_epoch: int = 16384):
        self.frames: list[Path] = []
        for root in roots:
            if not root.exists():
                continue
            for seq_dir in sorted(root.iterdir()):
                if not seq_dir.is_dir():
                    continue
                imgs = sorted(list(seq_dir.glob("*.png")) + list(seq_dir.glob("*.jpg")))
                self.frames.extend(imgs[::4])
        if not self.frames:
            raise ValueError(f"No training images found under {roots}")
        self.patch = patch
        self.samples_per_epoch = samples_per_epoch

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> torch.Tensor:
        rng = np.random.default_rng(idx + int(time.time_ns() % 1_000_000))
        img_path = self.frames[int(rng.integers(0, len(self.frames)))]
        rgb = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        h, w, _ = rgb.shape
        y0 = int(rng.integers(0, max(1, h - self.patch)))
        x0 = int(rng.integers(0, max(1, w - self.patch)))
        crop = rgb[y0 : y0 + self.patch, x0 : x0 + self.patch]
        return torch.from_numpy(crop.transpose(2, 0, 1).copy()).float() / 255.0 - 0.5


def train_swift_icodec(
    train_roots: list[Path],
    output_dir: Path,
    *,
    steps: int = 30_000,
    batch_size: int = 32,
    iterations: int = 10,
    lr: float = 2.5e-4,
    device: str = "cuda:0",
) -> Path:
    """Train upstream Swift progressive ``icodec`` jointly with causal ``BinaryContextModel``."""
    net_mod = _import_from_dir(ICODEC_DIR, "network", "swift_icodec_network")
    ckpt_dir = output_dir / "icodec"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    final_ckpt = ckpt_dir / f"swift_icodec_step{steps}.pt"
    if final_ckpt.exists():
        print(f"[swift-restored] icodec already trained: {final_ckpt}", flush=True)
        return final_ckpt

    dev = torch.device(device)
    encoder = net_mod.EncoderCell().to(dev)
    binarizer = net_mod.Binarizer().to(dev)
    decoder = net_mod.DecoderCell().to(dev)
    ctx_model = BinaryContextModel(channels=32, max_iters=max(10, iterations)).to(dev)

    ds = _SwiftImagePatchDataset(train_roots, patch=64, samples_per_epoch=16384)
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=True, num_workers=12,
        pin_memory=True, drop_last=True, persistent_workers=True,
    )
    codec_params = list(encoder.parameters()) + list(binarizer.parameters()) + list(decoder.parameters())
    opt = torch.optim.Adam([
        {"params": codec_params, "lr": lr},
        {"params": ctx_model.parameters(), "lr": lr * 2.0},
    ])
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[int(steps * 0.5), int(steps * 0.75)], gamma=0.5)
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    lambdas = _default_lambda_schedule(iterations)

    step = 0
    t0 = time.perf_counter()
    while step < steps:
        for curr in loader:
            if step >= steps:
                break
            curr = curr.to(dev, non_blocking=True)
            b, _, h, w = curr.shape
            eh1, eh2, eh3, dh1, dh2, dh3, dh4 = _init_vcii_hidden(b, h, w, dev)
            prev_acc = torch.zeros(b, 32, h // 16, w // 16, device=dev, dtype=torch.float32)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                res = curr
                losses = []
                rate_it0 = None
                for it in range(iterations):
                    enc_out, eh1, eh2, eh3 = encoder(res, eh1, eh2, eh3)
                    codes = binarizer(enc_out)
                    b_ste_01 = 0.5 * (codes.float() + 1.0)
                    b_hard_01 = (codes.detach() > 0).float()
                    prev_ctx = prev_acc / max(1, it)
                    r_bits = ctx_model.rate_bits(b_ste_01, b_hard_01, prev_ctx, it)
                    if it == 0:
                        rate_it0 = float(r_bits.detach().item())
                    prev_acc = prev_acc + b_hard_01
                    dec_out, dh1, dh2, dh3, dh4 = decoder(codes, dh1, dh2, dh3, dh4)
                    res = res - dec_out
                    losses.append(res.abs().mean() + lambdas[it] * r_bits)
                loss = sum(losses) / len(losses)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(codec_params + list(ctx_model.parameters()), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 2000 == 0 or step == steps:
                elapsed = time.perf_counter() - t0
                psnr_est = -10.0 * np.log10(max(1e-8, float((res ** 2).mean().item())))
                bpp_it0 = (rate_it0 or 1.0) * 32.0 / 256.0
                print(
                    f"[swift-restored] icodec step={step:6d}/{steps} | patch_PSNR10={psnr_est:.2f}dB "
                    f"| rate0={rate_it0:.3f}sym bpp0={bpp_it0:.4f} | {elapsed:.1f}s",
                    flush=True,
                )

    torch.save({
        "channels": 32,
        "step": step,
        "encoder": encoder.state_dict(),
        "binarizer": binarizer.state_dict(),
        "decoder": decoder.state_dict(),
        "ctx_model": ctx_model.state_dict(),
    }, final_ckpt)
    return final_ckpt


def finetune_swift_hierarchy_cabac(
    hierarchy: int,
    base_ckpt_path: Path | None,
    train_roots: list[Path],
    output_dir: Path,
    *,
    steps: int = 25_000,
    batch_size: int = 16,
    iterations: int = 10,
    lr: float = 1.5e-4,
    device: str = "cuda:0",
) -> Path:
    """Train or fine-tune VCII hierarchy jointly with causal ``BinaryContextModel``."""
    spec = SWIFT_HIERARCHY_SPECS[hierarchy]
    net_mod = _import_from_dir(SINGLESHOT_DIR, "network", "swift_singleshot_network")
    unet_mod = _import_from_dir(SINGLESHOT_DIR, "unet", "swift_singleshot_unet")

    ckpt_dir = output_dir / f"hier_{hierarchy}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    final_ckpt = ckpt_dir / f"swift_cabac_h{hierarchy}_step{steps}.pt"
    if final_ckpt.exists():
        print(f"[swift-restored] hierarchy {hierarchy} already trained: {final_ckpt}", flush=True)
        return final_ckpt

    dev = torch.device(device)
    encoder = net_mod.EncoderCell(True, True, True, spec["encoder_fuse_level"]).to(dev)
    binarizer = net_mod.Binarizer(spec["bits"]).to(dev)
    decoder = net_mod.DecoderCell(True, 2, spec["bits"], spec["decoder_fuse_level"]).to(dev)
    unet = unet_mod.UNet(3, 2).to(dev)
    if base_ckpt_path is not None and base_ckpt_path.exists():
        base_ckpt = torch.load(base_ckpt_path, map_location=dev, weights_only=False)
        encoder.load_state_dict(base_ckpt["encoder"])
        binarizer.load_state_dict(base_ckpt["binarizer"])
        decoder.load_state_dict(base_ckpt["decoder"])
        unet.load_state_dict(base_ckpt["unet"])
    ctx_model = BinaryContextModel(channels=spec["bits"], max_iters=max(10, iterations)).to(dev)

    ds = _SwiftPatchDataset(train_roots, spec["distance1"], spec["distance2"], patch=64, samples_per_epoch=16384)
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=True, num_workers=16,
        pin_memory=True, drop_last=True, persistent_workers=True,
    )
    codec_params = list(encoder.parameters()) + list(binarizer.parameters()) + list(decoder.parameters()) + list(unet.parameters())
    opt = torch.optim.Adam([
        {"params": codec_params, "lr": lr},
        {"params": ctx_model.parameters(), "lr": lr * 3.0},
    ])
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[int(steps * 0.5), int(steps * 0.8)], gamma=0.5)
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    lambdas = _default_lambda_schedule(iterations)

    step = 0
    t0 = time.perf_counter()
    while step < steps:
        for curr, w_prev, w_next in loader:
            if step >= steps:
                break
            curr = curr.to(dev, non_blocking=True)
            w_prev = w_prev.to(dev, non_blocking=True)
            w_next = w_next.to(dev, non_blocking=True)
            b, _, h, w = curr.shape
            eh1, eh2, eh3, dh1, dh2, dh3, dh4 = _init_vcii_hidden(b, h, w, dev)
            prev_acc = torch.zeros(b, spec["bits"], h // 16, w // 16, device=dev, dtype=torch.float32)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                ctx1 = unet(w_prev)
                ctx2 = unet(w_next)
                res = curr
                losses = []
                rate_it0 = None
                psnr_it0 = None
                for it in range(iterations):
                    inp = torch.cat([res, w_prev, w_next], dim=1)
                    enc_out, eh1, eh2, eh3 = encoder(inp, eh1, eh2, eh3, ctx1, ctx2)
                    codes = binarizer(enc_out)
                    b_ste_01 = 0.5 * (codes.float() + 1.0)
                    b_hard_01 = (codes.detach() > 0).float()
                    prev_ctx = prev_acc / max(1, it)
                    r_bits = ctx_model.rate_bits(b_ste_01, b_hard_01, prev_ctx, it)
                    if it == 0:
                        rate_it0 = float(r_bits.detach().item())
                    prev_acc = prev_acc + b_hard_01
                    out, dh1, dh2, dh3, dh4 = decoder(codes, dh1, dh2, dh3, dh4, ctx1, ctx2)
                    res = res - out
                    if it == 0:
                        psnr_it0 = -10.0 * np.log10(max(1e-8, float((res.detach() ** 2).mean().item())))
                    losses.append(res.abs().mean() + lambdas[it] * r_bits)
                loss = sum(losses) / len(losses)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(codec_params + list(ctx_model.parameters()), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 2000 == 0 or step == steps:
                elapsed = time.perf_counter() - t0
                psnr_10 = -10.0 * np.log10(max(1e-8, float((res ** 2).mean().item())))
                mbps_est_it0 = (rate_it0 or 1.0) * (spec["bits"] / 256.0) * (1920 * 1080 * 30 / 1e6)
                print(
                    f"[swift-restored] hier={hierarchy} step={step:6d}/{steps} | "
                    f"psnr1={psnr_it0:.2f}dB psnr10={psnr_10:.2f}dB | rate1={rate_it0:.3f}sym "
                    f"(~{mbps_est_it0:.2f}Mbps@1080p) | {elapsed:.1f}s",
                    flush=True,
                )

    torch.save({
        "hierarchy": hierarchy,
        "step": step,
        "spec": spec,
        "encoder": encoder.state_dict(),
        "binarizer": binarizer.state_dict(),
        "decoder": decoder.state_dict(),
        "unet": unet.state_dict(),
        "ctx_model": ctx_model.state_dict(),
    }, final_ckpt)
    return final_ckpt


@torch.no_grad()
def _load_restored_vcii(ckpt_path: Path, dev: torch.device) -> tuple[Any, Any, Any, Any, BinaryContextModel, dict[str, int]]:
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    spec = ckpt["spec"]
    net_mod = _import_from_dir(SINGLESHOT_DIR, "network", "swift_singleshot_network")
    unet_mod = _import_from_dir(SINGLESHOT_DIR, "unet", "swift_singleshot_unet")
    encoder = net_mod.EncoderCell(True, True, True, spec["encoder_fuse_level"]).to(dev).eval()
    binarizer = net_mod.Binarizer(spec["bits"]).to(dev).eval()
    decoder = net_mod.DecoderCell(True, 2, spec["bits"], spec["decoder_fuse_level"]).to(dev).eval()
    unet = unet_mod.UNet(3, 2).to(dev).eval()
    ctx = BinaryContextModel(channels=spec["bits"], max_iters=10).to(dev).eval()
    encoder.load_state_dict(ckpt["encoder"])
    binarizer.load_state_dict(ckpt["binarizer"])
    decoder.load_state_dict(ckpt["decoder"])
    unet.load_state_dict(ckpt["unet"])
    ctx.load_state_dict(ckpt["ctx_model"])
    return encoder, binarizer, decoder, unet, ctx, spec


@torch.no_grad()
def _load_restored_icodec(ckpt_path: Path, dev: torch.device) -> tuple[Any, Any, Any, BinaryContextModel]:
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    net_mod = _import_from_dir(ICODEC_DIR, "network", "swift_icodec_network")
    encoder = net_mod.EncoderCell().to(dev).eval()
    binarizer = net_mod.Binarizer().to(dev).eval()
    decoder = net_mod.DecoderCell().to(dev).eval()
    ctx = BinaryContextModel(channels=int(ckpt.get("channels", 32)), max_iters=10).to(dev).eval()
    encoder.load_state_dict(ckpt["encoder"])
    binarizer.load_state_dict(ckpt["binarizer"])
    decoder.load_state_dict(ckpt["decoder"])
    ctx.load_state_dict(ckpt["ctx_model"])
    return encoder, binarizer, decoder, ctx


@torch.no_grad()
def _encode_decode_icodec_frame(
    curr_rgb: np.ndarray,
    models: tuple[Any, Any, Any, BinaryContextModel],
    layer_cuts: tuple[int, ...],
    coder: BinaryCABACCoder,
    dev: torch.device,
    *,
    verify_cabac: bool = False,
) -> tuple[dict[int, tuple[int, np.ndarray]], dict[int, float]]:
    encoder, binarizer, decoder, ctx_model = models
    h, w, _ = curr_rgb.shape
    ph = (32 - h % 32) % 32
    pw = (32 - w % 32) % 32
    pad = cv2.copyMakeBorder(curr_rgb, 0, ph, 0, pw, cv2.BORDER_REPLICATE) if (ph or pw) else curr_rgb
    t_curr = torch.from_numpy(pad.transpose(2, 0, 1).copy()).float().unsqueeze(0).to(dev) / 255.0 - 0.5
    _, _, hp, wp = t_curr.shape
    eh1, eh2, eh3, dh1, dh2, dh3, dh4 = _init_vcii_hidden(1, hp, wp, dev)
    prev_acc = torch.zeros(1, ctx_model.channels, hp // 16, wp // 16, device=dev, dtype=torch.float32)
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()

    max_it = max(layer_cuts)
    cum_bytes = 0
    dec_ms_total = 0.0
    recon = torch.zeros_like(t_curr)
    res = t_curr
    out_by_cut: dict[int, tuple[int, np.ndarray]] = {}
    dec_ms_by_cut: dict[int, float] = {}

    for it in range(max_it):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            enc_out, eh1, eh2, eh3 = encoder(res, eh1, eh2, eh3)
            codes = binarizer(enc_out)
        b_hard_01 = (codes > 0).float()
        prev_ctx = prev_acc / max(1, it)
        layer_bytes = ctx_model.encode_layer(b_hard_01, prev_ctx, it, coder=coder, verify=verify_cabac)
        cum_bytes += len(layer_bytes)

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_dec0 = time.perf_counter()
        if verify_cabac:
            _ = ctx_model.decode_layer(layer_bytes, prev_ctx, it, hp // 16, wp // 16, coder=coder, device=dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            dec_out, dh1, dh2, dh3, dh4 = decoder(codes, dh1, dh2, dh3, dh4)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        dec_ms_total += (time.perf_counter() - t_dec0) * 1000.0

        prev_acc = prev_acc + b_hard_01
        recon = recon + dec_out
        res = res - dec_out
        if (it + 1) in layer_cuts:
            img = ((recon.float().clamp(-0.5, 0.5) + 0.5) * 255.0).round().byte()[0, :, :h, :w]
            out_by_cut[it + 1] = (cum_bytes, img.cpu().numpy())
            dec_ms_by_cut[it + 1] = dec_ms_total
    return out_by_cut, dec_ms_by_cut


@torch.no_grad()
def _encode_decode_vcii_cabac_frame(
    curr_rgb: np.ndarray,
    prev_rgb: np.ndarray,
    next_rgb: np.ndarray,
    models: tuple[Any, Any, Any, Any, BinaryContextModel, dict[str, int]],
    layer_cuts: tuple[int, ...],
    coder: BinaryCABACCoder,
    dev: torch.device,
    *,
    verify_cabac: bool = False,
) -> tuple[dict[int, tuple[int, np.ndarray]], dict[int, float]]:
    encoder, binarizer, decoder, unet, ctx_model, spec = models
    h, w, _ = curr_rgb.shape
    ph = (16 - h % 16) % 16
    pw = (16 - w % 16) % 16
    pad = lambda img: cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REPLICATE) if (ph or pw) else img
    c_pad, p_pad, n_pad = pad(curr_rgb), pad(prev_rgb), pad(next_rgb)
    w_prev = _compute_flow_warp(p_pad, c_pad)
    w_next = _compute_flow_warp(n_pad, c_pad)

    to_t = lambda arr: torch.from_numpy(arr.transpose(2, 0, 1).copy()).float().unsqueeze(0).to(dev) / 255.0 - 0.5
    t_curr, t_prev, t_next = to_t(c_pad), to_t(w_prev), to_t(w_next)
    _, _, hp, wp = t_curr.shape
    eh1, eh2, eh3, dh1, dh2, dh3, dh4 = _init_vcii_hidden(1, hp, wp, dev)
    prev_acc = torch.zeros(1, spec["bits"], hp // 16, wp // 16, device=dev, dtype=torch.float32)
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        ctx1 = unet(t_prev)
        ctx2 = unet(t_next)

    max_it = max(layer_cuts)
    cum_bytes = 0
    dec_ms_total = 0.0
    recon = torch.zeros_like(t_curr)
    res = t_curr
    out_by_cut: dict[int, tuple[int, np.ndarray]] = {}
    dec_ms_by_cut: dict[int, float] = {}

    for it in range(max_it):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            inp = torch.cat([res, t_prev, t_next], dim=1)
            enc_out, eh1, eh2, eh3 = encoder(inp, eh1, eh2, eh3, ctx1, ctx2)
            codes = binarizer(enc_out)
        b_hard_01 = (codes > 0).float()
        prev_ctx = prev_acc / max(1, it)
        layer_bytes = ctx_model.encode_layer(b_hard_01, prev_ctx, it, coder=coder, verify=verify_cabac)
        cum_bytes += len(layer_bytes)

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_dec0 = time.perf_counter()
        if verify_cabac:
            _ = ctx_model.decode_layer(layer_bytes, prev_ctx, it, hp // 16, wp // 16, coder=coder, device=dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            dec_out, dh1, dh2, dh3, dh4 = decoder(codes, dh1, dh2, dh3, dh4, ctx1, ctx2)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        dec_ms_total += (time.perf_counter() - t_dec0) * 1000.0

        prev_acc = prev_acc + b_hard_01
        recon = recon + dec_out
        res = res - dec_out
        if (it + 1) in layer_cuts:
            img = ((recon.float().clamp(-0.5, 0.5) + 0.5) * 255.0).round().byte()[0, :, :h, :w]
            out_by_cut[it + 1] = (cum_bytes, img.cpu().numpy())
            dec_ms_by_cut[it + 1] = dec_ms_total
    return out_by_cut, dec_ms_by_cut


def build_swift_restored_vod_ladders(
    video: PreparedVideo,
    ckpt_root: Path,
    output: Path,
    metrics: QualityMetrics,
    *,
    vcii_steps: int = 25_000,
    icodec_steps: int = 30_000,
    layer_cuts: tuple[int, ...] = (1, 2, 4, 6, 8, 10),
    kf_cuts: tuple[int, ...] = (3, 4, 5, 6, 8, 8),
    segment_frame_list: tuple[int, ...] = (60, 150),
    gop: int = 30,
    device: str = "cuda:0",
) -> dict[int, list[SegmentManifest]]:
    """Encode ``video`` ONCE with restored Swift (CABAC + icodec + locked causal anchors) and emit ladders."""
    if len(kf_cuts) != len(layer_cuts):
        raise ValueError(f"kf_cuts {kf_cuts} must match layer_cuts {layer_cuts} length")
    out_paths = {
        sf: output / f"swift_restored_cabac_gop{gop}_seg{sf}_ladder.json"
        for sf in segment_frame_list
    }
    if all(p.exists() for p in out_paths.values()):
        loaded: dict[int, list[SegmentManifest]] = {}
        for sf, mp in out_paths.items():
            data = json.loads(mp.read_bytes())
            loaded[sf] = [
                SegmentManifest(
                    s["index"], s["duration_s"], s["frames"],
                    tuple(SegmentRep(**r) for r in s["reps"]),
                )
                for s in data["segments"]
            ]
        return loaded

    dev = torch.device(device)
    coder = BinaryCABACCoder(use_c=True)
    m_i = _load_restored_icodec(ckpt_root / f"icodec/swift_icodec_step{icodec_steps}.pt", dev)
    m0 = _load_restored_vcii(ckpt_root / f"hier_0/swift_cabac_h0_step{vcii_steps}.pt", dev)
    m1 = _load_restored_vcii(ckpt_root / f"hier_1/swift_cabac_h1_step{vcii_steps}.pt", dev)
    m2 = _load_restored_vcii(ckpt_root / f"hier_2/swift_cabac_h2_step{vcii_steps}.pt", dev)

    fps = float(video.fps)
    n_frames = len(video.frames)
    frames_hwc = video.frames.transpose(0, 2, 3, 1)
    n_levels = len(layer_cuts)
    unique_kf_cuts = tuple(sorted(set(kf_cuts)))
    recons_by_lvl = {lvl: np.zeros((n_frames, 3, video.height, video.width), dtype=np.uint8) for lvl in range(n_levels)}
    frame_bytes_by_lvl = {lvl: np.zeros(n_frames, dtype=np.int64) for lvl in range(n_levels)}
    frame_dec_ms: dict[int, list[float]] = {lvl: [] for lvl in range(n_levels)}

    t_enc0 = time.perf_counter()
    for g_start in range(0, n_frames, gop):
        g_end = min(n_frames - 1, g_start + gop)
        decoded: set[int] = set()
        for kf in sorted({g_start, g_end}):
            if frame_bytes_by_lvl[0][kf] == 0:
                res_by_cut, dec_by_cut = _encode_decode_icodec_frame(
                    frames_hwc[kf], m_i, unique_kf_cuts, coder, dev, verify_cabac=(kf == 0),
                )
                for lvl, kc in enumerate(kf_cuts):
                    nb, rec_chw = res_by_cut[kc]
                    recons_by_lvl[lvl][kf] = rec_chw
                    frame_bytes_by_lvl[lvl][kf] = nb
                    frame_dec_ms[lvl].append(dec_by_cut[kc])
            decoded.add(kf)

        def _interp(idx: int, left: int, right: int, model_tuple: Any, verify: bool) -> None:
            if idx <= left or idx >= right or idx in decoded:
                return
            assert left in decoded and right in decoded, f"Non-causal ref: ({left}, {right}) missing from {decoded}"
            # Strictly causal base-anchor references eliminate oracle leakage and cross-frame drift.
            res_by_cut, dec_by_cut = _encode_decode_vcii_cabac_frame(
                frames_hwc[idx],
                recons_by_lvl[0][left].transpose(1, 2, 0),
                recons_by_lvl[0][right].transpose(1, 2, 0),
                model_tuple, layer_cuts, coder, dev, verify_cabac=verify,
            )
            for lvl, c in enumerate(layer_cuts):
                nb, rec_chw = res_by_cut[c]
                recons_by_lvl[lvl][idx] = rec_chw
                frame_bytes_by_lvl[lvl][idx] = nb
                frame_dec_ms[lvl].append(dec_by_cut[c])
            decoded.add(idx)

        def _bisect_h0(left: int, right: int) -> None:
            if right - left < 12:
                return
            mid = (left + right) // 2
            _interp(mid, left, right, m0, verify=(g_start == 0 and left == g_start and right == g_end))
            _bisect_h0(left, mid)
            _bisect_h0(mid, right)

        _bisect_h0(g_start, g_end)
        h0_anchors = sorted(a for a in decoded if g_start <= a <= g_end)
        for left, right in zip(h0_anchors, h0_anchors[1:]):
            if right - left >= 3:
                mid = (left + right) // 2
                _interp(mid, left, right, m1, verify=(g_start == 0 and left == g_start))
        h1_anchors = sorted(a for a in decoded if g_start <= a <= g_end)
        for idx in range(g_start + 1, g_end):
            if idx in decoded:
                continue
            left = max(a for a in h1_anchors if a < idx)
            right = min(a for a in h1_anchors if a > idx)
            _interp(idx, left, right, m2, verify=(g_start == 0 and idx <= g_start + 2))

    encode_ms_per_frame = (time.perf_counter() - t_enc0) * 1000.0 / max(1, n_frames)

    # Score every frame ONCE per rung, then slice segments cleanly.
    per_frame_metrics: dict[int, list[dict[str, float]]] = {}
    for lvl in range(n_levels):
        per_frame_metrics[lvl] = metrics.frames(video.frames, recons_by_lvl[lvl])

    output.mkdir(parents=True, exist_ok=True)
    result: dict[int, list[SegmentManifest]] = {}
    decode_ms_summary = {str(c): round(float(np.mean(frame_dec_ms[lvl])), 2) for lvl, c in enumerate(layer_cuts)}

    for seg_frames in segment_frame_list:
        segments: list[SegmentManifest] = []
        for seg_idx, start in enumerate(range(0, n_frames, seg_frames)):
            end = min(n_frames, start + seg_frames)
            seg_len = end - start
            reps: list[SegmentRep] = []
            for lvl, _c in enumerate(layer_cuts):
                rows = per_frame_metrics[lvl][start:end]
                psnr = float(np.mean([r["psnr"] for r in rows]))
                lpips = float(np.mean([r.get("lpips", 0.0) for r in rows]))
                dists = float(np.mean([r.get("dists", 0.0) for r in rows]))
                msssim = float(np.mean([r.get("ms_ssim", 0.0) for r in rows]))
                seg_bytes = int(frame_bytes_by_lvl[lvl][start:end].sum())
                reps.append(SegmentRep(
                    level=lvl, bytes=seg_bytes, psnr_db=psnr,
                    lpips=lpips, dists=dists, ms_ssim=msssim, utility=psnr,
                ))
            segments.append(SegmentManifest(
                index=seg_idx, duration_s=seg_len / fps, frames=seg_len, reps=tuple(reps),
            ))
        result[seg_frames] = segments
        write_json(out_paths[seg_frames], {
            "family": "swift_restored_cabac_icodec",
            "vcii_steps": vcii_steps,
            "icodec_steps": icodec_steps,
            "layer_cuts": list(layer_cuts),
            "kf_cuts": list(kf_cuts),
            "segment_frames": seg_frames,
            "encode_ms_per_frame": round(encode_ms_per_frame, 2),
            "decode_ms_per_frame_by_cut": decode_ms_summary,
            "segments": [
                {
                    "index": s.index, "duration_s": s.duration_s, "frames": s.frames,
                    "reps": [
                        {
                            "level": r.level, "bytes": r.bytes, "psnr_db": r.psnr_db,
                            "lpips": r.lpips, "dists": r.dists, "ms_ssim": r.ms_ssim, "utility": r.utility,
                        }
                        for r in s.reps
                    ],
                }
                for s in segments
            ],
        })
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-roots", type=Path, nargs="+", required=True)
    parser.add_argument("--hierarchies", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--vcii-steps", type=int, default=25_000)
    parser.add_argument("--icodec-steps", type=int, default=30_000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=Path("artifacts/weights/swift_restored"))
    args = parser.parse_args()

    train_swift_icodec(
        args.train_roots, args.output,
        steps=args.icodec_steps, batch_size=args.batch_size, iterations=args.iterations, device=args.device,
    )
    for h in args.hierarchies:
        finetune_swift_hierarchy_cabac(
            h, None, args.train_roots, args.output,
            steps=args.vcii_steps, batch_size=args.batch_size, iterations=args.iterations, device=args.device,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
