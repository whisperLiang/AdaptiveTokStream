"""Full-frame RGB metrics with pooled and per-frame PSNR reported independently."""

import json
import math
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np


def psnr(mse: float) -> float:
    return -10 * math.log10(max(mse, 1e-12))


def _resolve_vmaf_binary() -> str | None:
    found = shutil.which("vmaf")
    if found is not None:
        return found
    bundled = Path(__file__).resolve().parents[2] / "artifacts/bin/vmaf"
    if bundled.is_file() and os.access(bundled, os.X_OK):
        return str(bundled)
    return None


def _vmaf_scratch_root() -> str | None:
    shm = Path("/dev/shm")
    try:
        if shm.is_dir() and os.access(shm, os.W_OK):
            stat = os.statvfs(shm)
            if stat.f_bavail * stat.f_frsize >= 4 * 1024**3:
                return str(shm)
    except OSError:
        pass
    return None


def compute_vmaf(reference_rgb: np.ndarray, distorted_rgb: np.ndarray) -> list[float] | None:
    """Run external Netflix vmaf CLI on matched (T,3,H,W) uint8 RGB arrays if available."""
    binary = _resolve_vmaf_binary()
    if binary is None or reference_rgb.shape != distorted_rgb.shape:
        return None
    _, _, height, width = reference_rgb.shape
    threads = str(min(16, os.cpu_count() or 4))
    with tempfile.TemporaryDirectory(prefix="sumi-vmaf-", dir=_vmaf_scratch_root()) as scratch:
        ref_yuv = Path(scratch) / "ref.yuv"
        dis_yuv = Path(scratch) / "dis.yuv"
        out_json = Path(scratch) / "vmaf.json"
        _write_yuv420p(reference_rgb, ref_yuv)
        _write_yuv420p(distorted_rgb, dis_yuv)
        subprocess.run(
            [binary, "-r", str(ref_yuv), "-d", str(dis_yuv), "-w", str(width), "-h", str(height),
             "-p", "420", "-b", "8", "--threads", threads, "--json", "-o", str(out_json)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        frames = json.loads(out_json.read_bytes())["frames"]
        return [float(f["metrics"]["vmaf"]) for f in frames]


def _write_yuv420p(rgb_tchw: np.ndarray, dest: Path) -> None:
    try:
        import cv2

        with dest.open("wb") as handle:
            for frame in rgb_tchw:
                yuv = cv2.cvtColor(np.ascontiguousarray(frame.transpose(1, 2, 0)), cv2.COLOR_RGB2YUV_I420)
                handle.write(yuv.tobytes())
        return
    except ImportError:
        pass
    import av

    _, _, height, width = rgb_tchw.shape
    with dest.open("wb") as handle:
        for frame in rgb_tchw:
            vf = av.VideoFrame.from_ndarray(frame.transpose(1, 2, 0), format="rgb24").reformat(
                width=width, height=height, format="yuv420p"
            )
            for plane in vf.planes:
                handle.write(bytes(plane))


def _load_ms_ssim():
    try:
        from pytorch_msssim import ms_ssim

        return ms_ssim
    except ImportError:
        return None


class QualityMetrics:
    def __init__(self, device: str, perceptual: bool = True, batch_size: int = 2, *, include_dists: bool = True):
        import torch

        self.torch = torch
        self.device = device
        self.batch_size = batch_size
        self.lpips = self.dists = self.ms_ssim = None
        if perceptual:
            import lpips

            self.ms_ssim = _load_ms_ssim()
            self.lpips = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
            if include_dists:
                from DISTS_pytorch import DISTS

                class SharedReferenceDISTS(DISTS):
                    reference = None
                    features = None

                    def forward_once(self, x):
                        if x is not self.reference:
                            return super().forward_once(x)
                        if self.features is None:
                            self.features = super().forward_once(x)
                        return self.features

                self.dists = SharedReferenceDISTS().to(device).eval().requires_grad_(False)

    def _tensor(self, value):
        torch = self.torch
        x = torch.from_numpy(value) if isinstance(value, np.ndarray) else value
        image = x.to(self.device, dtype=torch.float32)
        if x.dtype == torch.uint8:
            image = image.div_(255)
        return image.clamp(0, 1)

    def frames(self, reference, reconstruction) -> list[dict[str, float]]:
        return self.compare_prefixes(reference, [reconstruction])[0]

    def compare_prefixes(self, reference, reconstructions) -> list[list[dict[str, float]]]:
        if any(reference.shape != pixels.shape for pixels in reconstructions):
            raise ValueError("source and reconstruction geometry differ")
        rows: list[list[dict[str, float]]] = [[] for _ in reconstructions]
        with self.torch.inference_mode():
            for index in range(0, len(reference), self.batch_size):
                stop = index + self.batch_size
                a = self._tensor(reference[index:stop])
                self._compare_batch(rows, a, reconstructions, index, stop)
        return rows

    def _compare_batch(self, rows, source, reconstructions, start, stop):
        dists = self.dists
        if dists is not None:
            dists.reference = source
        try:
            for collected, pixels in zip(rows, reconstructions, strict=True):
                collected.extend(self._batch(source, self._tensor(pixels[start:stop])))
        finally:
            if dists is not None:
                dists.reference = dists.features = None

    def _batch(self, a, b) -> list[dict[str, float]]:
        mses = (a - b).square().mean(dim=(1, 2, 3)).tolist()
        rows = [{"mse": m, "psnr": psnr(m)} for m in mses]
        if self.lpips is not None:
            lpips_vals = self.lpips(a * 2 - 1, b * 2 - 1).reshape(-1).tolist()
            for row, lp in zip(rows, lpips_vals, strict=True):
                row["lpips"] = lp
        if self.dists is not None:
            dists_vals = self.dists(a, b).reshape(-1).tolist()
            for row, ds in zip(rows, dists_vals, strict=True):
                row["dists"] = ds
        if self.ms_ssim is not None and min(a.shape[-2:]) >= 161:
            msssim_vals = self.ms_ssim(a, b, data_range=1.0, size_average=False).reshape(-1).tolist()
            for row, val in zip(rows, msssim_vals, strict=True):
                row["ms_ssim"] = float(val)
        return rows


def aggregate_quality(rows: Iterable[dict[str, float]]) -> dict[str, float]:
    stats = list(rows)
    if not stats:
        return {}
    means = {name: sum(row[name] for row in stats) / len(stats) for name in stats[0]}
    return {"pooled_psnr": psnr(means["mse"]), "mean_frame_psnr": means.pop("psnr"), **means}
