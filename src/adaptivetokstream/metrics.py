"""Full-frame RGB metrics with pooled and per-frame PSNR reported independently."""

import math
from collections.abc import Iterable

import numpy as np


def psnr(mse: float) -> float:
    return -10 * math.log10(max(mse, 1e-12))


class QualityMetrics:
    def __init__(self, device: str, perceptual: bool = True, batch_size: int = 2):
        import torch

        self.torch = torch
        self.device = device
        self.batch_size = batch_size
        self.lpips = self.dists = None
        if perceptual:
            import lpips
            from DISTS_pytorch import DISTS

            self.lpips = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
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
        if self.lpips is not None and self.dists is not None:
            lpips_vals = self.lpips(a * 2 - 1, b * 2 - 1).reshape(-1).tolist()
            dists_vals = self.dists(a, b).reshape(-1).tolist()
            for row, lp, ds in zip(rows, lpips_vals, dists_vals, strict=True):
                row.update(lpips=lp, dists=ds)
        return rows


def aggregate_quality(rows: Iterable[dict[str, float]]) -> dict[str, float]:
    stats = list(rows)
    if not stats:
        return {}
    means = {name: sum(row[name] for row in stats) / len(stats) for name in stats[0]}
    return {"pooled_psnr": psnr(means["mse"]), "mean_frame_psnr": means.pop("psnr"), **means}
