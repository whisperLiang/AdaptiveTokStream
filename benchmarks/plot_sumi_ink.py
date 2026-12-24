"""Reproduce Sumi Figure 5 (color input and ink maps) from the prepared DAVIS clips.

Run from the repository root outside timed GPU benchmarks. Use the native
PHT-Tok environment with PyTorch, PyAV, Matplotlib and the dual CUDA
extension with pht_render_display.

    export SUMI_EXTENSION_DIR="$PWD/artifacts/bi_s1s5_experiment/pht_build/dual/site"
    export PYTHONPATH="$PWD/src:$PWD/artifacts/env/native:$SUMI_EXTENSION_DIR"
    python -m benchmarks.plot_sumi_ink

The default output is paper/figures/sumi-ink.pdf. Use --output PATH to write a
PDF, PNG or SVG elsewhere and --double-column for the 177.8 mm layout. The
original rendering used Matplotlib 3.11.2, Arial, Georgia and STIXGeneral.
No intermediate frames or residual tensors are written to disk.
"""

from __future__ import annotations

import argparse
import warnings
from contextlib import closing
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.patches import Polygon

ROOT = Path(__file__).resolve().parents[1]
# These are prepared validation clips. Keep the same source indices in both layouts.
CLIPS = ("test_heldout/breakdance", "validation/car-roundabout", "test_heldout/camel")
TITLES = ("Breakdance", "Car-roundabout", "Camel")
FRAME = 16
QP = 48
STAGES = 8
REFERENCE_STAGE = 5
LIMIT = 16.0
TEXT = "#151e20"
RUST = "#ad3928"
PAPER = "#f7f4e9"
# Warm unpainted paper, diluted blue-grey, deep pine soot, then near-black.
INK = LinearSegmentedColormap.from_list(
    "sumi",
    [
        (0.0, PAPER),
        (0.065, "#eeebdf"),
        (0.16, "#d8d8cc"),
        (0.28, "#abb4ac"),
        (0.425, "#768887"),
        (0.6, "#43585b"),
        (0.8, "#233033"),
        (1.0, "#0e1012"),
    ],
    N=1024,
)
SCALE = PowerNorm(0.5, vmin=0, vmax=LIMIT, clip=True)
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 7.5,
    "pdf.fonttype": 42,
    "pdf.compression": 8,
    "svg.fonttype": "none",
    "axes.linewidth": 0.6,
    "legend.frameon": False,
    "image.composite_image": False,
    "savefig.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
}


def stage_changes(decoder):
    """Reuse the complete decoder context. Only the selected residuals change."""
    import torch
    import torch.nn.functional as F

    with decoder.lane.activate():
        peer = decoder.peer
        session, layout = peer.session, peer.layout
        if not session.reference_committed or session.stage != STAGES:
            raise RuntimeError("Stage ablation requires a complete P-frame and committed reference")
        header = session.header
        residuals = session.residuals().clone(memory_format=torch.channels_last)

        def display(symbols):
            # Request the FP16 display path explicitly. Keep the S5 reference untouched.
            pixels = peer.adapter.proxy.pht_render_display(symbols, header.qp, STAGES, STAGES)
            cropped = pixels[..., : header.height, : header.width]
            return decoder.backend.color.ycbcr2rgb(cropped + 0.5).float()

        full = display(residuals)
        previous = torch.zeros_like(residuals)
        changes = []
        for stage in range(1, STAGES + 1):
            current = layout.spatial_mask(STAGES, stage)
            band = current - previous
            if (band < 0).any() or not (band.sum(dim=1) == 16).all():
                raise RuntimeError(f"Invalid 16-channel mask at S{stage}")
            without = display(residuals - residuals * band)
            changes.append((without - full).abs().mean(dim=1)[0] * 255)
            previous = current
        if not (previous == 1).all() or not torch.equal(display(residuals), full):
            raise RuntimeError("Incomplete partition or non-reproducible full reconstruction")
        # Average the unsigned differences over non-overlapping 4 by 4 pixel blocks.
        return F.avg_pool2d(torch.stack(changes), 4).cpu().numpy()


class ReferenceMismatch(RuntimeError):
    """An encoder and decoder did not commit identical references."""


def decode_frame(video, index, encoder, decoder):
    """Commit the reference for this frame and check it before advancing."""
    import torch

    unit = encoder.encode(video.batch(index, index + 1), qp=QP, force_intra=index == 0)
    desc = unit.descriptor
    # The decoder commits S5 even when all records arrive together.
    decoder.decode_fragment(desc, 0, unit.payload, desc.full_stage, render=False)
    try:
        changes = stage_changes(decoder) if index == FRAME else None
        sent = encoder.peer.adapter.reference
        received = decoder.peer.adapter.reference
        if sent.intra != received.intra or not all(
            torch.equal(a, b) for a, b in zip(sent.tensors, received.tensors, strict=True)
        ):
            raise ReferenceMismatch(f"Reference mismatch in {video.path.name} at frame {index}")
        return changes
    finally:
        decoder.retire(desc.unit_id)


def measure(data_root: Path, weights: Path):
    """Decode I0 through P16 in order for each sequence using the Seq LD model."""
    from sumi.backends.registry import BackendConfig, build_backend
    from sumi.cli import _seed
    from sumi.media import read_prepared

    _seed(272026)
    backend = build_backend(BackendConfig("pht_ld", "drec", STAGES, REFERENCE_STAGE, weights))
    if getattr(backend, "band_interleaved", False):
        raise ValueError("Figure 5 requires sequentially ordered LD weights")
    photos, maps = [], []
    with closing(backend.create_encoder()) as encoder, closing(backend.create_decoder()) as decoder:
        if not hasattr(decoder.peer.adapter.proxy, "pht_render_display"):
            raise RuntimeError("Use the dual CUDA extension that includes pht_render_display")
        for clip in CLIPS:
            video = read_prepared(data_root / clip)
            if (video.height, video.width) != (1080, 1920) or len(video.pts_us) <= FRAME:
                raise ValueError(f"{clip} must contain at least {FRAME + 1} prepared 1080p frames")
            photos.append(np.moveaxis(video.frames[FRAME], 0, -1).copy())
            encoder.reset()
            decoder.reset()
            try:
                decode_frame(video, 0, encoder, decoder)
            except ReferenceMismatch as exc:
                # Retry the initial I-frame once, before any dependent frame is used.
                warnings.warn(f"{exc}. Resetting both peers and retrying I0.", stacklevel=2)
                encoder.reset()
                decoder.reset()
                decode_frame(video, 0, encoder, decoder)
            for index in range(1, FRAME):
                decode_frame(video, index, encoder, decoder)
            maps.append(decode_frame(video, FRAME, encoder, decoder))
    return photos, np.stack(maps)


def draw(photos, maps, *, wide=False, plain=False):
    """Plot each pair of complementary masks against the same color input."""
    if len(photos) != len(CLIPS) or maps.shape != (len(CLIPS), STAGES, 270, 480):
        raise ValueError("Expected three scenes with eight 480 by 270 maps each")
    if not np.isfinite(maps).all() or maps.min() < 0:
        raise ValueError("Expected finite, nonnegative RGB differences")
    mm = 177.8 if wide else 84.68
    w = mm * 72 / 25.4
    margin = 2 if wide else 1.15
    gap = 2.05 if wide else 1.05
    first = 1.75 * gap
    ratio = 16 / 9
    tile = (w - 2 * margin - first - gap * (3 + ratio)) / 6
    th = tile / ratio
    rh = th * 2 + gap
    rw = rh * ratio
    cap = 0 if plain else (14.3 if wide else 10.8)
    foot = 0 if plain else (12.3 if wide else 10.0)
    between = (5.2 if wide else 3.0) if plain else (4.7 if wide else 2.0)
    block = cap + rh + foot
    h = 2 * margin + 3 * block + 2 * between
    base = 8.1 if wide else 6.3
    fig = plt.figure(figsize=(w / 72, h / 72), dpi=300, facecolor="white")
    artists = []

    def axis(x, y, width, height):
        ax = fig.add_axes((x / w, 1 - (y + height) / h, width / w, height / h))
        ax.set_axis_off()
        return ax

    def label(x, y, s, size=base, family="sans-serif", weight="normal", align="center", color=TEXT):
        artists.append(
            fig.text(
                x / w,
                1 - y / h,
                s,
                size=size,
                ha=align,
                va="center",
                fontfamily=family,
                fontweight=weight,
                color=color,
                zorder=5,
            )
        )

    def polygon(points, c):
        fig.add_artist(
            Polygon(
                [(x / w, 1 - y / h) for x, y in points],
                closed=True,
                linewidth=0,
                edgecolor="none",
                facecolor=c,
                transform=fig.transFigure,
                zorder=2,
            )
        )

    def seal(x, center, d, i):
        # In the margin only. Small imperfections suggest hand-cut vermilion chops.
        corners = [
            (0.02, 0.055),
            (0.085, 0.016),
            (0.315, 0.03),
            (0.327, 0.056),
            (0.35, 0.023),
            (0.91, 0.008),
            (0.982, 0.045),
            (0.997, 0.365),
            (0.974, 0.393),
            (0.997, 0.42),
            (0.987, 0.925),
            (0.958, 0.988),
            (0.736, 0.975),
            (0.700, 0.945),
            (0.684, 0.978),
            (0.102, 0.998),
            (0.025, 0.945),
            (0.01, 0.655),
            (0.046, 0.618),
            (0.018, 0.59),
        ]
        polygon([(x + a * d, center + (b - 0.5) * d) for a, b in corners], RUST)
        label(
            x + d * 0.5,
            center + (0.051 if i == 1 else -0.023) * d,
            chr(97 + i),
            d * 0.775,
            ["Georgia", "DejaVu Serif"],
            "bold",
            color="white",
        )

    for i, photo in enumerate(photos):
        top = margin + i * (block + between) + cap
        ax = axis(margin, top, rw, rh)
        ax.imshow(photo, interpolation="hanning", aspect="auto")
        if not plain:
            cy = top - cap * 0.558
            d = 10.25 if wide else 8.05
            seal(margin, cy, d, i)
            label(
                margin + d * 1.38,
                cy,
                TITLES[i],
                base + 0.35,
                ["Georgia", "DejaVu Serif"],
                align="left",
            )
        for row in range(2):
            for col in range(4):
                ix = row * 4 + col
                x = margin + rw + first + col * (tile + gap)
                y = top + row * (th + gap)
                ax = axis(x, y, tile, th)
                m = ax.imshow(
                    maps[i, ix],
                    cmap=INK,
                    norm=SCALE,
                    interpolation="hanning",
                    interpolation_stage="data",
                    aspect="auto",
                )
                np.testing.assert_array_equal(m.get_array(), maps[i, ix])
                if not plain:
                    label(
                        x + 0.5 * tile,
                        cy if row == 0 else top + rh + foot * 0.51,
                        "S" + str(ix + 1),
                        base * 1.075,
                        "STIXGeneral",
                        "bold",
                    )
    if not plain:
        # A continuous key under the last reference. The entire key spans [0,16].
        yc = top + rh + foot * 0.51
        sz = 6.7 if wide else 5.5
        label(margin, yc, "Mean |ΔRGB|", sz, align="left")
        x0 = margin + rw * (0.355 if wide else 0.56)
        x1 = margin + rw - (18 if wide else 13)
        kh = 6.4 if wide else 5.0
        key = axis(x0, yc - kh / 2, x1 - x0, kh)
        # Only the legend edge suggests a brush. Its center line is the full scale.
        wash = key.imshow(
            np.linspace(0, 1, 1024)[None, :],
            cmap=INK,
            aspect="auto",
            interpolation="nearest",
            vmin=0,
            vmax=1,
        )
        shape = [
            (0, 0.33),
            (0.09, 0.29),
            (0.014, 0.27),
            (0.17, 0.24),
            (0.04, 0.228),
            (0.205, 0.205),
            (0.083, 0.17),
            (0.32, 0.17),
            (0.276, 0.14),
            (0.55, 0.118),
            (0.48, 0.09),
            (0.725, 0.094),
            (0.588, 0.065),
            (0.94, 0.083),
            (0.755, 0.036),
            (0.955, 0.048),
            (0.993, 0.09),
            (1, 0.36),
            (0.98, 0.42),
            (1, 0.45),
            (1, 0.78),
            (0.976, 0.9),
            (0.83, 0.92),
            (0.91, 0.952),
            (0.641, 0.927),
            (0.938, 0.984),
            (0.54, 0.929),
            (0.304, 0.919),
            (0.587, 0.897),
            (0.39, 0.868),
            (0.114, 0.864),
            (0.29, 0.8),
            (0.064, 0.826),
            (0.19, 0.782),
            (0.016, 0.779),
            (0.094, 0.746),
            (0.0, 0.734),
        ]
        wash.set_clip_path(Polygon(shape, closed=True, transform=key.transAxes))
        label(x0 - 2.2, yc, "0", sz, align="right")
        label(x1 + 2.2, yc, "≥16", sz, align="left")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    textboxes = []
    for t in artists:
        b = t.get_window_extent(renderer)
        assert fig.bbox.contains(*b.min) and fig.bbox.contains(*b.max), t.get_text()
        assert not any(b.overlaps(prev) for prev in textboxes), t.get_text()
        assert not any(b.overlaps(a.bbox) for a in fig.axes), t.get_text()
        textboxes.append(b)
    for g in range(len(CLIPS)):
        input_box = fig.axes[g * 9].get_position()
        assert abs(input_box.y1 - fig.axes[g * 9 + 1].get_position().y1) < 1e-8
        assert abs(input_box.y0 - fig.axes[g * 9 + 8].get_position().y0) < 1e-8
    return fig


def main():
    parser = argparse.ArgumentParser(description="Render the Sumi stage ablation figure.")
    parser.add_argument("--data-root", type=Path, default=ROOT / "artifacts/data")
    parser.add_argument(
        "--weights", type=Path, default=ROOT / "artifacts/weights/pht_tok_ld_v3_dual"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "paper/figures/sumi-ink.pdf")
    parser.add_argument("--double-column", action="store_true", help="Use the 177.8 mm layout")
    parser.add_argument("--clean", action="store_true", help="Omit all labels and the color scale")
    args = parser.parse_args()
    output = args.output
    if output.suffix.lower() not in (".pdf", ".png", ".svg"):
        parser.error("--output must be a PDF, PNG or SVG path")
    photos, maps = measure(args.data_root, args.weights)
    output.parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        fig = draw(photos, maps, wide=args.double_column, plain=args.clean)
        try:
            dpi = 900 if output.suffix.lower() == ".png" and not args.double_column else 600
            fig.savefig(output, dpi=dpi)
        finally:
            plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
