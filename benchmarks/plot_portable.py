"""Plot observed Portable Progressive Streaming calibration evidence."""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

CASES = {"native_ld": "Official Native LD", "native_hts": "Official Native HT-S",
         "pht_ld": "PHT-LD", "pht_hts": "PHT-HT-S"}
DEVICES = ("h100", "a6000")
DIRECTIONS = tuple((encoder, decoder) for encoder in DEVICES for decoder in DEVICES)
NAMES = {"h100": "H100", "a6000": "A6000"}


def _compatibility(axis, path):
    with path.open(newline="") as source:
        matrix = {(r["encoder"], r["decoder"], r["backend"]): r for r in csv.DictReader(source)}
    image = np.empty((len(CASES), len(DIRECTIONS)), dtype=int)
    labels = {}
    for y, case in enumerate(CASES):
        for x, direction in enumerate(DIRECTIONS):
            row = matrix[direction + (case,)]
            frames = row["decoded_frames"]
            category = 0 if row["status"] == "PASS" else (1 if row["decode_status"] == "PASS" else 2)
            image[y, x] = category
            labels[(y, x)] = (f"{frames}/32\nExact RGB", f"{frames}/32\nRGB differs", f"{frames}/32\nrANS error")[category]
    axis.imshow(image, aspect="auto", interpolation="none", cmap=ListedColormap(["#dce9ec", "#f3eacb", "#eebeb9"]),
                vmin=0, vmax=2)
    for (y, x), value in labels.items():
        axis.text(x, y, value, ha="center", va="center", fontsize=7)
    axis.set_xticks(range(len(DIRECTIONS)), [f"{NAMES[a]}\n→ {NAMES[b]}" for a, b in DIRECTIONS])
    axis.set_yticks(range(len(CASES)), CASES.values())
    axis.tick_params(length=0)
    axis.set_xlabel("Encoder → decoder")
    axis.set_title("a  Frames returned and RGB agreement", loc="left", fontweight="bold")


def _entropy(axis, path):
    rows = json.loads(path.read_text())
    fields = ("001_predictive_entropy_indexes", "001_predictive_keep_mask")
    pairs = [(encoder, decoder, codec) for encoder, decoder in DIRECTIONS if encoder != decoder
             for codec in ("pht_ld", "pht_hts")]
    indexed = {(r["encoder"], r["decoder"], r["backend"], r["tensor"]): r for r in rows}
    y = np.arange(len(pairs))
    for i, (field, color, label) in enumerate(zip(fields, ("#2c6674", "#c97c51"), ("Entropy index", "Keep mask"), strict=True)):
        axis.barh(y + (i - 0.5) * 0.32, [100 * indexed[pair + (field,)]["mismatch_rate"] for pair in pairs],
                  height=0.28, color=color, label=label)
    axis.set_yticks(y, [f"{NAMES[enc]} → {NAMES[dec]}\n{CASES[codec]}" for enc, dec, codec in pairs])
    axis.set_ylim(3.45, -1.15)
    axis.set_xlabel("Mismatch against same-GPU decode (%)")
    axis.set_title("b  First P-unit entropy context", loc="left", fontweight="bold")
    axis.set_xlim(0, 27)
    axis.legend(loc="upper center", ncols=2)


def _prefixes(axes, path):
    with path.open(newline="") as source:
        rows = list(csv.DictReader(source))
    for axis, codec, panel in zip(axes, ("pht_ld", "pht_hts"), ("a", "b"), strict=True):
        data = [row for row in rows if row["backend"] == codec]
        x = np.array([int(row["bytes"]) for row in data]) / 1024
        y = [float(row["pooled_psnr"]) for row in data]
        reference = next(i for i, row in enumerate(data) if row["closed_reference_chain"] == "True")
        axis.plot(x[:reference + 1], y[:reference + 1], "o--", color="#778692", ms=3)
        axis.plot(x[reference:], y[reference:], "o-", color="#2c6674", ms=3)
        axis.scatter(x[reference], y[reference], color="#c97c51", marker="D", s=23, zorder=4)
        axis.set_title(f"{panel}  {CASES[codec]}", loc="left", fontweight="bold")
        axis.set_xlabel("Serialized prefix bytes per clip (KiB)")
        axis.set_ylabel("Pooled PSNR (dB)")


def _save(fig, path):
    from audit_panel_alignment import require_matplotlib_panel_alignment

    require_matplotlib_panel_alignment(fig, json_out=path.with_suffix(".alignment.json"), strict=True)
    for extension in (".pdf", ".svg", ".png"):
        fig.savefig(path.with_suffix(extension), dpi=600)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--qa-tools", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.qa_tools.resolve()))
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                         "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 8,
                         "axes.linewidth": 0.7, "legend.frameon": False})
    path = args.results / "figures" / "phase0_compatibility"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 77 / 25.4), layout="constrained")
    _compatibility(axes[0], args.results / "phase0/cross_gpu_matrix.csv")
    _entropy(axes[1], args.results / "phase0/entropy_context_comparison.json")
    _save(fig, path)
    prefix_curves = args.results / "static_rd/curves.csv"
    if prefix_curves.is_file():
        fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 62 / 25.4), layout="constrained")
        _prefixes(axes, prefix_curves)
        _save(fig, path.with_name("calibration_prefixes"))


if __name__ == "__main__":
    main()
