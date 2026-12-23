"""Shared legend artists and QA for the bandwidth sweep."""

import os
import subprocess
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import numpy as np
from matplotlib.legend_handler import HandlerPatch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

INK = "#172734"
BLUE = "#235E90"
TEAL = "#217D75"
ORANGE = "#C25F24"
COLORS = (BLUE, "#E19937", TEAL)
SCRIPTS = Path(
    os.environ.get("NATURE_FIGURE_SCRIPTS", Path.home() / ".codex/skills/nature-figure/scripts")
)


def audit(tool, params, log):
    with log.open("w") as f:
        subprocess.run(
            [sys.executable, SCRIPTS / tool, *params],
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
        )


def stripes(x, y, w, h, sx=1, sy=1):
    """Bound the diagonal strokes to the bar, including in PDF path extraction."""
    width, height = w * sx, h * sy
    for intercept in np.arange(2.5 - height, width, 5.0):
        x0, x1 = max(0, intercept), min(width, height + intercept)
        if x1 <= x0:
            continue
        yield Line2D(
            [x + x0 / sx, x + x1 / sx],
            [y + (x0 - intercept) / sy, y + (x1 - intercept) / sy],
            color="white",
            lw=0.66,
            solid_capstyle="butt",
            zorder=2,
        )


class Hatched(Patch):
    pass


class StripeKey(HandlerPatch):
    def create_artists(
        self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans
    ):
        base = super().create_artists(
            legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans
        )
        strokes = list(stripes(-xdescent, -ydescent, width, height))
        for line in strokes:
            line.set_transform(trans)
        return [*base, *strokes]


def legend(ax, handles, y):
    art = ax.legend(
        handles=handles,
        handler_map={Hatched: StripeKey()},
        ncol=len(handles),
        loc="center",
        bbox_to_anchor=(0.5, y),
        frameon=False,
        handlelength=1.5,
        handletextpad=0.42,
        borderpad=0,
        columnspacing=1.35,
        fontsize=8,
    )
    # Keep both rows as independent artists. Otherwise the last row is rendered twice.
    ax.legend_ = None
    ax.add_artist(art)
