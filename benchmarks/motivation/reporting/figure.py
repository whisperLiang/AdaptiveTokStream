"""Audited event-level incidence. Mutually exclusive stacks count each session once."""

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pymupdf
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator
from matplotlib.transforms import Bbox

from ..config import AFTER_MBPS, DROP_TO_MBPS, DROPS, METHODS
from ..records import EVENT_TABLE, THROUGHPUT_TABLE, digest, read, require, rows, write
from .style import (
    BLUE,
    COLORS,
    INK,
    ORANGE,
    SCRIPTS,
    TEAL,
    Hatched,
    audit,
    legend,
    stripes,
)


def export(fig, path, standalone=False):
    opts = {"facecolor": "white"}
    if standalone:
        # Deliberately hide panel b before writing. No hidden throughput data in the PDF.
        fig.axes[1].set_visible(False)
        fig.texts[1].set_visible(False)
        opts["bbox_inches"] = Bbox.from_bounds(0, 0, 3.5, 2.61)
    fig.canvas.draw()
    fig.savefig(path.with_suffix(".pdf"), **opts)
    fig.savefig(path.with_suffix(".svg"), **opts)
    fig.savefig(path.with_suffix(".png"), dpi=600, **opts)
    fig.savefig(
        path.with_suffix(".tiff"),
        dpi=600,
        pil_kwargs={"compression": "tiff_lzw"},
        **opts,
    )
    pdf = path.with_suffix(".pdf")
    audit(
        "audit_pdf_text.py",
        [pdf, "--min-pt", "5", "--json"],
        path.with_suffix(".type.json"),
    )
    audit(
        "audit_figure_collisions.py",
        [
            pdf,
            "--json-out",
            path.with_suffix(".collision.json"),
            "--overlay-pdf",
            path.with_suffix(".collision.pdf"),
        ],
        path.with_suffix(".collision.log"),
    )
    with pymupdf.open(pdf) as doc:
        page = doc[0]
        texts = [
            s
            for block in page.get_text("dict")["blocks"]
            for line in block.get("lines", [])
            for s in line["spans"]
        ]
        require(
            min(t["size"] for t in texts) >= 5
            and all(page.rect.contains(pymupdf.Rect(t["bbox"])) for t in texts),
            "text bounds",
        )
        require(all(doc.extract_font(f[0])[3] for f in page.get_fonts()), "font embedding")
        require(("Swift" not in page.get_text()) == standalone, "panel visibility")
        require(all(m in page.get_text() for m in METHODS), "method labels")
        for mode, suffix in [
            (pymupdf.csGRAY, ".gray.png"),
            (pymupdf.csRGB, ".proof.png"),
        ]:
            page.get_pixmap(matrix=pymupdf.Matrix(2, 2), colorspace=mode).save(
                path.with_suffix(suffix)
            )


def figure(root, zh):
    def lang(en, cn):
        return cn if zh else en

    left = {(r["method"], float(r["drop_pct"])): r for r in rows(root / EVENT_TABLE)}
    require(
        all(
            int(r["sessions"]) == 30
            and int(r["after_mbps"]) == DROP_TO_MBPS[float(r["drop_pct"])]
            and 100 * int(r["events"]) / 30 == float(r["total_pct"])
            for r in left.values()
        ),
        "event denominator",
    )
    right = {(r["method"], int(r["K"])): float(r["fps"]) for r in rows(root / THROUGHPUT_TABLE)}
    require(len(left) == 12 and len(right) == 13, "incomplete comparison")
    mpl.rcParams.update(
        {
            "font.family": ["Liberation Sans", "WenQuanYi Zen Hei"] if zh else ["Liberation Sans"],
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "font.size": 8.5,
            "axes.labelsize": 9,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.65,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.size": 2.7,
            "ytick.major.size": 2.7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "hatch.linewidth": 0.65,
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(7, 2.65), dpi=600)
    fig.subplots_adjust(left=0.085, right=0.987, bottom=0.285, top=0.820, wspace=0.265)
    for ax in (a, b):
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.55, color="#D4DDE2")
        ax.tick_params(pad=2.5)
    pa, pb = a.get_position(), b.get_position()
    fig.text(
        pa.x0 + pa.width / 2.0,
        0.022,
        lang("(a) Drops with a budget mismatch", "(a) 降速事件中的编码后预算失配"),
        ha="center",
        va="bottom",
        fontsize=9.0,
    )
    fig.text(
        pb.x0 + pb.width / 2.0,
        0.022,
        lang(
            "(b) Encoding throughput vs. quality layers",
            "(b) 不同画质层数下的编码吞吐量",
        ),
        ha="center",
        va="bottom",
        fontsize=9.0,
    )
    legend(a, [Patch(color=c, label=m) for c, m in zip(COLORS, METHODS)], 1.25)
    legend(
        a,
        [
            Patch(facecolor="#586775", label=lang("All on time", "所有失配帧按时重建")),
            Hatched(
                facecolor="#586775",
                linewidth=0,
                label=lang("At least one late", "至少一个失配帧超时"),
            ),
        ],
        1.11,
    )
    upper = max(float(r["hi95_pct"]) for r in left.values())
    a.set_xlim(-0.56, len(DROPS) - 0.44)
    a.set_ylim(0, min(100, 1.12 * upper) if upper else 1)
    sx, sy = a.bbox.size * 72 / fig.dpi / np.array([np.ptp(a.get_xlim()), np.ptp(a.get_ylim())])
    for i, (m, c) in enumerate(zip(METHODS, COLORS)):
        xs = np.arange(len(DROPS)) + (i - 1) * 0.247

        def col(key, method=m):
            return np.array([float(left[method, d][key]) for d in DROPS])

        low, high = col("ready_pct"), col("late_pct")
        y = col("total_pct")
        require(np.allclose(low + high, y) and np.all(y <= 100), "event stacks")
        a.bar(xs, low, 0.216, color=c, linewidth=0)
        a.bar(xs, high, 0.216, bottom=low, color=c, linewidth=0)
        for x, base, height in zip(xs, low, high):
            if height > 0:
                for line in stripes(x - 0.108, base, 0.216, height, sx, sy):
                    a.add_line(line)
        a.bar(xs, y, 0.216, facecolor="none", edgecolor=c, linewidth=0.55, zorder=3)
        pos = y > 0
        a.errorbar(
            xs[pos],
            y[pos],
            yerr=[(y - col("lo95_pct"))[pos], (col("hi95_pct") - y)[pos]],
            fmt="none",
            capsize=2,
            ecolor=INK,
            elinewidth=0.75,
            capthick=0.75,
            zorder=4,
        )
        a.plot(
            xs[~pos],
            y[~pos],
            "o",
            ms=3.4,
            mew=1,
            mfc="white",
            mec=c,
            zorder=5,
            clip_on=False,
        )
    a.set_xticks(range(len(DROPS)), AFTER_MBPS)
    a.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=4))
    a.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    a.set_xlabel(lang("Window bandwidth (Mbps)", "窗口带宽 (Mbps)"))
    a.set_ylabel(lang("Events with a mismatch (%)", "发生失配的事件占比 (%)"))
    if any(value <= 0 for value in right.values()):
        raise ValueError("nonpositive throughput on log axis")
    b.set_yscale("log")
    b.set_xlim(0.7, 6.3)
    b.set_xticks(range(1, 7))
    b.set_ylim(min(right.values()) * 0.58, max(30, max(right.values())) * 1.8)
    b.yaxis.set_major_locator(LogLocator(base=10, numticks=8))
    b.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    b.minorticks_off()
    limit = b.axhline(
        30,
        ls=(0, (4, 3)),
        lw=1,
        color="#66737B",
        label=lang("30 fps input", "30 fps 输入"),
    )
    lines = []
    for name, marker, c, ls, label in [
        ("Swift", "o", BLUE, "-", lang("Swift (restored)", "Swift（复现）")),
        ("SHVC", "s", ORANGE, (0, (4, 2)), "SHVC (SHM 12.4)"),
        ("Kvazaar", "D", TEAL, "None", "Scalable Kvazaar"),
    ]:
        k = [2] if name == "Kvazaar" else list(range(1, 7))
        values = [right[name, i] for i in k]
        (line,) = b.plot(
            k,
            values,
            color=c,
            marker=marker,
            linestyle=ls,
            lw=1.4,
            ms=5,
            markeredgecolor="white",
            mew=0.55,
            label=label,
            zorder=4,
        )
        lines.append(line)
    legend(b, lines[:2], 1.25)
    legend(b, [lines[2], limit], 1.11)
    b.set_xlabel(lang("Quality layers", "画质层数"))
    b.set_ylabel(lang("Encoding throughput (fps, log scale)", "编码吞吐量 (fps，对数刻度)"))
    lang_id = "zh" if zh else "en"
    full = root / f"fig2_{lang_id}"
    sys.path.insert(0, str(SCRIPTS))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig,
        panel_ids=["a", "b"],
        strict=True,
        json_out=full.with_suffix(".alignment.json"),
    )
    export(fig, full)
    export(fig, root / f"fig2a_{lang_id}", standalone=True)
    plt.close(fig)


def main(root):
    info = read(root / "verified.json")
    require(
        info["sessions"] == 360 and info["paired_blocks"] == 120,
        "complete blocks required",
    )
    require(all(digest(p) == h for p, h in info["tables"].items()), "stale summary")
    require(
        digest(root / EVENT_TABLE) == info["tables"][str(root / EVENT_TABLE)]
        and digest(root / THROUGHPUT_TABLE) == digest(info["step1_b"]),
        "changed inputs",
    )
    audit(
        "validate_figure.py",
        [__file__, "--backend", "python", "--json"],
        root / "figure-source.json",
    )
    write(
        root / "figure-data.json",
        {
            "source": digest(__file__),
            "left": rows(root / EVENT_TABLE),
            "right": rows(root / THROUGHPUT_TABLE),
            "sha256": info["tables"],
        },
    )
    for zh in (False, True):
        figure(root, zh)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
