"""Render only observed data for the streaming system and its experiments."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter, NullFormatter

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "pdf.fonttype": 42, "svg.fonttype": "none",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.7, "legend.frameon": False, "legend.fontsize": 7,
    "figure.dpi": 120, "savefig.dpi": 450,
})

PALETTE = ["#23658c", "#b67120", "#53786f", "#766aa3", "#ac5960",
           "#666971", "#2a897e", "#9a4b80", "#57749d", "#6f743b"]
LABELS = {
    "sf-adaptok": "ATS-SF-AdapTok", "sf-adaptok-uniform": "ATS-SF-AdapTok (Uniform)",
    "adaptok-s128": "AdapTok-S128 + Budget", "adaptok-s96": "AdapTok-S96 + Budget",
    "s128": "AdapTok-S128", "s96": "AdapTok-S96",
    "ld-a3-l8": "PHT-LD A3 L8", "hts-a3-l16": "PHT-HT-S A3 L16",
    "ld-a3-l16": "PHT-LD A3 L16", "hts-a3-l8": "PHT-HT-S A3 L8",
    "ld-a4-l8": "PHT-LD A4 L8", "hts-a4-l8": "PHT-HT-S A4 L8",
    "native-ld": "Native LD", "native-hts": "Native HT-S",
}
METRICS = {"pooled_psnr": "Pooled PSNR (dB)", "lpips": "LPIPS-Alex", "dists": "DISTS"}


def read(path):
    if not path.is_file():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def groups(rows, key):
    by = defaultdict(list)
    for row in rows:
        by[row[key]].append(row)
    return dict(sorted(by.items()))


def axes(n=1, *, height=2.6):
    fig, a = plt.subplots(1, n, figsize=(7.08 if n > 1 else 4.5, height), squeeze=False)
    fig.subplots_adjust(left=0.14 if n == 1 else 0.085, right=0.98, bottom=0.19, top=0.84,
                        wspace=0.33)
    return fig, a[0]


def panel_labels(ax):
    if len(ax) > 1:
        for i, a in enumerate(ax):
            a.text(0, 1.06, chr(97 + i), fontsize=9, fontweight="bold", transform=a.transAxes)


def architecture():
    fig, ax = plt.subplots(figsize=(7.08, 3.4))
    ax.set(xlim=(0, 12), ylim=(0, 6))
    ax.axis("off")

    def box(x, y, w, h, text, fill):
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.11",
                               facecolor=fill, edgecolor="#4f6475", linewidth=0.72)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center")

    def arrow(x, y, a, b, *, muted=False):
        ax.add_patch(FancyArrowPatch((x, y), (a, b), arrowstyle="-|>", mutation_scale=9,
                                    linewidth=0.85, color="#697783" if muted else "#24688f"))

    box(0.28, 4.45, 2.45, .87, "Native RGB frames\n1920 × 1080 • source PTS", "#e9f1f7")
    box(3.35, 4.45, 2.45, .87, "Codec backend\nSF-AdapTok • PHT • DCVC-UF", "#e9f1f7")
    box(6.42, 4.45, 2.45, .87, "Progressive coding unit\nPhysical bytes + legal cuts", "#e9f1f7")
    box(9.5, 4.45, 2.28, .87, "Adaptive scheduler\nQP and prefix", "#f6ecda")
    box(6.4, 2.59, 2.48, .92, "Event simulator\nTCP service model", "#e8efeb")
    box(9.48, 2.59, 2.30, .92, "Socket sender / receiver\nPersistent TCP", "#e8efeb")
    box(6.42, .75, 2.45, .92, "Progressive receiver\nDecode and commit", "#e9f1f7")
    box(3.35, .75, 2.45, .92, "Playback\nPer-frame deadlines", "#e9f1f7")
    box(.28, .75, 2.45, .92, "Evaluation\nDisplayed pixels + bytes", "#e9f1f7")
    for x, a in ((2.82, 3.26), (5.89, 6.33), (8.96, 9.41)):
        arrow(x, 4.885, a, 4.885)
    arrow(10.62, 4.36, 10.62, 3.6)
    arrow(9.80, 4.36, 8.48, 3.61)
    arrow(7.65, 2.49, 7.65, 1.77)
    arrow(9.52, 2.51, 8.51, 1.77)
    arrow(6.32, 1.21, 5.9, 1.21)
    arrow(3.25, 1.21, 2.82, 1.21)
    ax.text(0.29, 5.72, "Frame acquisition and representation", size=9, weight="bold")
    ax.text(0.29, 2.08, "Reconstruction and display", size=9, weight="bold")
    ax.text(0.29, 0.27, "VOD reuses pre-encoded units. Live selects QP after frame acquisition.",
            color="#465564", size=7.5)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.96, bottom=0.06)
    return fig


def rate_curves(rows):
    sample = [r for r in rows if r["cohort"] == "historical" and r["frames"] == "174"]
    available = [metric for metric in METRICS if any(r.get(metric) for r in sample)]
    if not available:
        return None
    fig, aa = axes(len(available), height=3.15)
    for a, metric in zip(aa, available, strict=True):
        for i, (case, points) in enumerate(groups(sample, "case").items()):
            pp = [r for r in points if r.get(metric)]
            full = [r for r in pp if case.startswith("s") or int(r["stage"]) == max(int(q["stage"]) for q in points)]
            draw_curve(a, full or pp, "wire_mbps_without_hello", metric, i, LABELS.get(case, case))
        a.set(xscale="log", xlabel="Application rate (Mbit/s)", ylabel=METRICS[metric])
    panel_labels(aa)
    _legend(fig, aa)
    return fig


def draw_curve(ax, points, x, y, index, label):
    pairs = sorted((float(r[x]), float(r[y])) for r in points if r.get(x) and r.get(y))
    if pairs:
        xx, yy = zip(*pairs, strict=True)
        ax.plot(xx, yy, marker=("o", "s", "^", "D")[index % 4], markersize=3.6, linewidth=1.05,
                linestyle=("-", "--", "-.")[index // 4 % 3],
                color=PALETTE[index % len(PALETTE)], label=label)


def _legend(fig, aa):
    handles, labels = aa[0].get_legend_handles_labels()
    if labels:
        fig.legend(handles, labels, loc="upper center", ncol=min(4, len(labels)),
                   bbox_to_anchor=(0.52, 0.995), borderaxespad=0)
        fig.subplots_adjust(top=0.76 if len(labels) > 4 else 0.80)


def progressive(rows):
    sample = [r for r in rows if r["cohort"] == "historical" and r["frames"] == "174"
              and r["qp"] in ("qp32", "native_budget")]
    if not sample:
        return None
    sample = [r for r in sample if r["case"] in (
        "sf-adaptok", "sf-adaptok-uniform", "s128", "s96", "ld-a3-l8", "hts-a3-l16"
    )]
    if not sample:
        return None
    fig, aa = axes()
    for i, (case, points) in enumerate(groups(sample, "case").items()):
        data = [{**row, "megabytes": int(row["bytes"]) / 1e6} for row in points]
        draw_curve(aa[0], data, "megabytes", "pooled_psnr", i, LABELS[case])
    aa[0].set(xscale="log", xlabel="Cumulative codec bytes (MB)", ylabel="Pooled PSNR (dB)")
    _legend(fig, aa)
    return fig


def speed(rows):
    compiled = {}
    for result in rows:
        if result["mode"] in ("direct", "shared"):
            case = result["case"]
            if case not in compiled or result["mode"] == "shared":
                compiled[case] = result
    sample = list(compiled.values())
    if not sample:
        return None
    fig, aa = plt.subplots(figsize=(7.08, 4.3))
    fig.subplots_adjust(left=0.24, right=0.98, bottom=0.14, top=0.86)
    y = np.arange(len(sample))
    for i, k in enumerate(("encode", "decode", "serial")):
        aa.scatter([float(r[f"{k}_fps"]) for r in sample], y + (i - 1) * 0.18, s=18,
                   marker=("o", "s", "D")[i], color=PALETTE[i], label=k.capitalize())
    aa.set(yticks=y, yticklabels=[LABELS.get(r["case"], r["case"]) for r in sample],
           xscale="log", xlabel="Effective frames per second (log scale)")
    aa.axvline(30, color="#80858c", linestyle="--", linewidth=0.8)
    _legend(fig, [aa])
    return fig


def delay_plot(rows):
    selected = [r for r in rows if r["trace"] == "stable" and r.get("psnr_qoe")
                and r["replay_set"] == "matched"]
    if not selected:
        return None
    fig, axes_ = axes(2, height=3.3)
    for panel, mode in zip(axes_, ("vod", "live"), strict=True):
        for i, (case, values) in enumerate(groups(selected, "case").items()):
            subset = [r for r in values if r["mode"] == mode]
            lines = groups(subset, "delay_ms")
            points = sorted((int(delay), float(np.mean([float(v["psnr_qoe"]) for v in line])))
                            for delay, line in lines.items())
            if points:
                xx, yy = zip(*points, strict=True)
                panel.plot(xx, yy, "o-", markersize=3, linewidth=.9, color=PALETTE[i % len(PALETTE)],
                           label=LABELS.get(case, case))
        panel.set(xlabel="Playback delay (ms)", ylabel="PSNR-oriented QoE", title=mode.upper())
    panel_labels(axes_)
    _legend(fig, axes_)
    return fig


def dynamic_plot(rows):
    delays = {"live": "500", "vod": "1000"}
    rows = [r for r in rows if r["delay_ms"] == delays[r["mode"]] and r["replay_set"] == "formal"]
    if not rows:
        return None
    observed = groups(rows, "mode")
    fig, aa = plt.subplots(len(observed), 3, figsize=(7.08, 2.4 * len(observed) + .7), squeeze=False)
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.20, top=0.77, wspace=0.42, hspace=0.80)
    identifiers = list(groups(rows, "case"))
    traces = {"stable": "Stable", "post_encode_drop": "Post-encode drop"}
    for panels, (mode, subset) in zip(aa, observed.items(), strict=True):
        loss = ("freeze_seconds", "Freeze (s)") if mode == "live" else ("stall_seconds", "Stalls (s)")
        keys = (("pooled_psnr", "Displayed PSNR (dB)"), ("deadline_miss_rate", "Miss rate"), loss)
        for panel, (metric, label) in zip(panels, keys, strict=True):
            for case, values in groups(subset, "case").items():
                by_trace = groups(values, "trace")
                x = [list(traces).index(trace) for trace in by_trace]
                y = [mean_float(group, metric) for group in by_trace.values()]
                i = identifiers.index(case)
                panel.plot(x, y, "o-", markersize=3, linewidth=.9,
                           color=PALETTE[i], label=LABELS.get(case, case))
            panel.set(xticks=list(range(len(traces))), xticklabels=list(traces.values()), ylabel=label)
            panel.tick_params(axis="x", labelrotation=18)
        panels[1].set_title(f"{mode.upper()} · {delays[mode]} ms", pad=7)
    panel_labels(aa.ravel())
    _legend(fig, list(aa[0]))
    return fig


def mean_float(rows, metric):
    return float(np.mean([float(row[metric]) for row in rows]))


def ablation_plot(rows):
    sample = [r for r in rows if r.get("psnr_qoe") and r["replay_set"] == "ablation-beam-fixed"]
    if not sample:
        return None
    fig, aa = axes(2, height=3.7)
    allowed = ["fixed", "qp_only", "prefix_only", "joint", "content", "deadline_mpc", "oracle"]
    labels = ["Fixed", "QP", "Prefix", "Joint", "Content", "MPC", "Oracle"]
    for a, mode in zip(aa, ("live", "vod"), strict=True):
        active = [r for r in sample if r["mode"] == mode]
        for i, (case, items) in enumerate(groups(active, "case").items()):
            by_policy = groups(items, "policy")
            xx = [allowed.index(policy) for policy in by_policy]
            yy = [float(np.mean([float(row["psnr_qoe"]) for row in by_policy[policy]]))
                  for policy in by_policy]
            a.scatter(xx, yy, s=22, color=PALETTE[i], label=LABELS.get(case, case))
        a.set_xticks(range(len(allowed)), labels, rotation=34, ha="right", rotation_mode="anchor")
        title = "Live after Train warmup" if mode == "live" else "VOD"
        a.set(ylabel="PSNR-oriented QoE", title=title)
    fig.subplots_adjust(bottom=.25)
    panel_labels(aa)
    _legend(fig, aa)
    return fig


def reference_histories(rows):
    if not rows:
        return None
    cases = groups(rows, "case")
    fig, aa = axes(len(cases), height=3.2)
    for a, (case, items) in zip(aa, cases.items(), strict=True):
        for i, (history, trace) in enumerate(groups(items, "reference_history").items()):
            draw_curve(a, trace, "mbps", "pooled_psnr", i, history.replace("_", " ").capitalize())
        a.set(xlabel="Codec rate (Mbit/s)", ylabel="Pooled PSNR (dB)",
              title=LABELS[case])
    panel_labels(aa)
    _legend(fig, aa)
    return fig


def byte_composition(rows):
    if not rows:
        return None
    fig, (volumes, overhead) = plt.subplots(1, 2, sharey=True, figsize=(7.08, max(2.8, len(rows) * .26 + 1.2)))
    fig.subplots_adjust(left=.29, right=.98, top=.79, bottom=.16, wspace=.22)
    y = np.arange(len(rows))
    codec = [("codec_payload_bytes", "Codec bytes"),
             ("codec_container_bytes_at_sent_boundaries", "Codec container")]
    wire = [("data_framing_bytes", "Data framing"), ("forward_control_bytes", "Forward control"),
            ("reverse_application_bytes", "Reverse feedback")]
    container = np.array([int(r[codec[1][0]]) / 1000 for r in rows])
    payload = np.array([int(r[codec[0][0]]) / 1000 for r in rows]) - container
    volumes.barh(y, payload, height=.60, color=PALETTE[0], label=codec[0][1])
    volumes.barh(y, container, left=payload, height=.60, color=PALETTE[1], label=codec[1][1])
    left = np.zeros(len(rows))
    for i, (key, label) in enumerate(wire, start=2):
        values = np.array([int(r[key]) / 1000 for r in rows])
        overhead.barh(y, values, left=left, height=.60, color=PALETTE[i], label=label)
        left += values
    volumes.set(yticks=y, yticklabels=[LABELS.get(r["case"], r["case"]) + " " + r["mode"].upper()
                                      for r in rows], xlabel="Codec bytes (kB)")
    overhead.set_xlabel("Application protocol (kB)")
    handles = [item for ax in (volumes, overhead) for item in ax.get_legend_handles_labels()[0]]
    labels = [label for _, label in codec + wire]
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.60, 0.99))
    panel_labels([volumes, overhead])
    return fig


def decisions(path):
    if path is None or not path.is_file():
        return None
    data = json.loads(path.read_bytes())
    if "trace" not in data or not data.get("sender_events"):
        return None
    qps = [e for e in data["events"] if e["kind"] == "ENCODE_START" and e.get("qp") is not None]
    fig, a = plt.subplots(3 if qps else 2, 1, figsize=(6.7, 4.6), sharex=True)
    fig.subplots_adjust(left=.15, right=.96, top=.92, bottom=.16, hspace=.37)
    trace = data["trace"]
    a[0].step(trace["time_seconds"], trace["mbps"], where="pre", color=PALETTE[0])
    a[0].set_ylabel("Link rate (Mbit/s)")
    if qps:
        a[1].step([e["time"] for e in qps], [e["qp"] for e in qps], color=PALETTE[1], where="post")
        a[1].set_ylabel("Native QP")
    stages = [e for e in data["sender_events"] if e["kind"] == "PACKET_ENQUEUED"]
    a[-1].plot([e["time"] for e in stages], [e["selected_stage"] for e in stages],
               "o", color=PALETTE[2], markersize=2.8)
    a[-1].set(xlabel="Session time (s)", ylabel="Selected prefix stage",
              xlim=(0, stages[-1]["time"] * 1.05 + 0.1))
    panel_labels(a)
    return fig


def latency(path):
    if path is None or not path.is_file():
        return None
    raws = json.loads(path.read_bytes())
    events = raws.get("events", []) + raws.get("sender_events", [])
    fields = (
        ("Capture wait", "UNIT_READY", "capture_wait_ms"),
        ("Encode queue", "ENCODE_START", "encode_queue_ms"),
        ("Encoding", "ENCODE_DONE", "encode_ms"),
        ("Serialization", "ENCODE_DONE", "serialize_ms"),
        ("Network queue", "PACKET_ENQUEUED", "network_queue_ms"),
        ("Network service", "PACKET_ARRIVED", "network_service_ms"),
        ("Propagation", "PACKET_ARRIVED", "propagation_ms"),
        ("Decode queue", "DECODE_START", "decode_queue_ms"),
        ("Decoding", "DECODE_DONE", "decode_ms"),
        ("Entropy decode", "DECODE_DONE", "entropy_ms"),
        ("Reconstruction", "DECODE_DONE", "reconstruction_ms"),
        ("Tile stitching", "DECODE_DONE", "stitching_ms"),
    )
    samples = [(label, [e[field] for e in events if e["kind"] == event and e.get(field) is not None])
               for label, event, field in fields]
    samples = [(label, values) for label, values in samples if values]
    displays = raws.get("playback", [])
    if displays:
        pts = displays[0]["pts_us"]
        waits = _playback_wait(events, displays)
        if waits:
            samples.append(("Playback wait", waits))
        samples.append(("Source to display", [
            (r["displayed_at"] - (r["pts_us"] - pts) / 1e6) * 1000 for r in displays
        ]))
    if not samples:
        return None
    fig, aa = axes(height=max(2.7, 0.22 * len(samples) + 1.15))
    y = np.arange(len(samples))
    aa[0].scatter([np.median(v) for _, v in samples], y, color=PALETTE[0], marker="o", label="Median")
    aa[0].scatter([np.percentile(v, 95) for _, v in samples], y,
                  facecolors="none", edgecolors=PALETTE[2], marker="o", label="P95")
    aa[0].set(yticks=y, yticklabels=[k for k, _ in samples], xlabel="Measured service time (ms)")
    fig.subplots_adjust(left=.25)
    _legend(fig, aa)
    return fig


def _playback_wait(events, displays):
    decoded = defaultdict(list)
    for row in events:
        if row["kind"] == "DECODE_DONE":
            decoded[row["unit"], row["stage"]].append(row["time"])
    waits = []
    for row in displays:
        available = [t for t in decoded[row["unit_id"], row["stage"]] if t <= row["displayed_at"]]
        if available:
            waits.append((row["displayed_at"] - max(available)) * 1000)
    return waits


def reconstruction(prepared, reconstructed):
    if prepared is None or reconstructed is None or not reconstructed.is_file():
        return None
    import av

    from adaptivetokstream.media import read_prepared

    original = read_prepared(prepared)
    with av.open(str(reconstructed)) as file:
        frame = next(file.decode(video=0))
        if round(frame.pts * frame.time_base * 1_000_000) != original.pts_us[0]:
            raise ValueError("representative reconstruction PTS differs from source")
        pixel = frame.to_ndarray(format="rgb24")
    source = original.frames[0].transpose(1, 2, 0)
    if source.shape != pixel.shape:
        raise ValueError("representative reconstruction resolution differs from source")
    fig, a = plt.subplots(2, 2, figsize=(7.08, 4.9))
    fig.subplots_adjust(left=.04, right=.96, top=.91, bottom=.07, hspace=.18, wspace=.14)
    for column, (data, name) in enumerate(((source, "Source"), (pixel, "Received reconstruction"))):
        a[0, column].imshow(data)
        a[0, column].add_patch(mpl.patches.Rectangle(
            (720, 410), 480, 270, edgecolor="#e6a848", fill=False, linewidth=1.2))
        a[0, column].set_title(name, fontsize=8)
        a[1, column].imshow(data[410:680, 720:1200])
    for axis in a.ravel():
        axis.axis("off")
    return fig


def save(fig, path, qa_tools):
    for ax in fig.axes:
        if ax.get_xscale() == "log":
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _pos: f"{x:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
    if qa_tools is not None:
        sys.path.insert(0, str(qa_tools))
        from audit_panel_alignment import require_matplotlib_panel_alignment

        require_matplotlib_panel_alignment(fig, json_out=str(path) + ".alignment.json",
                                           tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    svg = path.with_suffix(".svg")
    fig.savefig(svg, bbox_inches="tight")
    lines = svg.read_text(encoding="utf-8").splitlines()
    svg.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
    fig.savefig(path.with_suffix(".png"), dpi=450, bbox_inches="tight")
    fig.savefig(path.with_suffix(".tiff"), dpi=600, bbox_inches="tight",
                pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--reconstruction", type=Path)
    p.add_argument("--prepared", type=Path)
    p.add_argument("--timeline", type=Path)
    p.add_argument("--qa-tools", type=Path)
    args = p.parse_args()
    root = args.results
    rd = read(root / "static_rd/curves.csv")
    dyn = read(root / "dynamic/summary.csv")
    fixed = read(root / "static_rd/reference_history.csv")
    planned = [
        architecture(), rate_curves(rd), progressive(rd), reference_histories(fixed),
        speed(read(root / "runtime/summary.csv")), delay_plot(dyn), decisions(args.timeline),
        dynamic_plot(dyn), ablation_plot(read(root / "ablation/summary.csv")),
        byte_composition(read(root / "socket/summary.csv")), latency(args.timeline),
        reconstruction(args.prepared, args.reconstruction),
    ]
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    report = {}
    for number, fig in enumerate(planned, 1):
        label = f"figure_{number:02}"
        if fig is not None:
            save(fig, figures / label, args.qa_tools)
        else:
            for suffix in (".pdf", ".svg", ".png", ".tiff", ".alignment.json"):
                (figures / (label + suffix)).unlink(missing_ok=True)
        report[label] = "rendered" if fig is not None else "no measured rows"
    (figures / "available.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
