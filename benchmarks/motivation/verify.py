"""Independent final checks for the 8 Mbps dataset and the delivered charts."""

import re
import sys
from collections import Counter
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pymupdf
from PIL import Image

from .records import digest, load, read, rows
from .runtime import archive, checksums, verify_sources


def verify_sessions(root, manifest, events):
    clips = ("ReadySteadyGo", "Beauty", "mae_lecture")
    methods = ("WebRTC", "MAE", "GRACE")
    rate_by_drop = {0: 8, 50: 4, 75: 2, 87.5: 1}
    records = rows(root / "session_index.csv")
    assert len(records) == 360
    phase = {}
    blocks = Counter()
    jobs = {(j["video"], j["seed"], j["after_mbps"]): j for j in manifest["jobs"]}
    assert len(jobs) == 120
    all_rows = {}
    for s in records:
        rate = int(s["after_mbps"])
        drop = float(s["drop_pct"])
        video, seed, m = s["video"], int(s["seed"]), s["method"]
        assert int(s["initial_mbps"]) == 8 and rate == rate_by_drop[drop]
        assert digest(s["raw"]) == s["sha256"] and digest(s["replay"]) == s["replay_sha256"]
        raw = load(s["raw"])
        frames = load(s["replay"])
        assert raw["plan"] == digest(root / "rtc/manifest.json")
        assert len(frames) == len(raw["frames"]) == 300
        assert raw["video"] == video and raw["seed"] == seed and raw["method"] == m
        assert raw["drop"] == drop and raw["after_mbps"] == rate
        assert raw["link"]["erased"] is None and not raw["link"]["overflow"]
        first = raw["frames"][0]
        assert first["kind"] == "I" and first["feedback"] == -1 and first["pacer_B"] == 0
        assert first["target_bps"] == 6_400_000
        assert all(
            first["x264"][col] == 6400 for col in ("bitrate_kbps", "maxrate_kbps", "requested_kbps")
        )
        t0 = first["c"]
        (t, b), (start, c), (end, u) = raw["link"]["effective"]
        assert t == t0 and b == u == 8_000_000 and c == rate * 1_000_000
        (mark, actual, *_), (restore, actual_end, *_) = raw["link"]["events"]
        assert (start, end) == (actual, actual_end) and restore - mark == 500_000_000
        assert start >= mark and end >= restore
        assert (mark - t0 - 2_000_000_000) // 600_000_000 == seed
        assert phase.setdefault((video, seed), mark - t0) == mark - t0
        job = jobs[video, seed, rate]
        assert job["steps"] == [[mark - t0, c], [restore - t0, b]]
        assert job["order"][int(s["order"])] == m
        blocks[video, seed, rate] += 1
        idx = [i for i in range(300) if mark <= t0 + round(i * 1e9 / 30) < restore]
        assert len(idx) == 15
        misses = sum(
            raw["frames"][i].get("R", float("inf")) > raw["frames"][i]["c"] + 150_000_000
            for i in idx
        )
        assert misses == int(s["window_misses"])
        assert sum(f["kind"] == "skip" for f in raw["frames"]) == int(s["skips"])
        count = late = eligible = 0
        for f, x in zip(raw["frames"], frames, strict=True):
            if f["kind"] != "P":
                continue
            upper = f["c"] + 135_000_000 - int(s["reserve_ns"])
            covered = rate < 8 and f["e"] < start < upper
            assert covered == x["exposed"]
            eligible += int(covered and f["S"] <= x["hold_B"])
            q = x["path_B"] < f["S"] <= x["hold_B"]
            assert q == x["M"]
            count += q
            late += q and f["R"] > f["c"] + 150_000_000
            if rate == 8:
                assert not q and x["hold_B"] == x["path_B"]
        assert (
            count == int(s["M"])
            and late == int(s["M_late"])
            and eligible == int(s["feasible_exposed"])
        )
        all_rows[video, seed, rate, m] = s
    assert len(phase) == len(set(phase.values())) == 30
    assert set(all_rows) == set(product(clips, range(10), rate_by_drop.values(), methods))
    assert len(blocks) == 120 and set(blocks.values()) == {3}
    assert len(events) == 12
    rng = np.random.default_rng(724)
    draws = rng.integers(10, size=(3, 10000, 10))
    for r, (rate, m) in zip(events, product(rate_by_drop.values(), methods), strict=True):
        assert r["method"] == m and int(r["after_mbps"]) == rate
        group = [all_rows[v, i, rate, m] for v in clips for i in range(10)]
        hit = np.array([int(s["M"]) > 0 for s in group]).reshape(3, 10)
        samples = sum(a[idx].sum(axis=1) for a, idx in zip(hit, draws, strict=True))
        assert np.allclose(
            np.percentile(samples * 100 / 30, [2.5, 97.5]),
            [float(r["lo95_pct"]), float(r["hi95_pct"])],
        )
        assert int(r["sessions"]) == 30 and int(r["events"]) == hit.sum()
        assert float(r["total_pct"]) == 100 * int(hit.sum()) / 30
        assert int(r["events_any_late"]) == sum(int(s["M_late"]) > 0 for s in group)
        for name, num, den in (
            ("exposure_pct", "M", "feasible_exposed"),
            ("budget_mismatch_pct", "M", "N"),
            ("window_timeout_pct", "window_misses", "window_slots"),
            ("skip_pct", "skips", "slots"),
            ("window_skip_pct", "window_skips", "window_slots"),
        ):
            n = sum(int(s[num]) for s in group)
            d = sum(int(s[den]) for s in group)
            if d:
                assert float(r[name]) == 100 * n / d
            else:
                assert not r[name]
    print(
        "Verified every session, the 30 onset phases, event bootstrap intervals and all headline denominators."
    )


def verify_artifacts(root):
    manifest = read(root / "rtc/manifest.json")
    info = read(root / "verified.json")
    verify = read(root / "report-audit.json")
    assert verify["verified"] == digest(root / "verified.json")
    for source in ("inputs", "rtc/protocol", "rtc/manifest", "qualification/plan"):
        assert (
            digest(root / (source + ".json")) == (root / (source + ".sha256")).read_text().strip()
        )
    runtime = read(root / "runtime.json")
    archived = verify_sources(root, runtime, manifest["source"], info["analysis"], verify["code"])
    for mapping in (info["tables"], verify["files"]):
        for file, h in mapping.items():
            assert digest(file) == h, file
    events = rows(root / "fig2a_events.csv")
    verify_sessions(root, manifest, events)
    bounds = rows(root / "feedback_cases.csv") if info["total_M"] else []
    assert len(bounds) == info["total_M"] == sum(int(r["M"]) for r in events)
    assert len(
        {(x["method"], x["video"], x["after_mbps"], x["seed"], x["fid"]) for x in bounds}
    ) == len(bounds)
    for x in bounds:
        size, budget = int(x["S_B"]), float(x["B_path_B"])
        assert budget < size <= float(x["B_hold_B"])
        assert float(x["rho_pct"]) == 100 * (size - budget) / size
        assert int(x["trim_B"]) == size - int(budget)
        for stage in ("step", "ack", "update", "decrease"):
            time = x[stage + "_ms"]
            valid = (
                bool(time)
                and float(time) < float(x["step_to_u_ms"])
                and int(x[stage + "_unsent_B"]) >= int(x["trim_B"])
            )
            assert valid == bool(int(x[stage + "_can_shrink"]))
    assert sum(int(x["ack_can_shrink"]) for x in bounds) == info["total_sufficient_at_ack"]
    assert sum(int(x["step_can_shrink"]) for x in bounds) == info["total_sufficient_at_step"]
    data = read(root / "figure-data.json")
    assert data["left"] == events and data["right"] == rows(root / "fig2b_throughput.csv")
    assert digest(root / "fig2b_throughput.csv") == digest(
        root.parent / "step1/fig2b_throughput.csv"
    )
    # Earlier snapshots contain the plotting source under the package name used at capture.
    figure_path = {
        1: "motivation_events/figure.py",
        2: "motivation_events/figure.py",
        3: "motivation_bandwidth/figure.py",
        4: "motivation/reporting/figure.py",
    }[runtime.get("format", 1)]
    assert data["source"] == digest(root / "runtime/benchmarks" / figure_path)
    assert read(root / "figure-source.json")["summary"]["ready"]
    for lang in ("zh", "en"):
        assert read(root / f"fig2_{lang}.alignment.json")["verdict"] == "PASS"
        for family, width in (("fig2a", 2100), ("fig2", 4200)):
            base = f"{family}_{lang}"
            assert read(root / (base + ".collision.json"))["verdict"] == "PASS"
            min_pt = read(root / (base + ".type.json"))["minimum_found_pt"]
            assert min_pt >= 5
            with Image.open(root / (base + ".png")) as image:
                assert image.size == (width, 1566) and min(image.info["dpi"]) > 599
            with pymupdf.open(root / (base + ".pdf")) as doc:
                page = doc[0]
                assert "Mbps" in page.get_text() and all(
                    doc.extract_font(t[0])[3] for t in page.get_fonts()
                )
                ticklabels = [
                    t[4]
                    for t in sorted(page.get_text("words"))
                    if t[0] < 249 and 151 < t[1] < 166 and t[4] in {"8", "4", "2", "1"}
                ]
                assert ticklabels == ["8", "4", "2", "1"], ticklabels
            print(base, width, "px, 600 dpi, font minimum", min_pt, "pt")
    for doc in ("audit.md", "reproduction.md"):
        for ref in re.findall(r"\]\(([^)]+)\)", (root / doc).read_text()):
            target = root / ref.split("#")[0]
            if not target.exists():
                assert target.resolve() in archived, ref
                print(f"Historical reference verified in measurement-code.zip: {target.name}")
    with ZipFile(root / "measurement-code.zip") as bundle:
        assert bundle.testzip() is None
    print("Passed trace, byte, chart and archive-link checks.")


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if sys.argv[2:] == ["--archive"]:
        if folder.name == "step4" and (folder / "SHA256SUMS").exists():
            raise ValueError("the published source snapshot is already archived")
        archive(folder)
    verify_artifacts(folder)
    if sys.argv[2:] == ["--archive"]:
        checksums(folder)
