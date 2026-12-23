"""Test the 8 Mbps sweep, isolated runtime and frozen archives."""

import os
import subprocess
import sys
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import pytest

from benchmarks.motivation.config import (
    AFTER_MBPS,
    BASE_BPS,
    DROP_TO_MBPS,
    METHODS,
    PULSE,
    TARGET_BPS,
    VIDEOS,
    capacity,
    validate_start,
)
from benchmarks.motivation.experiment.design import blocks, nominal_slots, steps
from benchmarks.motivation.records import Missing, digest
from benchmarks.motivation.runtime import prepare


def start(drop=87.5):
    return {
        "drop": drop,
        "link": {
            "effective": [
                [0, 8_000_000],
                [2_000_000_000, capacity(drop)],
                [2_500_000_000, 8_000_000],
            ]
        },
        "frames": [
            {
                "feedback": -1,
                "target_bps": 6_400_000,
                "pacer_B": 0,
                "x264": {"requested_kbps": 6400, "maxrate_kbps": 6400, "bitrate_kbps": 6400},
            }
        ],
    }


def test_exact_mbps_and_fractional_step():
    assert (BASE_BPS, TARGET_BPS) == (8_000_000, 6_400_000)
    assert tuple(DROP_TO_MBPS) == (0, 50, 75, 87.5)
    assert tuple(DROP_TO_MBPS.values()) == AFTER_MBPS == (8, 4, 2, 1)
    for d, v in DROP_TO_MBPS.items():
        assert capacity(d) == v * 1_000_000 == BASE_BPS * (100 - d) / 100
        validate_start(start(d))
    assert type(capacity(87.5)) is int
    with pytest.raises(KeyError):
        capacity(87)


@pytest.mark.parametrize("bad", ["link", "target", "rate", "restore", "depth", "pacers"])
def test_reject_mislabeled_or_old_runtime(bad):
    r = start()
    f = r["frames"][0]
    if bad == "link":
        r["link"]["effective"][0][1] = 10_000_000
    if bad == "target":
        f["target_bps"] = 8_000_000
    if bad == "rate":
        f["x264"]["bitrate_kbps"] = 8000
    if bad == "restore":
        r["link"]["effective"][-1][1] = 10_000_000
    if bad == "depth":
        r["link"]["effective"][1][1] = 2_000_000
    if bad == "pacers":
        f["pacer_B"] = 1200
    with pytest.raises(ValueError):
        validate_start(r)


def test_paired_single_drop_schedule():
    jobs = blocks()
    assert jobs == blocks() and len(jobs) == 120
    assert {(j["video"], j["seed"], j["after_mbps"]) for j in jobs} == set(
        product(VIDEOS, range(10), AFTER_MBPS)
    )
    phases = {}
    for job in jobs:
        (start, rate), (end, base) = job["steps"]
        assert end - start == 500_000_000 and base == BASE_BPS
        assert (start - 2_000_000_000) // 600_000_000 == job["seed"]
        assert rate == job["after_mbps"] * 1_000_000 == capacity(job["drop"])
        assert sorted(job["order"]) == sorted(METHODS)
        assert phases.setdefault((job["video"], job["seed"]), start) == start
        control = steps(job["video"], job["seed"], 0)
        for shift in (-PULSE, 0, PULSE):
            ids = nominal_slots(job["steps"], shift)
            assert len(ids) == 15 and ids == nominal_slots(control, shift)
    assert len(set(phases.values())) == 30
    with pytest.raises(ValueError):
        steps(VIDEOS[0], 10, 0)


def test_build_and_resume_isolated_runtime(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    for sub in ("scripts", "benchmarks"):
        (tmp_path / sub).symlink_to(repo / sub, target_is_directory=True)
    folder = tmp_path / "artifacts/sumi_motivation"
    folder.mkdir(parents=True)
    for earlier in ("step1", "step2", "step3"):
        with pytest.raises(ValueError):
            prepare(folder / earlier)
    root = folder / "step4_test"
    prepare(root)
    prepare(root)
    runtime = root / "runtime"
    cmd = """
from pathlib import Path
from benchmarks.motivation.transport import network, endpoints, workers, replay
from benchmarks.motivation.experiment import design, qualification, run
from benchmarks.motivation.analysis import summary
from benchmarks.motivation.reporting import report
from benchmarks.motivation import runtime, verify
for module in (network, endpoints, replay, workers, design, summary, run, qualification, report, verify):
    assert Path(module.__file__).is_relative_to(Path(runtime.__file__).parent)
assert Path(runtime.__file__).parents[2].name == "runtime"
assert network.RATE == replay.RATE == 8_000_000 and endpoints.TARGET == 6_400_000
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        (str(runtime), str(repo), str(repo / "src"), env.get("PYTHONPATH", ""))
    )
    subprocess.run([sys.executable, "-P", "-c", cmd], check=True, cwd=repo, env=env)
    module = Path("benchmarks/motivation/transport/network.py")
    assert (runtime / module).read_bytes() == (repo / module).read_bytes()
    (runtime / module).write_text("# fixture drift")
    with pytest.raises(ValueError, match="runtime changed"):
        prepare(root)


def test_only_current_launcher_is_packaged(tmp_path, monkeypatch):
    from benchmarks.motivation.runtime import archive

    repo = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(repo)
    launcher = Path("scripts/run_motivation_bandwidth.sh")
    assert list(Path("scripts").glob("run_motivation*.sh")) == [launcher]
    subprocess.run(["bash", "-n", launcher], check=True)
    archive(tmp_path)
    with ZipFile(tmp_path / "measurement-code.zip") as snapshot:
        assert [p for p in snapshot.namelist() if p.startswith("scripts/")] == [str(launcher)]
        assert snapshot.read(str(launcher)) == launcher.read_bytes()
        package = Path("benchmarks/motivation")
        paths = set(snapshot.namelist())
        assert {str(p) for p in package.rglob("*.py")} <= paths
        assert str(package / "codecs/build.sh") in paths
        assert str(package / "reporting/figure.py") in paths
        assert not any(p.startswith("benchmarks/motivation_") for p in paths)
        assert not any(path.endswith(".patch") for path in snapshot.namelist())


def test_historical_sources_are_checked_without_restoring_scripts(tmp_path, monkeypatch):
    from benchmarks.motivation.runtime import verify_sources

    monkeypatch.chdir(tmp_path)
    root = tmp_path / "step4"
    root.mkdir()
    live = Path("worker.py")
    live.write_text("pass\n")
    old = "scripts/obsolete.sh"
    runtime = {"inputs": {}, "runtime": {str(live): digest(live)}}
    plan = root / "runtime.json"
    plan.write_text("{}")
    source = root / "measurement-code.zip"
    with ZipFile(source, "w") as snapshot:
        snapshot.writestr(old, live.read_bytes())
        snapshot.writestr("benchmarks/motivation_bandwidth/profile.py", live.read_bytes())
    (root / "SHA256SUMS").write_text("".join(f"{digest(p)}  {p.name}\n" for p in [source, plan]))
    expected = {old: digest(live)}
    profile = Path("benchmarks/motivation_bandwidth/profile.py")
    runtime["inputs"][str(Path("/earlier-checkout") / profile)] = digest(live)
    assert verify_sources(root, runtime, expected, {}) == {Path(old).resolve(), profile.resolve()}
    assert not Path(old).exists()
    with pytest.raises(Missing):
        verify_sources(root, runtime, {old: "0" * 64}, {})
    with pytest.raises(FileNotFoundError):
        verify_sources(root, dict(runtime, format=4), expected, {})
    live.write_text("changed")
    with pytest.raises(Missing):
        verify_sources(root, runtime, expected, {})


def test_published_codec_checks_preflight_and_current_runs_check_live_sources(
    tmp_path, monkeypatch
):
    from benchmarks.motivation.runtime import verify_sources

    monkeypatch.chdir(tmp_path)
    root = Path("step1")
    driver = root / "preflight/SHVC/codec.py"
    driver.parent.mkdir(parents=True)
    driver.write_text("early warmup")
    key = "benchmarks/motivation/codec.py"
    archive = root / "measurement-code.zip"
    with ZipFile(archive, "w") as z:
        z.writestr(key, "final warmup")
    (root / "SHA256SUMS").write_text(
        "".join(f"{digest(p)}  {p.relative_to(root)}\n" for p in (archive, driver))
    )
    actual = {key: digest(driver)}
    verify_sources(root, {}, actual, codec="SHVC")
    with pytest.raises(Missing):
        verify_sources(root, {}, actual, codec="Kvazaar")
    with pytest.raises(FileNotFoundError):
        verify_sources(Path("fresh"), {}, actual, codec="SHVC")
    driver.write_text("unexpected change")
    with pytest.raises(Missing):
        verify_sources(root, {}, actual, codec="SHVC")
