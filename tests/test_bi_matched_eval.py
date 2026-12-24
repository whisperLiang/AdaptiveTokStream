import json
from pathlib import Path

import pytest

from benchmarks import run_bi_matched_eval as matched


@pytest.fixture
def block(monkeypatch, tmp_path):
    monkeypatch.setattr(matched, "OUT", tmp_path / "new")
    monkeypatch.setattr(matched, "ART", tmp_path / "archive")
    job = dict.fromkeys(matched.CONDITIONS)
    job.update(
        split="exp5",
        scenario="ge_burst_heavy",
        video="Beauty",
        group="ge_burst_heavy/Beauty/seed0",
        seed_idx=0,
        queue_ms=80,
        delay_ms=150,
    )
    monkeypatch.setattr(matched, "frozen_jobs", lambda split: [job])
    return job


def record(folder, job, method, **updates):
    folder.mkdir(parents=True)
    (folder / "job.json").write_text(json.dumps(dict(job, method=method)))
    s = {
        "method": method,
        "scenario": job["scenario"],
        "video": job["video"],
        "delay_ms": 150,
        "frames": 300,
        "tx_rc": 0,
        "rx_rc": 0,
        "audit_zero_reads": True,
        "mean_vmaf": 0,
        "qoe": -3,
    }
    s.update(updates)
    (folder / "summary.json").write_text(json.dumps(s))


def test_resume_prefers_verified_external_runs_and_runs_sumi_native_seq_fresh(block):
    for m in matched.METHODS:
        record(matched.baseline_root("exp5") / block["group"] / m, block, m)
    todo = matched.missing_jobs(["exp5"])
    assert {j["method"] for j in todo} == {matched.BI, matched.NATIVE, matched.SEQ}
    for j in todo:
        record(matched.output_dir(j), block, j["method"])
    assert matched.missing_jobs(["exp5"]) == []


@pytest.mark.parametrize("field", ["video", "queue_ms", "seed_idx", "phase_offset_s"])
def test_resume_rejects_a_mismatched_replay(block, field):
    folder = matched.session_dir(block, matched.MAE)
    record(folder, dict(block, **{field: "different"}), matched.MAE)
    with pytest.raises(ValueError, match=field):
        matched.missing_jobs(["exp5"])


@pytest.mark.parametrize("update", [{"frames": 299}, {"audit_zero_reads": False}, {"rx_rc": 1}])
def test_bad_sessions_do_not_enter_the_comparison(block, update):
    record(matched.session_dir(block, matched.BI), block, matched.BI, **update)
    with pytest.raises(ValueError, match="Invalid playback"):
        matched.missing_jobs(["exp5"])


def test_rejects_duplicate_replay_despite_file_name_format_and_later_samples(tmp_path):
    swift = Path(__file__).resolve().parents[1] / "third_party/swift"
    a, b = tmp_path / "old", tmp_path / "blind"
    a.write_text("0 1\n10 2\n20 3\n")
    b.write_text("0.00 1.0\n10.00 2.0\n20.00 4.0\n")
    with pytest.raises(ValueError, match="Repeated 10 s replay"):
        matched.check_trace_windows([a], {b}, swift)
    b.write_text("0 1\n10 3\n20 3\n")
    matched.check_trace_windows([a], {b}, swift)
