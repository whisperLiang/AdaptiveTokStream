"""Only test fixtures appear here. All reported outcomes are derived from real UDP runs."""

from itertools import product

import numpy as np
import pytest

from benchmarks.motivation.analysis.events import event_counts, opportunities, paired_bounds
from benchmarks.motivation.analysis.frames import paired_draws, summarize, window_counts
from benchmarks.motivation.analysis.opportunity import bound, boundaries, inspect
from benchmarks.motivation.analysis.summary import crossing, inspect_session
from benchmarks.motivation.config import DEADLINE, DROPS, METHODS, VIDEOS
from benchmarks.motivation.experiment.design import nominal_slots, steps
from benchmarks.motivation.records import Missing
from benchmarks.motivation.transport.replay import counts


def test_half_open_and_skip_partition():
    ids = nominal_slots([[2000000000, 1000000], [2500000000, 8000000]])
    assert ids == list(range(60, 75))
    rr = [{"kind": "P", "A": True} for _ in range(300)]
    rr[60] = {"kind": "skip", "A": False}
    rr[74]["A"] = rr[75]["A"] = False
    assert window_counts(rr, ids) == (15, 2, 1, 1)
    rr[60]["A"] = True
    with pytest.raises(Missing):
        window_counts(rr, ids)


def test_paired_ratios_pool_p_frames_and_keep_same_draws():
    def sample(drop, j):
        n = 299 if j < 5 else 189
        hit = int(drop > 0 and j < 5)
        slots = [dict(kind="I", A=True)] + [dict(kind="skip", A=False)] * (299 - n)
        slots.extend(
            dict(kind="P", M=i < hit, common_M=i < hit, A=True, partial=i < hit, exposed=i < hit)
            for i in range(n)
        )
        return dict(
            **counts(slots),
            window_slots=15,
            window_misses=j + int(drop > 0),
            window_skips=j,
            window_late=int(drop > 0),
            actual_misses=j,
            actual_slots=15,
            p_late_count=0,
            feasible_exposed=hit,
            before_misses=j,
            after_misses=j,
        )

    data = {(v, d, j, m): sample(d, j) for v, d, j, m in product(VIDEOS, DROPS, range(10), METHODS)}
    draws = paired_draws()
    points, metrics = summarize(data, draws)
    assert len(points) == 12
    row = next(r for r in points if r["method"] == "MAE" and r["drop_pct"] == 87.5)
    assert row["M"] == row["M_ready_partial"] == 15 and row["M_late"] == 0
    assert row["total_pct"] == row["ready_pct"] == pytest.approx(100 / (299 + 189))
    assert row["skip_pct"] == pytest.approx(100 * 110 / 600)
    c = next(r for r in metrics if r["drop_pct"] == 87.5 and r["metric"] == "window_timeout")
    assert all(
        c[k] == pytest.approx(100 / 15)
        for k in ["delta_vs_zero_pp", "delta_lo95_pp", "delta_hi95_pp"]
    )
    data.pop(next(iter(data)))
    with pytest.raises(Missing):
        summarize(data, draws)


def test_scheduled_deadline_includes_skips_and_allows_exact_arrival():
    pulse = steps(VIDEOS[0], 0, 87.5)
    first = nominal_slots(pulse)[0]
    frames = []
    for i in range(300):
        at = round(i * 1e9 / 30) + (40_000_000 if i in (first, first + 1) else 0)
        if i == first + 1:
            frames.append(dict(kind="skip", fid=i, c=at))
        else:
            frames.append(dict(kind="P", fid=i, c=at, R=at + DEADLINE, current=True))
    raw = {"frames": frames, "link": {"effective": [[0, 8_000_000], *pulse]}, "packets": []}
    row = dict(M=0, M_late=0, feasible_exposed=0)
    assert not inspect_session(row, [], {"steps": pulse}, raw, [])
    assert row["delayed_in_window"] == 2
    assert row["scheduled_misses"] == row["scheduled_window_misses"] == 2


def session(m=0, late=0, eligible=0):
    return {"M": m, "M_late": late, "feasible_exposed": eligible}


def test_one_event_if_two_frames_disjoint_mixed_outcomes_and_no_exposure():
    r = event_counts([session(2, 1, 2), session(1, 0, 3), session(0, 0, 1), session()])
    assert r["events"] == 2 and r["multiple_M_events"] == 1
    assert r["events_all_ready"] == r["events_any_late"] == 1
    assert r["ready_pct"] + r["late_pct"] == r["total_pct"] == 50
    assert r["M"] == 3 and r["feasible_exposed"] == 6 and r["exposure_pct"] == 50
    assert r["sessions_without_exposure"] == 1
    assert event_counts([session()])["exposure_pct"] is None
    with pytest.raises(Missing):
        event_counts([session(2, 1, 1)])


def test_resample_complete_sessions_share_missing_denominator_draws():
    draws = paired_draws()
    group = [[session(2, 2, 3)] + [session()] * 9 for _ in VIDEOS]
    ret = paired_bounds(group, draws)
    hits = (draws == 0).sum(axis=(0, 2))
    assert np.percentile(hits * 100 / 30, [2.5, 97.5]) == pytest.approx(
        [ret["lo95_pct"], ret["hi95_pct"]]
    )
    assert ret["exposure_valid_draws"] == np.count_nonzero(hits)
    assert ret["exposure_lo95_pct"] == ret["exposure_hi95_pct"] == pytest.approx(200 / 3)
    none = paired_bounds([[session()] * 10 for _ in VIDEOS], draws)
    assert none["lo95_pct"] == none["hi95_pct"] == 0
    assert none["exposure_valid_draws"] == 0 and none["exposure_lo95_pct"] is None


def packet(i, fid, sent, begin, end, ack):
    return [i, fid, i, 100, sent, sent + 1, begin, end, end + 1, end + 2, ack]


def sample():
    return {
        "method": "GRACE",
        "video": "fixture",
        "drop": 87.5,
        "seed": 3,
        "link": {"effective": [[0, 8], [100, 1], [600, 8]]},
        "packets": [
            packet(0, 0, 60, 61, 100, 109),
            packet(1, 1, 95, 100, 130, 165),
            packet(2, 1, 198, 200, 230, 261),
            packet(3, 2, 599, 600, 620, 670),
        ],
        "feedback": [[109, 0, 0, 0, 0, 40, 0], [165, 1, 0, 0, 0, 41, 0], [261, 2, 0, 0, 0, 38, 0]],
        "frames": [{"target_bps": 70}, {"fid": 1, "e": 90, "c": 50, "S": 200}],
    }


def test_first_affected_ack_not_first_ack_after_drop_or_first_rate_cut():
    raw = sample()
    assert boundaries(raw) == {"step": 100, "ack": 165, "update": 165, "decrease": 261}
    raw["packets"] = raw["packets"][::3]
    assert boundaries(raw) == {"step": 100, "ack": None, "update": None, "decrease": None}


def test_packet_commit_boundary_and_whole_prefix():
    ps = sample()["packets"][1:3]
    assert bound(ps, 94, 300, 50)["can_shrink"] == 1
    assert bound(ps, 94, 300, 50)["prefix_fits"] == 0
    assert bound(ps, 95, 300, 100)["prefix_fits"] == 1
    assert bound(ps, 95, 300, 99.99)["can_shrink"] == 0
    assert bound(ps, 95, 300, 100)["not_entered_B"] == 200
    assert bound(ps, 95, 300, 100)["unsent_B"] == 100
    assert bound(ps, 165, 165, 100)["can_shrink"] == 0
    assert bound(ps, None, 300, 100)["unsent_B"] is None


def test_fractional_deficit_timing_and_no_data():
    rr = [{"kind": "P", "fid": 1, "M": True, "hold_B": 200, "path_B": 100.5, "A": False}]
    raw = sample()
    rows = inspect(raw, rr, 10_000_000, [2, 3])
    x = rows[0]
    assert x["trim_B"] == 100 and x["rho_pct"] == pytest.approx(49.75)
    assert x["largest_whole_prefix_B"] == 100 and x["window"] == 0
    assert x["ack_can_shrink"] == 1 and x["decrease_can_shrink"] == 0
    x.update(crossing(raw, x, 100))
    assert x["cutoff_limit_ms"] == pytest.approx(98e-6)
    assert x["ack_margin_ms"] == pytest.approx(33e-6)
    assert opportunities(rows)["ack_unsent_B_count"] == 1
    assert opportunities([])["rho_pct_median"] is None
    raw["frames"][1]["e"] = 100
    with pytest.raises(Missing):
        inspect(raw, rr, 10_000_000, [])
