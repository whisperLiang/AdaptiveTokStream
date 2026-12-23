"""Boundary tests only. No generated traces or synthetic frames enter paper data."""

import numpy as np
import pytest

from benchmarks.motivation.analysis.ledger import UNIT, held_exit
from benchmarks.motivation.records import Missing
from benchmarks.motivation.transport.network import BYTE
from benchmarks.motivation.transport.replay import Service, classify

MS = 1_000_000


def sample(size, *, before=8, after=2, at=20, backlog=5000, ready=150, current=True):
    path = Service([(0, before * MS), ((at + 55) * MS, after * MS)])
    end = 55 * MS
    # Capture 0, deadline 150 ms, propagation 15 ms, decode reservation 0.
    return classify(
        path,
        end,
        150 * MS,
        0,
        15 * MS,
        size,
        backlog * BYTE,
        dict(
            R=ready * MS,
            used=[0],
            partial=True,
            current=current,
            reason="repeat" if not current else None,
        ),
    )


@pytest.mark.parametrize(
    "size,expected", [(30000, False), (30001, True), (75000, True), (75001, False)]
)
def test_fifo_including_partial_service(size, expected):
    row = sample(size)
    assert row["hold_B"] == 75000
    assert row["path_B"] == 30000
    assert row["M"] == expected
    assert row["exposed"]


def test_constant_rise_and_preexisting_reduction():
    for a, b in ((8, 8), (2, 8)):
        row = sample(40000, before=a, after=b)
        assert not row["M"] and not row["exposed"]
    row = sample(40000, at=-1)
    assert row["hold_B"] == row["path_B"] == 15000
    assert not row["M"]
    assert Service([(0, 8 * MS)]).budgets(100, 90, 0) == (0, 0, False)


def test_current_frame_deadline_and_missing_log():
    assert sample(30001)["A"]
    assert not sample(30001, current=False)["A"]
    assert not sample(30001, ready=151)["A"]
    path = Service([(0, 8 * MS)])
    with pytest.raises(Missing):
        path.budgets(1, 2, None)
    for result in [None, {}, dict(current=True, R=150, used=[]), dict(current=True, used=[1])]:
        with pytest.raises(Missing):
            classify(path, 0, 200, 0, 5, 16, 0, result)


def test_schedule_and_true_layer_counts():
    pytest.importorskip("torch")
    from benchmarks.motivation.codecs.hevc import layer_cfg
    from benchmarks.motivation.codecs.swift import schedule, timed_gpu

    done = set()
    h_levels = set()
    for frame, h, pair in schedule(60):
        assert frame not in done and set(pair) <= done
        done.add(frame)
        h_levels.add(h)
    assert done == set(range(60)) and h_levels == {-1, 0, 1, 2}
    for k in range(1, 7):
        cfg = layer_cfg(k)
        assert cfg.count("SourceHeight") == k and cfg.count("SourceWidth") == k
        assert cfg.count("NumSamplePredRefLayers") == k - 1
        assert f"QP{k - 1} : {46 - 4 * k}\n" in cfg
    calls = []
    a, b, _ = timed_gpu(lambda: calls.append("encode"), lambda: calls.append("sync"))
    assert b >= a and calls == ["sync", "encode", "sync"]


def test_relay_does_not_spend_idle_capacity(monkeypatch):
    """A late poll may read the second datagram before retiring the first."""
    import struct

    from benchmarks.motivation.transport import network as net

    now = 0
    # The second datagram is read 40 ns after the first packet has departed.
    events = [10, 1_000_050]
    packets = [(b"T" + struct.pack("!Q", 0), net.TX)] + [
        (net.HEADER.pack(j, 0, 0, 0, 2, 0, 0, j).ljust(1000 - net.IPUDP), net.TX) for j in (0, 1)
    ]
    sent = []

    class Relay:
        def recvfrom(self, n):
            return packets.pop(0)

        def sendto(self, data, target):
            sent.append((now, target))

        def setblocking(self, state):
            pass

        def settimeout(self, timeout):
            pass

    class Pipe:
        def poll(self):
            return len(sent) == 2

        def recv(self):
            return "finish"

    def wait(items, w, x, timeout):
        nonlocal now
        if events:
            now = events.pop(0)
            return [items[0]], [], []
        if items[1].poll():
            return [items[1]], [], []
        now += round(timeout * net.NS)
        return [], [], []

    monkeypatch.setattr(net, "clock", lambda: now)
    monkeypatch.setattr(net.select, "select", wait)
    raw = net.route(Relay(), Pipe(), [])
    assert [r[:3] for r in raw["rows"]] == [[10, 10, 1_000_010], [1_000_050, 1_000_050, 2_000_050]]
    assert sent == [(1_000_010 + net.PROP, net.RX), (2_000_050 + net.PROP, net.RX)]


def test_resume_checks_content_config_and_stored_hash(tmp_path):
    from benchmarks.motivation.records import digest, freeze

    path = tmp_path / "manifest.json"
    plan = {"videos": ["a", "b"], "K": [1, 2], "seed": 724}
    expected = freeze(path, plan)
    assert expected == digest(path) == freeze(path, plan)
    with pytest.raises(ValueError, match="input/config change"):
        freeze(path, {**plan, "seed": 725})
    assert digest(path) == expected
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="input/config change"):
        freeze(path, plan)


def test_budget_when_queue_is_partly_served():
    service = Service([(0, 8 * MS), (15 * MS, 2 * MS), (35 * MS, 8 * MS)])
    end = 10 * MS
    remaining = 12_000 * BYTE - service.at(end)
    hold, path, exposed = service.budgets(end, 50 * MS, remaining)
    assert remaining == 2_000 * BYTE
    assert hold == 38_000 * BYTE and path == 23_000 * BYTE and exposed
    assert not service.budgets(end, 15 * MS, remaining)[2]


def test_paced_held_exit_respects_residual_and_ingress():
    # 1 byte per microsecond, 1.5 bytes left on the head, then a gap and two full packets.
    pkts = [[0, 0, 0, 10, 0, 0], [1, 0, 1, 4, 0, 12000], [2, 1, 0, 8, 0, 12500]]
    assert held_exit(10000, 0, 1, pkts, UNIT * 3 // 2, 8 * MS) == 11500
    assert held_exit(10000, 0, 3, pkts, UNIT * 3 // 2, 8 * MS) == 24000
    assert held_exit(10000, 0, 1, pkts, 1, 8 * MS) == 10001


def test_skip_reasons_exclusive_and_strict():
    from benchmarks.motivation.transport.network import decision

    assert decision(True, 96000000, 50000, 1000000) == "newer_capture"
    assert decision(False, 95000000, 50000, 1000000) == "age_limit"
    assert decision(False, 94999999, 16384, 100000) is None
    assert decision(False, 94999999, 60000, 8000000) is None
    assert decision(False, 94999999, 60001, 8000000) == "pacer_backlog"
    assert decision(False, 94999999, 16385, 100000) == "pacer_backlog"


@pytest.mark.parametrize("mv", [2, 128, -128])
def test_once_encodes_original_analysis_but_uses_wire_symbols(mv):
    torch = pytest.importorskip("torch")
    from benchmarks.motivation.transport import grace

    # Only an unchanged motion field may reuse the initial prediction.
    calls = []

    class Model:
        scale_factor = 1

        def opticFlow(self, cur, ref):
            return torch.full_like(cur, mv)

        def mvEncoder(self, x):
            return x

        def mvDecoder(self, x):
            calls.append("predict")
            return x

        def motioncompensation(self, x, y):
            return y, None

        def resEncoder(self, x):
            assert x[0].item() == 1 - mv
            return x

        def round_values(self, x):
            return torch.tensor([1.0, 200.0, -200.0])

        def respriorEncoder(self, x):
            return x

        def respriorDecoder(self, z):
            return torch.tensor([0.001, grace.gw.RES_SKIP_SIGMA, 4.0])

        def unround_values(self, x):
            return x

        def resDecoder(self, x):
            calls.append("reconstruct")
            assert x.tolist() == [0, 127, -127]
            return x

    bank = object.__new__(grace.Grace)
    bank.models = [Model()]
    bank.reconstructions = bank.repredictions = 0
    sent, _z, res, _, rec = bank.encode_p(0, torch.ones(3), torch.zeros(3))
    np.testing.assert_array_equal(sent, [np.clip(mv, -127, 127)] * 3)
    np.testing.assert_array_equal(res, [0, 127, -127])
    assert calls.count("predict") == 1 + bank.repredictions == 1 + int(abs(mv) > 127)
    assert calls.count("reconstruct") == bank.reconstructions == 1
    assert torch.equal(rec, torch.tensor((sent + res).clip(0, 1)).half())


@pytest.mark.parametrize("method", ["WebRTC", "MAE"])
@pytest.mark.parametrize("queued, expected", [(1_600_000, "P"), (1_600_001, "skip")])
def test_avc_sender_only_skips_on_outage(monkeypatch, method, queued, expected):
    from queue import Queue
    from types import SimpleNamespace

    from benchmarks.motivation.transport import endpoints as app

    # Queue one more source slot at the exact threshold or one byte above it.
    live = SimpleNamespace(
        capture=Queue(),
        cc=(6_400_000, 1, 0, -1),
        queued=0,
        pending=[],
        run=lambda _: None,
        error=None,
        tx=[],
        feedback=[],
    )
    live.capture.put((0, 0))
    live.capture.put((1, 1))

    def encode(frame, index, target, score):
        assert (target, score) == (6_400_000, 1)
        live.queued = queued - app.HEADER.size - app.IPUDP - 1
        return b"x", index == 0, {}

    monkeypatch.setattr(app, "Live", lambda *_: live)
    monkeypatch.setattr(
        app.gcc, "Encoder", lambda _: SimpleNamespace(encode=encode, close=lambda: None)
    )
    frames, *_ = app.send(None, method, [None, None], None, False, False)
    assert [f["kind"] for f in frames] == ["I", expected]
    assert frames[1]["reason"] == ("outage_backlog" if expected == "skip" else None)
