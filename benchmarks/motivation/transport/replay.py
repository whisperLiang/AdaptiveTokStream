"""Offline paired replay. Accumulate in bits/s times ns, including the last partial byte."""

import itertools
from bisect import bisect_right
from itertools import groupby

from ..config import DEADLINE, validate_start
from ..records import require
from .network import BYTE, FIFO, PROP, RATE


class Service:
    def __init__(self, events):
        self.t, self.r = map(list, zip(*events))
        require(self.t == sorted(self.t) and min(self.r) > 0, "capacity trace")
        self.cumulative = [0]
        for i in range(1, len(self.t)):
            self.cumulative.append(
                self.cumulative[-1] + (self.t[i] - self.t[i - 1]) * self.r[i - 1]
            )

    def at(self, t):
        j = bisect_right(self.t, t) - 1
        require(j >= 0, "clock before capture")
        return self.cumulative[j] + (t - self.t[j]) * self.r[j]

    def budgets(self, e, u, q):
        require(q is not None and q >= 0, "queue unknown")
        if u <= e:
            return 0, 0, False
        j = bisect_right(self.t, e) - 1
        hold = self.r[j] * (u - e)
        path = self.at(u) - self.at(e)
        falling = any(self.r[i] < self.r[i - 1] for i in range(j + 1, bisect_right(self.t, u - 1)))
        return max(0, hold - q), max(0, path - q), falling


def classify(service, e, deadline, reserve, propagation, size, q, outcome):
    require(size > 0 and outcome is not None, "missing size or receiver outcome")
    bh, bp, fall = service.budgets(e, deadline - reserve - propagation, q)
    if outcome.get("current"):
        require(
            outcome.get("R") is not None and outcome.get("used"),
            "missing readiness/packet IDs",
        )
        ok = outcome["R"] <= deadline
    else:
        require(bool(outcome.get("reason")), "unlogged reconstruction")
        ok = False
    return dict(hold_B=bh / BYTE, path_B=bp / BYTE, M=bp < size * BYTE <= bh, A=ok, exposed=fall)


def validate(raw):
    validate_start(raw)
    frames = raw["frames"]
    packets = raw["packets"]
    service = Service(raw["link"]["effective"])
    require(frames[0]["c"] == service.t[0] and service.r[0] == RATE, "bad frame zero")
    require(raw["link"]["peak"] <= FIFO and not raw["link"]["overflow"], "overflow")
    require(
        len(frames) == raw["n"] and [f["fid"] for f in frames] == list(range(raw["n"])),
        "slots",
    )
    require(all(a["c"] < b["c"] for a, b in zip(frames, frames[1:])), "captures")
    require(list(map(len, packets)) == [11] * len(packets), "packet columns")
    previous = 0
    for i, (seq, fid, j, b, s, a, t, z, f, r, ack) in enumerate(packets):
        require(
            seq == i and b <= 1200 and s <= a <= t <= z and z + PROP <= f,
            "causality or MTU",
        )
        require(t == max(a, previous), "FIFO reset or gap")
        excess = service.at(z) - service.at(t) - b * BYTE
        require(0 <= excess < RATE, "byte service error")
        previous = z
        if i != raw["link"]["erased"]:
            require(
                r is not None and ack is not None and f <= r <= ack - PROP,
                "missing forward or reverse",
            )
    groups = [(fid, list(ps)) for fid, ps in groupby(packets, key=lambda p: p[1])]
    require(
        [fid for fid, _ in groups] == [f["fid"] for f in frames if f["kind"] != "skip"],
        "frame association",
    )
    prior = None
    for i, ps in groups:
        f = frames[i]
        require(
            f["sizes"] == [p[3] for p in ps] and f["S"] == sum(f["sizes"]),
            "incomplete output",
        )
        require([p[2] for p in ps] == list(range(len(ps))), "fragment IDs")
        require(f["c"] <= f["start"] <= f["e"] <= f["enqueue"] <= ps[0][4], "tx time")
        require(f["ref_ready"] == prior and f["release"] <= f["decode"] <= f["R"], "rx time")
        require(prior is None or prior <= f["decode"], "dependency")
        used = {p[0] for p in ps if p[9] is not None and p[9] <= f["decode"]}
        require(
            set(f["used"]) <= used and (f["partial"] or len(f["used"]) == len(ps)),
            "packet usage",
        )
        if f.get("x264"):
            p = f["x264"]
            ratio = 0.04 if raw["method"] == "MAE" and f["score"] > 2 else 0.5
            require(
                p["mode"] == (4 if raw["method"] == "MAE" else 2)
                and p["rc"] == 2
                and p["threads"] == 1,
                "encoder path",
            )
            require(
                p["vbv_kbit"] == max(int(p["requested_kbps"] * ratio), p["requested_kbps"] // 30)
                and p["maxrate_kbps"] == p["requested_kbps"],
                "ineffective VBV change",
            )
        prior = f["R"]
    return service


def replay(raw, reserve, common):
    service = validate(raw)
    packets = raw["packets"]
    result = []
    pending = 0
    first = 0
    for f in raw["frames"]:
        if f["kind"] == "skip":
            require(f["reason"], "missing skip reason")
            result.append(dict(fid=f["fid"], kind="skip", A=False))
            continue
        e = f["e"]
        while pending < first and packets[pending][7] <= e:
            pending += 1
        queue = sender = pre_enter = 0
        for i in range(pending, first):
            _, _, _, b, s, a, t, *_ = packets[i]
            queued = b * BYTE
            if t < e:
                queued -= service.at(e) - service.at(t)
            queue += queued
            if a > e:
                pre_enter += queued
            if s > e:
                sender += queued
        deadline = f["c"] + DEADLINE

        row = classify(service, e, deadline, reserve, PROP, f["S"], queue, f)
        if raw["drop"] == 0:
            require(
                row["hold_B"] == row["path_B"] and not row["M"],
                "constant link mismatch",
            )
        row.update(
            fid=f["fid"],
            kind=f["kind"],
            Q_B=queue / BYTE,
            pacer_B=sender / BYTE,
            socket_B=(pre_enter - sender) / BYTE,
            fifo_B=(queue - pre_enter) / BYTE,
            common_M=classify(service, e, deadline, common, PROP, f["S"], queue, f)["M"],
            partial=f["partial"],
        )
        result.append(row)
        first += len(f["sizes"])
    return result


def cross_check(raw, d, common, results):
    """Alternative ledger using completed packets and segment overlaps, no Service.at."""
    events = raw["link"]["effective"]
    ends = [p[7] for p in raw["packets"]]
    sums = [0, *itertools.accumulate(p[3] for p in raw["packets"])]

    def total(a, b):
        return sum(
            rate * max(0, min(b, stop) - max(a, start))
            for (start, rate), stop in zip(events, [x[0] for x in events[1:]] + [b])
        )

    # Compare every capacity switch with the independently reconstructed busy queue.
    entered = [p[5] for p in raw["packets"]]
    for step, (requested, applied, busy, count, head) in enumerate(raw["link"]["events"], 1):
        require(requested <= applied == events[step][0], "step timestamp")
        first = bisect_right(ends, applied)
        last = bisect_right(entered, applied)
        require(count == last - first and busy == sums[last] - sums[first], "step queue")
        unused = 0
        if count:
            p = raw["packets"][first]
            unused = p[3] * BYTE - total(p[6], applied)
        require(head == unused, "residual service at switch")

    submitted = 0
    for f, row in zip(raw["frames"], results, strict=True):
        if f["kind"] == "skip":
            require(not row["A"] and f.get("reason"), "unaccounted slot")
            continue
        e = f["e"]
        served = bisect_right(ends, e)
        backlog = (sums[submitted] - sums[served]) * BYTE
        if served < submitted:
            backlog -= total(raw["packets"][served][6], e)
        require(abs(row["Q_B"] - backlog / BYTE) < 1e-6, "independent queue")
        require(
            abs(row["Q_B"] - row["fifo_B"] - row["socket_B"] - row["pacer_B"]) < 1e-6,
            "split of queue",
        )
        first = submitted
        submitted += len(f["sizes"])
        s = sums[submitted] - sums[first]
        c = next(rate for start, rate in reversed(events) if start <= e)
        deadline = f["c"] + DEADLINE
        for reserve, key in [(d, "M"), (common, "common_M")]:
            u = deadline - PROP - reserve
            required = s * BYTE + backlog
            require(
                (total(e, u) < required <= c * (u - e)) == row[key],
                "independent mismatch",
            )
        require(
            row["A"] == (bool(f["used"]) and f["current"] and f["R"] <= deadline),
            "independent reconstruction",
        )
        if f["feedback"] >= 0:
            feedback = raw["feedback"][f["feedback"]]
            require(
                feedback[0] <= f["start"] and feedback[4:6] == [f["score"], f["target_bps"]],
                "noncausal feedback",
            )
        if "x264" in f:
            params = f["x264"]
            require(
                params["requested_kbps"] == int(f["target_bps"] / 1000)
                and params["keyint"] == 1500,
                "x264 rate or keyframe interval",
            )
    require(submitted == len(ends), "unattributed packets")


def counts(rr):
    p = [x for x in rr if x["kind"] == "P"]
    mismatched = [x for x in p if x["M"]]
    a = sum(x["A"] for x in mismatched)
    return dict(
        slots=len(rr),
        skips=sum(x["kind"] == "skip" for x in rr),
        intra=sum(x["kind"] == "I" for x in rr),
        no_output=sum(x["kind"] == "empty" for x in rr),
        N=len(p),
        M=len(mismatched),
        M_ready=a,
        M_late=len(mismatched) - a,
        M_ready_partial=sum(x["A"] and x["partial"] for x in mismatched),
        M_ready_full=sum(x["A"] and not x["partial"] for x in mismatched),
        partial=sum(x["partial"] for x in p),
        full=sum(not x["partial"] for x in p),
        exposed=sum(x["exposed"] for x in p),
        common_M=sum(x["common_M"] for x in p),
        slot_misses=sum(not x["A"] for x in rr),
    )
