"""Independent byte and timing checks over captured UDP packets, in nanoseconds."""

import statistics
from bisect import bisect_right
from collections import Counter

import numpy as np

UNIT = 8_000_000_000
MS = 1_000_000
PROP = 15 * MS
LIMIT = 150 * MS


def check(test, reason):
    if not test:
        raise ValueError(reason)


def held_exit(t, first, last, packets, residual, rate):
    # One counterfactual: keep actual ingress timestamps (including pacing).
    # Re-use all pre-e state and the head's remaining work in units of bit/s * ns.
    for i in range(first, last):
        pkt = packets[i]
        t = max(t, pkt[5])
        t += ((residual if i == first else pkt[3] * UNIT) + rate - 1) // rate
    return t


def examine(raw, reserves, replay, session=None):
    method = raw["method"]
    drop = raw["drop"]
    d = reserves[method]
    common = int(statistics.median(reserves.values()))
    events = raw["link"]["effective"]
    times, rates = zip(*events)
    packets = raw["packets"]
    starts = times[1::2] if drop else ()
    frames = raw["frames"]
    rows = []
    next_packet = 0
    skips = Counter()
    head = 0
    last_frame = None
    first_fid = frames[0]["c"]
    check(first_fid == times[0], "capture origin")
    check(raw["link"]["erased"] is None and not raw["link"]["overflow"], "unexpected loss")

    def service(t, u):
        if u <= t:
            return 0
        j = bisect_right(times, t) - 1
        capacity = 0
        while t < u:
            end = min(times[j + 1], u) if j + 1 < len(times) else u
            capacity += (end - t) * rates[j]
            t = end
            j += 1
        return capacity

    prior_exit = 0
    for seq, packet in enumerate(packets):
        number, _, _, size, sent, arrived, busy, done, forwarded, rx, ack = packet
        check(seq == number and 54 < size <= 1200, "packet metadata")
        check(
            sent <= arrived and max(arrived, prior_exit) == busy < done,
            "FIFO discipline",
        )
        check(done + PROP <= forwarded <= rx <= ack - PROP, "media and ACK chronology")
        # Nanoseconds are rounded up at the last packet bit, even across a rate change.
        surplus = service(busy, done) - size * UNIT
        check(0 <= surplus < rates[bisect_right(times, done - 1) - 1], "link byte service")
        prior_exit = done

    for i, f in enumerate(frames):
        check(f["fid"] == i, "slot")
        c = f["c"]
        deadline = c + LIMIT
        if f["kind"] == "skip":
            check(f.get("reason") and "e" not in f, "unexpected skip")
            check(not replay[i]["A"], "skip scored")
            continue
        e = f["e"]
        u = deadline - PROP - d
        actual_decode = f["R"] - f["decode"]
        # All frames are encoded-to-completion then queued exactly once in the observed data.
        j = next_packet
        while next_packet < len(packets) and packets[next_packet][1] == i:
            next_packet += 1
        part = packets[j:next_packet]
        check(
            part and e <= part[0][4] and (last_frame is None or last_frame["e"] < e),
            "queue order",
        )
        size = sum(p[3] for p in part)
        check(size == f["S"] and [p[3] for p in part] == f["sizes"], "incomplete media")
        check(
            f["current"] and f["used"] == [p[0] for p in part] and not f["partial"],
            "partial or stale",
        )
        check(
            max(p[9] for p in part) <= f["release"] <= f["decode"] <= f["R"],
            "receiver chronology",
        )
        if f["feedback"] != -1:
            obs = raw["feedback"][f["feedback"]]
            check(
                obs[0] <= f["start"] and obs[4:6] == [f["score"], f["target_bps"]],
                "future rate",
            )
        if "x264" in f:
            x = f["x264"]
            adapt = method == "MAE" and f["score"] > 2
            kbps = int(f["target_bps"] / 1000)
            check(
                x["mode"] == (4 if method == "MAE" else 2)
                and x["keyint"] == 1500
                and x["threads"] == 1,
                "AVC mode",
            )
            check(
                x["requested_kbps"] == x["maxrate_kbps"] == kbps
                and x["vbv_kbit"] == max(kbps // 30, int((0.04 if adapt else 0.5) * kbps)),
                "VBV readback",
            )
        while head < j and packets[head][7] <= e:
            head += 1
        # Fully delivered-to-link-exit bytes never count as backlog.
        balance = sum(pkt[3] for pkt in packets[head:j]) * UNIT
        partial = service(packets[head][6], e) if head < j else 0
        balance -= partial
        check(balance >= 0, "negative queue")
        speed = rates[bisect_right(times, e) - 1]
        available = max(0, u - e)
        steady = max(0, available * speed - balance)
        moving = max(0, service(e, u) - balance)
        whole = size * UNIT
        m = moving < whole <= steady
        a = f["R"] <= deadline
        exposed = any(e < t < u for t in starts)
        x = replay[i]
        check(m == x["M"] and a == x["A"] and x["exposed"] == exposed, "classification")
        check(
            all(
                abs(v / UNIT - x[k]) < 1e-6
                for k, v in [("hold_B", steady), ("path_B", moving), ("Q_B", balance)]
            ),
            "byte comparison",
        )
        if f["kind"] == "I":
            last_frame = f
            skips["I"] += 1
            skips["I_late"] += not a
            continue
        check(f["kind"] == "P", "unexpected coding type")
        # A diagnostic that retains the observed (feedback-dependent) pacing of this factual run.
        hold_finish = held_exit(
            e, head, next_packet, packets, packets[head][3] * UNIT - partial, speed
        )
        dynamic_finish = part[-1][7]
        check(not (dynamic_finish <= u and moving < whole), "dynamic capacity too small")
        check(not (hold_finish <= u and steady < whole), "held capacity too small")
        gate = hold_finish <= u < dynamic_finish
        stage = dict(
            wait=f["start"] - c,
            encode=e - f["start"],
            c_to_e=e - c,
            e_to_release=f["release"] - e,
            rx_queue=f["decode"] - f["release"],
            decode=actual_decode,
            total=f["R"] - c,
        )
        check(
            sum(stage[s] for s in ("wait", "encode", "e_to_release", "rx_queue", "decode"))
            == stage["total"],
            "accounting",
        )

        def alternative(reserve):
            stop = deadline - PROP - reserve
            return service(e, stop) < whole + balance <= speed * (stop - e)

        exposure_time = min((t - e for t in starts if e < t < u), default=0)
        entry = next((t for t in starts if e < t < u), None)
        during = speed < rates[0]
        # Predictable flags are calculated without altering the original classification.
        row = dict(
            video=raw["video"],
            drop=drop,
            seed=raw["seed"],
            method=method,
            fid=i,
            size_B=size,
            queue_B=balance / UNIT,
            hold_B=steady / UNIT,
            path_B=moving / UNIT,
            ms_left=(u - e) / MS,
            exposure_ms=exposure_time / MS,
            early_service_B=(entry - e) * speed / UNIT if entry is not None else 0,
            exposed=exposed,
            eligible=steady >= whole,
            mismatch=m,
            ready=a,
            e_in_dip=during,
            gate_M=gate,
            paced_hold=hold_finish <= u,
            actual_exit=dynamic_finish <= u,
            same_reserve_M=alternative(common),
            observed_d_M=alternative(actual_decode),
            zero_d_M=alternative(0),
            has_queue=bool(balance),
            over_without_link=e + actual_decode + PROP > deadline,
            over_compute_alone=stage["encode"] + actual_decode + PROP > LIMIT,
            over_even_free_net=e + actual_decode > deadline,
            late_if_no_tx_wait=(f["R"] - f["start"]) > LIMIT,
            first_byte_delay_ms=(part[0][5] - e) / MS,
            paced_excess_ms=(dynamic_finish - e) / MS,
            model=f.get("model", ""),
            BWE_Mbps=f["target_bps"] / 1e6,
            vbv_low=method == "MAE" and f["score"] > 2,
            bitrate_readback_mismatch=(
                "x264" in f and f["x264"]["bitrate_kbps"] != f["x264"]["requested_kbps"]
            ),
            before_first=e < times[1],
            vc_ms=(e - first_fid) / MS,
            entered_before=c < times[1],
            **{k + "_ms": v / MS for k, v in stage.items()},
        )
        check(row["same_reserve_M"] == replay[i]["common_M"], "common reserve")
        rows.append(row)
        last_frame = f

    check(next_packet == len(packets), "unassigned packets")
    if session:
        check(
            int(session["N"]) == len(rows)
            and int(session["M"]) == sum(r["mismatch"] for r in rows),
            "denominator",
        )
        check(
            int(session["slot_misses"])
            == len(frames) - sum(r["ready"] for r in rows) - skips["I"] + skips["I_late"],
            "slot misses",
        )
    return rows, skips


def timing(group):
    out = {}
    for key in [
        "wait_ms",
        "encode_ms",
        "c_to_e_ms",
        "e_to_release_ms",
        "rx_queue_ms",
        "decode_ms",
        "total_ms",
        "ms_left",
        "size_B",
        "queue_B",
        "hold_B",
        "path_B",
        "BWE_Mbps",
        "first_byte_delay_ms",
    ]:
        q = np.percentile([r[key] for r in group], [5, 50, 95])
        for quant, v in zip((5, 50, 95), q):
            out[f"{key}_q{quant}"] = round(float(v), 5)
    return out
