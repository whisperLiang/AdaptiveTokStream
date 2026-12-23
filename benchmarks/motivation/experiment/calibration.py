"""Warmup, decoder reserve estimates and independent checks on calibration traces."""

import statistics

import numpy as np

from ..config import METHODS, N_CAL
from ..records import dump, freeze, hashes, load, read, require, write
from ..runtime import frozen
from ..transport.network import BYTE, PROP, RATE
from ..transport.replay import Service, counts, cross_check, replay, validate


def exercise(w, cal, root, methods):
    write(root / "probe.json", w.probe)
    for method in methods:
        for label in ("warm", "cal"):
            raw = w.session(method, cal, [], 0, check=True)
            dump(root / f"{method}-{label}.json.gz", raw)
            validate(raw)
        ds = [f["R"] - f["decode"] for f in raw["frames"] if f["kind"] == "P" and not f["partial"]]
        if len(ds) < 5:
            raise ValueError("insufficient calibration")
        print(method, "full P", len(ds), flush=True)
    if "GRACE" in methods:
        loss = w.session("GRACE", cal, [], 0, erase=True, check=True)
        dump(root / "resync.json.gz", loss)
        validate(loss)
        if len(loss["resync"]) != 1 or sum(f.get("partial", False) for f in loss["frames"]) != 1:
            raise ValueError("missing real partial reconstruction")
        change = loss["resync"][0]
        if change["checksum"] != loss["frames"][change["through"]]["checksum"]:
            raise ValueError("resync did not align references")


def reserves(folder):
    values = {}
    count = {}
    for m in METHODS:
        observations = []
        for j in range(N_CAL):
            raw = load(folder / f"{m}-reserve-{j}.json.gz")
            validate(raw)
            require(
                raw["method"] == m and raw["n"] == 32 and len(raw["link"]["effective"]) == 1,
                "calibration trace",
            )
            observations.extend(
                f["R"] - f["decode"] for f in raw["frames"] if f["kind"] == "P" and not f["partial"]
            )
        count[m] = len(observations)
        require(count[m] > 0, "no calibration frames")
        values[m] = int(np.ceil(np.percentile(observations, 95)))
    return values, count


def audit_calibration(folder, cfg):
    cal = folder / cfg["calibration"]
    probe = read(cal / "probe.json")
    first = probe["rows"][0][1]
    last = probe["rows"][-1][2]
    events = probe["effective"]
    integral = sum(
        rate * (min(b, last) - max(a, first))
        for (a, rate), b in zip(events, [e[0] for e in events[1:]] + [last])
    )
    path = Service(events)
    for (enter, start, end, sent), receipt in zip(probe["rows"], probe["arrivals"], strict=True):
        require(
            enter <= start < end
            and end + PROP <= sent <= receipt
            and 0 <= path.at(end) - path.at(start) - 1000 * BYTE < max(path.r),
            "probe packet",
        )
    require(
        abs(integral / BYTE - 600_000) < 0.125
        and len(probe["arrivals"]) == len(probe["rows"]) == 600
        and all(e[3] for e in probe["events"]),
        "probe accounting",
    )
    common = int(statistics.median(cfg["decoder_p95_ns"].values()))
    full = {}
    for method in METHODS:
        for label in ("warm", "cal", "step"):
            raw = load(cal / f"{method}-{label}.json.gz")
            d = cfg["decoder_p95_ns"][method]
            rr = replay(raw, d, common)
            cross_check(raw, d, common, rr)
            if label == "cal":
                full[method] = counts(rr)["full"]
            if method == "GRACE" and label != "step":
                require(
                    all(
                        f.get("tx_checksum") and f["tx_checksum"] == f["checksum"]
                        for f in raw["frames"]
                        if f["kind"] != "skip"
                    ),
                    "GRACE reference drift",
                )
    loss = load(cal / "resync.json.gz")
    validate(loss)
    (change,) = loss["resync"]
    (frame,) = (f for f in loss["frames"] if f.get("partial"))
    require(
        frame["fid"] == change["fid"]
        and frame["R"] < change["feedback"] <= change["start"]
        and change["end"] > change["start"]
        and change["checksum"] == loss["frames"][change["through"]]["checksum"]
        and loss["link"]["erased"] is not None,
        "GRACE fast resync",
    )
    return dict(
        full=full,
        p95_ns=cfg["decoder_p95_ns"],
        common_ns=common,
        probe_absolute_error_bits=abs(integral / BYTE - 600000) * 8,
        probe_max_delivery_lag_ns=probe["max_delivery_lag_ns"],
        correction_frames=change["frames"],
        correction_ns=change["end"] - change["start"],
        correction_feedback_wait_ns=change["start"] - change["feedback"],
        partial_fid=frame["fid"],
        through=change["through"],
        matched=change["checksum"],
    )


def prepare(w, root, config, cal):
    folder = root / "rtc"
    p = folder / "manifest.json"
    require(w.bank.grid_hash == read(root / "qualification/grid.json"), "grid changed")
    if p.exists():
        old = frozen(p, root)
        d = folder / old["calibration"]
        require(hashes(d.glob("*")) == old["calibration_files"], "changed calibration")
        require(
            reserves(d) == (old["decoder_p95_ns"], old["reserve_counts"]),
            "reserve drift",
        )
        for m in METHODS:
            validate(w.session(m, cal, [], 0, check=True))
    else:
        d = folder / f"calibration{len(list(folder.glob('calibration*')))}"
        d.mkdir()
        write(d / "grid.json", w.bank.grid_hash)
        exercise(w, cal, d, METHODS)
        # Separate uninstrumented repetitions measure service under actual overlap.
        for j in range(N_CAL):
            for m in METHODS:
                print("reserve", j, m, flush=True)
                raw = w.session(m, cal, [], 0)
                validate(raw)
                dump(d / f"{m}-reserve-{j}.json.gz", raw)
        for m in METHODS:
            raw = w.session(m, cal, [[300_000_000, 2_000_000], [800_000_000, RATE]], 75)
            validate(raw)
            dump(d / f"{m}-step.json.gz", raw)
    values, count = reserves(d)
    print("independent calibration", values, count, flush=True)
    config.update(
        decoder_p95_ns=values,
        reserve_counts=count,
        calibration=d.name,
        calibration_files=hashes(d.glob("*")),
    )
    details = audit_calibration(folder, config)
    details.update(reserve_counts=count, full_label="full counts in separate checksum sessions")
    write(root / "calibration-audit.json", details)
    return freeze(p, config)
