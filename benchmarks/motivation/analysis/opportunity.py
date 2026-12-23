"""Per-frame byte bounds, based only on times recorded by the sender and relay."""

from math import floor

from ..config import DEADLINE
from ..records import require
from ..transport.network import PROP

CUTS = ("step", "ack", "update", "decrease")


def boundaries(raw):
    """Only a packet with some service inside the drop could reflect the changed service."""
    _, (t, _), (restore, _) = raw["link"]["effective"]
    ack = min((p[10] for p in raw["packets"] if p[7] > t and p[6] < restore), default=None)
    update = decrease = None
    if ack is not None:
        last = raw["frames"][0]["target_bps"]
        for when, _, _, _, _, target, _ in raw["feedback"]:
            if when >= ack:
                if update is None:
                    update = when
                if target < last:
                    decrease = when
                    break
            last = target
    return {"step": t, "ack": ack, "update": update, "decrease": decrease}


def bound(packets, cutoff, u, budget):
    """Already paced bytes cannot be recalled. Budget includes all on-wire headers."""
    if cutoff is None:
        return {
            "before_u": 0,
            "unsent_B": None,
            "not_entered_B": None,
            "can_shrink": 0,
            "prefix_fits": 0,
        }
    sent = sum(p[3] for p in packets if p[4] <= cutoff)
    unsent = sum(p[3] for p in packets if p[4] > cutoff)
    pending = sum(p[3] for p in packets if p[5] > cutoff)
    require(unsent <= pending, "send after bottleneck entry")
    possible = cutoff < u and sent <= budget
    return {
        "before_u": int(cutoff < u),
        "unsent_B": unsent,
        "not_entered_B": pending,
        "can_shrink": int(possible),
        "prefix_fits": int(possible and packets[0][3] <= budget),
    }


def inspect(raw, replay, reserve, ids):
    """Return exactly one observation per mismatched P, even if multiple share an event."""
    mismatches = [r for r in replay if r["kind"] == "P" and r["M"]]
    if not mismatches:
        return []
    times = boundaries(raw)
    t = times["step"]
    result = []
    for r in mismatches:
        f = raw["frames"][r["fid"]]
        size = f["S"]
        budget = r["path_B"]
        u = f["c"] + DEADLINE - reserve - PROP
        require(f["e"] < t < u and budget < size <= r["hold_B"], "M outside exposure")
        packets = [p for p in raw["packets"] if p[1] == f["fid"]]
        require(packets and sum(p[3] for p in packets) == size, "missing packets")
        prefix = 0
        for p in packets:
            if prefix + p[3] > budget:
                break
            prefix += p[3]
        row = {
            "method": raw["method"],
            "video": raw["video"],
            "drop_pct": raw["drop"],
            "seed": raw["seed"],
            "fid": f["fid"],
            "ready": int(r["A"]),
            "window": int(f["fid"] in ids),
            "S_B": size,
            "B_hold_B": r["hold_B"],
            "B_path_B": budget,
            "trim_B": size - floor(budget),
            "rho_pct": 100 * (size - budget) / size,
            "largest_whole_prefix_B": prefix,
            "e_to_step_ms": (t - f["e"]) / 1e6,
            "step_to_u_ms": (u - t) / 1e6,
            "last_send_ms": (packets[-1][4] - t) / 1e6,
            "last_enter_ms": (packets[-1][5] - t) / 1e6,
        }
        for name, when in times.items():
            row[f"{name}_ms"] = (when - t) / 1e6 if when is not None else None
            row.update({f"{name}_{k}": v for k, v in bound(packets, when, u, budget).items()})
        result.append(row)
    return result
