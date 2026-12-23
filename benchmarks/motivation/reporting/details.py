"""Post hoc comparison of byte budgets and packet pacing on verified traces only."""

from pathlib import Path

from ..analysis.ledger import examine
from ..analysis.opportunity import boundaries
from ..config import DEADLINE
from ..records import digest, load, read, require, rows, table
from ..transport.network import PROP


def details(root):
    cfg = read(root / "rtc/manifest.json")
    out = []
    for r in rows(root / "session_index.csv"):
        if not (int(r["M"]) or int(r["pacing_M"])):
            continue
        require(
            digest(r["raw"]) == r["sha256"] and digest(r["replay"]) == r["replay_sha256"],
            "trace digest",
        )
        raw = load(Path(r["raw"]))
        rr = load(Path(r["replay"]))
        frames, _ = examine(raw, cfg["decoder_p95_ns"], rr)
        require(
            sum(f["gate_M"] for f in frames) == int(r["pacing_M"])
            and sum(f["mismatch"] for f in frames) == int(r["M"]),
            "discrepant counts",
        )
        ts = boundaries(raw)
        ack = ts["ack"]
        for entry in frames:
            if not (entry["gate_M"] or entry["mismatch"]):
                continue
            i = entry["fid"]
            frame = raw["frames"][i]
            c = frame["c"]
            u = c + DEADLINE - PROP - int(r["reserve_ns"])
            packets = [p for p in raw["packets"] if p[1] == i]
            require(
                not frame["partial"] and frame["used"] == [p[0] for p in packets],
                "full frame check",
            )
            out.append(
                {
                    "method": r["method"],
                    "drop_pct": float(r["drop_pct"]),
                    "after_mbps": int(r["after_mbps"]),
                    "video": r["video"],
                    "seed": r["seed"],
                    "fid": i,
                    "budget_M": int(entry["mismatch"]),
                    "paced_M": int(entry["gate_M"]),
                    "ready": int(entry["ready"]),
                    "bytes": frame["S"],
                    "packets": len(packets),
                    "used": len(frame["used"]),
                    "model_budget_B": entry["path_B"],
                    "e_ms": (frame["e"] - c) / 1e6,
                    "step_ms": (ts["step"] - c) / 1e6,
                    "u_ms": (u - c) / 1e6,
                    "last_send_ms": (packets[-1][4] - c) / 1e6,
                    "last_exit_ms": (packets[-1][7] - c) / 1e6,
                    "last_receive_ms": (packets[-1][9] - c) / 1e6,
                    "decode_start_ms": (frame["decode"] - c) / 1e6,
                    "ready_ms": (frame["R"] - c) / 1e6,
                    "reserve_ms": int(r["reserve_ns"]) / 1e6,
                    "actual_decode_ms": (frame["R"] - frame["decode"]) / 1e6,
                    "ack_ms": (ack - c) / 1e6 if ack is not None else None,
                    "ack_unsent_B": sum(p[3] for p in packets if p[4] > ack)
                    if ack is not None
                    else None,
                    "source": r["raw"],
                }
            )
    require(
        sum(r["budget_M"] for r in out) == read(root / "verified.json")["total_M"],
        "M count",
    )
    if out:
        table(root / "timing_cases.csv", out)
    return out
