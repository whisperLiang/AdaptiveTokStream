"""Serialize compact feedback against the archived 96-frame control event sequence."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from adaptivetokstream.backends.upstream import sha256
from adaptivetokstream.media import write_json
from adaptivetokstream.protocol import EOS, Ack, Status, write_ack, write_status
from adaptivetokstream.transport import frame_message

BUDGETS = (8, 16, 32, 64, 128, 256)
AGGREGATION_MS = 100


def changes(events):
    groups = defaultdict(list)
    for row in events:
        if row["event"] in ("PACKET_RECEIVED", "DECODE_COMPLETED", "BLOCK_PLAYED"):
            bucket = int(row["time"] * 1000 / AGGREGATION_MS)
            groups[bucket].append(row)
    return sorted(groups.items())


def replay(report):
    received, decoded = {}, {}
    feedback = []
    playback = decode_us = 0
    for bucket, rows in changes(report["events"]):
        touched = set()
        for row in rows:
            unit = row["block"]
            if row["event"] == "PACKET_RECEIVED":
                received[unit] = max(received.get(unit, 0), (row["prefix"] * 13 + 7) // 8)
                touched.add(unit)
            elif row["event"] == "DECODE_COMPLETED":
                decoded[unit] = BUDGETS.index(row["prefix"]) + 1
                decode_us = round(row["elapsed_ms"] * 1000)
                touched.add(unit)
            else:
                playback = 4 * (unit + 1)
        acks = tuple(Ack(unit, received[unit], decoded.get(unit, 0), False) for unit in sorted(touched))
        ack_size = len(write_ack(acks)) if acks else 0
        rate = sum(row.get("size_bytes", 0) for row in rows) * 1000 / AGGREGATION_MS
        status = Status(0, decode_us, rate, playback)
        feedback.append({"bucket": bucket, "events": len(rows), "ack_bytes": ack_size,
                         "status_bytes": len(write_status(status))})
    eos = len(frame_message(EOS, b""))
    new = eos + sum(r["ack_bytes"] + r["status_bytes"] for r in feedback)
    old = report["summary"]["application_bytes"]["sent"]
    return {"frames": report["metadata"]["frame_count"], "aggregation_ms": AGGREGATION_MS,
            "legacy_reverse_application_bytes": old, "compact_serialized_bytes": new,
            "reduction_percent": 100 * (1 - new / old), "eos_bytes": eos, "intervals": feedback,
            "scope": "historical control event replay, same timed events and prior block IDs"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--receiver-log", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = replay(json.loads(args.receiver_log.read_bytes()))
    report["input_sha256"] = sha256(args.receiver_log)
    write_json(args.output, report)


if __name__ == "__main__":
    main()
