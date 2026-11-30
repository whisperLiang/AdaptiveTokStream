"""Replay real Ordered LD prefixes over TCP and require an independent recovery."""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from adaptivetokstream.asset import VideoAsset
from adaptivetokstream.backends.contracts import EncodedUnit
from adaptivetokstream.media import write_json
from adaptivetokstream.protocol import (
    ACK,
    EOS,
    RECOVER,
    data_frames,
    read_ack,
    write_hello,
    write_unit,
)
from adaptivetokstream.socket_runtime import Channel, _wait_ready
from adaptivetokstream.transport import frame_message


class Probe:
    def __init__(self, channel: Channel, stream: int):
        self.channel = channel
        self.stream = stream
        self.forward = self.reverse = 0
        self.acks: dict[int, int] = {}
        self.references: set[int] = set()
        self.recoveries = 0
        self.ended = False

    def send(self, wire: bytes) -> None:
        self.channel.send(wire)
        self.forward += len(wire)

    def unit(self, unit: EncodedUnit, stage: int) -> None:
        self.send(write_unit(unit.descriptor))
        self.delta(unit, 0, stage)

    def delta(self, unit: EncodedUnit, start: int, stage: int) -> None:
        d = unit.descriptor
        for wire in data_frames(self.stream, d.unit_id, d.end_offset(start), unit.delta(start, stage)):
            self.send(wire)

    def poll(self) -> None:
        for kind, data, size in self.channel.read(0.05):
            self.reverse += size
            if kind == ACK:
                for ack in read_ack(data):
                    self.acks[ack.unit_id] = ack.decoded_stage
                    if ack.reference_committed:
                        self.references.add(ack.unit_id)
            elif kind == RECOVER:
                self.recoveries += 1
            elif kind == EOS:
                self.ended = True
        if self.channel.closed and not self.ended:
            raise ConnectionError("receiver closed before EOS")

    def wait(self, ready, at_most=15.0):
        from time import monotonic

        until = monotonic() + at_most
        while not ready():
            if monotonic() >= until:
                raise TimeoutError("expected decoder, recovery, or EOS feedback did not arrive")
            self.poll()


def replay(asset: VideoAsset, io: Probe) -> None:
    units = iter(asset)
    intra, enhanced, missing, dependent, refresh = (next(units) for _ in range(5))
    if not refresh.descriptor.is_intra or missing.descriptor.reference_stage < 2:
        raise ValueError("probe requires Ordered LD, GOP four, and at least five source frames")
    io.send(write_hello(replace(asset.hello, mode="live", delay_ms=2200)))
    io.unit(intra, 1)
    io.wait(lambda: intra.descriptor.unit_id in io.references)
    io.unit(enhanced, 1)
    d = enhanced.descriptor
    io.wait(lambda: io.acks.get(d.unit_id) == 1)
    io.delta(enhanced, 1, d.reference_stage)
    io.wait(lambda: d.unit_id in io.references)
    io.delta(enhanced, d.reference_stage, d.full_stage)
    io.wait(lambda: io.acks.get(d.unit_id) == d.full_stage)
    io.unit(missing, 1)
    io.unit(dependent, dependent.descriptor.full_stage)
    io.wait(lambda: io.recoveries > 0)
    io.unit(refresh, 1)
    io.wait(lambda: refresh.descriptor.unit_id in io.references)
    io.delta(enhanced, d.reference_stage, d.full_stage)
    for unit in units:
        io.unit(unit, unit.descriptor.full_stage)
        io.wait(lambda u=unit: u.descriptor.unit_id in io.references)
    io.send(frame_message(EOS, b""))
    io.wait(lambda: io.ended)


def run(args) -> dict:
    asset = VideoAsset.load(args.asset)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    ready = out / "receiver.ready.json"
    ready.unlink(missing_ok=True)
    command = [
        sys.executable, "-m", "adaptivetokstream", "run-receiver", "--backend",
        "pht_ld", "--checkpoint", str(args.checkpoint), "--port", "0", "--ready-file",
        str(ready), "--output", str(out / "receiver"), "--timeout", "35",
    ]
    with (out / "receiver.log").open("w") as log:
        receiver = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            with socket.create_connection(("127.0.0.1", _wait_ready(ready, receiver, 30))) as connection:
                io = Probe(Channel(connection, 35), asset.hello.stream_id)
                replay(asset, io)
            if receiver.wait(timeout=10):
                raise RuntimeError("independent receiver failed")
        finally:
            if receiver.poll() is None:
                receiver.terminate()
                receiver.wait(timeout=5)
    result = json.loads((out / "receiver/receiver.json").read_bytes())
    assertions(result, io)
    return {"forward_application_bytes": io.forward, "reverse_application_bytes": io.reverse,
            "recovery_messages": io.recoveries, "receiver": result,
            "confirmed_reference_ids": sorted(io.references),
            "sender_plan": "base, exact reference, enhancement, missing reference, independent refresh, late enhancement"}


def assertions(report, io):
    events = report["events"]
    decoded = [(row["unit"], row["stage"]) for row in events if row["kind"] == "DECODE_DONE"]
    committed = [row["unit"] for row in events if row["kind"] == "REFERENCE_COMMITTED"]
    if (io.forward, io.reverse) != (report["forward_application_bytes"], report["reverse_application_bytes"]):
        raise RuntimeError("socket recovery application ledgers disagree")
    if [stage for unit, stage in decoded if unit == 1] != [1, 5, 8]:
        raise RuntimeError("expected real incremental Ordered decoding at stages 1, 5, and 8")
    if 2 in committed or any(unit == 3 for unit, _ in decoded) or 4 not in committed:
        raise RuntimeError("missing reference was not rejected or independent refresh failed")
    if not report["late_enhancement_bytes"]:
        raise RuntimeError("old-session bytes were not recognized as late")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--asset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    write_json(args.output / "recovery.json", run(args))


if __name__ == "__main__":
    main()
