"""Execute the pinned native encode-then-decode flow within one process."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from adaptivetokstream.backends.predictive import CudaLane
from adaptivetokstream.backends.registry import BackendConfig, build_backend

name, weights, folder, output = sys.argv[1:]
torch.set_num_threads(4)
b = build_backend(BackendConfig(name, checkpoint=Path(weights)))
delay = b.capabilities.frames_per_unit
rgb = torch.from_numpy(np.load(Path(folder) / "frames.npy", mmap_mode="c")[:19]).cuda().float() / 255
peer = b.networks()
lane = CudaLane(torch, b.device)
roles = []
start = 0
while start < len(rgb):
    intra = start in (0, 1 + 2 * delay)
    limit = 1 if intra else delay
    valid = min(limit, len(rgb) - start)
    roles.append(b.unit_type(start, valid, limit, intra, False))
    start += valid
control = Path(output)
control.mkdir(exist_ok=True)
timings = []
with lane.activate():
    for n, plan in enumerate(roles):
        if plan.intra:
            writer = b.nal_type()
        qp = (16, 32, 48, 63)[n % 4]
        import time
        began = time.perf_counter()
        raw = writer.encode(peer.encode(rgb, plan, qp))
        lane.stream.synchronize()
        timings.append({"encode_ms": (time.perf_counter() - began) * 1000})
        (control / f"{plan.start}.bin").write_bytes(raw)
    for n, plan in enumerate(roles):
        if plan.intra:
            reader = b.nal_type()
        began = time.perf_counter()
        packet = reader.decode((control / f"{plan.start}.bin").read_bytes(), plan.start)
        decoded = b.native.restore_native_rgb(peer.decode(packet), plan, 1080, 1920)
        lane.stream.synchronize()
        timings[n]["decode_ms"] = (time.perf_counter() - began) * 1000
        np.save(control / f"{plan.start}.npy", decoded.cpu().numpy())
(control / "timings.json").write_text(json.dumps(timings))
