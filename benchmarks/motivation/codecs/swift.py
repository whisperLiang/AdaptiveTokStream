"""Swift restoration with a self-contained prefix stream including the motion fields.

A channel packet is a length followed by a four-pass binary range stream. Order is
quality, then dependency order. The base additionally carries two compressed flow
grids per P picture. Only the reconstructed base is ever used for prediction.
"""

import hashlib
import os
import struct
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch

from benchmarks.baselines import swift_official as model

from ..records import write

SIZE = struct.Struct(">I")
H, W = 1088, 1920


def schedule(n):
    # Same three-level subdivision and terminal anchor as swift_official.
    done = set()
    for start in range(0, n - 1, 30):
        end = min(n - 1, start + 30)
        for i in [start, end]:
            if i not in done:
                done.add(i)
                yield i, -1, ()

        def split(left, right):
            if right - left >= 12:
                m = (left + right) // 2
                done.add(m)
                yield m, 0, (left, right)
                yield from split(left, m)
                yield from split(m, right)

        yield from split(start, end)
        for h in (1, 2):
            anchors = sorted(a for a in done if start <= a <= end)
            for left, right in zip(anchors, anchors[1:]):
                for i in (
                    [(left + right) // 2]
                    if h == 1 and right - left >= 3
                    else range(left + 1, right)
                    if h == 2
                    else []
                ):
                    done.add(i)
                    yield i, h, (left, right)


def timed_gpu(fn, sync=torch.cuda.synchronize):
    sync()
    t0 = time.monotonic_ns()
    result = fn()
    sync()
    return t0, time.monotonic_ns(), result


def packet(buf):
    return SIZE.pack(len(buf)) + buf


def pad(x):
    return cv2.copyMakeBorder(x, 0, H - 1080, 0, 0, cv2.BORDER_REPLICATE)


def tensor(x):
    return (
        torch.from_numpy(x).to("cuda").permute(2, 0, 1).contiguous().unsqueeze(0).float() / 255.0
        - 0.5
    )


def rgb(t):
    return (
        ((t.float().clamp(-0.5, 0.5) + 0.5) * 255)
        .round()
        .byte()[0, :, :1080]
        .permute(1, 2, 0)
        .contiguous()
        .cpu()
        .numpy()
    )


class Swift:
    def __init__(self):
        self.dev = torch.device("cuda:0")
        os.sched_setaffinity(0, range(32, 40))
        torch.set_num_threads(1)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        cv2.setNumThreads(8)
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self.grid = np.stack(np.meshgrid(np.arange(W), np.arange(H)), axis=-1).astype(np.float32)
        self.coder = model.BinaryCABACCoder()
        if self.coder._lib is None:
            raise RuntimeError("C range coder unavailable")
        root = Path("artifacts/weights/swift_restored")
        self.models = {
            -1: model._load_restored_icodec(root / "icodec/swift_icodec_step30000.pt", self.dev)
        }
        for i in range(3):
            self.models[i] = model._load_restored_vcii(
                root / f"hier_{i}/swift_cabac_h{i}_step25000.pt", self.dev
            )

    def motion(self, src, ref):
        # Dense flow is computed on padded input. Signal a 1/4 pixel vector per 8x8 block.
        def gray(x):
            return cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)

        field = self.flow.calc(gray(src), gray(ref), None)
        grid = cv2.resize(field, (W // 8, H // 8), interpolation=cv2.INTER_AREA)
        q = np.rint(grid * 4).astype("<i2")
        return zlib.compress(q.tobytes(), 1), q

    def warp(self, ref, q):
        field = cv2.resize(q.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) * 0.25
        return tensor(
            cv2.remap(
                ref, self.grid + field, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
        )

    def frame(self, h, warps, k, target=None, streams=None):
        enc, binarize, dec, *tail = self.models[h]
        ctx = tail[0] if h < 0 else tail[1]

        def amp():
            return torch.autocast("cuda", dtype=torch.bfloat16)

        with amp():
            context = [tail[0](x) for x in warps]
        *eh, d1, d2, d3, d4 = model._init_vcii_hidden(1, H, W, self.dev)
        dh = (d1, d2, d3, d4)
        running = torch.zeros(1, ctx.channels, H // 16, W // 16, device=self.dev)
        recon = 0.0
        offset = 2 if h < 0 else 0
        for it in range(k + offset):
            prior = running / max(1, it)
            level = max(0, it - offset)
            if target is not None:
                with amp():
                    x = target - recon
                    y, *eh = enc(torch.cat([x, *warps], 1) if warps else x, *eh, *context)
                    bits = (binarize(y) > 0).float()
                data = ctx.encode_layer(bits, prior, it, coder=self.coder)
                streams[level].extend(packet(data))
            else:
                bits = ctx.decode_layer(
                    next(streams[level]),
                    prior,
                    it,
                    H // 16,
                    W // 16,
                    coder=self.coder,
                    device=self.dev,
                )
            with amp():
                out, *dh = dec(bits * 2 - 1, *dh, *context)
            running += bits
            recon = recon + out
            if it >= offset:
                yield level, recon

    def encode(self, frames, k):
        streams = [bytearray() for _ in range(k)]
        streams[0].extend(b"SW01" + SIZE.pack(len(frames)))
        refs = {}
        for i, h, pair in schedule(len(frames)):
            src = pad(frames[i])
            warps = []
            for ref in pair:
                mv, q = self.motion(src, refs[ref])
                streams[0].extend(packet(mv))
                warps.append(self.warp(refs[ref], q))
            for level, recon in self.frame(h, warps, k, tensor(src), streams):
                if level == 0:
                    refs[i] = pad(rgb(recon))
        return [packet(s) for s in streams], refs

    def decode(self, bits):
        def packets(stream):
            pos = 0
            while pos < len(stream):
                length = SIZE.unpack_from(stream, pos)[0]
                pos += 4
                if length <= 0 or pos + length > len(stream):
                    raise ValueError("truncated Swift record")
                yield stream[pos : pos + length]
                pos += length

        layers = list(packets(bits))
        if layers[0][:4] != b"SW01":
            raise ValueError("bad header")
        n = SIZE.unpack_from(layers[0], 4)[0]
        layers[0] = layers[0][8:]
        streams = [packets(b) for b in layers]
        images = [{} for _ in layers]
        for i, h, pair in schedule(n):
            warps = []
            for ref in pair:
                q = np.frombuffer(zlib.decompress(next(streams[0])), "<i2").reshape(
                    H // 8, W // 8, 2
                )
                warps.append(self.warp(pad(images[0][ref]), q))
            for level, recon in self.frame(h, warps, len(layers), streams=streams):
                images[level][i] = rgb(recon)
        if any(next(s, None) is not None for s in streams):
            raise ValueError("unconsumed payload")
        return images

    @torch.inference_mode()
    def measure(self, frames, k, folder):
        t0, t1, (streams, refs) = timed_gpu(lambda: self.encode(frames, k))
        write(
            folder / "timing.json",
            dict(
                t0_ns=t0,
                t1_ns=t1,
                order=list(schedule(len(frames))),
                k=k,
                icodec_iterations=k + 2,
                p_iterations=k,
                stream_sizes=list(map(len, streams)),
                gpu_peak_bytes=torch.cuda.max_memory_allocated(),
            ),
        )
        bits = b"".join(streams)
        images = self.decode(bits)
        levels = []
        for level, decoded in enumerate(images):
            digest = hashlib.sha256()
            mse = 0.0
            for i, src in enumerate(frames):
                img = decoded[i]
                if level == 0 and not np.array_equal(refs[i][:1080], img):
                    raise ValueError(f"base drift at {i}")
                digest.update(img)
                mse += np.square(src.astype(np.float32) - img).mean(dtype=np.float64)
            length = sum(map(len, streams[: level + 1]))
            levels.append(
                dict(
                    k=level + 1,
                    bytes=length,
                    recon_sha256=digest.hexdigest(),
                    bits_sha256=hashlib.sha256(bits[:length]).hexdigest(),
                    mbps=length * 8 * 30 / len(frames) / 1e6,
                    psnr_db=float(10 * np.log10(255**2 * len(frames) / mse)),
                )
            )
        return (t1 - t0) * 1e-9, bits, levels
