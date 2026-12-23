"""Measure an SHM or Scalable Kvazaar encoder inside its process with RAM file descriptors."""

import ctypes
import os
import re
import subprocess
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256

import numpy as np

from ..config import BUILD

SHM = BUILD / "shm"
ENC = SHM / "bin/TAppEncoderStatic"
DEC = SHM / "bin/TAppDecoderStatic"
BASE = SHM / "cfg/encoder_lowdelay_P_scalable.cfg"
KVZ = BUILD / "kvazaar/src/kvazaar"
QPS = (42, 38, 34, 30, 26, 22)
Y = 1080 * 1920


def layer_cfg(k):
    if not 1 <= k <= len(QPS):
        raise ValueError(k)
    data = dict(
        NumLayers=k,
        NonHEVCBase=0,
        ScalabilityMask1=0,
        ScalabilityMask2=1,
        ScalabilityMask3=0,
        MaxTidRefPresentFlag=1,
        CrossLayerPictureTypeAlignFlag=1,
        CrossLayerIrapAlignFlag=1,
        SEIDecodedPictureHash=1,
        NumLayerSets=k,
        NumOutputLayerSets=k,
        DefaultTargetOutputLayerIdc=1,
        NumProfileTierLevel=3 if k > 1 else 1,
        Level0="5.1",
        Level1="5.1",
        Level2="5.1",
        GOPSize=1,
        Frame1="P 1 0 0 0 0.5 0 0 0 1 1 -1 0",
        ECU=1,
        ESD=1,
        CFM=1,
        FIS=0,
        AMP=0,
        RDOQ=0,
        RDOQTS=0,
        TransformSkip=0,
        SearchRange=16,
        FastSearch=3,
    )
    if k > 1:
        data["NumOutputLayersInOutputLayerSet"] = " ".join(["1"] * (k - 1))
    for i in range(k):
        for key, value in dict(
            QP=QPS[i],
            FrameRate=30,
            SourceWidth=1920,
            SourceHeight=1080,
            InputBitDepth=8,
            RepFormatIdx=0,
            IntraPeriod=-1,
            ConformanceMode=1,
            LayerPTLIndex=(2 if i else int(k > 1)),
            MaxTidIlRefPicsPlus1=7,
            RateControl=0,
            WaveFrontSynchro=0,
            MaxPartitionDepth=2,
            QuadtreeTUMaxDepthInter=1,
            QuadtreeTUMaxDepthIntra=1,
        ).items():
            data[f"{key}{i}"] = value
        if i:
            for key, value in dict(
                NumSamplePredRefLayers=1,
                SamplePredRefLayerIds=i - 1,
                NumMotionPredRefLayers=1,
                MotionPredRefLayerIds=i - 1,
                NumActiveRefLayers=1,
                PredLayerIds=0,
                NumLayerInIdList=i + 1,
                LayerSetLayerIdList=" ".join(map(str, range(i + 1))),
                ListOfOutputLayers=i,
                ListOfProfileTierLevelOls="1" + " 2" * i,
            ).items():
                data[f"{key}{i}"] = value
    return "".join(f"{key} : {val}\n" for key, val in data.items())


@contextmanager
def ram(payload=b""):
    with os.fdopen(ctypes.CDLL(None).memfd_create(b"sumi", 1), "w+b", buffering=0) as f:
        if f.write(payload) != len(payload):
            raise IOError("short memfd write")
        f.seek(0)
        yield f, f"/proc/self/fd/{f.fileno()}"


def process(cmd, files, path):
    path.with_suffix(".cmd").write_text(" ".join(map(str, cmd)) + "\n")
    with path.open("wb") as log:
        subprocess.run(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            pass_fds=[f.fileno() for f in files],
            check=True,
            timeout=14400,
        )
    return path.read_text(errors="replace")


def encode(name, k, n, yuv, folder, cores):
    with ram(yuv) as (src, inp), ram() as (dest, out):
        cmd = ["taskset", "-c", cores]
        if name == "SHVC":
            cfg = folder / "layers.cfg"
            cfg.write_text(layer_cfg(k))
            cmd += [
                ENC,
                "-c",
                BASE,
                "-c",
                cfg,
                f"--FramesToBeEncoded={n}",
                f"--BitstreamFile={out}",
            ]
            cmd += [f"--InputFile{i}={inp}" for i in range(k)]
        elif name == "Kvazaar" and k == 2:
            opts = ["--preset", "ultrafast", "--gop", "0", "--no-psnr"]
            cmd += [
                KVZ,
                "-i",
                inp,
                "--input-res",
                "1920x1080",
                "--input-fps",
                "30",
                "-n",
                str(n),
                *opts,
                "--threads",
                "16",
                "--qp",
                "42",
                "--layer",
                "--layer-res",
                "1920x1080",
                *opts,
                "--qp",
                "38",
                "-o",
                out,
            ]
        else:
            raise ValueError(name)
        log = process(cmd, [src, dest], folder / "encode.log")
        if name == "SHVC":
            start, end = map(int, re.search(r"ENC_NS (\d+) (\d+)", log).groups())
            elapsed = (end - start) * 1e-9
        else:
            elapsed = float(re.search(r"Encoding wall time: ([0-9.]+)", log).group(1))
        dest.seek(0)
        bits = dest.read()
    if elapsed <= 0 or not bits:
        raise ValueError("empty encoder output")
    return elapsed, bits


def nals(bits):
    matches = list(re.finditer(b"\0\0\0?\x01", bits))
    for m, stop in zip(matches, [x.start() for x in matches[1:]] + [len(bits)]):
        header = int.from_bytes(bits[m.end() : m.end() + 2], "big")
        yield (header >> 3) & 63, (header >> 9) & 63, bits[m.start() : stop]


def decode(bits, k, n, yuv, folder, cores):
    units = list(nals(bits))
    counts = Counter((i, t) for i, t, _ in units)
    if set(i for i, t in counts) != set(range(k)) or not counts[0, 32]:
        raise ValueError(f"layer IDs / VPS {counts}")
    levels = []
    for i in range(k):
        if (
            not counts[i, 33]
            or not counts[i, 34]
            or sum(c for (j, t), c in counts.items() if i == j and t < 32) < n
        ):
            raise ValueError(f"missing layer data {counts}")
        part = b"".join(payload for lid, _, payload in units if lid <= i)
        with ram(part) as (src, inp), ram() as (rec, out):
            log = process(
                ["taskset", "-c", cores, DEC, "-b", inp, f"-o{i}", out, "-olsidx", str(i)],
                [src, rec],
                folder / f"dec{i}.log",
            )
            rec.seek(0)
            raw = rec.read()
        lines = [line for line in log.splitlines() if re.search(rf"POC\s+\d+ LId:\s*{i} ", line)]
        if (
            len(raw) != n * Y * 3 // 2
            or len(lines) != n
            or not all("(OK)" in x for x in lines)
            or "(***ERROR***)" in log
        ):
            raise ValueError(f"bad reconstruction for {i}: {len(raw)} B, {len(lines)} frames")
        ilr = sum("1.00, 1.00" in x for x in lines)
        if i and not ilr:
            raise ValueError("no SNR inter-layer predictions")

        def luma(b):
            return np.frombuffer(b, np.uint8).reshape(n, -1)[:, :Y]

        mse = np.mean(
            [
                np.mean(np.square(a.astype(np.float32) - b), dtype=np.float64)
                for a, b in zip(luma(yuv), luma(raw))
            ]
        )
        levels.append(
            dict(
                k=i + 1,
                bytes=len(part),
                bits_sha256=sha256(part).hexdigest(),
                recon_sha256=sha256(raw).hexdigest(),
                ilr_frames=ilr,
                nal_counts={str(t): c for (j, t), c in counts.items() if j == i},
                mbps=len(part) * 8 * 30 / n / 1e6,
                psnr_db=float(10 * np.log10(255**2 / mse)),
            )
        )
    return levels
