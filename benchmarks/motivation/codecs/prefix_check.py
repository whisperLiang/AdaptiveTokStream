"""Decode each distinct Swift byte prefix in isolation with no access to source frames."""

import argparse
import fcntl
import hashlib
from pathlib import Path

import torch

from ..records import digest, read, require, write
from ..runtime import frozen


def verify_prefixes(root):
    folder = root / "codec/Swift"
    manifest = folder / "manifest.json"
    cfg = frozen(manifest, root)
    plan = digest(manifest)
    jobs = {}
    checksums = {}
    for k, v, r in cfg["order"]:
        base = folder / "runs" / f"{k}-{v}-{r}"
        record = read(base / "result.json")
        require(record["manifest"] == plan and record["k"] == k, "unbound Swift prefix")
        stream = base / record["attempt"] / "stream.bin"
        for level in record["levels"]:
            key = level["bits_sha256"]
            expected = (level["k"], record["frames"], level["recon_sha256"])
            require(checksums.setdefault(key, expected) == expected, "divergent reconstruction")
            jobs.setdefault(key, (stream, level["bytes"]))
    require(jobs, "no Swift prefixes")
    output = root / "swift-prefix-check.json"
    with open("/tmp/cp-adaptok-h100.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.exists():
            saved = read(output)
            require(
                saved["plan"] == plan
                and saved["verified"] == {k: list(v) for k, v in checksums.items()},
                "modified Swift verification",
            )
            return len(jobs)
        for weight, h in read(root / "inputs.json")["weights"].items():
            if "swift_restored" in weight:
                require(digest(weight) == h, "changed Swift model")
        from .swift import Swift

        decoder = Swift()
        verified = {}
        with torch.inference_mode():
            for key, (stream, size) in sorted(jobs.items()):
                k, n, expected = checksums[key]
                with stream.open("rb") as fp:
                    encoded = fp.read(size)
                require(hashlib.sha256(encoded).hexdigest() == key, "prefix hash")
                layers = decoder.decode(encoded)
                require(
                    len(layers) == k and sorted(layers[-1]) == list(range(n)), "prefix decoding"
                )
                h = hashlib.sha256()
                for i in range(n):
                    h.update(layers[-1][i])
                require(h.hexdigest() == expected, "truncated stream decoded differently")
                verified[key] = [k, n, h.hexdigest()]
                print(
                    f"Independent decode of prefix {len(verified)}/{len(jobs)} at K={k}", flush=True
                )
                del layers
        write(output, dict(plan=plan, verified=verified))
    return len(jobs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    verify_prefixes(parser.parse_args().root)
