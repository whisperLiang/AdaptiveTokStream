"""Copy the measurement runtime and verify recorded source fingerprints."""

import hashlib
import shutil
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .config import PROTECTED
from .records import digest, hashes, read, require, write

PACKAGE = Path("benchmarks/motivation")
LAUNCHER = Path("scripts/run_motivation_bandwidth.sh")
IMPORTS = "from pkgutil import extend_path\n__path__ = extend_path(__path__, __name__)\n"


def prepare(root):
    """Copy the complete bandwidth code tree once and reject changes on resume."""
    if (
        root.name in PROTECTED
        or root.is_symlink()
        or root.resolve().parent != Path("artifacts/sumi_motivation").resolve()
    ):
        raise ValueError("need a separate measurement directory")
    root.mkdir(exist_ok=True)
    runtime = root / "runtime"
    paths = [p for p in PACKAGE.rglob("*.py") if not p.is_relative_to(PACKAGE / "codecs")]
    inputs = hashes([*paths, LAUNCHER])
    manifest = root / "runtime.json"
    if not manifest.exists():
        folder = runtime / "benchmarks"
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "__init__.py").write_text(IMPORTS)
        for path in paths:
            dest = runtime / path
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(path, dest)
        write(manifest, {"format": 4, "inputs": inputs, "runtime": hashes(runtime.rglob("*.py"))})
    plan = read(manifest)
    if plan["inputs"] != inputs or plan["runtime"] != hashes(runtime.rglob("*.py")):
        raise ValueError("runtime changed, use a fresh run ID")
    print("Verified isolated 8 Mbps runtime", root, flush=True)


def source():
    """Bind collection to the isolated modules and native dependencies."""
    from .transport.workers import inputs

    runtime = Path(__file__).resolve().parents[2]
    require(runtime.name == "runtime", "expected the isolated measurement runtime")
    return inputs() | hashes([*runtime.rglob("*.py"), runtime.parent / "runtime.json", LAUNCHER])


def verify_sources(root, runtime, *sources, codec=None):
    """Check live dependencies and account for the two published source layouts."""
    groups = (runtime["inputs"], *sources) if codec is None else sources
    historical_rtc = codec is None and root.name == "step4" and "format" not in runtime
    historical_codec = (
        root.name == "step1"
        and codec is not None
        and any("benchmarks/motivation/codec.py" in group for group in groups)
    )
    archived = set()
    if historical_rtc or historical_codec:
        checksums = {}
        for line in (root / "SHA256SUMS").read_text().splitlines():
            value, name = line.split("  ", 1)
            checksums[name] = value
        snapshot = root / "measurement-code.zip"
        require(digest(snapshot) == checksums[snapshot.name], "source archive changed")
        if historical_rtc:
            require(digest(root / "runtime.json") == checksums["runtime.json"], "runtime manifest")
        with ZipFile(snapshot) as bundle:
            for mapping in groups:
                for file, expected in mapping.items():
                    path = Path(file)
                    # Step 4 stored absolute paths for the four original profile files.
                    if path.is_absolute() and path.parent.name == "motivation_bandwidth":
                        member = Path(*path.parts[-3:])
                    else:
                        member = path
                    key = member.as_posix()
                    if (
                        historical_codec
                        and codec == "SHVC"
                        and key == "benchmarks/motivation/codec.py"
                    ):
                        # The first SHVC run preceded the Kvazaar warmup change.
                        driver = "preflight/SHVC/codec.py"
                        actual = digest(root / driver)
                        require(actual == checksums[driver], "SHVC preflight source changed")
                    elif key.startswith(("scripts/", "benchmarks/motivation")):
                        actual = hashlib.sha256(bundle.read(key)).hexdigest()
                        archived.add(member.resolve())
                    else:
                        actual = digest(file)
                    require(actual == expected, f"measurement source mismatch: {file}")
    else:
        for mapping in groups:
            for file, expected in mapping.items():
                require(digest(file) == expected, f"measurement source mismatch: {file}")
    if codec is None:
        for file, expected in runtime["runtime"].items():
            require(digest(file) == expected, f"runtime mismatch: {file}")
    return archived


def frozen(path, root):
    """Validate the protocol or codec plan before processing any recorded sessions."""
    data = read(path)
    require(digest(path) == path.with_suffix(".sha256").read_text().strip(), "manifest mismatch")
    require(data["inputs"] == digest(root / "inputs.json"), "input manifest")
    codec = path.parent.name if path.parent.parent == root / "codec" else None
    runtime = read(root / "runtime.json") if codec is None else {}
    verify_sources(root, runtime, data["source"], codec=codec)
    return data


def archive(root):
    instructions = root / "reproduction.md"
    if not instructions.exists():
        instructions.write_text(
            "# Figure 2 bandwidth sweep\n\n"
            f"Run `scripts/run_motivation_bandwidth.sh {root.name} verify` from the project root "
            "to check this run. Use a new run ID with the `all` stage for fresh measurements.\n\n"
            "[Source snapshot](measurement-code.zip) · [Measurement plan](rtc/manifest.json)\n"
        )
    paths = [
        LAUNCHER,
        *Path("tests").glob("test_motivation*.py"),
        *PACKAGE.rglob("*.py"),
        PACKAGE / "codecs/build.sh",
        PACKAGE / "README.md",
        Path("benchmarks/baselines/grace_webrtc.py"),
        Path("benchmarks/baselines/realtime_traditional.py"),
        Path("tests/test_grace_webrtc.py"),
        Path("tests/test_mae_official_logic.py"),
        *sorted((root / "preflight").glob("*.py")),
        *sorted((root / "preflight").glob("*.sh")),
    ]
    with ZipFile(root / "measurement-code.zip", "w", compression=ZIP_DEFLATED) as bundle:
        for p in sorted(paths):
            bundle.write(p)


def checksums(root):
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (root / "SHA256SUMS").write_text(
        "".join(f"{digest(p)}  {p.relative_to(root)}\n" for p in files)
    )
    print("Wrote checksums for", len(files), "files")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
