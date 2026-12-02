"""Pin the source and allow one codec runtime per interpreter."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[3]
MAIN = "a1c1997c2117321d26ffbedcbe2d433d560904df"
ORDERED = "53a7a207705c54a4e087d1704cc12b58cb610b6f"
ADAPTOK = "a72076cf6474f930a181aa78971de70d65289b49"
DCVC = "cbdae87a5445114cdc7f48816da63ea80bdeac40"
SWIFT = "622d125e0af04a45622312361a91ee79849d47c6"
ADAPTOK_REVISION = "c514b22615a140c06f4c9792e93cbef9e5c79f32"
_active: tuple[Path, str] | None = None


def checkout(family: str) -> Path:
    name = "ordered" if family == "ordered" else "main"
    return Path(os.environ.get(f"ATS_CP_{name.upper()}", ROOT / f"third_party/CP-AdapTok-{name}")).resolve()


def git(path: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def check_checkout(path: Path, commit: str) -> None:
    if not path.is_dir():
        raise FileNotFoundError(f"{path} is absent. Initialize the pinned Git submodules.")
    if git(path, "rev-parse", "HEAD") != commit or git(
        path, "status", "--porcelain", "--untracked-files=no"
    ):
        raise ValueError(f"{path} must be the clean checkout at {commit}")


def activate(family: str) -> Path:
    global _active
    root = checkout(family)
    if _active == (root, family):
        return root
    if _active is not None:
        raise RuntimeError("run each upstream codec runtime in a separate Python process")
    check_checkout(root, ORDERED if family == "ordered" else MAIN)
    name = "AdapTok" if family == "adaptok" else "DCVC"
    check_checkout(root / "third_party" / name, ADAPTOK if family == "adaptok" else DCVC)
    _check_loaded_namespaces(root)
    if not sys.path or sys.path[0] != str(root):
        sys.path.insert(0, str(root))
    _active = root, family
    return root


def _check_loaded_namespaces(root: Path) -> None:
    for name in ("common.paths", "pht_tok.codec", "pht_tok.config", "pht_tok.native.adapter", "models.adaptok"):
        if name in sys.modules:
            _check_origin(sys.modules[name], root)


def _check_origin(module: ModuleType, root: Path) -> ModuleType:
    origin = getattr(module, "__file__", "")
    if not origin or not Path(origin).resolve().is_relative_to(root):
        raise RuntimeError(f"{module.__name__} did not load from {root}")
    return module


def upstream_import(module_name: str) -> ModuleType:
    if _active is None:
        raise RuntimeError("select a pinned upstream runtime before importing the codec")
    return _check_origin(importlib.import_module(module_name), _active[0])


def native_extensions(family: str) -> dict[str, str]:
    importlib.import_module("torch")
    names = ["inference_extensions_cuda", "MLCodec_extensions_cpp"]
    if family == "ordered":
        names.append("pht_entropy_native")
    expected = os.environ.get("ATS_EXTENSION_DIR")
    if not expected:
        raise ValueError("set ATS_EXTENSION_DIR to the isolated native extension directory")
    directory = Path(expected).resolve()
    origins = {}
    for name in names:
        module = _check_origin(importlib.import_module(name), directory)
        origins[name] = str(Path(str(module.__file__)).resolve())
    if family == "ordered":
        cuda = importlib.import_module("inference_extensions_cuda")
        if not all(hasattr(getattr(cuda, proxy), "pht_render") for proxy in ("DMCLDProxy", "DMCHTSProxy")):
            raise RuntimeError("Ordered requires the dual Prefix-Mod CUDA extension")
    return origins


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def sha256(path: Path) -> str:
    st = path.stat()
    return _hash_file(path, st.st_size, st.st_mtime_ns, st.st_ino)


@lru_cache(maxsize=128)
def _hash_file(path: Path, size: int, mtime_ns: int, inode: int) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_hash(path: Path, expected: str) -> str:
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"SHA256 differs from the frozen weight manifest: {path}")
    return actual
