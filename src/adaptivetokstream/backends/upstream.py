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
PHT_TOK = "f9cc80823b3c0c9da8a69a07257e797f4158d618"
SF_ADAPTOK = "843faf8b7378488fda62232b4b377d6bf59bf357"
SF_ADAPTOK_SHA256 = "d9db44d363ded159958c3fa6bf871a790585aa0d509a7c1a1853daea55aab856"
SF_ADAPTOK_LEGACY_V52_SHA256 = "2cebc2f5afbb6a54eb995589a87cc08824ffe760ccf2b7612acb3ce08e0978ce"
SF_CONFIG_SHA256 = "4eb738b8a9abbd61565826b8b997ea1ea4d5d46f377e98016d0ceb1811469ac9"
ADAPTOK = "a72076cf6474f930a181aa78971de70d65289b49"
DCVC = "cbdae87a5445114cdc7f48816da63ea80bdeac40"
SWIFT = "622d125e0af04a45622312361a91ee79849d47c6"
ADAPTOK_REVISION = "c514b22615a140c06f4c9792e93cbef9e5c79f32"
_CHECKOUT_NAMES = {"pht_tok": "pht-tok", "sf_adaptok": "sf"}
_ROOT_PINS = {"pht_tok": PHT_TOK, "sf_adaptok": SF_ADAPTOK}
_SUBMODULE_PINS: dict[str, tuple[str, str] | None] = {
    "adaptok": ("AdapTok", ADAPTOK),
    "pht_tok": ("DCVC", DCVC),
    "native": ("DCVC", DCVC),
    "sf_adaptok": None,
}
_active: tuple[Path, str] | None = None


def checkout(family: str) -> Path:
    name = _CHECKOUT_NAMES.get(family, "main")
    env = f"ATS_CP_{name.replace('-', '_').upper()}"
    return Path(os.environ.get(env, ROOT / f"third_party/CP-AdapTok-{name}")).resolve()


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
    check_checkout(root, _ROOT_PINS.get(family, MAIN))
    sub = _SUBMODULE_PINS.get(family)
    if sub is not None:
        check_checkout(root / "third_party" / sub[0], sub[1])
    _check_loaded_namespaces(root)
    if not sys.path or sys.path[0] != str(root):
        sys.path.insert(0, str(root))
    _active = root, family
    return root


def _check_loaded_namespaces(root: Path) -> None:
    for name in ("common.paths", "pht_tok.codec", "pht_tok.config", "pht_tok.native.adapter",
                 "models.adaptok", "sf_adaptok", "sf_adaptok.model"):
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
    if family == "pht_tok":
        names.append("pht_entropy_native")
    expected = os.environ.get("ATS_EXTENSION_DIR")
    if not expected:
        raise ValueError("set ATS_EXTENSION_DIR to the isolated native extension directory")
    directory = Path(expected).resolve()
    origins = {}
    for name in names:
        module = _check_origin(importlib.import_module(name), directory)
        origins[name] = str(Path(str(module.__file__)).resolve())
    if family == "pht_tok":
        cuda = importlib.import_module("inference_extensions_cuda")
        entropy = importlib.import_module("pht_entropy_native")
        required_cuda = ("pht_render", "pht_prepare_prior", "pht_extract_context", "pht_prior_only")
        if not all(
            all(hasattr(getattr(cuda, proxy), attr) for attr in required_cuda)
            for proxy in ("DMCLDProxy", "DMCHTSProxy")
        ) or not hasattr(cuda.DMCHTSProxy, "pht_render_incremental"):
            raise RuntimeError("PHT-Tok requires the updated dual Prefix-Mod CUDA extension")
        if not all(
            hasattr(entropy.SignedBank, attr)
            for attr in ("encode_compacted", "decode_z_into", "decode_compacted_batch")
        ) or not hasattr(entropy.PartitionPlan, "flat_order"):
            raise RuntimeError("PHT-Tok requires the updated pht_entropy_native extension")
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
