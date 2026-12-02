"""Static AST checks enforcing production/research dependency boundaries for Ordered."""

from __future__ import annotations

import ast
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2] / "src/adaptivetokstream"
FORBIDDEN_ORDERED_PREFIXES = ("baselines.", "common.", "experiments.")


def _upstream_import_args(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[str] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "upstream_import"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            found.append(node.args[0].value)
    return found


def test_pht_tok_only_imports_production_wheel_modules() -> None:
    path = SRC_ROOT / "backends/pht_tok.py"
    text = path.read_text(encoding="utf-8")
    imports = _upstream_import_args(path)
    assert imports, "expected upstream_import calls in pht_tok.py"
    for module in imports:
        assert not module.startswith(FORBIDDEN_ORDERED_PREFIXES), (
            f"pht_tok.py must not import research/baseline module {module!r}"
        )
        assert module.startswith(("pht_tok.", "third_party.DCVC.src.")), (
            f"pht_tok.py import {module!r} is outside the upstream production wheel"
        )
    assert "checkpoint_manifest.json" not in text
    assert "results/pht_tok" not in text


def test_native_dcvc_has_no_ordered_research_manifest_dependency() -> None:
    path = SRC_ROOT / "backends/native_dcvc.py"
    text = path.read_text(encoding="utf-8")
    assert "checkpoint_manifest.json" not in text
    assert "results/pht_tok" not in text
    imports = _upstream_import_args(path)
    assert "pht_tok.native.adapter" in imports
    assert "pht_tok.native.wire" in imports
    assert "pht_tok.native.units" in imports
    assert "pht_tok.config" in imports


def test_media_does_not_import_ordered_checkout() -> None:
    path = SRC_ROOT / "media.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and "upstream" in node.module:
            imported = {alias.name for alias in node.names}
            assert "checkout" not in imported, "media.py must not hard-depend on upstream.checkout"


def test_production_modules_do_not_import_experiments_or_sequence_manifest() -> None:
    for path in sorted(SRC_ROOT.rglob("*.py")):
        if path.name == "experiments.py":
            continue
        text = path.read_text(encoding="utf-8")
        assert "sequence_manifest.json" not in text, f"{path.name} must not read research sequence_manifest.json"
        for module in _upstream_import_args(path):
            assert not module.startswith("experiments."), f"{path.name} must not import {module!r}"
