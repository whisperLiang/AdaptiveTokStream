"""Static AST, purity, path hygiene, and link checks for production/research boundaries."""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = ROOT / "src/adaptivetokstream"
FORBIDDEN_RESEARCH_PREFIXES = ("baselines.", "common.", "experiments.")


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


def test_no_local_drec_implementation_remains() -> None:
    assert not (SRC_ROOT / "drec").exists(), "DREC must live in upstream CP-AdapTok pht_tok"
    assert not (ROOT / "configs/drec_spec_v1.json").exists(), "drec_spec_v1.json belongs to upstream pht_tok"
    assert not list(SRC_ROOT.rglob("*.cu")) and not list(SRC_ROOT.rglob("*.cuh"))


def test_pht_tok_only_imports_production_wheel_modules() -> None:
    path = SRC_ROOT / "backends/pht_tok.py"
    text = path.read_text(encoding="utf-8")
    imports = _upstream_import_args(path)
    assert imports, "expected upstream_import calls in pht_tok.py"
    for module in imports:
        assert not module.startswith(FORBIDDEN_RESEARCH_PREFIXES), (
            f"pht_tok.py must not import research/baseline module {module!r}"
        )
        assert module.startswith(("pht_tok.", "third_party.DCVC.src.")), (
            f"pht_tok.py import {module!r} is outside the upstream production wheel"
        )
    assert "checkpoint_manifest.json" not in text
    assert "results/pht_tok" not in text


def test_native_dcvc_has_no_pht_tok_research_manifest_dependency() -> None:
    path = SRC_ROOT / "backends/native_dcvc.py"
    text = path.read_text(encoding="utf-8")
    assert "checkpoint_manifest.json" not in text
    assert "results/pht_tok" not in text
    imports = _upstream_import_args(path)
    assert "pht_tok.drec.spec" in imports
    assert "pht_tok.native.adapter" in imports
    assert "pht_tok.native.wire" in imports
    assert "pht_tok.native.units" in imports
    assert "pht_tok.config" in imports


def test_sf_adaptok_only_imports_standalone_production_package() -> None:
    path = SRC_ROOT / "backends/sf_adaptok.py"
    text = path.read_text(encoding="utf-8")
    imports = _upstream_import_args(path)
    assert imports, "expected upstream_import calls in sf_adaptok.py"
    for module in imports:
        assert module == "sf_adaptok" or module.startswith("sf_adaptok."), (
            f"sf_adaptok.py must only import standalone sf_adaptok package, got {module!r}"
        )
    assert "results/sf_adaptok" not in text
    assert "asset_manifest.json" not in text


def test_media_does_not_import_pht_tok_checkout() -> None:
    path = SRC_ROOT / "media.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and "upstream" in node.module:
            imported = {alias.name for alias in node.names}
            assert "checkout" not in imported, "media.py must not hard-depend on upstream.checkout"


def test_production_modules_do_not_import_experiments_or_sequence_manifest() -> None:
    for path in sorted(SRC_ROOT.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        assert "sequence_manifest.json" not in text, f"{path.name} must not read research sequence_manifest.json"
        for module in _upstream_import_args(path):
            assert not module.startswith("experiments."), f"{path.name} must not import {module!r}"


def test_no_hardcoded_user_home_paths() -> None:
    for folder in ("src", "scripts", "benchmarks", "configs", "docs"):
        base = ROOT / folder
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_dir() or "__pycache__" in path.parts or path.suffix in (".pyc", ".so"):
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            assert "/home/" not in text, f"hardcoded user path found in {path.relative_to(ROOT)}"


def test_no_broken_markdown_links() -> None:
    md_files = [ROOT / "README.md", *(ROOT / "docs").glob("*.md"), *(ROOT / "results").rglob("*.md")]
    for md in sorted(md_files):
        if not md.is_file():
            continue
        txt = md.read_text(encoding="utf-8")
        for match in re.finditer(r"\[[^\]]+\]\(([^)#]+)", txt):
            target = match.group(1)
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (md.parent / target).resolve()
            assert resolved.exists(), f"{md.relative_to(ROOT)}: broken link -> {target}"
