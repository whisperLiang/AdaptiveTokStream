"""Build isolated portable CUDA/C++ extensions without modifying third_party submodules.

Builds three extension modules into `<output>/site`:
  1. `MLCodec_extensions_cpp` (with hardened bounded rANS decoding)
  2. `pht_entropy_native` (with bounded PHT rANS + OpenMP)
  3. `inference_extensions_cuda` (original FP16 proxies + PHT patches + DREC INT16 proxies)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORDERED = Path(os.environ.get("ATS_CP_ORDERED", ROOT / "third_party/CP-AdapTok-ordered")).resolve()
DCVC = ORDERED / "third_party/DCVC"
DREC_NATIVE = ROOT / "src/adaptivetokstream/drec/native"


def _verify_native_pins(ordered_root: Path, dcvc_dir: Path, cutlass_dir: Path) -> None:
    deps_file = ordered_root / "native/dependencies.json"
    if not deps_file.is_file():
        raise FileNotFoundError(f"missing upstream native pin file: {deps_file}")
    deps = json.loads(deps_file.read_text(encoding="utf-8"))
    for label, path, expected in (
        ("DCVC", dcvc_dir, deps["dcvc"]["commit"]),
        ("CUTLASS", cutlass_dir, deps["cutlass"]["commit"]),
    ):
        if (path / ".git").exists():
            actual = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
            dirty = subprocess.check_output(
                ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"], text=True
            ).strip()
            if actual != expected or dirty:
                raise RuntimeError(f"{label} at {path} must be clean at {expected} (got {actual})")
        else:
            print(f"[warn] {label} at {path} has no .git metadata; skipping commit check (expected {expected})", flush=True)


def _run(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def _harden_rans_cpp(rans_cpp: Path, rans_h: Path) -> None:
    """Add strict stream-end bounds check in RansDecoderLib so corrupt bitstreams fail loudly."""
    h_text = rans_h.read_text(encoding="utf-8")
    if "m_ptr_end" not in h_text:
        h_text = h_text.replace(
            "const uint8_t* m_ptr8{ nullptr };",
            "const uint8_t* m_ptr8{ nullptr };\n    const uint8_t* m_ptr_end{ nullptr };",
        )
        rans_h.write_text(h_text, encoding="utf-8")

    cpp = rans_cpp.read_text(encoding="utf-8")
    if "RansDecAdvanceBounded" in cpp:
        return

    cpp = cpp.replace(
        "FORCE_INLINE void RansDecAdvance(RansState& r, const uint8_t*& ptr, uint32_t start, uint32_t freq)\n{\n    r = freq * (r >> SCALE_BITS) + (r & DEC_MASK) - start;\n\n    // renormalize\n    while (r < RANS_BYTE_L) {\n        r = (r << 8) | *ptr++;\n    }\n}",
        """FORCE_INLINE void RansDecAdvanceBounded(RansState& r, const uint8_t*& ptr, const uint8_t* end, uint32_t start, uint32_t freq)
{
    r = freq * (r >> SCALE_BITS) + (r & DEC_MASK) - start;
    while (r < RANS_BYTE_L) {
        if (ptr >= end) {
            throw std::runtime_error("truncated native rANS stream");
        }
        r = (r << 8) | *ptr++;
    }
}""",
    )
    cpp = cpp.replace(
        "FORCE_INLINE uint32_t RansDecGetBits(RansState& r, const uint8_t*& ptr)\n{\n    uint32_t val = r & ((1u << BYPASS_PRECISION) - 1);\n\n    // renormalize\n    r = r >> BYPASS_PRECISION;\n    if (r < RANS_BYTE_L) {\n        r = (r << 8) | *ptr++;\n        assert(r >= RANS_BYTE_L);\n    }\n\n    return val;\n}",
        """FORCE_INLINE uint32_t RansDecGetBits(RansState& r, const uint8_t*& ptr, const uint8_t* end)
{
    uint32_t val = r & ((1u << BYPASS_PRECISION) - 1);
    r = r >> BYPASS_PRECISION;
    if (r < RANS_BYTE_L) {
        if (ptr >= end) {
            throw std::runtime_error("truncated native rANS bypass bits");
        }
        r = (r << 8) | *ptr++;
    }
    return val;
}""",
    )
    cpp = cpp.replace(
        "FORCE_INLINE void RansDecInit(RansState& r, const uint8_t*& ptr)\n{\n    r = (*ptr++) << 0;\n    r |= (*ptr++) << 8;\n    r |= (*ptr++) << 16;\n    r |= (*ptr++) << 24;\n}",
        """FORCE_INLINE void RansDecInit(RansState& r, const uint8_t*& ptr, const uint8_t* end)
{
    if (end - ptr < 4) {
        throw std::runtime_error("truncated native rANS header");
    }
    r = static_cast<uint32_t>(*ptr++) << 0;
    r |= static_cast<uint32_t>(*ptr++) << 8;
    r |= static_cast<uint32_t>(*ptr++) << 16;
    r |= static_cast<uint32_t>(*ptr++) << 24;
    if (r < RANS_BYTE_L) {
        throw std::runtime_error("invalid native rANS initial state");
    }
}""",
    )
    cpp = cpp.replace(
        "FORCE_INLINE int8_t decode_one_symbol(const uint8_t*& ptr8, RansState& rans, const int32_t* cdf,\n                                      const int8_t max_value)",
        "FORCE_INLINE int8_t decode_one_symbol(const uint8_t*& ptr8, const uint8_t* end, RansState& rans, const int32_t* cdf,\n                                      const int8_t max_value)",
    )
    cpp = cpp.replace(
        "RansDecAdvance(rans, ptr8, cdf[s], cdf[s + 1] - cdf[s]);",
        "RansDecAdvanceBounded(rans, ptr8, end, cdf[s], cdf[s + 1] - cdf[s]);",
    )
    cpp = cpp.replace("RansDecGetBits(rans, ptr8)", "RansDecGetBits(rans, ptr8, end)")
    cpp = cpp.replace(
        "decode_one_symbol(m_ptr8, m_rans, cdfs[cdf_idx].data(), max_value_ptr[cdf_idx])",
        "decode_one_symbol(m_ptr8, m_ptr_end, m_rans, cdfs[cdf_idx].data(), max_value_ptr[cdf_idx])",
    )
    cpp = cpp.replace(
        "m_ptr8 = m_stream->data();\n    RansDecInit(m_rans, m_ptr8);",
        "m_ptr8 = m_stream->data();\n    m_ptr_end = m_stream->data() + m_stream->size();\n    RansDecInit(m_rans, m_ptr8, m_ptr_end);",
    )
    rans_cpp.write_text(cpp, encoding="utf-8")


def _patch_inference_tree(proxy_dir: Path) -> None:
    """Apply PHT patches and inject DREC C++/CUDA files into copied inference tree."""
    patches_dir = ORDERED / "native/patches"
    for patch_name in ("native_state_audit.patch", "hts_adapter.patch", "ld_adapter.patch"):
        p = patches_dir / patch_name
        subprocess.run(["patch", "--batch", "-p1", "--fuzz=0", "-i", str(p)], cwd=str(proxy_dir), check=True)

    for fname in (
        "drec_kernels.cuh",
        "drec_kernels.cu",
        "drec_layers.h",
        "drec_layers.cpp",
        "drec_dmci_proxy.h",
        "drec_dmci_proxy.cpp",
        "drec_dmc_ld_proxy.h",
        "drec_dmc_ld_proxy.cpp",
        "drec_dmc_hts_proxy.h",
        "drec_dmc_hts_proxy.cpp",
        "drec_bind.inc",
    ):
        shutil.copy2(DREC_NATIVE / fname, proxy_dir / fname)

    bind_cpp = proxy_dir / "bind.cpp"
    text = bind_cpp.read_text(encoding="utf-8")
    if "drec_dmci_proxy.h" not in text:
        text = (
            '#include "drec_dmci_proxy.h"\n'
            '#include "drec_dmc_ld_proxy.h"\n'
            '#include "drec_dmc_hts_proxy.h"\n'
            + text
        )
        pos = text.rfind("}")
        text = text[:pos] + '\n#include "drec_bind.inc"\n' + text[pos:]
        bind_cpp.write_text(text, encoding="utf-8")

    # Remove psutil dependency and --split-compile (unsupported on CUDA < 12.8 / flaky on 13.0)
    setup_py = proxy_dir / "setup.py"
    stext = setup_py.read_text(encoding="utf-8")
    stext = stext.replace("import psutil\n", "")
    stext = stext.replace(
        "'-Wno-deprecated-declarations',\n              f'--split-compile={nvcc_split_compile}'",
        "'-Wno-deprecated-declarations', '-allow-unsupported-compiler', '-Xcompiler', '-O2'",
    )
    stext = stext.replace("mem = psutil.virtual_memory()\nmem_gb = mem.available / 1024**3\nif mem_gb < 32:\n    os.environ['MAX_JOBS'] = '8'\nelif mem_gb < 64:\n    os.environ['MAX_JOBS'] = '16'\n", "")
    setup_py.write_text(stext, encoding="utf-8")


def _extra_cuda_include(python: str) -> str:
    code = "from sysconfig import get_path; from pathlib import Path; p = Path(get_path('purelib')) / 'nvidia/cu13/include'; print(p if p.is_dir() else '')"
    return subprocess.check_output([python, "-c", code], text=True).strip()


def _copy_so(build_root: Path, site_dir: Path, stem: str) -> Path:
    matches = sorted(build_root.rglob(f"{stem}*.so"))
    if not matches:
        raise FileNotFoundError(f"built extension {stem}*.so not found under {build_root}")
    dst = site_dir / matches[-1].name
    shutil.copy2(matches[-1], dst)
    print(f"[installed] {dst}", flush=True)
    return dst


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--cuda-home", type=Path, required=True)
    parser.add_argument("--cutlass", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--skip-rans", action="store_true")
    parser.add_argument("--skip-pht-entropy", action="store_true")
    parser.add_argument("--incremental", action="store_true")
    args = parser.parse_args()

    _verify_native_pins(ORDERED, DCVC, args.cutlass.resolve())
    out_dir = args.out_dir.resolve()
    site_dir = out_dir / "site"
    site_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "third_party").mkdir(parents=True, exist_ok=True)

    cutlass_link = out_dir / "third_party/cutlass"
    if cutlass_link.is_symlink() or cutlass_link.exists():
        cutlass_link.unlink()
    cutlass_link.symlink_to(args.cutlass.resolve())

    env = os.environ.copy()
    env["CUDA_HOME"] = str(args.cuda_home.resolve())
    env["PATH"] = f"{Path(args.python).resolve().parent}:{args.cuda_home.resolve() / 'bin'}:{env.get('PATH', '')}"
    env["MAX_JOBS"] = str(args.jobs)
    extra_inc = _extra_cuda_include(args.python)
    if extra_inc:
        prev = env.get("CPLUS_INCLUDE_PATH", "")
        env["CPLUS_INCLUDE_PATH"] = f"{extra_inc}:{prev}" if prev else extra_inc

    # 1. Copy and harden src/cpp
    cpp_dir = out_dir / "src/cpp"
    if not args.skip_rans or not cpp_dir.exists():
        if cpp_dir.exists():
            shutil.rmtree(cpp_dir)
        shutil.copytree(DCVC / "src/cpp", cpp_dir)
        _harden_rans_cpp(cpp_dir / "py_rans/rans.cpp", cpp_dir / "py_rans/rans.h")
    if not args.skip_rans:
        _run([args.python, "setup.py", "build_ext", "--build-lib", str(site_dir)], cwd=cpp_dir, env=env)

    # 2. Build pht_entropy_native
    ent_dir = out_dir / "pht_entropy"
    if not args.skip_pht_entropy:
        if ent_dir.exists():
            shutil.rmtree(ent_dir)
        ent_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ORDERED / "native/entropy.cpp", ent_dir / "entropy.cpp")
        (ent_dir / "setup.py").write_text(
            """from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension
setup(
    name="pht_entropy_native",
    ext_modules=[CppExtension("pht_entropy_native", ["entropy.cpp"], extra_compile_args=["-O3", "-fopenmp"], extra_link_args=["-fopenmp"])],
    cmdclass={"build_ext": BuildExtension},
)
""",
            encoding="utf-8",
        )
        _run([args.python, "setup.py", "build_ext", "--build-lib", str(site_dir)], cwd=ent_dir, env=env)

    # 3. Copy, patch, and build inference_extensions_cuda
    proxy_dir = out_dir / "src/layers/extensions/inference"
    if args.incremental and proxy_dir.exists():
        for fname in (
            "drec_kernels.cuh", "drec_kernels.cu", "drec_layers.h", "drec_layers.cpp",
            "drec_dmci_proxy.h", "drec_dmci_proxy.cpp", "drec_dmc_ld_proxy.h",
            "drec_dmc_ld_proxy.cpp", "drec_dmc_hts_proxy.h", "drec_dmc_hts_proxy.cpp",
            "drec_bind.inc",
        ):
            src_f = DREC_NATIVE / fname
            dst_f = proxy_dir / fname
            if not dst_f.exists() or src_f.read_bytes() != dst_f.read_bytes():
                shutil.copy2(src_f, dst_f)
    else:
        if proxy_dir.exists():
            shutil.rmtree(proxy_dir)
        shutil.copytree(DCVC / "src/layers/extensions/inference", proxy_dir)
        _patch_inference_tree(proxy_dir)
    _run([args.python, "setup.py", "build_ext", "--build-lib", str(site_dir)], cwd=proxy_dir, env=env)
    print(f"[DONE] Portable extensions installed in {site_dir}", flush=True)


if __name__ == "__main__":
    main()
