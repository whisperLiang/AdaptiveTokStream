"""Build the optional native trace against the current interpreter's LibTorch."""

import argparse
import os
import subprocess
import sysconfig
from pathlib import Path

import torch
from torch.utils.cpp_extension import include_paths, library_paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    paths = library_paths()
    command = [os.environ.get("CXX", "c++"), "-std=c++17", "-O1", "-shared", "-fPIC",
               f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
               *(f"-I{path}" for path in [sysconfig.get_path("include"), *include_paths()]),
               str(Path(__file__).with_name("trace_predictive.cpp")),
               *(f"-L{path}" for path in paths), f"-Wl,-rpath,{':'.join(paths)}",
               "-ltorch_python", "-ltorch", "-ltorch_cpu", "-lc10", "-ldl", "-o", str(output)]
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
