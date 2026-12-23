#!/usr/bin/env bash
# Figure 2(a) bandwidth sweep and Figure 2(b) codec runs.
set -euo pipefail
cd "$(dirname "$0")/.."
ulimit -c 0
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo "Usage: $0 [run-id [verify|qualify|measure|analyze|plot|report|all]]"
    echo "       $0 run-id codec|smoke [--method SHVC|Swift|Kvazaar] [--resume]"
    echo "No arguments verify the archived 8 Mbps experiment. Use a fresh run ID for measurement."
    exit 0
fi
build="$PWD/artifacts/sumi_motivation/build"
python_bin="${SUMI_NATIVE_PYTHON:-$HOME/CP-AdapTok/.venv-native/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SUMI_EXTENSION_DIR="${SUMI_EXTENSION_DIR:-$HOME/CP-AdapTok/.build/pht-tok/dual/site}"
export PYTHONPATH="$PWD/src:$PWD/artifacts/env/native:$PWD:$build/site:$SUMI_EXTENSION_DIR"
export TORCHINDUCTOR_COMPILE_THREADS=2 TORCHINDUCTOR_CACHE_DIR="$build/diagnosis_inductor"
export LIBRARY_PATH="$build/diagnosis_lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1
runid="${1:-step4}"
stage="${2:-all}"
if [[ $# == 0 ]]; then
    stage=verify
fi
[[ "$runid" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || { echo "Invalid run ID" >&2; exit 2; }
root="artifacts/sumi_motivation/$runid"
if [[ "$stage" == codec || "$stage" == smoke ]]; then
    shift 2
    if [[ ! -x "$build/shm/bin/TAppEncoderStatic" || ! -x "$build/kvazaar/src/kvazaar" ]]; then
        bash benchmarks/motivation/codecs/build.sh
    fi
    exec taskset -c 24-27 "$python_bin" -u -m benchmarks motivation --run-id "$runid" --stage "$stage" "$@"
fi
[[ $# -le 2 && "$stage" =~ ^(verify|qualify|measure|analyze|plot|report|all)$ ]] || {
    echo "Unknown stage or extra arguments. See $0 --help" >&2
    exit 2
}
if [[ "$stage" == verify || ( "$runid" == step4 && "$stage" == all && -f "$root/SHA256SUMS" ) ]]; then
    if [[ -f "$root/SHA256SUMS" ]]; then
        (cd "$root" && sha256sum --quiet -c SHA256SUMS)
    fi
    exec "$python_bin" -m benchmarks.motivation.verify "$root"
fi
"$python_bin" -m benchmarks.motivation.runtime "$root"
export PYTHONSAFEPATH=1
export PYTHONPATH="$PWD/$root/runtime:$PYTHONPATH"
if [[ "$stage" =~ ^(qualify|measure|all)$ ]]; then
    if [[ ! -f "$build/x264/usr/include/x264.h" ]]; then
        mkdir -p "$build"
        (cd "$build"
         apt-get download 'libx264-dev=2:0.163.3060+git5db6aa6-2build1'
         dpkg-deb -x libx264-dev*163*deb x264)
    fi
    if [[ ! -f "$build/mae_gcc.so" ]]; then
        "$python_bin" -m benchmarks.motivation.transport.gcc
    fi
    if [[ ! -e "$build/diagnosis_lib/libcuda.so" ]]; then
        mkdir -p "$build/diagnosis_lib"
        ln -s /usr/lib/x86_64-linux-gnu/libcuda.so.1 "$build/diagnosis_lib/libcuda.so"
    fi
    exec 9>/tmp/cp-adaptok-h100.lock
    flock -x 9
    if [[ ! -f "$root/qualification/done.json" ]]; then
        unshare -Urn bash -ec 'ip link set lo up; exec "$@"' q taskset -c 36-53 "$python_bin" -u -m benchmarks.motivation.experiment.qualification "$root" qualification "$(readlink /proc/self/ns/net)"
    fi
    if [[ "$stage" != qualify ]]; then
        unshare -Urn bash -ec 'ip link set lo up; exec "$@"' exp taskset -c 36-53 "$python_bin" -u -m benchmarks.motivation.experiment.run "$root" "$(readlink /proc/self/ns/net)"
    fi
    flock -u 9
fi
if [[ "$stage" =~ ^(analyze|all)$ ]]; then
    "$python_bin" -u -m benchmarks.motivation.analysis.summary "$root"
fi
if [[ "$stage" =~ ^(plot|all)$ ]]; then
    "$python_bin" -u -m benchmarks.motivation.reporting.figure "$root"
fi
if [[ "$stage" =~ ^(report|all)$ ]]; then
    "$python_bin" -u -m benchmarks.motivation.reporting.report "$root"
    "$python_bin" -u -m benchmarks.motivation.verify "$root" --archive
fi
