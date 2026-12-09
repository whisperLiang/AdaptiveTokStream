#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/third_party/swift/baselines/shvc"
OUT="$ROOT/artifacts/bin/shvc"

if [[ ! -d "$SRC" ]]; then
  echo "SHVC source not found at $SRC; run git submodule update --init --recursive" >&2
  exit 1
fi

TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT

cp -a "$SRC/." "$TMPDIR/"
sed -i 's/ -Werror//g' "$TMPDIR/build/linux/common/makefile.base"
make -C "$TMPDIR/build/linux" release -j"$(nproc)"

mkdir -p "$OUT"
cp -a "$TMPDIR"/bin/*Static "$OUT/"
echo "Installed SHVC binaries into $OUT"
