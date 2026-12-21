#!/usr/bin/env bash
# Build ROCr (libhsa-runtime64) from a rocm-systems checkout and overwrite every copy of the library
# that the ROCm SDK wheels of the base image ship. Needs no GPU, so it runs inside `docker build`.
#
# usage: build_rocr.sh <rocm-systems checkout>
#
# Why the in-place overwrite: libamdhip64 carries DT_RPATH=$ORIGIN, which outranks LD_LIBRARY_PATH,
# so an LD_LIBRARY_PATH override would leave the old library loaded. Every byte-identical copy is
# replaced, because the SDK wheels keep hard links of it under both _rocm_sdk_core and _rocm_sdk_devel.
set -euo pipefail
SRC=${1:?usage: build_rocr.sh <rocm-systems checkout>}
WORK="${WORK:-/tmp/rocr_build}"
JOBS="${JOBS:-32}"
PY="${PY:-python3}"
say() { printf '[build-rocr] %s\n' "$*"; }
die() { say "ERROR: $*"; exit 1; }

static_rocr() {
  "$PY" -c "import _rocm_sdk_core, os; print(os.path.join(list(_rocm_sdk_core.__path__)[0], 'lib', 'libhsa-runtime64.so.1'))"
}
sdk_prefix() {
  local p
  p="$(dirname "$(dirname "$(readlink -f "$(static_rocr)")")")"
  p="${p/_rocm_sdk_core/_rocm_sdk_devel}"
  echo "$p;$p/lib/llvm"
}

[[ -d "$SRC/projects/rocr-runtime" ]] || die "no projects/rocr-runtime under $SRC"
for tool in cmake ninja g++; do command -v "$tool" >/dev/null || die "missing build tool: $tool"; done

mkdir -p "$WORK"
cmake -S "$SRC/projects/rocr-runtime" -B "$WORK/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_SHARED_LIBS=ON -DCMAKE_PREFIX_PATH="$(sdk_prefix)" >"$WORK/cmake.log" 2>&1 \
  || { tail -40 "$WORK/cmake.log"; die "cmake configure failed"; }
cmake --build "$WORK/build" -j "$JOBS" >"$WORK/ninja.log" 2>&1 || { tail -40 "$WORK/ninja.log"; die "build failed"; }

new="$(readlink -f "$WORK/build/rocr/lib/libhsa-runtime64.so.1")"
[[ -f "$new" ]] || die "build produced no libhsa-runtime64.so.1"
if ldd "$new" | grep -q 'not found'; then ldd "$new"; die "the rebuilt library has unresolved dependencies"; fi
say "built $new (sha256 $(sha256sum "$new" | cut -c1-64))"

target="$(static_rocr)"
real="$(readlink -f "$target")"
orig="$WORK/libhsa-runtime64.orig"
cp -a "$real" "$orig"
replaced=0
for dir in "$(dirname "$target")" "$(dirname "${target/_rocm_sdk_core/_rocm_sdk_devel}")"; do
  for f in "$dir"/libhsa-runtime64.so*; do
    [[ -f "$f" && ! -L "$f" ]] || continue
    cmp -s "$f" "$orig" || continue
    install -m 0755 "$new" "$f"
    say "replaced $f"
    replaced=$((replaced + 1))
  done
done
[[ "$replaced" -ge 1 ]] || die "found no copy of the stock library to replace"
cmp -s "$real" "$new" || die "the file torch resolves is not the rebuilt library"
say "replaced $replaced copies; torch resolves ${real}"
sha256sum "$new" > /etc/relax-rocr.sha256
