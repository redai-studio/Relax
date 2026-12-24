#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
set -euo pipefail

here="$(dirname "$(realpath "$0")")"
checks="$1"
revision=67fea1af2e8b49fbb8b5a3884e1b4628d972df9c
source_dir="$(mktemp -d)"
trap 'rm -rf "$source_dir"' EXIT
git -C "$source_dir" init -q
git -C "$source_dir" fetch --depth=1 https://github.com/sgl-project/SpecForge.git "$revision"
git -C "$source_dir" checkout -q --detach FETCH_HEAD
test "$(git -C "$source_dir" rev-parse HEAD)" = "$revision"
git -C "$source_dir" apply "$here/${revision:0:7}.patch"
# Build from patched source so the installed wheel declares the image's real dependencies.
# Both CUDA stacks already supply the native dependencies and pin their own NCCL ABI.
python -m pip install --no-cache-dir --no-build-isolation --no-deps "$source_dir" 'yunchang==0.6.4'

# Exercise the installed package outside its source tree, with no model download.
mkdir -p "$checks/tests/test_runtime"
printf '%s\n' "$revision" > "$checks/revision"
cp "$here/check_gpu_imports.py" "$source_dir"/tests/test_modeling/{test_dspark_v4.py,test_dflash2.py} "$checks/"
cp "$source_dir/tests/__init__.py" "$checks/tests/"
cp "$source_dir"/tests/test_runtime/{__init__.py,_fixtures.py,test_dspark_offline_launch.py} "$checks/tests/test_runtime/"
cd "$checks"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
export LD_LIBRARY_PATH="${CUDA_HOME:-/usr/local/cuda}/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m pytest -q -p no:cacheprovider test_dspark_v4.py test_dflash2.py
