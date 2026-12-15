#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "${HERE}/../../.." && pwd)"
if [[ $# -ne 2 ]]; then
    echo "Usage: bash $0 <offline-assets-directory> <output-image>" >&2
    exit 2
fi
ASSETS="$(cd -- "$1" && pwd)"
OUTPUT_IMAGE="$2"
DOCKER="${DOCKER:-docker}"
PYTHON="${BUILD_PYTHON:-python3}"
: "${TRAIN_IMAGE:?Set TRAIN_IMAGE to a current CUDA 13 Hopper Relax image pinned by digest}"
if [[ ! "$TRAIN_IMAGE" =~ ^.+@sha256:[0-9a-f]{64}$ ]]; then
    echo "TRAIN_IMAGE must use an immutable image@sha256:<64 lowercase hex digits> reference" >&2
    exit 1
fi
command -v "$DOCKER" >/dev/null
"$PYTHON" "${HERE}/image.py" verify-assets --assets "$ASSETS" --lock "${HERE}/assets.lock.json"
cd "$ROOT"
export DOCKER_BUILDKIT=1
PROXY_ARGS=()
for key in HTTP_PROXY HTTPS_PROXY NO_PROXY http_proxy https_proxy no_proxy; do
    if [[ -n "${!key:-}" ]]; then PROXY_ARGS+=(--build-arg "$key"); fi
done
REVISION="$(git -C "$ROOT" rev-parse HEAD)"
"$DOCKER" build --platform linux/amd64 --target harbor \
    -f "${HERE}/Dockerfile" --build-context "harbor_assets=${ASSETS}" \
    --build-arg "TRAIN_IMAGE=${TRAIN_IMAGE}" \
    --build-arg "RELAX_REVISION=${REVISION}" \
    "${PROXY_ARGS[@]}" -t "$OUTPUT_IMAGE" "$ROOT"
LAYERS="$("$DOCKER" image inspect --format '{{len .RootFS.Layers}}' "$OUTPUT_IMAGE")"
if (( LAYERS >= 125 )); then
    echo "Image has ${LAYERS} layers; no room remains for downstream platform wrapping." >&2
    exit 1
fi
"$DOCKER" image inspect --format 'Built {{.Id}} ({{len .RootFS.Layers}} layers)' "$OUTPUT_IMAGE"
