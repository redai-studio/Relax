#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
set -euo pipefail

model="${DFLASH_MODEL:-qwen3.5-4b}"
case "$model" in
    qwen3.5-4b|qwen3.5-9b|qwen3.5-35b-a3b)
        exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run-${model}-dflash-offline.sh" "$@"
        ;;
    *)
        echo "Unknown DFlash preset: $model" >&2
        exit 2
        ;;
esac
