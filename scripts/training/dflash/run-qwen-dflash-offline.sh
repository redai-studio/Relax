#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Compatibility entrypoint. Edit each model's run-<model>-dflash-offline.sh
# directly to change its grouped training arguments.

set -eo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
DFLASH_MODEL="${DFLASH_MODEL:-qwen3.5-4b}"
case "${DFLASH_MODEL}" in
    qwen3.5-4b|qwen3.5-9b|qwen3.5-35b-a3b)
        exec bash "${SCRIPT_DIR}/run-${DFLASH_MODEL}-dflash-offline.sh" "$@"
        ;;
    *) echo "Unsupported DFLASH_MODEL: ${DFLASH_MODEL}" >&2; exit 1 ;;
esac
