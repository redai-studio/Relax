#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# Compatibility entry point for the training-stage script.
set -eo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
exec bash "${SCRIPT_DIR}/../train/scripts/run-qwen3.5-35b-a3b-dflash-offline.sh" "$@"
