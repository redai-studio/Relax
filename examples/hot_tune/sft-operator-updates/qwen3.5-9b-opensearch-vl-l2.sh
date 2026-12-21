#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${SCRIPT_DIR}/run-qwen3.5-9b-opensearch-vl.sh" "${SCRIPT_DIR}/qwen3.5-9b-opensearch-vl-l2.yaml" "$@"
