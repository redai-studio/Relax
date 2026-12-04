#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
export DFLASH_MODEL=qwen3.5-35b-a3b
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run-qwen-dflash-offline.sh" "$@"
