#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# Same inputs and training layout as the base recipe. Requires the UltraEP extension.
export ULTRAEP=1
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run-glm5.3-flash-320B-A18B-full-64xgpu.sh" "$@"
