#!/usr/bin/env bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /opt/fused-ops/qsa/set_env.sh
export ASCEND_CUSTOM_OPP_PATH=/opt/fused-ops/qhc/vendors/qhcofficial_transformer:${ASCEND_CUSTOM_OPP_PATH:-}
export LD_LIBRARY_PATH=/opt/fused-ops/runtime/lib:/opt/fused-ops/qhc/vendors/qhcofficial_transformer/op_api/lib:${LD_LIBRARY_PATH:-}
