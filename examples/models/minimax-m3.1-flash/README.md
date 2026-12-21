# MiniMax-M3.1-Flash

## 准备 BF16 权重

从仓库根目录执行命令，按 [OpenSearch-VL 的目录说明](../../opensearch_vl/README.md#环境与目录)设置共享路径。已有完整的 BF16 权重时，将其放在 `${MODEL_DIR}/MiniMax-M3.1-Flash-BF16` 即可。使用原始量化权重时，用[转换脚本](tools/convert_to_bf16.py)将 MXFP8 和 NVFP4 权重转为 BF16，输出目录须为空。

```bash
python3 examples/models/minimax-m3.1-flash/tools/convert_to_bf16.py \
  --model-dir "${MODEL_DIR}/MiniMax-M3.1-Flash" \
  --save-dir "${MODEL_DIR}/MiniMax-M3.1-Flash-BF16" --device cpu
```

## OpenSearch-VL 全参 SFT

[64 卡脚本](../../opensearch_vl/scripts/run-minimax-m3.1-flash-64xgpu.sh)使用 8 台各配 8 张 H800 的 Ray 集群，训练全部 60 层语言模型，冻结视觉塔和投影层。脚本只保存原生 checkpoint。公共示例中 Qwen 的 HF 自动导出和 V\*Bench 步骤不适用于这个脚本。

按[公共数据准备流程](../../opensearch_vl/README.md#1-准备训练数据)执行一次 `prepare_data.py`，加上 `--structured-messages`，让模板从 `tool_calls` 和 `reasoning_content` 读取工具调用和推理内容。选择新的输出目录，已有原始数据时省略 `--download`。

```bash
python3 examples/opensearch_vl/tools/prepare_data.py --structured-messages \
  --download --source "${SOURCE_DIR}" --output "${DATA_DIR}/opensearch_vl/32k" --workers 16
```

将 `RAY_ADDRESS` 设为 Ray Jobs 服务地址，再提交训练。

```bash
EXP_NAME=minimax-m3.1-flash-opensearch-vl-32k-64xgpu \
  bash scripts/entrypoint/ray-job.sh examples/opensearch_vl/scripts/run-minimax-m3.1-flash-64xgpu.sh
```

## 训练时的权重同步

离线 SFT 不需要推理引擎。同步 RL 和开启 `--sft-predict-interval` 的同步 SFT 请使用 `--colocate`。需要重载完整权重时，由 Relax 启动 SGLang 引擎，保留 QKV 和 Indexer 的原始参数。外部引擎无法上报 `SGLANG_OPT_FUSE_MINIMAX_QKV_INDEX` 的实际值，这种配置不支持 `--rollout-external` 或动态接入外部引擎。
