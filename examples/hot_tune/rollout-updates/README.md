# 在训练中切换 Rollout 张量并行度

本页实验使用 `hot_tune: {mode: benchmark}`，仅用于性能测量。训练结果和检查点可能不正确，选定参数后请从头启动正式训练。

本例通过热调优（Hot-Tuning）完成一次 [Tier 3 布局切换](../../../docs/zh/guide/hot-tuning.md#三个驻留层级)。Relax 保留训练作业和原来四张推理卡，替换这些卡上的推理副本。TP 表示每个副本使用的张量并行度。

本例使用 Qwen3-4B 和 DAPO Math，在单机上用四张 GPU 做 Megatron 训练，另外四张 GPU 做 SGLang 推理。推理池从四个单卡副本（TP1）开始。训练期间，客户端先将推理池切换为两个双卡副本（TP2），再恢复到原来的 TP1 布局。

## 1. 启动训练

请使用空闲的专用八卡 Linux 节点，或在隔离的容器中运行，并按[安装指南](../../../docs/zh/guide/installation.md)准备 Relax 训练环境。若未设置 `RELAX_ENTRYPOINT_MODE`，启动脚本会调用[本地启动入口](../../../scripts/entrypoint/local.sh)。该入口新建本地集群时会停止 Ray，也可能终止同一用户的其他 Python 进程。

按 [DAPO Math 快速开始](../../../docs/zh/guide/quick-start.md)准备模型和数据。启动脚本从 `$MODEL_DIR/Qwen3-4B` 加载模型，从 `$DATA_DIR/dapo-math-17k/dapo-math-17k.jsonl` 读取数据。

在 Relax 仓库根目录设置路径后启动训练。每个作业使用单独的更新目录。下面的命令关闭了可选的 ClearML 上报。

```bash
export MODEL_DIR=/path/to/models
export DATA_DIR=/path/to/data
export SAVE_DIR=/path/to/runs
export EXP_NAME="qwen3-4b-rollout-tp-$(date +%Y%m%d-%H%M%S)"
export USE_CLEARML=0

bash examples/hot_tune/rollout-updates/scripts/run-qwen3-4B-8xgpu.sh
```

启动脚本从 `$SAVE_DIR/$EXP_NAME/checkpoints` 加载断点，也将新断点保存到该目录。`EXP_NAME` 默认是 `qwen3-4b-fully-async-rollout-updates`。上例给实验名加了时间戳，使本次作业拥有独立的断点目录。每次启动会在实验目录下独立复制 [benchmark.yaml](./benchmark.yaml)，其中 `hot_tune.directory` 相对这份 YAML 解析。

## 2. 切换至 TP2 并回退

在 Ray 头节点打开第二个终端，进入 Relax 仓库根目录。把 `CONTROL` 设为启动脚本在 `Rollout update directory` 后打印的完整路径。在训练期间运行客户端，它会等到作业的令牌文件和 API 就绪后再提交变更。

```bash
CONTROL=/path/printed/by/launcher
PYTHONPATH="$PWD" python3 examples/hot_tune/rollout-updates/switch_tp.py \
  "$CONTROL" --tp 2 --rollback
```

客户端从控制目录读取 `http-token.json`，默认连接 `http://127.0.0.1:8000/rollout/`。如需使用其他网关，通过 `--url` 指定地址。请妥善保管令牌文件。

到达权重同步边界后，服务分批排空旧副本的请求并替换副本。每批新副本收到训练权重、通过生成探测和路由健康检查后，才恢复服务。两个 TP2 副本就绪后，客户端打印 `applied` 回执。回退后，客户端核对原有 TP1 布局并打印 `rolled_back` 回执。切换和回退各使配置版本号 `active_revision` 递增一次。回退恢复的是副本布局，推理副本仍可接收新的训练权重。

这两次操作在服务端各用了多久，见[切换与回退耗时](./results.md)。

[HTTP 接口参考](../http-api.md) · [热调优示例总览](../README.md)
