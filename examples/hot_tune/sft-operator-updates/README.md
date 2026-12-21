# 在运行中的 SFT 作业里试用交叉熵算子

本页实验使用 `hot_tune: {mode: benchmark}`，仅用于性能测量。训练结果和检查点可能不正确，选定参数后请从头启动正式训练。

这个热调优（Hot-Tuning）示例用 OpenSearch-VL 数据对 Qwen3.5-9B 做监督微调（SFT）。训练开始后，将分块交叉熵函数替换为 [Transformer Engine 实现](runtime_artifacts/te_ce.py)，用实际训练步测量吞吐，然后恢复原函数。这是 Tier 2（固定拓扑算子热替换）。训练进程、权重和优化器保持驻留，只有交叉熵实现改变。

## 启动训练作业

**请在空闲的八卡 Linux 专用节点上运行，或在进程命名空间已隔离的容器内运行。** 如果 `RELAX_ENTRYPOINT_MODE` 未设置或为空，且 `ray status` 执行失败，启动脚本会加载[本地启动入口](../../../scripts/entrypoint/local.sh)。该入口会停止 Ray，并强制终止当前用户有权限终止的 SGLang、Ray 和 Python 进程，可能中断同一节点上的其他作业。

1. 按[安装说明](../../../docs/zh/guide/installation.md)准备 Relax 训练环境，将 Qwen3.5-9B 的 Hugging Face 权重放到 `$MODEL_DIR/Qwen3.5-9B`。
2. 按 [OpenSearch-VL 数据准备说明](../../opensearch_vl/data-preparation.md)将数据放到 `$DATA_DIR/opensearch_vl/32k`。
3. 确认控制器、客户端和所有训练进程都能访问同一个运行目录。候选算子会在每个训练进程中执行 Python 代码。仅向可信用户开放候选文件目录和控制目录的写权限，并妥善保管作业令牌。

在 Relax 仓库根目录执行以下命令。将三个环境变量替换为实际的模型、数据和输出目录。

```bash
export MODEL_DIR=/path/to/models
export DATA_DIR=/path/to/data
export SAVE_DIR=/path/to/runs
EXAMPLE=examples/hot_tune/sft-operator-updates

bash "$EXAMPLE/run-qwen3.5-9b-opensearch-vl.sh" \
  "$EXAMPLE/qwen3.5-9b-opensearch-vl-runtime-l1.yaml"
```

[示例配置](qwen3.5-9b-opensearch-vl-runtime-l1.yaml)启用在线更新，并指定用于接收候选文件的可信目录。文件名中的 `l1` 是沿用的交叉熵实现编号，文档按这次变更保留的状态将它归入 Tier 2。启动脚本会新建运行目录，并打印 `update-control` 的完整路径。保持作业运行，默认共训练 32 步。开始的几个训练步仍使用原生交叉熵，用来测量基线。

## 提交候选算子并查看回执

在 Ray 头节点上另开一个终端，进入 Relax 仓库根目录。将 `CONTROL` 设为第一个终端打印的完整路径。先跳过开头两步，再收集至少三个基线测量步。这几个基线步不要做性能剖析或输入采集。作业还需留出足够的步数来制定计划、测量候选算子并执行回滚。

```bash
CONTROL=/path/printed/by/launcher/update-control
EXAMPLE=examples/hot_tune/sft-operator-updates
PYTHONPATH="$PWD" python3 "$EXAMPLE/drive_operator_trial.py" \
  "$CONTROL" "$(dirname "$CONTROL")/artifacts" sft.chunked_ce \
  "$EXAMPLE/runtime_artifacts/te_ce.py" \
  --loss-bounds 0.25 0.85 --grad-norm-bounds 0.5 12 --warmup 1 --steps 4
```

`--loss-bounds` 和 `--grad-norm-bounds` 分别限定损失值和梯度范数的范围。命令中的数值来自这个示例，请先用自己的基线确认范围。客户端从 `$CONTROL/http-token.json` 读取作业的访问令牌，将已审查的 Python 文件写入可信目录，并向 SFT 服务登记文件摘要。默认服务地址为 `http://127.0.0.1:8000/actor/sft`。如果 Ray Serve 网关在其他地址，用 `--base-url` 指定。

成功时会依次看到三个回执：`planned` 表示已生成计划，`verified` 表示候选算子通过了测量，`rolled_back` 表示客户端已恢复原函数。这个示例记录吞吐，不要求候选算子一定提速。数值超出范围时可能提前回滚。**回滚只恢复函数绑定，已经执行的优化器更新仍然有效。** 如果客户端超时，请先用已打印的请求 ID 查询状态，再决定是否提交新请求。

## 其他示例与参考

- **Tier 1 · 在线参数调整。** 按[固定对照示例](configuration.md#按实验编号运行固定对照)选择打包预算，在同一作业依次测量原预算、新预算、恢复后的原预算（A/B/A）。
- **Tier 2 · 固定拓扑算子热替换。** [进阶配置](configuration.md#替换实例方法)说明如何替换实例方法、按显存目标试用 SwiGLU 激活函数融合，以及切换 Gated DeltaNet（GDN）的选择性重计算。
- **Tier 3 · 并行布局与副本重配置。** 用[布局配置与切换脚本](configuration.md#切换并行布局)调整上下文并行度、专家并行度或整个训练组的布局。
- 想在另一份作业里复用这个候选，或希望试验通过后继续使用它，请看[在新作业中复用算子](configuration.md#在新作业中复用算子)。
- [SFT 算子对照](results.md)给出 GDN 交换和线性交叉熵的测量窗口与结果。

[HTTP 接口手册](../http-api.md) · [返回热调优示例](../README.md)
