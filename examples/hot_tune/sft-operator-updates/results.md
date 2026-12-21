# OpenSearch-VL 上的 SFT 算子对照

以下结果来自单机八张 H20。35B 示例展示如何复测吞吐变化，9B 示例展示如何根据验收门槛决定是否回退。端到端吞吐按窗口内的输入 token 总数除以完整训练步总用时计算，不含作业启动和最终检查点写入。

## 准备 35B 模型和数据

在装有 Relax 训练环境的专用八卡 Ray 节点上运行。在 Ray 头节点的 Relax 仓库根目录执行下列命令。所有训练进程都需要能读取同一份代码、模型、Megatron 源码和预处理后的图像。先按 [OpenSearch-VL 数据准备说明](../../opensearch_vl/data-preparation.md)生成数据，再将 **`32k/` 的上一级目录**设为 `DATA_DIR`。[35B 启动脚本](../../../scripts/training/sft/run-qwen35-35B-A3B-8xgpu-opensearch-vl-sft.sh)会读取该目录下的 `32k/train.jsonl`。

```bash
export MODEL_DIR=/path/to/models                 # 内含 Qwen3.5-35B-A3B/
export DATA_DIR=/path/to/data/opensearch_vl      # 内含 32k/train.jsonl
export MEGATRON=/path/to/Megatron-LM  # 需与所用 Relax 镜像兼容
RUN_ROOT=/absolute/path/to/shared/runs
LAUNCHER="$PWD/scripts/training/sft/run-qwen35-35B-A3B-8xgpu-opensearch-vl-sft.sh"
mkdir -p "$RUN_ROOT"
```

35B 脚本默认用 GPU 优化器，不写训练检查点。需要 CPU 卸载时追加 `--optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d`。保存时追加 `--save "$SAVE_DIR/checkpoints" --save-interval 48 --max-actor-ckpt-to-keep 2`，加载已有检查点用 `--load` 指定目录。

以下命令为每次作业创建独立的私有目录，均从同一个 Hugging Face 检查点启动。请保留自己的 rank 0 训练日志、各步输入批次的标识和更新回执。示例不附带历史原始性能跟踪文件或逐步汇总文件。在匹配窗口内，将 `perf/actor_train_tokens` 求和，分别除以 `perf/actor_train_time` 和 `perf/step_time` 的总和，即得到训练吞吐和端到端吞吐。比较优化器时，按 `perf/actor_train_time` 对各步的 `perf/mfu/actor_train` 加权。

## Qwen3.5-35B-A3B 在线替换 GDN 算子

作业使用 GPU Adam、原生交叉熵（CE）、全层重计算、TP2、CP2、PP1、EP8、全局批大小 32 和 32K 均衡打包。[Gated DeltaNet（GDN）候选算子](./runtime_artifacts/gdn_cp_permuted_exchange.py)改变各 rank 之间交换已打包 token 的方式。每轮试验保留八个训练进程和原有参数存储，预热两步、计时五步，然后切回原生算子。

| 试验     | 原生算子端到端吞吐（tokens/s） | 候选算子端到端吞吐（tokens/s） |   提升 |
| -------- | -----------------------------: | -----------------------------: | -----: |
| 首轮     |                         17,270 |                         18,399 | +6.54% |
| 独立复测 |                         19,104 |                         20,568 | +7.66% |

每行分别汇总**同一作业**内原生和候选算子的计时窗口。顺序为原生 → 候选 → 原生 → 候选 → 原生。各窗口使用连续批次，token 数不完全相同。统计已剔除性能采集步。

<details>
<summary>复现原生 → 候选 → 原生对照</summary>

按上文准备 35B 模型和数据，然后以静态 CP2 布局启动一个 48 步的作业。训练进程会执行提交的 Python 源码，请仅向可信发布者开放工件目录的写权限。

```bash
export SAVE_DIR="$(mktemp -d "$RUN_ROOT/gdn.XXXXXX")"
mkdir -m 700 "$SAVE_DIR/artifacts"
cat > "$SAVE_DIR/training-config.yaml" <<'YAML'
hot_tune:
  mode: benchmark
sft_updates:
  directory: update-control
  trusted_artifact_inbox: artifacts
  runtime_gdn_cp: true
  runtime_ce: false
  runtime_profiling: true
YAML
echo "$SAVE_DIR"
bash "$LAUNCHER" --num-rollout 48 --context-parallel-size 2
```

在 Ray 头节点另开终端，将 `SAVE_DIR` 设为刚才输出的目录。先采集五步原生算子基线，再启动客户端。命令中的数值范围取自本次试验，提交前请确认它们适用于自己的基线。

```bash
SAVE_DIR=/absolute/path/printed/above
EXAMPLE=examples/hot_tune/sft-operator-updates
PYTHONPATH="$PWD" python3 "$EXAMPLE/drive_operator_trial.py" \
  "$SAVE_DIR/update-control" "$SAVE_DIR/artifacts" megatron.gdn_cp \
  "$EXAMPLE/runtime_artifacts/gdn_cp_permuted_exchange.py" \
  --loss-bounds 0.25 0.85 --grad-norm-bounds 0.5 30 --warmup 2 --steps 5
```

客户端切入候选一次，完成试验后回退。再运行五步原生算子，重新执行客户端命令，最后采集五步原生算子。根据回执中的步号定位各自的窗口。对每种实现，将窗口内输入 token 总数除以完整训练步总用时，排除预热、切换和性能采集步。

</details>

## Qwen3.5-9B 算子试验与回退结果

在同一份 TP2 作业中，先用编译版线性交叉熵替换原生实现，再以编译版为基线试用 CUDA Graph。两次试验分别使用各自的基线窗口，不能直接累加收益。复现步骤见[比较编译和 CUDA Graph 实现](configuration.md#比较编译和-cuda-graph-实现)。

| 候选             | 候选计时步 | 基线整步吞吐（tokens/s） | 候选整步吞吐（tokens/s） |
| ---------------- | ---------- | -----------------------: | -----------------------: |
| 编译版线性交叉熵 | 24–30      |                   14,108 |                   14,618 |
| CUDA Graph       | 42–47      |                   14,578 |                   14,631 |

编译版的平均训练 MFU 从 67.05% 升到 69.49%。在此基础上，CUDA Graph 的额外吞吐收益为 0.37%，未达到本次试验的门槛，作业自动恢复编译版。回退保留已完成的优化器更新。
