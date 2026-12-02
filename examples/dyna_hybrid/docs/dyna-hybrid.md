# Dyna Hybrid

训练和 GPU 交接期间，常驻 rollout 池继续生成。正式发布权重时，常驻引擎按 DCS 流程暂停生成、刷新缓存并恢复。临时 SGLang 副本可以在训练卡空闲时加入。临时副本恢复后先从常驻池同步已发布的权重，读回版本并通过 Router 健康检查后再接收请求。训练分区完整写入后，先把临时副本撤出 Router 并释放显存，再开始训练。

## 启动与恢复

示例使用 Qwen3.5-9B 和 DAPO Math，分配 4 张训练卡和 4 张常驻 rollout 卡。脚本从 `MODEL_DIR/Qwen3.5-9B` 读取模型，从 `DATA_DIR/dapo-math-17k/dapo-math-17k.jsonl` 读取含 `prompt`、`label` 的数据。为 checkpoint 提供可持久化的 `SAVE_DIR`，这三个目录都需在对应的运行节点可访问。从仓库根目录启动时，可用 `DYNA_HYBRID_CONFIG` 选择配方。下面的命令使用均衡路由和训练驻留配方。

```bash
MODEL_DIR=/path/to/models \
DATA_DIR=/path/to/data \
SAVE_DIR=/path/to/checkpoints \
EXP_NAME=qwen35-9b-dapo-8xgpu-balanced-resident \
DYNA_HYBRID_CONFIG=examples/dyna_hybrid/configs/dyna-hybrid-balanced-resident.yaml \
bash examples/dyna_hybrid/scripts/run-qwen35-9B-dyna-hybrid.sh
```

首次启动时从 `MODEL_DIR/Qwen3.5-9B` 初始化，随后每 5 次训练更新和最后一次更新保存 checkpoint，保留最近 2 份。中断后恢复时，使用仍有剩余训练步的 checkpoint，并确认 `${SAVE_DIR}/${EXP_NAME}/dataset/global_dataset_state_dict_<rollout_id>.pt` 对应同一次保存。保持 `SAVE_DIR`、`EXP_NAME`、训练配置及数据一致，再重新运行。缺少匹配游标时，训练步和采样位置可能不一致。重跑已结束的实验或切换配方时，请使用新 `EXP_NAME`。TP4 的 `fixed` 和 `dynamic` 入口默认使用不同的实验名。

ClearML 项目由 `PROJECT_NAME` 控制，默认为 `Relax/dev/dapo-math`。每次运行使用带时间戳的任务名和日志文件名，日志位于 `examples/dyna_hybrid/scripts/log/`。Ray 默认阻塞等待并跟随日志，设 `RAY_NO_WAIT=1` 可只提交。使用已有集群时，通过项目的 `scripts/entrypoint/ray-job.sh` 启动，并用 `RAY_JOBS_ADDRESS` 指定 Jobs HTTP 地址。默认清理还需要从提交机连接 Ray Core。请从能自动发现该集群的节点运行，或将 `RAY_ADDRESS` 指向同一个集群的 Ray Core 地址。若上传的 `WORKING_DIR` 是数据目录而非 Relax checkout，driver 需要能访问提交时的 checkout 路径；配方的相对路径从该 checkout 解析。

## 配方选择

TP1 启动脚本默认运行 40 次更新。可以通过 `DYNA_HYBRID_CONFIG` 选择下列配方。

| 配方                                                                 | 适用场景                                                                         |
| -------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| [基础借卡](../configs/dyna-hybrid.yaml)                              | 首次运行，先观察训练分区就绪前后的 GPU 交接。                                    |
| [发布等待借卡](../configs/dyna-hybrid-publication-wait.yaml)         | 权重发布门槛经常阻塞时，允许临时副本在等待期间继续生成，默认等 10 秒再尝试借卡。 |
| [均衡路由和训练驻留](../configs/dyna-hybrid-balanced-resident.yaml)  | 在发布等待借卡的基础上调低路由负载阈值，开启训练驻留和多源权重同步。             |
| [低延迟交接](../configs/dyna-hybrid-low-latency-handoff.yaml)        | 从均衡配方出发，把借卡等待降到 2 秒，并把 NCCL 冷却与状态切换重叠。              |
| [发布期间暂缓派发](../configs/dyna-hybrid-publication-dispatch.yaml) | 在低延迟交接配方上暂存发布期间尚未发出的请求，适合观察发布暂停对请求的影响。     |

TP4 启动脚本的 `fixed` 和 `dynamic` 入口分别选择 [固定配方](../configs/dyna-hybrid-tp4-fixed.yaml) 和 [动态配方](../configs/dyna-hybrid-tp4-dynamic.yaml)，默认各运行 10 次更新。固定组关闭训练 offload 和借卡。动态组开启训练 offload、发布等待借卡与训练驻留，借卡等待为 2 秒。当前 TP4 动态配方只有一个常驻引擎，恢复时只有一个权重来源。

## 配置项

以下是由 `--custom-config-path` 加载的 YAML 键。默认值指未指定该键时的值。关闭 `dyna_hybrid_rollout` 时，表中的其他动态借卡选项不生效。基础配方 [dyna-hybrid.yaml](../configs/dyna-hybrid.yaml) 只打开动态借卡，其他选项可参照 [各配方](../configs/) 组合。启用动态借卡需要原生 Megatron GRPO、Actor 和 Rollout 两个服务、`--hybrid`、`--offload-train` 与动态 batch。常驻池和训练池都要能放下完整的节点内 SGLang 副本，且 rollout 的 DP 和 PP 均须为 1。使用内置 Router，常驻 rollout 池保持在线。训练池与常驻池的卡数都须能被每个引擎的卡数整除。动态配方会拒绝 rollout offload、PD 分离、外部 rollout、定期评估、Autoscaler、故障恢复、Agentic Rollout 和 LoRA adapter 模式等组合。保持 Hybrid 自动启用的 `fully_async`、权重备份和 Actor 本地 advantages 计算。

| YAML 键                                         | 默认值  | 启用后的行为                                                                                                                                                                            |
| ----------------------------------------------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `dyna_hybrid_rollout`                           | `false` | 训练分区尚未就绪时允许临时 SGLang 副本借用训练卡。分区就绪后，从 Router 撤出临时副本并释放显存，再开始训练。                                                                            |
| `dyna_hybrid_lend_during_publication_wait`      | `false` | 训练结束后，若权重发布仍在等待且下一训练分区缺样本，允许卸载 Actor，让临时副本用已发布的权重继续生成。正式发布新权重前会收回训练卡。                                                    |
| `dyna_hybrid_publication_lend_grace_s`          | `10.0`  | 等待发布条件满足多久后才尝试借卡，单位为秒，须为有限非负数。打开 `dyna_hybrid_lend_during_publication_wait` 后，此值才影响借卡时机。                                                    |
| `dyna_hybrid_reuse_resident_training`           | `false` | 训练结束后保留 Actor 状态，用于紧接着的权重发布，省一次卸载和恢复。如果发布成功且下一训练分区已经写齐，Actor 继续驻留并直接开始下一步。等待发布时实际借卡、发布失败或训练结束时会卸载。 |
| `dyna_hybrid_parallel_seed_sync`                | `false` | 恢复临时副本时，筛出持有目标权重版本的常驻引擎，把临时副本分配给多个来源并行复制。关闭时每轮从一个来源复制，失败后再换候选。                                                            |
| `dyna_hybrid_overlap_nccl_cooldown`             | `false` | 在 CUDA 上把销毁 NCCL 进程组后的 2 秒等待与训练状态卸载和恢复重叠，重建进程组前等完剩余时间。                                                                                           |
| `dyna_hybrid_pause_dispatch_during_publication` | `false` | 权重发布期间暂缓发送尚未发出的训练 rollout 请求，发布结束后放行。已发送给引擎的请求走现有发布流程中的暂停和中止逻辑。                                                                   |

部分配方也调低了 SGLang 缓存感知路由阈值。`router_balance_abs_threshold` 比较最忙和最闲副本的负载差，Relax 默认 `10`。`router_balance_rel_threshold` 比较负载倍数，Relax 默认 `1.2`。两项都超过阈值时，Router 优先把新请求发给负载较低的副本。

## 确认借卡是否生效

在作业日志中查找 `Dyna Hybrid admitted version`。这条记录表示临时池已校验权重版本并通过 Router 健康检查。`Dyna Hybrid parked before train_` 表示训练开始前临时池已归还 GPU。`Dyna Hybrid stays parked because train_` 表示下一训练分区已就绪，本轮跳过恢复。抓取 SGLang 指标时，可用 `relax_worker_type="dyna_hybrid"` 筛出临时池。

单机 GPU 利用率可以用下面的脚本按阶段分析。输入是同一台机器按约 1 秒间隔采集的 NVML JSONL 和同一作业的 driver 日志。每条采样需要 `timestamp`（如 `2026/01/01 12:00:00.000`，时区与日志一致）、`gpu`（整数编号）和 `utilization`（0–100 的百分数）。脚本从日志中的 Actor 放置组识别训练卡，也可用 `--training-gpus` 显式传入卡号。

```bash
python examples/dyna_hybrid/scripts/analyze_dyna_hybrid_gpu_duty.py \
  /path/to/nvml.jsonl \
  /path/to/driver.log
```

## 复跑 TP4 对照

先按上文设置模型、数据与 checkpoint 目录。两组均用 4 张训练卡和 4 张常驻推理卡，Actor TP2，每个 rollout 池使用一个 TP4 引擎及 32 个请求槽。默认各跑 10 次更新、每次 32 题 × 8 条，生成上限 8192 token。

```bash
bash examples/dyna_hybrid/scripts/run-qwen35-9B-dyna-hybrid-tp4.sh fixed
bash examples/dyna_hybrid/scripts/run-qwen35-9B-dyna-hybrid-tp4.sh dynamic
```

比对两组时，使用各自的新 `EXP_NAME` 从相同初始模型启动。可观察总耗时、生成吞吐、训练卡利用率和请求延迟。已经派发到常驻引擎的长请求仍可能拖慢批尾。历史 TP1 和 TP4 结果见 [PR 实验记录](https://github.com/redai-studio/Relax/pull/861#experiment-results)。
