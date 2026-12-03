# SpecForge 离线训练：DSpark 与 Qwen DFlash

支持 DeepSeek-V4 DSpark，以及 Qwen3.5-4B、Qwen3.5-9B、Qwen3.5-35B-A3B DFlash 的
离线流程。标准化语料由 `prepare_data` 构建。Relax 的独立 draft 作业支持从标准化对话、已渲染数据或已有训练特征开始。

## 从标准化对话启动一个 Relax 作业

在现有 `specforge_workflow` YAML 中加入下面两个片段，保留模型、draft、训练等原有设置。
`data.hidden_states_path` 指定共享文件系统上的特征输出目录。首次使用时应指定新目录。
下面以单副本 Qwen DFlash 为例。

```yaml
data_preparation:
  source: /shared/data/chat_prepared.jsonl
  target_revision: model-snapshot-v1
  regen:
    server: {tp_size: 1}
    sampling: {max_new_tokens: 512, temperature: 0.0}
capture:
  aux_layer_ids: [1, 8, 15, 22, 29]
  tp_size: 1
  batch_size: 2
```

也可以将这两个片段保存为同结构的 JSON，给现有训练脚本追加
`--specforge-data-plan /shared/data/data-plan.json --hidden-states-path /shared/run/hidden_states`。
`capture.context_length` 是完整输入的上限，设置为 `null` 时从渲染后的数据推导。
主流程按实际发布的特征长度设置 `data.max_length`。

- 标准化对话含 `regen` 时，Relax 先生成回答，再用完整对话采集 hidden states，最后启动 draft 训练。
- 已有带 `text/loss_spans/tokens` 的预格式化 JSONL 时，省略 `data_preparation.regen` 即可直接采集。
- 已有特征目录时，省略 `data_preparation`，使用原有训练配置。
- 中断后用相同的输入、模型版本和输出目录，并设置 `data_preparation.resume: true` 复用生成账本。匹配的完整特征也会复用。恢复训练进度仍使用 `training.resume_from`。

两个数据阶段各自申请、释放 GPU。capture 每个副本使用单节点纯 TP，`capture.num_replicas` 控制副本数量。
运行目录下的 `regen/regen_state/report.json` 记录生成结果，`features.json` 记录最终样本数与训练长度。

## 目录与入口

| 任务             | 位置或命令                                                                                                 |
| ---------------- | ---------------------------------------------------------------------------------------------------------- |
| 转换原始语料     | `python -m examples.specforge.prepare_data`                                                                |
| 重生成与采集     | Relax driver 根据 `specforge_workflow.data_preparation` 配置执行 |
| 训练、续训、导出 | `python -m relax.entrypoints.train`，提交脚本位于 `scripts/training/dspark/` 和 `scripts/training/dflash/` |
| 工作流配置       | `configs/specforge/*.yaml`，架构 JSON 保存在 `examples/specforge/configs/`                                 |

数据阶段的共享实现位于 `relax/backends/specforge/data/`。Relax driver 调用这些接口执行再生、渲染和采集。

训练使用已安装的 SpecForge Python 包。Relax 负责 GPU 放置、torchrun 的 rank 进程、停止与失败传播。
训练进程日志位于 `control/logs/`，checkpoint 指针为 `<run-id>-latest`，导出位于 `artifacts/`。
精确续训使用原 draft 配置的绝对路径及原始字节。

## Qwen DFlash

适配基于 SpecForge **0.2.0 / e8b4ea768128ab7e992de44adeec1377318b4fed** 和
SGLang **0.5.21**。4B 和 35B-A3B 的 Draft JSON 来自该版本的
[官方配置](https://github.com/sgl-project/SpecForge/tree/e8b4ea768128ab7e992de44adeec1377318b4fed/configs)。
9B 基于官方 4B 配置，调整 `hidden_size=4096`、`intermediate_size=12288` 和
`tie_word_embeddings=false`，保留 5 层 full attention、block size 16 和相同采集层。
这里只支持离线、纯文本数据；Qwen3.5 的 target 保留原有多模态外层，采集文本路径。
不包含在线训练或 RL rollout 加速。

| `DFLASH_MODEL`    | Target 目录名     | Draft 层数 | Target 采集层     | Mask token |
| ----------------- | ----------------- | ---------- | ----------------- | ---------- |
| `qwen3.5-4b`      | `Qwen3.5-4B`      | 5          | 1, 8, 15, 22, 29  | 248070     |
| `qwen3.5-9b`      | `Qwen3.5-9B`      | 5          | 1, 8, 15, 22, 29  | 248070     |
| `qwen3.5-35b-a3b` | `Qwen3.5-35B-A3B` | 8          | 1, 10, 19, 28, 37 | 248070     |

每个模型都有 `configs/<DFLASH_MODEL>-dflash.json` 和对应的
`configs/specforge/<DFLASH_MODEL>-dflash-offline.yaml`。采集层与 mask 从 JSON 读取；Qwen3.5
的训练 embedding key 是 `model.language_model.embed_tokens.weight`，
head 均为 `lm_head.weight`。配置会校验 target 文本
hidden size、vocab、层数，以及采集层顺序。Draft 深度与采集层数量可以不同。
Qwen3.5-4B 是 dense target，文本部分有 32 层、hidden size 2560、vocab 248320。
其 embedding 与 lm_head 共享权重，SpecForge 会读取 target 的 `tie_word_embeddings`，
无需在 checkpoint 中补造独立的 `lm_head.weight`。9B 同样是 32 层 dense target，
hidden size 为 4096、vocab 为 248320，embedding 与 lm_head 不共享权重，checkpoint
必须提供上述两个 tensor。训练时两者冻结，当前 SpecForge 在各 FSDP rank 上各保留
一份，BF16 合计约 3.79 GiB，规划显存时还需计入 draft、优化器和激活。
Draft 使用全 attention 的 `DFlashDraftModel`；target 的混合 attention 由现有 SGLang
实现处理。Draft 的 `model_type=qwen3` 描述 draft 架构，4B/9B target 为 `qwen3_5`。
Target 元数据参照官方 [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json)、
[Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/config.json)、
[Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json) 配置。

从原始数据开始时，先运行下文的 `prepare_data`，再按本文开头的示例配置 `data_preparation`。
每个 target 使用独立的特征目录。Qwen3.5-9B 的辅助特征为 `[1, L, 20480]`，
最终 hidden state 为 `[1, L, 4096]`；单条 4096-token BF16 记录仅这两项约占 192 MiB。

DFlash 全 attention 保留完整 prompt、轮次间隔和原始位置。复用现有四 tensor 记录，DFlash 实际读取 `input_ids/loss_mask/hidden_states`，
暂时保留 `target_last_hidden_states` 以兼容公共采集代码。训练 `--max-length` 必须覆盖
完整记录长度。不要将不同模型、采集层或语料的记录混入同一个特征目录。
切换 target 模型时可以复用 canonical 对话语料，但必须重新 tokenize 并采集
target 特征，使用新的实验目录；不同 target 的 draft checkpoint 不能作为完整续训点。

在训练节点先检查现有包可以导入，再提交 Ray 任务。以下脚本默认 8 卡、每节点 8 进程，
通过 `DRAFT_GPUS` / `DFLASH_GPUS_PER_NODE` 修改；这些是示例参数，需匹配实际资源。

```bash
python -c 'import specforge.data.preprocessing; import specforge.modeling.auto'
export RAY_JOB_ADDRESS=<Ray-Jobs-HTTP-地址>
bash scripts/entrypoint/ray-job.sh scripts/training/dflash/run-qwen3.5-4b-dflash-offline.sh
```

各模型分别使用独立脚本，按 DSpark 脚本的 `CKPT_ARGS`、`MODEL_ARGS`、`DATA_ARGS`、
`PERF_ARGS`、`TRAIN_ARGS`、`OPTIMIZER_ARGS`、`MISC_ARGS` 和 `DRAFT_ARGS` 分组编辑参数：

| 模型            | 启动脚本                                                        |
| --------------- | --------------------------------------------------------------- |
| Qwen3.5-4B      | `scripts/training/dflash/run-qwen3.5-4b-dflash-offline.sh`      |
| Qwen3.5-9B      | `scripts/training/dflash/run-qwen3.5-9b-dflash-offline.sh`      |
| Qwen3.5-35B-A3B | `scripts/training/dflash/run-qwen3.5-35b-a3b-dflash-offline.sh` |

独立脚本直接指定模型，不读取 `DFLASH_MODEL`。原 `run-qwen-dflash-offline.sh` 保留为
兼容入口，按 `DFLASH_MODEL` 转到对应脚本；未设置时选择 Qwen3.5-4B。

这些脚本将 DFlash 配置交给 `relax.backends.specforge.build_dflash_config`。默认阻塞并跟随日志；
设置 `RAY_NO_WAIT=1` 可异步提交。`MODEL_DIR`、`DATA_DIR`、`SAVE_DIR` 和 Draft JSON 必须对各训练节点可见。
两种算法也支持下文的 Relax YAML 入口。
`RAY_JOB_ADDRESS` 专用于 HTTP 提交；不要把 HTTP URL 写入 Ray Core 使用的 `RAY_ADDRESS`。

`PROJECT_NAME` 默认 `Relax/specforge/dflash-offline`，`EXP_NAME` 默认
`<模型>-dflash-<卡数>xgpu-offline`。Checkpoint 固定保存到 `${SAVE_DIR}/${EXP_NAME}`，
每 100 optimizer steps 保存，最多保留 2 个；默认 1 epoch、batch 1、累积 4。
ClearML task 名和脚本日志含本次时间，checkpoint 路径不含时间。
具体训练输出另见 `<输出目录>/control/logs/`。
脚本沿用 Relax 的监控参数，但 draft-only 模式不启动 metrics service，也不会自动把
SpecForge loss/accuracy 接到 ClearML；训练诊断见 torchrun 训练日志。

- **首次训练**：`draft.init=random`，跳过 DSpark 的 target-copy initializer；
  冻结 target embedding/head，训练 DFlash drafter。默认 `flex_attention`，可选 `sdpa/eager`，
  显式关闭可选 Liger kernels。
- **完整续训**：脚本自动使用同一实验的 `<EXP_NAME>-latest`；也可设置 `RESUME_FROM`。
  保持实验名、模型/配置路径、数据、拓扑和训练参数不变，由 SpecForge 恢复完整训练状态并
  执行 resume contract 校验。新实验应更换 `EXP_NAME`。`RESUME_FROM=""` 禁用自动续训，
  不应在已有实验目录中用于无意覆盖训练进度。
- **权重 warm start**：新实验中传 `--draft-checkpoint <HF Draft目录>`；
  它与 `--resume-from` 互斥，不恢复 optimizer/scheduler/RNG。`--draft-config` 必须与
  checkpoint 的层数、注意力布局、采集层和 mask 匹配；混合 `sliding_attention` /
  `full_attention` 布局需保留原 `layer_types`、`use_sliding_window=true` 和正整数
  `sliding_window`，不能套用默认全局注意力配方。混合布局不允许通过层数覆盖隐式调整；
  capture 仍保留完整上下文，训练时由 SpecForge 逐层应用滑窗或全局注意力掩码。
- **导出**：训练完成后默认从当前实验 `-latest` 导出到 `artifacts/hf`。
  `--stages export` 可仅导出现有实验。`--export-format sglang` 同样调用 HF exporter，
  再校验配置并去掉动态 `auto_map`，输出到 `artifacts/sglang`；不调用仅支持 EAGLE 的上游
  `export --to sglang`。这只是 Draft artifact，不包含 target 权重或 rollout 接线。
  SGLang 实际加载和解码效果仍须 GPU 验收。

## DeepSeek-V4 DSpark 运行入口

Hopper（SM90）和 Blackwell（SM100/SM103）分别提供 CUDA 12.9 和 CUDA 13.0 的 `dev` 镜像构建目标，均包含训练所需的 SpecForge 补丁。构建命令和单卡验收步骤见 [Docker 构建指南](../../docker/README.md#dspark-training-images)。

推荐通过 Relax 的独立 `draft` 角色提交：

```bash
MODEL_DIR=/shared/models HIDDEN_STATES_PATH=/shared/features \
EXP_DIR=/shared/experiments/dspark RESUME_FROM="" DRAFT_INIT=from_target \
bash scripts/entrypoint/ray-job.sh scripts/training/dspark/run-deepseek-v4-dspark-offline.sh
```

示例从 `$MODEL_DIR/DeepSeek-V4-Flash-0731` 加载目标模型，从 `$HIDDEN_STATES_PATH/data` 读取特征。
先按照实际数据与硬件修改启动脚本中分组的参数。`DRAFT_GPUS` 决定总 GPU 数，
`DSPARK_GPUS_PER_NODE` 决定每个节点的进程数；默认均为 8。
已有同名 latest 时自动续训，显式设置 `RESUME_FROM=""` 可开始新训练。
`from_official` 从官方已训练 drafter 开始，适合基线验证；训练新模型请选择
`from_target` 或 `random`，并使用独立的输出目录。

也可以编辑 YAML 模板后提交。显式设置 `DSPARK_CONFIG` 时，YAML 替代脚本中的
工作流参数；未设置 `DRAFT_GPUS` 时会从 YAML 拓扑推导总 GPU 数。

```bash
DSPARK_CONFIG=<修改后的offline.yaml> \
bash scripts/entrypoint/ray-job.sh scripts/training/dspark/run-deepseek-v4-dspark-offline.sh
```

模型、特征和输出目录必须由提交端、
Ray driver 和各训练节点共同访问。Ray backend 在放置后从实际节点 0 分配
rendezvous 地址与端口，无需填写集群 IP。资源放置使用 Relax 的 `PACK` 策略；
backend 检查实际布局是否等于 `nnodes × nproc_per_node`，碎片化布局会明确报错。

使用自定义 YAML 时，在已连接 Ray 的训练环境中从仓库根目录启动（示例为 1 节点、8 张 GPU）：

```bash
python -m relax.entrypoints.train \
  --resource '{"draft": [1, 8]}' \
  --draft-backend-factory-path relax.backends.specforge.offline_backend.create_backend \
  --custom-config-path <已填写共享绝对路径的工作流.yaml>
```

资源总数应等于 YAML 中的 `nnodes × nproc_per_node`。一次提交覆盖所有节点，节点 0 完成初始化和最终导出。


## 语料与特征

`prepare_data/` 复用 Relax SFT 的行转换入口，将 Alpaca、ShareGPT、OpenAI-chat
转换为 `CanonicalSample` 的 JSONL 表示（`messages`、`tools`、`metadata`，另保留样本 `id`）。
字段以 `relax/engine/sft/dataset/sample.py` 为准，包含工具调用、关联 ID、reasoning 和
逐消息 `learn`；元数据沿用 SFT 的 `source_dataset`、`row_index` 规则。
准备阶段不加载模型 tokenizer。重生成阶段使用目标模型对应的 Jinja 模板或 DSv4 编码器。

```bash
python -m examples.specforge.prepare_data \
  --input-format openai-chat --data-path <原始.jsonl> --output-file <规范化.jsonl>
```

| 格式        | 复用的 SFT 逻辑                                                                                                                                                                  |
| ----------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Alpaca      | 默认将 `instruction` 与非空 `input` 用两个换行拼成 prompt，`output` 作为 label，然后走 SFT prompt/label 分支。自定义 `--input-key` 时直接使用该列；`--label-key` 可覆盖 output。 |
| ShareGPT    | `conversations` 通过 SFT `conversation_key_map` 转换；预设映射 `from/value`、`human/gpt`，以及工具数据的 `function_call/observation` → `tool_call/tool_response`。               |
| OpenAI-chat | 包括标准 OpenAI messages、Relax 扩展消息和序列化的 `CanonicalSample`，统一走 SFT 完整 messages 分支。                                                                            |

可用 `--input-key`、`--tool-key`、`--metadata-key`、`--id-key` 指定列，
`--conversation-key-map` 使用 SFT 同款 JSON 字段/角色映射，`--system-prompt` 指定系统提示文本。
Alpaca 的 label 按 SFT 规则监督，`history` 支持 `[user, assistant]` 文本对，`system` 在未传
`--system-prompt` 时作为系统提示；ShareGPT 也支持行级 `system`。逐轮 `learn` 或工具调用的
完整对话使用 `openai-chat`。行级 `learn`、`reasoning_content` 不会自动附到 Alpaca 的 label 上。

Relax 扩展的 `tool_call` 将 content 中的 JSON `name/arguments` 转为 assistant 工具调用，
保留 `content.id` 或消息上的 `tool_call_id/id`；`tool_response` 转为 tool，保留关联 ID 和 name。
连续调用只在 `learn` 相同且没有额外逐消息字段需要保留时合并。
`function_call` 在 Relax 中是允许普通文本的独立角色，不能当成 `tool_call` JSON 解析；
其内容在 prepare 保持原样，capture 为模型将这个 assistant 类角色映射为 assistant。
标准 OpenAI assistant 工具调用允许省略 content 或使用 null；旧 OpenAI 的 assistant
`function_call` 字段和 `function` 结果角色也由共享 SFT 入口转换。
OpenAI 消息的整数 `weight: 0/1` 映射为不监督/监督；与非 null 的显式 `learn` 冲突时
报错。`learn: null`（包括 Parquet 为缺失字段补出的 null）按角色默认值处理。
assistant 的 `refusal` 字段和 refusal content part 转为普通文本；同时存在且内容不同的
非空 `content` 与 `refusal` 会报错，避免丢失正文。

prepare 保留原始调用 ID、参数的字符串/对象形式、文本块列表、工具 schema 和 metadata，
不生成 ID，也不增加独立于 SFT 的配对校验。工具 schema 可以是列表或 JSON 编码的列表。
`learn` 的默认值和转换规则与 SFT 一致，数据中请使用 JSON 布尔值；assistant、function_call
默认参与监督，其他角色默认不参与。capture 支持这两类 assistant 监督，其他角色显式
`learn=true` 会报错。文本块拼接、工具 schema/参数的模型适配只作用于 capture 的副本。
无 ID 工具结果按输入顺序渲染；完整 ID 支持按调用顺序排列，无法可靠排序的混合 ID 会报错。
当前 capture 只支持纯文本和文本工具结果。

输入必须显式提供路径和格式，支持 JSON 对象/数组、JSONL、Parquet 及包含这些文件的目录。
目录按文件路径排序，跨文件使用连续的源行索引；输出必须位于输入目录之外，避免重跑时读入
自身产物。`--sample-size` 限制读取的非空源样本数，坏行也计入限制。
默认遇到坏样本报错；`--on-error skip` 跳过坏行并记录原因。
写入前会校验 capture 的基础输入契约，空 messages 和非文本 content 也遵循该错误策略。
`--split-eval` 按 ID 的稳定哈希划分约 5% 样本到 `<输出名>_test.jsonl`，相同 ID 不跨集合。
重复执行会重新生成输出；转换失败时保留已有文件。
不再提供 `--dataset`、预设下载器或按数据集名称分流，所有数据都经过同一个转换入口。

QS raw 任务先执行 `prepare_data`，再把规范 JSONL 交给 Relax。主流程在重生成后按字符区间
`loss_spans` 对齐监督 token，并校验 token 数、上下文长度和连续监督区间。
运行参数和恢复流程见[中文指南](../../docs/zh/guide/specforge-regeneration.md)或[英文指南](../../docs/en/guide/specforge-regeneration.md)。

## 模块与职责

| 层             | 文件                                                       | 职责                                                                                |
| -------------- | ---------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| Relax 框架     | `relax/core/draft_backend.py`、`relax/components/draft.py` | 后端协议、factory 注入、服务状态与清理                                              |
| 离线适配       | `relax/backends/specforge/offline_backend.py`              | 节点放置、阶段调度和清理                                                            |
| 节点工作流     | `relax/backends/specforge/workflow.py`                     | 初始化、配置解析、训练和导出                                                        |
| 训练进程       | `relax/backends/specforge/runner.py`、`worker.py`          | torchrun 启动和停止，每个 rank 调用 SpecForge 的 `build_application_run(...).run()` |
| 配置及模型转换 | `relax/backends/specforge/`                                | 配置 factory、模型兼容检查、DSpark 权重初始化和打包                                 |

`SpecForgeWorkflow.prepare()` 在各节点调用 SpecForge 的配置校验和算法解析。
只有 prepare 成功才能训练；错误通过异常返回。`SpecForgeOfflineBackend` 汇总
阶段、错误和失败节点，`Draft` 管理服务状态。backend 的 `stop()` 必须幂等，
prepare 失败、训练失败、正常完成和外部停止都会进入清理。

续训与 warm start 互斥：`training.resume_from` 恢复完整训练状态，
`draft.checkpoint_path` 只提供初始权重。自定义 Draft 深度或 MoE 宽度需要
`draft.init=random`、`export.format=hf`，并使用独立的 run/output 目录；
`from_target` 和官方 bundle 要求与 Target 的对应结构兼容。

HF 导出保留训练后的 Draft；`export.format=official_bundle` 还会将其转换到
官方量化布局并组成服务模型目录。量化导出的精度与 SGLang 加载效果仍需单独验证。

## 后续算法与 online 扩展

通用扩展点保留在 Relax 核心：`DraftTrainerBackend` 协议定义
`prepare/train_forever/stop/get_metrics`，`draft_backend_factory_path` 注入实现。
执行方式由 `--resource` 决定：只有 `draft` 时等待有限任务完成并传播错误；与其他角色
并存时在后台运行，失败时清理资源并记录 DEGRADED。`/metrics` 中的 `profile` 保留为
由资源配置推导的 `standalone` / `auxiliary`。新算法可以提供独立的 schema、配置适配器和 backend
factory，复用角色、资源、生命周期与指标接口，核心层不读取 DSpark 的工作流配置。

内置 SpecForge backend 支持预采集离线特征。

## 验证

从仓库根目录运行 SpecForge 专项 CPU 测试：

```bash
python -m pytest -q tests/cpu/backends/specforge
```
