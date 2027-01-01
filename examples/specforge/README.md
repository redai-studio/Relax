# SpecForge 离线训练：DSpark 与 DFlash

支持 DeepSeek-V4 DSpark，以及 Qwen3.5-4B、Qwen3.5-9B、Qwen3.5-35B-A3B 和 Kimi K3 DFlash 的离线流程。标准化语料由 `prepare_data` 构建。独立的 SpecForge Ray Job 支持从标准化对话、已渲染数据或已有训练特征开始。

## 训练镜像

从仓库根目录构建 [SpecForge 镜像](docker/Dockerfile)。将 `RELAX_DEV_IMAGE` 设为与目标 GPU 匹配的 [Relax CUDA dev 镜像](../../docker/README.md)，将 `SPECFORGE_IMAGE` 设为新镜像的标签。构建会在父镜像上安装 [SpecForge 67fea1af](https://github.com/sgl-project/SpecForge/tree/67fea1af2e8b49fbb8b5a3884e1b4628d972df9c) 和 [Relax 补丁](docker/67fea1a.patch)，运行 DSpark、DFlash2 的 CPU 模型测试并检查依赖。升级父镜像时需核对补丁中的 SGLang、Transformers 和 Torch 版本约束。

```bash
docker build --build-arg RELAX_DEV_IMAGE="$RELAX_DEV_IMAGE" -t "$SPECFORGE_IMAGE" examples/specforge/docker
```

在目标 GPU 上执行下面的命令，检查 Relax 运行环境、RMSNorm、草稿模型前反向和两步 DSpark 离线训练。Ray 各节点和 QS 训练任务都使用同一份 SpecForge 镜像，提交作业时将 Relax 仓库设为工作目录。

```bash
docker run --rm --gpus device=0 --shm-size=2g "$SPECFORGE_IMAGE" python /opt/relax/specforge-checks/check_gpu_imports.py
```

## 从标准化对话启动一个 Ray Job

在现有 `specforge_workflow` YAML 中加入下面两个片段，保留模型、draft、训练等原有设置。 `data.hidden_states_path` 指定共享文件系统上的特征输出目录。首次使用时应指定新目录。下面以单副本 Qwen DFlash 为例。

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

也可以将这两个片段保存为同结构的 JSON，给现有训练脚本追加 `--specforge-data-plan /shared/data/data-plan.json --hidden-states-path /shared/run/hidden_states`。 `capture.context_length` 是完整输入的上限，设置为 `null` 时从渲染后的数据推导。示例 driver 按实际发布的特征长度设置 `data.max_length`。

- 标准化对话含 `regen` 时，示例先生成回答，再用完整对话采集 hidden states，最后启动 draft 训练。
- 已有带 `text/loss_spans/tokens` 的预格式化 JSONL 时，省略 `data_preparation.regen` 即可直接采集。
- 已有特征目录时，省略 `data_preparation`，使用原有训练配置。
- 中断后用相同的输入、模型版本和输出目录，并设置 `data_preparation.resume: true` 复用生成账本。匹配的完整特征也会复用。恢复训练进度仍使用 `training.resume_from`。

两个数据阶段各自申请、释放 GPU。capture 每个副本使用单节点纯 TP，`capture.num_replicas` 控制副本数量。运行目录下的 `regen/regen_state/report.json` 记录生成结果，`features.json` 记录最终样本数与训练长度。每个 capture 分片在 Ray 日志中汇总 prefill 耗时、临时分块字节数、分块等待及读取耗时、最终特征写入耗时。prefill 耗时包含服务端写分块的时间。

## 启动入口

使用 `--no-trust-remote-code` 或设置 `target.trust_remote_code: false` 后，数据准备和训练均禁用模型目录中的自定义代码。DeepSeek-V4 重生成依赖快照中的 Python 编码器，禁用后会直接报错。使用已有的渲染数据或特征可跳过该编码步骤。

从仓库根目录提交自定义配方。先将 `RAY_JOB_ADDRESS` 设为集群的 Ray Jobs HTTP 地址，在对应 recipe 中填写各节点可见的目标模型、特征和输出目录。

```bash
ray job submit --address "$RAY_JOB_ADDRESS" --working-dir . \
  --runtime-env-json '{"env_vars":{"RAY_JOB_STOP_WAIT_TIME_S":"65"}}' \
  -- python3 -m examples.specforge.train --config examples/specforge/configs/recipes/qwen3.5-9b-dflash-offline.yaml
```

模型脚本会自动设置至少 65 秒的停止宽限期。QS 的 `stage=speculative` 通过适配器将同一入口与生成的配置一起提交。driver 按配置执行数据阶段，通过 Ray 放置每个节点的 torchrun，rank 直接调用已安装的 SpecForge。所有模型的 draft JSON 统一放在 `configs/draft_models/`，工作流 YAML 放在 `configs/recipes/`。

训练进程日志位于 `control/logs/`，checkpoint 指针为 `<run-id>-latest`，导出位于 `artifacts/`。精确续训需要保持本次训练使用的 draft 配置路径与内容不变。新任务会将 Ray 上传包内的模型 JSON 固定在共享 run 的 `configs/` 下。

## Kimi K3 DFlash

使用 [Kimi K3 配置](configs/recipes/kimi-k3-dflash-offline.yaml)，将 `target.model_path` 指向带有完整 tokenizer 和 Python 编码器的 K3 HF 目录。当前支持 K3 纯文本、单节点纯 TP 采集。请先筛选出无需图片、附件或缺失历史就能独立理解的对话。K3.1 DSA 未接入。

对于已筛选的单轮数据，可用 `prepare_data --input-format alpaca --input-key query --label-key label` 标准化。若 `label` 是空字符串，保留该字段作为待生成的 assistant 轮次，并在 recipe 的 `specforge_workflow` 下增加以下配置。

```yaml
data_preparation:
  source: /shared/data/kimi-canonical.jsonl
  target_revision: checkpoint-revision
  enable_thinking: false
  regen:
    server: {tp_size: 8}
    sampling: {max_length: 4096, max_new_tokens: 512}
```

请为每个 checkpoint 设置唯一的 `target_revision`。生成时直接使用 XTML 编码的提示词 ID 和 SGLang 返回的 `output_ids`，只监督生成的后缀。正常结束使用 `<|end_of_msg|>`，达到长度上限时保留实际返回的 token。已有 token 数据可省略 `regen`，每行提供字符串 `id`、等长的 `input_ids` 与 0/1 `loss_mask`、总长度 `tokens` 和掩码之和 `supervised_tokens`。 K3 不接受仅含 `text/loss_spans` 的输入。

[Draft 配置](configs/draft_models/kimi-k3-dflash.json) 采用 [Kimi-K3-DFlash](https://huggingface.co/modal-labs/Kimi-K3-DFlash/blob/main/config.json) 的六层滑窗结构和 16 token block。采集层编号为 `[19, 37, 54, 66, 78, 90]`，通过 SGLang 的 K3 原生接口直接传入。每条样本保留完整上下文，辅助特征形状为 `[1, L, 43008]`。默认从随机初始化开始训练 draft，冻结目标模型的词嵌入和输出头。

## Qwen DFlash

Qwen 使用同一固定版 SpecForge 和 SGLang **1.0.0**。4B 和 35B-A3B 的 Draft JSON 来自原版 [官方配置](https://github.com/sgl-project/SpecForge/tree/e8b4ea768128ab7e992de44adeec1377318b4fed/configs)。 9B 基于官方 4B 配置，调整 `hidden_size=4096`、`intermediate_size=12288` 和 `tie_word_embeddings=false`，保留 5 层 full attention、block size 16 和相同采集层。这里只支持离线、纯文本数据；Qwen3.5 的 target 保留原有多模态外层，采集文本路径。不包含在线训练或 RL rollout 加速。

| `DFLASH_MODEL`    | Target 目录名     | Draft 层数 | Target 采集层     | Mask token |
| ----------------- | ----------------- | ---------- | ----------------- | ---------- |
| `qwen3.5-4b`      | `Qwen3.5-4B`      | 5          | 1, 8, 15, 22, 29  | 248070     |
| `qwen3.5-9b`      | `Qwen3.5-9B`      | 5          | 1, 8, 15, 22, 29  | 248070     |
| `qwen3.5-35b-a3b` | `Qwen3.5-35B-A3B` | 8          | 1, 10, 19, 28, 37 | 248070     |

每个模型都有 `configs/draft_models/<DFLASH_MODEL>-dflash.json` 和对应的 `examples/specforge/configs/recipes/<DFLASH_MODEL>-dflash-offline.yaml`。采集层与 mask 从 JSON 读取；Qwen3.5 的训练 embedding key 是 `model.language_model.embed_tokens.weight`， head 均为 `lm_head.weight`。配置会校验 target 文本 hidden size、vocab、层数，以及采集层顺序。Draft 深度与采集层数量可以不同。 Qwen3.5-4B 是 dense target，文本部分有 32 层、hidden size 2560、vocab 248320。其 embedding 与 lm_head 共享权重，SpecForge 会读取 target 的 `tie_word_embeddings`，无需在 checkpoint 中补造独立的 `lm_head.weight`。9B 同样是 32 层 dense target， hidden size 为 4096、vocab 为 248320，embedding 与 lm_head 不共享权重，checkpoint 必须提供上述两个 tensor。训练时两者冻结，当前 SpecForge 在各 FSDP rank 上各保留一份，BF16 合计约 3.79 GiB，规划显存时还需计入 draft、优化器和激活。 Draft 使用全 attention 的 `DFlashDraftModel`；target 的混合 attention 由现有 SGLang 实现处理。Draft 的 `model_type=qwen3` 描述 draft 架构，4B/9B target 为 `qwen3_5`。 Target 元数据参照官方 [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json)、 [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/config.json)、 [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json) 配置。

从原始数据开始时，先运行下文的 `prepare_data`，再按本文开头的示例配置 `data_preparation`。每个 target 使用独立的特征目录。Qwen3.5-9B 的辅助特征为 `[1, L, 20480]`，最终 hidden state 为 `[1, L, 4096]`；单条 4096-token BF16 记录仅这两项约占 192 MiB。

DFlash 全 attention 保留完整 prompt、轮次间隔和原始位置。复用现有四 tensor 记录，DFlash 实际读取 `input_ids/loss_mask/hidden_states`，暂时保留 `target_last_hidden_states` 以兼容公共采集代码。训练 `--max-length` 必须覆盖完整记录长度。不要将不同模型、采集层或语料的记录混入同一个特征目录。切换 target 模型时可以复用 canonical 对话语料，但必须重新 tokenize 并采集 target 特征，使用新的实验目录；不同 target 的 draft checkpoint 不能作为完整续训点。

在训练节点先检查现有包可以导入。设置 `RAY_JOB_ADDRESS` 后提交 Ray 任务。以下脚本默认 8 卡、每节点 8 进程，通过 `DRAFT_GPUS` / `DFLASH_GPUS_PER_NODE` 修改；这些是示例参数，需匹配实际资源。

```bash
python -c 'import specforge.data.preprocessing; import specforge.modeling.auto'
export MODEL_DIR=/shared/models DATA_DIR=/shared/features SAVE_DIR=/shared/checkpoints
bash examples/specforge/scripts/run-qwen3.5-4b-dflash-offline.sh
```

每个型号都有独立的启动脚本，脚本中直接指定对应的 YAML 和模型目录，并提交 Ray Job。

| 模型            | 启动脚本                                                           |
| --------------- | ------------------------------------------------------------------ |
| Qwen3.5-4B      | `examples/specforge/scripts/run-qwen3.5-4b-dflash-offline.sh`      |
| Qwen3.5-9B      | `examples/specforge/scripts/run-qwen3.5-9b-dflash-offline.sh`      |
| Qwen3.5-35B-A3B | `examples/specforge/scripts/run-qwen3.5-35b-a3b-dflash-offline.sh` |

也可以用通用入口 `run-qwen-dflash-offline.sh`，它根据 `DFLASH_MODEL` 调用上表中的脚本，默认选择 Qwen3.5-4B。 `MODEL_DIR`、`DATA_DIR`、`SAVE_DIR` 指向共享路径。脚本读取 `$MODEL_DIR/<模型名>` 和 `$DATA_DIR/<预设>/data`，在 `$SAVE_DIR/$EXP_NAME` 保存 checkpoint。设置 `RAY_NO_WAIT=1` 可异步提交，训练日志在 `control/logs/`，QS 可通过配置的 JSONL 跟踪 loss 等指标。

- **首次训练**：`draft.init=random`，跳过 DSpark 的 target-copy initializer；冻结 target embedding/head，训练 DFlash drafter。默认 `flex_attention`，可选 `sdpa/eager`，显式关闭可选 Liger kernels。
- **完整续训**：脚本自动使用同一实验的 `<EXP_NAME>-latest`；也可设置 `RESUME_FROM`。保持实验名、模型/配置路径、数据、拓扑和训练参数不变，由 SpecForge 恢复完整训练状态并执行 resume contract 校验。新实验应更换 `EXP_NAME`。`RESUME_FROM=""` 禁用自动续训，不应在已有实验目录中用于无意覆盖训练进度。
- **权重 warm start**：新实验中传 `--draft-checkpoint <HF Draft目录>`；它与 `--resume-from` 互斥，不恢复 optimizer/scheduler/RNG。`--draft-config` 必须与 checkpoint 的层数、注意力布局、采集层和 mask 匹配；混合 `sliding_attention` / `full_attention` 布局需保留原 `layer_types`、`use_sliding_window=true` 和正整数 `sliding_window`，不能套用默认全局注意力配方。混合布局不允许通过层数覆盖隐式调整； capture 仍保留完整上下文，训练时由 SpecForge 逐层应用滑窗或全局注意力掩码。
- **导出**：训练完成后默认从当前实验 `-latest` 导出到 `artifacts/hf`。 `--stages export` 可仅导出现有实验。`--export-format sglang` 同样调用 HF exporter，再校验配置并去掉动态 `auto_map`，输出到 `artifacts/sglang`；不调用仅支持 EAGLE 的上游 `export --to sglang`。这只是 Draft artifact，不包含 target 权重或 rollout 接线。 SGLang 实际加载和解码效果仍须 GPU 验收。

## DeepSeek-V4 DSpark 运行入口

按[训练镜像](#训练镜像)中的步骤完成 GPU 验证。

使用模型脚本提交 DSpark 训练。

```bash
MODEL_DIR=/shared/models HIDDEN_STATES_PATH=/shared/features \
EXP_DIR=/shared/experiments/dspark RESUME_FROM="" DRAFT_INIT=from_target \
bash examples/specforge/scripts/run-deepseek-v4-dspark-offline.sh
```

示例从 `$MODEL_DIR/DeepSeek-V4-Flash-0731` 加载目标模型，从 `$HIDDEN_STATES_PATH/data` 读取特征。可在命令末尾覆盖 recipe 参数。`DRAFT_GPUS` 决定总 GPU 数， `DSPARK_GPUS_PER_NODE` 决定每个节点的进程数；默认均为 8。已有同名 latest 时自动续训，显式设置 `RESUME_FROM=""` 可开始新训练。 `from_official` 从官方已训练 drafter 开始，适合基线验证；训练新模型请选择 `from_target` 或 `random`，并使用独立的输出目录。

也可以编辑 YAML 模板后提交。显式设置 `DSPARK_CONFIG` 时，YAML 替代脚本中的工作流参数；未设置 `DRAFT_GPUS` 时会从 YAML 拓扑推导总 GPU 数。

```bash
DSPARK_CONFIG=<修改后的offline.yaml> \
bash examples/specforge/scripts/run-deepseek-v4-dspark-offline.sh
```

训练阶段按 `topology.nnodes × nproc_per_node` 申请 GPU，Ray 为每个节点放置一个独占所需 GPU 的 launcher。主节点负责 rendezvous 和初始化，所有节点完成训练后仅导出一次。

## 语料与特征

`prepare_data` 复用 Relax SFT 的行转换入口，将 Alpaca、ShareGPT、OpenAI-chat 转换为 `CanonicalSample` 的 JSONL 表示（`messages`、`tools`、`metadata`，另保留样本 `id`）。字段以 `relax/engine/sft/dataset/sample.py` 为准，包含工具调用、关联 ID、reasoning 和逐消息 `learn`；元数据沿用 SFT 的 `source_dataset`、`row_index` 规则。准备阶段不加载模型 tokenizer。每个重生成事件只监督一次新回答，各模型的对齐方式如下。

- Qwen 复用 Relax SFT 的 Jinja 模板和 token 掩码，只保留与生成后缀重叠的区间。模板在 EOS 后附加的换行不参与训练。
- DeepSeek V4 使用快照中的 `encoding/encoding_dsv4.py` 编码和解析 DSML。完整回合重新编码后必须与提示词和生成文本的拼接一致，才监督包含 EOS 的生成后缀。
- Kimi K3 使用原生 XTML token ID，直接拼接输入与输出，并将输入掩码置零。

```bash
python -m examples.specforge.prepare_data \
  --input-format openai-chat --data-path <原始.jsonl> --output-file <规范化.jsonl>
```

| 格式        | 复用的 SFT 逻辑                                                                                                                                                                  |
| ----------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Alpaca      | 默认将 `instruction` 与非空 `input` 用两个换行拼成 prompt，`output` 作为 label，然后走 SFT prompt/label 分支。自定义 `--input-key` 时直接使用该列；`--label-key` 可覆盖 output。 |
| ShareGPT    | `conversations` 通过 SFT `conversation_key_map` 转换；预设映射 `from/value`、`human/gpt`，以及工具数据的 `function_call/observation` → `tool_call/tool_response`。               |
| OpenAI-chat | 包括标准 OpenAI messages、Relax 扩展消息和序列化的 `CanonicalSample`，统一走 SFT 完整 messages 分支。                                                                            |

可用 `--input-key`、`--tool-key`、`--metadata-key`、`--id-key` 指定列， `--conversation-key-map` 使用 SFT 同款 JSON 字段/角色映射，`--system-prompt` 指定系统提示文本。 Alpaca 的 label 按 SFT 规则监督，`history` 支持 `[user, assistant]` 文本对，`system` 在未传 `--system-prompt` 时作为系统提示；ShareGPT 也支持行级 `system`。逐轮 `learn` 或工具调用的完整对话使用 `openai-chat`。行级 `learn`、`reasoning_content` 不会自动附到 Alpaca 的 label 上。

Relax 扩展的 `tool_call` 将 content 中的 JSON `name/arguments` 转为 assistant 工具调用，保留 `content.id` 或消息上的 `tool_call_id/id`；`tool_response` 转为 tool，保留关联 ID 和 name。连续调用只在 `learn` 相同且没有额外逐消息字段需要保留时合并。 `function_call` 在 Relax 中是允许普通文本的独立角色，不能当成 `tool_call` JSON 解析；其内容在 prepare 保持原样，capture 为模型将这个 assistant 类角色映射为 assistant。标准 OpenAI assistant 工具调用允许省略 content 或使用 null；旧 OpenAI 的 assistant `function_call` 字段和 `function` 结果角色由 SpecForge 在调用共享 SFT 入口前转换。 SpecForge 将 OpenAI 消息的整数 `weight: 0/1` 映射为不监督/监督；与非 null 的显式 `learn` 冲突时报错。`learn: null`（包括 Parquet 为缺失字段补出的 null）按角色默认值处理。 assistant 的 `refusal` 字段和 refusal content part 转为普通文本；同时存在且内容不同的非空 `content` 与 `refusal` 会报错，避免丢失正文。

prepare 保留原始调用 ID、参数的字符串/对象形式、文本块列表、工具 schema 和 metadata，不生成 ID，也不增加独立于 SFT 的配对校验。工具 schema 可以是列表或 JSON 编码的列表。 `learn` 的默认值和转换规则与 SFT 一致，数据中请使用 JSON 布尔值；assistant、function_call 默认参与监督，其他角色默认不参与。capture 支持这两类 assistant 监督，其他角色显式 `learn=true` 会报错。文本块拼接、工具 schema/参数的模型适配只作用于 capture 的副本。无 ID 工具结果按输入顺序渲染；完整 ID 支持按调用顺序排列，无法可靠排序的混合 ID 会报错。当前 capture 只支持纯文本和文本工具结果。

输入必须显式提供路径和格式，支持 JSON 对象/数组、JSONL、Parquet 及包含这些文件的目录。目录按文件路径排序，跨文件使用连续的源行索引；输出必须位于输入目录之外，避免重跑时读入自身产物。`--sample-size` 限制读取的非空源样本数，坏行也计入限制。默认遇到坏样本报错；`--on-error skip` 跳过坏行并记录原因。写入前会校验 capture 的基础输入契约，空 messages 和非文本 content 也遵循该错误策略。 `--split-eval` 按 ID 的稳定哈希划分约 5% 样本到 `<输出名>_test.jsonl`，相同 ID 不跨集合。重复执行会重新生成输出；转换失败时保留已有文件。不再提供 `--dataset`、预设下载器或按数据集名称分流，所有数据都经过同一个转换入口。

QS raw 任务先执行 `prepare_data`，再把规范 JSONL 交给同一个示例 driver。重生成后使用字符区间 `loss_spans` 或 Kimi K3 的原生 `loss_mask` 对齐监督 token，并校验 token 数、上下文长度和连续监督区间。详见[中文指南](../../docs/zh/guide/specforge-regeneration.md)和[英文指南](../../docs/en/guide/specforge-regeneration.md)。

## 模块与职责

| 示例文件                               | 职责                                                                                   |
| -------------------------------------- | -------------------------------------------------------------------------------------- |
| `train.py`、`config.py`、`workflow.py` | 解析配置、连接 Ray、选择阶段并管理运行目录锁及停止信号                                 |
| `prepare_data.py`、`data/pipeline.py`  | 标准化语料，编排可选的重生成及特征采集                                                 |
| `data/capture/feature_store.py`        | 校验、复用和原子发布训练特征                                                           |
| `data/regen/`                          | 构造生成事件，管理请求、重试与生成账本                                                 |
| `relax_adapter/`                       | 对接 Relax SFT 与 SGLang 引擎，管理各阶段的 Ray 放置和回收                             |
| `training/`                            | 初始化 draft，生成各节点的训练配置，通过 torchrun 启动 SpecForge rank，导出 checkpoint |
| `training/dspark_v4/`                  | DeepSeek-V4 官方权重初始化、格式转换和 bundle                                          |

在 SpecForge 训练镜像中，从仓库根目录运行 CPU 测试。对于目标分支为 `main` 或 `release/*` 的 PR，如果修改了 `examples/specforge/` 或 `tests/cpu/examples/specforge/`，[Unit Tests 工作流](../../.github/workflows/unittest.yml) 的 CPU 任务会基于 Relax 的 CUDA 13 Hopper 镜像构建独立的 SpecForge 镜像，并在其中运行同一套测试。手动触发该工作流时，勾选 `specforge` 也可以运行这一步。

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest -q -ra tests/cpu/examples/specforge
```
