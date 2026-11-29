# SpecForge 离线训练：DSpark 与 Qwen DFlash

支持 DeepSeek-V4 DSpark，以及 Qwen3.5-4B、Qwen3.5-9B、Qwen3.5-35B-A3B DFlash 的
离线流程：语料准备、特征采集、初始化、训练、续训与导出。训练使用已安装的 SpecForge 包和
`specforge` 命令；Relax 负责资源放置与任务生命周期。

## 目录与入口

```text
examples/specforge/
├── prepare_data/            原始数据转 canonical JSONL；__main__.py 为 CLI
├── regen/                   目标回复重生成、身份续跑与生成区间掩码
├── capture/                 CPU 预检、SGLang 服务、特征采集与落盘
├── train/                   初始化、训练、续训与导出
│   ├── __main__.py          python -m examples.specforge.train（standalone）
│   ├── cli.py               standalone 参数与生命周期
│   ├── build_offline_config.py  DSpark 配置 factory
│   ├── build_dflash_config.py   DFlash 配置 factory
│   ├── config_builder.py    SpecForge 配置生成
│   ├── schema.py            工作流配置 schema
│   ├── offline_backend.py   Relax draft backend
│   ├── workflow.py          初始化、训练与导出流程
│   ├── runner.py            SpecForge 子进程管理
│   ├── scripts/             DFlash 训练启动脚本
│   └── vendor/              DSpark 初始化与官方权重导出工具
├── common/                  跨阶段共享的纯数据/配置逻辑
│   ├── corpus.py            语料格式与字段规范
│   ├── rendering.py         模型模板/encoder 与监督区间投影
│   ├── jinja_supervision.py  Jinja 监督区间追踪
│   └── draft_config.py      Draft 配置与模型兼容性校验
└── configs/                 共享 Draft JSON 与离线训练 YAML，保持原路径
```

prepare、regen、capture 的 `python -m examples.specforge.<阶段>` 命令保持不变。
采集服务使用 `python -m examples.specforge.capture.server`。
训练仍通过 `relax.entrypoints.train`、`train.build_*_config.build_config` 和
`train.offline_backend.create_backend` 接入 Ray；`python -m examples.specforge.train`
是单独的 standalone 入口，不能代替 Ray 多节点调度。

旧顶层 Python 模块、`capture_server`、`train_offline`、`scripts/` 与 `vendor/` 保留为
兼容入口，内部实现只维护新路径。新工厂和兼容工厂都提供 `add_arguments` 与 `build_config`。
调用方的源码能力检查须读取实际实现（`prepare_data/cli.py`、`train/build_offline_config.py`），
不能通过检查兼容文件里的 `add_argument` 判断能力。QS adaptor 支持新旧两种布局。

`configs/` 与运行产物布局保持不变，包括任务内 draft 快照、`control/logs/`、
`<run-id>-latest` 和 `artifacts/`；exact resume 仍校验原配置路径及原始字节。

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
`configs/<DFLASH_MODEL>-dflash-offline.yaml`。采集层与 mask 从 JSON 读取；Qwen3.5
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

先按下文「语料与特征」运行 `prepare_data`。以 Qwen3.5-4B 为例，设置模型和数据根目录：

```bash
export MODEL_DIR=<共享模型根目录>
export DATA_DIR=<共享数据根目录>
export SAVE_DIR=<持久化checkpoint根目录>
export DFLASH_MODEL=qwen3.5-4b
MODEL_NAME=Qwen3.5-4B
DRAFT_CONFIG="examples/specforge/configs/${DFLASH_MODEL}-dflash.json"
```

使用 9B 时，将 `DFLASH_MODEL` 改为 `qwen3.5-9b`、`MODEL_NAME` 改为 `Qwen3.5-9B`，
再设置 `DRAFT_CONFIG`。以下采集命令会使用独立的 9B 特征目录；训练时选择对应的
`run-qwen3.5-9b-dflash-offline.sh`。9B 的辅助特征为 `[1, L, 20480]`，最终 hidden
state 为 `[1, L, 4096]`；单条 4096-token BF16 记录仅这两项约占 192 MiB。

CPU 渲染检查不加载模型权重；模板使用 target tokenizer 自带的 Jinja。
`--template-kwargs` 可显式传递模型的 thinking 选项。

```bash
python -m examples.specforge.capture \
  --target-model-path "${MODEL_DIR}/${MODEL_NAME}" \
  --data-path "${DATA_DIR}/canonical.jsonl" --renderer hf-jinja \
  --validate-only --num-samples 8
```

先在有 GPU 的节点启动专用采集服务，`TP_SIZE` 按可用 GPU 和模型内存设置；
采集只支持 pure TP。服务与客户端必须看到同一个 inflight 目录：

```bash
python -m examples.specforge.capture.server \
  --model-path "${MODEL_DIR}/${MODEL_NAME}" --draft-model-config "${DRAFT_CONFIG}" \
  --capture-dir "${DATA_DIR}/${DFLASH_MODEL}/inflight" \
  --tp-size "${TP_SIZE}" --max-length 4096 --prefill-tokens 4096 \
  --max-running-requests 1 --host 127.0.0.1 --port 31000
```

在另一终端采集（以下 URL 对应客户端与服务同节点的情形）：

```bash
python -m examples.specforge.capture \
  --target-model-path "${MODEL_DIR}/${MODEL_NAME}" --draft-model-config "${DRAFT_CONFIG}" \
  --data-path "${DATA_DIR}/canonical.jsonl" --renderer hf-jinja \
  --output-path "${DATA_DIR}/${DFLASH_MODEL}/data" \
  --capture-dir "${DATA_DIR}/${DFLASH_MODEL}/inflight" \
  --server-url http://127.0.0.1:31000 --batch-size 1 --max-length 4096
```

也支持客户端 `--in-process --tp-size ...`。DFlash 全 attention 保留完整 prompt、
轮次间隔和原始位置，不使用 DSpark 的 sliding-window 压缩；长上下文会增加磁盘和训练
显存成本。复用现有四 tensor 记录，DFlash 实际读取 `input_ids/loss_mask/hidden_states`，
暂时保留 `target_last_hidden_states` 以兼容公共采集代码。训练 `--max-length` 必须覆盖
完整记录长度。不要将不同模型、采集层或语料的记录混入同一个特征目录。
切换 target 模型时可以复用 canonical 对话语料，但必须重新 tokenize 并采集
target 特征，使用新的实验目录；不同 target 的 draft checkpoint 不能作为完整续训点。

在训练节点先检查现有包可以导入，再提交 Ray 任务。以下脚本默认 8 卡、每节点 8 进程，
通过 `DRAFT_GPUS` / `DFLASH_GPUS_PER_NODE` 修改；这些是示例参数，需匹配实际资源。

```bash
python -c 'import specforge.data.preprocessing; import specforge.modeling.auto'
export RAY_JOB_ADDRESS=<Ray-Jobs-HTTP-地址>
bash scripts/entrypoint/ray-job.sh examples/specforge/train/scripts/run-qwen3.5-4b-dflash-offline.sh
```

各模型分别使用独立脚本，按 DSpark 脚本的 `CKPT_ARGS`、`MODEL_ARGS`、`DATA_ARGS`、
`PERF_ARGS`、`TRAIN_ARGS`、`OPTIMIZER_ARGS`、`MISC_ARGS` 和 `DRAFT_ARGS` 分组编辑参数：

| 模型            | 启动脚本                                                                 |
| --------------- | ------------------------------------------------------------------------ |
| Qwen3.5-4B      | `examples/specforge/train/scripts/run-qwen3.5-4b-dflash-offline.sh`      |
| Qwen3.5-9B      | `examples/specforge/train/scripts/run-qwen3.5-9b-dflash-offline.sh`      |
| Qwen3.5-35B-A3B | `examples/specforge/train/scripts/run-qwen3.5-35b-a3b-dflash-offline.sh` |

独立脚本直接指定模型，不读取 `DFLASH_MODEL`。原 `run-qwen-dflash-offline.sh` 保留为
兼容入口，按 `DFLASH_MODEL` 转到对应脚本；未设置时选择 Qwen3.5-4B。

这些脚本复用 `train.offline_backend.create_backend`，使用独立的
`train.build_dflash_config.build_config` factory；不改变 Controller、Service 或 Launcher。
默认阻塞并跟随日志；设置 `RAY_NO_WAIT=1` 才非阻塞。`MODEL_DIR`、`DATA_DIR`、`SAVE_DIR`
以及 Draft JSON 路径必须在 driver/训练节点可访问。YAML 也可编辑后交给
`python -m examples.specforge.train --config <yaml>`，多节点直接启动规则见下文。
`RAY_JOB_ADDRESS` 专用于 HTTP 提交；不要把 HTTP URL 写入 Ray Core 使用的 `RAY_ADDRESS`。

`PROJECT_NAME` 默认 `Relax/specforge/dflash-offline`，`EXP_NAME` 默认
`<模型>-dflash-<卡数>xgpu-offline`。Checkpoint 固定保存到 `${SAVE_DIR}/${EXP_NAME}`，
每 100 optimizer steps 保存，最多保留 2 个；默认 1 epoch、batch 1、累积 4。
ClearML task 名和脚本日志含本次时间，checkpoint 路径不含时间。
具体训练输出另见 `<输出目录>/control/logs/`。
脚本沿用 Relax 的监控参数，但 draft-only 模式不启动 metrics service，也不会自动把
SpecForge loss/accuracy 接到 ClearML；训练诊断以 SpecForge 子进程日志为准。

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

CPU 回归覆盖各模型的真实 SpecForge 配置/launch plan、分块采集与完整上下文、配置冲突、
4B 共享权重和 9B 独立权重加载、续训参数传递，以及小型 DFlash 的更新、optimizer 恢复后继续更新、
真实 HF 导出和重载。
它不替代完整模型采集、FSDP 多卡训练、断点续训或多节点 Ray 验证。

```bash
python -m pytest -q tests/cpu/examples/test_specforge_dflash.py
```

## DeepSeek-V4 DSpark 运行入口

Hopper（SM90）和 Blackwell（SM100/SM103）分别提供 CUDA 12.9 和 CUDA 13.0 的 `dev` 镜像构建目标，均包含训练所需的 SpecForge 补丁。构建命令和单卡验收步骤见 [Docker 构建指南](../../docker/README.md#dspark-training-images)。

推荐通过 Relax 的独立 `draft` 角色提交：

```bash
MODEL_DIR=<target模型目录> HIDDEN_STATES_PATH=<特征目录> \
EXP_DIR=<共享输出目录> RESUME_FROM="" DRAFT_INIT=from_target \
bash scripts/entrypoint/ray-job.sh scripts/training/dspark/run-deepseek-v4-dspark-offline.sh
```

先按照实际数据与硬件修改启动脚本中分组的参数。`DRAFT_GPUS` 决定总 GPU 数，
`DSPARK_GPUS_PER_NODE` 决定每个节点的进程数；默认分别为 32 和 8。
脚本默认设置精确续训路径；首次训练需设置 `RESUME_FROM=""`。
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

无需 Ray 时可以直接启动同一工作流：

```bash
python -m examples.specforge.train \
  --config <修改后的offline.yaml>
```

直接 CLI 的多节点启动需要设置 `topology.master_addr`，并在每个节点分别启动，
通过 `--node-rank` 指定不同的 rank；只有节点 0 执行初始化和导出。
模板中的相对路径相对于启动时的工作目录，使用共享存储时应改为实际绝对路径。

## 语料与特征

`prepare_data.py` 复用 Relax SFT 的行转换入口，将 Alpaca、ShareGPT、OpenAI-chat
转换为 `CanonicalSample` 的 JSONL 表示（`messages`、`tools`、`metadata`，另保留样本 `id`）。
字段以 `relax/engine/sft/dataset/sample.py` 为准，包含工具调用、关联 ID、reasoning 和
逐消息 `learn`；元数据沿用 SFT 的 `source_dataset`、`row_index` 规则。
准备阶段不加载模型 tokenizer；`capture/client.py` 使用模型 Jinja 或 DSv4 encoding 渲染。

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

`prepare_data` 是唯一的原始格式转换入口。capture 只接受它生成的规范数据（含样本 id、
metadata 和逐消息显式 learn），不猜测 Alpaca/ShareGPT/OpenAI-chat 格式，不重复执行
`normalize_row`。未准备的原始数据会提示先运行 prepare_data。
qsflowadaptor 也调用该入口：prepare → CPU capture 渲染 → GPU capture --preformatted。
CPU 和 GPU 分别渲染与采集；GPU 阶段读取已有文本，不再次渲染。

先用 CPU 验证少量样本，无需 draft 配置或采集服务器：

```bash
python -m examples.specforge.capture \
  --target-model-path <target模型目录> --data-path <规范化.jsonl> \
  --renderer deepseek-v4-encoding --validate-only --num-samples 8 \
  --rendered-output <审计语料.jsonl>
```

`deepseek-v4-encoding` 默认读取模型目录的 `encoding/encoding_dsv4.py`，可用
`--encoding-path` 覆盖。默认 `--thinking-mode thinking`、`--reasoning-effort low`，
保留历史 reasoning；`--drop-thinking` 仅允许删除不参与监督的历史 reasoning。
内嵌 `<think>…</think>` 被适配为 `reasoning_content`；冲突或会丢弃待监督 reasoning 的
设置报错。适配器逐字符对照 reference `encode_messages`，以完整对话的输出片段计算
监督区间，排除角色头和前置 thinking scaffold，监督 reasoning 正文、关闭标签、答案、
工具调用及 EOS。

`--renderer hf-jinja`（默认）使用模型 tokenizer 的模板及 Relax SFT 补丁，不再使用
SpecForge 的简化模板注册表。`--template-kwargs '{"preserve_thinking":true}'` 可传递
模型模板选项。有 `{% generation %}` 的模板按源消息关联 `learn`，并校验追踪区间后
文本不变；无法唯一关联源消息的生成块会报错。依赖文本标记识别监督位置的 Jinja
模板会拒绝源数据中的字面控制 token，
避免把 user 内容误标为 assistant；DSv4 此类数据可使用 encoding 后端。

两个后端均先在 CPU 上流式渲染到临时 JSONL，再复用已有批量分词与采集流程。
`--rendered-output` 可保留 `text/loss_spans/tokens/supervised_tokens` 供检查；
`loss_spans` 是字符区间。无连续监督 token 的样本会计数并跳过，全部无效时报错。
默认按实际渲染结果推导最大长度；显式 `--max-length` 小于样本长度时报错，不隐式截断。
正常采集会在特征目录保存 `render_manifest.json`，记录后端、源码或模板哈希、选项和统计。

```bash
python -m examples.specforge.capture \
  --target-model-path <target模型目录> --data-path <规范化.jsonl> \
  --renderer deepseek-v4-encoding \
  --output-path <特征目录> --draft-model-config <draft.json> \
  --server-url <采集服务器URL> --batch-size 8
```

已有预格式化语料仍用 `--preformatted` 读取。`scripts/prepare_dsv4_corpus.py` 现在是
OpenAI-chat 规范化别名；新输出使用普通 capture 输入模式。旧脚本的 tokenizer、长度和
进程渲染参数会提示迁移，防止将新 messages 输出误当成旧的预格式化文本。

先通过采集服务器入口的 `--help` 设置模型和资源并启动服务器。特征层必须与
Draft JSON 的 `dflash_config.target_layer_ids` 一致。训练的 `data.max_length`
需要覆盖实际特征记录的长度；它与采集请求的 context length 含义不同。

## 在采集前重生成目标回复

`python -m examples.specforge.regen` 接收 `prepare_data` 的 canonical JSONL，支持
`--profile qwen-dflash` 与 `--profile deepseek-v4-dspark`。每个原本 `learn=true` 的
assistant 独立使用原始历史生成当前轮，历史全部设为 `learn=false`。由薄 `RegenManager` 复用
`MultiEngineManager` / `SGLangEngine` 自动启动目标，跳过 Router/DCS，并调用原生
`/generate`；本地构造模型前缀，并验证完整生成与采集模板一致。

```bash
CUDA_VISIBLE_DEVICES=0 \
python -m examples.specforge.regen \
  --sglang-tp-size 1 \
  --profile qwen-dflash \
  --target-model-path "$TARGET_MODEL" --model-revision "$TARGET_REVISION" \
  --data-path "$DATA_DIR/canonical.jsonl" --output-dir "$DATA_DIR/regen-train" \
  --reasoning save \
  --max-new-tokens 4096 --max-length 32768

python -m examples.specforge.capture \
  --target-model-path "$TARGET_MODEL" \
  --data-path "$DATA_DIR/regen-train/canonical_regen.jsonl" --preformatted \
  --output-path "$FEATURE_DIR" --draft-model-config "$DRAFT_CONFIG" \
  --server-url "$CAPTURE_SERVER"
```

变量分别指向目标模型快照、不可变 checkpoint 版本、数据目录、特征目录、draft 配置和专用
capture 服务。重生成不再接受 `--server-url` 或 `--served-model-path`。默认启动独立本地 Ray；
连接已有集群使用 `--ray-address`。DSv4 将 profile 改为 `deepseek-v4-dspark`，按资源设置 TP、
可见 GPU 和 MoE 后端；默认读取模型目录的 `encoding/encoding_dsv4.py`，reasoning effort 为 `high`。
`--sglang-nnodes` 可指定单个目标引擎的节点数，必须能整除总 TP，多节点须连接已有 Ray 集群。

续跑在原命令上加 `--resume`；需要重试请求错误时再加 `--retry-errors`。状态按源数据集、
样本 ID、目标轮次及配置指纹保存，输入行重排不会重复生成成功样本；修改源内容或配置须新建
输出目录。先在 prepare 阶段划分 train/eval，再分别重生成。
服务故障会停止本次运行并回收资源，未完成事件可直接 `--resume`；已完成的续跑不会启动目标模型。

主输出 `<输入名>_regen.jsonl` 保存精确生成区间的监督掩码，独立 CLI 和 adaptor 使用同一规则。
省略 `--output-dir` 时，主输出和 `regen_state/` 都放在输入目录；显式设置时，两者都放在指定目录。
上述命令的主输出为 `$DATA_DIR/regen-train/canonical_regen.jsonl`，状态位于
`$DATA_DIR/regen-train/regen_state/`，其中 `dataset.jsonl` 保留 canonical 审计数据。
旧根目录或 `state/` 账本通过 `--resume` 自动迁入 `regen_state/`，成功事件不重复生成。
采集使用主输出 `*_regen.jsonl` 的 `--preformatted` 模式，以排除 prompt 内已填充的 thinking 前缀和 EOS 后的
模板换行。截断、空回复、工具调用目标及新生成的工具调用单独记录；支持保留工具历史并生成
工具结果后的文本回答。完整参数、结果文件和恢复说明见
[中文指南](../../docs/zh/guide/specforge-regeneration.md) / [English guide](../../docs/en/guide/specforge-regeneration.md)。

## 模块与职责

| 层         | 文件                                                       | 职责                                           |
| ---------- | ---------------------------------------------------------- | ---------------------------------------------- |
| Relax 框架 | `relax/core/draft_backend.py`、`relax/components/draft.py` | 后端协议、factory 注入、服务状态与清理         |
| 离线适配   | `offline_backend.py`                                       | Ray 节点放置、阶段协调、错误节点记录与集群清理 |
| 节点工作流 | `workflow.py`                                              | 校验、初始化、plan、训练、导出                 |
| 子进程     | `runner.py`                                                | SpecForge CLI、日志与进程组停止                |
| 配置       | `schema.py`、`config_builder.py`、`draft_config.py`        | 严格校验、SpecForge 字段映射、模型兼容性       |
| 配置生成   | `build_offline_config.py`                                  | 分组 CLI 转工作流，生成稳定 Draft 配置快照     |
| 采集       | `capture*.py`                                              | 请求采集、forward 行映射、分块落盘与读取       |
| 模型转换   | `vendor/`                                                  | Target 初始化与官方权重布局导出                |

`SpecForgeWorkflow.prepare()` 校验配置、按需初始化并执行 `specforge train --plan`。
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

当前 `schema.py` 中的 online 传输配置保留为扩展契约。在线部署映射仅在 online
分支延迟加载；本次暂存评审不包含 online 消费、生产或权重发布实现，也不包含
QAT 实验实现。离线流程不依赖这些模块。其他算法的特征协议、初始化、损失和导出
应在各自适配器中实现；当前 DSpark 的 schema 与采集字段仍具有模型专用语义。

## 验证

CPU 测试覆盖配置、阶段失败与清理、启动脚本和采集数据契约。涉及 SpecForge
真实 Config/resolve_run 的测试需要实际训练版本；未安装时会显式跳过。
完整训练、FSDP 多节点和 SGLang 加载需要 GPU 环境，CPU 测试不能替代这些验证。

可选的真实 DSv4 CPU 回归测试（不加载模型权重）：

```bash
SPECFORGE_TEST_MODEL_PATH=<DSv4模型目录> python -m pytest -q \
  tests/cpu/examples/test_specforge_corpus.py tests/cpu/examples/test_specforge_encoding.py
```
