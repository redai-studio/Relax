# SpecForge 数据重生成

在数据准备与离线特征采集之间运行 `python -m examples.specforge.regen`，可用目标模型的回复替换待监督的 assistant 回复。命令通过 Relax 共用的 Ray/SGLang 引擎流程自动启动并管理目标模型。`qwen-dflash` 使用本地 Qwen tokenizer 模板，`deepseek-v4-dspark` 使用目标快照的官方 DeepSeek-V4 编码器。两者均在本地构造 token 前缀并调用 SGLang 原生 `/generate`，无需 OpenAI SDK 或服务端 reasoning parser。

每个待监督的 assistant 轮次独立生成。原始历史保持固定，历史消息全部设为 `learn=false`，只有新回复设为 `learn=true`。后续事件使用原始历史，不使用之前重生成的回复；每条输出在当前回复处结束。

## 准备数据和目标模型

在 Relax 仓库根目录、现有训练环境中执行下列命令，Ray、SGLang 及其算子依赖须支持目标模型与 GPU。将 `TARGET_MODEL` 设置为模型/tokenizer 本地快照的绝对路径，将 `TARGET_REVISION` 设置为不可变的 checkpoint 版本或内容标识。版本标识只用于记录，不会下载模型或校验权重内容；修改快照后应使用新的版本标识和输出目录。

设置 `DATA_DIR`、`CAPTURE_SERVER`、`DRAFT_CONFIG` 和 `FEATURE_DIR`，分别指向数据目录、后续特征采集使用的专用服务、匹配的 draft 配置和特征输出目录。`CAPTURE_SERVER` 必须含 `http://` 或 `https://`，且不附加 API 路径。重生成无需另起服务：旧 regen 命令应删除 `--server-url`、`--served-model-path`，改为填写 `--sglang-tp-size`。采集阶段仍使用独立的 capture 服务。

先使用现有入口规范化原始数据：

```bash
python -m examples.specforge.prepare_data \
  --input-format openai-chat \
  --data-path "$DATA_DIR/raw.jsonl" \
  --output-file "$DATA_DIR/canonical.jsonl" \
  --split-eval
```

按实际数据选择 `alpaca` 或 `sharegpt`。源样本应有稳定 ID，可通过 `--id-key` 指定字段；每个 `(metadata.source_dataset, id)` 组合必须唯一。在重生成前划分源对话，避免同一对话的不同轮次进入 train 和 eval。分别对 `canonical.jsonl`、`canonical_test.jsonl` 运行重生成，并使用不同输出目录。

## 生成 Qwen DFlash 数据

使用 Qwen3.5-9B 时，将 target 指向本地 `Qwen3.5-9B` 快照，并为后续采集设置
`DRAFT_CONFIG=examples/specforge/configs/qwen3.5-9b-dflash.json`。该配方基于
SpecForge 官方 4B 配置：5 层 full-attention draft、block size 16、mask token ID
248070，target 采集层为 `[1, 8, 15, 22, 29]`；hidden size 为 4096，intermediate
size 为 12288，target 的 embedding/head 使用独立权重。重生成使用 target 自带的
tokenizer 和 chat template。

9B 的生成输出和特征目录应与其他模型分开。使用训练脚本
`examples/specforge/train/scripts/run-qwen3.5-9b-dflash-offline.sh` 时，将 `FEATURE_DIR`
设为 `${DATA_DIR}/qwen3.5-9b/data`。该脚本默认训练长度为 4096，因此重生成和采集
重生成可设置 `--max-length 4096 --max-new-tokens auto`、采集设置 `--max-length 4096`，或增大训练长度以覆盖完整记录；下方通用示例使用
最多新增 32768 token。9B 配方保留完整上下文特征，权重 warm start 需要匹配的 5 层
draft checkpoint。

以下示例使用一张可见 GPU、TP=1。将 `TARGET_MODEL` 指向 DFlash 对应的 Qwen 快照，确保显存足以容纳模型、上下文和并发请求。较大的模型可以配置更多可见 GPU 和相应的 TP。

```bash
CUDA_VISIBLE_DEVICES=0 \
python -m examples.specforge.regen \
  --sglang-tp-size 1 \
  --profile qwen-dflash \
  --target-model-path "$TARGET_MODEL" \
  --model-revision "$TARGET_REVISION" \
  --data-path "$DATA_DIR/canonical.jsonl" \
  --output-dir "$DATA_DIR/regen-train" \
  --reasoning save \
  --max-new-tokens 32768
```

Qwen 默认删除历史 reasoning，但保留历史可见回答。`--history-reasoning preserve` 同时开启本地模板的 `preserve_thinking`。`--reasoning disable` 选择模型的非思考模板模式，要求输出不含 reasoning；模型模板必须支持所选模式。与 profile 冲突的逐行模板覆盖参数会报错。

## 生成 DeepSeek-V4 DSpark 数据

以下示例申请单机八张 GPU。`deepseek-v4-dspark` 默认使用 `marlin`，`qwen-dflash` 默认使用 `auto`。需要使用与后端兼容的模型权重及 GPU/算子环境；显式传入 `--sglang-moe-runner-backend` 可覆盖默认值，包括显式选择 `auto`。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
python -m examples.specforge.regen \
  --sglang-tp-size 8 \
  --profile deepseek-v4-dspark \
  --target-model-path "$TARGET_MODEL" \
  --model-revision "$TARGET_REVISION" \
  --data-path "$DATA_DIR/canonical.jsonl" \
  --output-dir "$DATA_DIR/regen-train" \
  --reasoning save --reasoning-effort high \
  --max-new-tokens 32768
```

该 profile 从目标快照加载 `encoding/encoding_dsv4.py`，可通过 `--encoding-path` 指向同一模型的其他编码器副本。文件必须提供 capture 所需编码 API，以及 `eos_token` 和 `parse_message_from_completion_text`；其哈希计入运行身份。reasoning effort 默认 `high`，也支持 `max`。DSv4 默认保留历史 reasoning；`--history-reasoning drop` 只显式移除历史 reasoning 字段，不删除 developer 消息，与官方编码器范围更广的 `drop_thinking` 转换不同。

两个 profile 的 `save` 模式都要求非空 `reasoning_content` 和可见答案。历史中内嵌的 `<think>…</think>` 先转为结构化 reasoning，再应用历史保留策略；`disable` 模式要求没有生成 reasoning。不支持多模态内容。历史工具调用和文本工具结果会保留，可以重生成工具结果后的文本回答。工具调用目标、新生成的工具调用及不支持的轮次边界会写入 `skipped.jsonl`。工具不会被执行，也不会在改写调用后沿用旧结果。

## 托管目标服务

`RegenManager` 复用 `MultiEngineManager` 和 `SGLangEngine`，启动一个或多个加载真实 checkpoint 权重的目标引擎副本，跳过 Router 与 DCS 注册，再通过 HTTP 直接发送有并发限制的生成请求。输出目录锁、全部输入和续跑身份校验均在资源申请前完成。已经完成的续跑或全部跳过的数据不会启动 Ray 或加载模型。

默认的 `--ray-address local` 启动独立本地 Ray runtime，即使环境中的 `RAY_ADDRESS` 指向其他集群也不会自动连接。`CUDA_VISIBLE_DEVICES` 控制该本地 runtime 可用的 GPU。每个引擎 actor 完整申请所在节点 bundle 的 GPU，由 Ray 设置设备可见性。任务结束后释放本次引擎和 placement group；连接已有集群时只断开本次客户端，不停止集群或其他任务。应在新的 Python 进程中调用 regen，不要嵌入已经连接 Ray 的进程。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--sglang-tp-size` | 必填 | 每个目标副本的总 tensor parallel 大小 |
| `--sglang-nnodes` | `1` | 每个目标副本使用的节点数，必须能整除 TP |
| `--sglang-num-replicas` | `1` | 独立推理副本数；1–3333，实际受集群 GPU/CPU 与节点拓扑限制 |
| `--ray-address` | `local` | 独立本地 Ray runtime，或已有集群地址，例如 `auto` |
| `--sglang-startup-timeout` | `1800` | 启动预算，单位秒；等待 GPU 资源、端口和引擎就绪时检查 |
| `--sglang-shutdown-timeout` | `30` | 清理时等待每个 SGLang 服务及其 worker 退出的秒数 |
| `--sglang-mem-fraction-static` | `0.85` | 模型权重及 KV cache 的静态显存比例 |
| `--sglang-chunked-prefill-size` | `4096` | 每个 prefill chunk 的 token 数 |
| `--sglang-moe-runner-backend` | DeepSeek-V4：`marlin`；Qwen：`auto` | SGLang MoE 算子后端，显式值优先 |

每个服务默认使用模型上下文长度；独立 CLI 显式设置 `--max-length` 时才覆盖，PP 和 DP 固定为 1，TP 还需满足模型结构要求。`--concurrency` 是整个副本池的总请求数，必须至少等于副本数；每副本请求上限为总并发除以副本数向上取整。例如已有双节点集群可配置 `--ray-address "$RAY_ADDRESS" --sglang-nnodes 2 --sglang-tp-size 16`，在两个不同节点分别申请八张 GPU 和一个 CPU。多节点模式不能使用 `--ray-address local`。各 worker 必须具有相同的 Relax/SGLang 环境，并在 `TARGET_MODEL` 路径提供相同快照；driver 需能访问主节点引擎的 HTTP 地址，worker 之间也需网络互通。数据文件和 SQLite 保留在 driver。Ray 连接与 runtime 引导使用 Ray 自身的连接超时，返回后会继续检查 regen 的启动总期限。

启动失败、运行中引擎故障、Ctrl+C 和 SIGTERM 都会触发本次服务、actor 与 placement group 的清理；模型加载过程中也可取消。共享引擎清理逻辑终止本次拥有的 SGLang 进程组，覆盖 follower 节点及主进程退出后的残留 worker。运行中不自动重建引擎：修复资源或模型问题后使用 `--resume` 续跑。Ray 会将引擎启动日志转发到当前命令，资源申请或就绪超时时应检查这些日志。宿主机故障或操作系统中的不可中断进程可能阻止即时清理。

启动端口在 20000–29999 范围内随机选择有界窗口进行探测，同一运行的各副本使用互不重叠的窗口和独立 TP rendezvous 地址。探测不会保留 socket，其他进程仍可能在启动前抢占端口。执行预热或缓存操作前，命令会验证模型信息接口只接受本次运行的 API key，并拒绝匿名访问；发现冲突服务时启动失败，解决冲突后可使用 `--resume` 重试。清理异常会与原始故障一起记录，不会覆盖原始故障。

## 使用现有 Ray 集群的多个副本

显式传 `--ray-address auto`（已有集群节点内）或 GCS 地址 `host:6379`。不要把
`ray job submit --address` 使用的 Dashboard HTTP URL 传给 regen 的 Ray Core 连接。
以八张 GPU、模型可单卡运行为例，在原命令中设置：

```bash
--ray-address auto --sglang-tp-size 1 --sglang-num-replicas 8 --concurrency 32
```

这会启动八个独立引擎，每个最多四个并发请求。TP=8、两节点各八卡时，可使用
`--sglang-nnodes 1 --sglang-num-replicas 2 --concurrency 8`；模型必须跨两节点时用
TP=16、nnodes=2、replicas=1。总 GPU 数是 replicas × TP，不会因增加 concurrency
自动增加副本。资源不足或节点形状不可调度时明确失败，资源占用等待受 startup timeout 限制。

每个副本有独立 placement group，跨节点副本在组内使用不同节点；多副本跨节点时预先规划
各组节点组合，避免后续副本被资源碎片卡住。每个副本的请求 worker 从同一个 driver 账本
动态领取事件，快速副本自然多处理数据。所有副本使用同一生成身份和单写 SQLite；不要启动
多个 regen 进程共同写一个 output-dir。副本数和并发不参与样本身份，可以在恢复时调整。

任何副本故障都会终止本阶段，保留成功事件供 resume 使用。所有 shutdown RPC 先提交，
整个副本池共用 shutdown timeout + 10 秒的等待预算；随后回收 actors、删除各 placement
group 并最多等待 10 秒确认释放。连接已有集群时不停止集群或其他作业。
通过 Ray Jobs 提交时，runtime env 中的 `RAY_JOB_STOP_WAIT_TIME_S` 应至少设置为
shutdown timeout + 45 秒，让 JobSupervisor 的停止宽限覆盖清理。QS 适配器自动设置此值。

## 采样与容量

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--temperature` | `0` | 生成温度，按目标部署场景设置 |
| `--top-p` / `--top-k` | `1.0` / `-1` | Nucleus 与 top-k 采样；`-1` 禁用 top-k |
| `--repetition-penalty` | `1.0` | SGLang 原生 repetition penalty |
| `--presence-penalty` | `0.0` | 独立的 presence penalty |
| `--seed` | `42` | 用于派生稳定的逐事件采样种子 |
| `--max-new-tokens` | `32768` | 每次回复最多新增的 token 数，包含思考，不扣除输入长度；旧 `auto` 模式需显式设置 `--max-length` |
| `--max-length` | `auto` | 默认使用模型上下文；独立 CLI 仍可显式指定总长度预算 |
| `--concurrency` | `4` | 所有副本的总并发请求数，必须至少等于副本数 |
| `--request-timeout` | `600` | HTTP 超时，单位为秒 |
| `--max-attempts` | `3` | 可重试传输/HTTP 错误的最大请求次数 |

请求数受并发限制，成功结果完成后即持久化。种子使请求身份可复现，但不能保证不同服务配置下的生成逐位相同。

tokenizer 必须为 fast tokenizer。默认每条回复最多新增 32768 token；输入长度不从生成预算中扣除。服务默认使用模型上下文，禁止自动截断输入或缩小预算；超过实际窗口的请求由引擎拒绝，原始原因写入 errors.jsonl。独立 CLI 仍支持显式 `--max-length` 总预算及配套 `--max-new-tokens auto`，此时保留原有 8-token 余量。

`finish_reason=length` 的非空回复保留为实际 `prompt + completion` 文本和生成区间，不要求思考闭合或最终答案，不补 EOS/结束标记；审计记录标记 `truncated=true`。`regen_state/dataset.jsonl` 中的截断回复 content 保存原始 completion，仅作审计，capture 必须使用主输出的 preformatted 文本。正常结束的回复仍执行原来的结构解析和模板一致性校验。服务返回的 prompt token 数和本地输入前缀必须一致，两类输出都至少需要两个连续监督 token。

## 续跑与检查结果

`--output-dir` 可省略，默认使用输入文件所在目录；显式传入时，该目录同时承载生成数据和 `regen_state/`。恢复时保持相同输入和输出位置，在同一命令上加 `--resume`：成功和跳过事件保持原状，未完成事件按身份重试。需要重试已记录的请求或验证错误时，同时加 `--retry-errors`。HTTP 408/409/425/429、5xx 和传输错误会进行有限次数的重试，其他 HTTP 错误立即记录。服务退出或可重试请求耗尽次数后，任务以失败状态退出，不发布完成报告；中断事件使用 `--resume` 重试，成功事件不重复生成。

SQLite 账本是恢复依据，保存于所选输出目录的 `regen_state/`。一个进程独占运行目录和主输出文件的锁；同一输入可以通过不同 output-dir 隔离多模型结果。一个输出目录的 `regen_state/` 只对应一个数据运行，不同输入或配置应使用各自的输出目录。文件系统必须支持 SQLite 事务和 POSIX 文件锁。中断后应整体保留 `regen_state/`，包括 `state.sqlite3` 及其 SQLite 恢复文件。

续跑允许输入行重排，但拒绝重复身份、修改内容、增删源样本或更改生成/tokenizer/encoder 配置。这些变更应使用新目录。Ray 地址、并发数、超时和服务拓扑不参与样本身份；需要比较数值结果时，应保持 TP 与算子设置一致。最终输出始终按首次运行的源样本和轮次顺序排列，不受完成顺序影响。

manifest 版本升级为 2，防止恢复旧策略下已经跳过的截断回复。旧账本须沿用旧版程序恢复，或新建输出目录；修改生成预算同样需要新目录。

| 文件 | 用途 |
| --- | --- |
| `<输出目录>/regen_state/dataset.jsonl` | 成功的 canonical 消息、显式 `learn` 和来源 metadata |
| `<输出目录>/<输入名>_regen.jsonl` | 供 capture 使用的文本、精确生成区间 `loss_spans` 和 token 统计 |
| `<输出目录>/regen_state/errors.jsonl` | 请求或验证错误及尝试次数 |
| `<输出目录>/regen_state/skipped.jsonl` | 不支持的目标、异常回复及无有效监督的输出 |
| `<输出目录>/regen_state/manifest.json` | 目标、采样、tokenizer 与 renderer 身份 |
| `<输出目录>/regen_state/report.json` | 源数据和事件计数、完成状态，成功时含输出绝对路径和 SHA256，最后发布 |
| `<输出目录>/regen_state/state.sqlite3` | 持久化源样本及事件账本 |

上表的输出目录为 `--output-dir` 的值，省略时为输入文件所在目录。例如：

| 输入 | output-dir | capture 输入 | 状态目录 |
| --- | --- | --- | --- |
| `/data/train_prepared.jsonl` | 未设置 | `/data/train_prepared_regen.jsonl` | `/data/regen_state/` |
| `/data/train_prepared.jsonl` | `/runs/regen` | `/runs/regen/train_prepared_regen.jsonl` | `/runs/regen/regen_state/` |

主输出始终使用 `<输入名>_regen.jsonl`。独立 CLI 和 adaptor 使用同一命名规则，输出保持 capture 所需的 text/loss_spans/tokens 格式；不再在 output-dir 根目录导出 dataset/rendered 文件。仅在无 error 且至少一条 success 时原子发布 capture 输入；失败或全跳过不会覆盖已有文件。写入使用临时文件并原子替换，不会暴露半写文件；替换完成后才写报告，发布中断可从账本重新导出，不加载目标模型。

旧版 output-dir 根目录或 `state/` 下的账本可用原命令加 `--resume` 恢复：持有旧文件锁并完成 SQLite journal 恢复后，账本和已知导出迁入 `regen_state/`，再向所选输出目录发布主文件，不改变样本身份、不重复生成成功样本。根目录、state/、regen_state/ 中多处同时存在账本时拒绝恢复，避免合并不同运行。

同一输入可以分别指定多个 output-dir，保留不同模型的主输出及状态。若不设置 output-dir，同目录的输入共用 `regen_state/`；它不是按文件名自动划分的多个账本。旧版输入旁的主文件不自动删除，新版 capture 应读取新输出位置。

统计单位为生成事件：多轮源对话可产生多个事件，没有待监督 assistant 的源样本产生一条跳过记录。有剩余错误或没有任何成功样本时，退出码为 `2`；即使退出码为零，也应在训练前检查跳过和错误分布。恢复工作开始时会移除旧报告；中断运行必须完成后才重新发布导出文件。

错误和跳过记录保留来源身份、拒绝原因、尝试次数，以及可用时已解析的生成响应，便于检查被拒绝的 reasoning 或不完整回复，而不将其收入训练集。

旧版账本使用原程序恢复或新建输出目录。启动或引擎故障返回非零退出码；Ctrl+C、SIGTERM 在清理后分别返回 `130`、`143`。账本始终保留，只有完整结束的运行才重新发布输出 JSONL 与报告。

## 采集重生成数据

使用所选输出目录的 `*_regen.jsonl` 接入现有 `--preformatted` 路径。该文件的监督掩码排除了 prompt 中已提供的 thinking 前缀和 EOS 后仅由模板添加的空白。重新渲染 `regen_state/dataset.jsonl` 会保留逐消息监督，但不会保留这一精确生成边界掩码。

先进行 CPU 检查：

```bash
python -m examples.specforge.capture \
  --target-model-path "$TARGET_MODEL" \
  --data-path "$DATA_DIR/regen-train/canonical_regen.jsonl" \
  --preformatted --validate-only
```

然后使用专用采集服务和对应的 draft 配置采集特征：

```bash
python -m examples.specforge.capture \
  --target-model-path "$TARGET_MODEL" \
  --data-path "$DATA_DIR/regen-train/canonical_regen.jsonl" --preformatted \
  --output-path "$FEATURE_DIR" --draft-model-config "$DRAFT_CONFIG" \
  --server-url "$CAPTURE_SERVER"
```

将现有离线训练配置的 `data.hidden_states_path` 指向生成的特征目录。不同 target/draft 配置使用独立特征目录，训练侧 `data.max_length` 需覆盖保存的记录。DSpark 除所选层特征外仍需目标模型最终 hidden state，回复重生成不能替代特征采集。
