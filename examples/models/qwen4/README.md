# Qwen4 DAPO Math RL

本分支另提供[逐 bit 图文 RL 对齐配方](#qwen4-bitwise-traininference-alignment)。下文 DAPO 的实机数字来自原配方的历史验收；新增的共享算子和发布版 QSA FP4 往返处理接入后，不能直接沿用这些数字作为本分支的验收结果。BF16 KV 池存储与 QSA 内部 FP4 往返是两个不同概念。

基于 GitHub `redai-studio/Relax` 的文本 RL recipe，先在 16 卡上验收，再做效果对照。参考 [Miles #5141](https://github.com/radixark/miles/pull/5141)，固定参考 head `f17b4cfec4f9a33e3dd4f8a362a8cefb71e815c9`。本目录不包含 SFT 或多模态效果验收。

当前脚本直接加载官方 `qwen4_moe` checkpoint，训练与 rollout 均使用 **BF16 KV**。它不等价于 Miles 默认的 FP4 KV 训练，不能把 smoke 成功报告为已经复现其 95 步效果。原生接入沿用 [Relax #894](https://github.com/redai-studio/Relax/pull/894) 的模型注册和 tokenizer 适配思路，保留本实验的 BF16 数值路径。

Megatron 原生模型注册复用 main 中的 `relax/models/qwen4/bridge.py`（[#892](https://github.com/redai-studio/Relax/pull/892)），本 recipe 不再增加 Megatron 注册补丁。Rollout 仍需要镜像包含本 PR 的 SGLang `v1.0.0.patch` 适配；只更新 Relax Python 代码不足以让旧版 SGLang 识别原生模型。CUDA 12 / CUDA 13 使用同一适配，无需修改源 checkpoint 的 `config.json`。

## 配置与对照

| 项目       | 本 recipe                                                                   | Miles PR 的公开证据                                           |
| ---------- | --------------------------------------------------------------------------- | ------------------------------------------------------------- |
| 模型       | 官方 Qwen4-35B-A3B BF16 权重，40 层、H2048                                  | 预发布权重；作者称公开配置仅版本字段不同，未提供权重 SHA 对照 |
| 算法       | GRPO，per-token loss，R3 开启                                               | Qwen4 launcher 强制 R3                                        |
| 数据与奖励 | 原始 DAPO Math parquet，保留 `Answer:` 提示；`dapo` 的 `score` 返回 +1/-1   | `math` 奖励；完整实验的预处理产物未提供                       |
| 采样       | 每步 16 题 × 8 条；temperature 0.8；response 4096                           | PR 正文报告 16 × 8；launcher 默认 4 题，实际命令覆盖未公开    |
| 更新       | global batch 128；Adam、lr 1e-6；CPU optimizer offload                      | PR 报告 lr 1e-6；启用 CPU optimizer offload                   |
| 长度       | prompt ≤ 2048，response ≤ 4096，context ≤ 6144                              | 已报告 response cap 为 4096                                   |
| 并行       | 2 × 8 卡共卡，TP2 / PP2 / CP1 / EP8 / ETP1；4 个 TP4 / EP4 rollout engine   | 单机 4 × H200，TP1 / EP4；2 个 TP2 rollout engine             |
| PLE        | 只冻结 n-gram 大表，保留 PLE 投影 / norm / conv 的训练；大表留在 owning GPU | 大表是冻结的 CPU tensor；PLE 投影 / norm / conv 继续训练      |
| KV 数值    | 两侧使用旧 Qwen4-Exp 的 BF16 路径                                           | 正式实验两侧 FP4 往返量化；另有双端关闭 FP4 的对照            |
| 步数       | 默认按原始数据集长度运行一轮完整 batch，可用 `NUM_ROLLOUT` 指定步数         | 报告 95 步；launcher 默认 5 步                                |

禁用 MTP、MM replay、dynamic sampling filter 和 TIS；本轮先检查原始 mismatch。冻结 vision、projector 和 QSA indexer，沿用现有 Qwen3.8 的共卡框架路径。模型尺寸脚本与 SFT 共用，RL recipe 显式将 MoE 辅助损失覆盖为 `none / 0.0`。正式效果对照仍需核对 Miles 的完整调用命令和样本顺序，不能只根据 PR 默认脚本声称完全相同。

Rollout 当前配置开启 full decode CUDA Graph，捕获 batch 上限为 64；prefill Graph 保持关闭以兼容 Qwen4 与共卡 offload。每个 engine 的请求上限和 Mamba state 数均为 64，KV 池按 `mem_fraction_static=0.65` 自动定容，不再手动限制为 65,536 tokens。每轮仍生成 128 条回答，4 个 engine 通常各分到约 32 条，64 是上限而非固定批次。此前通过的 3 步使用 eager decode 和每 engine 16 条上限；新版需实测 Graph 命中、KV 容量、R3 数值和共卡权重更新后才能报告收益。

`SGLANG_TIMEOUT_KEEP_ALIVE` 默认设为 `60`，可用同名环境变量覆盖。脚本把它写入 Ray runtime env，并通过 `RELAX_PROPAGATE_ENV_VARS` 传到 engine。它控制 HTTP 空闲连接的保留秒数，不是生成请求超时，也不能据此认定 router 连接故障已修复。Router patch 同时保留完整的请求错误链，便于区分连接、传输和服务端错误。

## 模型与数据

三个根目录通过 `MODEL_DIR`、`DATA_DIR`、`SAVE_DIR` 指定。`MODEL_DIR` 直接指向官方原始模型目录，`DATA_DIR` 指向包含 `dapo-math-17k.parquet` 的目录，`SAVE_DIR` 使用持久化共享盘。直接读取原始 parquet，无需运行数据准备脚本或生成 JSONL。

训练入口沿用公共参数解析、Megatron checkpoint 校验和数据指纹检查，不再额外执行模型专属 preflight。原生 tokenizer、SGLang config 和 processor 的加载兼容性由回归测试覆盖。

已验证的原始 `dapo-math-17k.parquet` 共 1,791,700 行。保留重复题、冲突答案和原始指令；`--rollout-shuffle` 在训练时打乱行顺序。答案通过通用的嵌套字段路径 `--label-key reward_model.ground_truth` 读取，`extra_info` 保留为样本 metadata。

加载时应用原生 `apply_chat_template(tokenize=True, enable_thinking=True)`，将原生 token IDs 直接交给 rollout 和训练，显示文本不会重新编码来替代这些 IDs。保留 prompt 长度上限 2,048 tokens，超长样本按框架正常长度过滤。使用 streaming loader 按需应用模板，避免启动时为所有行生成 token IDs。

使用已有 `--rm-type dapo --reward-key score`，识别原始提示要求的 `Answer:`，答对为 +1，答错为 -1。这与旧 boxed-answer / `math` 的 0/1 奖励不同，原始 reward 曲线不能直接比较；改用原始数据后也不再声称与 Miles 数据预处理一致。

## 启动与恢复

在已有 Ray 集群的 head 提交。所有 GPU 节点必须访问同一个代码目录、原始模型和数据目录；提交前确认 16 张 GPU 可供此共卡任务使用。

```bash
export MODEL_DIR=/path/to/Qwen4-35B-A3B
export DATA_DIR=/path/to/data
export SAVE_DIR=/path/to/qwen4-dapo/output
bash examples/models/qwen4/scripts/run-qwen4-dapo-16xh800.sh
```

脚本建立 `ray-job.sh` 环境并提交训练，由公共训练入口解析参数并加载模型与数据。默认阻塞跟随日志。`DRY_RUN=1 MEGATRON=<镜像中的路径>` 只打印训练命令，不能证明 GPU 可运行。

默认 ClearML project 为 `Relax/rl/qwen4-dapo`，experiment 为 `qwen4-dapo-raw-bf16kv-epoch-16h800-t2p2c1e8`；两者都可覆盖。日志记录在 `${SAVE_DIR}/logs`。脚本不再批量转发 `HF_*` 和 `CLEARML_*`；各节点使用镜像或挂载配置提供认证，确需跨进程传递的变量通过显式 runtime env 配置。公共入口只记录环境变量名。Checkpoint 使用稳定的 `${SAVE_DIR}/${EXP_NAME}`，默认每 2 个 rollout 保存、最多保留 2 份，可用 `--save-interval` 覆盖保存间隔。恢复保持 `SAVE_DIR` 和 `EXP_NAME` 不变。更换数据、奖励或精度模式时，使用新的 `EXP_NAME`，从原始 HF 权重开始，实验目录须尚不存在或为空。旧清洗数据的 checkpoint 数据游标不能用于本 recipe。`NUM_ROLLOUT=95` 是总目标步数，不能视为无条件追加 95 步。

### 控制训练步数

短跑和完整数据训练共用同一个入口，通过 `NUM_ROLLOUT` 设置总目标步数。例如，从原始 HF 权重开始训练 50 步，每 20 个 rollout 保存：

```bash
export EXP_NAME=qwen4-dapo-raw-bf16kv-50steps-16h800-t2p2c1e8
export NUM_ROLLOUT=50
bash examples/models/qwen4/scripts/run-qwen4-dapo-16xh800.sh \
    --load "${MODEL_DIR}" \
    --save-interval 20
```

`--load "${MODEL_DIR}"` 明确从 HF 权重初始化；恢复训练时去掉这项覆盖，使用默认的 `${SAVE_DIR}/${EXP_NAME}`。若新实验名包含时间戳，恢复时须复用首次运行的完整名字，不要重新生成时间戳。`RAY_NO_WAIT=1` 可仅提交后返回；默认会阻塞跟随日志。`SGLANG_TIMEOUT_KEEP_ALIVE` 和 `USE_CLEARML` 默认分别为 `60` 和 `1`。

不设置 `NUM_ROLLOUT` 时，使用框架的 `--num-epoch 1`，按原始行数向下取整为完整 batch 数。这份文件为 `1,791,700 // 16 = 111,981` 个 rollout，不足一批的最后 4 行不计入默认步数；长度过滤可能影响实际采样覆盖，因此这不是唯一题目覆盖数。已有有效 checkpoint 会恢复调度进度、优化器、RNG 和数据游标；`--override-opt-param-scheduler` 允许扩展 constant LR / WD 调度器的目标长度，不重置进度。脚本不使用 `--finetune` 或 `--no-load-optim`。仅做 3 步验证时设置 `NUM_ROLLOUT=3` 即可。

恢复前应确认选中的模型 checkpoint 与同一步数据游标完整配对。3 步验收的最终 checkpoint 为 `iter_0000002`，对应 `dataset/global_dataset_state_dict_2.pt`；无重填样本时，游标应为 `epoch_id=0`、`sample_offset=48`、`sample_group_index=48`、`sample_index=384`，恢复后从 step 3 开始。若模型保存后、游标写入前中断，可用正整数 `--ckpt-step` 选择上一份完整配对。模型与数据游标的原子配对校验留给公共恢复路径处理，本 recipe 不再提供额外预检。首次保存中断且没有完整配对时，使用新的 `EXP_NAME` 从原始 HF 权重开始。

完成后使用 `rollout_result/train/<rollout_id>.jsonl` 对题组编号和数据游标做覆盖核对。原始文件包含重复题，不能将读取行数当作不同题目数；旧清洗数据的 17,391 题和 1,087 步计数不再适用。

## 实机验收

1. 记录实际镜像及包版本、Relax SHA 和 diff、源配置及索引 hash、挂载、每个 worker 的卡名 / 显存 / CUDA capability。平台别名按部署约定记录，kernel 是否可用以实际运行验证。
2. HF 导入完成后核对模型结构、冻结参数和首轮权重同步；dummy rollout 权重必须被完整替换。分别测加载、rollout、actor 更新、权重发布阶段峰值。
3. 3 步均完成 rollout、非空奖励、有限 loss / gradient、有效参数更新与下次 rollout 权重版本切换，并实际保存 checkpoint。确认 R3 返回和消费路由记录，不能只看 flag。
4. 通过后使用完整数据跑 95 步。绘制每步原始 reward、5 步均值、`truncated_ratio`、train/rollout logprob abs diff、KL，以及生成和训练耗时；同时记录采样种子与响应长度分布。

Miles 正式 FP4 + R3 实验报告 reward 从约 0.48 升至 0.7–0.8（5 步均值），截断率从 28% 降至 9%；abs diff 约 0.014–0.024、KL 约 0.0018–0.0028。它的双端 BF16 对照在 step 0 为 abs diff 0.0076、KL 0.00038。以上是对照数据，不是此 recipe 已取得的结果，也不是单次短跑必须逐点满足的阈值。跨框架比较 KL 前需核对公式、mask 和 token 加权口径。

## Relax 支持与剩余工作

- 已补 `metadata.prompt_token_ids`：eager / streaming 长度检查和 SGLang 请求保留原生 ID，actor `Sample.tokens` 与 rollout 一致；普通文本路径保持原有行为。
- Megatron 复用 `relax.models.qwen4.bridge` 对官方 `Qwen4MoeForConditionalGeneration` 的注册，保留原生 VL 配置和嵌套尺寸；本 recipe 使用发布版 VL checkpoint 的文本 RL 路径，不额外注册独立的 text-only Megatron checkpoint。SGLang 在内存中映射到现有 Qwen4-Exp 执行器，保留来源标记，不改源文件。
- FLOPs 注册两个原生模型名称，复用按实际尺寸读取 GDN / QSA / MoE / HC / PLE 的公式。BF16 / FP8 导出与 FP8 导入精度保护均识别新名称；这不表示本 recipe 启用了 FP8，也不表示 FLOPs 估算可替代 profiler 或支持 LoRA 的所有冻结策略。
- SGLang 的 Qwen4 tokenizer / processor 保留原生 token IDs，避免显示文本往返编码丢失信息。多模态 processor 路径的代码接入不等于多模态 RL 已完成实机验收。
- Miles 的 FP4 KV 要同时接入训练侧 STE 往返量化与 rollout 侧对应实现，并验证 qk-norm / RoPE 后的位置、scale、rounding、重算和梯度。只开启单侧或只改 `kv_cache_dtype` 都不等价。当前镜像没有被证明具备这套联合实现。
- 冻结 PLE 不等于免同步。现有共卡 Bridge 会在 PP ranks 上临时物化约 19.1 GiB 的 TP 本地表，再逐分片导出；先测发布峰值。跳过后续冻结表同步需要额外覆盖首次导入、engine 重建和恢复，不能全局过滤所有 `requires_grad=False` 参数。
- CPU / streamed PLE、FSDP、MM replay 和多模态 OpenR1MM 不在本次文本 recipe 的实机验收范围。现有 MM replay 的 Qwen4-Exp 校验还固定 H2560，不能直接套到 H2048。新模型名没有据此放开该校验。

本轮复用 main 的 Megatron 模型注册，并修改现有 SGLang 依赖补丁，不升级依赖版本，不修改 Controller、Service、Launcher 或参数解析。原始 parquet 数据路径已完成 CUDA 13 下的 16 卡、5 次更新和 640 条回答验证；loss、梯度与 mismatch 指标均为有限值。这不能证明与旧清洗数据 recipe 的效果等价或性能提升，也不代表复现 Miles 的 FP4 KV 结果。

原生加载回归使用本地 checkpoint 的配置、tokenizer 代码、词表和 processor 文件，不加载权重：

```bash
QWEN4_TEST_MODEL_DIR=/path/to/Qwen4-35B-A3B pytest -q \
    tests/cpu/backends/megatron/test_qwen4_native_config.py \
    tests/cpu/backends/sglang/test_qwen4_sglang_config.py
```

这需要包含本 PR 补丁的 Megatron / SGLang 环境。未指定本地模型目录时，依赖真实 tokenizer / processor 文件的用例会明确跳过。

## Qwen4 bitwise train–inference alignment

This recipe aligns the real Qwen4 rollout scores with Megatron's old-policy
forward and gradient-enabled forward. It uses the original model parameters,
real multimodal examples and the native GRPO update. It does not substitute
rollout scores for training scores.

### Supported configuration

The [OpenR1MM recipe](../../../scripts/training/multimodal/run-qwen4-bitwise-rl.sh)
uses `--train-infer-bitwise` for the numerical path and installs separate
[observation hooks](observation/) to audit the actual training loss.

- One eight-GPU node shared between training and two TP4/EP1 rollout replicas.
  Training uses TP1, static headwise CP2, PP1, EP8, ETP1 and DP4.
- Full 40-layer Qwen4-35B-A3B with trainable vision, PLE projections, embeddings
  and LM head. The offloaded PLE n-gram table and QSA indexer stay frozen.
- 32 prompts × 8 replies, global batch 256. Each of the 200 batches produces
  one GRPO step with Adam at 1e-6, followed by a synchronous weight update.
- 65,536 tokens per sequence including up to 16,384 generated tokens.
  The training pack target is 16,384 tokens per GPU. A longer single sequence
  stays intact. The separate log-prob budget is 32,768 tokens per GPU.
- Decode CUDA Graph and radix caching stay enabled. The KV pool stores BF16.
  QSA performs an internal FP4 round trip. The recipe disables caching of
  weight-dependent vision features across updates.
- Optimizer and activation checkpoint offload use host memory. Model checkpoint
  writes are disabled. The dumps cannot resume training.

The numerical switch also supports the earlier CP1 setup. The supplied
eight-rank diagnostics require the CP2/EP8 layout above. Dynamic CP, training
TP > 1, PP > 1, speculative decoding and LoRA are outside this recipe.

### Environment and launch

Use the CUDA 13 Hopper image built from this branch. The existing Docker
build applies both dependency patches; do not use an older image with only a
new Relax checkout:

- SGLang 0.5.21: `docker/patch/sglang/v0.5.21.patch`.
- Megatron-Bridge `6862ee170a2569607e8ebc5dde91f119779093ca` and the pinned
  MCore source selected by the Dockerfile:
  `docker/patch/megatron/20260915-4a4de8657.patch`.
- Existing CUDA 13, Transformer Engine, FLA and DeepEP runtime dependencies.
  Qwen4's expanded transport requires the installed `deep_ep.ElasticBuffer`
  API and matching `NCCL_CUMEM_ENABLE=1` on training and rollout workers.
- New shared operator programs are Python/Triton source carried by the patches.
  No experimental shared libraries need to be copied into the image.

See [the Docker guide](../../../docker/README.md) for image build options.
Use a prepared eight-GPU Ray cluster and a fresh, writable output directory.
Configure ClearML on the workers before launch.

```bash
export MODEL_PATH=/path/to/Qwen4-35B-A3B
export TRAIN_DATA=/path/to/multimodal/train.parquet
export RUN_DIR=/path/to/output/qwen4-bitwise
export RAY_ADDRESS=your-ray-head:6379
export PROJECT_NAME=Relax/rl/qwen4-openr1mm-bitwise

bash scripts/training/multimodal/run-qwen4-bitwise-rl.sh
```

The dataset must provide the native `prompt`, `label` and `image` fields
consumed by the OpenR1 multimodal reward function. Use original examples;
the 64K setting is a capacity limit and does not pad tasks to that length.
The image preprocessing minimum is 64 image tokens on both paths.

Use `DRY_RUN=1` to write and inspect the command without starting training.
Set `NUM_ROLLOUT` to change the number of batches. Allow space under `RUN_DIR`
for rollout and training dumps, per-token traces and failure evidence.

In bitwise mode, each microbatch compares the original FP32 bits of the sampled-token scores
from the rollout, the old-policy forward and the gradient-enabled forward.
All eight ranks check CP coverage and stop before the optimizer update on
a mismatch. Look under `pre-update-gate` for the affected rank and microbatch.
Layer and LM-head fingerprints help locate differences. Only the original
scores decide equality. The 0–2 capture filter limits redundant engine dumps,
while training checks remain active for every step.

### Compare native, TIS and bitwise training

The default command above runs the original diagnostic recipe with both
bitwise execution and TIS. For a quality comparison, prepare one evaluation
set from the pinned MathVista and MMMU revisions. The preparation step
excludes exact image matches with the training set.

```bash
export EVAL_DIR=/path/to/shared/eval
python scripts/tools/process_openr1.py --mode download-eval --output-dir "$EVAL_DIR"
python scripts/tools/process_openr1.py --mode prepare-eval --output-dir "$EVAL_DIR" --train "$TRAIN_DATA"
```

Run each arm from the same original checkpoint in a fresh output directory.
Pass `--effect-arm` first. Choose `native` for diagnostics only, `tis` for
loss correction or `bitwise` for aligned arithmetic with the three-way guard.
All three retain the independent old-policy forward, report mismatch metrics
and use request seeds 42–49 for the eight replies to each prompt.

```bash
arm=native
export RUN_DIR="/path/to/output/openr1mm-$arm"
bash scripts/training/multimodal/run-qwen4-bitwise-rl.sh \
    --effect-arm "$arm" \
    --eval-interval 20 --eval-config "$EVAL_DIR/eval.yaml" \
    --custom-eval-rollout-log-function-path qwen4_native_boundaries.audit_eval
```

Compare `$RUN_DIR/eval-{0,20,...,200}.json` by question ID. The scores use
local answer matching and an 8,192-token evaluation cap. Training retains
its 16,384-token response cap. For throughput measurements, select the same
arm via `QWEN4_ARM` alone and leave `RELAX_GROUP_SAMPLING_SEEDS` unset to
preserve each backend's default sampling behavior.

### What changes the arithmetic

The Qwen4 provider binds the shared programs only after explicit batch-invariant
mode is enabled. Model-local ModuleSpecs preserve checkpoint names, parameter
identity and native gradient ownership.

| Component                 | Alignment                                                                               |
| ------------------------- | --------------------------------------------------------------------------------------- |
| GEMM and normalization    | Shared batch-invariant GEMM, RMSNorm and log-softmax programs                           |
| Vision and RoPE           | Matching projection, interpolation, rotation and conversion boundaries                  |
| PLE and hyper-connections | Matching forward arithmetic; trainable projection and gate gradients retained           |
| GDN                       | Shared chunk-64 prefill/decode and FP32 recurrent/radix state                           |
| QSA                       | Matching selection, FP4 K/V round trip, sparse reduction and saved backward auxiliaries |
| MoE                       | Matching Top-8 gate, expert arithmetic and canonical slot reduction across EP4/EP8      |
| Policy scores             | Response-only LM head and bounded FP32 score workspace, used by both training forwards  |

Weight export streams the CPU PLE table by shard. TP4 projection workers
keep the full dot product and gather output slices. QSA pools four keys in
the same FP32 order on both sides. PLE uses the same reduction for small
decode batches as for larger batches. DeepEP retains its communicator across
training offload and restore.

### Validation boundary

The 200 batches of the eight-H800 diagnostic run covered 51,200 image
trajectories and 107,279,194 valid reply tokens. All three pairs of sampled-token
scores matched bit for bit. These results cover the tested development
snapshot. The packaged image, independent quality evaluation, natural 64K
trajectories and paired performance measurements still require separate
validation. Score equality does not establish full-vocabulary or backward
bitwise equality.

#### Historical CP1 runs

The pre-integration experiment on 2026-12-09 used the original full model and
completed three fresh RL batches with 48 real multimodal trajectories:

| Step | Response tokens | Raw FP32 score mismatches across rollout / old / gradient forward | Gradient norm |
| ---- | --------------: | ----------------------------------------------------------------: | ------------: |
| 0    |          16,229 |                                                                 0 |      6.075413 |
| 1    |          15,520 |                                                                 0 |      0.983338 |
| 2    |          15,157 |                                                                 0 |      0.912793 |

All 46,906 sampled-token scores matched bit for bit. Native optimizer steps and
weight publication succeeded. Parameter snapshots independently confirmed the
first two updates changed trainable weights; the third update was confirmed
through the successful native optimizer and weight-publication path.

These are historical results from the tested overlay on Relax `0d6f570`.
They do not certify the later integration with current main.

The earlier CP1 integration was retested on OpenR1MM on 2026-12-09. Two numerical
differences needed fixes: preserve native image/video IDs at the PLE boundary,
and use serving's QSA indexer score/TopK programs in the frozen training
indexer. A real cutoff tie selected different blocks with the previous native
selector. Pooling, normalization, RoPE, parameter ownership and recompute replay
remain native; the shared selector qualifies TP1/CP1 with a frozen indexer and
zero indexer auxiliary loss.

The same-batch regression first passed all 16,384 output scores and completed
a native update. A fresh run from the original weights then completed three
real image RL batches with Decode CUDA Graph and radix cache enabled:

| Step | Response tokens | Raw FP32 score mismatches across rollout / old / gradient forward | Gradient norm |
| ---- | --------------: | ----------------------------------------------------------------: | ------------: |
| 0    |          16,384 |                                                                 0 |      1.218408 |
| 1    |          14,816 |                                                                 0 |      0.960250 |
| 2    |          14,382 |                                                                 0 |      1.032082 |

All 45,582 scores from 48 image trajectories matched bit for bit. All 24 native
rank/batch replay manifests completed. Owned FP32 master-weight samples and
nonzero Adam moments independently confirmed the first two updates, including
vision parameters; the third completed the native optimizer and publication
path. This run tested source overlays with the branch's dependencies.
Rebuilt-image validation remains a separate acceptance step.

See [NOTICE](../../../relax/models/qwen4/NOTICE) for upstream operator provenance.

## Qwen3.5 MoE extension

The shared programs also have an opt-in Qwen3.5-35B-A3B binding in
`relax.models.qwen3_5.bitwise`. It preserves native parameter names and uses
Qwen3.5's SiLU GDN gate, full attention and fused residual/RMSNorm ordering.
Qwen3.5 does not have Qwen4's PLE table or QSA indexer; neither freeze is applied.
The normal Qwen3.5 provider remains selected unless this extra module is loaded.

The [alignment recipe](../../../scripts/training/multimodal/run-qwen35-bitwise-rl.sh)
uses eight training GPUs and one rollout GPU on an isolated Ray cluster:
TP1/CP1/PP1/EP4/ETP1, BF16 weights and KV, FP32 recurrent state, 64K context,
two questions with eight samples each, and an 8192-token response limit.
Prefill chunks and prefill Graph capture are capped at 16K. Decode CUDA Graph
and radix cache remain enabled. The historical filename retains `8xgpu` and
`r3`, but this alignment recipe requires nine GPUs and does not enable R3.
Set `RUN_DIR`, `RAY_ADDRESS`, `MODEL_PATH` and `TRAIN_DATA` before launching it;
the script runs inside the selected runtime and does not create a Ray cluster.
It is a three-batch diagnostic recipe with dumps and no checkpoint writes.

The dependency patches also remove redundant rollout DCS allocation, release
GDN inference scratch after its last use, skip completed input-logprob work
on re-prefill, and keep the last valid radix snapshot when a partial prefill
ends off the shared GDN program's global chunk grid. These changes preserve
CUDA Graph and radix cache rather than disabling them.

### Qwen3.5 validation boundary (2026-12-10)

- The full 40-layer model completed three native OpenR1MM batches at the former
  1024-token response cap: 48 trajectories and 49,152 response-token scores.
  Rollout, old-logprob and gradient-enabled forward scores matched bit for bit.
  All rewards, advantages and gradient norms were zero. Optimizer calls and
  weight-decay changes are **not** evidence of effective policy updates.
- The 8192-token rollout-only rerun completed all six original questions with
  eight samples each. All three dumps were read back: 300,870 output tokens,
  24 completed responses and 24 length-truncated responses. The unchanged
  OpenR1MM scorer produced reward variation, but also a confirmed false positive
  from an intermediate reasoning number in an unfinished response. Training on
  this batch is not accepted until the reward contract is resolved.
- GDN full/split/cache-restore comparisons covered 66,969,600 BF16 output
  elements and FP32 states with no bit mismatches. These operator checks do not
  establish full-model gradients or end-to-end performance.

Nonzero-gradient RL updates, the updated 8192-token training path, naturally
occurring full-length 64K examples, rebuilt-image validation and the agreed
five-pair performance gate remain open. The `--train-infer-bitwise` switch currently
targets Qwen4. The Qwen3.5 recipe uses
`RELAX_EXTRA_MODULES`, `--batch-invariant-mode` and
`--sglang-enable-deterministic-inference` together.
