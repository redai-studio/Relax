# Qwen4 DAPO Math RL

基于 GitHub `redai-studio/Relax` 的文本 RL recipe，先在 16 卡上验收，再做效果对照。参考 [Miles #5141](https://github.com/radixark/miles/pull/5141)，固定参考 head `f17b4cfec4f9a33e3dd4f8a362a8cefb71e815c9`。本目录不包含 SFT 或多模态效果验收。

当前脚本直接加载官方 `qwen4_moe` checkpoint，训练与 rollout 均使用 **BF16 KV**。它不等价于 Miles 默认的 FP4 KV 训练，不能把 smoke 成功报告为已经复现其 95 步效果。原生接入沿用 [Relax #894](https://github.com/redai-studio/Relax/pull/894) 的模型注册和 tokenizer 适配思路，保留本实验的 BF16 数值路径。

Megatron 原生模型注册复用 main 中的 `relax/models/qwen4/bridge.py`（[#892](https://github.com/redai-studio/Relax/pull/892)），本 recipe 不再增加 Megatron 注册补丁。Rollout 仍需要镜像包含本 PR 的 SGLang `v0.5.21.patch` 适配；只更新 Relax Python 代码不足以让旧版 SGLang 识别原生模型。CUDA 12 / CUDA 13 使用同一适配，无需修改源 checkpoint 的 `config.json`。

## 配置与对照

| 项目       | 本 recipe                                                                   | Miles PR 的公开证据                                           |
| ---------- | --------------------------------------------------------------------------- | ------------------------------------------------------------- |
| 模型       | 官方 Qwen4-35B-A3B BF16 权重，40 层、H2048                                  | 预发布权重；作者称公开配置仅版本字段不同，未提供权重 SHA 对照 |
| 算法       | GRPO，per-token loss，R3 开启                                               | Qwen4 launcher 强制 R3                                        |
| 数据与奖励 | DAPO Math；原题保留，Answer 包装改为 boxed-answer；`math` 返回 0/1          | `math` 奖励；完整实验的预处理产物未提供                       |
| 采样       | 每步 16 题 × 8 条；temperature 0.8；response 4096                           | PR 正文报告 16 × 8；launcher 默认 4 题，实际命令覆盖未公开    |
| 更新       | global batch 128；Adam、lr 1e-6；CPU optimizer offload                      | PR 报告 lr 1e-6；启用 CPU optimizer offload                   |
| 长度       | prompt ≤ 2048，response ≤ 4096，context ≤ 6144                              | 已报告 response cap 为 4096                                   |
| 并行       | 2 × 8 卡共卡，TP2 / PP2 / CP1 / EP8 / ETP1；4 个 TP4 / EP4 rollout engine   | 单机 4 × H200，TP1 / EP4；2 个 TP2 rollout engine             |
| PLE        | 只冻结 n-gram 大表，保留 PLE 投影 / norm / conv 的训练；大表留在 owning GPU | 大表是冻结的 CPU tensor；PLE 投影 / norm / conv 继续训练      |
| KV 数值    | 两侧使用旧 Qwen4-Exp 的 BF16 路径                                           | 正式实验两侧 FP4 往返量化；另有双端关闭 FP4 的对照            |
| 步数       | 单一训练入口默认 1,087 步，可用 `NUM_ROLLOUT` 指定短跑步数                  | 报告 95 步；launcher 默认 5 步                                |

禁用 MTP、MM replay、dynamic sampling filter 和 TIS；本轮先检查原始 mismatch。冻结 vision、projector 和 QSA indexer，沿用现有 Qwen3.8 的共卡框架路径。模型尺寸脚本与 SFT 共用，RL recipe 显式将 MoE 辅助损失覆盖为 `none / 0.0`。正式效果对照仍需核对 Miles 的完整调用命令和样本顺序，不能只根据 PR 默认脚本声称完全相同。

Rollout 当前配置开启 full decode CUDA Graph，捕获 batch 上限为 64；prefill Graph 保持关闭以兼容 Qwen4 与共卡 offload。每个 engine 的请求上限和 Mamba state 数均为 64，KV 池按 `mem_fraction_static=0.65` 自动定容，不再手动限制为 65,536 tokens。每轮仍生成 128 条回答，4 个 engine 通常各分到约 32 条，64 是上限而非固定批次。此前通过的 3 步使用 eager decode 和每 engine 16 条上限；新版需实测 Graph 命中、KV 容量、R3 数值和共卡权重更新后才能报告收益。

`SGLANG_TIMEOUT_KEEP_ALIVE` 默认设为 `60`，可用同名环境变量覆盖。脚本把它写入 Ray runtime env，并通过 `RELAX_PROPAGATE_ENV_VARS` 传到 engine。它控制 HTTP 空闲连接的保留秒数，不是生成请求超时，也不能据此认定 router 连接故障已修复。Router patch 同时保留完整的请求错误链，便于区分连接、传输和服务端错误。

## 准备

三个根目录通过 `MODEL_DIR`、`DATA_DIR`、`SAVE_DIR` 指定。`MODEL_DIR` 直接指向官方原始模型目录，`DATA_DIR` 指向处理后的 JSONL 目录，`SAVE_DIR` 使用持久化共享盘。下面命令从仓库根目录执行；数据输出目标必须尚不存在。

```bash
python3 examples/models/qwen4/scripts/prepare_dapo.py \
    --model /path/to/Qwen4-35B-A3B \
    --source /path/to/dapo-math-17k.parquet \
    --output /path/to/qwen4-dapo/data/boxed-clean/dapo-math-native.jsonl
```

训练入口沿用公共参数解析、Megatron checkpoint 校验和数据指纹检查，不再额外执行模型专属 preflight。原生 tokenizer、SGLang config 和 processor 的加载兼容性由回归测试覆盖。

验证使用的 parquet 有 1,791,700 行。数据工具完整扫描，按原始 prompt 去重，排除同题不同标签的冲突，再筛选长度，直接保存原生 `apply_chat_template(tokenize=True, enable_thinking=True)` 的 ID。排除冲突数量会写入准备结果。显示文本不能经过 encode 后替代这些 ID。遇到不同的 Answer 包装格式会报错，避免误改题意。

该数据副本完整扫描结果为 17,398 道不同题，排除 7 组答案冲突后保留 17,391 题；最长 prompt 为 1,568 tokens。其他数据版本应使用准备工具输出的实际数量重新计算总步数。

默认 `--limit 0` 输出全部合格题目，3 步验证和后续 95 步可以复用。只需准备子集时，可以传入正整数 `--limit`；工具仍完整扫描源文件，排除在文件后部出现的同题标签冲突。与 Miles 对照时使用完整去重集，并记录数据处理规则。

## 启动与恢复

在已有 Ray 集群的 head 提交。所有 GPU 节点必须访问同一个代码目录、原始模型和数据目录；提交前确认 16 张 GPU 可供此共卡任务使用。

```bash
export MODEL_DIR=/path/to/Qwen4-35B-A3B
export DATA_DIR=/path/to/qwen4-dapo/data/boxed-clean
export SAVE_DIR=/path/to/qwen4-dapo/output
bash examples/models/qwen4/scripts/run-qwen4-dapo-epoch-16xh800.sh
```

脚本建立 `ray-job.sh` 环境并提交训练，由公共训练入口解析参数并加载模型与数据。默认阻塞跟随日志。`DRY_RUN=1 MEGATRON=<镜像中的路径>` 只打印训练命令，不能证明 GPU 可运行。

默认 ClearML project 为 `Relax/rl/qwen4-dapo`，experiment 为 `qwen4-dapo-bf16kv-epoch-16h800-t2p2c1e8`；两者都可覆盖。日志记录在 `${SAVE_DIR}/logs`。脚本不再批量转发 `HF_*` 和 `CLEARML_*`；各节点使用镜像或挂载配置提供认证，确需跨进程传递的变量通过显式 runtime env 配置。公共入口只记录环境变量名。Checkpoint 使用稳定的 `${SAVE_DIR}/${EXP_NAME}`，默认每 2 个 rollout 保存、最多保留 2 份，可用 `--save-interval` 覆盖保存间隔。恢复保持 `SAVE_DIR` 和 `EXP_NAME` 不变。更换数据或精度模式时，使用新的 `EXP_NAME`，从原始 HF 权重开始，实验目录须尚不存在或为空。`NUM_ROLLOUT=95` 是总目标步数，不能视为无条件追加 95 步。

### 控制训练步数

短跑和完整数据训练共用同一个入口，通过 `NUM_ROLLOUT` 设置总目标步数。例如，从原始 HF 权重开始训练 50 步，每 20 个 rollout 保存：

```bash
export EXP_NAME=qwen4-dapo-bf16kv-50steps-16h800-t2p2c1e8
export NUM_ROLLOUT=50
bash examples/models/qwen4/scripts/run-qwen4-dapo-epoch-16xh800.sh \
    --load "${MODEL_DIR}" \
    --save-interval 20
```

`--load "${MODEL_DIR}"` 明确从 HF 权重初始化；恢复训练时去掉这项覆盖，使用默认的 `${SAVE_DIR}/${EXP_NAME}`。若新实验名包含时间戳，恢复时须复用首次运行的完整名字，不要重新生成时间戳。`RAY_NO_WAIT=1` 可仅提交后返回；默认会阻塞跟随日志。`SGLANG_TIMEOUT_KEEP_ALIVE` 和 `USE_CLEARML` 默认分别为 `60` 和 `1`。

不设置 `NUM_ROLLOUT` 时，总目标为 1,087 个 rollout。已有有效 checkpoint 会恢复调度进度、优化器、RNG 和数据游标；`--override-opt-param-scheduler` 允许扩展 constant LR / WD 调度器的目标长度，不重置进度。脚本不使用 `--finetune` 或 `--no-load-optim`。仅做 3 步验证时也使用此入口，设置 `NUM_ROLLOUT=3` 和 `--save-interval 2` 即可，无需独立 smoke 启动脚本。

1,087 × 16 = 17,392 个题组，覆盖 17,391 道题；现有固定 batch 跨 epoch 逻辑会在最后一批补入下一轮的 1 道题。`--num-epoch 1` 使用向下取整，少覆盖最后 15 道题，因此这里显式设置总 rollout 数。Miles 报告的 95 步是效果参考，不代表完整数据一轮。本例仍使用 BF16 KV，尚未复现 Miles 的 FP4 KV 配置。

恢复前应确认选中的模型 checkpoint 与同一步数据游标完整配对。3 步验收的最终 checkpoint 为 `iter_0000002`，对应 `dataset/global_dataset_state_dict_2.pt`；无重填样本时，游标应为 `epoch_id=0`、`sample_offset=48`、`sample_group_index=48`、`sample_index=384`，恢复后从 step 3 开始。若模型保存后、游标写入前中断，可用正整数 `--ckpt-step` 选择上一份完整配对。模型与数据游标的原子配对校验留给公共恢复路径处理，本 recipe 不再提供额外预检。首次保存中断且没有完整配对时，使用新的 `EXP_NAME` 从原始 HF 权重开始。

完成后使用 `rollout_result/train/<rollout_id>.jsonl` 对题组编号和 prompt hash 做覆盖核对。无丢弃或重填时，预期 17,391 道不同题、17,392 个题组，每组 8 条回复；最终游标为 `epoch_id=1`、`sample_offset=1`、`sample_group_index=17392`、`sample_index=139136`。仅看到计数达到 1,087 不等于已验证数据覆盖。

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

本轮复用 main 的 Megatron 模型注册，并修改现有 SGLang 依赖补丁，不升级依赖版本，不修改 Controller、Service、Launcher 或参数解析。此前 3 步结果属于兼容配置路径；本 PR 原生接入后的 16 卡训练、数值和权重同步仍需用新镜像重新验收。

原生加载回归使用本地 checkpoint 的配置、tokenizer 代码、词表和 processor 文件，不加载权重：

```bash
QWEN4_TEST_MODEL_DIR=/path/to/Qwen4-35B-A3B pytest -q \
    tests/cpu/backends/megatron/test_qwen4_native_config.py \
    tests/cpu/backends/sglang/test_qwen4_sglang_config.py
```

这需要包含本 PR 补丁的 Megatron / SGLang 环境。未指定本地模型目录时，依赖真实 tokenizer / processor 文件的用例会明确跳过。
