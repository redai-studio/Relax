# NPU 镜像预检与实跑排查

## 在目标镜像复核

使用训练进程相同的 Relax 版本、依赖和挂载。只检查已经审阅的本仓脚本与参数。完整解析会导入训练依赖，可能访问模型配置并写入缓存。不要向它传入来源不明的参数或模型代码。使用独立的保存目录和受限日志文件。下例用于已配置 `MODEL_DIR`、`DATA_DIR`、`SAVE_DIR` 的 910C 单机 Megatron 测试，在仓库根目录的独立 Bash 子进程执行。复用测试副本时提前指定该副本的 `MEGATRON` 路径。

```bash
(
    set -eo pipefail
    export RELAX="$PWD"
    source scripts/entrypoint/runtime-env-npu.sh
    setup_910c_env
    SCRIPT=scripts/training/text/run-qwen35-35B-A3B-16xnpu-dapo-colocate.sh
    DRY_RUN=1 bash "$SCRIPT" | python3 skills/easy-npu/scripts/check_runtime.py 16 --expect-backend megatron --optimizer-patch docker/npu_patch/megatron.patch
)
```

卡数和后端应来自用户目标，Turbo 使用 `--expect-backend fsdp_turbo`。检查器以 JSON 接收完整 argv，不执行其中的命令。它会做资源校验，RL 额外检查 SGLang 选项全名，然后调用 Relax 的 `parse_args()`。Megatron 允许部分未知参数通过，仍需将关键参数与训练日志中的解析结果逐项比对。只安装了推理依赖时可以先给 `check_argv.py` 添加 `--check-sglang`，这项检查不验证训练端。

## 模板与镜像的差异

- 把模板参数与目标镜像的 SGLang 版本对齐。Ascend 也可能用 `cuda-graph` 命名的接口控制 `torch.npu.NPUGraph`。若镜像区分 decode 和 prefill，原有解码批次用 `--sglang-cuda-graph-bs-decode`，不要沿用有歧义的 `--sglang-cuda-graph-bs`，也不要复制到 prefill。若新版移除了 `--sglang-enable-dp-attention`，按原生效的 attention DP 度数配置 `--sglang-attn-dp-size`。单路时省略 DP attention 和 DP LM head 开关，不能从每个引擎的卡数推导 attention DP。
- 对 Qwen3.5 等含 GatedDeltaNet 的 Megatron 模型，核对当前分支的 `configure_gdn_a_log_fp32` 与镜像内的 Megatron Core。若实现依赖 `mark_keep_in_fp32`，在与训练进程相同的环境中确认可从 `megatron.core.transformer.module` 导入，且 `Float16Module` 包装后被标记的 `A_log` 仍为 FP32。缺失时指出镜像版本不匹配，不能用空实现跳过精度要求。单独的参数解析不会执行建模逻辑。
- 检查器从 Hugging Face 的 `config.json` 识别 Qwen3.5 和 Qwen3-Next 的线性注意力层。无法自动识别且已知模型需要 GDN 时加 `--check-gdn`。检查通过只代表一个 CPU 小模块保留了精度和参数对象，不能证明整模型能加载。
- 使用 Megatron 分布式优化器、CPU 卸载和原生 FP32 参数时，在获配且空闲的 NPU 上给上面的命令加 `--probe-optimizer`。它会在当前可见 NPU 上分配一个小张量，调用镜像中 Megatron 的分片函数验证共享存储与叶子属性。不与在跑任务抢卡。遇到 `can't optimize a non-leaf Tensor` 时核对上游修复 `d5ff7ea72`（#6982）。若镜像内部 API 签名不同，先确认该版本的实现再判断，不能将探测不适配等同于训练失败。
- 对使用 Ascend GDN 的 BF16 推理，attention DP 为 1 且 head 数可按 TP 均分时，可在获配且空闲的 NPU 上加 `--probe-gdn-prefill`。它按模型的每卡 head 数，在独立子进程中用 64 个 token 调用真实的 `chunk_gdn`，检查中间状态与输出。子进程单独导入推理依赖，避免沿用训练进程的 MindSpeed 补丁。此检查单独覆盖 prefill，解码图捕获成功不能替代它。若遇到 `chunk_state dtype must match initial_state`，核实实际 SSM 缓存精度、框架创建的临时张量精度和算子支持范围。某些镜像的实现以 BF16 的 key 创建中间张量，却从模型配置读入 FP32 缓存。对照[同模型模板](../../../scripts/training/text/run-qwen35-35B-A3B-16xnpu-colocate.sh)验证 `--sglang-mamba-ssm-dtype bfloat16` 的适用性。改变推理状态精度会影响数值，与训练侧 `A_log` 的 FP32 要求分开处理，不能自动套用到其他模型或回退训练精度。
- 对照训练容器和实际工作进程的导入路径、镜像构建时固定的依赖提交与已应用补丁。优先使用已验证的镜像。需要临时验证补丁时，隔离依赖副本、记录补丁来源并用相同输入做修复前后对照，不替换共享安装，不改动原始 checkpoint。

## 在空闲 NPU 上复核

Qwen3.5-35B-A3B 的 [8 卡](../../../scripts/training/text/run-qwen35-35B-A3B-8xnpu-dapo-colocate.sh)和 [16 卡](../../../scripts/training/text/run-qwen35-35B-A3B-16xnpu-dapo-colocate.sh) DAPO 脚本已显式使用 BF16 推理缓存。核对运行日志中的 `sglang_mamba_ssm_dtype`、引擎实际状态类型及 prefill 结果。若输入任务要求保持 FP32 缓存，应先验证目标镜像支持该精度，不要直接照搬此项设置。

对于上面同时使用 Megatron 分布式优化器、CPU 卸载和 GDN 的示例，在相同环境中将预检命令换成下面的形式。前一项失败时先修正该问题，再重新检查后续环节。两个探测都需要一次性进程，勿在运行中的 Ray worker 内执行。

```bash
DRY_RUN=1 bash "$SCRIPT" | python3 skills/easy-npu/scripts/check_runtime.py 16 --expect-backend megatron --optimizer-patch docker/npu_patch/megatron.patch --probe-optimizer --probe-gdn-prefill
```

## 实跑判定

| 环节 | 可用证据 | 出错时先查 |
| --- | --- | --- |
| 设备分配 | 容器可见逻辑设备数、Ray 注册资源、Relax 所需设备数一致 | 物理卡与逻辑卡的映射、可见设备、共卡资源组 |
| 训练服务 | HCCL 各 rank 初始化，建模、优化器和权重加载完成 | 最内层异常、依赖实际路径、权重格式与分片 |
| 采样服务 | 所有引擎启动、权重同步成功、第一批采样结果返回 | SGLang 参数、图捕获、KV 缓存、推理并发、评测数据 |
| 训练与恢复 | 训练步实际完成，loss 等数值有限，checkpoint 落盘并能恢复 | 全局 batch、奖励与优势、梯度、优化器状态、存储空间 |

记录当前 Ray Job 的状态和独立训练日志。平台显示 Running 可能只代表常驻 Ray 服务仍在，训练进程可以已退出。检查日志中第一处引发失败的异常和具体 rank，不要把清理阶段的错误当根因。对 Ray 初始化耗时告警，结合分片加载进度、设备内存变化和各进程日志判断是否卡住。显存按[显存指南](npu-memory-guide.md)分阶段采样。

## 对齐镜像里的 Megatron

[Dockerfile.npu](../../../docker/Dockerfile.npu) 先选定 `MEGATRON_COMMIT`，再应用 [megatron.patch](../../../docker/npu_patch/megatron.patch)。仅比较基线提交会漏掉补丁差异。当前仓库补丁包含 GDN 的 FP32 标记与优化器原生 FP32 分片的 detach 修复。在构建版本较早的镜像里，先对比实际导入文件和补丁，再判断是否需要更新镜像。

上例的 `--optimizer-patch` 对比实际导入的分布式优化器和指定补丁的 Git 文件版本。只在需要复现指定 Megatron 构建时开启。不同版本需要另行核实，FSDP Turbo 省略此项。即使原生 FP32 分片的叶子属性探测通过，混合 FP32/BF16 参数组也可能在保存时按错误顺序取出优化器状态。如果 `sharded_param_state_dp_reshardable` 报分片形状与区间长度不一致，检查构建参数组之后的 `model_param_group_index_map` 是否与优化器实际顺序一致。保留优化器保存和续训语义，不用 `--no-save-optim` 绕过。

临时验证时，若容器含同一基线的 Git 对象，可在仓库根目录的独立 Bash 会话中构造仅本次任务使用的副本。只在基线、Python ABI 和扩展源码一致时复用已编译的数据集扩展。以下例子限单机，`IMAGE_MCORE` 指向镜像内的 Megatron-LM 代码仓，`MEGATRON` 须在执行 `setup_910c_env` **之前**设置。应在 worker 的导入路径上再次验证。

```bash
set -eo pipefail
: "${IMAGE_MCORE:?set the absolute path to the image Megatron-LM checkout}"
base=$(sed -n 's/^ARG MEGATRON_COMMIT=//p' docker/Dockerfile.npu)
[[ $base =~ ^[0-9a-f]{40}$ ]]
git -C "$IMAGE_MCORE" cat-file -e "$base^{commit}"
patch_file="$PWD/docker/npu_patch/megatron.patch"
MEGATRON=$(mktemp -d)
export MEGATRON
git -C "$IMAGE_MCORE" archive "$base" megatron | tar -x -C "$MEGATRON"
(cd "$MEGATRON" && git apply --check "$patch_file" && git apply "$patch_file")
git -C "$IMAGE_MCORE" diff --exit-code "$base" -- megatron/core/datasets
for ext in "$IMAGE_MCORE"/megatron/core/datasets/helpers_cpp*.so; do
    if [[ -f "$ext" ]]; then cp "$ext" "$MEGATRON/megatron/core/datasets/"; fi
done
```

## 检查全异步权重同步

共卡使用的同步路径通过，仍需单独检查跨设备的分布式权重更新。若 `init_weights_update_group`、`pause_generation`、`flush_cache` 都成功，随后两个引擎的 `update_weights_from_distributed` 返回 HTTP 400 且发送端停在第一个 bucket，先核对[发送端](../../../relax/distributed/checkpoint_service/backends/device_direct.py)、SGLang 的更新会话要求以及[目标镜像补丁](../../../docker/npu_patch/sglang-npu.patch)。部分版本要求显式 begin/end 会话，当前仓库补丁支持 Relax 暂停生成并清缓存后的接收流程。引擎的健康检查通过并不能证明权重已经更新。不要在接收失败后反复启动同一配置。

在目标镜像使用全异步脚本的真实参数预检，给 `check_runtime.py` 增加 `--sglang-patch docker/npu_patch/sglang-npu.patch`，检查实际 SGLang 包中权重更新和缓存管理的两个文件版本。此选项用于复现指定镜像，其他版本需要按其接口单独核实。共卡、纯 SFT 不要求这两个文件与指定版本完全相同。

若使用上述单机隔离环境，确认本地已有目标 Git 对象、NPU 算子和 Python 依赖兼容后，可按 Dockerfile 在独立目录复核 SGLang 的 Python 源码。以下示例对应 Relax `998ecfcd`，换分支时重新核对提交和补丁。仅在独立 Bash 子进程中添加路径，核对 worker 路径，实跑验证权重同步、prefill 以及采样。

```bash
set -eo pipefail
: "${IMAGE_SGLANG:?set the absolute path to the image SGLang checkout}"
sgl_base=eef42710c4507a506bba4a16d473e10c120e3f7c
sgl_patch="$PWD/docker/npu_patch/sglang-npu.patch"
sgl_root=$(mktemp -d)
git -C "$IMAGE_SGLANG" archive "$sgl_base" python/sglang python/pyproject_npu.toml | tar -x -C "$sgl_root"
(cd "$sgl_root" && git apply --check "$sgl_patch" && git apply "$sgl_patch")
touch "$sgl_root/python/sglang/srt/__init__.py"
export PYTHONPATH="$sgl_root/python${PYTHONPATH:+:$PYTHONPATH}"
```

## 短测与恢复

以下四份 Qwen3.5-35B-A3B 脚本复用已经启动的 910C 单机 Ray。在 head 上从仓库根目录执行。确认 `MODEL_DIR/Qwen3.5-35B-A3B` 包含完整 HF 权重与分词器，`SAVE_DIR` 为可写的持久化目录，`HOST_IP` 和 `MASTER_ADDR` 指向本机通信地址。Ray Jobs 默认连接本机 8265 端口，可以用 `RAY_DASHBOARD_ADDRESS` 覆盖。按节点实际空闲设备数串行选择一种脚本。

| 脚本 | 训练配置 | 短测数据 |
| --- | --- | --- |
| [16 逻辑卡 GRPO](../../../scripts/training/text/run-qwen35-35B-A3B-16xnpu-dapo-colocate.sh) | TP 4、PP 2、EP 8、动态组批，两个 8 卡推理引擎 | 8 条提示，每条 4 次采样 |
| [8 逻辑卡 GRPO](../../../scripts/training/text/run-qwen35-35B-A3B-8xnpu-dapo-colocate.sh) | TP 4、PP 1、EP 8、固定微批，一个 8 卡推理引擎 | 8 条提示，每条 4 次采样 |
| [8 逻辑卡文本 SFT](../../../scripts/training/sft/run-qwen35-35B-A3B-8xnpu-text-sft.sh) | TP 4、PP 1、EP 8、动态组批，CPU 数据生产者 | 8 条 messages 对话，可指定 `SFT_MTP=1` |
| [16 逻辑卡全异步 GRPO](../../../scripts/training/text/run-qwen35-35B-A3B-16xnpu-dapo-async.sh) | 训练独占 8 卡，其余 8 卡运行两个 4 卡推理引擎 | 真实 DAPO，默认 4 轮，超采样 12 组，每轮提交 8 组 |

```bash
(
    set -eo pipefail
    umask 077
    : "${MODEL_DIR:?}" "${SAVE_DIR:?}" "${HOST_IP:?}"
    export MODEL_DIR SAVE_DIR HOST_IP MASTER_ADDR="${MASTER_ADDR:-$HOST_IP}"
    export NPU_SMOKE_TEST=1 NUM_ROLLOUT=1 SAVE_INTERVAL=1 RAY_NO_WAIT='' CLEARML_OFFLINE_MODE=1
    unset DRY_RUN NPU_SMOKE_RESUME SFT_MTP
    SCRIPT=scripts/training/text/run-qwen35-35B-A3B-16xnpu-dapo-colocate.sh
    TOTAL=16
    export EXP_NAME="$(basename "$SCRIPT" .sh)-$(date -u +%Y%m%dT%H%M%SZ)-$$"
    export DATA_DIR="$SAVE_DIR/$EXP_NAME-input"
    [[ ! -e "$SAVE_DIR/$EXP_NAME-smoke" ]]
    python3 skills/easy-npu/scripts/make_smoke_data.py "$DATA_DIR"
    DRY_RUN=1 bash "$SCRIPT" | python3 skills/easy-npu/scripts/check_argv.py "$TOTAL" --expect-backend megatron
    printf 'EXP_NAME=%s DATA_DIR=%s\n' "$EXP_NAME" "$DATA_DIR"
    LOG="$SAVE_DIR/$EXP_NAME.log"
    bash "$SCRIPT" 2>&1 | tee "$LOG"
    python3 skills/easy-npu/scripts/check_smoke.py grpo "$LOG" "$SAVE_DIR/$EXP_NAME-smoke" --response-limit 128
)
```

[数据生成器](../scripts/make_smoke_data.py) 只在新目录写入 64 对算术样本，两种数据使用同一题目和答案。共卡 GRPO 短测限制回复为 128 token，关闭 thinking 与训练前 AIME 评测，沿用 DAPO 奖励。默认评分器先找 `Answer:` 所在行，再提取框内整数。用[实际评分器](../../../relax/engine/rewards/math_dapo_utils.py)核对正确与错误的样例；如果 `pred` 均为 `[INVALID]`，先检查提示与回复格式。按 prompt 分组查看 `rollout_result/train/0.jsonl`，要求同一组中至少两条完整可解析的回答获得不同奖励，再确认日志中的 `train/grad_norm` 有限且大于零。GRPO 归一化后首步策略损失可能接近零，不能仅按 loss 大小判断。正式 GRPO 读取 `DATA_DIR/dapo-math-17k/dapo-math-17k.jsonl` 和 `DATA_DIR/aime-2024/aime-2024.jsonl`。文本 SFT 读取 `DATA_DIR/sft.jsonl`。不要把短测数据目录带入正式实验。

[结果检查器](../scripts/check_smoke.py)仅适用于这里的短测配置。[采样实现](../../../relax/engine/rollout/sglang_rollout.py)允许 completed 和 truncated 两种结束状态。检查器默认拒绝截断，指定 `--response-limit` 后仅接受恰好达到该长度的截断并单列数量。截断和格式错误均不参与有效组内差异的判定。阻塞提交正常退出后才运行。它检查训练指标、GRPO 采样和奖励、迭代号、元数据及非空分片；不解析模型和优化器的二进制内容。切换脚本时同步修改卡数及任务类型。普通 SFT 用 `sft`，单层 MTP 用 `mtp` 并检查 `$SAVE_DIR/$EXP_NAME-mtp-smoke`。MTP 必须有匹配的权重、非零辅助损失和梯度。

全异步示例复用[同模型 NPU 模板](../../../scripts/training/text/run-qwen35-35B-A3B-16xnpu-async.sh)，从[GPU 脚本](../../../scripts/training/text/run-qwen35-35B-A3B-16xgpu-async.sh)保留动态组批、partial rollout、每轮更新的传输次数和正式训练预算。短测跳过算术样本生成，保留真实 DAPO 的 `DATA_DIR`，设置 `NUM_ROLLOUT=4 SAVE_INTERVAL=4`，短测使用采样种子 43 和温度 1.15 以覆盖更多回答，正式脚本沿用默认种子和温度 1。短测每条回复最多 6144 token，上下文上限 8192，省略评测。使用 `--fully-async --step 3 --response-limit 6144` 逐轮检查，要求每一步的梯度范数有限且为正，整次运行中至少出现一组完整可解析的对错回答。按[异步传输实现](../../../relax/utils/utils.py)的成功日志核对每个训练分区各 8 组，再检查 32 个不同的样本组和最终检查点。partial rollout 会跨轮补齐数据，生成结果的文件编号和训练步可能不同。空轮可以没有文件，最终补齐的文件编号可能比最后一个训练步大 1。不能只凭某个文件缺失断定该步没有数据。不要把合成算术样本的短回复预算直接用于真实数据。一次 768 token 的 DAPO 测试中，64 条回复有 55 条被截断，第二步梯度为零。

默认短测会以 `$SAVE_DIR/$EXP_NAME-smoke` 同时作为保存和恢复目录。核对退出码、实际训练指标、保存迭代号和分片文件。若要测试续跑，固定上次打印的 `EXP_NAME`、`DATA_DIR` 和相同脚本，在相同的环境设置下使用 `NPU_SMOKE_TEST=1 NPU_SMOKE_RESUME=1 NUM_ROLLOUT=2 SAVE_INTERVAL=1` 再提交单步测试脚本，核对恢复的迭代和新的全局步数。不要再次生成数据或追加第二个 `-smoke`。使用独立实验目录，检查保存空间，完整模型和优化器状态可能占用数百 GiB。


延长短测时，`NPU_SMOKE_RESUME=1` 会要求存在可读的迭代标记，并显式选择 `--use-checkpoint-opt-param-scheduler` 沿用已保存的计划。检查第二步用 `--step 1`。对 64 条算术样本的 SFT 单步续训，加 `--sft-resume` 检查恢复迭代 0、数据位置从 8 推进至 16，以及本轮没有重复执行第 0 步。使用单独的续训日志，核实恢复的 `next_step`、epoch、数据位置以及输入文件摘要。不要改写原始数据文件。若用全异步的四轮短测续跑，目标总轮数需大于 4，并按新迭代号检查结果；对独立续训日志运行 `check_smoke.py --fully-async` 时，补充 `--start-step <续训起始步>`（例如续跑第 4 步时传 `--start-step 4 --step 4`）。

[调度器](../../../relax/backends/megatron/model.py)会按总轮数、每轮样本数和 GBS 计算训练计划。例如 SFT 每轮 8 条，直接把总轮数从 1 改到 2，会使衰减步数由 8 变成 16。若遇到 `OptimizerParamScheduler` 的迭代数冲突，先对照[恢复逻辑](../../../relax/backends/megatron/checkpoint.py)，确认应当沿用原计划还是换用新计划。正式任务默认保留原有严格检查；不自动覆盖调度器或丢弃优化器状态。
