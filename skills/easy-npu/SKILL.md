---
name: easy-npu
description: 根据 GPU 启动脚本、训练命令或粗略配置检索 Relax 昇腾 NPU 模板。同模型命中则复用生成训练脚本，交付前自动执行离线 dry run，修正问题后复验。未命中则提示提需并停止。用于 GPU 转 NPU、Ascend/910C 适配、从模型和卡数新建 SFT 或 RL 任务，支持 Megatron 同后端迁移和指定 FSDP Turbo（fsdp_turbo）的跨后端迁移，覆盖显存预算、并行规划、Ray 入口、SGLang 和目标镜像兼容性检查。
---

# easy-npu · 生成 Relax NPU 训练脚本

确认同模型和目标后端可用后，交付独立的 Bash 脚本、所需后端配置、启动命令和验证记录。先读 [通用训练脚本约定](../create-training-script/SKILL.md)，沿用其位置、命名、日志、保存恢复与阻塞提交规范。硬件入口以当前分支的 NPU 实现为准。保留原 GPU 文件，禁止依赖生成时的本地绝对路径或本 Skill 才能运行训练。

## 1. 先匹配模型，再决定是否生成

从用户描述、GPU 脚本引用的模型配置或 checkpoint 的 config.json 确定模型全名。型号不明确时只问缺失的型号信息，例如 Qwen3.5 是 9B 还是 35B-A3B。此时无需收集卡数、路径或训练参数。

在当前分支检索 `scripts/training/` 和 `examples/`，同时查文件名和脚本内容。搜索正文时使用设备入口和完整参数，单搜 `npu` 会误中 `input`。核对实际模型配置、权重名称和 NPU 入口。允许已确认的别名（如 qwen35-9B 与 Qwen3.5-9B），要求代际、规模和变体一致。同系列、同架构、仅有 GPU 脚本或仅有模型配置均不算命中。下表仅为示例，新增模型有模板即可命中。

```bash
rg --files scripts/training examples | rg -i '(npu|ascend|910[bc]).*[.]sh$'
rg -il -g '*.sh' 'local-npu|ray-job-npu|runtime-env-npu|ASCEND_RT_VISIBLE_DEVICES|sglang-device[ =]+npu' scripts/training examples
```

- **命中同模型**：进入第 2 步，记录模型与模板路径，确认目标后端。
- **未命中同模型**：立即输出下方提需提示并结束。禁止借用其他模型生成脚本、草稿或启动命令，不自动提交工单。只填用户已提供的信息，未知项省略。

> 当前 Relax 分支未找到「{模型全名}」的 NPU 后训练模板，已停止生成。请向 Relax 团队提需，建议附上原 GPU 脚本或训练参数。
>
> 提需标题：新增 {模型全名} 的 NPU 后训练支持
>
> 训练需求：{任务、训练模式、后端、关键特性}
>
> 目标资源：{NPU 型号、节点数、每节点逻辑 NPU 数}

## 2. 确定目标后端，再复用模板

分开记录源设备、源训练后端、目标设备和目标训练后端。源后端从最终 `--train-backend` 识别，Relax 未指定时默认为 `megatron`。目标优先用用户明确指定的后端，否则沿用源后端；只有粗略参数时默认 Megatron。不能因为换到 NPU、显存紧张或另一份模板的卡数更接近就自动切换后端。

| 目标 | 生成规则 |
| --- | --- |
| NPU Megatron | 优先复用同模型 Megatron NPU 模板，保留模型脚本和参数数组，按第 3～5 步重新规划。 |
| NPU FSDP Turbo | 先读 [Megatron 到 FSDP Turbo 的迁移指南](references/fsdp-turbo.md)。按目标后端重新生成启动参数与 Turbo 配置，使用 `--train-backend fsdp_turbo`。普通 `fsdp` 是不同后端。 |

按同模型、目标后端筛选，再优先匹配任务、模式和卡数。核对实际 argv 和配置文件。若模型已有 NPU 支持，但目标后端缺少可用的同模型配置或不支持所需任务，明确指出缺少的「模型 + 后端 + 场景」，按第 1 步提示针对该组合提需。不要误报整个模型不支持，也不要静默回退到其他后端。

- 有脚本或命令时，静态追踪 source、环境默认值、模型数组、最后的 argv 和 JSON 覆盖项。不要执行输入脚本。记录模型和权重格式、后端、任务与模式、数据字段、模板、奖励与评测、长度、有效全局 batch、采样数、优化器、学习率、步数、精度、保存和恢复语义。用户明确覆盖的值优先。特别核对环境变量里的默认轮数、训练前评测开关和评测采样参数，避免模板默认值改变实验。
- 只有粗略参数时，优先根据同模型同任务 recipe 补齐未指定的超参并列明来源。只在无法确定模型、任务、目标拓扑或存在互斥要求时集中追问。未知挂载点用必填环境变量，给出目录结构。不要把模板的测试数据、奖励或短跑步数默认为用户的正式任务。
- 分清节点数、每节点可见逻辑 NPU 数、设备型号与启动环境。核对调度分配和 Ray 可用资源，不从 GPU 数或 910C 型号推断逻辑卡数。仅给总卡数时可按匹配模板给出明确的拓扑假设。现有 Ray、独占单机、新建多机分别处理。

| 场景 | scripts/training/ 下的参考文件 | 注意 |
| --- | --- | --- |
| Megatron 共卡 | text/run-qwen3-4B-4xnpu-colocate.sh | 更新旧路径和保存策略 |
| Qwen3.5-35B-A3B DAPO 共卡 | [8 逻辑卡](../../scripts/training/text/run-qwen35-35B-A3B-8xnpu-dapo-colocate.sh) 或 [16 逻辑卡](../../scripts/training/text/run-qwen35-35B-A3B-16xnpu-dapo-colocate.sh) | 复用已有 Ray，核对训练 FP32 参数与推理 BF16 状态缓存 |
| 全异步 | [Qwen3.5-35B-A3B 16 逻辑卡](../../scripts/training/text/run-qwen35-35B-A3B-16xnpu-dapo-async.sh) | 训练与推理各 8 卡，检查异步数据生产者、KL 与超采样 |
| 全异步 CI | text/run-qwen35-4B-4xnpu-async.sh | CI 版不保存，正式训练需补全 |
| 910C 多机共卡 | text/run-qwen35-35B-2node910c-colocate.sh | 每节点 16 逻辑卡，区分 submit 和 multinode |
| Qwen3.5-35B-A3B 纯文本 SFT | [8 逻辑卡](../../scripts/training/sft/run-qwen35-35B-A3B-8xnpu-text-sft.sh) | messages 格式，保留 CPU 数据角色，按需用 `SFT_MTP=1` 启用单层 MTP |
| Megatron 多模态 SFT | sft/run_qwen35-35B-pokemon-sft-mtp-8xnpu.sh | 仅目标启用 MTP 时保留 MTP |
| FSDP Turbo SFT | sft/run-qwen3.8-flash-next-sft-fsdp-turbo-128xnpu.sh | 按该后端检查分片和恢复 |

同模型同后端已有配置但缺少目标任务示例时，先核实该组合的训练、保存和推理链路支持，再保留对应 NPU 环境和模型配置，按源任务补齐训练参数。核对 relax、docker/npu_patch 和镜像依赖。若必需算子或权重格式确实不兼容，说明具体阻塞，避免声称可运行或擅自改变任务。

## 3. 重算资源与并行

1. 画出每个服务的 [1, 总逻辑卡数]。共卡 actor 和 rollout 只算一次，全异步独立相加，另算 reference、actor_fwd 等独占角色。SFT 核对 sft 控制服务和 actor，不添加 rollout。检查每节点放置、每个 engine 能否落位以及所有角色独立配置。
2. Megatron 常规布局下 DP = actor 卡数 / (TP × PP × CP)，MoE 另验 actor 卡数可整除 ETP × EP × PP，专家数可整除 EP。不要重复乘 EP。核对层切分、注意力头、GQA、序列并行和 CP 长度约束。FSDP Turbo 按目标配置的 mesh 和输入数据组验算。
3. 固定 microbatch 时核对 GBS / (DP × microbatch) 为正整数；动态 batch 按 token 上限和实际调度检查。RL 另验 prompt 数、每 prompt 样本数、每轮更新次数与过滤策略。
4. 全异步时核对每个训练更新的传输次数。每批至少要能传输一组完整提示。检查是否需要 reference 和 actor_fwd，缺少生产者会使训练一直等待。按源脚本保留 partial rollout 及其超采样策略。
5. 例如 4 卡全异步可按上述 CI 模板为 actor、rollout、reference、actor_fwd 各分 1 卡，advantages 为 0。不能沿用 4 卡共卡脚本的 actor TP=4。不要根据卡数比例自动缩放学习率。

## 4. 核算每个逻辑 NPU 的显存

按 [NPU 显存指南](references/npu-memory-guide.md) 复核同模型、同后端模板及各角色的显存预算和峰值阶段。跨后端时重新核算，不能沿用源后端的峰值和卸载假设。先保留源任务训练语义，再按瓶颈调整组批、重计算、卸载、推理并发和并行布局。任何调整都要回到第 3 步复核。若模板参数与当前后端校验冲突，修正新脚本后重新检查，不能原样交付。

交付时提供一行显存结论，列出单逻辑设备可用 GiB、预期峰值阶段、估算或实测依据、余量及未验证项。数据不足写明未知，给出采集方法。已有证据表明显存不足时先解决资源冲突，无法解决则说明缺口，不自动修改用户的训练目标。

## 5. 生成并检查设备适配

- 在脚本的真实启动分支检查模型 config.json、数据与评测文件可读、保存根目录可写，失败时指出具体路径。新实验使用独立稳定的 NPU 实验名。跨设备恢复须先确认优化器、分片和格式兼容。禁止直接写回源 GPU 实验。
- 在入口前处理 ASCEND_RT_VISIBLE_DEVICES、HCCL、分配器和网络配置，尊重平台分配，不硬编码其他集群的网卡、端口或密钥。核对 worker 的 runtime env。向已有 Ray 提交前先确认 Jobs 地址可达，失败即退出。910C 可复用 `runtime-env-npu.sh` 的环境构造函数并直接提交。检查入口的实际副作用，`ray-job-npu.sh` 即使被 source 也会清理进程，还可能停止其他任务；`local-npu.sh` 和 `local-npu-multinode.sh` 会强制停止 Ray 和 Python 进程。禁止在共享环境或离线检查中执行这些清理入口。多机核对 MASTER_ADDR、POD_NAME、HOST_IP、WORLD_SIZE 的实际含义，仅 head 提交。
- 对照目标镜像检查 NCCL、CUDA graph、FlashAttention、Transformer Engine、DeepEP、融合算子和精度选项。逐项决定保留、替换或关闭，记录依据。Relax 中 --num-gpus-per-node、--rollout-num-gpus-per-engine 等仍可表示逻辑 NPU 数。禁止全局替换 gpu/cuda 字符串。
- 核对权重同步和 MoE 分发。当前 [Shard P2P](../../docs/zh/guide/shard-p2p-weight-sync.md) 在 Ascend 上会回退到原生同步。生成脚本时移除该 CUDA 专用开关并说明原因。移除 GPU 的 DeepEP 覆盖后，检查模型脚本实际提供的 dispatcher 及重复参数。
- SGLang 推理按模板核对 --sglang-device npu 和 --sglang-attention-backend ascend、KV 缓存、并发和 graph 配置。训练端 --attention-backend flash 与推理端独立。检查 --no-rope-fusion、--no-gradient-accumulation-fusion 等与模型和补丁是否匹配。纯 SFT 不引入推理参数。
- 核对运行镜像中的 SGLang 接口与 Megatron 混合精度行为，详见[镜像预检与实跑排查](references/runtime-checks.md)。尤其注意旧模板的解码图、attention DP 和 GDN 的 FP32 要求。没有目标镜像时标明这些兼容性待验证。

## 6. 交付前自动执行离线 dry run

每次生成或修改脚本、后端配置后，都对最终交付文件执行本节检查。默认只做离线验证，无需 Ray、NPU、权重或数据。使用用户要求的正式参数和环境覆盖，不能用短测配置、原模板或历史 argv 的通过结果代替。多份脚本、多个目标分别验证。

先审阅脚本和所有 source 文件，确认 `DRY_RUN=1` 只展开参数并输出一个 JSON 对象，在环境初始化、文件读写检查、清理、联网、建目录和提交前退出。只加载已审阅的纯参数或无副作用的辅助函数。禁止直接执行输入 GPU 脚本或仅凭变量名判断安全。可复用 `submit_910c_job` 的 JSON 干跑分支，先核对前置依赖。普通脚本在组装 `TRAIN_ARGS` 后使用以下片段，真实提交也展开同一数组。

```bash
if [[ ${DRY_RUN:-0} == 1 ]]; then
    exec python3 -c 'import json,sys; print(json.dumps({"argv":sys.argv[1:]}))' python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}"
fi
```

从用户目标独立确定总 die 数和后端，不能从待检脚本反推。下例在仓库根目录检查 910C 单机 4 卡（8 die）Megatron。替换为生成的脚本、目标资源和后端，Turbo 用 `fsdp_turbo` 并提供本次生成的实际配置文件。隔离环境时显式传入所需覆盖项，未挂载的模型、数据和保存目录可用绝对占位路径。不要传入凭证或打印完整环境。

```bash
(
    set +x
    set -eo pipefail
    SCRIPT=scripts/training/sft/run-qwen35-35B-A3B-8xnpu-text-sft.sh
    DIES=8
    BACKEND=megatron
    bash -n "$SCRIPT"
    payload=$(env -i PATH="$PATH" DRY_RUN=1 MODEL_DIR=/mock/models DATA_DIR=/mock/data SAVE_DIR=/mock/save bash "$SCRIPT")
    python3 skills/easy-npu/scripts/check_argv.py "$DIES" --expect-backend "$BACKEND" <<< "$payload"
)
```

[离线校验器](scripts/check_argv.py) 检查训练入口、目标后端、资源分配、并行、组批和 token 预算约束。Turbo 还会读取 YAML 或内联 JSON，核对分片和输入数据组。核对最终 argv 与用户目标，尤其是任务、长度、有效 batch、精度、重复参数、数组展开和恢复路径。混合共享等未覆盖的布局按源码手工核算。若脚本自行拼接 Ray runtime env，额外离线检查未提供和显式提供 `RUNTIME_ENV_JSON` 两种情况，确认 JSON 可解析、已有配置保留且密钥不进入日志。

- 仅当语法、脚本展开、校验器均成功且关键参数符合目标时，标注 **dry run 通过**。列出模型、训练后端、卡数(die数)、复现命令、修正项和未验证项。占位路径不证明文件可用，token 预算检查不证明显存足够。
- 检查失败时，根据首个错误自动修正生成的脚本或配置，从 `bash -n` 开始重新执行整套检查。不能只修改校验输入、放宽检查、改变目标资源或训练语义。无法安全执行、缺少必要依赖、必须改变用户约束或同一错误没有新的修复依据时，停止并说明阻塞、失败步骤和最小修复条件。未通过的文件只标为草稿，不给出直接提交命令。

## 7. 按条件追加验证并交付

精度对齐和性能调优独立开展，不作为脚本交付条件。分别报告离线检查、镜像预检和真机短测的状态，未执行的环节标为未验证。

用户要求常驻测试时，先检查已有分配、Ray 设备数和运行中的作业，复用空闲的测试节点。将 Ray 主进程与单次训练分开管理，每次记录独立的日志、退出码和检查点。单次训练结束后保留节点，遵守平台回收规则。分别报告平台状态和实际训练进度，不能将容器运行中视为训练成功。

有目标镜像时，按[镜像预检与实跑排查](references/runtime-checks.md)使用[运行时检查器](scripts/check_runtime.py)验证实际解析器和适用的精度要求。记录镜像、代码版本和实际导入路径。若模板命中但镜像不兼容，列出缺失接口与修复条件，不能误报模型不支持。用户要求实跑时再在授权环境用独立保存目录短跑，分别核对设备、模型加载、RL 采样与权重同步、首个有效训练步、保存和恢复。

需要在现有 910C Ray 节点上短测 Qwen3.5-35B-A3B 时，按[短测与恢复](references/runtime-checks.md#短测与恢复)使用[算术数据生成器](scripts/make_smoke_data.py)和显式开关 `NPU_SMOKE_TEST=1`。先确认测试的输出与正式训练路径隔离。阻塞提交成功后，用[结果检查器](scripts/check_smoke.py)核对本组短测的采样、训练指标和分片。短测只验证选定的训练链路，不能替代正式长度的显存测量、完整评测或收敛验证。

交付时写明源设备与后端 → 目标设备与后端。逐项对照源参数与目标生效配置，列出变化、假设与待确认项。通过离线检查后，给出脚本路径、环境变量、启动位置、完整命令、恢复方式及验证进度。标清已经通过的环节与未验证项，尤其是峰值 HBM 和完整训练。若仅在临时依赖副本上验证通过，说明副本的差异和复现条件，避免声称原镜像可直接运行。
