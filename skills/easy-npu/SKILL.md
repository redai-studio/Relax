---
name: easy-npu
description: 将 Relax GPU 启动脚本、训练命令或粗略配置迁移为昇腾 NPU（910C 等）训练脚本。优先命中同模型 NPU 模板；无同模型模板时，只要仓库有该模型配置或用户提供 GPU 脚本，即结合 NPU 显存指南与开关对照按目标卡型 HBM 预估并行与卸载、规范改好开关，同样强制通过离线 dry run 后交付候选脚本与用户自验证提示清单。仅在缺少模型定义、后端能力硬冲突或显存下界超限时停止并提示提需。数据格式默认支持。
---

# easy-npu · 生成 Relax NPU 训练脚本

本 Skill 聚焦**脚本转换与离线 dry run**：确认迁移路径可行后，交付通过离线 dry run 的独立 Bash 脚本、所需后端配置、启动命令、参数变更说明和用户自验证提示清单。默认源任务数据格式已兼容 Relax，不额外做数据转换或数据审计；实机显存、目标镜像兼容、首步训练、精度对齐与性能调优不作为默认交付阻塞项，由用户按提示自验证，遇到问题再针对性调整。先读 [通用训练脚本约定](../create-training-script/SKILL.md)，沿用其位置、命名、日志、保存恢复与阻塞提交规范。硬件入口以当前分支的 NPU 实现为准。保留原 GPU 文件，禁止依赖生成时的本地绝对路径或本 Skill 才能运行训练。

## 1. 判断迁移路径（命中模板 vs 显存预估迁移）

从用户描述、GPU 脚本引用的模型配置或 checkpoint 的 `config.json` 确定模型全名。型号不明确时只问缺失的型号信息，例如 Qwen3.5 是 9B 还是 35B-A3B。

先在当前分支检索 `scripts/training/` 和 `examples/` 中的同模型 NPU 模板（搜索正文用设备入口和完整参数，单搜 `npu` 会误中 `input`），再检查 `scripts/models/`、GPU 脚本或用户提供的模型结构配置：

```bash
rg --files scripts/training examples | rg -i '(npu|ascend|910[bc]).*[.]sh$'
rg -il -g '*.sh' 'local-npu|ray-job-npu|runtime-env-npu|ASCEND_RT_VISIBLE_DEVICES|sglang-device[ =]+npu' scripts/training examples
rg --files scripts/models configs/turbo_config
```

按以下三档决策，不再“无同模型 NPU 模板即一刀切停止”：

- **路径 A · 命中同模型 NPU 模板（优先）**：复用同模型 NPU 模板，参考 [NPU 显存指南](references/npu-memory-guide.md) 与 [NPU 开关对照](references/npu-switches.md) 按第 2～6 步调整参数并通过离线 dry run。
- **路径 B · 无同模型 NPU 模板，但有仓内模型配置（`scripts/models/<model>.sh`）或用户提供 GPU 脚本**：**允许直接迁移为候选脚本**。按 [NPU 显存指南](references/npu-memory-guide.md) 结合目标卡型单 die 显存（910C 默认 `64 GiB/die`）估算常驻权重、梯度与推理静态池下界并规划 TP/PP/EP/CP 与 CPU 卸载，按 [NPU 开关对照](references/npu-switches.md) 逐项替换 910C 入口、环境变量和训练/推理开关，**同样强制通过第 6 步离线 dry run**（含 `check_argv.py` 的单 die HBM 估算与禁用开关拦截）。交付时醒目标注「无同模型 NPU 模板 · 基于卡型显存预估与 910C 开关基线生成」，并提示用户上机核对镜像算子支持与首步显存。
- **路径 C · 触发硬阻塞时才停止并输出提需文案**（不编造参数、不交付必 OOM 或后端不支持的脚本）：
  1. 仓库既无该模型配置（`scripts/models/` / `configs/turbo_config/`），用户也未提供 GPU 脚本或架构参数；
  2. 目标后端存在明确架构不支持的能力冲突（如指定 `fsdp_turbo` 但任务要求 `--fully-async`、`--hybrid`、LoRA 或 reference KL）；
  3. 按目标卡型单 die HBM 预估，给定 die 数连模型常驻权重+梯度下界都装不下（即使开启全重计算与 `--optimizer-cpu-offload`），且无法通过调整并行或扩容解决。

触发路径 C 停止时输出下方提需模板（未知项省略）：

> 当前无法直接生成「{模型全名}」的 NPU 迁移脚本，阻塞原因：{缺少模型配置 / 后端能力不支持 / 单 die 显存下界超限}。建议向 Relax 团队提需并附上原 GPU 脚本或训练参数。
>
> 提需标题：新增 {模型全名} 的 NPU 后训练支持
>
> 训练需求：{任务、训练模式、后端、关键特性}
>
> 目标资源：{NPU 型号、单 die 显存、节点数、每节点逻辑 NPU 数}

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
4. 全异步时核对每个训练更新的传输次数。每批至少要能传输一组完整提示。纯全异步 RL 必须在 `--resource` 中包含 `advantages` 生产者（通常为 `"advantages": [1, 0]`），缺失会导致 Actor 首步一直等待；另按需检查 `reference` 和 `actor_fwd`。按源脚本保留 partial rollout 及其超采样策略。
5. 例如 4 卡全异步可按上述 CI 模板为 actor、rollout、reference、actor_fwd 各分 1 卡，advantages 为 0。不能沿用 4 卡共卡脚本的 actor TP=4。不要根据卡数比例自动缩放学习率。

## 4. 核算每个逻辑 NPU 的显存

按 [NPU 显存指南](references/npu-memory-guide.md) 复核同模型、同后端模板及各角色的显存预算和峰值阶段。跨后端时重新核算，不能沿用源后端的峰值和卸载假设。先保留源任务训练语义，再按瓶颈调整组批、重计算、卸载、推理并发和并行布局。任何调整都要回到第 3 步复核。若模板参数与当前后端校验冲突，修正新脚本后重新检查，不能原样交付。

交付时提供一行显存结论，列出单逻辑设备可用 GiB、预期峰值阶段、估算或实测依据、余量及未验证项。数据不足写明未知，给出采集方法。已有证据表明显存不足时先解决资源冲突，无法解决则说明缺口，不自动修改用户的训练目标。

## 5. 生成并检查设备适配

- 在脚本的真实启动分支检查模型 config.json、数据与评测文件可读、保存根目录可写，失败时指出具体路径。新实验使用独立稳定的 NPU 实验名。跨设备恢复须先确认优化器、分片和格式兼容。禁止直接写回源 GPU 实验。
- 在入口前处理 ASCEND_RT_VISIBLE_DEVICES、HCCL、分配器和网络配置，尊重平台分配，不硬编码其他集群的网卡、端口或密钥。核对 worker 的 runtime env。向已有 Ray 提交前先确认 Jobs 地址可达，失败即退出。910C 可复用 `runtime-env-npu.sh` 的环境构造函数并直接提交。检查入口的实际副作用，`ray-job-npu.sh` 即使被 source 也会清理进程，还可能停止其他任务；`local-npu.sh` 和 `local-npu-multinode.sh` 会强制停止 Ray 和 Python 进程。禁止在共享环境或离线检查中执行这些清理入口。多机核对 MASTER_ADDR、POD_NAME、HOST_IP、WORLD_SIZE 的实际含义，仅 head 提交。
- 对照目标镜像检查 NCCL、CUDA graph、FlashAttention、Transformer Engine、DeepEP、融合算子和精度选项。逐项决定保留、替换或关闭，记录依据。Relax 中 --num-gpus-per-node、--rollout-num-gpus-per-engine 等仍可表示逻辑 NPU 数。禁止全局替换 gpu/cuda 字符串。
- 核对权重同步和 MoE 分发。[Shard P2P](../../docs/zh/guide/shard-p2p-weight-sync.md) 在 910C 上仅在已适配的分支与后端（如 FSDP Turbo / NPU Shard P2P 支持）生效，其他场景会回退到原生同步；迁移脚本时按目标镜像与后端确认是否保留，未适配时移除该开关并说明原因。移除 GPU 的 DeepEP 覆盖后，检查模型脚本实际提供的 dispatcher 及重复参数。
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

[离线校验器](scripts/check_argv.py) 检查训练入口、目标后端、资源分配、多机 `--nnodes × --num-gpus-per-node` 与默认 actor 布局推导、并行与头数/层数（含首尾非均匀 PP 切分）/专家数整除、SGLang 单 engine 与 PP 整除、全异步 `advantages`/`reference`/`actor_fwd` 生产者与动态组批 mini-batch 整除约束、SFT 静态/动态组批与 token 预算约束、按目标卡型单 die HBM（默认 910C `--device-hbm-gib 64`）估算 Megatron 常驻显存下界（兼容 Adam 默认分布式优化器、`--optimizer-offload-fraction`、首尾 PP 阶段 Embedding 分布、参数冻结/LoRA 以及 SGLang attention DP / 量化提示），以及 910C 禁用项（自动拦截残留 DeepEP/`flex` dispatcher、重复 `--moe-token-dispatcher-type`、非 `ascend` 的 `--sglang-attention-backend`，并对 Shard P2P 输出兼容性警告）。Turbo 直接复用后端 `validate_fsdp_turbo_args` 与 `PerformanceConfig.from_dict`，按入口顺序推导 batch 并结合 payload `runtime_env` 核对 `RELAX_SFT_ROUTER_FP32`、分片（含 packed GRPO 的 Ulysses 并行）、输入数据组及 YAML 中的 `optimizer` 配置；若干跑 JSON 同时包含 `runtime_env`，自动校验其结构与敏感 key（如 `WANDB_API_KEY`、`SGLANG_ADMIN_API_KEY`、`CLEARML_API_*` 等）脱敏。路径 A（有模板）与路径 B（无模板显存预估）**必须执行完全相同的离线 dry run**。核对最终 argv 与用户目标，尤其是任务、长度、有效 batch、精度、重复参数、数组展开和恢复路径。混合共享等未覆盖的布局按源码手工核算。若脚本自行拼接 Ray runtime env，额外离线检查未提供和显式提供 `RUNTIME_ENV_JSON` 两种情况，确认 JSON 可解析、显式覆盖优先保留且密钥不进入日志。

- 仅当语法、脚本展开、校验器均成功且关键参数符合目标时，标注 **dry run 通过**。列出模型、训练后端、卡数(die数)、复现命令、修正项和未验证项。占位路径不证明文件可用，token 预算检查不证明显存足够。
- 检查失败时，根据首个错误自动修正生成的脚本或配置，从 `bash -n` 开始重新执行整套检查。不能只修改校验输入、放宽检查、改变目标资源或训练语义。无法安全执行、缺少必要依赖、必须改变用户约束或同一错误没有新的修复依据时，停止并说明阻塞、失败步骤和最小修复条件。未通过的文件只标为草稿，不给出直接提交命令。

## 7. 交付与用户自验证提示（按需追加实跑）

默认交付以**离线 dry run 通过**为完成标准。精度对齐、性能调优、镜像实测与真机短测不作为默认交付条件；仅在用户明确要求上机排查或短测时，再按 [镜像预检与实跑排查](references/runtime-checks.md)（`check_runtime.py`、`make_smoke_data.py`、`check_smoke.py`）执行。

交付时必须写明：
1. **迁移对照与启动方式**：标注迁移路径（同模型模板 / 无模板显存预估）、源设备与后端 → 目标设备与后端、关键参数与开关变更表、假设与待确认项、脚本路径、环境变量、启动命令及续训方式；标明离线 dry run 通过及单 die 显存下界估算结果。
2. **用户自验证提示清单**（供用户上机后自行核对，遇问题再针对性回溯调整）：
   - **镜像与补丁核对**：按目标镜像确认 SGLang（`--sglang-cuda-graph-bs-decode`、`--sglang-attn-dp-size`、全异步 `sglang-npu.patch`）、Megatron（`mark_keep_in_fp32`、`megatron.patch` 优化器卸载修复）或 FSDP Turbo 定制算子版本是否匹配；路径 B（无模板）额外核对目标镜像支持该模型架构与算子。
   - **显存与首步训练**：Dry run 不证明含激活与 KV 缓存后的总显存足够，上机先跑 1–2 步并用 `npu-smi info` 与日志 `Step-Memory-Peak` 核对正式长度下的最重 die 峰值 HBM 与余量。
   - **RL 专项核对（仅 RL 任务）**：若开启 `--sglang-mamba-ssm-dtype bfloat16`，自检首轮采样输出与训推数值稳定性；若使用外部 HTTP Judge 或 Tool 服务，检查 `setup_910c_env` 中 `unset http_proxy` 是否影响连通；确认首轮采样与权重同步成功。
   - **路径、续训与多机环境**：确认 `MODEL_DIR` / `DATA_DIR` / `SAVE_DIR` 可访问且 `EXP_NAME` 独立不覆盖原 GPU 实验；多机场景核对网卡（`HCCL_SOCKET_IFNAME`）、端口范围及 Ray Jobs 地址可达。
