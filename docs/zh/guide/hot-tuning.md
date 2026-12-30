# 热调优（Hot-Tuning）

一个算子在小张量上跑得更快，把它换进训练作业后，通信、重计算和数据打包仍可能占去大部分时间。Relax 支持在同一个 Megatron 监督微调（SFT）作业里先测原实现，再试候选，最后切回原实现做对照。对强化学习作业，也可以用同一组 SGLang 推理卡试另一种副本布局，观察切换开销和新布局的表现。

## 选择作业模式

启用热调优时，在 `--custom-config-path` 指定的 YAML 顶层明确设置 `hot_tune.mode`。漏填或填错会拒绝启动，运行中不能切换。两种模式都禁止启用 `--use-fault-tolerance` 和 `--use-health-check`，以防故障触发自动重启。

- `runtime` 用于正式训练的 Tier 1 调整。可在启动预算内调整 SFT 和 GRPO 组批、Rollout 请求并发，还可调整 Hybrid 补样量与推权间隔、SGLang 预留池内的调度上限。更新保留进程、模型、优化器和训练进度。组批会影响浮点累加顺序，采样和推权调度可能改变样本与策略版本，仍需跟踪收敛表现。
- `benchmark` 开放 Tier 1、2、3，用于测量 MFU 等性能指标。以下算子、拓扑和角色启停实验使用此模式。结果和检查点可能不正确，选定配置后请从头开始正式训练。

使用原生 SGLang 生成路径和固定受管推理池时，设置 `hot_tune.rollout: {}` 即可调整客户端请求并发。可保留 EAGLE、训练 MTP 和 decode CUDA Graph。Megatron Hybrid 与全异步作业在推权准备时生效，同步共卡、Rollout-only 和其他没有该回调的后端在下一批生成前生效。缩容不会取消已发出的请求。

EAGLE 的固定引擎池可用 `hot_tune.rollout.running_capacity` 预留请求容量。`runtime` 支持容量内调整 `max_running_requests`。`benchmark` 还可改调度策略、预填充请求数、固定容量内的分块大小和已捕获解码图的回放上限。按 `scheduler.fields` 选择，可先按独立 DP 副本灰度再推全。同步共卡在生成前生效，Hybrid 和全异步在推权准备时生效。此路径不开放 TP 切换、引擎重建、Rollout 算子替换或推测步数变更。两种模式的 Hybrid 作业都可以调整补样量。关闭 Rollout 卸载时可调推权间隔，评估步仍会推权。以 `GET /rollout/updates` 返回的 `targets` 为准。

## 三个驻留层级

“驻留”描述一次变更后哪些状态仍留在运行中的作业里。三个 Tier 的区别是改动的范围。同一套在线接口可以承载三个层级，判断时要看算子、训练组或推理副本实际发生了什么。

| 层级 | 可以试什么 | 哪些状态保留，哪些会变 |
| --- | --- | --- |
| **Tier 1 · 在线参数调整** | 改 SFT 每卡打包的 token 预算、Rollout 请求并发，或 Hybrid 模式下新一轮要补充的样本数。 | 沿用进程、模型权重和算子。新参数影响后续组批或请求分发，无需重建副本。 |
| **Tier 2 · 固定拓扑算子热替换** | 在作业开放的调用点替换交叉熵或 Gated DeltaNet（GDN）实现，或试用 SwiGLU 融合。 | 训练进程、模型权重和优化器保持驻留。只替换局部计算，候选需要时才编译、预热或捕获局部 CUDA Graph。回退算子不会撤销已完成的优化器更新。 |
| **Tier 3 · 并行布局与副本重配置** | 训练侧调整张量并行（TP）、流水线并行（PP）、上下文并行（CP）或专家并行（EP）。推理侧可调整 SGLang 副本的 TP，也可改变需要重建副本的引擎参数。 | 保留作业和 GPU。训练侧只重建训练组。Rollout 按需排空并替换副本，同步权重后恢复服务。 |

调整 `rollout.request_concurrency` 只改变客户端的请求分发预算，属于 Tier 1。`benchmark` 预留池在调度器允许的范围内原地调整 `chunked_prefill_size` 也属于 Tier 1。在支持重建的作业中，修改 `mem_fraction_static` 需要重建推理副本，即使 TP 不变也属于 Tier 3。

作业启动时决定开放哪些能力。SFT 通过训练配置中的 `sft_updates` 启用，Rollout 在同一份 YAML 中配置 `hot_tune: {mode: runtime, directory: ./updates, rollout: {}}`，控制目录为相对 YAML 的 `./updates/rollout`。SFT 客户端可以查询 `GET /actor/sft/call-sites`，确认当前作业注册了哪些算子及其调用约定（ABI）。Rollout 客户端可以从 `GET /rollout/updates` 的 `targets` 查看哪些配置可改。四卡 TP 布局切换要求 Megatron 使用[全异步](./fully-async-training.md)或[混合](./hybrid-training.md)模式，且 SGLang 在同一节点使用四张编号连续的固定 GPU。

## SFT 如何判断一个候选值得留下？

以替换交叉熵为例，先用原生实现积累至少三个可比较的基线步。将审查过的候选源码放入作业的可信目录，用调用点、ABI 和 SHA-256 登记工件，再以返回的工件 ID 提交计划。训练进程会执行这段 Python，目录只应向可信发布者开放写权限。登记完成时训练仍用原算子，提交受支持的计划后，各训练进程（rank）才会在训练步边界切换实现。

试验的目标由你选。可以仅测量候选的表现，也可以要求吞吐至少提升一定比例。接近显存上限时，还可以同时规定要省下多少显存、最多能接受多少吞吐损失。三种方式都检查损失与梯度范数。预热步不计入性能窗口，训练吞吐按窗口内的总 token 数除以总训练时间计算。通过验收会收到 `verified`，候选可以继续生效。交叉熵示例客户端此时会主动请求回退，方便再测一段原生基线。如果在优化器更新前检测到损失或梯度范数越界，会话会恢复原算子和随机数状态，用原实现重跑当前批次。如果到计时结束才发现性能未达标，则恢复算子，**已经完成的优化器更新会保留**。

在新作业里复用选定的算子时，保留候选源码、摘要和调用点。新作业先用原生算子建立自己的基线，再登记同一份源码并通过在线接口应用。工件登记、计划和回执都属于各自的作业。启动配置不能让这个候选从第一步生效。

下面两组 OpenSearch-VL 试验均使用八张 H20。第一组展示了可复测的收益，第二组展示了什么时候应该停在上一个实现。

| 试验 | 实测 | 如何解读 |
| --- | --- | --- |
| Qwen3.5-35B-A3B，在 TP2、CP2 布局下更换 GDN 的 token 交换实现 | 首轮端到端吞吐从 17,270 升到 18,399 tokens/s（+6.54%）。独立复测从 19,104 升到 20,568（+7.66%）。 | 每轮都在同一作业里交替运行原生和候选实现。窗口使用连续批次，token 数有差异，提升幅度只代表这些窗口。 |
| Qwen3.5-9B，先试编译版线性交叉熵，再在它上面试 CUDA Graph | 编译版相对原生实现的整步吞吐从 14,108 升到 14,618 tokens/s，平均训练模型算力利用率（MFU）从 67.05% 升到 69.49%。随后加入 CUDA Graph 仅再提升 0.37%。 | 第二次试验以编译版为基线。额外收益未达到设置的门槛，作业自动切回编译版。 |

**训练布局切换会重启训练组。** RL 只重建 Actor，从检查点恢复模型、优化器和训练进度，Rollout 保留。SFT 从固定的 HF 初始权重重新开始，便于比较不同布局。两者都可调整 PP，保持总卡数不变。RL 更改 TP、PP、EP 或 ETP 需要在启动时开启 `--dist-ckpt-optim-fully-reshardable`。TP 或 PP 改变时不恢复随机数状态。

SFT 启用 `sft_updates.parallel_topology` 后，也可以通过 `role.reconfigure` 调整 Actor 配置。例如，在分布式、精度感知的 Adam 上提交 `{"optimizer_cpu_offload":true}`。应用和回退都从固定 HF 权重重新初始化训练组，丢弃当前训练进度。首个有效优化器步完成后才返回 `verified`。

## Rollout 换一次布局要等多久？

以 Qwen3-4B 在 DAPO Math 上的全异步作业为例，八张卡里四张用于训练，另四张用于推理。初始推理池是四个 TP1 副本，每个副本占一张卡。切换后是两个 TP2 副本，每个副本占两张卡。可用 GPU 总数始终不变。

提交切换后，Relax 等待权重同步，在这个示例中分批排空旧副本并替换。新副本拿到预期权重、完成一次生成探测、重新接入路由后，切换才算完成。从服务端受理请求到生成回执，切至 TP2（`applied`）用了 **170.8 秒**，回退至 TP1（`rolled_back`）用了 **123.8 秒**。两次计时都包括等待同步和恢复服务的开销。如果要判断哪种布局生成得更快，还需要在两种布局稳定后，分别对相似的请求负载计时。只调整请求并发上限时，无需替换副本。

同步 Megatron colocate 作业还支持[在 Rollout 和 GenRM 之间调配副本](https://github.com/redai-studio/Relax/blob/main/examples/hot_tune/http-api.md#共卡模式下调整-rollout-和-genrm)。只调整副本数时，可以在采样期间预热新副本，随后在权重同步时接入。

## 热调优与角色重启 {#role-lifecycle}

如果要改的算子或配置已经出现在 `targets` 中，可直接提交该目标。修改 Megatron 训练循环或 SGLang 引擎源码时，选择 `role.lifecycle`，在同一作业内停止并重建目标角色。SFT 的算子调用点只在启用了相应执行器的作业中开放。GRPO 作业能重启 Actor，并不意味着它也开放了 SFT 算子。

先按[手动停止和重启角色](./inference-recovery.md#role-restart)检查作业条件。在训练 YAML 中为本次作业指定独占的共享目录和集群内唯一的维护标识。

```yaml
hot_tune:
  mode: benchmark
  directory: ./hot-tune
  maintenance_id: grpo-dev-01
```

如需同时启用 Rollout 更新，在 `hot_tune` 下添加 `rollout: {}`。等待当前操作完成后再提交下一项变更。

常驻的 `/hot-tune` 入口在角色停止后仍可用。使用 `./hot-tune/http-token.json` 中的 `token` 做 Bearer 鉴权。先查 `GET /hot-tune/roles`，再查 `GET /hot-tune/roles/{role}`。只有 `targets` 中列出 `role.lifecycle` 的角色才能完整启停。

若要改配置并自动重启，查看 `targets["role.reconfigure"].fields`，在 `candidate` 中提交该角色支持的配置差异。例如 Actor 可用 `{"pipeline_model_parallel_size":2}` 试验 PP2。成功后可用执行 ID 回退，详见[角色重配置](https://github.com/redai-studio/Relax/blob/main/examples/hot_tune/http-api.md#改配置并重启角色)。

要在 Actor 重启时切换 `optimizer_cpu_offload`，使用分布式、精度感知的 Adam 和 FP32 主权重。BF16 任务从 GPU 优化器开始时需在启动命令中加上 `--no-store-param-remainders`，保证两种优化器使用相同的检查点表示。

1. 以 `U=/hot-tune/roles/actor/updates` 为例，用当前 `active_revision` 向 `POST U/plan` 提交 `role.lifecycle` 和候选 `{"action":"stop"}`。查到 `planned` 后，向 `POST U` 提交计划 ID 和同一版本号。
2. 用执行 ID 查询 `GET U/{id}`。等到 `stopped` 后修改源码。保存**停止操作的执行 ID** 作为 `stop_id`。
3. 重新读取版本号，用 `{"action":"start","stop_id":"<stop-apply-id>"}` 再次规划、提交和查询。启动成功后检查 `running` 和新的 `generation`。停止和启动成功各推进一次版本。生命周期操作不支持 `rollback`。

维护 Rollout 时，把路径中的 `actor` 换成 `rollout`。新引擎会恢复可重放的配置，例如已生效的 TP 布局。若有生效中的 GDN 算子替换，请先回退该算子再停止 Rollout。重启后核对布局和版本，再用原更新 ID 和当前版本回退仍可回退的配置。详见 [HTTP 请求示例](https://github.com/redai-studio/Relax/blob/main/examples/hot_tune/http-api.md)。

## 在线更新架构

Tier 用于描述变更对作业的影响。SFT 计划回执里的 `plan.level` 是执行器为这次操作给出的实现级别，例如整组切换会返回 `level: 6`，它重建训练组，属于 Tier 3。

从 `relax/hot_tune/api.py` 的 `HotTuneControl.plan` 开始读。先看角色和目标，再找执行变更的线程。统一入口 `/hot-tune/roles/{role}/updates` 和兼容入口 `/actor/sft/updates`、`/rollout/updates` 共用对应角色的目录和版本。SFT 训练暂停时，两个在线入口都能通过 Actor 生成训练组重配置计划。应用计划仍要等到步边界。独立 HTTP 桥只读写文件，无法唤醒 Actor。

```mermaid
flowchart TB
    API["HotTuneControl · 作业级 HTTP"]
    Legacy["Actor / Rollout · 兼容 HTTP"]
    API --> U["UpdateControl · 校验、去重、入队"]
    Legacy --> U
    U --> S[("训练目录 · JobUpdateState")]
    U --> R[("Rollout 目录 · JobUpdateState")]
    S -->|进程内更新| W["MegatronUpdateSession · 各 rank 训练线程"]
    S -->|SFT 训练组重配置| T["SFTTopologySwitch · Actor 步边界"]
    R --> M["RolloutUpdateSession · RolloutManager"]
    API -->|GRPO 角色启停或重配置| L["InferenceRecoveryState · 串行准入"]
    L --> C["Controller · 等待排空、重建和恢复"]
    W -->|执行证据不通过| Undo["各 rank 恢复原实现"]
    T -->|启动失败| Old["恢复原训练组"]
    M -->|发布失败| Sync["恢复原引擎、重新同步并验证"]
```

### 谁能改变状态

| 场景 | 执行位置和状态归属 | 失败时先查什么 |
| --- | --- | --- |
| 训练线程内更新 | `sft/session.py` 和 `grpo.py` 分别组装目标。`megatron/session.py` 负责跨 rank 准备、提交和核验，`megatron/trial_step.py` 采集真实训练步的测量值。只有发布者写回执。 | 看 `execution_ranks`、`failed_stage` 和 `rollback_ranks`。配对的 Actor 和 ActorFwd 在传权边界共同表决，单组成功不足以提交。 |
| SFT 整组切换 | Actor 持有暂停条件和训练组。`sft/topology_switch.py` 先独占版本，再由 `sft/groups.py` 停止旧训练组并启动新组。 | 区分启动完成和第一步验证。恢复原组也可能推进版本，重试前重新读状态。 |
| Rollout 更新 | `rollout/session.py` 选择执行时机，`rollout/parallelism.py` 持有引擎及路由。分离部署时，训练 rank 0 将 `SyncAction` 广播给所有训练 rank。 | `COMPLETE` 仍执行常规传权，`PUBLISH` 在传权后验证并发布，`RESYNC_RESTORED` 只允许给恢复的引擎补传一次。再次失败会关闭更新会话。 |
| 角色维护 | `components/recovery.py` 的 `InferenceRecoveryState` 独占暂停、同步准入、角色和阶段。`hot_tune/lifecycle.py` 管布局、目录预留和 `life-` 回执。`core/controller.py` 驱动实际重建。 | 计划维护不占故障重试次数。同步中不能停止角色。Rollout 重建后须等新循环报告 ready。失败启动的 DCS 注册仅在 Ray 确认旧进程死亡且身份匹配时注销。 |

普通更新卡在 `queued` 时，先看对应目录的 `pending.json`，再看执行器是否到达消费边界。SFT 和 Rollout 的 `state.json` 分别维护自己的 `active_revision`。其中 `switching` 表示某个执行器正在独占切换，`topology_update` 描述当前更新的类型，`can_rollback` 表示当前是否仍可回退。回退到上一版后，执行器要能从回执还原该版，或仍持有对应的内存撤销操作，才能继续回退。

对于 SFT 和 Rollout，提交成功都只表示请求已受理。客户端用请求 ID 查询回执，用 `expected_revision` 指定计划针对的作业版本，避免把过时的候选应用到已经变更的作业。SFT 进程内更新收到 `planned` 后还要检查 `plan.supported`。算子试验的 `verified` 表示通过本次设定的检查。Rollout 的 `applied` 表示变更已完成。两者都不能单独证明吞吐有所提升。

在分离部署的 GRPO 作业中，每次传权都有独立 ID，即使两次传权发生在同一步。Actor 和 ActorFwd 分别发布各轮表决结果，由对端读取后清理。角色重启后，共享目录的缓存可能让其他节点短暂读到旧版本。提交下一条计划前，先用 `GET /hot-tune/roles/actor/updates` 确认 `active_revision` 已达到重启回执中的版本且维护已结束。若版本已继续推进，按最新状态重新规划。

## 暂停与恢复常驻 SFT

在 benchmark 模式下，使用该作业的 Bearer 令牌访问 Actor。独立的 HTTP 桥没有训练线程，不能控制暂停。

| 请求 | 行为 |
| --- | --- |
| `POST /actor/sft/training/pause` | 立即返回 202。Actor 完成当前训练步，在下一步派发前等待，保留模型、优化器和 Ray Job。 |
| `GET /actor/sft/training` | `pausing` 表示仍在等待步边界。`paused` 同时返回 `next_step`。 |
| `POST /actor/sft/training/resume` | 唤醒原训练线程，返回 `running`。尚未生效的暂停会取消。 |

重复暂停或恢复不会多执行一步。暂停期间供数进程停止查询队列，超时计时随之暂停。收到停止请求后状态为 `stopping`。训练线程退出时发布最终状态，末步完成为 `completed`，提前停止为 `stopped`，训练异常为 `failed`。停止中或已结束时，暂停和恢复都返回 HTTP 409，响应中的 `detail.status` 给出当前状态。终止仍走原有作业停止流程。

## 在独占 SFT 作业中试用自定义 Python 候选

对需要自行替换调用点的实验，可在作业 YAML 中显式启用以下工厂。候选以训练进程的权限执行 Python。仅使用经过审查的代码。目录和文件必须归训练用户所有，组和其他用户不可写。相对路径以 YAML 所在目录为准。

```yaml
trusted_candidate_dir: candidates
hot_tune:
  mode: benchmark
sft_updates:
  directory: updates
  target_factory: relax.hot_tune.sft.candidate.register
  capture_model_inputs: true
```

用 `hashlib.blake2b(source, digest_size=20).hexdigest()` 计算源码字节的摘要，将不超过 1 MiB 的文件放到各 rank 可读的 `candidates/<摘要>.py`。按现有 plan/apply 流程提交，target 为 `sft.candidate`，candidate 只传摘要。计划阶段只解析源码，应用前重新核对摘要。

候选定义 `prepare(args, model)`，返回 `relax.hot_tune.protocol.PreparedUpdate`。准备期间不要修改模型。用 `commit` 安装实现，`rollback` 恢复原实现，建议提供 `verify_rollback` 检查恢复结果。每个 rank 的 `witness()` 必须返回 `executed=True` 和正整数 `calls`，否则自动回退。回执的 `execution_ranks` 包含进程 PID、候选摘要和调用次数，`seconds` 记录等待步边界、切换和首次验证耗时。执行确认只证明候选被调用，精度与性能仍由实验方验收。回退不会撤销优化器更新。

独立冷启动复验时保留 `trusted_candidate_dir`，去掉 `sft_updates`，设置顶层 `initial_candidate` 为同一摘要并指定 `--custom-megatron-before-train-step-hook-path relax.hot_tune.sft.candidate.before_step`。从断点恢复时同样在首次进入训练步时安装。下一步开始时检查首步执行并记录日志，复验需至少两步。

对齐输入时，在开启采集的作业上向 `POST /sft/captures` 提交 `{"step": 12, "digest_only": true}`，选择尚未开始的步。按 rank 和微批次顺序对比回执中 `artifact.blake2b_160` 的 `model_inputs` 与 `loss_inputs`。此模式不保存原始张量。摘要不涵盖权重、优化器或随机数状态，采集涉及 CPU 拷贝，应排除该步的性能数据。

## 从哪里开始

- [运行 SFT 交叉熵示例](https://github.com/redai-studio/Relax/blob/main/examples/hot_tune/quickstart.md#sft)。先跑一次原生 → 候选 → 原生的对照。其他算子和并行布局沿用同一份 YAML，按注释选择要启用的选项。
- [运行 Rollout TP 切换示例](https://github.com/redai-studio/Relax/blob/main/examples/hot_tune/quickstart.md#grpo)。用一个训练终端和一个客户端终端完成 TP1 → TP2 → TP1，在回执中核对布局、版本和耗时。
- [示例总览与 HTTP 接口手册](https://github.com/redai-studio/Relax/tree/main/examples/hot_tune)。要接入自己的客户端，可从目录里的 `http-api.md` 查鉴权、候选字段和回执状态。
