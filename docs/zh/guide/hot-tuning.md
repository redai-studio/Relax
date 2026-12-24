# 热调优（Hot-Tuning）

一个算子在小张量上跑得更快，把它换进训练作业后，通信、重计算和数据打包仍可能占去大部分时间。Relax 支持在同一个 Megatron 监督微调（SFT）作业里先测原实现，再试候选，最后切回原实现做对照。对强化学习作业，也可以用同一组 SGLang 推理卡试另一种副本布局，观察切换开销和新布局的表现。

## 选择作业模式

启用热调优时，在 `--custom-config-path` 指定的 YAML 顶层明确设置 `hot_tune.mode`。漏填或填错会拒绝启动，运行中不能切换。两种模式都禁止启用 `--use-fault-tolerance` 和 `--use-health-check`，以防故障触发自动重启。

- `runtime` 用于正式训练。目前仅允许在原有权重同步边界调整 `rollout.request_concurrency`，每副本并发须为正整数且不超过启动值。无法保证训练正确且不中断的变更会在入队前返回 HTTP 409，`detail.code` 为 `RUNTIME_GUARANTEE_UNAVAILABLE`。
- `benchmark` 用于测量 MFU 等性能指标。以下算子、拓扑和角色启停实验使用此模式。结果和检查点可能不正确，选定配置后请从头开始正式训练。

## 三个驻留层级

“驻留”描述一次变更后哪些状态仍留在运行中的作业里。三个 Tier 的区别是改动的范围。同一套在线接口可以承载三个层级，判断时要看算子、训练组或推理副本实际发生了什么。

| 层级 | 可以试什么 | 哪些状态保留，哪些会变 |
| --- | --- | --- |
| **Tier 1 · 在线参数调整** | 改 SFT 每卡打包的 token 预算、Rollout 请求并发，或 Hybrid 模式下新一轮要补充的样本数。 | 沿用进程、模型权重和算子。新参数影响后续组批或请求分发，无需重建副本。 |
| **Tier 2 · 固定拓扑算子热替换** | 在作业开放的调用点替换交叉熵或 Gated DeltaNet（GDN）实现，或试用 SwiGLU 融合。 | 训练进程、模型权重和优化器保持驻留。只替换局部计算，候选需要时才编译、预热或捕获局部 CUDA Graph。回退算子不会撤销已完成的优化器更新。 |
| **Tier 3 · 并行布局与副本重配置** | 训练侧调整张量并行（TP）、上下文并行（CP）或专家并行（EP）。推理侧可调整 SGLang 副本的 TP，也可改变需要重建副本的引擎参数。 | 保留作业和 GPU。训练可复用进程或切换整个训练组，示例从固定初始权重比较布局。Rollout 按需排空并替换副本，同步权重后恢复服务。 |

同样是改一个数，代价可以很不同。调整 `rollout.request_concurrency` 只改变客户端的请求分发预算，属于 Tier 1。调整 `chunked_prefill_size`（分块预填充大小）则要重建推理副本，即使 TP 不变也属于 Tier 3。常驻 CP/EP 切换同样属于 Tier 3，因为它改变的是训练的并行布局，原进程仍可复用。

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

**训练布局试验从固定初始权重出发。** 整组切换会启动或复用目标训练组。示例里的整组切换、进程内 CP 或 EP 切换都会恢复初始权重，让两种布局从同一起点做比较。要接着已有训练进度继续优化，请使用训练检查点恢复。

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

1. 以 `U=/hot-tune/roles/actor/updates` 为例，用当前 `active_revision` 向 `POST U/plan` 提交 `role.lifecycle` 和候选 `{"action":"stop"}`。查到 `planned` 后，向 `POST U` 提交计划 ID 和同一版本号。
2. 用执行 ID 查询 `GET U/{id}`。等到 `stopped` 后修改源码。保存**停止操作的执行 ID** 作为 `stop_id`。
3. 重新读取版本号，用 `{"action":"start","stop_id":"<stop-apply-id>"}` 再次规划、提交和查询。启动成功后检查 `running` 和新的 `generation`。停止和启动成功各推进一次版本。生命周期操作不支持 `rollback`。

维护 Rollout 时，把路径中的 `actor` 换成 `rollout`。新引擎会恢复可重放的配置，例如已生效的 TP 布局。若有生效中的 GDN 算子替换，请先回退该算子再停止 Rollout。重启后核对布局和版本，再用原更新 ID 和当前版本回退仍可回退的配置。详见 [HTTP 请求示例](https://github.com/redai-studio/Relax/blob/main/examples/hot_tune/http-api.md)。

## 在线更新架构

Tier 用于描述变更对作业的影响。SFT 计划回执里的 `plan.level` 是执行器为这次操作给出的实现级别，例如常驻 CP 切换会返回 `level: 1`，它改变并行布局，属于 Tier 3。

统一入口与原有入口共用执行器、版本和回执。已有客户端仍可通过 `/actor/sft/updates` 提交 SFT 变更，通过 `/rollout/updates` 提交推理变更。进程内的算子或配置更新由 `SFTUpdateSession` 在训练步边界执行。涉及整个训练组的切换交给 Actor 的 `SFTTopologySwitch`。两者共用一份作业状态。Rollout 有独立的入口、目录和版本号。

```mermaid
flowchart TB
    C["用户或自动调优客户端"]
    C --> A["Actor · SFTControl<br/>/actor/sft/updates"]
    C --> R["Rollout · UpdateControl<br/>/rollout/updates"]
    A --> S[("SFT 作业目录<br/>请求、版本、回执")]
    R --> D[("Rollout 作业目录<br/>请求、版本、回执")]
    S -->|进程内更新| W["SFTUpdateSession<br/>步前由 rank 0 广播请求"]
    S -->|Tier 3 整组拓扑| T["Actor · SFTTopologySwitch<br/>启动或复用目标训练组"]
    W --> V["Tier 1 打包 · Tier 2 算子<br/>Tier 3 常驻 CP / EP<br/>在真实训练步验证"]
    T --> G["在新布局执行优化器步<br/>检查训练指标"]
    D --> M["RolloutManager<br/>驱动 RolloutUpdateSession"]
    M -->|Tier 3 切换 TP| P["权重同步时分批替换副本<br/>检查权重、生成和路由"]
```

对于 SFT 和 Rollout，提交成功都只表示请求已受理。客户端用请求 ID 查询回执，用 `expected_revision` 指定计划针对的作业版本，避免把过时的候选应用到已经变更的作业。SFT 进程内更新收到 `planned` 后还要检查 `plan.supported`。算子试验的 `verified` 表示通过本次设定的检查。Rollout 的 `applied` 表示变更已完成。两者都不能单独证明吞吐有所提升。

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

候选定义 `prepare(args, model)`，返回 `relax.hot_tune.sft.protocol.PreparedUpdate`。准备期间不要修改模型。用 `commit` 安装实现，`rollback` 恢复原实现，建议提供 `verify_rollback` 检查恢复结果。每个 rank 的 `witness()` 必须返回 `executed=True` 和正整数 `calls`，否则自动回退。回执的 `execution_ranks` 包含进程 PID、候选摘要和调用次数，`seconds` 记录等待步边界、切换和首次验证耗时。执行确认只证明候选被调用，精度与性能仍由实验方验收。回退不会撤销优化器更新。

独立冷启动复验时保留 `trusted_candidate_dir`，去掉 `sft_updates`，设置顶层 `initial_candidate` 为同一摘要并指定 `--custom-megatron-before-train-step-hook-path relax.hot_tune.sft.candidate.before_step`。从断点恢复时同样在首次进入训练步时安装。下一步开始时检查首步执行并记录日志，复验需至少两步。

对齐输入时，在开启采集的作业上向 `POST /sft/captures` 提交 `{"step": 12, "digest_only": true}`，选择尚未开始的步。按 rank 和微批次顺序对比回执中 `artifact.blake2b_160` 的 `model_inputs` 与 `loss_inputs`。此模式不保存原始张量。摘要不涵盖权重、优化器或随机数状态，采集涉及 CPU 拷贝，应排除该步的性能数据。

## 从哪里开始

- [运行 SFT 交叉熵示例](https://github.com/redai-studio/Relax/blob/main/examples/hot_tune/quickstart.md#sft)。先跑一次原生 → 候选 → 原生的对照。其他算子和并行布局沿用同一份 YAML，按注释选择要启用的选项。
- [运行 Rollout TP 切换示例](https://github.com/redai-studio/Relax/blob/main/examples/hot_tune/quickstart.md#grpo)。用一个训练终端和一个客户端终端完成 TP1 → TP2 → TP1，在回执中核对布局、版本和耗时。
- [示例总览与 HTTP 接口手册](https://github.com/redai-studio/Relax/tree/main/examples/hot_tune)。要接入自己的客户端，可从目录里的 `http-api.md` 查鉴权、候选字段和回执状态。
