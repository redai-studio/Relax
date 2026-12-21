# SFT 热调优（Hot-Tuning）配置

按要测试的改动选择下面的配置。每段 YAML 都是独立示例，通过 `--custom-config-path` 传入训练作业。每次启动都要新建控制目录，客户端、Actor 和所有训练进程必须能访问该目录。配置中的相对路径以运行时实际使用的 YAML 文件所在目录为准。启动前请先阅读[节点使用注意事项和数据准备说明](README.md#启动训练作业)。

通用脚本在 YAML 路径后接收训练参数，例如 `bash "$EXAMPLE/run-qwen3.5-9b-opensearch-vl.sh" config.yaml --tensor-model-parallel-size 4`。固定示例脚本已指定 YAML，直接追加参数即可。初始 TP、CP、EP、ETP 分别用 `--tensor-model-parallel-size`、`--context-parallel-size`、`--expert-model-parallel-size`、`--expert-tensor-parallel-size` 设置。默认值依次为 2、1、1、1，35B-A3B 的 EP 默认为 8。运行中切换拓扑仍走 Hot-Tuning API。

## 按实验编号运行固定对照

[三个驻留层级](../../../docs/zh/guide/hot-tuning.md#三个驻留层级)说明一次变更保留哪些状态。部分脚本和 YAML 的文件名沿用 `l0` 到 `l4`。下表只解释这组固定示例的实验编号。客户端的数字参数用于选择具体候选。回执中的 `plan.level` 由执行器给出，描述处理该候选的方式。运行脚本时使用表中的实验编号。

| 固定示例编号                                                                  | 原实现 → 候选                                                                                             | 驻留层级                    |
| ----------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- | --------------------------- |
| [0](qwen3.5-9b-opensearch-vl-l0.yaml)                                         | 每卡打包预算从 24,576 调到 32,768 个 token，沿用原算子。                                                  | Tier 1 · 在线参数调整       |
| [1](qwen3.5-9b-opensearch-vl-l1.yaml) / [2](qwen3.5-9b-opensearch-vl-l2.yaml) | 1 将原生交叉熵换成 Transformer Engine 实现。2 将输出层投影与交叉熵换成 Quack 融合算子，要求 Hopper 架构。 | Tier 2 · 固定拓扑算子热替换 |
| [3](qwen3.5-9b-opensearch-vl-l3.yaml) / [4](qwen3.5-9b-opensearch-vl-l4.yaml) | 3 用 Inductor 编译 SwiGLU 激活函数。4 对匹配的输入形状回放捕获的 CUDA Graph。                             | Tier 2 · 固定拓扑算子热替换 |

以编号 0 为例，按[启动训练作业](README.md#启动训练作业)设置模型、数据和输出目录，在第一个终端运行。

```bash
EXAMPLE=examples/hot_tune/sft-operator-updates
bash "$EXAMPLE/qwen3.5-9b-opensearch-vl-l0.sh"
```

在 Ray 头节点的第二个终端，将 `CONTROL` 设为打印的控制目录，将 `RANK_ZERO_LOG` 设为本次作业中持续输出 `perf <步号>:` 的 rank 0 训练进程日志。然后运行。

```bash
EXAMPLE=examples/hot_tune/sft-operator-updates
CONTROL=/path/printed/by/launcher/update-control
RANK_ZERO_LOG=/path/to/rank-zero-worker.log
python3 "$EXAMPLE/drive_fixed_trial.py" 0 "$CONTROL" "$RANK_ZERO_LOG"
```

[对照脚本](drive_fixed_trial.py)从日志判断何时提交候选、何时切回原配置，最后分别汇总三个窗口。换其他固定示例时，启动脚本的文件名和客户端参数要选同一个编号。默认作业为 32 步，从版本 0 开始。运行期间请勿提交其他变更。

## 替换实例方法

这是 Tier 2 的算子试验。TP、CP、PP 分别表示张量、上下文和流水线并行度。在固定使用 TP2、CP1、PP1 的 Qwen3.5-9B 上，下面的配置将原生 Gated DeltaNet（GDN）的前向方法注册为可更新的调用点。五个字段依次指定调用点名称、调用约定、要匹配的类、要替换的实例方法和候选文件的入口函数。更新会应用到所有匹配的实例，包括子类实例。

```yaml
hot_tune:
  mode: benchmark
sft_updates:
  directory: update-control
  trusted_artifact_inbox: artifacts
  runtime_ce: false
  runtime_method_patches:
    - call_site: megatron.gdn_forward
      abi: gdn-cp-forward-v1
      module_type: megatron.core.ssm.gated_delta_net.GatedDeltaNet
      method: forward
      entry_point: gdn_forward
```

首次尝试可以用[直接调用原方法的候选实现](runtime_artifacts/gdn_cp_passthrough.py)。入口函数依次接收已绑定到实例的原方法、层实例、原位置参数和原关键字参数。实际替换方法时，候选实现必须保持原有的张量布局、集合通信行为和梯度语义。

```python
def gdn_forward(original, layer, args, kwargs):
    return original(*args, **kwargs)
```

使用 [Qwen3.5 启动脚本](run-qwen3.5-9b-opensearch-vl.sh)时，将上述配置保存为 `qwen3.5-9b-opensearch-vl-runtime-method.yaml`。脚本识别 `qwen3.5-9b-opensearch-vl-runtime-` 文件名前缀后，会复制配置，并在副本旁创建私有的候选文件目录。如果使用其他启动脚本，请在作业启动前建好可信目录。按[交叉熵示例](README.md#启动训练作业)设置模型、数据和输出目录，然后在仓库根目录运行以下命令。

```bash
EXAMPLE=examples/hot_tune/sft-operator-updates
bash "$EXAMPLE/run-qwen3.5-9b-opensearch-vl.sh" /path/to/qwen3.5-9b-opensearch-vl-runtime-method.yaml
```

在第二个终端中，将 `CONTROL` 设为脚本打印的 `update-control` 完整路径，并按上面的命令设置 `EXAMPLE`。收集至少三个可比较的基线步后，按基线调整损失和梯度范数范围，再提交候选实现。

```bash
PYTHONPATH="$PWD" python3 "$EXAMPLE/drive_operator_trial.py" \
  "$CONTROL" "$(dirname "$CONTROL")/artifacts" megatron.gdn_forward \
  "$EXAMPLE/runtime_artifacts/gdn_cp_passthrough.py" \
  --loss-bounds 0.25 0.85 --grad-norm-bounds 0.5 12 --warmup 1 --steps 4
```

若要测试内置的 CP2 GDN 调用点，请将 `runtime_method_patches` 换成 `runtime_gdn_cp: true`，在启动脚本的 YAML 路径后追加 `--context-parallel-size 2`，并将试验脚本的目标改为 `megatron.gdn_cp`。保留 `runtime_ce: false`。同一个前向方法只能用其中一种方式注册。这两个示例都采用即时执行（eager）的 BF16 SFT，按 token 计算损失，并固定并行组。试用候选代码还要求训练批次能回到试验前的位置、每批只执行一次优化器更新，且使用 Megatron 的 `ChainedOptimizer`。

## 比较编译和 CUDA Graph 实现

要复现[9B 算子试验](results.md#qwen35-9b-算子试验与回退结果)中的编译版线性交叉熵与 CUDA Graph 对照，请使用[线性交叉熵配置](qwen3.5-9b-opensearch-vl-runtime-linear-ce.yaml)和[连续试验客户端](drive_runtime_regions.py)。它们在同一布局依次试用两种实现，均属 Tier 2。示例中的文件名或调用点后缀 `l3` 表示编译前向和反向，`l4` 表示捕获并回放局部 CUDA Graph。

在第一个终端沿用[9B 作业的环境变量](README.md#启动训练作业)，从仓库根目录启动。

```bash
EXAMPLE=examples/hot_tune/sft-operator-updates
bash "$EXAMPLE/run-qwen3.5-9b-opensearch-vl.sh" \
  "$EXAMPLE/qwen3.5-9b-opensearch-vl-runtime-linear-ce.yaml" --num-rollout 46
```

第二个终端在同一仓库执行。

```bash
EXAMPLE=examples/hot_tune/sft-operator-updates
CONTROL=/path/printed/by/launcher/update-control
python3 "$EXAMPLE/drive_runtime_regions.py" "$CONTROL" "$(dirname "$CONTROL")/artifacts" \
  --operator linear_ce
```

脚本会发布[候选源码](runtime_artifacts/compiled_linear_ce.py)，等待基线，依次提交编译版和 CUDA Graph 版，要求每次试验吞吐至少提升 1%，最后请求恢复。要比较 SwiGLU 的两种实现，另起作业，用 [SwiGLU 配置](qwen3.5-9b-opensearch-vl-runtime-l34.yaml)、`--num-rollout 38` 和 `--operator swiglu`。如果只想试一个线性交叉熵融合算子，可改用[单候选配置](qwen3.5-9b-opensearch-vl-runtime-l2.yaml)，按[交叉熵示例](README.md#提交候选算子并查看回执)将目标设为 `sft.linear_ce`，并传入[对应的 Triton 实现](runtime_artifacts/triton_linear_ce.py)。

## 按显存目标试用原生 SwiGLU 融合

使用稠密的门控 SiLU 模型，以 BF16、CP1、PP1 和 eager 模式启动。在[示例启动脚本](run-qwen3.5-9b-opensearch-vl.sh)的 YAML 路径后追加 `--no-bias-swiglu-fusion`，测量未融合时的基线。以下 YAML 用来启用可更新的融合选项。

```yaml
hot_tune:
  mode: benchmark
sft_updates:
  directory: update-control
  megatron_fusions: true
```

为 `megatron.fusions` 提交候选配置 `{"bias_swiglu_fusion": true}`。收到计划回执后，先检查 `plan.supported`。确认支持后，在[应用计划的请求](../http-api.md)中传入计划 ID、该计划的版本和如下 `trial` 参数。

```json
{
  "steps": 4,
  "warmup_steps": 1,
  "loss_bounds": [0, 20],
  "grad_norm_bounds": [0, 1000],
  "min_peak_memory_reduction_bytes": 10737418240,
  "max_throughput_drop": 0.1
}
```

这组条件要求所有训练进程和测量步中的最大已分配显存至少下降 10 GiB，同时吞吐降幅不超过 10%。损失和梯度范数的范围应按自己的负载设定。如果只关心吞吐，可以将最后两个字段换成 `"min_speedup": 0.05`，要求吞吐至少提高 5%。开始对比前，先收集至少三个可比较的基线步，并排除做过性能剖析或输入采集的训练步。

最小的原生融合对照还可以使用[偏置、Dropout 和残差相加（BDA）融合配置](qwen3.5-9b-opensearch-vl-fusion-l1.yaml)。将该 YAML 传给同一个 Qwen3.5 启动脚本，在第二个终端运行 `python3 "$EXAMPLE/drive_fixed_trial.py" 1 "$CONTROL" "$RANK_ZERO_LOG" --native-fusion bias_dropout_fusion`。它切换的是 BDA，不能用于复现上面的 SwiGLU 显存对照。

## 切换 GDN 选择性重计算

使用原生 eager GDN 和固定并行组，先在关闭 GDN 重计算的状态下测量基线。基线也要关闭整层重计算、`gdn_norm_out` 激活检查点、激活卸载到 CPU 和 CUDA Graph。9B 示例启动脚本默认启用整层重计算，做此试验时须从启动配置中去掉对应参数。

```yaml
hot_tune:
  mode: benchmark
sft_updates:
  directory: update-control
  megatron_recompute: true
```

为 `megatron.recompute` 提交候选配置 `{"gdn": true}`，确认支持后应用计划。在各训练进程的执行记录中查看 `gdn_recompute`、`checkpoint_forwards` 和 `grad_enabled_calls`。要关闭重计算，可针对当前版本提交 `{"gdn": false}`，也可请求回滚当前改动。如果希望从启动时就启用相同策略，使用 `--recompute-granularity selective --recompute-modules gdn`。

## 切换并行布局

本节的 Tier 3 试验改变训练并行布局。每次切换布局都从固定的初始权重开始。即使复用进程或参数缓冲区，布局切换也不会接续之前的训练进度。每种模式请单独启动作业。以下命令中，`EXAMPLE=examples/hot_tune/sft-operator-updates`，`CONTROL` 为作业打印的控制目录路径。

### 切换训练进程组

从 Hugging Face 权重启动同步 SFT，并关闭训练检查点保存。若需要在切换时重建训练进程组，可使用[并行拓扑配置](qwen3.5-9b-opensearch-vl-topology.yaml)。若要在同一组 GPU 上同时保留当前进程组和一个备用组，使用下面的配置。本例在八张 GPU 上以 TP2、CP1 启动，同时预热 TP1、CP1 布局。请为两组进程及其训练工作区留足显存。

```yaml
hot_tune:
  mode: benchmark
sft_updates:
  directory: update-control
  parallel_topology:
    retain_workers: true
    prewarm_layout: {tp: 1, cp: 1}
    followup_wait: 3
  runtime_profiling: true
```

```bash
PYTHONPATH="$PWD" python3 "$EXAMPLE/drive_parallel_topology.py" "$CONTROL" \
  --candidate '{"tp":1,"cp":1}' --candidate '{"tp":2,"cp":1}'
```

`megatron.parallel_topology` 接受 `tp`、`cp`、`ep`（专家并行度）和 `etp`（专家张量并行度）。未指定的维度沿用当前值，PP 和总进程数保持不变。稠密层的数据并行度为总进程数 ÷（TP × CP × PP），专家层的数据并行度为总进程数 ÷（ETP × EP × PP）。切换时，Actor 重建训练进程组或唤醒保留的进程组，再从固定的初始权重恢复目标布局。收到 `verified` 表示新组完成了一次优化器更新且指标均为有限值。若目标组启动失败，系统会尝试恢复原布局，原布局成功完成一步后会返回 `recovered`。需要接续优化器历史时，请使用常规训练检查点。

### 在运行中的进程内切换上下文并行度

在八张 GPU 上，以物理 CP2、PP1 启动，并启用 `--dynamic-context-parallel`。每张 GPU 的 token 预算为 32K 时，在 Megatron 启动参数中设置 `--rollout-max-context-len 65536`。使用 BF16、THD 布局（按 token、注意力头、每头维度组织打包张量）、负载均衡的动态批次、按 token 计算的损失和分布式优化器。关闭训练检查点保存，以及参数收集与计算的重叠。9B 示例启动脚本不会自动添加动态 CP 参数。

```yaml
hot_tune:
  mode: benchmark
sft_updates:
  directory: update-control
  resident_context_parallel: true
```

```bash
PYTHONPATH="$PWD" python3 "$EXAMPLE/drive_parallel_topology.py" "$CONTROL" --resident-cp 1 --resident-cp 2
```

从调用点的 options 中选择有效 CP。候选值必须整除物理 CP，且预建通信组的 rank 与数据切分一致。训练进程保留参数存储、分布式数据并行（DDP）缓冲区和优化器对象。每次切换都会恢复初始权重、刷新优化器主权重并重置学习率调度器，默认还会清空优化器历史。做耗时对比时，可以设置 `resident_context_parallel: {reset_optimizer_history: false}` 保留优化器历史，权重仍会恢复。

### 切换 MoE 模型的专家并行度

八卡 Qwen3.5-35B-A3B 示例需要在 YAML 路径后、其他训练参数前传入 `--model Qwen3.5-35B-A3B`。对该模型，脚本默认使用 TP2、EP8、ETP1、PP1 和固定 CP1。进程内切换 EP 要求使用 Transformer Engine 分组专家和 all-to-all 分发，并使用兼容的分布式优化器。关闭 DDP 通信重叠和训练检查点保存。

```yaml
hot_tune:
  mode: benchmark
sft_updates:
  directory: update-control
  resident_expert_parallel:
    gpu_reshard: true
    cache_layouts: true
    prewarm_half_world: true
```

```bash
PYTHONPATH="$PWD" python3 "$EXAMPLE/drive_parallel_topology.py" "$CONTROL" --resident-ep 4 --resident-ep 8
```

EP 候选值必须同时整除每个流水线阶段的进程数和模型的专家数。使用分布式 checkpoint 时，控制目录须对所有节点可见。切换时，训练进程保留稠密参数存储和 DDP 存储，恢复基线权重，并重新配置专家分片。启用缓存会在显存中保留专家布局，预热半数进程的布局依赖该缓存。若作业在物理 CP2 上启用了动态 CP，该 EP 调用点还支持同时指定 CP 和 EP，例如 `--resident-ep '{"cp":1,"ep":8}'`。

## 对训练步做性能剖析或采集输入

要在指定进程上做性能剖析，设置 `sft_updates.runtime_profiling: true`。如果启动时没有启用 PyTorch 性能分析器，可向 `POST /actor/sft/profiles` 提交 `{"profiler":"torch","num_steps":1,"ranks":[0],"options":{"record_shapes":true}}`，对进程 0 的一个训练步记录算子和输入形状。

要采集模型输入，请使用[输入采集配置](qwen3.5-9b-opensearch-vl-capture.yaml)启动，并在第 12 步前向 `POST /actor/sft/captures` 提交 `{"step":12,"ranks":[0],"max_microbatches":2}`。输入采集要求固定 CP。采集结果可能包含真实训练数据，应限制访问权限，做吞吐对比时也要排除采集步。

认证方式和回执查询接口见 [HTTP 接口手册](../http-api.md)。

## 在新作业中复用算子

可以复用已验证过的候选源码。每个作业单独登记工件、生成计划、测量基线，再在线提交候选。

如果沿用旧版 YAML，请先迁移配置：

- 使用 `sft_operator_updates` 的作业要移除旧的 manifest 配置。旧示例的 `bias_dropout_add` 不是在线工件调用点。要试用自定义算子，请在 `sft_updates` 中启用相应调用点，用 `GET /actor/sft/call-sites` 核对名称和 ABI，再按下述步骤登记并提交候选。
- 使用 `sft_fixed_artifact` 或 `sft_updates.initial_runtime_artifacts` 的作业要移除相应配置，保留已验证的源码及其 SHA-256。按下述步骤在新作业登记并提交相同摘要的工件。候选在作业运行期间切入，不保证从第一个训练步生效。

以分块交叉熵为例，按[启动说明](README.md#启动训练作业)使用[在线更新配置](qwen3.5-9b-opensearch-vl-runtime-l1.yaml)启动新作业。该调用点要求 eager BF16、按 token 计算损失、固定 CP1 和分块 logits。保持温度为 1，并关闭多 token 预测（MTP）。在新作业中跳过开头两步，再收集至少三个可比较的基线步。不要沿用上一次作业的计划 ID、回执或版本号。

**只想复测时**，按[提交候选算子并查看回执](README.md#提交候选算子并查看回执)运行 `drive_operator_trial.py`，把源码路径换成已验证的文件，把控制目录和工件目录换成新作业的路径。脚本在新作业登记源码摘要，测量候选，通过后主动恢复原实现。

**希望后续训练继续使用候选时**，可以直接调用[HTTP 接口](../http-api.md)。

1. 查询新作业的 `GET /actor/sft/call-sites`，确认目标调用点及其 ABI。在新作业的可信目录发布源码，向 `POST /actor/sft/artifacts` 登记，保存返回的工件 ID。
2. 从新作业的 `$CONTROL/state.json` 读取 `active_revision`。向 `POST /actor/sft/updates/plan` 提交目标、候选 `{"artifact_id":"<id>"}` 和该版本。查询计划回执，确认 `phase` 为 `planned` 且 `plan.supported` 为真。
3. 用计划 ID 和同一版本提交变更。下面的命令假定已将新作业的控制目录、计划 ID、计划版本和源码摘要分别保存到 `CONTROL`、`PLAN_ID`、`REVISION` 和 `SHA256`。例中预热一步、测量四步，仅测吞吐。请按自己的基线调整损失和梯度范数范围。

```bash
U=http://127.0.0.1:8000/actor/sft/updates
AUTH="Authorization: Bearer $(jq -er .token "$CONTROL/http-token.json")"
apply_id=$(jq -n --arg p "$PLAN_ID" --argjson r "$REVISION" --arg sha "$SHA256" \
  '{plan_id:$p, expected_revision:$r, trial:{artifact_sha256:$sha, measure_only:true,
    warmup_steps:1, steps:4, loss_bounds:[0.25,0.85], grad_norm_bounds:[0.5,12]}}' |
  curl -fsS -H "$AUTH" -H 'Content-Type: application/json' --data-binary @- "$U" | jq -er .id)
curl -fsS -H "$AUTH" "$U/$apply_id"
```

用最后一行重复查询。若回执是 `queued`、`awaiting_execution` 或 `trial_running`，试验还没结束。收到 `verified` 后，该作业的后续步骤会沿用候选算子，直到再次替换或回滚，无需另发“保留”请求。若回执为 `refused` 或 `rolled_back`，先查看回执中的原因。
