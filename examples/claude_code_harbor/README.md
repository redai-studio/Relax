# Claude Code + Harbor 训练示例

## 环境配置

### 共享目录

```text
<shared-root>/
├── claude-code-harbor-r5/   # MiMo task 与 runtime 源资产
├── harbor-materialized/     # 生成的 Harbor task root
└── claude-code-harbor/
    ├── harbor-wheelhouse-0.24.0/
    └── claude-code-runtime-2.1.308-srt-0.0.77.tar.gz
```

模型和checkpoint目录必须在所有Ray节点使用相同绝对路径：

```text
${MODEL_DIR}/Qwen3.8-Flash-Next
${SAVE_DIR}/
```

### 生成 Harbor task root

```bash
cd /path/to/Relax

SOURCE_ROOT=/path/to/shared-root/claude-code-harbor-r5
HARBOR_TASK_ROOT=/path/to/shared-root/harbor-materialized

python3 -m examples.claude_code_harbor.prepare_data \
  --source "${SOURCE_ROOT}/aligned-150037-oci/data.jsonl" \
  --asset-root "${SOURCE_ROOT}" \
  --image-map "${SOURCE_ROOT}/ordinary-image-map.json" \
  --output-root "${HARBOR_TASK_ROOT}"
```

`HARBOR_TASK_ROOT`必须尚未存在。生成结果为：

```text
harbor-materialized/
├── prompts.jsonl
└── tasks/
```

### 每台 worker 安装 Harbor

Harbor venv安装在worker本地盘：

```bash
LOCAL_ROOT=/data/temp/claude-code-harbor
HARBOR_WHEELHOUSE=/path/to/shared-root/claude-code-harbor/harbor-wheelhouse-0.24.0

mkdir -p "${LOCAL_ROOT}"
python3 -m venv "${LOCAL_ROOT}/harbor-venv"

"${LOCAL_ROOT}/harbor-venv/bin/pip" install \
  --no-index \
  --find-links "${HARBOR_WHEELHOUSE}" \
  "harbor==0.24.0"
```

### 每台 worker 解压 Claude Code runtime

```bash
export HARBOR_SIF_CACHE_ROOT=/data/temp/claude-code-harbor
CLAUDE_RUNTIME=/path/to/shared-root/claude-code-harbor/claude-code-runtime-2.1.308-srt-0.0.77.tar.gz

mkdir -p "${HARBOR_SIF_CACHE_ROOT}"
tar -xzf "${CLAUDE_RUNTIME}" -C "${HARBOR_SIF_CACHE_ROOT}"
patch -d "${HARBOR_SIF_CACHE_ROOT}/runtime/usr/local/lib/node_modules/@anthropic-ai/sandbox-runtime" \
  -p1 < examples/claude_code_harbor/sandbox-runtime-0.0.77-apptainer.patch
```

Harbor venv和Claude Code runtime都安装在`/data/temp/claude-code-harbor/`。

无法访问共享目录时，可在每台worker自行安装，或在构建训练镜像时安装Harbor 0.24.0
（commit `77d2f153`）、Python 3.12.13、Node.js 22.20.0、Claude Code 2.1.308、Sandbox Runtime
0.0.77、bubblewrap 0.10.0、ripgrep 14.1.1和socat 1.8.0.0，并保持相同的本地目录布局。

### Apptainer

```bash
apptainer config global --set "max loop devices" 8192
apptainer config global --set "systemd cgroups" no
apptainer config global --set "sessiondir max size" 8192
apptainer config global --set "mount slave" no
sysctl -w user.max_user_namespaces=65536
```

`max loop devices`是Apptainer可使用的loop device上限；设备仍由内核按需创建，设置为8192不会在启动时预创建8192个设备。

外层Pod需要可写或已委派的`cpu`、`memory`和`pids` cgroup subtree。

## Qwen3.8-Flash-Next：192 卡 8P8D 全异步 SC + Muon

独立脚本 `scripts/run-qwen38-flash-next-192xgpu-8p8d-async-muon-sc.sh` 固定使用 64 卡 actor 和 128 卡 rollout，共 192 卡；优势计算使用 CPU。rollout 为 TP8 的 8 个 Prefill、8 个 Decode engine，Attention DP 为 2。Prefill 和 Decode HiCache 分别为每 rank 128 GB 和 64 GB；Decode KV 保持 FP8。当前配置不启用 L3，P→D 仍使用 Mooncake RDMA 传输。

生产配置关闭 Prefill CUDA Graph，Decode CUDA Graph 保留，capture 的最大 batch size 为 64；P/D YAML 不另行覆盖这些选项。诊断入口曾使用的全局 graphs-off 设置不属于本脚本默认值。

本脚本显式开启 GDN stable softplus、Prefill BF16 beta 与 coherent fullcore 路径（`RELAX_GDN_STABLE_SOFTPLUS=1`、`RELAX_GDN_PREFILL_BETA_BF16=1`、`RELAX_GDN_PREFILL_FULLCORE=1`；fullcore 要求 beta 同时开启），并开启 PLE FP32 gate、HC fixed down 和 MCore weighted activation（`RELAX_QWEN38_PLE_MCORE_GATE=1`、`RELAX_QWEN38_HC_FIXED_DOWN=1`、`RELAX_MOE_MCORE_WEIGHTED_ACTIVATION=1`）。这些开关经 Ray runtime env 和 worker 传播名单传入实际推理进程。HC precision scope 保持 `both`，旧 HC / routed / shared 匹配分支保持关闭；attention TP FP32 reduction 默认关闭（`RELAX_SG_ATTN_TP_FP32_REDUCE=0`）。

`config.yaml` 的 `claude_code.max_context_tokens` 设为 131072，脚本读取该值并统一设置训练 sequence length、rollout 和 SGLang context length。默认每轮 64 个 prompt group、每组 8 个 session，共 512 个逻辑训练样本；通过 `--dynamic-sampling-filter-path examples.claude_code_harbor.filters.check_outcome_reward_nonzero_std` 过滤零方差组（全成功或全失败），由现有流水线继续补采，直到凑齐 64 个有效组、512 个逻辑 Session；被拒绝的组不占训练批次名额。过滤器读取各导出的 `outcome_reward` metadata，兼容同一 Session 的多个导出。SC advantage 只减组内均值，不除以标准差，也不拒绝组；移除该过滤参数后，零方差组仍会生成 advantage 并进入训练。

R3 路由回放默认使用全局 512 GiB 预算（`RELAX_REPLAY_CAPACITY_MB=524288`），由 24 个 TQ 存储单元分担。该预算由整个实验共享，不是每个存储单元的额度。TQ 按行索引分片并使用 Ray `SPREAD` 放置；启动后应核对 24 个单元的实际宿主和各节点 NUMA 内存余量，因为分片不保证每个单元字节数相等，`SPREAD` 也不是硬性的一节点一单元约束。

默认 `AGENTIC_RUNTIME_GROUPS=128`、`AGENTIC_PREPARE_GROUPS=8`、`AGENTIC_CONCURRENCY=136`。Runtime 只计算已放行且尚未完成的组，Prepare、Reward 和完成缓冲不计入 128 组目标。组完成或受控失败后补位；每个训练 batch 仍收集 64 个完整组、512 个逻辑 Session，未完成组和 FIFO 完成缓冲交给后续 batch。

Runtime、Reward、完成缓冲和在途交付共同使用有界输出预算，默认最多持有 `128 + 64 = 192` 个尚未交付的组；驻留上限仍为 136。普通 batch 边界在 TQ 和 staleness 条件允许时保持生成开启；权重更新、`max_staleness=2`、下游背压和最终收尾仍会限制补位或暂停。最后一个 batch 和 final backfill 只补足训练欠账。未设置 `--agentic-runtime-groups` 的其他 recipe 保持原调度行为。

`agentic/scheduler/` 指标分别记录 Runtime、Prepare、Reward、完成缓冲、TQ 在途组及驻留上限；`refill_blocked/` 区分权重更新、staleness、交付背压、完成缓冲压力和准备未就绪等原因。

在已准备 SGLang、Megatron 和 Muon 的训练 Python 环境中，从仓库根目录运行。模型、数据和 checkpoint 在所有 Ray 节点使用相同的绝对路径；Harbor runtime、venv 和可选 Muon 源码在每台 worker 使用相同的本地路径：

```text
${MODEL_DIR}/Qwen3.8-Flash-Next/
${DATA_DIR}/prompts.jsonl
${DATA_DIR}/tasks/
${SAVE_DIR}/${EXP_NAME}/
${HARBOR_SIF_CACHE_ROOT}/harbor-venv/bin/python
${HARBOR_SIF_CACHE_ROOT}/runtime/
${HARBOR_SIF_CACHE_ROOT}/muon/   # 可选：存在时自动加入 PYTHONPATH
```

如果未部署上述 Muon 源码目录，则使用训练环境中已安装的 Muon。Harbor runtime 和系统依赖按本文前面的环境配置准备。

若需小批量验收，可用完整 192 卡拓扑运行两轮，每轮 2 个 prompt group × 8 个 session = 16 个逻辑训练样本：

```bash
export MODEL_DIR=/path/to/models
export DATA_DIR=/path/to/harbor-materialized
export SAVE_DIR=/path/to/checkpoints
export HARBOR_SIF_CACHE_ROOT=/path/to/worker-local/claude-code-harbor
export HARBOR_PYTHON="${HARBOR_SIF_CACHE_ROOT}/harbor-venv/bin/python"
export RAY_DASHBOARD_ADDRESS=http://ray-head:8265
export RELAX_SKIP_CLUSTER_CLEANUP=1
export ENABLE_MOONCAKE_L3=0
unset MOONCAKE_L3_CONFIG RELAX_HICACHE_ADMIN_KEY_FILE
export EXP_NAME=qwen38-flash-next-cc-harness-harbor-192xgpu-7p9d-async-muon-sc

NUM_ROLLOUT=2 ROLLOUT_BATCH_SIZE=2 N_SAMPLES=8 \
OVER_SAMPLING_BATCH_SIZE=3 AGENTIC_RUNTIME_GROUPS=3 AGENTIC_PREPARE_GROUPS=1 AGENTIC_CONCURRENCY=4 \
bash scripts/entrypoint/ray-job.sh \
  examples/claude_code_harbor/scripts/run-qwen38-flash-next-192xgpu-8p8d-async-muon-sc.sh \
  --save-interval 1
```

验收应确认至少完成 2 次 optimizer update、真实 Harbor 任务评分、训练权重同步到 rollout，以及 `${SAVE_DIR}/${EXP_NAME}` 下成功写入 checkpoint。通过后去掉小批量环境覆盖即可使用默认 512 样本批量；默认运行 200 轮，每 20 轮保存，最多保留 2 个 actor checkpoint。

8P8D 脚本的默认 `EXP_NAME` 为 `qwen38-flash-next-cc-harness-harbor-192xgpu-8p8d-async-muon-sc`。从旧 7P9D 实验恢复时，须显式设置 `EXP_NAME=qwen38-flash-next-cc-harness-harbor-192xgpu-7p9d-async-muon-sc`，并沿用原 `SAVE_DIR`；只设置 `SAVE_DIR` 不会自动查找旧实验目录。`--load` 和 `--save` 都使用稳定的 `${SAVE_DIR}/${EXP_NAME}`，重启时保持这两个变量即可从已有 checkpoint 恢复；实验日志名带时间戳，但 checkpoint 路径不变。默认阻塞提交时，提交与 driver 输出位于 `examples/claude_code_harbor/scripts/log/${EXP_NAME}-<timestamp>.log`；设置 `RAY_NO_WAIT=1` 时该文件只保留提交输出，driver 日志用 `ray job logs --address="$RAY_DASHBOARD_ADDRESS" <job-id>` 查看。训练使用 ClearML 和 metrics service。ClearML 配置和凭证需要对 Ray worker 可见。

脚本不管理 GPU 占卡进程。本次验收由 `tmp` 内的外部监督器负责运行前释放占卡，以及结束或失败后恢复占卡。

### 每节点物理 Session 池

公共 Agentic Runtime 已包含 [PR #628](https://github.com/redai-studio/Relax/pull/628)
的成员独立生成和结果／清理解耦。逻辑并发仍按完整 Group 计数：
组内已完成的 Session 不会单独触发逻辑 Group 补位。参考 Mini SWE 的执行器配额，
可保留较大的逻辑 Group 窗口，同时单独限制每节点实际运行的 Harbor trial。

8P8D 脚本默认 `HARBOR_SESSION_CAPACITY_PER_NODE=56`，通过 `session_command.py`
限制每节点最多 56 个物理 Session。任务先在节点本地 FIFO 中等候，获得槽位后才启动原有
Harbor agent。设为 0 可关闭物理池并使用原入口；逻辑 Group 窗口由上述参数单独控制。
每个 Session 物理资源释放后即可归还槽位，不等待其同组其他 Session 结束。Train 和 Eval
共享同一节点池，Prepare 中已启动的 trial 也占物理槽位。启动监视器分别限制
排队到物理槽位授予为 1800 秒、获得槽位到首个可用 IR 注册为 1800 秒，
从 Session 启动监视器开始到首个 IR 注册的总上限为 3600 秒。
这三个预算直接定义在 `relax/agentic/session/service.py` 的常量中，不增加环境变量或命令行参数。
入口以匹配本次 Session/nonce 的原子凭据报告排队和槽位授予，后者包含单调时钟时间戳；
首个 IR 注册即解除启动期限，随后等待 Runtime 放行或模型执行不再消耗启动预算。
没有物理池的 agent 不报告排队阶段，使用总首请求期限。
`--agent-timeout=10800` 的 agent 活跃时间预算保持不变；暂停可能拉长墙钟时间，仍需结合
`agentic/startup/first_ir_waiting_max_s`、超时计数和节点 pending 数检查实际等待。

以下显式配置与 8P8D 脚本默认值相同，Runtime 为 128 组、Prepare 为 8 组：

```bash
HARBOR_SESSION_CAPACITY_PER_NODE=56 \
AGENTIC_RUNTIME_GROUPS=128 AGENTIC_PREPARE_GROUPS=8 AGENTIC_CONCURRENCY=136 \
bash scripts/entrypoint/ray-job.sh \
  examples/claude_code_harbor/scripts/run-qwen38-flash-next-192xgpu-8p8d-async-muon-sc.sh
```

56 是本 recipe 的配额，尚未证明适合任意节点和任务。当前 SessionShard 可能只分布在部分 Ray 节点；
先核对实际宿主数量、每节点 CPU／祖先 cgroup 内存余量、任务峰值及 P/D HiCache。
预启动的 Prepare 也会等待首个模型请求，不能让它耗尽某个宿主的全部物理槽位。
此例不改变每组 8 个样本、GBS512、SC、128K、decode FP8 KV、8P8D 或 L3 的配置。

池状态位于节点本地 `${HARBOR_SIF_CACHE_ROOT}/session-pools/<run-scope-hash>/`，
作用域由本轮 submission ID 传入；所有参与进程必须使用相同配额。
槽位复用要求现有 `ResourceReleaseGuard` 对精确 Session/nonce 发布 `released`：
已确认独立 supervisor 退出，且其 subreaper 通过 `waitpid` 的 `ECHILD` 确认全部后代已回收。
清理凭据还须匹配 Session、nonce、启动 attempt 和 supervisor PID；根进程退出、超时或逻辑完成不能替代证明。
释放链路不读取 cgroup 文件；CPU／内存／PID 限额仍由 Apptainer 执行。
Agent 入口先持有资源证明，再由唯一 Environment 接管；在 Admission、配置解析等尚未启动
环境的阶段失败，也会发布未分配资源的释放证明。IPC 收到 owner 校验后的 `release_ack`
才删除 Session 目录；断连不代表确认，未确认的凭据与诊断保留。该 ACK 使用独立的 v3
Launcher 协议和 socket 命名空间，不与运行中的旧 Launcher 混用。
清理不确定时槽位保持隔离，不因 TTL 自动回收，也不撤销已成功导出的结果；应检查相应
资源证明和诊断文件，而不是删除活跃池状态。新代码应先在真实 Harbor 沙箱验证该释放链，
再验收完整训练步、权重同步和有效组吞吐；CPU 槽位测试不代表端到端提速。

`session_least_load` 独立管理 Router 路由绑定，Session 结束时释放该绑定；Router 的 seal ACK
仅确认路由关闭，与请求 abort、R3 清理和进程／容器释放凭据独立。Relax 不向 engine 发送
Session KV 标签或 `close_session` 控制，KV 由 engine 的缓存策略回收。

### 可选的 Prefill Mooncake L3

L3 默认关闭。显式设置 `ENABLE_MOONCAKE_L3=1` 和 `MOONCAKE_L3_CONFIG=/path/to/mooncake-store.json` 后，启动脚本才会启用 L3。该 opt-in 能力沿用此前全异步 2P6D、全量 DCS 权重同步的验证范围；本次 7P9D 运行保持 L3 关闭，不将其视为 L3 验证；Decode 继续使用现有 L1/L2 HiCache。先部署独立的 Mooncake Master、metadata service 和有内存配额的 Store provider，再按 `scripts/mooncake-l3.example.json` 填写实际地址及 RDMA 配置。P 客户端的 `global_segment_size` 固定为 0，provider 内存不能从现有 P 节点 cgroup 余量直接扣取。

每次提交生成独立配置和权限为 0600 的管理员密钥，保存在共享仓库的 `tmp/mooncake-l3/<submission-id>/` 下。Ray worker 只传递密钥文件路径；所有节点必须能读取同一共享路径。启用 L3 时，P 的 DCS 和引擎控制请求携带该密钥。

L3 页面同时包含 attention KV、Mamba temporal/conv、PLE short-conv 和 NGram 状态；任一组件缺失或读取字节数不完整均不能作为完整缓存命中。Docker 的 SGLang 补丁需同步使用本 recipe 所带版本。

DCS 在暂停生成、成功清空本地缓存后，为新权重版本切换独立 namespace；所有 Attention-DP worker 确认切换后才发送权重并恢复生成。普通 batch 边界不切换 namespace。控制结果不确定时保持失败，不能直接恢复；丢失 ACK 通过状态回读核实，不透明重放 attach/detach。旧版本对象由 Store 正常容量淘汰回收，不执行全局 clear，因此不能跨权重版本复用。

上线前另需验证实际 GPU 的完整状态恢复、跨机器 RDMA、128K 多轮输出一致性、权重同步暂停时长和命中收益。CPU 与 loopback TCP 测试不能代替这些验收，也不能证明 D 节点 KV 传输量下降。
