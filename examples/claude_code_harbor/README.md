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
export HARBOR_RUNTIME_ROOT="${HARBOR_SIF_CACHE_ROOT}/installed-runtime"
CLAUDE_RUNTIME=/path/to/shared-root/claude-code-harbor/claude-code-runtime-2.1.308-srt-0.0.77.tar.gz

mkdir -p "${HARBOR_RUNTIME_ROOT}"
tar -xzf "${CLAUDE_RUNTIME}" --strip-components=1 -C "${HARBOR_RUNTIME_ROOT}"
patch -d "${HARBOR_RUNTIME_ROOT}/usr/local/lib/node_modules/@anthropic-ai/sandbox-runtime" \
  -p1 < examples/claude_code_harbor/sandbox-runtime-0.0.77-apptainer.patch
```

此手动安装方式将 Harbor venv 和 Claude Code runtime 放在 worker 本地盘。
启动时沿用上述 `HARBOR_RUNTIME_ROOT`；`start.sh` 创建
`${HARBOR_SIF_CACHE_ROOT}/runtime` 到它的软链接，不要提前把该链接位置建成实体目录。
使用 [Harbor 镜像](docker/README.md) 时，直接沿用镜像提供的 `/root/harbor` 路径。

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

## Qwen3.8-Flash-Next：104 / 192 卡全异步 SC + Muon

沿用脚本 `scripts/run-qwen38-flash-next-192xgpu-8p8d-async-muon-sc.sh`，通过必选的
trial YAML 读取 recipe 参数。脚本文件名保留历史名称，实际拓扑由 `SGLANG_CONFIG`
指定的静态 P/D YAML 推导；actor 固定 64 卡，优势计算使用 CPU。

| 配置                     | 默认入口 | P/D 引擎 | rollout / 总 GPU | prompt 组 × group_size | Runtime / Prepare | 逻辑 Session 上限 | TQ 单元 |
| ------------------------ | -------- | -------- | ---------------- | ---------------------- | ----------------- | ----------------- | ------- |
| `scripts/trial_104.yaml` | 默认     | 2P3D     | 40 / 104         | 32 × 16 = GBS512       | 32 / 2            | 544               | 13      |
| `scripts/trial_192.yaml` | 显式选择 | 8P8D     | 128 / 192        | 64 × 16 = GBS1024      | 80 / 4            | 1344              | 24      |

两份 P/D YAML 都使用 TP8、Attention DP2、Prefill HiCache 144 GB/rank、
Decode HiCache 128 GB/rank。这里 GB 为十进制，单个 rank 的预算由 KV、Mamba 和
QSA indexer 共享；每节点的 8 个 rank 各自分配，需为 Agent、R3 与其他运行时内存留余量。
Decode KV 保持 FP8，默认不启用 L3，P→D 使用 Mooncake RDMA。

生产配置关闭 Prefill CUDA Graph，Decode CUDA Graph 保留，capture 的最大 batch size 为 64；P/D YAML 不另行覆盖这些选项。诊断入口曾使用的全局 graphs-off 设置不属于本脚本默认值。

本脚本显式开启 GDN stable softplus、Prefill BF16 beta 与 coherent fullcore 路径（`RELAX_GDN_STABLE_SOFTPLUS=1`、`RELAX_GDN_PREFILL_BETA_BF16=1`、`RELAX_GDN_PREFILL_FULLCORE=1`；fullcore 要求 beta 同时开启），并开启 PLE FP32 gate、HC fixed down 和 MCore weighted activation（`RELAX_QWEN38_PLE_MCORE_GATE=1`、`RELAX_QWEN38_HC_FIXED_DOWN=1`、`RELAX_MOE_MCORE_WEIGHTED_ACTIVATION=1`）。这些开关经 Ray runtime env 和 worker 传播名单传入实际推理进程。HC precision scope 保持 `both`，旧 HC / routed / shared 匹配分支保持关闭；attention TP FP32 reduction 默认关闭（`RELAX_SG_ATTN_TP_FP32_REDUCE=0`）。

`config.yaml` 的 `claude_code.max_context_tokens` 设为 131072，脚本统一用于训练、
rollout 和 SGLang context length。每次更新收集所选 trial 对应的完整有效组，104 卡为 512、192 卡为 1024 个逻辑训练样本。
`--dynamic-sampling-filter-path examples.claude_code_harbor.filters.check_outcome_reward_nonzero_std`
过滤零方差组（全成功或全失败），由现有流水线继续补采；被拒绝的组不占训练批次名额。
过滤器读取导出的 `outcome_reward` metadata，兼容同一 Session 的多个导出。
SC advantage 只减组内均值，不除以标准差，也不拒绝组；移除过滤参数后，零方差组仍会进入训练。

R3 路由回放默认开启，全局预算固定为 512 GiB（`RELAX_REPLAY_CAPACITY_MB=524288`），
由 trial 指定的 13 或 24 个 TQ 存储单元分担，不是每个单元各有 512 GiB。
使用当前仓库构建的 TransferQueue（当前为 `0.1.10.dev0+relax.9784ad0.lifecycle.ack.bulkready4.replayack3.partition1`），
以支持稀疏 readiness 扫描、CLEAR_META 增量 shape 清理及 R3 写入 ACK 恢复。仅更新共享 Relax 源码不会更新镜像内的 TQ 包。
TQ 按行索引分片并使用 Ray `SPREAD` 放置；启动后核对实际宿主和 NUMA 内存余量，
因为分片不保证各单元字节数相等，`SPREAD` 也不是硬性的一节点一单元约束。

104 卡配置为 Runtime32 / Prepare2，192 卡配置为 Runtime80 / Prepare4；
`AGENTIC_CONCURRENCY` 由两者之和派生，不在 YAML 重复设置。
Runtime 只计算已放行且尚未完成的组，Prepare、Reward 和完成缓冲不计入 Runtime 目标。
组完成或受控失败后补位；每个训练 batch 收集 trial 对应数量的完整有效组，
未完成组和 FIFO 完成缓冲交给后续 batch。

Runtime、Reward、完成缓冲和在途交付共同使用有界输出预算：104 卡为 `32 + 32 = 64` 组，
192 卡为 `80 + 64 = 144` 组；驻留上限分别为 34 和 84。
普通 batch 边界在 TQ 和 staleness 条件允许时保持生成开启；权重更新、`max_staleness=2`、
下游背压和最终收尾仍会限制补位或暂停。最后一个 batch 和 final backfill 只补足训练欠账。
未设置 `--agentic-runtime-groups` 的其他 recipe 保持原调度行为。

`agentic/scheduler/` 指标分别记录 Runtime、Prepare、Reward、完成缓冲、TQ 在途组及驻留上限；`refill_blocked/` 区分权重更新、staleness、交付背压、完成缓冲压力和准备未就绪等原因。

在已准备 SGLang、Megatron 和 Muon 的训练 Python 环境中，从仓库根目录运行。模型、数据和 checkpoint 在所有 Ray 节点使用相同的绝对路径；Harbor runtime、venv 和可选 Muon 源码在每台 worker 使用相同的本地路径：

```text
${MODEL_DIR}/Qwen3.8-Flash-Next/
${DATA_DIR}/prompts.jsonl
${DATA_DIR}/tasks/
${SAVE_DIR}/${EXP_NAME}/
${HARBOR_SIF_CACHE_ROOT}/harbor-venv/bin/python
${HARBOR_RUNTIME_ROOT}/
${HARBOR_SIF_CACHE_ROOT}/runtime/  # start.sh 创建的 runtime 软链接
${HARBOR_SIF_CACHE_ROOT}/muon/   # 可选：存在时自动加入 PYTHONPATH
```

如果未部署上述 Muon 源码目录，则使用训练环境中已安装的 Muon。Harbor runtime 和系统依赖按本文前面的环境配置准备。

`TRIAL_CONFIG` 默认是 `scripts/trial_104.yaml`，也可以显式选择 `scripts/trial_192.yaml`。
文件必须存在且包含完整 `env` 映射；recipe 字段以 YAML 为准，同名环境变量不覆盖它。
`SGLANG_CONFIG` 等配置路径相对于 trial 文件解析。模型、数据、checkpoint、Harbor/Ray 路径、
`EXP_NAME` 仍由环境提供；`LR=1e-6`、SGLang running/server concurrency=128、Mamba cache=640、
admission decode cap=4096 和 R3 总预算已固定在脚本，不作为 trial 字段。

以下是手动安装环境的启动示例；使用镜像时参考 [镜像部署入口](docker/README.md)，沿用其 Harbor 路径：

```bash
export MODEL_DIR=/path/to/models
export DATA_DIR=/path/to/harbor-materialized
export SAVE_DIR=/path/to/checkpoints
export HARBOR_SIF_CACHE_ROOT=/path/to/worker-local/claude-code-harbor
export HARBOR_RUNTIME_ROOT="${HARBOR_SIF_CACHE_ROOT}/installed-runtime"
export HARBOR_PYTHON="${HARBOR_SIF_CACHE_ROOT}/harbor-venv/bin/python"
export RAY_DASHBOARD_ADDRESS=http://ray-head:8265
export NCCL_SOCKET_IFNAME=eth0  # 替换为实际 head 网卡。

TRIAL_CONFIG=examples/claude_code_harbor/scripts/trial_104.yaml \
bash examples/claude_code_harbor/scripts/start.sh
```

192 卡只需选择另一份配置：

```bash
TRIAL_CONFIG=examples/claude_code_harbor/scripts/trial_192.yaml \
bash examples/claude_code_harbor/scripts/start.sh
```

若需两步小批量验收，在训练 Python 环境生成独立 trial，并为复制后的静态配置路径保留正确含义：

```bash
python3 - <<'PY'
from pathlib import Path
import yaml

source = Path("examples/claude_code_harbor/scripts/trial_104.yaml").resolve()
config = yaml.safe_load(source.read_text())
env = config["env"]
env["SGLANG_CONFIG"] = str((source.parent / env["SGLANG_CONFIG"]).resolve())
env.update(NUM_ROLLOUT=2, ROLLOUT_BATCH_SIZE=2,
           AGENTIC_RUNTIME_GROUPS=3, AGENTIC_PREPARE_GROUPS=1, SAVE_INTERVAL=1)
target = Path("examples/claude_code_harbor/tmp/trial_smoke.yaml")
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(yaml.safe_dump(config, sort_keys=False))
PY

EXP_NAME="harbor-smoke-$(date +%Y%m%d-%H%M%S)" \
TRIAL_CONFIG=examples/claude_code_harbor/tmp/trial_smoke.yaml \
bash examples/claude_code_harbor/scripts/start.sh
```

该示例保留 104 卡拓扑和 group_size16，每步 2 组、GBS32；若改为复制 `trial_192.yaml`，
则保留 192 卡拓扑和 group_size16、GBS32。无需 oversampling 配置。
验收应确认至少完成 2 次真实 optimizer update、Harbor 评分、权重同步，以及新实验目录成功写入
checkpoint。正式运行重新选择原 trial：默认 200 step，每 20 step 保存，最多保留 2 个 actor checkpoint。

`EXP_NAME` 默认按所选 GPU 数量与 P/D 拓扑生成，显式设置的环境值优先。
104 卡默认名为 `qwen38-flash-next-cc-harness-harbor-104xgpu-2p3d-async-muon-sc`，
192 卡默认名为 `qwen38-flash-next-cc-harness-harbor-192xgpu-8p8d-async-muon-sc`。
新实验应使用新的 `EXP_NAME` 或独立 `SAVE_DIR`，避免与同拓扑旧实验共用目录。
从旧 7P9D 实验恢复时，显式设置原 `EXP_NAME`，并沿用原 `SAVE_DIR`；只设置 `SAVE_DIR`
不会自动查找旧实验。恢复前确认 `${SAVE_DIR}/${EXP_NAME}` 中存在实际 checkpoint，不能只有日志，
并保持模型及训练并行配置兼容。`--load` 和 `--save` 都使用该稳定目录。

实验日志名带时间戳。默认阻塞提交时，提交与 driver 输出位于
`examples/claude_code_harbor/scripts/log/${EXP_NAME}-<timestamp>.log`；`RAY_NO_WAIT=1`
时该文件只保留提交输出，driver 日志用 `ray job logs --address="$RAY_DASHBOARD_ADDRESS" <job-id>` 查看。
训练使用 ClearML 和 metrics service，配置及凭证需对 Ray worker 可见。

GPU 占卡进程由外部实验运维流程管理，按集群约定在运行前释放、结束或失败后恢复。

### 每节点物理 Session 池

公共 Agentic Runtime 已包含 [PR #628](https://github.com/redai-studio/Relax/pull/628)
的成员独立生成和结果／清理解耦。逻辑并发仍按完整 Group 计数：
组内已完成的 Session 不会单独触发逻辑 Group 补位。参考 Mini SWE 的执行器配额，
可保留较大的逻辑 Group 窗口，同时单独限制每节点实际运行的 Harbor trial。

两份 trial 均设置 `HARBOR_SESSION_CAPACITY_PER_NODE=56`，通过 `session_command.py`
限制每节点同时授予最多 56 个 Session 槽位。任务先在节点本地 FIFO 中等候，获得槽位后才启动原有
Harbor agent。设为 0 可关闭物理池并使用原入口；逻辑 Group 窗口由上述参数单独控制。
每个 Session 确认物理资源释放后即可正常归还槽位，不等待其同组其他 Session 结束。Train 和 Eval
共享同一节点池，Prepare 中已启动的 trial 也占物理槽位。启动监视器分别限制
排队到物理槽位授予为 1800 秒、获得槽位到首个可用 IR 注册为 1800 秒，
从 Session 启动监视器开始到首个 IR 注册的总上限为 3600 秒。
这三个预算直接定义在 `relax/agentic/session/service.py` 的常量中，不增加环境变量或命令行参数。
入口以匹配本次 Session/nonce 的原子凭据报告排队和槽位授予，后者包含单调时钟时间戳；
首个 IR 注册即解除启动期限，随后等待 Runtime 放行或模型执行不再消耗启动预算。
没有物理池的 agent 不报告排队阶段，使用总首请求期限。
`--agent-timeout=10800` 的 agent 活跃时间预算保持不变；暂停可能拉长墙钟时间，仍需结合
`agentic/startup/first_ir_waiting_max_s`、超时计数和节点 pending 数检查实际等待。

配额和 Runtime / Prepare 组数在所选 trial 的 `env` 中修改。例如，以下入口使用
`trial_192.yaml` 的 Runtime80 / Prepare4 和每节点 56 槽：

```bash
TRIAL_CONFIG=examples/claude_code_harbor/scripts/trial_192.yaml \
bash examples/claude_code_harbor/scripts/start.sh
```

56 是本 recipe 的配额，尚未证明适合任意节点和任务。两份 trial 分别显式设置 13 / 24 个 SessionShard，
按存活 GPU worker 一台一个硬绑定，并在启动时校验实际宿主完整覆盖；节点数不匹配即拒绝启动。
仍需核对每节点 CPU／祖先 cgroup 内存余量、任务峰值及 P/D HiCache。
预启动的 Prepare 也会等待首个模型请求，不能让它耗尽某个宿主的全部物理槽位。
两份生产 trial 都使用 group_size16，GBS 分别为 512 / 1024；SC、128K、decode FP8 KV 和各自 P/D 拓扑保持不变。

池状态位于节点本地 `${HARBOR_SIF_CACHE_ROOT}/session-pools/<run-scope-hash>/`，
作用域由本轮 submission ID 传入；所有参与进程必须使用相同配额。
正常槽位复用由现有 `ResourceReleaseGuard` 对精确 Session/nonce 发布 `released`：
已确认独立 supervisor 退出，且其 subreaper 通过 `waitpid` 的 `ECHILD` 确认全部后代已回收。
清理凭据还须匹配 Session、nonce、启动 attempt 和 supervisor PID；根进程退出、超时或逻辑完成不能替代证明。
释放链路不读取 cgroup 文件；CPU／内存／PID 限额仍由 Apptainer 执行。
Agent 入口先持有资源证明，再由唯一 Environment 接管；在 Admission、配置解析等尚未启动
环境的阶段失败，也会发布未分配资源的释放证明。IPC 收到 owner 校验后的 `release_ack`
才删除 Session 目录；断连不代表确认，未确认的凭据与诊断保留。该 ACK 使用独立的 v3
Launcher 协议和 socket 命名空间，不与运行中的旧 Launcher 混用。
清理预算固定为内部 20 秒（TERM 10 秒、KILL 后 5 秒、剩余时间处理收养后代），adapter 等待 25 秒。
清理不确定时先隔离 60 秒；之后在原 owner 已退出且槽位锁空闲的条件下，后续申请自动归还该
槽位配额。旧记录缺少隔离时间时，从首次发现开始计满 60 秒。计时使用同 boot 的单调时钟，
不增加配置项、定时服务或清理重试。活 owner、锁仍占用或身份读取不明时不强退。
这种到期回收不代表物理资源已确认释放；原 `unknown` 凭据保留，池状态的 `forced_reclaims`
保存旧 owner 和回收原因，明确标记 `physical_release_confirmed=false`，不替代核心的回执或 ACK。
该策略接受残留资源叠加占用的风险，也不撤销已成功导出的结果；应检查资源证明和诊断文件，
而不是删除活跃池状态。新代码应先在真实 Harbor 沙箱验证该释放链，
再验收完整训练步、权重同步和有效组吞吐；CPU 槽位测试不代表端到端提速。

`session_least_load` 独立管理 Router 路由绑定，Session 结束时释放该绑定；Router 的 seal ACK
仅确认路由关闭，与请求 abort、R3 清理和进程／容器释放凭据独立。Relax 不向 engine 发送
Session KV 标签或 `close_session` 控制，KV 由 engine 的缓存策略回收。

### 可选的 Prefill Mooncake L3

L3 默认关闭。复制生产 trial，在其 `env` 中将 `ENABLE_MOONCAKE_L3` 改为 `1`，
并添加 `MOONCAKE_L3_CONFIG: /path/to/mooncake-store.json` 才会启用；同名环境变量不覆盖 trial。
该 opt-in 能力沿用此前全异步 2P6D、全量 DCS 权重同步的验证范围，不将默认关闭 L3 的
104/192 卡运行视为 L3 验证；Decode 继续使用现有 L1/L2 HiCache。
先部署独立的 Mooncake Master、metadata service 和有内存配额的 Store provider，
再按 `scripts/mooncake-l3.example.json` 填写实际地址及 RDMA 配置。
P 客户端的 `global_segment_size` 固定为 0，provider 内存不能从现有 P 节点 cgroup 余量直接扣取。

每次提交生成独立配置和权限为 0600 的管理员密钥，保存在共享仓库的 `tmp/mooncake-l3/<submission-id>/` 下。Ray worker 只传递密钥文件路径；所有节点必须能读取同一共享路径。启用 L3 时，P 的 DCS 和引擎控制请求携带该密钥。

L3 页面同时包含 attention KV、Mamba temporal/conv、PLE short-conv 和 NGram 状态；任一组件缺失或读取字节数不完整均不能作为完整缓存命中。Docker 的 SGLang 补丁需同步使用本 recipe 所带版本。

DCS 在暂停生成、成功清空本地缓存后，为新权重版本切换独立 namespace；所有 Attention-DP worker 确认切换后才发送权重并恢复生成。普通 batch 边界不切换 namespace。控制结果不确定时保持失败，不能直接恢复；丢失 ACK 通过状态回读核实，不透明重放 attach/detach。旧版本对象由 Store 正常容量淘汰回收，不执行全局 clear，因此不能跨权重版本复用。

上线前另需验证实际 GPU 的完整状态恢复、跨机器 RDMA、128K 多轮输出一致性、权重同步暂停时长和命中收益。CPU 与 loopback TCP 测试不能代替这些验收，也不能证明 D 节点 KV 传输量下降。
