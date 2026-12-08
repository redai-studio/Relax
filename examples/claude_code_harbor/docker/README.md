# Harbor CUDA 13 / H800 镜像

Dockerfile 通过构建参数 `TRAIN_IMAGE` 继承 `docker/Dockerfile.cu13` 的完整 Hopper `relax` 产物：

```text
registry.example.com/relax:dev-20261201-e528b189-cu13-hopper
sha256:d7ba61410c5206b438b0939c7243b3f6b15e3d1b9606e0e122b47116474a68a1
```

## 构建

从仓库根目录执行（需要 BuildKit named contexts 和私有 registry 拉取权限）：

```bash
TRAIN_IMAGE=registry.example.com/relax:dev-20261201-e528b189-cu13-hopper@sha256:d7ba61410c5206b438b0939c7243b3f6b15e3d1b9606e0e122b47116474a68a1 \
bash examples/claude_code_harbor/docker/build.sh \
  /path/to/offline-assets registry.example.com/relax:harbor-cu13-hopper
```

将 `TRAIN_IMAGE` 的 registry 和仓库名替换为实际可访问的地址；`build.sh` 要求上述固定 digest，
不接受未固定内容的 tag。镜像地址在构建时传入。

资产目录包含 `harbor-wheelhouse-0.24.0/` 与
`claude-code-runtime-2.1.308-srt-0.0.77.tar.gz`；文件及 SHA256 由 `assets.lock.json` 固定。
`image.py` 只在构建侧使用：安装隔离的 Harbor venv、解包 Claude/SRT、应用现有 SRT 补丁、
安装固定 hash 的 Muon wheel、写入 Apptainer 配置，并检查依赖和导入。
Harbor 版本为 `0.24.0+xhs.20261020.1`，Muon 为 `0.3.0`。
Muon wheel 需要访问配置的 Python wheel 仓库；可通过标准 HTTP(S)\_PROXY 构建参数访问。
镜像不内置 Relax 源码或启动脚本。构建上下文仅保留 Dockerfile、安装脚本、依赖锁文件和
SRT 补丁；训练源码、模型、数据、实验 tmp、日志、checkpoint 和凭证不进入镜像。

## 部署与启动

24 个节点使用同一镜像，先把共享盘挂载进容器、完成以下软链接准备，再由平台启动
24 节点 × 8 张 H800 / SM90 GPU 的 Ray 集群。平台还需提供 RDMA、Apptainer 所需的
namespace/mount 权限、可写且已委派 cpu/memory/pids 的 cgroup v2 subtree。
各节点的入口路径保持一致：

```text
/root/Relax/                       源码入口软链接
/root/harbor/venv/                 Harbor Python
/root/harbor/runtime/              Claude Code / SRT / 任务工具
/data/temp/claude-code-harbor/      节点本地可写缓存
/models/                          模型父目录软链接
/datasets/harbor-materialized/     数据集软链接
/checkpoints/                     共享 checkpoint 软链接
/logs/claude-code-harbor/          共享日志软链接
```

每个容器启动 Ray 前执行一次（将共享盘路径替换为实际值）：

```bash
set -e
SHARED_ROOT=/shared
SOURCE_ROOT="$SHARED_ROOT/work_dev/Relax_pevek_cc_harness"
CHECKPOINT_ROOT="$SHARED_ROOT/checkpoints"
LOG_ROOT="$SOURCE_ROOT/examples/claude_code_harbor/scripts/log"

test -f "$SOURCE_ROOT/examples/claude_code_harbor/scripts/start.sh"
test -f "$SHARED_ROOT/models/Qwen3.8-Flash-Next/model.safetensors.index.json"
test -f "$SHARED_ROOT/datasets/harbor-materialized/prompts.jsonl"
mkdir -p "$CHECKPOINT_ROOT" "$LOG_ROOT" /datasets /logs
ln -sfnT "$SOURCE_ROOT" /root/Relax
ln -sfnT "$SHARED_ROOT/models" /models
ln -sfnT "$SHARED_ROOT/datasets/harbor-materialized" /datasets/harbor-materialized
ln -sfnT "$CHECKPOINT_ROOT" /checkpoints
ln -sfnT "$LOG_ROOT" /logs/claude-code-harbor
```

共享源码需包含本次新增脚本及相应生产代码，所有节点使用相同版本。模型链接指向包含
`Qwen3.8-Flash-Next` 的父目录。日志入口指向共享源码原有的 `scripts/log`，与原实验脚本
实际写入的位置一致，不替换该目录。
GNU `ln -sfnT` 可替换软链接；若入口已经是实体目录或挂载点，它会失败，不会删除目录内容。
Dockerfile 只创建 `/datasets`、`/logs` 父目录，源码、模型、数据及输出入口由上述命令创建。
所有实际目标必须先在 24 个容器中可见，软链接不能替代共享盘挂载。

完成这些链接后，无需覆盖 `MODEL_DIR`、`DATA_DIR`、`SAVE_DIR`，沿用镜像默认值即可。
Harbor venv 和运行时保留镜像中的 `/root/harbor`；缓存 runtime 链接由启动脚本自动创建。

ClearML 配置通过 Secret 挂载到各节点 `/root/clearml.conf`，或注入其运行时环境凭证。
任务镜像仓库认证也在运行时提供；任务镜像和 SIF 缓存不打入镜像。

在已有 Ray head 中执行一条命令：

```bash
bash /root/Relax/examples/claude_code_harbor/scripts/start.sh
```

脚本通过仓库已有的逐节点工具初始化 namespace/cache，再调用已有 `ray-job.sh` 和 192 卡
8P8D 实验脚本；训练超参数、日志和作业退出状态由现有脚本管理，默认执行 200 step。
Ray 集群创建/维护及占卡脚本由平台或实验运维流程管理。本目录不另建作业监控层。

可以覆盖 `MODEL_DIR`（模型父目录）、`DATA_DIR`、`SAVE_DIR`、`HARBOR_SIF_CACHE_ROOT`；
路径在所有 worker 保持一致。Ray 地址按平台设置 `RAY_ADDRESS`，Dashboard 地址默认从已有
head 推导；网卡可通过 `NCCL_SOCKET_IFNAME` 覆盖。日志写入上述日志挂载，原实验脚本的
`EXP_NAME`、`NUM_ROLLOUT` 等环境变量仍可直接使用，额外参数通过 `start.sh -- <训练参数>` 传入。

## 必要初始化

构建时固化 Apptainer 的 `max loop devices=8192`、`systemd cgroups=no`、
`sessiondir max size=8192`、`mount slave=no`。

`start.sh --prepare` 还会在每个 worker 检查实际的 `mount slave`，值不是 `no` 时
调用 `apptainer config global --set "mount slave" no`，并回读确认；设置或校验失败则
终止准备流程，不提交训练。已为 `no` 时不重复写入，兼容旧镜像或运行时覆盖配置。
此设置用于避免 Claude/SRT 在 Apptainer 内启动嵌套 bubblewrap 沙箱时，
绑定 `/.singularity.d` 报 `Invalid argument`，从而在首次模型请求之前失败。

内核的 `user.max_user_namespaces` 在构建时不能实际设置。启动时每个 worker 检查当前值，
不足 65536 才尝试提高并回读核验，更大的值保持不变；权限不足或只读 proc 会失败并提示
在宿主/有权限的 init 步骤设置。`HARBOR_SET_USER_NS=0` 表示只检查。
镜像 `/etc/sysctl.d/90-relax-harbor.conf` 只记录期望值，不会自动修改或持久化宿主设置。

缓存只创建必要目录，以及 `runtime -> /root/harbor/runtime` 链接；已有其他实体或链接时
拒绝覆盖。平台需要提前初始化单个节点时可运行
`bash /root/Relax/examples/claude_code_harbor/scripts/start.sh --prepare`，该模式不连接 Ray。

构建和 CPU 检查不能代替真实集群的 Apptainer、Claude/SRT、评分、资源释放与训练更新验收。
