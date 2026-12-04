# 无 Docker 环境安装

::: warning
Relax 训练栈里的每个版本号、commit 和补丁，都以 `docker/Dockerfile` 为准。Dockerfile 变动频繁，本文不再重复抄录这些钉版。如果下文与你本地 checkout 里的 Dockerfile 不一致，按 Dockerfile 执行。
:::

推荐路径仍是官方发布的镜像。本页面面向跑不了容器的主机——共享服务器、HPC 节点上 docker daemon 无法启动，或 apptainer 无法挂载 sif/sandbox 的场景（见 #119）。

## 按 Dockerfile 搭建，而不是维护第二份抄本

Dockerfile 的各个阶段（`base`、`sglang`、`train`、`hybridep_builder`、`router_builder`、`tree_core_builder`、`transferqueue_builder`、`relax`）负责编译原生 CUDA 扩展、应用仓库补丁，并钉住 SGLang、Megatron-Bridge 和 HybridEP 的 commit。在裸机主机上，按这些阶段的顺序在自己的环境里走一遍即可。旁边保留一份本仓库 checkout，这样 `docker/patch/` 下的补丁文件和 `docker/scripts/` 下的构建脚本都能直接引用。

这些阶段不会构建 SGLang 的原生内核（`sglang-kernel`、flashinfer、humming-kernels、`sgl-deep-gemm`/`sgl-deep-ep`、`tokenspeed_mla`）；它们在 base 镜像里预编译，也无法从本仓库手工复现。**必须先有与本机 torch/CUDA 组合匹配的这套内核。** 缺了它，引擎会在 import `sgl_kernel` 处停下，也就是说单靠本页无法把一台干净主机带到 Qwen3 可运行的状态。在另一台机器上用 skopeo、umoci 解开镜像层是最接近受支持环境的做法，也是取得这套产物的可行途径。

## 主机搭建与镜像构建的差异点

以下几点是 Dockerfile 在镜像内部默认成立、搬到主机上需要自行调整的地方：

- **使用用户可写的前缀目录。** 镜像各阶段以 root 身份写入 `/root`、`/opt`、`/etc`、`/sgl-workspace`。在共享节点上，源码、wheel、兼容版 FLA 树和状态记录都放在自己拥有的目录下（`RELAX_HOME`，默认 `$HOME/relax`）。只有 apt 系统包需要管理员权限，请管理员预装。Dockerfile 里的 `/etc` 留痕副本只是镜像记账，跑训练并不必需；等价物放在 `$RELAX_HOME/state` 即可。

- **让 torch wheel 自己解析 cuDNN。** Dockerfile 的 `nvidia-cudnn-cu12==9.20.0.48` 覆盖是叠在 NGC base torch 构建之上的。如果从官方 cu129 的 torch 2.9.0 wheel 起步，让 pip 按该 wheel 自身元数据解析 cuDNN（`9.10.2.21`）；不要在这条路线上强行覆盖到 9.20.0.48，否则 `pip check` 会报两份 cuDNN 记录冲突。

- **补齐 SGLang HTTP 服务的纯 Python 运行依赖。** 钉死的 SGLang commit 用 `--no-deps` 安装，是因为它自带的 `python/pyproject.toml` 面向 torch 2.13 / CUDA 13；去掉 `--no-deps` 会把这套 cu129 栈替换成不兼容的组合。HTTP 服务启动时会直接 import `uvloop`，而 Relax requirements 和 `--no-deps` 安装都不会把它拉进来，需要显式安装 `uvloop`。如果引擎启动时还有别的纯 Python 模块 import 失败，从该 SGLang commit 的 `dependencies` 里取对应条目；与 CUDA 13 或 torch 2.13 绑定的条目跳过不要装。

- **HybridEP 是可选项。** 只有跑混合专家并行时才需要构建它的 wheel。最终运行期校验在缺这个 wheel 时会跳过 HybridEP 检查；如果确实安装了，跑任何校验前先把 `RELAX_HYBRID_EP_COMMIT` 导出为钉死的 commit。

## 提交正式任务前

import 全通过不等于能训练。先在主机上把 SGLang HTTP 引擎拉起来，再用 Qwen3-0.6B 跑几个 step，然后再排正式任务。Ray 启动、SGLang 引擎拉起、NCCL 和 Megatron 训练循环各有各的失败方式。

`docker/scripts/validate_final_runtime.py` 仅适用于镜像：它从 `/etc/relax-fla042-runtime.json` 读取清单，并把报告写到 `/etc/relax-final-runtime.json`，共享主机上的普通用户没有这个权限。裸机环境跳过该脚本，以上面的检查作为主机侧验证。

如果以后出现低成本的一步式裸机搭建方式（安装脚本或 conda 环境），可以再补充到这里；在此之前，Dockerfile 仍是权威参考。
