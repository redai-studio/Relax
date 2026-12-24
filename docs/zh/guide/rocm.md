# AMD ROCm

Relax 可以通过基于 `docker/Dockerfile.rocm` 构建的 ROCm Docker 镜像运行在 AMD Instinct GPU 上。训练脚本、启动器和配置方式与 NVIDIA GPU 完全相同，区别只在于镜像提供了一套 ROCm 版本的底层软件栈：

- **基础镜像**：`rocm/primus:v26.11`（ROCm 10.3 SDK、ROCm 版 PyTorch 2.15，以及同时支持两代 GPU 的 Transformer Engine、flash-attn 和 aiter kernel），按 digest 固定版本。
- **SGLang v1.0.0**：从源码构建，与 CUDA 13 镜像使用相同的 Relax 补丁、Rust radix-tree cache 和 DP-aware router，并额外应用 `docker/patch/rocm/` 中的 ROCm 修复。
- **Megatron**：使用与 CUDA 13 镜像相同的 Megatron-Bridge、Megatron-Core commit 和补丁构建。

## 支持的 GPU

构建参数 `GPU_ARCH` 用于选择 GPU 架构，两个取值使用同一个基础镜像。

| `GPU_ARCH` | GPU | 说明 |
| --- | --- | --- |
| `gfx950`（默认） | MI350X、MI355X | |
| `gfx942` | MI300X、MI308X | 额外用 rocm-systems `6d77f814a5` 中的 VMM IPC 导入修复重新编译 ROCr（ROCm 10.4 起自带）。缺少这个修复时，colocate 模式下非 0 号 GPU 上的 rollout 权重会被写坏。 |

两个目标由同一个 Dockerfile 构建，并已在 MI350X 和 MI308X 上用 Qwen3-30B-A3B 分别跑通 colocate 和 fully async 两种模式的 smoke 测试。

## 构建镜像

请在仓库根目录下执行构建。构建过程不需要 GPU，但需要从 GitHub、PyPI 和 Rust 工具链服务器下载源码和软件包，最终镜像约 36 GB。

```bash
cd Relax

# MI350X / MI355X
DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile.rocm -t relax:dev-rocm-gfx950 .

# MI300X / MI308X
DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile.rocm --build-arg GPU_ARCH=gfx942 -t relax:dev-rocm-gfx942 .
```

如果构建机需要通过代理访问网络，可以使用 Docker 标准的代理参数（`--build-arg HTTP_PROXY=...`、`HTTPS_PROXY`、`NO_PROXY`）。

## 启动容器

挂载代码仓库以及模型和数据目录，并把 ROCm 设备传入容器：

```bash
docker run -it --init \
  --device /dev/kfd --device /dev/dri \
  --group-add video --group-add render \
  --ipc host --network host \
  --security-opt seccomp=unconfined \
  -v "$(pwd):/root/Relax" \
  -v /path/to/models_and_data:/root/exp \
  relax:dev-rocm-gfx950 /bin/bash
```

`/dev/kfd`、`/dev/dri` 加上 `video` 和 `render` 用户组，使容器能够访问 AMD GPU，作用相当于 NVIDIA 环境下的 `--gpus all`。`--ipc host` 为 PyTorch 和 colocate 训练提供进程间共享内存，`--network host` 让 Ray 和 SGLang 引擎直接使用宿主机网络。`--init` 会启动一个轻量的 init 进程，回收已退出的 Ray worker；否则长时间运行的任务中会不断积累 defunct 进程。

在 Apptainer 沙箱中运行 agent 工具的示例（例如 [Mini-SWE-Agent](https://github.com/redai-studio/Relax/tree/main/examples/mini_swe_agent)）还需要加上 `--privileged`，以便 Apptainer 挂载其镜像。

进入容器后，确认 PyTorch 能识别到 GPU：

```bash
rocm-smi
python -c "import torch; print(torch.cuda.device_count(), torch.version.hip)"
```

ROCm 版 PyTorch 沿用 `torch.cuda` API，因此第一个数字是 GPU 数量，第二个是 HIP 版本。

## 运行训练

使用与[快速上手](./quick-start.md)相同的脚本和环境变量启动训练。例如，Qwen3-4B 模型和 DAPO-Math 数据位于 `/root/exp` 时：

```bash
cd /root/Relax
export EXP_DIR=/root/exp
bash scripts/training/text/run-qwen3-4B-8xgpu.sh
```

镜像中已在 `/root/Megatron-LM` 预置打好补丁的 Megatron 代码，这也是 `scripts/entrypoint/local.sh` 中 `MEGATRON` 的默认路径，因此无需额外设置路径。本地启动器默认使用 8 张 GPU，如需改变，请设置 `NUM_GPUS`。

## ROCm 运行时设置

镜像会设置以下环境变量。除非正在调试它们所控制的行为，否则请保留这些设置：

| 变量 | 取值 | 作用 |
| --- | --- | --- |
| `SGLANG_USE_AITER` | `1` | 与 SGLang 官方 ROCm 镜像一样，使用 aiter 的 MoE、attention 和 norm kernel。 |
| `RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO` | `0` | 让不申请 GPU 的 Ray actor 仍能看到 GPU，避免这些 actor 中的设备检查失败。 |
| `SGLANG_RUST_BUILD_MODE` | `never` | 直接使用镜像中已编译好的 Rust radix-tree cache，而不是在每个新容器中重新编译。 |

只有当每张 GPU 分到的专家中间维度是 128 的倍数时，aiter 的 fused MoE 才会生效；否则 SGLang 会打印 `aiter CK fused-MoE does not support this layer`，并退回 Triton MoE kernel。
