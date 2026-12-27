# Qwen4-35B-A3B 128K NVFP4 SFT

这个基准在 4 台各 8 张 SM103 的机器上运行 10 步，使用 DDP、EP8、MTP1、GBS512 和动态打包。路由专家采用 NVFP4，GDN 和 QSA 投影采用 FP8 HYBRID，共享专家保留 BF16。每步按实际训练 token 数计量吞吐。

使用本分支 CUDA 13 Blackwell 镜像，确保训练节点可以访问一致的 Relax、带补丁的 Megatron、Transformer Engine 2.18、MoK 和 cuBLAS 13.4.3.11。NVFP4 适配库与 [Qwen3.8 配方](../qwen38_nvfp4/README.md#依赖与构建) 共用。已有匹配的构建目录可直接复用，新建时运行以下命令。

```bash
export QWEN38_ADAPTER_DIR="$new_shared_build_dir"
python3 relax/backends/megatron/mok_nvfp4/native/build.py \
    --te-source "$te_checkout" \
    --cutlass "$cutlass_checkout" \
    --output "$QWEN38_ADAPTER_DIR"
```

从仓库根目录执行。各变量使用所有节点可见的绝对路径。`MEGATRON` 下应包含 `megatron/core` 和 `megatron/bridge`。默认使用镜像安装的 TE 和 MoK。需要覆盖时，将 `TE_SOURCE` 设为包含已打补丁的 `transformer_engine` 包的目录。其他 Python 模块可通过 `QWEN38_EXTRA_PYTHONPATH` 加载。离线 FlashInfer 缓存可设置 `FLASHINFER_CUBIN_DIR`。

```bash
script=scripts/training/sft/qwen4_nvfp4/run-32xgpu.sh
export MODEL_DIR="$qwen4_hf_model"
export DATA_DIR="$sft_data"
export SAVE_DIR="$shared_output_root"
export MEGATRON="$patched_megatron_root"
export QWEN38_CUBLAS_LIB_DIR="$cublas_library_dir"
export EXP_NAME=qwen4-128k-ddp-nvfp4-32gpu
bash "$script" --check
export RAY_JOBS_ADDRESS="$verified_ray_jobs_address"
RELAX_SKIP_CLUSTER_CLEANUP=1 bash scripts/entrypoint/ray-job.sh "$script"
```

`--check` 在提交机检查路径、适配库校验和与 cuBLAS 文件。仅查看训练参数可直接运行 `DRY_RUN=1 bash "$script"`，只需 `MODEL_DIR` 和 `DATA_DIR`。该模式不加载运行依赖，也不追加实跑使用的训练环境、加载目录和 TensorBoard 名称。

使用 `USE_CLEARML=1` 开启 ClearML 上报，`PROJECT_NAME` 指定项目。默认阻塞等待作业完成。`NUM_STEPS` 可调整步数，`RAY_NO_WAIT=1` 可仅等待提交。日志保存在 `$SAVE_DIR/$EXP_NAME/logs`，异步模式下用 Ray Job ID 查询训练日志。短跑不定期保存检查点。请使用新的实验名从 HF 权重开始，避免加载 `$SAVE_DIR/$EXP_NAME/checkpoints` 中已有的训练状态。
