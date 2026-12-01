# NPU 显存对账与 TMS 泄漏定位方案

## 1. 背景

在 Qwen3.5-35B-A3B 8 die colocate RL 任务中，`npu-smi` 出现两类看起来不一致的数字：

```text
HBM-Usage:      55142 MB
Process memory: 40405 MB
差值:           14737 MB
```

同时，Relax 的 `Memory-Usage` 中曾出现：

```text
total_GB = 61.27
free_GB  = 58.09
used_GB  = 3.18
allocated_GB = 27.49
reserved_GB  = 27.96
```

这里 `used_GB` 是已使用量，计算方式是：

```python
free, total = torch.npu.mem_get_info(device)
used = total - free
```

`allocated_GB` / `reserved_GB` 是进程 allocator 的虚拟/预留计数，不等于设备物理 HBM。

本方案的目标，是把 `npu-smi HBM-Usage`、`npu-smi Process memory`、Relax allocator 计数和 TMS 实际分配四套数据对齐，确认类似 `14.7GB` 的差值到底属于：

1. TMS `aclrtMallocPhysical` / `aclrtMapMem` 管理的物理页
2. SGLang/actor 的 allocator reserved/cache
3. SGLang graph、KV cache、HCCL
4. driver/CANN 或其他不可见进程

重点区分“统计口径差异”和“真实 TMS 外泄漏”。

---

## 2. 需要同时采集的四类数据

### 2.1 设备物理显存

```bash
npu-smi info
```

记录每颗 chip 的：

```text
HBM-Usage(MB)
```

### 2.2 每进程的 NPU 显存

```bash
npu-smi info -t proc-mem -i <card> -c <chip>
```

记录：

```text
Process id
Process name
Process memory(MB)
Process id in container
```

注意：`Process memory` 不保证完整覆盖 TMS 物理分配，不能直接求和当作 HBM。

### 2.3 Relax actor allocator

在 `Memory-Usage` 阶段日志基础上，同时记录：

```python
free, total = torch.npu.mem_get_info(device)
allocated = torch.npu.memory_allocated(device)
reserved = torch.npu.memory_reserved(device)
```

重点阶段：

- `before offload model`
- `after offload model`
- `before update_weights`
- `after update_weights`
- `before wake_up model`
- `after wake_up model`
- `Step-Memory-Peak`

### 2.4 SGLang scheduler allocator

在 SGLang 的以下路径附近增加同样的内存打印：

```text
release_memory_occupation
resume_memory_occupation
pause_generation
continue_generation
graph capture begin/end
```

至少记录：

```text
device
free/total/used
torch.npu.memory_allocated
torch.npu.memory_reserved
```

SGLang 现有的 `continue_generation` 只打印 `reserved`：

```text
torch.cuda.empty_cache() called: reserved 53096.0 MB -> 53096.0 MB (freed 0.0 MB)
```

需要补齐 `free/total/used` 和 `allocated`，否则无法判断它和 `npu-smi HBM-Usage` 的差值来源。

---

## 3. TMS 分配追踪

当前 TMS 的调试日志是编译期开关：

```text
torch_memory_saver/csrc/utils.h

// #define TMS_DEBUG_LOG
```

### 3.1 诊断轮构建

只在诊断环境打开：

1. 取消 `// #define TMS_DEBUG_LOG` 的注释
2. 重新构建 memory-saver wheel：

```bash
cd /root/sgl-kernel-npu
bash build.sh -a memory-saver
```

3. 安装诊断 wheel 后运行单步任务。

### 3.2 需要汇总的 TMS 日志

`TMS_DEBUG_LOG` 会输出类似：

```text
TorchMemorySaver.cuda_malloc ptr=... size=... tag=...
TorchMemorySaver.cuda_free ptr=...
TorchMemorySaver.pause ptr=... size=... tag=...
TorchMemorySaver.resume ptr=... size=... tag=...
```

按 tag 汇总：

```text
TMS_live(tag) = sum(malloc size) - sum(free size)
```

重点关注：

```text
default
cuda_graph
weights
kv_cache
activation
```

其中 `cuda_graph` 是当前已知的主动保留项：

```text
keeping cuda_graph allocation mapped
```

本次 job 中每个 SGLangEngine 约 5 个 allocation，合计约 `364MB`。这部分是 TMS 主动保留，不是 TMS 外泄漏。

---

## 4. 分阶段采集点

不要只看一个瞬间，按下面的阶段采样：

| 阶段 | 触发点 | 重点 |
|---|---|---|
| SGLang 启动完成，graph capture 前 | SGLang engine ready 前 | SGLang 基础 allocator |
| graph capture 完成 | `Capture target decode NPU graph end` | graph 内存 |
| SGLang release 完成 | `/release_memory_occupation` 返回 200 | weights/KV/cache 是否释放 |
| actor offload 完成 | `Memory-Usage after offload model` | actor TMS 是否释放 |
| update weights 完成 | `Memory-Usage after update_weights` | update 临时 pool |
| actor wake 完成 | `Memory-Usage after wake_up model` | actor 权重重新映射 |
| 训练 step 完成 | `Step-Memory-Peak` | 训练峰值 |
| 下一轮 offload | 下一次 `after offload model` | 是否累计增长 |

每次采集都记录同一时刻的：

```text
timestamp
device
npu-smi HBM-Usage
npu-smi Process memory
actor allocated/reserved
SGLang allocated/reserved
TMS live allocations
```

---

## 5. 建议的自动采样脚本

### 5.1 设备侧

```bash
while true; do
  ts=$(date '+%F %T.%N')
  echo "=== ${ts} ===" >> /tmp/npu_mem_trace.log
  npu-smi info >> /tmp/npu_mem_trace.log

  for card in 0 1 2 3; do
    for chip in 0 1; do
      echo "--- card=${card} chip=${chip}" >> /tmp/npu_mem_trace.log
      npu-smi info -t proc-mem -i "${card}" -c "${chip}" \
        >> /tmp/npu_mem_trace.log 2>&1 || true
    done
  done

  sleep 2
done
```

### 5.2 Relax/SGLang 侧

在每个阶段记录：

```python
import torch

free, total = torch.npu.mem_get_info()
allocated = torch.npu.memory_allocated()
reserved = torch.npu.memory_reserved()
print(
    f"stage={stage} rank={rank} device={device} "
    f"total={total/1024**3:.2f}GB "
    f"free={free/1024**3:.2f}GB "
    f"used={(total-free)/1024**3:.2f}GB "
    f"allocated={allocated/1024**3:.2f}GB "
    f"reserved={reserved/1024**3:.2f}GB"
)
```

---

## 6. 对账公式

每个阶段计算：

```text
HBM_used = total - free

process_sum = sum(npu-smi Process memory of all processes on one chip)

residual = HBM_used - process_sum

allocator_reserved = actor_reserved + sglang_reserved

tms_live = sum(TMS malloc sizes) - sum(TMS free sizes)
```

判定规则：

### A. `residual ≈ tms_live`

说明差值主要是 TMS 物理分配。`npu-smi` 的 Process memory 对 TMS 的归属不完整，不是泄漏。

### B. `residual ≈ allocator_reserved - process_sum`

说明差值主要是 allocator reserved/cache，不是实际 HBM 泄漏。

### C. `release/offload` 后 `residual` 仍很大，且 `tms_live ≈ 0`

说明是 SGLang graph / HCCL / driver / 其他进程，不是 actor TMS。

### D. 每轮 `after offload` 的 residual 持续增长

这才是实际的 TMS 管理外泄漏，需要进一步按 tag 和进程定位。

---

## 7. 对照实验顺序

### Step 1：单步诊断任务

保持和主实验一致的配置，只跑一个 step：

```text
NUM_ROLLOUT=1
SGLANG_MEMORY_SAVER_CUDA_GRAPH=true
TMS_HOOK_MODE=preload
max-tokens-per-gpu=8192/10240
```

采集全部阶段数据。

### Step 2：graph A/B

对比：

```text
A: SGLANG_MEMORY_SAVER_CUDA_GRAPH=true
B: SGLANG_MEMORY_SAVER_CUDA_GRAPH=false
```

判断 14.7GB 是否和 graph capture / graph 常驻有关。

### Step 3：TMS debug wheel

如果普通日志无法定位，换用开启 `TMS_DEBUG_LOG` 的 memory-saver wheel，按 tag 统计 live allocation。

### Step 4：多步稳定性

跑 2~3 个完整 step，比较每轮：

```text
after offload residual
after wake residual
TMS live
```

- 稳定：不是泄漏
- 递增：是 TMS 管理外泄漏

---

## 8. 结果表格式

最终整理成下表：

| Stage | device used | npu-smi process sum | residual | actor alloc/reserved | SGLang alloc/reserved | TMS live | 结论 |
|---|---:|---:|---:|---:|---:|---:|---|
| SGLang after load | | | | | | | |
| SGLang after graph | | | | | | | |
| SGLang after release | | | | | | | |
| actor after offload | | | | | | | |
| after update_weights | | | | | | | |
| actor after wake | | | | | | | |
| training peak | | | | | | | |
| next offload | | | | | | | |

---

## 9. 当前已知的参考结论

基于已有日志，可以确定：

- `used_GB` 是已使用量，不是剩余量。
- `allocated_GB` / `reserved_GB` 是 allocator 虚拟/预留计数，不是物理 HBM。
- `after offload model` 曾出现 `used_GB=3.18`、`allocated_GB=27.49`、`reserved_GB=27.96`，说明 TMS pause 后物理页已经释放，allocator 计数未同步降低。
- SGLang 的 `reserved 53096MB` 与 `npu-smi` 中 scheduler 的 `Process memory ≈39692MB` 相差约 `13.4GB`，加上 Python/其他基础占用约 `1.3GB`，和用户看到的 `14.7GB` 接近。
- NPU4~7 没有进程但仍有约 `2.9~3.1GB HBM`，属于驱动/CANN/其他环境基础占用，不是当前 job 的 actor。

因此优先验证：

> 14.7GB 是否主要来自 SGLang TMS/allocator reserved，而不是 actor TMS 泄漏。
