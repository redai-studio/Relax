---
outline: deep
---

# GenRM 服务 API

GenRM（生成式奖励模型）服务提供基于 LLM 的响应评估。它以 Ray Serve 部署方式运行，通过 FastAPI ingress 暴露 HTTP 端点。

## 概览

| 属性 | 值 |
|------|---|
| **模块** | `relax.components.genrm` |
| **部署方式** | `@serve.deployment(logging_config=...)` |
| **入口** | FastAPI |

### 架构

GenRM 接收评分请求，并提供引擎发现和扩缩容接口。

服务使用 SGLang 引擎执行偏好评估：

1. 通过 `/generate` 接收 OpenAI 格式的聊天消息
2. 应用聊天模板并进行分词
3. 发送到 SGLang 引擎，使用可配置的采样参数
4. 返回原始模型响应文本

### 共置模式

当与 Actor 共置（共享 GPU 资源）时，GenRM 支持卸载/加载操作：

- **Offload（卸载）**：在 Actor 训练前释放 GPU 显存
- **Onload（加载）**：在 rollout 前将模型权重重新加载到 GPU

根据 GPU 分配，框架会自动识别两种 colocate 子模式：

- **Split**（`rollout_num_gpus + genrm_num_gpus == actor_total_gpus`）：GenRM 与 Rollout 占用不重叠的 bundle。
- **Shared**（`rollout_num_gpus == genrm_num_gpus == actor_total_gpus`）：GenRM 与 Rollout 占用相同的 bundle，通过 SGLang 的 `mem_fraction_static` 切分每张 GPU 的显存。GenRM 的 `mem_fraction_static` 从 `--genrm-engine-config` 读取。GenRM 不会从 Actor 同步权重，onload 仅恢复 KV cache 和 CUDA graph。

完整配置参见 [GenRM 示例](/zh/examples/generative-reward-model)。

### 多实例（`route_key`）

一次 GenRM 部署可以同时托管多个独立的评判模型（用 `--genrm-instances` 配置），由请求体里的 `route_key` 字段选择具体调用哪一个。不传 `route_key`（或服务仍使用旧的 `--genrm-model-path` 单实例配置）时，请求会落到唯一的 `"__default__"` 实例。配置格式、`/health` 与 `/metrics` 的按实例明细，以及 agentic 场景下按模块路由的写法，参见 [GenRM 示例 · 多实例 GenRM](/zh/examples/generative-reward-model#多实例-genrm一个服务托管多个评判模型)。

### 弹性副本

可以在 colocate、Full-async 和 Hybrid-async 任务上启用 `--genrm-elastic`。初始副本按训练配置放置，新增副本从相同的冻结 checkpoint 加载权重，每个副本占用独立的 Ray Placement Group。配置 QS 额外 Worker Group 时，`RELAX_ELASTIC_NODE_GROUP` 指定新增副本的资源组。在固定 Ray 节点上使用空闲 GPU 时可加 `--no-enable-affinity`。

`POST /genrm/scale_out` 和 `POST /genrm/scale_in` 的 `num_replicas` 是该模型的目标总副本数，包含初始副本。多实例任务可用 `model_name` 选择实例。传入 `wait: false` 后，可用返回的 `request_id` 到对应方向的状态端点查询。重复操作复用在途请求，其它在途扩缩请求返回 HTTP 409。扩容时已有副本不少于目标，或缩容时已有副本不多于目标，会返回 `NOOP`。若仍有副本在排空，按目标副本数强制缩容会中断这些副本的在途请求并等待资源释放，即使可用副本数已经达到目标。缩容先停止向新增副本分配请求，待在途评分结束并确认引擎退出后归还 GPU。引擎发现接口的 `min_replicas` 记录存活的初始副本数。临时卸载的副本仍计入容量，重建失败的副本在恢复前不计入。按数量优雅缩容时，GenRM 会在排空请求后复核容量，保留满足目标所需的健康副本。如果剩余容量低于目标，操作返回 `FAILED`。

`GET /genrm/scale_out` 和 `GET /genrm/scale_in` 可用 `model_name`、`status` 筛选请求。用 `POST /genrm/scale_out/{request_id}/cancel` 取消单个扩容，或用 `POST /genrm/scale_out_cancel` 按 `model_name`、`status_filter` 批量取消。批量取消支持 `dry_run: true`。候选副本仍在清理时显示 `REMOVING`，确认资源归还后显示 `CANCELLED`。

缩容也可以把 `/genrm/engines` 返回的 `url` 填入 `engine_urls` 来选择新增副本。若同时传入正数 `num_replicas`，以目标副本数为准。`dry_run: true` 会返回选中的 `selected_engines`。`force: true` 会摘流并中断这些副本的在途评分，确认引擎退出后归还 GPU。普通评分中断会返回 HTTP 503 和 `Retry-After`，partial 评分可从上次收到的 checkpoint 续跑。训练换相或没有就绪副本时，普通评分同样可重试。

同一模型一次最多并行启动两个新增副本。所有候选共用从请求受理开始计算的资源申请时限。每个候选拿到 GPU 后，再单独获得最多 `timeout_secs` 秒用于启动和健康检查。`wait: true` 时，等待受理回执和轮询进度共用 `timeout_secs` 秒。HTTP 504 表示等待超时，后台操作仍可能执行。若响应中有 `request_id`，用该 ID 查询进度。若受理回执尚未到达，`request_id` 为 `null`，请先按模型查询对应方向的请求列表和当前副本数。

GenRM 和 Rollout 共用 `--scale-out-partial-success-policy`。默认 `rollback_all` 在整批就绪后统一接流量，启动失败时回收整批候选。`keep_partial` 允许健康副本先接单，并及时释放启动失败的候选所占用的 GPU。部分成功时返回 `PARTIAL`、实际副本数和失败信息。新请求优先分配给在途请求最少的可用副本，负载相同时轮询。

在 `--autoscaler-config` 的 YAML 中可配置独立的 GenRM 策略。下面的配置启用一个 GenRM 策略，顶层 `enabled` 控制 Rollout 策略。

```yaml
enabled: false
genrm_autoscalers:
  reward:
    genrm_model: __default__
    min_engines: 1
    max_engines: 2
```

自动缩容的下限取 `min_engines` 和存活的初始副本数中的较大值。初始副本降级后，负载仍可触发自动扩容，最多扩至 `max_engines`。

此配置的状态、触发条件和历史可通过 `/autoscaler-genrm-reward` 查询，也可使用 `python -m relax.utils.autoscaler.monitor --url http://localhost:8000/autoscaler-genrm-reward` 查看。

## HTTP 端点

<SwaggerUI specUrl="/openapi/genrm.json" />

## 源码

- 实现：[`relax/components/genrm.py`](https://github.com/redai-studio/Relax/blob/main/relax/components/genrm.py)
- 基类：[`relax/components/base.py`](https://github.com/redai-studio/Relax/blob/main/relax/components/base.py)
