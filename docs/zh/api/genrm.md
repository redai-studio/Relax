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

使用固定数量的判分副本时，Ray Serve 的 GenRM 服务根据请求体的 `route_key` 选择实例。每个实例的 `GenRMManager` 负责引擎启动、显存卸载与恢复、故障重建和关闭，并自动管理一个独立的 SGLang Router。使用 Relax 镜像和原有的 `--genrm-model-path` 或 `--genrm-instances` 配置即可，无需手动启动下文的 `relay` 和 `serve`。

从源码安装时，固定副本和独立 `serve` 需要 `sglang-router>=0.3.2`，以便按当前负载分配新的路由键。Relax 镜像已包含兼容版本。

- `POST /generate` 保留原有输入和返回格式。纯文本请求由服务套用聊天模板并分词，图文请求由引擎处理视觉输入。
- `POST /v1/chat/completions` 支持非流式 OpenAI 聊天请求。可省略 `model`，如填写则需与所选实例的服务模型名一致。可通过 `X-SMG-Routing-Key` 让相关请求优先使用同一副本。
- 每个引擎只在提供 HTTP 服务的主节点启动一个转发进程。原生 Router 按负载为新键分配引擎和注意力 DP 副本，转发进程将聊天请求的 DP 编号转换为引擎请求头。文本请求使用 `routed_dp_rank`。管理器在卸载显存和重建引擎期间保留调用方缓存的 HTTP 地址，暂停转发并返回 503。恢复时管理器使用新的内部密钥重启仅监听本机的 Router，核对监听进程后检查副本注册状态。全部就绪后恢复转发。
- 断点续判使用同一 Router 生成，中止时将未完成请求的 ID 发给该实例的各主节点，避免中止同一组引擎上的其他请求。`--genrm-backend rollout` 仍使用策略模型的推理服务。
- 断点续判开启 `--sglang-enable-metrics` 后，固定副本的请求总数记录在 `perf_detail/genrm/router/requests`。每个引擎的队列和吞吐仍按物理地址采集。只有通过弹性租约确定了目标引擎时才记录 `perf_detail/genrm/engine_<i>/requests`。

### 共置模式

当与 Actor 共置（共享 GPU 资源）时，GenRM 支持卸载/加载操作：

- **Offload（卸载）**：在 Actor 训练前释放 GPU 显存
- **Onload（加载）**：在 rollout 前将模型权重重新加载到 GPU

根据 GPU 分配，框架会自动识别两种 colocate 子模式：

- **Split**（`rollout_num_gpus + genrm_num_gpus == actor_total_gpus`）：GenRM 与 Rollout 占用不重叠的 bundle。
- **Shared**（`rollout_num_gpus == genrm_num_gpus == actor_total_gpus`）：GenRM 与 Rollout 占用相同的 bundle，通过 SGLang 的 `mem_fraction_static` 切分每张 GPU 的显存。GenRM 的 `mem_fraction_static` 从 `--genrm-engine-config` 读取。GenRM 不会从 Actor 同步权重，onload 仅恢复 KV cache 和 CUDA graph。

完整配置参见 [GenRM 示例](/zh/examples/generative-reward-model)。

### 多实例（`route_key`）

一次 GenRM 部署可以同时托管多个独立的评判模型（用 `--genrm-instances` 配置），由请求体里的 `route_key` 字段选择具体调用哪一个。只有一个实例时可以省略 `route_key`，多个实例时需显式指定。配置格式、`/health` 与 `/metrics` 的按实例明细，以及 agentic 场景下按模块路由的写法，参见 [GenRM 示例 · 多实例 GenRM](/zh/examples/generative-reward-model#多实例-genrm一个服务托管多个评判模型)。

### 弹性副本

启用弹性扩缩容时，使用 `/generate` 提交文本或图文请求。管理器为每次请求分配副本并跟踪其完成状态，缩容前会等待在途请求结束。此模式不启动固定副本的 Router。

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

## 独立部署的 OpenAI 路由

如果已经单独部署了多台 SGLang 评分引擎，可以通过 `relax.backends.sglang.genrm_router` 提供非流式 `POST /v1/chat/completions`。这种部署方式独立于 Ray Serve。网关可使用 Relax 镜像自带的原生 Router 或 `sglang-router>=0.3.2`。同一组引擎需要使用相同的服务模型名和相同的可路由 DP 数。

注册时，转发进程会核对 `/server_info` 中的 DP 宽度。旧版引擎用 `dp_size` 表示可路由宽度，SGLang v1 可通过 `attn_dp_size` 单独上报。校验通过后，转发进程统一通过 `dp_size` 向 Router 报告可路由宽度。转发每个请求前，它通过本机引擎的 `/model_info` 核对当前 `served_model_name`，缺省时使用 `model_path`。模型名不符或无法取得元数据时，请求会失败。不同权重请使用不同的服务名。Router 保留健康检查，并关闭会把客户端 4xx 计入副本故障的熔断器。

在网关和各转发进程上配置相同的私密环境变量 `GENRM_ROUTER_API_KEY`。建议在网关另设 `GENRM_CLIENT_API_KEY` 供客户端使用，省略时沿用路由密钥。引擎开启鉴权时，在它所在的机器设置 `GENRM_ENGINE_API_KEY`。请保持引擎和原生路由端口私有，并在可信网络中部署转发进程。

在每台引擎所在机器运行一个 `relay`。这里假设本机引擎端口为 31018，注意力 DP 为 16，`WORKER_IP` 是网关可以访问的本机地址。

```bash
python -m relax.backends.sglang.genrm_router relay \
  --host "$WORKER_IP" --engine-url http://127.0.0.1:31018 --dp-size 16
```

在入口机上将 `MODEL` 设为引擎对外提供的模型名，传入各 `relay` 地址。网关负责启动和关闭仅监听本机回环地址的原生路由。

```bash
python -m relax.backends.sglang.genrm_router serve \
  --model "$MODEL" --dp-size 16 \
  --worker-urls "http://$WORKER_IP_1:31020" "http://$WORKER_IP_2:31020"
```

等待 `GET http://127.0.0.1:31100/health` 返回 200，表示注册的模型和所有预期 DP 副本均已就绪。使用客户端密钥作为 Bearer Token，向 `http://127.0.0.1:31100/v1/chat/completions` 发起请求。跨机访问网关时用 `--host` 指定监听地址。

原生路由为每个新键选择负载最低的副本。客户端可以传入 `X-SMG-Routing-Key` 让相关请求使用同一副本，默认每次请求生成新键。若评分请求共享文本前缀，可以设置 `--prefix-chars 4096 --prefix-limit 32768`，仅对 `max_completion_tokens` 等于 32768 的请求按字符串消息内容的前 4096 个字符分组。每条请求均独立判分。

## HTTP 端点

<SwaggerUI specUrl="/openapi/genrm.json" />

## 源码

- 实现：[`relax/components/genrm.py`](https://github.com/redai-studio/Relax/blob/main/relax/components/genrm.py)
- 基类：[`relax/components/base.py`](https://github.com/redai-studio/Relax/blob/main/relax/components/base.py)
