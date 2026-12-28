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

与 Actor 和 Rollout 不同，GenRM 是一个**被动 HTTP 服务** — 它不运行后台循环，仅响应传入的 `/generate` 请求。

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

## 独立部署的 OpenAI 路由

如果已经单独部署了多台 SGLang 评分引擎，可以通过 `relax.backends.sglang.genrm_router` 提供非流式 `POST /v1/chat/completions`。它独立于 Ray Serve 运行，训练服务原有的 `/generate` 路径保持不变。请使用 Relax 镜像自带的原生 SGLang Router。同一组引擎需要使用相同的服务模型名和相同的可路由 DP 数。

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
