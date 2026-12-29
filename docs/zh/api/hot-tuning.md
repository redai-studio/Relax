# 热调优 API

[下载 OpenAPI JSON](/openapi/hot_tune.json) · [启用热调优](../guide/hot-tuning.md) · [候选参数与回执](../../../examples/hot_tune/http-api.md)

展开下方接口，在 **Examples** 中选择请求示例。页面仅供查阅。实际调用请向作业的 Ray Serve 地址发送请求，并携带 `Authorization: Bearer <token>`。请勿在公共页面输入令牌。

| 分组 | 入口 | 令牌所在目录 |
| --- | --- | --- |
| Job | `/hot-tune/roles` 获取作业模式和角色，按角色查询能力、提交更新或采集 | `hot_tune.directory` |
| Rollout | `/rollout/updates` 直接查询或更新推理池 | `hot_tune.directory/rollout` |
| SFT | `/actor/sft` 查询调用点、提交训练更新、采集或暂停训练 | `sft_updates.directory` |

各入口读取对应目录下 `http-token.json` 的 `token` 字段。相同角色的两个入口共享版本和回执。HTTP 202 表示请求已受理。响应包含 `id` 时，按该 ID 查询结果。SFT 暂停请求不返回 ID，请轮询 `GET /actor/sft/training`，直到 `status` 为 `paused`。

## 验证 Rollout 灰度

以下路径相对于 `/hot-tune/roles/rollout/updates` 或 `/rollout/updates`。固定池中每个 DP 编号表示一个独立引擎，包含完整 TP 组。

1. **查能力。** GET 根路径，核对 `targets`、`layout` 和 `active_revision`。按布局顺序从 0 编号。示例需要至少两个副本，且请求上限在预留容量内。
2. **灰度。** POST `/plan` 选择 **Rollout canary**，指定 `dp_ranks`。GET `/{id}` 确认 `planned` 后，向根路径 POST **Apply plan**。等待 `applied`，核对快照的 `canary` 和回执的 `receipts[].dp_rank`。
3. **推全。** 确认灰度效果后，向根路径 POST **Promote Rollout canary**。传入灰度执行 ID 和最新版本，确认仅剩余副本发生切换。
4. **回退。** POST `/{identifier}/rollback`。灰度期间用灰度执行 ID，推全后用推全 ID 一次恢复整组。查询新回执确认 `rolled_back`。

## HTTP 端点

<SwaggerUI specUrl="/openapi/hot_tune.json" />
