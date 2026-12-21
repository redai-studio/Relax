# Rollout 张量并行切换与回退耗时

[Rollout 张量并行切换示例](./README.md)使用 Qwen3-4B 和 DAPO Math，在单机八张 H20 上运行。四张 GPU 用于 Megatron 训练，另四张用于 SGLang 推理。在这次全异步作业中，推理池从四个 TP1 副本切换到两个 TP2 副本用了 170.8 秒，回退到四个 TP1 副本用了 123.8 秒。两次计时都包括等待权重同步、分批替换副本、广播权重和生成探测，不含计划生成和客户端轮询。

按[切换至 TP2 并回退](./README.md#2-切换至-tp2-并回退)提交请求，分别从 `applied` 和 `rolled_back` 回执读取 `elapsed_seconds` 和 `layout`。`active_revision` 跟踪配置变更，`receipts[].weight` 记录生成探测使用的权重版本。恢复 TP1 后推理继续使用新权重。

切换耗时包含等待和恢复服务的时间。要比较生成吞吐，请在两种布局稳定后分别测量相似的请求负载。
