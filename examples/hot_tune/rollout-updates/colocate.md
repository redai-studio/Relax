# 在同步 Colocate 作业中调整 Rollout 和 GenRM

本页实验使用 `hot_tune: {mode: benchmark}`，仅用于性能测量。训练结果和检查点可能不正确，选定参数后请从头启动正式训练。

在 `--custom-config-path` 指定的 YAML 中配置 `hot_tune: {mode: benchmark, directory: ./updates, rollout: {}}`，每次启动使用独立的共享目录。Rollout 控制目录为 `./updates/rollout`，相对 YAML 解析。控制面从该目录的 `http-token.json` 读取 Bearer token。请勿在日志中打印 token。

适用于同步 Megatron colocate、训练和推理都启用 offload、全量权重同步、单个独立配置的 GenRM。每个副本需要同一节点上的一段连续 GPU。两种角色的单副本卡数可以不同，调整副本数时按各自宽度计算总卡数，分时模式要求两种角色都能单独用满整个池。以下示例每个副本占 8 卡，用四个节点，其中一个节点用于 Rollout，其余三个用于 GenRM。

| 变更                           | 发给 `sglang.colocate_pool` 的 candidate                       | 影响                                                                                                       |
| ------------------------------ | -------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| 同一 prompt 的采样请求共享路由 | `{"router_policy":"manual"}`                                   | 原端口重启路由器，保留引擎。可切回 `round_robin`                                                           |
| 将 1/3 副本调整为 2/2 副本     | `{"rollout_replicas":2,"genrm_replicas":2}`                    | 第二台机器上的 GenRM 退出后启动 Rollout，其余副本保留                                                      |
| Rollout 开启 DP Attention      | `{"rollout_dp":2}`                                             | 重建 Rollout 引擎，启用 DP 感知路由                                                                        |
| GenRM 开启 DP Attention        | `{"genrm_dp":2}`                                               | 重建 GenRM 引擎，刷新打分地址                                                                              |
| 分时使用 32 卡                 | `{"genrm_defer":true,"rollout_replicas":4,"genrm_replicas":4}` | 所有组生成完成后卸载 Rollout，再唤醒 GenRM 并按原组打分。回切时同时指定 `genrm_defer=false` 和两边的副本数 |

分时模式要求按组打分，关闭评估和动态过滤，且每批提交的 prompt 数等于目标批量。两种角色的引擎保留在同一批机器上，轮流使用 GPU 显存。

DP 设为 1 即关闭。DP2 下每个引擎仍占 8 卡，Attention 使用 TP4。未指定的字段保持原值。切换 DP 时 Actor 等待引擎加载和权重同步，数据游标、优化器和训练进程保留。

## 调用顺序

以下路径相对于 `/hot-tune/roles/rollout/updates`，请求均需鉴权。

1. GET 根路径，读取 `active_revision` 和 `layout`。
2. POST `/plan`，请求体示例为 `{"target":"sglang.colocate_pool","candidate":{"router_policy":"manual"},"expected_revision":0}`。
3. GET `/{id}` 查看计划。仅在 `phase=planned` 时 POST 根路径，提交 `{"plan_id":"上一步返回的 id","expected_revision":0}`。两个请求填同一个实际 revision。
4. GET `/{apply_id}` 查看结果。下一次训练卸载后执行切换，新布局首次参与采样时写入 `applied` 和从零开始的 `first_rollout_id`。性能对比单独记录切换耗时，排除切换步和首次预热。
5. 如需回退最新变更，POST `/{apply_id}/rollback`，请求体为 `{"expected_revision":1}`，填当前实际 revision。查询回退请求返回的 id，确认 `rolled_back`。

候选引擎启动失败时尝试恢复旧配置。若无法确认原引擎退出或旧配置恢复失败，停止交接并报告错误，避免两个角色同时使用一组 GPU。

## 提前一轮加载副本

只改变副本数且两边独立占卡时，至少要留出过渡轮和新布局的首轮。提交后先释放要转交的节点。状态变为 `prewarming`。在下一轮采样期间，空出的节点启动新副本，新副本不进入路由或打分缓存。采样完成后等待它释放显存，再允许 Actor 开始训练。若加载失败，恢复原布局。若进程退出无法确认，禁止再次分配卡位。

下一次权重同步时加入已准备好的副本，随后状态变为 `applied`。收据的 `timings` 记录 `transition_rollout_id`、`release_seconds`、`prewarm_seconds`、`sampling_seconds`、`wait_after_sampling_seconds`、`switch_seconds`。预热和采样同时发生，不能把两者相加。对比性能时单列过渡轮。DP、路由策略或分时模式的变更仍按原流程执行。
