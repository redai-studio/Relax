# Agentic Session 导出 CPU 压测

对应[贡献者计划 No.14](https://github.com/redai-studio/community/blob/main/contributor-program/2026-cohort-2/official-task.md#task-14)。Session 结束后，由单个后台线程组装已冻结的 Forest；排队发生在 Shard 事件循环上，取消尚未开工的导出不会占住 Forest。训练字段通过校验后才在事件循环分配 ID、发布轨迹。普通调用仍复制 Sample；导出路径交付新建的 Sample，避免再次深拷贝。

## 同机对照（2026-12-02）

基线为上游 [`f8b51c49`](https://github.com/redai-studio/Relax/commit/f8b51c49ed312e8824c3b2d7136dff9ccda22a8e)。两侧用同一脚本、同一真实 Qwen3-0.6B tokenizer，独立进程运行。真实执行 SessionShard、Forest 和训练样本打包；模拟消息编码、推理、Agent 退出和许可，不启动 Ray 集群、网络服务或训练任务。

每次先预热一次导出，再预建待测轨迹。正式窗口 6 秒：第 0.5 秒同时触发长导出，短 chat 50 次/秒、health 20 次/秒。循环迟延按每个 2 ms deadline 计算（阻塞错过的不丢）；短请求从预定时刻算到调用返回，含排队。导出从预定退出时刻算到 Shard 交付结果，整批吞吐为导出数除以末次交付用时。CPU 为测量窗口进程时间；RSS 为截至窗口结束的进程峰值，含初始化和预热。

**96 轮 × 并发 8**，每个样本 160,448 token。三对运行交替先后顺序；表中为每次独立计算后得到的中位数（最小–最大），没有合并各次的延迟样本。

| 指标                       |                  上游 main |                  本修改 |
| -------------------------- | -------------------------: | ----------------------: |
| 事件循环 P99（ms）         | 1675.93（1644.01–1917.64） |       4.39（3.98–4.41） |
| 短 chat P99（ms）          | 1713.82（1679.65–1955.38） |     10.91（9.84–13.57） |
| health P99（ms）           | 1629.71（1597.57–1871.46） |       3.31（1.60–5.98） |
| 单次导出 P99（ms，含排队） | 1737.77（1705.87–1979.49） | 431.75（410.94–437.81） |
| 整批导出完成（s）          |          1.74（1.71–1.98） |       0.44（0.41–0.44） |
| 整批吞吐（exports/s）      |          4.60（4.04–4.69） |    18.38（18.11–19.29） |
| 进程 CPU（s）              |          2.07（2.01–2.27） |       0.86（0.82–0.86） |
| 峰值 RSS（MiB）            |    780.64（778.91–784.87） | 819.61（819.53–823.20） |

长轨迹高并发下，事件循环 P99 下降 **99.74%**，超过本任务的 50% 目标；代价是峰值 RSS 中位数增加约 **39 MiB**。其他场景各测一对：事件循环 P99（上游 → 本修改）在 8 轮 × 1 为 1.52 → 1.44 ms，8 轮 × 8 为 82.99 → 1.44 ms，96 轮 × 1 为 161.85 → 1.49 ms。单次结果不用于判断稳定收益。

12 次运行均完成：共 68 次导出、3,600 次短 chat、1,440 次 health。按 Session 核对 tokens、rollout tokens、loss mask、logprobs、prompt/response、reward 和 custom advantage 的摘要，同负载两侧完全一致。关停后无残留会话、待清理请求、异步任务或导出线程。

## 复现

WSL2 / i7-13650HX，绑定 CPU 0–7；Python 3.12.3、PyTorch 2.6.0、NumPy 1.26.4、Transformers 5.22.1、Tokenizers 0.23.3。使用已安装项目 CPU 依赖的环境，只需 tokenizer 文件，不下载模型权重。以下从候选工作树运行一次长负载对照；重复时交替启动顺序，并保留每个进程各自的 JSON。

```bash
candidate=$PWD; work=$(mktemp -d); base="$work/main"; tok="$work/qwen3-tokenizer"
git worktree add --detach "$base" f8b51c49ed312e8824c3b2d7136dff9ccda22a8e
hf download Qwen/Qwen3-0.6B tokenizer.json tokenizer_config.json vocab.json merges.txt config.json \
  --revision c1899de289a04d12100db370d81485cdf75e47ca --local-dir "$tok"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset TOKENIZERS_PARALLELISM
bench="$candidate/scripts/benchmarks/benchmark_agentic_session_export.py"
run() (cd "$1" && shift && PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" taskset -c 0-7 \
  python "$bench" --tokenizer "$tok" "$@");
run "$base" --turns 96 --sessions 8 > "$work/main.json"
run "$candidate" --turns 96 --sessions 8 --baseline "$work/main.json" > "$work/candidate.json"
```
