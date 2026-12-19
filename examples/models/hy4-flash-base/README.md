# Hy4-flash-base 文本与图文 SFT

该实验配方使用 [腾讯 Hy4-flash-base](https://huggingface.co/tencent/Hy4-flash-base) 的原始 BF16 分片。以 `03e6bd9b999947851848f0b6ee9657919c7f88d3` 为核对版本。支持纯文本对话，以及带图片、工具调用和工具观察的多轮轨迹。256K 配方支持按整篇文档划分上下文。暂不支持视频、音频、单篇文档跨卡切分、FP8 训练和在线 HF 导出。

## 在已有 Ray 集群上启动

准备四台 8 卡机器，各节点需能以相同路径读取模型、数据和输出目录。模型目录需要完整的权重索引、分片、配置、分词器和原始 Jinja 模板。训练文件每行一个 JSON 对象，示例如下。

```json
{"messages":[{"role":"user","content":"2 加 3 等于多少？"},{"role":"assistant","content":"5"}]}
```

```bash
export MODEL_DIR=/path/to/models  # 包含 Hy4-flash-base 子目录
export DATA_DIR=/path/to/data
export TRAIN_FILE=train.jsonl
export SAVE_DIR=/path/to/checkpoints
export EXP_NAME=hy4-text-smoke
export RAY_JOBS_ADDRESS=http://ray-head:8265
export RELAX_SKIP_CLUSTER_CLEANUP=1
NUM_ROLLOUT=10 SAVE_INTERVAL=5 bash scripts/entrypoint/ray-job.sh \
    scripts/training/sft/run-hy4-flash-base-32xgpu.sh
```

默认 TP1、CP1、PP2、EP8、ETP1，GBS 64，BF16 参数、FP32 梯度累加，分布式 Adam，逐层重算。首段持有第 0 到 20 层，末段持有第 21 到 41 层。四路残差以三维张量跨段传递。每段都需要同一微批的 token 和物理文档边界。原始基座的角色分隔符在 SFT 和离线导出时均启用，监督助手内容与轮次结束符。

`SEQ_LENGTH` 默认为 4096，超长样本默认跳过。验证前统计实际分词长度与跳过率。长尾数据集应单独报告各长度区间的覆盖率。压缩索引和滑窗独立处理每篇文档。当前 PyTorch 实现分块计算注意力分数，长文档的稀疏层仍有二次计算开销。动态 all-to-all 需要将分片计数传回 CPU。

## OpenSearch-VL 图文训练

按 [OpenSearch-VL 数据准备](../../opensearch_vl/data-preparation.md) 生成 `$DATA_DIR/opensearch_vl/32k/{train,val,test}.jsonl` 和图片。使用 `Hy4-flash-base` 的初始权重，保留图像和工具观察。视觉塔、视觉投影和 Engram 大表从基座加载并冻结，语言模型参与训练，压缩索引保持冻结。首个流水段按每张图独立编码，后续段仅接收图像范围和网格。图像行末标记参与三维旋转位置计算，不参与语言监督。

```bash
export MODEL_DIR=/path/to/models
export DATA_DIR=/path/to/data
export SAVE_DIR=/path/to/checkpoints
export EXP_NAME=hy4-flash-base-opensearch-vl-32k
export RELAX_SKIP_CLUSTER_CLEANUP=1
unset NUM_ROLLOUT
SCRIPT=examples/opensearch_vl/scripts/run-hy4-flash-base-32xgpu.sh
PYTHONPATH=. python examples/opensearch_vl/tools/audit_data.py \
    --model "$MODEL_DIR/Hy4-flash-base" --data-dir "$DATA_DIR/opensearch_vl/32k" \
    --max-samples-per-split 8 --output "$SAVE_DIR/$EXP_NAME/audit.json"
bash scripts/entrypoint/ray-job.sh "$SCRIPT" relax
```

默认 1 个 epoch、全局批量 32、上下文 32768、每 100 步做验证、每 200 步及最后一步保存分布式断点。超长轨迹整条跳过，不截断图片。务必记录最终的样本覆盖率和训练步数。此路径会产生较大的含优化器断点，启动前检查存储空间。训练内 loss 和 PPL 不能替代生成评测。

按下节导出最后一步后，使用支持 HY4 的处理器和推理服务，参照 [V\*Bench 评测说明](../../opensearch_vl/evaluation.md) 设置数据目录、去重索引、模型来源、服务和客户端共用模板。官方处理器参考 [Transformers PR 50903](https://github.com/huggingface/transformers/pull/50903)，在隔离的评测环境中安装。服务和评测端都使用 `preserve_history_template` 启用角色分隔符，保持原生工具输出。先将 `HF_CHECKPOINT` 指向原始基座并运行 `bash "$SCRIPT" benchmark vstar base`，再切换到本次导出权重及其来源记录并运行 `bash "$SCRIPT" benchmark vstar relax`。最后执行 `bash "$SCRIPT" compare`，只接收同协议两组各 191 题的完整结果。每图预算包含合并网格的行末标记。

## 256K 图文 packing 性能验证

先按 OpenSearch-VL 流程核验模型精度。性能脚本沿用上面的模型、数据和输出目录变量，训练文件须包含真实图片和对应的对话。每轮使用新的实验名，脚本不保存断点。

```bash
export EXP_NAME=hy4-packed-run1
export TRAIN_FILE=multimodal.jsonl
bash scripts/entrypoint/ray-job.sh scripts/training/sft/run-hy4-multimodal-256k-peak.sh
```

高显存脚本内置 4 节点、每节点 8 卡、节点内 EP8 和 SM10x 镜像下的性能配置。默认 GBS 800，运行 7 步，取后 5 步统计。启用 FA4、DeepEP v2（96 SM）、专家 LPT、节点内 Engram、门值及分发缓存，使用 12 个预取线程、3 个在途批次、间隔 10 步的手动回收和节点本地审计。要求每组有独立的节点内 NVLink 通信域，所有节点可见相同的基座和数据。

首次未提供 `RELAX_HY4_EXPERT_LOADS` 时，先用独立实验运行 1 步，不存断点。按层汇总 CP16 的路由量，写到共享目录 `$SAVE_DIR/$EXP_NAME-calibration/loads.json`。校准成功后从原始 HF 权重重新启动，校准不计入步数或 MFU。已有同一基座和领域的统计时，设置该变量即可跳过校准。选用唯一实验名，所有节点的本地审计路径默认为 `/tmp/$EXP_NAME-trace`。

实际打包数量、吞吐和峰值显存取决于文档长度、图片分布及路由负载。遇到很长的单篇文档时，建议设置 `HY4_OVERLAP_GRAD_REDUCE=0`，并先检查单步显存与梯度同步。显存不足或需要手工选择优化项时使用以下脚本。

```bash
export EXP_NAME=hy4-packed-run2
export TRAIN_FILE=multimodal.jsonl
export GLOBAL_BATCH_SIZE=800 NUM_ROLLOUT=7
export RELAX_HY4_FA4=1  # 仅用于带独立 FA4 的 Relax SM10x 镜像
# 单节点内 EP8 且具备 DeepEP v2 时可额外设置
export RELAX_HY4_DEEPEP=1 RELAX_HY4_FAST_ROUTER=1 RELAX_FUSED_LOGPROB_ENTROPY=1
export SFT_IN_FLIGHT=3 SFT_PREFETCH_WORKERS=12
bash scripts/entrypoint/ray-job.sh scripts/training/sft/run-hy4-multimodal-256k.sh
```

采用 TP1、PP2、CP16、EP8、ETP1。每个物理包有 262144 个位置，至少需要 16 篇完整文档。CP 按文档长度分配到各卡，单篇长文档仍可能造成负载不均。每图最多 256 个合并网格 token，另计行末标记。用 `${HY4_AUDIT_ROOT:-$SAVE_DIR}/$EXP_NAME-trace` 中两个流水段的逐包记录核对原文长度、图片和视觉 token。分别报告有效输入、监督 token 和填充比例，不能把包长当作单篇长度。

可用 `HY4_MANUAL_GC_INTERVAL=10` 让各 rank 在步间统一回收，最后一步的回收开销也计入整步时间。若共享盘写入抖动，可设 `HY4_AUDIT_ROOT=/tmp` 并使用每次运行唯一的 `EXP_NAME`。结束后从所有节点收集 `/tmp/$EXP_NAME-trace/*.jsonl`，核对合计 32 份文件、每份行数等于全部微批数。自定义脚本默认写共享目录，高显存脚本默认写节点本地目录。

| 变量                                     | 用途                                                                                                                                     |
| ---------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `RELAX_HY4_FAST_HEAD`                    | 分块投影用 BF16 输入、FP32 累加和输出。反向将 FP32 梯度拆成三份 BF16 残差分别计算，归约顺序可能引入浮点差异。                            |
| `RELAX_HY4_CACHE_ATTN`                   | 每层在同一微批内复用注意力输出和归一化统计量。单卡超过 17408 个位置时恢复重算。显存紧张时设为 0。                                        |
| `RELAX_HY4_FUSED_STREAMS`                | 融合四路归一化、加权归约和残差更新，保留 FP32 中间运算。                                                                                 |
| `RELAX_HY4_FA4`                          | 启用 [Relax 独立 FA4](../../../docker/blackwell-runtime.md) 和融合 QKV 重排。默认关闭。设为 0 使用 ATen 滑窗注意力和 Triton 稀疏注意力。 |
| `RELAX_HY4_DEEPEP`                       | 使用镜像中的 DeepEP v2 在节点内展开 EP8 路由。默认关闭。仅用于同一 NVLink 域内的专家并行组，脚本同时设置 `EP_DISABLE_GIN=1`。            |
| `RELAX_HY4_DEEPEP_SMS`                   | 设置 DeepEP 的 SM 数。默认 0 表示自动选择。手动设置时全组统一使用至少 4 且不超过设备 SM 总数的偶数。                                     |
| `RELAX_HY4_LOCAL_ENGRAM`                 | 用 EP 组切分冻结的 Engram 表。每组一份，可避免跨节点查表，需额外显存。训练参数仍按原 DP 组同步。默认关闭。                               |
| `RELAX_HY4_CACHE_DISPATCH`               | 同一微批缓存 DeepEP 展开后的 BF16 专家输入和 FP32 路由权重，重算跳过第二次分发。默认关闭。                                               |
| `RELAX_HY4_CACHE_GATE`                   | 在注意力缓存生效时额外保留输出门值和投影结果，重算跳过两次矩阵乘法。默认关闭。                                                           |
| `RELAX_HY4_FAST_ROUTER`                  | 同一微批复用 FP32 路由投影值，反向将梯度分成三份 BF16 残差并用 FP32 累加。默认关闭。                                                     |
| `RELAX_FUSED_LOGPROB_ENTROPY`            | 对分块输出使用仓库的 Triton 融合打分。默认关闭。                                                                                         |
| `SFT_IN_FLIGHT` / `SFT_PREFETCH_WORKERS` | 在途批次数和预取线程数，默认值分别为 2 和 8。增大在途批次数会增加主机内存需求。                                                          |

前三项由性能脚本默认启用。反向重算时复用同一微批内冻结的 Engram 查表结果，各层投影和归一化仍参与梯度计算。做对照时固定数据顺序、全局批量、学习率和重算设置。排除头两步预热，按总有效输入除以总耗时计算吞吐。整步 MFU 用 `perf/mfu/step` 按步时加权，含取数等待。训练阶段另看 `perf/mfu/actor_train`。两者均只计算有效模型工作量，排除重算、通信和填充，冻结视觉塔和压缩索引只计前向。

FA4 稀疏前向将四个位置共享的索引选择与逐位置因果掩码合并。长度能被 32 整除时，每个 32 位整数表示 32 个键的可见性，其余长度和反向仍使用原始掩码。

启用 DeepEP 时，重算复用同一微批的归约输出，重建各专家的局部输出以计算路由权重梯度。专家输出乘以 FP32 权重后按 BF16 传输并归约，舍入顺序与 NCCL 路径不同。任一卡分到的物理位置超过 17408 时，整个包统一使用 NCCL。

启用分发缓存时，所有 EP rank 必须使用相同设置。每个尚未反向的微批、每层、每卡按实际收到的专家行数额外占用显存，每行约 3,076 字节。若每卡平均收到 262,144 行，20 个 MoE 层和两个在途微批约增加 30 GiB。负载不均时峰值更高。

### 按历史路由量分配专家

若有同一基座、同一领域的路由统计，可在从 HF 开始训练时将 `RELAX_HY4_EXPERT_LOADS` 设为所有节点可见的同一份 JSON 文件路径。键为从 0 开始的稀疏层号字符串，值为按 HF 专家行号排列的非负整数计数数组。对每层统计若干代表性微批首次前向时的 Top-16 选择次数，跨 CP 汇总，排除反向重算。文件需覆盖全部稀疏层，每层 512 个计数。

导入时按 LPT 从高到低分配，每次选择当前负载最低且有余位的 EP rank，每卡专家数相等。两组专家权重、门控权重和选路校正偏置按同一顺序重排。新顺序直接保存在训练断点和导出权重中。恢复 DCP 时沿用已保存的顺序。重新从导出模型开始训练时，若要再平衡，需按新行号重新统计。遇到分数并列时 Top-K 的选择及浮点归约顺序可能变化。默认不重排。

### GPU 对照

在对应镜像中运行单卡前反向对照及四卡路由测试。

```bash
RELAX_RUN_BLACKWELL_GPU_TESTS=1 python -m pytest -q tests/models/test_hy4_packed_gpu.py
RELAX_RUN_BLACKWELL_GPU_TESTS=1 python -m pytest -q tests/gpux4/models/test_hy4_deepep.py
```

## 断点与导出

冻结压缩索引和 Engram 大表，训练 Engram 投影、归一化及其他语言参数。四个表按所属流水段的数据并行组分行加载。断点只记录原始基座身份和模型训练状态，恢复时需保留原始基座。新版记录校验冻结分片大小和 safetensors 文件头，无法检测仅修改张量数据的情况。旧版记录还需保留文件修改时间。以相同的 `SAVE_DIR`、`EXP_NAME` 和模型继续训练。显式使用新实验名可避免意外恢复旧断点。

离线导出指定迭代的 torch_dist 目录，输出目录必须不存在。保留原始视觉权重、词表映射和冻结大表，逐分片重建语言权重。需为完整 HF 副本预留磁盘空间。

```bash
python -m relax.models.hy_v4_flash.export \
    --checkpoint "$SAVE_DIR/$EXP_NAME/iter_0000005" \
    --base "$MODEL_DIR/Hy4-flash-base" \
    --output "$SAVE_DIR/$EXP_NAME-hf"
```

## 验证

```bash
python -m pytest -q tests/cpu/models/hy_v4_flash
```

先对比单文档与打包输出、梯度和双进程路由，再对照开启 Engram 的参考实现核验真实模型 logits、训练 loss 和断点恢复后的下一步。性能测试需固定数据、长度、全局批量和精度，排除预热与保存步骤。整任务 TPS 按去重后的非填充输入 token 总数除以稳态耗时计算，单卡值再除以实际卡数。另报参与 loss 的 token 数和跳过率。
