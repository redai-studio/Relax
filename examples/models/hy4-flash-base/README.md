# Hy4-flash-base 文本与图文 SFT

该实验配方使用 [腾讯 Hy4-flash-base](https://huggingface.co/tencent/Hy4-flash-base) 的原始 BF16 分片。以 `03e6bd9b999947851848f0b6ee9657919c7f88d3` 为核对版本。支持纯文本对话，以及带图片、工具调用和工具观察的多轮轨迹。图文 packing 支持整篇分配和单篇跨卡切分。暂不支持视频、音频、FP8 训练和在线 HF 导出。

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

文本训练的 `SEQ_LENGTH` 默认为 4096，超长样本整条跳过。验证前统计实际分词长度与跳过率。长尾数据集应单独报告各长度区间的覆盖率。压缩索引和滑窗独立处理每篇文档。文本和 32K 图文配方分块计算注意力分数，长文档的稀疏层仍有二次计算开销。动态 all-to-all 需要将分片计数传回 CPU。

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
PYTHONPATH=. python examples/opensearch_vl/tools/audit_data.py --hy4-opensearch-vl \
    --model "$MODEL_DIR/Hy4-flash-base" --data-dir "$DATA_DIR/opensearch_vl/32k" \
    --max-samples-per-split 8 --output "$SAVE_DIR/$EXP_NAME/audit.json"
bash scripts/entrypoint/ray-job.sh "$SCRIPT" relax
```

默认 1 个 epoch、全局批量 32、上下文 32768、每 100 步做验证、每 200 步及最后一步保存分布式断点。超长轨迹整条跳过，不截断图片。务必记录最终的样本覆盖率和训练步数。此路径会产生较大的含优化器断点，启动前检查存储空间。训练内 loss 和 PPL 不能替代生成评测。

按 [OpenSearch-VL 的 HY4 示例](../../opensearch_vl/README.md#hy4-flash-base) 导出最后一步，导出时传入 `--native-template` 保留基座原生模板。使用支持 HY4 的处理器和推理服务，参照 [V\*Bench 评测说明](../../opensearch_vl/evaluation.md) 设置数据目录、去重索引、模型来源、服务和客户端共用模板。官方处理器参考 [Transformers PR 50903](https://github.com/huggingface/transformers/pull/50903)，在隔离的评测环境中安装。服务使用基座原生模板，评测端的 `preserve_history_template` 将 `no_user_assistant_token` 设为 `true`，关闭额外的用户与助手角色分隔符。先将 `HF_CHECKPOINT` 指向原始基座并运行 `bash "$SCRIPT" benchmark vstar base`，再切换到本次导出权重及其来源记录并运行 `bash "$SCRIPT" benchmark vstar relax`。最后执行 `bash "$SCRIPT" compare`，只接收同协议两组各 191 题的完整结果。每图预算包含合并网格的行末标记。

## 256K / 1M 图文 packing 性能验证

使用 4 台 8 卡 SM10x 机器，每台机器的 8 张卡在同一个 NVLink 域内。镜像需要 [FA4](../../../docker/blackwell-runtime.md) 和 DeepEP v2。长轨迹还需要 TileLang，支持 FlashMLA 和 FlashInfer 加速。沿用上面的模型、数据和输出目录变量，所有节点须能以相同路径访问这些目录。训练文件须包含图片和对应的对话。

同一脚本提供三档性能配置。每次选择一档，切换时同步更换训练数据和实验名。三档默认从原始 HF 基座启动，不保存断点。只有 `opensearch` 默认启用 `hy4_opensearch_vl`。长轨迹和 `peak` 保留用户与助手分隔符，使用默认导出模板。复现旧版无分隔符的长轨迹时，需沿用原训练模板并在导出时传入 `--native-template`。长轨迹需要断点时设置 `SAVE_INTERVAL` 并使用独立的 `EXP_NAME`，恢复时保持数据、图像预算和并行配置一致。

| 参数   | 输入           |  上下文 | GBS | 每卡 token 上限 | 正式步数 | 专家均衡 |
| ------ | -------------- | ------: | --: | --------------: | -------: | -------- |
| `peak` | 多篇短文档拼包 |  262144 | 800 |           16384 |        7 | LPT      |
| `256k` | 多图长轨迹     |  262144 |  64 |           16384 |       12 | 原始顺序 |
| `1m`   | 多图长轨迹     | 1048576 |   8 |           65536 |       12 | 原始顺序 |

```bash
export TRAIN_FILE=multimodal.jsonl
export EXP_NAME=hy4-packed-run1
SCRIPT=scripts/training/sft/run-hy4-flash-base-32xgpu.sh
bash scripts/entrypoint/ray-job.sh "$SCRIPT" peak
```

长轨迹将最后一个参数换成 `256k` 或 `1m`。三档默认使用 TP1、PP2、CP16、EP8。可以用 `GLOBAL_BATCH_SIZE` 和 `NUM_ROLLOUT` 覆盖批量和步数。自定义上下文仍用 `packed` 配合 `SEQ_LENGTH`。256K 对图像展开后超长的样本整条跳过，1M 沿用长轨迹测试的 `keep` 策略，超长样本可能导致显存不足，启动前先核对长度分布。

`peak` 默认开启梯度归约重叠，可用 `--no-overlap-grad-reduce` 关闭。自动校准要求全层重算，使用 selective 重算时请传入已有的 `--expert-loads`。脚本先校准 1 步，按层汇总各专家的路由次数。校准成功后从原始基座重新开始，按 LPT 分配专家，同时重排门控权重、校正偏置和两组专家权重。统计文件保存在 `$SAVE_DIR/$EXP_NAME-calibration/loads.json`。同一基座和相近数据分布可在 `peak` 后加 `--expert-loads /path/to/loads.json` 跳过校准。专家重排可能改变并列分数的选取和浮点归约顺序。

默认每张图最多 256 个合并网格 token，另计行末标记。用 `--image-max-token-num 4096` 放宽到基座的像素上限，仍需按图像网格对齐。切换预算后重新核对样本长度和覆盖率。

当文档数少于 CP 大小，或单篇对齐后超过 17,408 个位置时，各卡按镜像片段切分每篇文档。其余包按整篇文档做长度均衡，首段各卡只编码本地文档里的图片。镜像切分使用已有的 `--vision-dp-when-tp`，TP1 下按 CP 组分摊冻结的 ViT。按 patch 数分配图片，同网格图片分批编码，然后汇集投影特征并恢复图像顺序。没有分到图片的卡也参与汇集。

EP 组位于同一 CP 组内且所有分片不超过 17,408 个位置时可使用 DeepEP。CP16、EP8 等长镜像切分时，每卡 17,409～65,536 个位置的全层重算配方可以先汇集未展开的专家输入，再按路由选行。超过 40,960 个位置时异步卸载残差，需预留宿主机锁页内存。跨 CP 组或不等长的长分片保留普通交换路径。

DeepEP 全层重算默认缓存展开后的专家输入。每卡 16,384 个 token、Top‑K 16、通道数 1536、BF16 且负载均衡时，仅输入张量每层每卡约 768 MiB。可在所有 rank 统一设置 `RELAX_HY4_CACHE_DISPATCH=0`，重算时复用通信句柄重新分发。对比时固定数据与并行配置，同时记录步耗时和峰值显存。

以下示例分别测试机内 CP8、共享专家双流和选择性重算。用独立实验名分开比较。CP8 对应 DP2，每卡上限 32,768，要求偶数 GBS。选择性重算只重算注意力，可能提高显存峰值。

```bash
EXP_NAME=hy4-cp8 bash scripts/entrypoint/ray-job.sh "$SCRIPT" 256k --context-parallel-size 8
EXP_NAME=hy4-overlap bash scripts/entrypoint/ray-job.sh "$SCRIPT" 256k --moe-shared-expert-overlap
EXP_NAME=hy4-selective bash scripts/entrypoint/ray-job.sh "$SCRIPT" 256k --recompute-granularity selective
```

整步 MFU 用 `perf/mfu/step` 按步时加权，包含取数等待，训练阶段另看 `perf/mfu/actor_train`。两者均排除重算、通信和填充，冻结视觉塔和压缩索引只计前向。比较时固定数据顺序、全局批量、学习率与精度。

### GPU 对照

在对应镜像中运行单卡前反向对照及四卡路由测试。

```bash
RELAX_RUN_BLACKWELL_GPU_TESTS=1 python -m pytest -q tests/models/test_hy4_packed_gpu.py
RELAX_RUN_BLACKWELL_GPU_TESTS=1 python -m pytest -q tests/gpux4/models/test_hy4_deepep.py
```

## Midtrain 混合训练

把以下内容保存为 `$DATA_DIR/mix.yaml`，设置 `TRAIN_FILE=mix.yaml`，继续使用上面的 SFT 入口。纯文本对话用 `text` 配方，图文对话可用 `packed` 配方。配置中的相对路径以 YAML 文件所在目录为准。

```yaml
datasets:
  chat: {path: messages.jsonl, weight: 1}
  documents: {path: documents.jsonl, weight: 1, format: raw_text}
```

对话保留 `messages` 和可选的 `images`。每篇原文一行，例如 `{"text":"第一段。\n第二段。"}`。原文直接分词，末尾缺少 EOS 时补齐，按文档做下一词预测。示例权重按一个逻辑 epoch 内的样本数分配，小数据源可能重复。用 `train/dataset/documents/token_fraction` 核对实际监督 token 占比，分开跟踪两个源的 loss。

## OpenR1-MM 多模态 GRPO（实验）

SFT 和 RL 共用 `scripts/models/hy4-flash-base.sh`。RL 使用原生 SGLang 图文采样和 Megatron Actor，四台机器各起一个 TP8 采样引擎。启动脚本通过 `--sglang-external-model-package relax.models.hy_v4_flash.sglang` 加载 [HY4 Flash 模型、图文处理器和专用算子](../../../relax/models/hy_v4_flash/sglang)，实现移植自 [SGLang ccb8d9cc](https://github.com/sgl-project/sglang/commit/ccb8d9ccaa309f71dda42e37517a7b0ee6afae8d)。所有节点使用同一份 Relax 代码和本分支默认 Docker 镜像。`v1.0.0` 的 [镜像补丁](../../../docker/patch/latest/sglang.patch) 只补充引擎侧的配置发现、架构识别、DSA 和在线权重更新支持。带注意力 sink 的 HY4 需要 `flashmla_sparse` 解码。冻结的 ViT 和 Engram 大表从 HF 基座加载，切换训练与采样时通过 CPU 备份保留，请预留主机内存。

<!--
**升级到 SGLang v1.0.1 或更高版本时清理兼容代码**

[v1.0.1 已内置模型](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/models/hunyuan_v4_flash.py)和[图文处理器](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/multimodal/processors/hy_v4_vl.py)。迁移时按以下顺序验证。

1. 去掉启动脚本的 `--sglang-external-model-package`，用上游实现核对图文 token、分层 RoPE、DSA sink 和 BF16 Engram 数值。将相关测试的导入切到上游模块。
2. 在 CUDA Graph 回放下连续执行两轮 Shard P2P 更新，检查 IndexPool、Engram 和 iHC 派生权重，比较更新前后的 logprob 与 Actor 输出。上游 `load_weights` 会刷新部分派生权重，直接写入参数时仍需验证刷新路径。
3. 通过后删除 `relax/models/hy_v4_flash/sglang/` 和外部包注册测试，移除镜像补丁中已被上游覆盖的适配。独立保留仍需要的 Shard P2P 更新逻辑及数值回归测试。

-->

默认读取 `DATA_DIR` 下的 `multimodal-open-r1-8k-verified/data/train-00000-of-00001_converted_noextract.parquet`，使用 `prompt`、`image` 和 `label` 三列。复用前面的 Ray 和目录配置，清除 SFT 文件名和保存间隔。

```bash
unset TRAIN_FILE SAVE_INTERVAL
export EXP_NAME=hy4-openr1mm
export GLOBAL_BATCH_SIZE=256 NUM_ROLLOUT=200
bash scripts/entrypoint/ray-job.sh scripts/training/multimodal/run-hy4-flash-base-32xgpu-openr1mm.sh
```

当基座配置启用 `engram_fp8_embedding` 且词表权重为 BF16 时，SGLang 在加载冻结分片时按行模拟一次 FP8 量化。Engram 门控与 Actor 一样使用 FP32 RMSNorm 的 epsilon 和点积累加。可在镜像内运行 `python -m pytest -q tests/models/test_hy4_engram_gpu.py` 核对词表与门控。在线验收时同时检查首次更新前、更新后的 `train/train_rollout_logprob_abs_diff` 和 `train/mismatch_kl`。

默认使用 Relax Shard P2P 同步权重。Actor 将 EP8 的 BF16 专家按全局专家号拆成 gate、up 和 down 视图，由接收端映射到 TP8。验收新模型或新拓扑时，在启动命令末尾追加 `--check-shard-p2p-weight-consistency`，首轮会额外执行原生 Bridge 同步以核对参数。常规训练默认跳过此校验。校验时保留基座独有的视觉塔和 Engram 表。每轮发布完成后原址刷新投影缓存，以保留 CUDA Graph 地址。比较同步耗时请排除首轮建图和校验，并核对直接传输占比及回退字节数。

TRT-LLM 将每张卡的专家宽度从 192 补到 256，TP0–5 接收有效切片，TP6–7 保留零填充。使用 EFA 时请确保各节点都安装了 NIXL LIBFABRIC 插件。检测到活动 EFA 端口且未指定 `UCX_NET_DEVICES` 或 `NCCL_IB_HCA` 时，Shard P2P 优先使用可用的 LIBFABRIC 插件。其他环境沿用 UCX。

默认允许 SGLang 调度重叠、Radix Cache 和 FlashInfer 自动调优。Decode CUDA Graph 最大批大小为 64，Prefill 图由引擎按模型兼容性选择。确认实际回放时检查 Decode batch 日志中的 `cuda graph: True`。需要统计空回复和答案格式时，可追加 `--rollout-result-dir "$SAVE_DIR/$EXP_NAME/rollout_result"`，该目录会保存每条样本的提示、回答与标签。

每轮抽取 32 个问题，每题生成 8 个回答。GBS 须为 16 的倍数。提示与回答各限 2,048 token，图像预算默认 1,024，可用 `--image-max-token-num` 调整。验收时核对两端图文输入 token、原始奖励、组内奖励方差、梯度和第二轮采样的权重版本。比较首尾窗口的 raw reward 时同时报告空回复率和截断率。

## 断点与导出

冻结压缩索引和 Engram 大表，训练 Engram 投影、归一化及其他语言参数。四个表在常规训练中按所属流水段的数据并行组分行加载，packed 配方按 EP 组分行加载。EP 组完全位于一个 CP 组内时，packed 训练根据各卡的文档长度和哈希头范围预先计算 Engram 通信量。普通 NCCL 可变长度路由仍需在主机读取收发计数。断点只记录原始基座身份和模型训练状态，恢复时需保留原始基座。新版记录校验图像预处理配置（如有）、冻结分片大小和 safetensors 文件头，无法检测仅修改张量数据的情况。旧记录不含图像预处理指纹，恢复时需自行核对该文件。无版本号的记录还需保留分片修改时间。以相同的 `SAVE_DIR`、`EXP_NAME` 和模型继续训练。显式使用新实验名可避免意外恢复旧断点。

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
