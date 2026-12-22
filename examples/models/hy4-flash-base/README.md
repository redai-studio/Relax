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

同一脚本提供三档性能配置。每次选择一档，切换时同步更换训练数据和实验名。三档都从原始 HF 基座启动，不保存断点。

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

长轨迹将最后一个参数换成 `256k` 或 `1m`。三档均使用 TP1、PP2、CP16、EP8。可以用 `GLOBAL_BATCH_SIZE` 和 `NUM_ROLLOUT` 覆盖批量和步数。自定义上下文仍用 `packed` 配合 `SEQ_LENGTH`。256K 对图像展开后超长的样本整条跳过，1M 沿用长轨迹测试的 `keep` 策略，超长样本可能导致显存不足，启动前先核对长度分布。

`peak` 默认开启梯度归约重叠，可用 `--no-overlap-grad-reduce` 关闭。脚本先校准 1 步，按层汇总各专家的路由次数。校准成功后从原始基座重新开始，按 LPT 分配专家，同时重排门控权重、校正偏置和两组专家权重。统计文件保存在 `$SAVE_DIR/$EXP_NAME-calibration/loads.json`。同一基座和相近数据分布可在 `peak` 后加 `--expert-loads /path/to/loads.json` 跳过校准。专家重排可能改变并列分数的选取和浮点归约顺序。

每张图最多 256 个合并网格 token，另计行末标记。CP16 下，如果一个包少于 16 篇文档，或有文档对齐后超过 17408 个位置，各卡按前后对称的片段切分每篇文档，保留文档内的位置、图像边界和 Engram 历史。其他包继续按整篇文档做长度均衡。任一卡的本地总长度超过 17408，或 EP 组跨越多个 CP 组时，同一 EP 组的专家通信统一回退到 NCCL。

整篇分配时首段各卡只编码分到的图片。镜像切分时首段各 CP 卡会先编码整包图片，再取对应片段。视觉塔和图像投影保持冻结。

整步 MFU 用 `perf/mfu/step` 按步时加权，包含取数等待，训练阶段另看 `perf/mfu/actor_train`。两者均排除重算、通信和填充，冻结视觉塔和压缩索引只计前向。比较时固定数据顺序、全局批量、学习率与精度。

### GPU 对照

在对应镜像中运行单卡前反向对照及四卡路由测试。

```bash
RELAX_RUN_BLACKWELL_GPU_TESTS=1 python -m pytest -q tests/models/test_hy4_packed_gpu.py
RELAX_RUN_BLACKWELL_GPU_TESTS=1 python -m pytest -q tests/gpux4/models/test_hy4_deepep.py
```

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
