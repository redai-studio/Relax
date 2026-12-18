# Hy4-flash-base 纯文本 SFT

该实验配方使用 [腾讯 Hy4-flash-base](https://huggingface.co/tencent/Hy4-flash-base) 的原始 BF16 分片。以 `03e6bd9b999947851848f0b6ee9657919c7f88d3` 为核对版本。使用系统、用户和助手的纯文本对话。暂不支持视觉输入、工具轨迹、长上下文并行、FP8 训练和在线 HF 导出。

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

`SEQ_LENGTH` 默认为 4096，超长样本默认跳过。验证前统计实际分词长度与跳过率。长尾数据集应单独报告各长度区间的覆盖率。压缩索引和滑窗独立处理每篇文档。当前 PyTorch 实现分块计算注意力分数，长文档的稀疏层仍有二次计算开销。动态 all-to-all 需要将分片计数传回 CPU。多机吞吐与峰值显存尚待实测。

## 断点与导出

冻结压缩索引和 Engram 大表，训练 Engram 投影、归一化及其他语言参数。四个表按所属流水段的数据并行组分行加载。断点只记录原始基座身份和模型训练状态，恢复时需保留基座和冻结分片的修改时间。以相同的 `SAVE_DIR`、`EXP_NAME` 和模型继续训练。显式使用新实验名可避免意外恢复旧断点。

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
