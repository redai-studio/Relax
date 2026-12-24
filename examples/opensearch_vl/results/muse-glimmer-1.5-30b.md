# Muse-Glimmer-1.5-30B Verification Report (SFT, Video & RL)

End-to-end validation of **Meta Muse-Glimmer-1.5-30B** (30B hybrid 3:1 SWA + global NoPE gated-attention decoder + 50-layer ViT-G/14 with 1.5 `ij`-indexed bilinear position embeddings and 4x temporal video compression) in Relax across **precision parity**, **image tool-use SFT (OpenSearch-VL / V\*Bench)**, **multi-node 16xH800 throughput**, **real video SFT (LLaVA-Video-178K / Video-MME)**, **SFT chat-template alignment**, and **multimodal colocate GRPO RL (OpenR1-MM)**.

## 1. Precision Parity & 50-Layer ViT-G/14 Backward Audit

| Verification Check                                                        | Metric / Result                                                                                               | Status |
| ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- | ------ |
| Full VLM Forward Parity (HF vs Relax Megatron, Image + Text)              | `cos = 0.9999997` (BF16), `max_abs < 3.1e-3`                                                                  | PASS   |
| Full VLM Forward Parity (HF vs Relax Megatron, Video + Timestamps)        | `cos = 1.0000000` (FP32)                                                                                      | PASS   |
| 50L ViT-G/14 FP32 Backward Parity (all 806 ViT params, HF vs Relax)       | Forward `cos = 0.99999994`, `d_pixel_values cos = 0.99999940`, worst param grad `cos = 0.99999189` (`0` NaNs) | PASS   |
| SGLang Online Weight Sync Parity (`--check-shard-p2p-weight-consistency`) | `8,640 / 8,640` tensor checksums matched (`0` mismatches, `direct_triton_verify = PASS`)                      | PASS   |
| SGLang WeightChecker (`action="compare"`, HF vs Synced SGLang)            | `1,435 / 1,436` bit-exact; `model.norm.weight` `mean_abs_err = 0.00247` (BF16 `(x-1)+1` rounding)             | PASS   |
| SFT Chat-Template Alignment Audit (Real Checkpoint, 7 Test Cases)         | `bos=1`, `mm_leaks=0`, `exact_prefix=True`, all `<\|eom\|>`/`<\|eot\|>` supervised                            | PASS   |
| Context Parallelism Parity (`CP=1` vs `CP=2`, 8xH800 THD `all_gather`)    | Step 0 `train/loss` `0.6344764622175757` bit-exact (`0.0` diff); Step 1 diff `6.6e-8`                         | PASS   |

## 2. OpenSearch-VL 32K SFT & Official 191-Case V\*Bench (Controlled ViT Ablation)

To verify unfrozen vision-tower training (`FREEZE_VISION_MODEL=0`) has zero implementation defects, we ran a controlled 40-step (`GBS=32`, 32K packing, `LR=5e-6`) comparison on OpenSearch-VL and evaluated all checkpoints on the official 191-case V\*Bench (`smoke=false`, identical protocol hashes):

![Muse-Glimmer-1.5-30B OpenSearch-VL SFT & Controlled ViT Ablation](assets/muse-glimmer-1.5-30b-opensearch-vl-curve.png)

| Run (8xH800, 32K Packing, GBS=32)                                        | Train Loss (Start -> End)           | Official V\*Bench (191 Cases) | Delta vs Base  | Tool Successes     | `invalid_final_option` | Throughput / MFU             |
| ------------------------------------------------------------------------ | ----------------------------------- | ----------------------------- | -------------- | ------------------ | ---------------------- | ---------------------------- |
| Base (Zero-Shot)                                                         | —                                   | **59.69%** (114/191)          | —              | 145/164            | 57                     | —                            |
| Full-Param (`LR=2e-5`, 50 steps — LR overfit)                            | 0.662 -> 0.443                      | 29.84% (57/191)               | -29.84 pts     | —                  | 99                     | 10,842 tok/s                 |
| **Unfrozen-ViT (`FREEZE_VISION_MODEL=0`, `LR=5e-6`, 40 steps)**          | **0.6616 -> 0.4612**                | **82.20%** (157/191)          | **+22.51 pts** | **368/368 (100%)** | **1**                  | **11,847 tok/s (24.9% MFU)** |
| **Freeze-ViT (`FREEZE_VISION_MODEL=1`, `LR=5e-6`, 40 steps)**            | **0.6616 -> 0.4574**                | **82.72%** (158/191)          | **+23.04 pts** | **374/374 (100%)** | **2**                  | **12,729 tok/s (26.4% MFU)** |
| **Freeze-ViT `CP=2` (`TP=2, PP=2, CP=2, DP=1`, `all_gather`, 40 steps)** | **0.6345 -> 0.4293** (val `0.3868`) | **80.10%** (153/191)          | **+20.42 pts** | **370/370 (100%)** | **8**                  | **12,896 tok/s (26.0% MFU)** |

> **Key conclusion**: The earlier accuracy drop at `LR=2e-5` was pure learning-rate overfitting on the small OpenSearch-VL split (producing `99` format errors). At `LR=5e-6`, **Unfrozen-ViT achieves 82.20% (+22.51 pts, 100% tool success)** — within 1 question of Freeze-ViT (**82.72%**) — confirming end-to-end ViT backward and weight-export correctness.

## 3. Multi-Node 16xH800 SFT Performance Scaling (32K Packing)

| Topology (16xH800, 2 Nodes)   | TP / PP / CP / DP             | Global Throughput | Per-GPU Throughput | Steady MFU                 |
| ----------------------------- | ----------------------------- | ----------------- | ------------------ | -------------------------- |
| Single-Node Baseline (8xH800) | TP=2, PP=2 (23\|29), DP=2     | 12,729 tok/s      | 1,591 tok/s        | 26.4%                      |
| **2-Node Optimal (16xH800)**  | **TP=2, PP=2 (23\|29), DP=4** | **26,419 tok/s**  | **1,651 tok/s**    | **27.9% (103.8% scaling)** |

## 4. Real Video SFT (LLaVA-Video-178K) & Official 180-Q Video-MME

Trained 1 full epoch (**47 steps**, `GBS=32`, 32K packing, `LR=5e-6`, `FREEZE_VISION_MODEL=1`) on `1,514` unique real 0–30s `.mp4` videos from LLaVA-Video-178K (`avg_assistant_chars = 710.6`, `learn_lengths/mean ≈ 173.5` tokens, `multimodal_token_count/mean ≈ 5,230` tokens) with `61` disjoint held-out validation videos, then evaluated on official 180-Q Video-MME (60 videos, 6 domains, 1:1 HF-aligned SGLang):

![Muse-Glimmer-1.5-30B LLaVA-Video-178K SFT & Official 180-Q Video-MME](assets/muse-glimmer-1.5-30b-video-curve.png)

| Video Benchmark Metric                              | Base (Zero-Shot)     | LLaVA-Video-178K SFT (47 Steps, 1 Epoch)              | Delta                          |
| --------------------------------------------------- | -------------------- | ----------------------------------------------------- | ------------------------------ |
| Train Loss / Held-Out Val Loss (61 disjoint videos) | —                    | **1.2205 -> 0.5869** / **Val Loss 0.6775 (PPL 1.97)** | Steady 21.1% MFU, 10,102 tok/s |
| **Official 180-Q Video-MME Overall**                | **75.00%** (135/180) | **73.89%** (133/180; 75.14% on 177 valid)             | -1.11 pts                      |
| Sports Competition (33 Qs)                          | 51.5% (17/33)        | **72.7%** (24/33)                                     | **+21.2 pts**                  |
| Multilingual (15 Qs)                                | 60.0% (9/15)         | **73.3%** (11/15)                                     | **+13.3 pts**                  |
| `invalid_option` Format Failures                    | 34                   | **0**                                                 | **-34 (100% eliminated)**      |
| End-to-End Eval Latency (4xTP=2 SGLang)             | 327.6 s              | **166.3 s**                                           | **1.97x faster**               |

> **Root-cause analysis of Video-MME domain drops**: Per-question inspection of all 180 Video-MME responses confirms this drop is caused by **reasoning-chain collapse from 0%-CoT SFT data**, not a video/vision implementation bug:
>
> - `LLaVA-Video-178K` (`train_mp4.jsonl`, 1,514 rows) contains **0.0% CoT / thinking traces**. Supervising empty thinking across 47 steps collapsed Muse-Glimmer-1.5's response length from **980.1 chars** (Base: 177/177 valid responses `>= 500` chars with frame-by-frame reasoning) down to **20.2 chars** (Video-SFT: 177/177 valid responses `<= 50` chars, e.g., `'<response>B</response>.'`).
> - On the `143` questions where Base finished within the `2048`-token eval budget, Base scored **`135 / 143 (94.4%)`** vs Video-SFT's **`120 / 143 (83.9%)`** (`-10.5 pts`, concentrated in multi-step reasoning tasks: `Action Reasoning -14.3 pts`, `Knowledge -18.1 pts`). Meanwhile, `13 / 15` SFT gains came from eliminating Base's `34` thinking-truncation `invalid_option` failures (concentrated in Sports `+21.2 pts` and Multilingual `+13.3 pts`), and direct visual recognition (`Object Recognition`) actually **improved `+10.0 pts` (`73.3% -> 83.3%`, 0 regressions)**.
> - Preserving CoT traces in video SFT data (or using multimodal GRPO RL) and raising eval `max_tokens` avoids this reasoning collapse.

## 5. Multimodal Colocate GRPO RL Baseline (OpenR1-MM, 8xH800)

Validated full colocated GRPO RL (`scripts/training/multimodal/run-muse-glimmer-1.5-30B-8xgpu-openr1mm-colocate.sh`) on `multimodal-open-r1-8k-verified` (`15` rollouts x `16` prompts x `8` samples = `1,920` multimodal trajectories, `TP=2, PP=2 (26|26), DP=2`, `4xTP=2` SGLang, `LR=1e-6`, `max_response_len=3072`, Shard P2P online weight sync):

![Muse-Glimmer-1.5-30B OpenR1-MM Colocate GRPO RL](assets/muse-glimmer-1.5-30b-openr1mm-rl-curve.png)

| OpenR1-MM GRPO RL Metric (8xH800 Colocate)     | Early (First 5 Rollouts) | Late (Last 5 Rollouts)  | Peak / Steady Value                                 |
| ---------------------------------------------- | ------------------------ | ----------------------- | --------------------------------------------------- |
| **Mean Rule Reward (`rollout/raw_reward`)**    | **0.3000**               | **0.3688 (+6.88 pts)**  | **Peak 0.5625 (Step 11)**                           |
| **Mean Response Length (tokens)**              | 1,724.2                  | **1,397.8 (-18.9%)**    | 1,993.5 -> 1,532.6                                  |
| **Truncation Rate at 3072 tok**                | 28.75%                   | **14.69% (-14.06 pts)** | Cut in half                                         |
| **Train–Rollout Parity (`train/mismatch_kl`)** | —                        | —                       | **Mean 0.0220** (max 0.0244), `tis = 0.9998`        |
| **Shard P2P Weight Sync Latency (30B VLM)**    | 4.24 s (step v=1)        | —                       | **1.82 s steady mean** (79.0% direct, 0 mismatches) |
