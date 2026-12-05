<div align="center">

## Relax: An Asynchronous Reinforcement Learning Engine for Omni-Modal Post-Training at Scale

**Towards Async, Omni-Modal RL at Scale, Just Relax.**

<img src="./assets/Relax.jpg" width="800" alt="Relax">

<p>
  <a href="./LICENSE">
    <img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License">
  </a>
  <a href="https://www.python.org/downloads/">
    <img src="https://img.shields.io/badge/python-3.12-blue.svg" alt="Python 3.12">
  </a>
  <a href="https://arxiv.org/abs/2604.11554">
    <img src="https://img.shields.io/static/v1?label=arXiv&message=Paper&color=red" alt="arXiv">
  </a>
  <a href="https://redai-studio.github.io/Relax">
    <img src="https://img.shields.io/badge/docs-latest-brightgreen.svg" alt="Documentation">
  </a>
  <a href="https://github.com/redai-studio/Relax/discussions/48" target="_blank">
    <img src="https://img.shields.io/badge/WeChat-green?logo=wechat" alt="WeChat QR">
  </a>
  <a href="https://github.com/redai-studio/Relax/discussions/30" target="_blank">
    <img src="https://img.shields.io/badge/Docker-Image-blue?logo=docker" alt="Docker Image">
  </a>
</p>

<p>
  <a href="./README.md">📖 English</a> | <a href="./README_zh.md">📖 中文</a>
</p>
</div>

______________________________________________________________________

**Relax** (**R**einforcement **E**ngine **L**everaging **A**gentic **X**-modality) is a high-performance reinforcement learning post-training framework open-sourced by the Xiaohongshu AI Infra Team for multimodal large language models. Built on Ray Serve with a service-oriented architecture, Relax uses Megatron-LM as the training backend and SGLang as the inference engine. Through the [TransferQueue](https://github.com/redai-studio/TransferQueue) data transfer system, it achieves complete decoupling of training and inference, supporting end-to-end multimodal RL training from text to images, videos, and audio.

______________________________________________________________________

## ✨ Highlights

- 🌐 **Full Omni-Modal Training** — One unified framework for text, vision, and audio RL — one of the few systems capable of end-to-end Omni model (Qwen3-Omni) post-training
- ⚙️ **Service-Oriented Six-Layer Architecture** — Every role is an independent Ray Serve deployment, with native service-level elastic scheduling and fault recovery
- ⚡ **Fully Async via TransferQueue** — Rollout, Actor, ActorFwd, Reference, and Advantages run on independent GPU clusters with streaming data exchange and configurable staleness
- 🔁 **Hybrid Mode** — Separate Actor/Rollout placement groups with TransferQueue streaming, while ref / actor_fwd / advantages run in-process on the actor — pairs `--balance-data` with sub-batched forward to minimize GPU waste
- 🤖 **Agentic RL** — Multi-turn interaction, loss masking, flexible termination, and VLM multimodal context carry-over for closed-loop "execute → observe → decide" training
- 🔀 **Elastic Rollout Scaling** — Dynamically grow/shrink inference engines mid-training via HTTP REST API, with same-cluster (`ray_native`) and cross-cluster (`external`) federation modes
- 🧠 **Rich Algorithm Suite** — PPO, GRPO, M2PO, RLOO, REINFORCE++ variants, GSPO, SAPO, CISPO, and On-Policy Distillation out of the box, with pluggable rewards and built-in **GenRM** (LLM-as-judge) mode
- 🚀 **Megatron + SGLang Backends** — Megatron-LM (TP/PP/CP/EP) for MoE and deep models, SGLang for high-throughput inference, DCS for NCCL-broadcast weight sync
- 📦 **Production-Ready Ops** — HealthManager auto-recovery, centralized Metrics Service (WandB / TensorBoard / ClearML), and Apprise real-time notifications

______________________________________________________________________

## 📢 News

- **2026-12-04 · `main` only:** Added a [Qwen4-35B-A3B multimodal SFT recipe](https://github.com/redai-studio/Relax/pull/892) for two 8-GPU nodes with Megatron Bridge. This recipe is not in v0.2.0.
- **2026-11-30 · [Relax v0.2.0 released](https://github.com/redai-studio/Relax/releases/tag/v0.2.0):** Scale rollout engines during Hybrid training, keep the last successful Megatron checkpoint if a save fails, and try 512K and 1M-token SFT recipes for Qwen3.8-Flash-Next.

______________________________________________________________________

## 🏗️ Architecture

<div align="center">
  <img src="./assets/arch.png" width="80%" alt="Relax Architecture">
</div>

Relax adopts a **six-layer service-oriented architecture** where every role is deployed as an independent [Ray Serve](https://docs.ray.io/en/latest/serve/index.html) deployment, cleanly separating orchestration, components, engines, backends, and distributed capabilities:

| Layer             | Responsibility                                                                                                               |
| :---------------- | :--------------------------------------------------------------------------------------------------------------------------- |
| **Entrypoints**   | `train.py` — signal handling, CLI parsing, Ray cluster connection, Controller launch                                         |
| **Orchestration** | `Controller` (training loop, global restart), `Service` (placement groups, lifecycle), `Registry` (role & algorithm mapping) |
| **Components**    | Ray Serve deployments: **Actor**, **Rollout**, **Critic**, **ActorFwd**, **Advantages**, **GenRM**                           |
| **Engine**        | SGLang rollout engine, pluggable reward functions, request router, data filters                                              |
| **Backends**      | **Megatron-LM** training backend (TP/PP/CP/EP) and **SGLang** inference engine                                               |
| **Distributed**   | Ray Actor groups (RolloutManager / GenRMManager) and **DCS** (Distributed Checkpoint Service) for NCCL/GLOO weight sync      |

**Three execution modes** are supported:

- **Colocate (Sync)** — Actor and Rollout time-share the same GPUs; Rollout writes a full batch to TransferQueue, then yields GPUs for training. Memory-efficient for constrained hardware and strict on-policy (`max_staleness=0`).
- **Fully Async** — Actor, Rollout, ActorFwd, Reference, and Advantages run on **independent GPU clusters** in parallel, exchanging data through TransferQueue and syncing weights asynchronously through DCS for maximum throughput with configurable staleness.
- **Hybrid** — Actor and Rollout sit on **separate GPU placement groups** (like Fully Async) and exchange data via TransferQueue with configurable staleness, but ref / actor_fwd / advantages run **in-process on the actor's own GPUs** via `TensorBackuper` + `_switch_model` (like Colocate). Enables streaming pipelines plus `--balance-data` without paying for standalone ref/actor_fwd services.

> 📖 Learn more: [Architecture Guide](docs/en/guide/architecture.md) · [Fully Async Training](docs/en/guide/fully-async-training.md) · [Hybrid Training](docs/en/guide/hybrid-training.md) · [Elastic Rollout Scaling](docs/en/guide/elastic-rollout.md)

______________________________________________________________________

## 🧠 Supported Algorithms

| Algorithm                  | Type                | Description                                       |
| :------------------------- | :------------------ | :------------------------------------------------ |
| **PPO**                    | Actor-Critic        | Proximal Policy Optimization                      |
| **GRPO**                   | Policy Optimization | Group Relative Policy Optimization                |
| **M2PO**                   | Policy Optimization | Second-Moment Trust Policy Optimization           |
| **RLOO**                   | Policy Optimization | REINFORCE Leave-One-Out                           |
| **REINFORCE++**            | Policy Optimization | Token KL-to-go with global normalization          |
| **REINFORCE++-baseline**   | Policy Optimization | Group-baseline REINFORCE++ variant                |
| **GSPO**                   | Policy Optimization | Group-wise Sequence-level Policy Optimization     |
| **SAPO**                   | Policy Optimization | Soft Adaptive Policy Optimization                 |
| **CISPO**                  | Policy Optimization | Clipped Importance-ratio Soft Policy Optimization |
| **On-Policy Distillation** | Knowledge Transfer  | Teacher-student KL penalty distillation           |

> 📖 See the [Algorithm Reference](docs/en/examples/algorithms.md) for objectives, recipes, and execution-mode constraints.

______________________________________________________________________

## 🤖 Supported Models

Relax is designed for **omni-modal RL training** — text, vision, and audio in one unified framework. Multimodal data is configured via the `--multimodal-keys` flag, with complete image/video/audio processing pipelines under `relax/utils/multimodal/` for fine-grained control over image token counts, video frame sampling, and audio sample rates.

The table lists model variants and examples. See the linked recipes and guides for training modes and environment requirements.

| Model Family                                                                                     | Sizes                                      | Modality              | Examples and Workflows                                                                                                                                                                                     | Backend  |
| :----------------------------------------------------------------------------------------------- | :----------------------------------------- | :-------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------- |
| **Qwen3**                                                                                        | 4B, 30B-A3B (MoE)                          | Text                  | Math reasoning, code, multi-turn dialogue, tool use                                                                                                                                                        | Megatron |
| **Qwen3-VL**                                                                                     | 4B, 30B-A3B                                | Vision + Language     | Visual QA, image understanding, multimodal reasoning                                                                                                                                                       | Megatron |
| **Qwen3.5**                                                                                      | 4B, 9B, 27B, 35B-A3B, 122B-A10B, 397B-A17B | Text + Vision         | Reasoning, SFT, visual QA, multimodal reasoning                                                                                                                                                            | Megatron |
| **Qwen3-Omni**                                                                                   | 30B-A3B                                    | Text + Vision + Audio | Audio-visual QA, omni-modal understanding                                                                                                                                                                  | Megatron |
| **Qwen3.6**                                                                                      | 27B, 35B-A3B                               | Text + Vision         | Reasoning, visual QA, multimodal reasoning                                                                                                                                                                 | Megatron |
| **Qwen3.8**                                                                                      | 27B                                        | Text + Vision         | Reasoning, SFT, visual QA, multimodal reasoning                                                                                                                                                            | Megatron |
| **[Qwen3.8-Flash-Next](docs/en/guide/qwen38-long-context.md)**                                   | —                                          | Text + Vision         | 512K / 1M SFT recipes for 32 Blackwell GPUs with the CUDA 13 image                                                                                                                                         | Megatron |
| **[Qwen4](scripts/training/sft/run-qwen4-35B-A3B-vl-sft-16xgpu.sh)**                             | 35B-A3B (MoE)                              | Text + Image          | BF16 multimodal SFT recipe on `main`: 16 GPUs across two nodes, with the vision tower and projection frozen                                                                                                | Megatron |
| **GLM5**                                                                                         | 744B-A40B (MoE)                            | Text                  | Math reasoning, code, multi-turn dialogue                                                                                                                                                                  | Megatron |
| **[DeepSeek-V4-Flash-0731](scripts/training/sft/run-deepseek-v4-flash-sft-0731-128xgpu-fp4.sh)** | MoE                                        | Text                  | SFT with MXFP4 QAT on 128 H800 GPUs                                                                                                                                                                        | Megatron |
| **Gemma 4**                                                                                      | 26B-A4B (MoE)                              | Text                  | [Text GRPO example](scripts/training/text/run-gemma4-26B-8xgpu-colocate.sh)                                                                                                                                | Megatron |
| **Gemma 4**                                                                                      | 31B                                        | Text + Image          | [64K text SFT](docs/en/guide/sft-training.md#gemma4-31b-text-sft-at-64k) and [packed image SFT](docs/en/guide/sft-training.md#gemma4-31b-packed-image-sft) recipes; the image recipe uses CP1 and PP1 only | Megatron |
| **[Keye-VL 2.0](examples/models/keye-vl2/README.en.md)**                                         | 30B-A3B (MoE)                              | Text + Image          | Text and image RL examples for 8 GPUs with SGLang 0.5.21                                                                                                                                                   | Megatron |
| **Kimi K2.6**                                                                                    | ~1T-A32B (MoE)                             | Vision + Language     | Visual QA, multimodal reasoning; INT4 QAT training                                                                                                                                                         | Megatron |
| **[Kimi K3](./examples/models/kimi-k3/)**                                                        | ~2.78T (MoE)                               | Vision + Language     | Full-parameter / LoRA SFT, GRPO, HF export                                                                                                                                                                 | Megatron |
| **[Kimi K3.1 Pro](examples/models/kimi-k3/README.md#kimi-k31-training-entrypoints)**             | —                                          | Text + Image          | Full-parameter and LoRA SFT recipes; SGLang 0.5.21 does not support K3.1 Pro RL rollout                                                                                                                    | Megatron |
| **[dots.mocr](https://huggingface.co/rednote-hilab/dots.mocr)**                                  | 3B                                         | Vision + Language     | OCR, document understanding, multimodal reasoning                                                                                                                                                          | Megatron |

> 📖 New architectures are integrated through Megatron Bridge; see the [External Model Integration Guide](docs/en/guide/external-model-integration.md) for the rollout, training, and weight-conversion hooks.

______________________________________________________________________

## 📦 Installation

The recommended way to run Relax is via the official Docker image, which ships with all CUDA, PyTorch, Megatron-LM, SGLang, and Ray dependencies pre-installed and version-matched.

```bash
# Pull the official image
docker pull ghcr.io/redai-studio/relaxrl:latest

# Launch a container with GPUs, shared memory, and your workspace mounted
docker run -it --gpus all --ipc=host --network=host \
  -v /path/to/your/workspace:/root \
  ghcr.io/redai-studio/relaxrl:latest bash

# Inside the container
git clone https://github.com/redai-studio/Relax.git /root/Relax
cd /root/Relax && pip install -e .
```

> 📖 For GPU driver requirements, multi-node setup, and persistent storage mounts, see the [Installation Guide](docs/en/guide/installation.md).

______________________________________________________________________

## 🚀 Quick Start

Three end-to-end tasks cover **text**, **vision-language**, and **omni-modal** training. Each task downloads a public HuggingFace dataset and model, then launches training with a single script. Set `EXP_DIR=/root` (or wherever your models and datasets live) and the scripts will locate them automatically.

### Task 1 — DAPO Math (Text, 8 GPUs)

Train Qwen3-4B on [`dapo-math-17k`](https://huggingface.co/datasets/zhuzilin/dapo-math-17k) with GRPO. Reward is rule-based answer extraction plus symbolic math verification.

```bash
hf download --repo-type dataset zhuzilin/dapo-math-17k --local-dir /root/dapo-math-17k
hf download Qwen/Qwen3-4B --local-dir /root/Qwen3-4B

cd /root/Relax && export EXP_DIR=/root
bash scripts/training/text/run-qwen3-4B-8xgpu.sh
```

### Task 2 — Open-R1 (Vision-Language, 8 GPUs)

Train Qwen3-VL-4B on [`multimodal-open-r1-8k-verified`](https://huggingface.co/datasets/lmms-lab/multimodal-open-r1-8k-verified) with GRPO using the `openr1mm` reward.

```bash
hf download --repo-type dataset lmms-lab/multimodal-open-r1-8k-verified \
  --local-dir /root/multimodal-open-r1-8k-verified
hf download Qwen/Qwen3-VL-4B-Instruct --local-dir /root/Qwen3-VL-4B-Instruct

cd /root/Relax && export EXP_DIR=/root
bash scripts/training/multimodal/run-qwen3-vl-4B-8xgpu.sh
```

### Task 3 — AVQA (Omni-Modal: Image + Audio, 16 GPUs / 2 nodes)

Train Qwen3-Omni-30B-A3B on [`AVQA-R1-6K`](https://huggingface.co/datasets/harryhsing/AVQA-R1-6K) with GRPO and a multiple-choice reward.

```bash
hf download --repo-type dataset harryhsing/AVQA-R1-6K --local-dir /root/AVQA-R1-6K
hf download Qwen/Qwen3-Omni-30B-A3B-Instruct --local-dir /root/Qwen3-Omni-30B-A3B-Instruct

cd /root/Relax && export EXP_DIR=/root
bash -x scripts/entrypoint/spmd-multinode.sh \
  scripts/training/multimodal/run-qwen3-30B-A3B-omni-16xgpu.sh
```

Once running, you should see logs like:

```text
Finish rollout 0/200
training step 0/200
```

Checkpoints are saved in Megatron DCP format; convert them to HuggingFace weights with `scripts/tools/convert_torch_dist_to_hf_bridge.py`.

> 📖 Full walkthrough: [Quick Start Guide](docs/en/guide/quick-start.md) · [Customize Training](docs/en/guide/customize-training.md) · [Configuration Guide](docs/en/guide/configuration.md)

______________________________________________________________________

## ⚡ Key Features

### Fully Async Training via TransferQueue

In fully-async mode, Rollout, Actor, ActorFwd, Reference, and Advantages run on **independent GPU clusters** in parallel. Three mechanisms make this efficient:

- **StreamingDataLoader** — Actor begins consuming samples as Rollout incrementally writes them to TransferQueue, eliminating GPU idle time between phases.
- **Configurable staleness** — `--max-staleness` precisely controls how off-policy training data can drift, flexibly balancing on-policy accuracy and throughput.
- **DCS weight sync** — After each training step, weights are NCCL-broadcast from Actor to Rollout/ActorFwd/Reference via the Distributed Checkpoint Service, overlapped with the next training computation.

### Agentic RL

Relax provides first-class support for multi-turn, closed-loop "execute → observe → decide" training:

- **Multi-turn sampling with loss masking** — model outputs (mask=1) are cleanly separated from environment observations (mask=0) so only model actions participate in training.
- **Environment / Rollout decoupling** — a standard `BaseInteractionEnv` interface (`reset`, `step`, `format_observation`) lets environments evolve independently of the sampler.
- **VLM multimodal context carry-over** — `image_data` on the Rollout side and `multimodal_train_inputs` on the training side are incrementally merged each turn so visual observations concatenate correctly.
- **Flexible termination** — combine `max_turns`, token-budget exhaustion, and env-signalled `done`. The DeepEyes example demonstrates Agentic multi-turn GRPO with Qwen3-VL-30B-A3B.

### Elastic Rollout Scaling

Since 60–70% of RL training time is spent in the Rollout phase, Relax exposes **HTTP REST APIs** to dynamically add or remove inference engines mid-training without interrupting the training loop:

- **`ray_native`** mode — specify a target engine count; Relax allocates resources and launches new SGLang engines inside the current Ray cluster.
- **`external`** mode — register SGLang engines already deployed in other clusters for cross-cluster federated inference on preemptible or idle resources.

Scaling is asynchronous, idempotent, mutually exclusive, and supports graceful drain-and-remove plus cancellation with rollback. Engines from startup parameters are protected; only dynamically added engines can be scaled in.

### Megatron Training Backend & SGLang Inference

Training uses **Megatron-LM** with full Tensor / Pipeline / Context / Expert parallelism for MoE and ultra-deep models. Inference uses **SGLang** with process-lifecycle management. New model architectures plug in through Megatron Bridge for automatic HF ↔ Megatron weight conversion.

### Pluggable Reward Hub

Built-in rewards for math (DeepScaler, DAPO), GPQA, F1, IFBench, multiple-choice, multimodal Open-R1, and **GenRM** (generative LLM-as-judge). Add a custom reward by dropping a single file into `relax/engine/rewards/`.

### Production Operations

- **HealthManager** — heartbeat monitoring with two-tier auto-recovery (in-place restart first, global restart as fallback).
- **Metrics Service** — centralized Ray Serve deployment that fans out to TensorBoard, WandB, and ClearML.
- **Notifications** — real-time training alerts via Apprise (Slack, WeChat, email, and more).

______________________________________________________________________

## 📚 Documentation

Full bilingual documentation is available at **[redai-studio.github.io/Relax](https://redai-studio.github.io/Relax)**.

______________________________________________________________________

## 🧪 Examples

| Example                                                      | Description                                             |
| :----------------------------------------------------------- | :------------------------------------------------------ |
| [Algorithm Recipes](./examples/algorithms/)                  | RLOO, REINFORCE++, CISPO, and related policy optimizers |
| [DeepEyes](./examples/deepeyes/)                             | Multi-modal vision-language RL with Qwen3-VL            |
| [Search-R1](./examples/search_r1/)                           | Search-augmented single-agent and multi-agent RL        |
| [Mini-SWE-Agent](./examples/mini_swe_agent/)                 | Agentic RL for software-engineering tasks               |
| [NeMo Gym Agentic](./examples/nemo_gym_agentic/)             | Agentic environment integrations and runnable recipes   |
| [On-Policy Distillation](./examples/on_policy_distillation/) | Teacher-student knowledge distillation via KL penalty   |

______________________________________________________________________

## 🧩 Projects Built upon Relax

| Project                                                  | Description                                                                                                                                                             |
| :------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [HyperEyes](https://github.com/DeepExperience/HyperEyes) | A parallel multimodal search agent that uses Relax for efficient RL training, combining visual grounding and retrieval to search across multiple entities concurrently. |
| [Iris](https://github.com/AllSpark-Research/Iris)        | An open-weight search agent family post-trained with Relax from Qwen3.5/3.6, designed for long-horizon search, iterative evidence gathering, and context management.    |

______________________________________________________________________

## 🤝 Contributing

We welcome contributions of all kinds! Please read our [Contributing Guide](docs/en/guide/how-to-contribute.md) to get started.

______________________________________________________________________

## 📝 Citation

If you find Relax useful in your research, please cite:

```bibtex
@software{relax2026,
  title  = {Relax: An Asynchronous Reinforcement Learning Engine for Omni-Modal Post-Training at Scale},
  author = {Relax Contributors},
  url    = {https://arxiv.org/abs/2604.11554},
  year   = {2026}
}
```

______________________________________________________________________

## 📜 License

This project is licensed under the [Apache License 2.0](./LICENSE).

______________________________________________________________________

## 🙏 Acknowledgements

Relax is built upon the shoulders of excellent open-source projects:

- [Slime](https://github.com/THUDM/slime) — Scalable training and inference framework for reinforcement learning
- [SGLang](https://github.com/sgl-project/sglang) — Fast serving framework for large language models
- [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) & [Megatron-Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge) — Large-scale distributed training framework and HF ↔ Megatron weight conversion bridge, with sincere thanks to the entire **NVIDIA** team
- [TransferQueue](https://github.com/Ascend/TransferQueue) — High-performance distributed data transfer queue
- [Ray](https://github.com/ray-project/ray) — Distributed computing framework
- [HuggingFace Transformers](https://github.com/huggingface/transformers) — State-of-the-art model hub

We sincerely thank all contributors and the open-source community for making this project possible.
