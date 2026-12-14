<script setup lang="ts">
import { ref, computed, onMounted, watch } from 'vue'
import { useData, useRoute, withBase } from 'vitepress'

const { lang } = useData()
const route = useRoute()
const isZh = computed(() => lang.value === 'zh-CN')

const isHome = ref(false)

function checkIsHome() {
  const path = route.path
  const p = path.replace(/index\.html$/, '').replace(/\/+$/, '')
  isHome.value = p === '' || p.endsWith('/en') || p.endsWith('/zh')
}

onMounted(() => checkIsHome())
watch(() => route.path, () => checkIsHome())

const langPrefix = computed(() => (isZh.value ? '/zh' : '/en'))

interface ShowcaseItem {
  icon: string
  label: string
  labelZh?: string
  desc: string
  descZh: string
  tags: string[]
  link: string
  category: 'model' | 'algorithm' | 'task' | 'feature'
}

const items: ShowcaseItem[] = [
  // ── Models ──
  {
    icon: '◇',
    label: 'Qwen4',
    desc: 'Run DAPO Math with BF16 KV caches or fine-tune on visual reasoning with LoRA and GRPO.',
    descZh: '用 BF16 KV 缓存运行 DAPO 数学任务，或用 LoRA 和 GRPO 训练视觉推理。',
    tags: ['35B-A3B', 'MoE', 'LoRA'],
    link: 'https://github.com/redai-studio/Relax/tree/main/examples/models/qwen4/scripts',
    category: 'model',
  },
  {
    icon: '◇',
    label: 'Qwen3.8',
    desc: 'Explore long-context training with QSA, including context parallelism and packed sequences.',
    descZh: '用 QSA 训练长上下文，配置上下文并行与序列打包。',
    tags: ['27B', 'Flash-Next', 'QSA'],
    link: '/guide/qwen38-long-context',
    category: 'model',
  },
  {
    icon: '◇',
    label: 'Qwen3.6',
    desc: 'Choose a dense or MoE model for text reasoning and visual question answering.',
    descZh: '使用 27B 稠密模型或 35B-A3B MoE 模型训练文本推理与视觉问答。',
    tags: ['27B', '35B-A3B', 'Vision'],
    link: '/guide/introduction',
    category: 'model',
  },
  {
    icon: '◇',
    label: 'Qwen3.5',
    desc: 'Train text and vision models from 4B to 397B-A17B, including the 35B-A3B MoE variant.',
    descZh: '覆盖 4B 到 397B-A17B 的图文模型，包括 35B-A3B MoE。',
    tags: ['Dense', 'MoE', 'Vision'],
    link: '/guide/introduction',
    category: 'model',
  },
  {
    icon: '◇',
    label: 'Qwen3',
    desc: 'Start with 4B math reasoning or use the 30B-A3B MoE recipes for asynchronous RL.',
    descZh: '从 4B 数学推理入门，或使用 30B-A3B MoE 配方进行异步强化学习。',
    tags: ['Text', 'MoE', 'GRPO'],
    link: '/guide/quick-start',
    category: 'model',
  },
  {
    icon: '◇',
    label: 'Qwen3-VL',
    desc: 'Train visual reasoning on Open-R1 or use DeepEyes for multi-turn interactions with visual tools.',
    descZh: '用 Open-R1 训练视觉推理，或在 DeepEyes 中学习多轮调用视觉工具。',
    tags: ['Vision', 'MoE'],
    link: '/examples/deepeyes',
    category: 'model',
  },
  {
    icon: '◇',
    label: 'Qwen3-Omni',
    desc: 'Combine text, images and audio for audiovisual question answering on AVQA.',
    descZh: '在 AVQA 任务中联合处理文本、图像和音频，训练视听问答。',
    tags: ['30B-A3B', 'Audio', 'Vision'],
    link: '/guide/quick-start',
    category: 'model',
  },
  {
    icon: '◇',
    label: 'Kimi K3 / K3.1 Pro',
    desc: 'Fine-tune on text and multimodal data with full weights or LoRA. K3 also has GRPO and export recipes.',
    descZh: '支持文本和多模态数据的全参或 LoRA 微调，K3 另有 GRPO 与权重导出示例。',
    tags: ['Multimodal', 'SFT', 'LoRA'],
    link: 'https://github.com/redai-studio/Relax/tree/main/examples/models/kimi-k3',
    category: 'model',
  },
  {
    icon: '◇',
    label: 'Kimi K2.6',
    desc: 'Explore vision-language training and an INT4 quantization-aware training recipe.',
    descZh: '支持图文训练，并提供 INT4 量化感知训练配方。',
    tags: ['Vision', 'MoE', 'INT4'],
    link: '/guide/introduction',
    category: 'model',
  },
  {
    icon: '◇',
    label: 'DeepSeek V4.1 Flash',
    desc: 'Use the V4.1 Flash scripts for supervised fine-tuning and visual reasoning on Open-R1.',
    descZh: '提供 V4.1 Flash 监督微调和 Open-R1 视觉推理脚本。',
    tags: ['Vision', 'SFT', 'Open-R1'],
    link: 'https://github.com/redai-studio/Relax/tree/main/examples/models/deepseek-v4.1/scripts',
    category: 'model',
  },
  {
    icon: '◇',
    label: 'DeepSeek V4 Flash',
    desc: 'Compare the standard text RL recipe with the FP4 variant on 128 GPUs.',
    descZh: '提供 128 卡文本强化学习脚本，可对比常规与 FP4 配置。',
    tags: ['Text', 'FP4'],
    link: 'https://github.com/redai-studio/Relax/tree/main/scripts/training/text',
    category: 'model',
  },
  {
    icon: '◇',
    label: 'GLM-4.7 / GLM-5',
    desc: 'Use the 30B-A3B or 744B-A40B text model configurations for MoE training.',
    descZh: '提供 30B-A3B 和 744B-A40B 两种文本 MoE 模型配置。',
    tags: ['Text', 'MoE'],
    link: '/guide/introduction',
    category: 'model',
  },
  {
    icon: '◇',
    label: 'Gemma 4',
    desc: 'Run text RL with colocated or fully asynchronous training and rollout.',
    descZh: '使用 26B-A4B 或 31B 文本模型，选择训推共卡或全异步训练。',
    tags: ['26B-A4B', '31B', 'Text'],
    link: 'https://github.com/redai-studio/Relax/tree/main/scripts/training/text',
    category: 'model',
  },
  {
    icon: '◇',
    label: 'Keye-VL 2.0',
    desc: 'Train on text or image inputs with a sparse attention indexer and the native vision encoder.',
    descZh: '使用稀疏注意力索引器和原生视觉编码器，运行纯文本或图文强化学习。',
    tags: ['30B-A3B', 'MoE', 'Vision'],
    link: 'https://github.com/redai-studio/Relax/tree/main/examples/models/keye-vl2',
    category: 'model',
  },
  {
    icon: '◇',
    label: 'dots.mocr',
    desc: 'Train document understanding and optical character recognition with an image-text model.',
    descZh: '使用 3B 图文模型训练文字识别和文档理解。',
    tags: ['3B', 'OCR'],
    link: 'https://github.com/redai-studio/Relax/blob/main/scripts/training/multimodal/run-dotsocr2-8xgpu.sh',
    category: 'model',
  },
  {
    icon: '◇',
    label: 'Qwen-Image',
    desc: 'Optimize text-to-image generation by scoring images and replaying denoising steps.',
    descZh: '对生成图像打分，回放去噪步骤，优化文生图模型。',
    tags: ['Text to Image', 'FlowGRPO'],
    link: '/guide/diffusion-generative-rl',
    category: 'model',
  },
  {
    icon: '◇',
    label: 'SenseNova U1.5',
    desc: 'Fine-tune the image editor on paired images or train its generation branch with ART.',
    descZh: '用成对图像进行编辑任务微调，或用 ART 训练生成分支。',
    tags: ['Image Editing', 'SFT', 'ART'],
    link: '/guide/i2i-sft',
    category: 'model',
  },
  {
    icon: '◇',
    label: 'Qwen2.5',
    desc: 'Use the 7B text configuration as a starting point for dense transformer training.',
    descZh: '从 7B 文本模型配置开始，了解稠密 Transformer 的训练参数。',
    tags: ['7B', 'Text'],
    link: '/guide/introduction',
    category: 'model',
  },
  // ── Algorithms ──
  {
    icon: '△',
    label: 'GRPO',
    desc: 'Normalize rewards within each prompt group and apply a clipped policy objective without a critic.',
    descZh: '在同一提示词的多条回答间归一化奖励，无需 Critic 即可计算裁剪策略目标。',
    tags: ['Group Sampling', 'PPO-Clip'],
    link: '/examples/algorithms#grpo',
    category: 'algorithm',
  },
  {
    icon: '△',
    label: 'PPO',
    desc: 'Train a critic to estimate values and use generalized advantage estimation for policy updates.',
    descZh: '训练 Critic 估计状态价值，通过广义优势估计更新策略。',
    tags: ['Actor-Critic', 'GAE'],
    link: '/guide/ppo-training',
    category: 'algorithm',
  },
  {
    icon: '△',
    label: 'GSPO',
    desc: 'Compute a shared importance ratio for each response and clip updates at the sequence level.',
    descZh: '整条回答共享一个重要性比率，在序列级别裁剪策略更新。',
    tags: ['Sequence Ratio', 'Clipping'],
    link: '/examples/algorithms#gspo',
    category: 'algorithm',
  },
  {
    icon: '△',
    label: 'SAPO',
    desc: 'Replace hard clipping with a smooth sigmoid gate controlled by temperature.',
    descZh: '用温度参数控制平滑的 Sigmoid 门控，替代硬裁剪。',
    tags: ['Soft Gate', 'Temperature'],
    link: '/examples/algorithms#sapo',
    category: 'algorithm',
  },
  {
    icon: '△',
    label: 'CISPO',
    desc: 'Clip detached importance weights so tokens outside the clipping range can still contribute gradients.',
    descZh: '对停止梯度的权重做裁剪，让超出裁剪区间的 token 仍能贡献梯度。',
    tags: ['Token Weight', 'Stop Gradient'],
    link: '/examples/algorithms#cispo',
    category: 'algorithm',
  },
  {
    icon: '△',
    label: 'M2PO',
    desc: 'Tighten clipping when the second moment of log importance ratios on harmful tokens exceeds its budget.',
    descZh: '当不利于策略更新的 token 的对数重要性比率二阶矩超出预算时，收紧裁剪范围。',
    tags: ['Second Moment', 'Off-Policy'],
    link: '/examples/algorithms#m2po',
    category: 'algorithm',
  },
  {
    icon: '△',
    label: 'Score Centering',
    desc: 'Use rollout top-K probabilities to correct gradient drift between the sampler and trainer.',
    descZh: '利用生成时记录的 Top-K 概率，校正采样与训练分布差异造成的梯度偏移。',
    tags: ['Top-K', 'Policy Gradient'],
    link: '/examples/algorithms#score-centering-sc',
    category: 'algorithm',
  },
  {
    icon: '△',
    label: 'RLOO',
    desc: 'Compare each response with the mean reward of the other responses to the same prompt. Requires synchronous training.',
    descZh: '以同一提示词下其余回答的平均奖励为基线，当前仅支持同步训练。',
    tags: ['Leave-One-Out', 'Sync'],
    link: '/examples/algorithms#rloo',
    category: 'algorithm',
  },
  {
    icon: '△',
    label: 'REINFORCE++',
    desc: 'Accumulate token-level KL penalties into returns and normalize advantages across the training batch.',
    descZh: '将逐 token 的 KL 惩罚累积到回报中，在整个训练批次内归一化优势。',
    tags: ['KL-to-go', 'Global Norm'],
    link: '/guide/reinforce-plus-plus',
    category: 'algorithm',
  },
  {
    icon: '△',
    label: 'REINFORCE++-baseline',
    desc: 'Subtract the group mean including the current response and apply KL regularization as a separate loss.',
    descZh: '减去包含当前回答的组内平均奖励，单独计算 KL 正则损失。',
    tags: ['Group Mean', 'KL Loss'],
    link: '/guide/reinforce-plus-plus',
    category: 'algorithm',
  },
  {
    icon: '△',
    label: 'DPO',
    desc: 'Learn from pairs of preferred and rejected responses to the same prompt.',
    descZh: '使用同一提示词下的偏好回答与非偏好回答进行离线训练。',
    tags: ['Preference Pairs', 'Offline'],
    link: '/guide/dpo-training',
    category: 'algorithm',
  },
  {
    icon: '△',
    label: 'OPD',
    desc: 'Score student responses with a teacher and apply the signal to advantages or directly to the loss.',
    descZh: '由教师为学生生成的回答打分，将蒸馏信号加入优势或直接计入损失。',
    tags: ['Distillation', 'KL'],
    link: '/examples/on-policy-distillation',
    category: 'algorithm',
  },
  {
    icon: '△',
    label: 'MOPD',
    desc: 'Route samples to different teachers by data source. Compatible teachers can share GPU replicas.',
    descZh: '按数据来源将样本路由到不同教师，兼容的教师可共享 GPU 推理副本。',
    tags: ['Multi-Teacher', 'Routing'],
    link: '/blog/mopd-shared-teacher',
    category: 'algorithm',
  },
  {
    icon: '△',
    label: 'FlowGRPO',
    desc: 'Use image rewards to optimize selected steps of a stochastic denoising trajectory.',
    descZh: '用图像奖励优化随机去噪轨迹中的部分步骤。',
    tags: ['Diffusion', 'FSDP2'],
    link: '/guide/diffusion-generative-rl',
    category: 'algorithm',
  },
  {
    icon: '△',
    label: 'ART',
    desc: 'Train the SenseNova image generation branch with cached ODE trajectories for image editing.',
    descZh: '复用缓存的 ODE 轨迹，训练 SenseNova 的图像编辑生成分支。',
    tags: ['Image Editing', 'ODE'],
    link: '/guide/diffusion-art',
    category: 'algorithm',
  },
  // ── Tasks ──
  {
    icon: '○',
    label: 'DAPO Math',
    labelZh: 'DAPO 数学',
    desc: 'Math reasoning on dapo-math-17k. Rule-based symbolic verification with GRPO training.',
    descZh: '基于 dapo-math-17k 的数学推理，规则符号验证配合 GRPO 训练。',
    tags: ['Text', 'Qwen3-4B'],
    link: '/guide/quick-start',
    category: 'task',
  },
  {
    icon: '○',
    label: 'Open-R1 VL',
    labelZh: 'Open-R1 视觉语言',
    desc: 'Vision-language reasoning on multimodal-open-r1-8k. Image + text understanding with symbolic math verification.',
    descZh: '基于 multimodal-open-r1-8k 的视觉语言推理，图像+文本理解配合符号数学验证。',
    tags: ['Vision', 'Qwen3-VL-4B'],
    link: '/guide/quick-start',
    category: 'task',
  },
  {
    icon: '○',
    label: 'AVQA Omni',
    labelZh: 'AVQA 全模态',
    desc: 'Omni-modal QA on AVQA-R1-6K. Joint image + audio understanding with Qwen3-Omni.',
    descZh: '基于 AVQA-R1-6K 的全模态问答，Qwen3-Omni 联合理解图像+音频。',
    tags: ['Omni', 'Qwen3-Omni'],
    link: '/guide/quick-start',
    category: 'task',
  },
  {
    icon: '○',
    label: 'DeepEyes',
    labelZh: 'DeepEyes',
    desc: 'Agentic multi-turn VL task with tool use. The model interacts with visual tools (zoom, rotate) to solve tasks.',
    descZh: 'Agentic 多轮视觉语言任务，模型通过视觉工具（缩放、旋转）交互式解决任务。',
    tags: ['Agentic', 'Multi-Turn', 'Tool Use'],
    link: '/examples/deepeyes',
    category: 'task',
  },
  {
    icon: '○',
    label: 'R2E-Gym',
    labelZh: 'R2E-Gym',
    desc: 'Train a coding agent to edit repositories and evaluate its patches with executable tests.',
    descZh: '训练代码智能体修改仓库，在独立环境中运行测试并为补丁打分。',
    tags: ['Code', 'NeMo Gym'],
    link: 'https://github.com/redai-studio/Relax/tree/main/examples/nemo_gym_agentic/recipes/r2e-gym',
    category: 'task',
  },
  {
    icon: '○',
    label: 'NextQA',
    labelZh: 'NextQA',
    desc: 'Video question answering benchmark for temporal and causal reasoning with Qwen3-Omni.',
    descZh: '视频问答基准，基于 Qwen3-Omni 进行时序与因果推理。',
    tags: ['Video', 'Qwen3-Omni'],
    link: '/guide/quick-start',
    category: 'task',
  },
  // ── Features ──
  {
    icon: '▣',
    label: 'Fully Async Training',
    labelZh: '全异步训练',
    desc: 'Decouple training, inference, and forward computation on independent GPU clusters. Eliminate GPU idle time with TransferQueue streaming.',
    descZh: '将训练、推理、前向计算解耦到独立 GPU 集群，通过 TransferQueue 流式传输消除 GPU 空闲。',
    tags: ['TransferQueue', 'StreamingDataLoader'],
    link: '/guide/fully-async-training',
    category: 'feature',
  },
  {
    icon: '▣',
    label: 'Lossless R3',
    labelZh: '无损 R3',
    desc: 'Routing Replay for lossless MoE training. Async D-to-H copy and NCCL broadcast for zero-overhead expert routing.',
    descZh: 'Routing Replay 实现 MoE 无损训练，异步 D-to-H 拷贝与 NCCL 广播实现零开销专家路由。',
    tags: ['MoE', 'Routing Replay'],
    link: '/guide/configuration',
    category: 'feature',
  },
  {
    icon: '▣',
    label: 'Omni-Modal',
    labelZh: '全模态',
    desc: 'Native support for text, image, video, and audio RL training in a unified framework. Few systems in the industry can match this.',
    descZh: '在统一框架内原生支持文本、图像、视频与音频 RL 训练，业界少有的全模态能力。',
    tags: ['Text', 'Vision', 'Audio'],
    link: '/guide/introduction',
    category: 'feature',
  },
  {
    icon: '▣',
    label: 'DCS Weight Sync',
    labelZh: 'DCS 权重同步',
    desc: 'Distributed Checkpoint Service with NCCL broadcast. Control/data plane separation for pipelined weight updates overlapping training.',
    descZh: '基于 NCCL 广播的分布式 Checkpoint 服务，控制/数据平面分离，权重更新与训练重叠。',
    tags: ['NCCL', 'Checkpoint'],
    link: '/guide/distributed-checkpoint',
    category: 'feature',
  },
  {
    icon: '▣',
    label: 'Elastic Scaling',
    labelZh: '弹性扩缩容',
    desc: 'Dynamically scale Rollout engines via HTTP REST API during training. Same-cluster and cross-cluster federation modes.',
    descZh: '训练中通过 HTTP REST API 动态扩缩 Rollout 引擎，支持同集群与跨集群联邦模式。',
    tags: ['REST API', 'Non-Blocking'],
    link: '/guide/elastic-rollout',
    category: 'feature',
  },
  {
    icon: '▣',
    label: 'Health Monitor',
    labelZh: '健康监控',
    desc: 'Two-tier auto-recovery with heartbeat monitoring. In-place restart for transient failures, global restart for persistent ones.',
    descZh: '基于心跳的两级自动恢复机制，瞬态故障就地重启，持久故障全局重启。',
    tags: ['Heartbeat', 'Auto-Recovery'],
    link: '/guide/health-check-manager',
    category: 'feature',
  },
]

type Category = ShowcaseItem['category']

const categories: { key: Category; label: string; labelZh: string }[] = [
  { key: 'feature', label: 'Features', labelZh: '特性' },
  { key: 'task', label: 'Tasks', labelZh: '任务' },
  { key: 'model', label: 'Models', labelZh: '模型' },
  { key: 'algorithm', label: 'Algorithms', labelZh: '算法' },
]

const activeCategory = ref<Category>('feature')

const filteredItems = computed(() =>
  items.filter((item) => item.category === activeCategory.value)
)

function getCategoryLabel(cat: { label: string; labelZh: string }): string {
  return isZh.value ? cat.labelZh : cat.label
}

function getItemLink(item: ShowcaseItem): string {
  if (item.link.startsWith('https://')) return item.link
  const [path, anchor] = item.link.split('#')
  const section = path === '/guide/introduction' && item.category === 'model'
    ? (isZh.value ? '模型配置与示例' : 'model-configurations-and-examples')
    : anchor
  return withBase(langPrefix.value + path + '.html') + (section ? '#' + section : '')
}

const sectionTitle = computed(() =>
  isZh.value ? '生态全景' : 'Ecosystem at a Glance'
)

const categoryColors: Record<Category, string> = {
  feature: 'var(--home-accent)',
  task: 'var(--home-purple)',
  model: 'var(--home-green)',
  algorithm: 'var(--home-pink)',
}
</script>

<template>
  <section v-if="isHome" class="ecosystem-section">
    <h2 class="ecosystem-title">{{ sectionTitle }}</h2>

    <!-- Category tabs -->
    <div class="ecosystem-tabs">
      <button
        v-for="cat in categories"
        :key="cat.key"
        class="ecosystem-tab"
        :class="{ 'ecosystem-tab--active': activeCategory === cat.key }"
        :style="
          activeCategory === cat.key
            ? { '--tab-color': categoryColors[cat.key] }
            : {}
        "
        @click="activeCategory = cat.key"
      >
        {{ getCategoryLabel(cat) }}
      </button>
    </div>

    <!-- Cards grid -->
    <div class="ecosystem-grid">
      <component
        :is="item.link ? 'a' : 'div'"
        v-for="item in filteredItems"
        :key="item.label"
        :href="item.link ? getItemLink(item) : undefined"
        class="ecosystem-card"
        :class="{ 'ecosystem-card--wip': !item.link }"
        :style="{ '--card-color': categoryColors[item.category] }"
      >
        <div class="card-header">
          <span class="card-icon">{{ item.icon }}</span>
          <h3 class="card-label">{{ isZh && item.labelZh ? item.labelZh : item.label }}</h3>
          <span v-if="!item.link" class="card-badge">Coming Soon</span>
        </div>
        <p class="card-desc">{{ isZh ? item.descZh : item.desc }}</p>
        <div class="card-tags">
          <span v-for="tag in item.tags" :key="tag" class="card-tag">
            {{ tag }}
          </span>
        </div>
        <span v-if="item.link" class="card-arrow">→</span>
      </component>
    </div>

    <!-- Scrolling marquee below -->
    <div class="marquee-track">
      <div class="marquee-content">
        <template v-for="copy in 2" :key="copy">
          <span
            v-for="(item, i) in items"
            :key="copy + '-' + i"
            class="marquee-chip"
            :style="{ '--chip-color': categoryColors[item.category] }"
            :aria-hidden="copy === 2 ? 'true' : undefined"
          >
            {{ item.icon }} {{ isZh && item.labelZh ? item.labelZh : item.label }}
          </span>
        </template>
      </div>
    </div>
  </section>
</template>

<style scoped>
.ecosystem-section {
  position: relative;
  z-index: 1;
  max-width: 1400px;
  margin: 0 auto;
  padding: 80px 24px 96px;
}

.ecosystem-title {
  font-family: "Space Grotesk", sans-serif;
  font-size: 2rem;
  font-weight: 700;
  color: var(--home-text);
  text-align: center;
  margin-bottom: 48px;
  letter-spacing: -0.02em;
}

@media (min-width: 640px) {
  .ecosystem-title {
    font-size: 2.4rem;
  }
}

/* ── Tabs ── */
.ecosystem-tabs {
  display: flex;
  justify-content: center;
  gap: 8px;
  margin-bottom: 36px;
  flex-wrap: wrap;
}

.ecosystem-tab {
  padding: 10px 28px;
  border-radius: 8px;
  font-family: "Space Grotesk", sans-serif;
  font-size: 0.95rem;
  font-weight: 600;
  color: var(--home-muted);
  background: rgba(var(--home-ink), 0.05);
  border: 1px solid rgba(72, 71, 75, 0.2);
  cursor: pointer;
  transition: all 0.25s ease;
}

.ecosystem-tab:hover {
  color: var(--home-text);
  background: rgba(var(--home-ink), 0.08);
}

.ecosystem-tab--active {
  color: var(--home-text);
  background: var(--home-surface);
  border-color: var(--tab-color);
  box-shadow: 0 0 16px color-mix(in srgb, var(--tab-color) 20%, transparent);
}

/* ── Cards Grid ── */
.ecosystem-grid {
  display: grid;
  grid-template-columns: 1fr;
  gap: 16px;
  margin-bottom: 48px;
}

@media (min-width: 640px) {
  .ecosystem-grid {
    grid-template-columns: repeat(2, 1fr);
  }
}

@media (min-width: 960px) {
  .ecosystem-grid {
    grid-template-columns: repeat(3, 1fr);
  }
}

.ecosystem-card {
  position: relative;
  display: flex;
  flex-direction: column;
  padding: 24px;
  border-radius: 12px;
  background: var(--home-surface);
  border: 1px solid rgba(72, 71, 75, 0.15);
  text-decoration: none;
  transition: all 0.25s ease;
  overflow: hidden;
}

.ecosystem-card::before {
  content: "";
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  height: 2px;
  background: var(--card-color);
  opacity: 0;
  transition: opacity 0.25s ease;
}

.ecosystem-card:hover {
  border-color: color-mix(in srgb, var(--card-color) 40%, transparent);
  transform: translateY(-3px);
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.14);
}

.ecosystem-card:hover::before {
  opacity: 1;
}

.card-header {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-bottom: 12px;
}

.card-icon {
  font-size: 1.1rem;
  color: var(--card-color);
  line-height: 1;
}

.card-label {
  overflow-wrap: anywhere;
  font-family: "Space Grotesk", sans-serif;
  font-size: 1.1rem;
  font-weight: 700;
  color: var(--home-text);
  margin: 0;
}

.card-desc {
  font-family: "Manrope", sans-serif;
  font-size: 0.85rem;
  color: var(--home-muted);
  line-height: 1.6;
  margin: 0 0 16px;
  flex: 1;
}

.card-tags {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.card-tag {
  padding: 3px 10px;
  border-radius: 12px;
  font-family: "Space Grotesk", sans-serif;
  font-size: 0.7rem;
  font-weight: 600;
  letter-spacing: 0.03em;
  color: color-mix(in srgb, var(--card-color) 80%, var(--home-text));
  background: color-mix(in srgb, var(--card-color) 10%, transparent);
  border: 1px solid color-mix(in srgb, var(--card-color) 20%, transparent);
}

.card-arrow {
  position: absolute;
  top: 24px;
  right: 24px;
  font-size: 1rem;
  color: #48474b;
  transition: all 0.25s ease;
}

.ecosystem-card:hover .card-arrow {
  color: var(--card-color);
  transform: translateX(3px);
}

/* ── WIP Card ── */
.ecosystem-card--wip {
  opacity: 0.55;
  cursor: default;
}

.ecosystem-card--wip:hover {
  transform: none;
  box-shadow: none;
  border-color: rgba(72, 71, 75, 0.15);
}

.ecosystem-card--wip:hover::before {
  opacity: 0;
}

.card-badge {
  margin-left: auto;
  padding: 2px 10px;
  border-radius: 10px;
  font-family: "Space Grotesk", sans-serif;
  font-size: 0.65rem;
  font-weight: 700;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: var(--home-gold);
  background: rgba(232, 200, 56, 0.12);
  border: 1px solid rgba(232, 200, 56, 0.25);
}

/* ── Marquee ── */
.marquee-track {
  overflow: hidden;
  -webkit-mask-image: linear-gradient(
    to right,
    transparent 0%,
    black 6%,
    black 94%,
    transparent 100%
  );
  mask-image: linear-gradient(
    to right,
    transparent 0%,
    black 6%,
    black 94%,
    transparent 100%
  );
}

.marquee-content {
  display: flex;
  gap: 10px;
  width: max-content;
  animation: marquee-scroll 100s linear infinite;
}

.marquee-content:hover {
  animation-play-state: paused;
}

@keyframes marquee-scroll {
  0% {
    transform: translateX(0);
  }
  100% {
    transform: translateX(-50%);
  }
}

.marquee-chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 6px 16px;
  border-radius: 16px;
  font-family: "Space Grotesk", sans-serif;
  font-size: 0.75rem;
  font-weight: 600;
  white-space: nowrap;
  color: color-mix(in srgb, var(--chip-color) 70%, var(--home-text));
  background: color-mix(in srgb, var(--chip-color) 6%, transparent);
  border: 1px solid color-mix(in srgb, var(--chip-color) 15%, transparent);
}
</style>
