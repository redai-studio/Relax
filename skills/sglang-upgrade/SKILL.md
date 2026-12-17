---
name: sglang-upgrade
description: Upgrade SGLang in Relax training images. Use when changing the SGLang base image, rebasing the SGLang patch, or porting Relax customizations. Start with upstream release notes and breaking changes, then check affected Relax entrypoints and validate the patch against the target source.
---

# 升级 Relax 的 SGLang 版本

## 0. 先读官方 Release Notes，优先检查 Breaking changes

先读本次升级跨过的每个版本（含目标版本）的 [SGLang 官方 Release Notes](https://github.com/sgl-project/sglang/releases)。优先读 **Breaking changes** 和关联的迁移指南，再看默认行为、依赖和硬件支持的变化。列出受影响的 Relax 入口和验证方法后，再迁移补丁和更新镜像。

建议从这一步开始维护 `docs/draft/sglang-<ver>-upgrade-plan.md` 决策日志。先列出待核对的变更，迁移过程中逐项补充取舍依据和验证结果，供下次升级复用（见第 5 节）。

1. 用上游发布标签读取正文，例如用 `gh release view v1.0.0 --repo sgl-project/sglang --json body --jq .body` 查看 1.0.0 的说明。镜像的 CUDA 后缀不属于发布标签。如果发布说明只列了示例或某版没有说明，查目标源码中的参数解析、环境变量注册和启动校验，补全移除和改名清单。
2. 按变更逐项查找 Relax 的实际调用点。检查 Rollout、GenRM 和 OPD Teacher 各自注入的环境变量，追踪训练脚本、示例和配置中带前缀的 CLI 参数及取值，并核对 Python API、HTTP 接口和鉴权。
3. 在目标版本上验证受影响的入口。把各角色生成的环境变量交给上游启动校验，把脚本展开后的参数交给实际解析器。例如 [v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0) 会拒绝已有 `SGLANG_` 对应项的旧 `SGL_` 变量，即使值是 `false` 或同时设置了新名。

## 1. 确认基础镜像和源码版本

先检查目标 Dockerfile 的 `ARG BASE_IMAGE`，再检查实际构建命令有没有覆盖默认值。当前 CUDA 训练镜像的默认来源如下，`<tag>` 表示带 `v` 的上游发布标签，例如 `v1.0.0`。

| 构建入口 | Dockerfile 中的默认值 | Makefile 覆盖参数 |
| --- | --- | --- |
| [CUDA 13](../../docker/Dockerfile.cu13) | `ARG BASE_IMAGE=lmsysorg/sglang:<tag>@sha256:<digest>` | `CU13_BASE_IMAGE` |
| [CUDA 12.9](../../docker/Dockerfile) | `ARG BASE_IMAGE=ghcr.io/redai-studio/relaxrl:sglang-<tag>-cu129` | `BASE_IMAGE` |

升级 CUDA 13 时一起核对标签、镜像摘要和 `SGLANG_COMMIT`。如需自建 CUDA 12.9 基础镜像，可参考 [CUDA 12.9 构建说明](../../docker/CUDA-129.md)。

两个入口都要核对镜像内的 SGLang 源码提交、`RELAX_SGLANG_VERSION` 和实际应用的补丁。若构建中覆盖了源码，`pip show sglang` 仍可能显示原包版本。

Relax 的 `pyproject.toml` 和 `requirements.txt` 没有固定 SGLang 版本。可用下列命令确认目标镜像可用，并在 SGLang 仓库中检查依赖要求。下面的 `TARGET_IMAGE` 是完整镜像引用，`TARGET_TAG` 是上游发布标签。

```bash
docker pull "$TARGET_IMAGE"
git fetch origin tag "$TARGET_TAG"
git show "${TARGET_TAG}:python/pyproject.toml" | grep -iE 'transformers|huggingface[-_]hub'
```

## 2. 直接对照 Relax 补丁和 SGLang 上游源码

从当前 Dockerfile 引用的 `docker/patch/sglang/<tag>.patch` 出发。在 SGLang 仓库中准备一份签出到目标提交的干净工作树。用 `git diff --find-renames <old_commit> <target_commit> -- <path>` 检查对应模块的变化。逐项追踪 Relax 调用点和上游实现。

- 上游已覆盖的功能，核对调用条件、默认值和实际行为后再删除对应补丁。仅找到同名函数还不足以判断行为等价。
- Relax 仍需的功能，直接适配到目标源码。文件移动或拆分时按调用链定位新实现，尤其要检查权重热更新、显存释放与恢复、colocate 切换。
- 暂时无法确认的改动，先保留并适配，在决策日志中记录依赖它的入口和待验证场景，等实跑确认后再决定是否删除。

以往升级中的几个例子可供参考。先在目标源码中用 `git grep -n '<关键符号>' -- python/sglang` 定位，再对照 Relax 依赖的行为。

- 遇到 **NSA、TopK、EAGLE、RoPE** 等模型和算子补丁时，检查上游是否已把实现移到其他模块。例如 `rotary_embedding.py` 可能拆到了 `rotary_embedding/base.py`。
- 迁移 **BF16 DeepEP MoE** 时，在 DeepGEMM 的 MoE runner 中查找 `_run_bf16_*`，确认 Relax 使用的数据类型和通信后端确实会走到这条路径，再决定是否移除自定义 kernel。
- 验证**权重热更新**时，沿调用链检查 `post_process_weights`、`_import_static_state` 的 `inference_mode` 和分离部署下的队列释放。上游重构后，按新入口验证权重更新和资源释放。
- 对于旧补丁中 `SafeUnpickler` 的白名单、colocate 多节点设备处理等 **Relax 专用行为**，先确认 Relax 仍依赖哪些行为，再迁移必要的部分。

## 3. 生成和验证目标版本补丁

在 SGLang 目标工作树中迁移补丁，逐个检查改动文件的语法。将迁移结果加入暂存区，检查新增文件是否都已纳入。下面的 `CANDIDATE` 是工作树外的补丁绝对路径，`VERIFY_TREE` 是同一目标提交的另一份干净工作树。

```bash
# 对每个修改或新增的 Python 文件执行
python -m py_compile "$CHANGED_FILE"

# 确认暂存区只含本次迁移内容
git diff --cached --stat "$TARGET_TAG"
git diff --cached --binary "$TARGET_TAG" > "$CANDIDATE"
git -C "$VERIFY_TREE" apply --check "$CANDIDATE"
```

`git apply --check` 通过后，再按 Dockerfile 的实际顺序和生效范围验证补丁。例如 CUDA 12.9 设置 `ENABLE_SGLANG_PATCH=0` 时仍会应用包元数据和 FlashMLA 接口的改动。

可在 Relax 仓库根目录运行 `bash skills/sglang-upgrade/scripts/classify_patch.sh <old.patch> <candidate.patch>`，复查新旧补丁中改动不同或仅在旧补丁里出现的文件。脚本忽略行号偏移，是否遗漏功能仍需结合上游源码判断。

按 [Relax 镜像构建规范](../relax-dockerfile/SKILL.md) 保留历史补丁，将验证后的补丁写入 `docker/patch/sglang/<target_tag>.patch`，更新相应 Dockerfile 的引用和 `docker/patch/latest/sglang.patch` 软链接。直接写入旧软链接会覆盖历史版本。

## 4. 核对 Dockerfile 和依赖

- 检查历史上通过 `git clone` 和 `rsync` 引入的**源码覆盖**，例如为旧镜像补齐 Transformers 5.x 支持。如果新镜像已原生支持，就删除对应的覆盖步骤。
- CUDA 或 PyTorch 版本变化时，复核 **CUDA 扩展**的兼容性。检查 TileLang wheel 来源和 cuDNN 版本，确认 FlashAttention、Apex 和 Transformer Engine 是否需要重编。检查 `torch_memory_saver` 的源码提交和 `TMS_CUDA_MAJOR`，用 `python -c 'import torch; print(torch.version.cuda)'` 确认构建环境实际使用的 CUDA 版本。
- 核对 **Python 依赖**时，对照上游 `python/pyproject.toml`、Relax 的版本约束和镜像中最终安装的版本，确认 Transformers、`sglang-router` 和 `huggingface_hub` 兼容。检查后续 `pip install -r requirements.txt` 是否会覆盖镜像中已验证的版本。遇到安装冲突先定位实际触发的依赖，避免预先加上 `--ignore-installed`。

## 5. 记录决策和验证清单

在 `docs/draft/sglang-<ver>-upgrade-plan.md` 中记录起止版本、源代码提交、基础镜像和官方发布说明链接。按功能记录每项相关的 **Breaking changes** 和补丁取舍。

- 对**保留或适配的补丁**，列出 Relax 的调用入口、依赖的行为、目标源码中的实现位置和适配方式。
- 对**移除的补丁**，写明上游在哪个提交或函数中覆盖了原有行为，或列出确认 Relax 已不再使用它的依据。仅从源码确认上游已实现时，标明“上游已覆盖，待实跑验证”。
- 对**待验证的场景**，按影响范围排优先级，列出要跑的模型、配置和预期结果。优先验证 BF16 MoE 是否走上游路径、权重同步后能否继续推理、colocate 释放和恢复显存、依赖私有补丁的模型以及新版 Transformers 的兼容性。

分别记录补丁应用和语法检查、第 0 节的启动参数校验、镜像构建、GPU 实跑的命令与结果。没跑的项目写明原因，下一轮验证时回填。

## 常见坑

- **补丁行号漂移**会让相同的改动看起来不同。忽略 `@@` 中的行号，用 `classify_patch.sh` 比较实际增删行，再回到目标源码检查上下文。
- 同一功能可能同时支持环境变量和 CLI 参数。**确认开关是否实际启用**时，先查 Relax 的入口脚本、Ray 运行时环境和最终参数。例如排查 NSA indexer 的 RoPE 行为时，用 `git grep -n INDEXER_ROPE_NEOX_STYLE -- scripts/entrypoint/ examples/` 确认各入口实际传入的值。
- 旧补丁中存在 `update_weight_delta_*` 等参数，并不能说明 Relax 已经启用它们。反过来，默认关闭的功能可能由特定模型或示例启用。**删除前核对真实调用点**，用 `git grep -n '<关键符号>' -- relax/ scripts/ examples/ configs/` 交叉检查，留意参数前缀、别名和动态转发。查不到直接引用时，先核对间接调用，再决定去留。
- 其他镜像带的私有补丁可能依赖其专用路由器或构建选项。核对 Relax 实际使用的基础镜像和启动方式，避免引入无关改动。
- 只在用户要求时提交改动。新增依赖前按仓库的 `AGENTS.md` 征求确认。
