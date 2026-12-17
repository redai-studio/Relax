---
name: sglang-upgrade
description: Upgrade SGLang in Relax training images. Use when changing the SGLang base image, rebasing the SGLang patch, or porting Relax customizations. Start with upstream release notes and breaking changes, then check affected Relax entrypoints and validate the patch against the target source.
---

# 升级 Relax 的 SGLang 版本

## 0. 先读官方 Release Notes，优先检查 Breaking changes

先读本次升级跨过的每个版本（含目标版本）的 [SGLang 官方 Release Notes](https://github.com/sgl-project/sglang/releases)。优先读 **Breaking changes** 和关联的迁移指南，再看默认行为、依赖和硬件支持的变化。列出受影响的 Relax 入口和验证方法后，再迁移补丁和更新镜像。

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

## 2. 直接对照 Relax 补丁和 SGLang 上游源码

从当前 Dockerfile 引用的 `docker/patch/sglang/<tag>.patch` 出发。在 SGLang 仓库中取到当前和目标提交，用 `git diff --find-renames <old_commit> <target_commit> -- <path>` 检查对应模块的变化。逐项追踪 Relax 调用点和上游实现。

- 上游已覆盖的功能，核对调用条件、默认值和实际行为后再删除对应补丁。仅找到同名函数还不足以判断行为等价。
- Relax 仍需的功能，直接适配到目标源码。文件移动或拆分时按调用链定位新实现，尤其要检查权重热更新、显存释放与恢复、colocate 切换。
- 暂时无法确认的改动，记录依赖它的入口和需要实跑的场景，避免仅因补丁冲突就丢弃功能。

## 3. 生成和验证目标版本补丁

在干净的 SGLang 目标提交上迁移需要保留的改动。检查 `git diff --cached --stat`，确认新增文件已纳入且暂存区只有本次迁移内容。用 `git diff --cached --binary <target_commit>` 导出候选补丁，在另一份干净的目标源码上运行 `git apply --check <candidate.patch>`，再按 Dockerfile 实际应用顺序验证各构建路径并检查修改过的 Python 文件语法。

可在 Relax 仓库根目录运行 `bash skills/sglang-upgrade/scripts/classify_patch.sh <old.patch> <candidate.patch>`，复查新旧补丁中改动不同或仅在旧补丁里出现的文件。脚本忽略行号偏移，是否遗漏功能仍需结合上游源码判断。

按 [Relax 镜像构建规范](../relax-dockerfile/SKILL.md) 保留历史补丁，将验证后的补丁写入 `docker/patch/sglang/<target_tag>.patch`，更新相应 Dockerfile 的引用和 `docker/patch/latest/sglang.patch` 软链接。直接写入旧软链接会覆盖历史版本。

## 4. 验证升级结果

对照目标版本的 `python/pyproject.toml`、镜像内实际依赖和 Relax 的版本约束，核对 Transformers、路由器及 CUDA 扩展兼容性。按第 0 节的清单验证各入口，再按改动范围验证镜像构建、权重同步、colocate 切换及相关模型训练。

在升级记录中附上官方发布说明，逐项列出相关 **Breaking changes**、受影响的入口、保留或移除补丁的依据和验证结果。分别标明参数校验、构建及 GPU 实跑中尚未验证的项目。
