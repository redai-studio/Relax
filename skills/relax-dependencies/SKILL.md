---
name: relax-dependencies
description: Manage Relax package, example, test and platform-specific image dependencies. Use when adding or updating a Python requirement, changing an image pin, or migrating package metadata.
---

# Relax dependency management

Start at the import or executable that needs the package. Check the training process, data preparation scripts and service process separately. The distribution name on PyPI can differ from the import name. Record the actual consumer when introducing a requirement.

| Consumer | Declaration in `pyproject.toml` | How it is installed |
| --- | --- | --- |
| Framework runtime | `project.dependencies` | `python -m pip install -e .` |
| Shared example environment | `project.optional-dependencies.examples` | `python -m pip install -e '.[examples]'` and the runtime images |
| Local tests and unit CI | `dependency-groups.test` | `python -m pip install --group test` (pip 25.1+) |
| CUDA 12, CUDA 13, ROCm or Ascend image | `cu12`, `cu13`, `rocm` or `ascend` under `[dependency-groups]` | The image runs pip with `--group /path/to/pyproject.toml:<group>` (pip 25.1+) |

## Change a requirement

- Put a dependency used by both the framework and an example in the default list when the framework needs it for normal use. For an example dependency, add a comment next to the specifier naming the example directory and the operation that imports it.
- Check the recipe's README and entry point before adding an example dependency. For a separate service or sandbox, change its own environment. For example, DeepEyes V2 provisions Jupyter through `prepare_app_env.sh`; the agent and the training worker run in different environments.
- Keep user-installable features in `project.optional-dependencies` and developer tools in dependency groups. A group can be installed from the checkout without resolving the project's runtime requirements.
- After editing defaults or examples, run `pre-commit run export-requirements --all-files` and stage the updated root `requirements.txt`. Hatch exports both lists for image builds and existing `pip install -r requirements.txt` users.
- Check the affected Dockerfile alongside its platform group. CUDA 13 drops conflicting default pins before resolving the group. ROCm uses the base image's NumPy, PyArrow, Hugging Face Hub and PyAV. CUDA 12 and Ascend install their groups after the shared requirements. Preserve the existing constraints on native packages when changing an image.
- For a patched/native wheel, use the [image build skill](../relax-dockerfile/SKILL.md) and check its source revision, installation order, cache inputs and runtime probe.

## Verify at the consuming entry point

- In the matching base image, exercise the affected Docker target with its actual constraints. For a quick check of a platform group alone, use e.g. `python -m pip install --dry-run --group cu13` from the checkout. An import or a training smoke test in the built image checks native ABI compatibility.
- For example changes, run the named recipe's smallest real import or data preparation step. For test tooling, exercise `python -m pip install --group test` and the affected pytest suite.
- For packaging changes, build an sdist and a wheel from that sdist, install the wheel and an editable checkout in separate environments, and check the distribution version, extras and affected package data. Repeat from a release tag when changing the VCS version configuration.
