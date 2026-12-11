---
name: relax-dependencies
description: Manage Relax package, example, test and platform-specific image dependencies. Use when adding or updating a Python requirement, changing an image pin, or migrating package metadata.
---

# Relax dependency management

Start at the import or executable that needs the package. Check the training process, data preparation scripts and service process separately. The distribution name on PyPI can differ from the import name. Record the actual consumer when introducing a requirement.

| Consumer | Declaration in `pyproject.toml` | How it is installed |
| --- | --- | --- |
| Framework runtime | `project.dependencies` | `pip install -e .` |
| Shared example environment | `project.optional-dependencies.examples` | `pip install -e '.[examples]'` and the runtime images |
| Local tests and unit CI | `dependency-groups.test` | `pip install --group test` (pip 25.1+) |
| CUDA 12, CUDA 13, ROCm or Ascend image | `cu12`, `cu13`, `rocm` or `ascend` under `[dependency-groups]` | The image runs pip with `--group /path/to/pyproject.toml:<group>` (pip 25.1+) |

## Change a requirement

- Put a dependency used by both the framework and an example in the default list when the framework needs it for normal use. For an example dependency, add a comment next to the specifier naming the example directory and the operation that imports it.
- Check the recipe's README and entry point before adding an example dependency. For a separate service or sandbox, change its own environment. For example, DeepEyes V2 provisions Jupyter through `prepare_app_env.sh`; the agent and the training worker run in different environments.
- Keep user-installable features in `project.optional-dependencies` and developer tools in dependency groups. A group can be installed from the checkout without resolving the project's runtime requirements.
- Declare the supported range in the wheel and pin the image version in its platform group. Each Dockerfile resolves the defaults, examples and one platform group together. Preserve constraints from the base image, including ROCm's NumPy, PyArrow, Hugging Face Hub and PyAV. Keep CANN-specific requirements with the corresponding Ascend build.
- Only the platform groups are mutually exclusive. Keep the [uv conflict declaration](https://docs.astral.sh/uv/reference/settings/#conflicts) in sync with them. If an image needs a newer Python, scope that requirement to the group so the default wheel remains installable on older supported interpreters.
- For a patched/native wheel, use the [image build skill](../relax-dockerfile/SKILL.md) and check its source revision, installation order, cache inputs and runtime probe.

## Verify at the consuming entry point

- Run `uv lock --dry-run` and `uv sync --dry-run --extra examples --group test` to check project resolution. On the target platform, run `pip install --dry-run '.[examples]' --group cu13` with the relevant group. A group-only install misses conflicts with the wheel. Exercise the Docker target with its base constraints and check native ABI compatibility in the built image.
- When moving a dependency to `examples`, test the affected framework path with a wheel installed without extras. The runtime images install both dependency sets. For example changes, run the named recipe's smallest real import or data preparation step. For test tooling, exercise `pip install --group test` and the affected pytest suite.
- For packaging changes, build an sdist and a wheel from that sdist, install the wheel and an editable checkout in separate environments, and check the distribution version, extras and affected package data. Repeat from a release tag when changing the VCS version configuration.
