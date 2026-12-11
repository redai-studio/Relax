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
| Late platform install | `tool.relax.images.<platform>.late` | The corresponding Dockerfile installs the group after its prerequisite layers |
| CUDA 13 or ROCm image resolution | `tool.relax.images.<platform>` | The image combines the framework and example requirements with the platform's replacements and additions |

## Change a requirement

- Put a dependency used by both the framework and an example in the default list when the framework needs it for normal use. For an example dependency, add a comment next to the specifier naming the example directory and the operation that imports it.
- Check the recipe's README and entry point before adding an example dependency. For a separate service or sandbox, change its own environment. For example, DeepEyes V2 provisions Jupyter through `prepare_app_env.sh`; the agent and the training worker run in different environments.
- Keep user-installable features in `project.optional-dependencies` and developer tools in dependency groups. A group can be installed from the checkout without resolving the project's runtime requirements.
- Check the existing image constraints before changing a version. A CUDA 13 or ROCm `requirements` entry replaces requirements of the same distribution name in the common install. ROCm's `provided` list leaves those packages to the base image. Preserve the CUDA 12 late install order and its generated ABI constraints.
- For a patched/native wheel, use the [image build skill](../relax-dockerfile/SKILL.md) and check its source revision, installation order, cache inputs and runtime probe.

## Verify at the consuming entry point

- Render the image inputs with `python docker/scripts/image_requirements.py pyproject.toml` (Python 3.11+ with `packaging`). Add `--platform cu13` or `--platform rocm` to inspect the corresponding input. Use `--platform cu12 --late` or `--platform ascend --late` for the second install. Exercise the affected Docker target or the relevant package import in a matching image to verify resolution and ABI compatibility.
- For example changes, run the named recipe's smallest real import or data preparation step. For test tooling, exercise `python -m pip install --group test` and the affected pytest suite.
- For packaging changes, build an sdist and a wheel from that sdist, install the wheel and an editable checkout in separate environments, and check the distribution version, extras and affected package data. Repeat from a release tag when changing the VCS version configuration.
