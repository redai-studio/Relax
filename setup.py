# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from setuptools import find_packages, setup

import versioneer


try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


def get_requires():
    def read_requires(requirements_file):
        with open(requirements_file, "r", encoding="utf-8") as f:
            file_content = f.read()
            lines = [
                line.strip() for line in file_content.strip().split("\n") if not line.startswith("#") and line != ""
            ]
            return lines

    return read_requires("requirements.txt")


def get_extras_require() -> dict[str, list[str]]:
    with open("pyproject.toml", "rb") as pyproject:
        groups = tomllib.load(pyproject)["dependency-groups"]

    def expand(name: str) -> list[str]:
        requirements = []
        for entry in groups[name]:
            if isinstance(entry, str):
                requirements.append(entry)
            else:
                requirements.extend(expand(entry["include-group"]))
        return requirements

    return {name: expand(name) for name in groups}


def main():
    setup(
        name="relax",
        version=versioneer.get_version(),
        author="Relax Contributors",
        author_email="Xiaohongshu-AI Platform",
        description="Relax: Reinforcement Engine Leveraging Agentic X-modality",
        long_description=open("README.md", "r", encoding="utf-8").read(),
        long_description_content_type="text/markdown",
        keywords=["RL", "Agentic", "Multi-modality", "pytorch", "deep learning", "megatron", "vllm", "sglang"],
        license="Apache-2.0",
        url="https://github.com/redai-studio/Relax",
        package_dir={"": "."},
        package_data={"": ["*.yaml"], "relax.models.qwen3_8.ops.qsa_cute": ["ordinal_rank.cu"]},
        packages=find_packages(),
        python_requires=">=3.10.0",
        install_requires=get_requires(),
        extras_require=get_extras_require(),
        classifiers=[
            "Development Status :: 4 - Beta",
            "Intended Audience :: Developers",
            "Operating System :: OS Independent",
            "Programming Language :: Python :: 3",
            "Programming Language :: Python :: 3.10",
            "Programming Language :: Python :: 3.11",
            "Programming Language :: Python :: 3.12",
            "Topic :: Scientific/Engineering :: Artificial Intelligence",
        ],
        cmdclass=dict(
            versioneer.get_cmdclass(),
        ),
    )


if __name__ == "__main__":
    main()
