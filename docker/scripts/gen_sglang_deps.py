#!/usr/bin/env python3
"""Print SGLang's ROCm dependency set from python/pyproject_other.toml, minus the pieces this image owns.

usage: gen_sglang_deps.py <pyproject_other.toml>

SGLang's `srt_hip_rocm101` and `fastokens` extras are expanded recursively. torch, torchvision,
torchaudio, triton, numpy and sglang-kernel are dropped because the base image provides them or
this image builds them from source. transformers and tokenizers come from rocm-runtime-requirements.txt.
"""

import re
import sys

import tomllib


doc = tomllib.load(open(sys.argv[1], "rb"))["project"]
opt = doc["optional-dependencies"]
seen, out = set(), list(doc.get("dependencies", []))


def walk(name):
    if name in seen:
        return
    seen.add(name)
    for dep in opt[name]:
        match = re.match(r"sglang\[(.+)\]", dep)
        if match:
            walk(match.group(1))
        else:
            out.append(dep)


for extra in ("srt_hip_rocm101", "fastokens"):
    walk(extra)
skip = re.compile(r"^(torch|torchvision|torchaudio|triton|sglang-kernel|sgl-kernel|transformers|numpy)\b", re.I)
for dep in dict.fromkeys(out):
    if not skip.match(dep):
        print(dep)
