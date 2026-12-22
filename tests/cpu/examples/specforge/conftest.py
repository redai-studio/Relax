# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import string
from pathlib import Path

import pytest
import yaml
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast


ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture
def tokenizer():
    vocab = {char: index for index, char in enumerate(["[UNK]", *string.printable])}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    backend.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        eos_token="<|im_end|>",
        additional_special_tokens=["<|im_start|>"],
        chat_template=(
            "{% for m in messages %}{{ '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}{% endfor %}"
            "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
        ),
    )


@pytest.fixture
def offline_recipe(tmp_path):
    def load(name):
        workflow = yaml.safe_load((ROOT / f"examples/specforge/configs/recipes/{name}-offline.yaml").read_text())[
            "specforge_workflow"
        ]
        workflow["draft"]["config_path"] = str(ROOT / workflow["draft"]["config_path"])
        workflow["draft"]["init"] = "random"
        workflow["run"].update(output_dir=str(tmp_path / "run"), stages=["train"])
        workflow["topology"] = {"nnodes": 1, "nproc_per_node": 2}
        workflow["target"]["model_path"] = str(tmp_path / "target")
        workflow["data"]["hidden_states_path"] = str(tmp_path / "features")
        return workflow

    return load
