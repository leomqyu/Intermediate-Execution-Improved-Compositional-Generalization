"""Model / tokenizer / LoRA loading helpers."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

DEFAULT_LORA = {
    "r": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.0,
    "bias": "none",
    "task_type": "CAUSAL_LM",
    "target_modules": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_tokenizer(model_name: str = MODEL_NAME) -> AutoTokenizer:
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def load_base_model(model_name: str = MODEL_NAME, dtype=torch.bfloat16):
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        attn_implementation="sdpa",
    )
    model.config.pad_token_id = model.config.eos_token_id
    return model


def attach_lora(model, lora_cfg: dict | None = None):
    cfg = dict(DEFAULT_LORA)
    if lora_cfg:
        cfg.update(lora_cfg)
    lconf = LoraConfig(**cfg)
    model = get_peft_model(model, lconf)
    return model


def load_trained_adapter(adapter_dir: Path, model_name: str = MODEL_NAME):
    tok = load_tokenizer(model_name)
    base = load_base_model(model_name)
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    model.eval()
    return model, tok


def count_trainable(model) -> Tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
