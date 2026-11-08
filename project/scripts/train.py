#!/usr/bin/env python
"""LoRA supervised fine-tuning for one method/seed configuration."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import Trainer, TrainingArguments

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import read_jsonl  # noqa: E402
from src.model_utils import (  # noqa: E402
    MODEL_NAME,
    attach_lora,
    count_trainable,
    load_base_model,
    load_tokenizer,
    set_seed,
)
from src.prompts import build_training_ids, target_text  # noqa: E402


class SFTDataset(Dataset):
    def __init__(self, items, tokenizer, method: str, max_length: int = 256):
        self.examples = [
            build_training_ids(tokenizer, it, method, max_length=max_length)
            for it in items
        ]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        ex = self.examples[i]
        return {
            "input_ids": ex["input_ids"],
            "labels": ex["labels"],
            "attention_mask": ex["attention_mask"],
        }


class PadCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, labels, attn = [], [], []
        for f in features:
            n = len(f["input_ids"])
            pad = max_len - n
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad)
            labels.append(f["labels"] + [-100] * pad)
            attn.append(f["attention_mask"] + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--method", required=True, choices=["direct", "steps", "copy"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--dataset-version", default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny run for pipeline checks")
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text())
    if args.output_dir is not None:
        out_dir = args.output_dir
    else:
        out_dir = ROOT / "checkpoints" / f"{args.method}_seed{args.seed}"
    if args.smoke:
        out_dir = out_dir.parent / f"smoke_{out_dir.name}"
    out_dir.mkdir(parents=True, exist_ok=True)

    done_marker = out_dir / "DONE.json"
    if done_marker.exists() and not args.smoke:
        print(f"[skip] {done_marker} exists")
        return

    set_seed(args.seed)
    tokenizer = load_tokenizer(cfg.get("model_name", MODEL_NAME))
    model = load_base_model(cfg.get("model_name", MODEL_NAME))
    model = attach_lora(model, cfg.get("lora"))
    trainable, total = count_trainable(model)
    print(f"trainable params: {trainable:,} / {total:,} ({100*trainable/total:.3f}%)")

    train_items = read_jsonl(args.data_dir / "train.jsonl")
    val_items = read_jsonl(args.data_dir / "val.jsonl")
    if args.smoke:
        train_items = train_items[:64]
        val_items = val_items[:32]

    train_ds = SFTDataset(train_items, tokenizer, args.method, cfg["max_length"])
    val_ds = SFTDataset(val_items, tokenizer, args.method, cfg["max_length"])
    target_lens = [len(target_text(it, args.method)) for it in train_items]
    target_tokens = [
        len(tokenizer(target_text(it, args.method) + tokenizer.eos_token, add_special_tokens=False)["input_ids"])
        for it in train_items
    ]

    n_epochs = 1 if args.smoke else cfg["epochs"]
    train_args = TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=cfg["eval_batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"],
        num_train_epochs=n_epochs,
        learning_rate=cfg["learning_rate"],
        lr_scheduler_type=cfg.get("lr_scheduler", "cosine"),
        warmup_ratio=cfg.get("warmup_ratio", 0.03),
        weight_decay=cfg.get("weight_decay", 0.0),
        bf16=torch.cuda.is_bf16_supported(),
        fp16=False,
        logging_steps=10,
        logging_dir=str(ROOT / "outputs" / "logs" / f"{args.method}_seed{args.seed}"),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        save_safetensors=True,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=args.seed,
        data_seed=1234,
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=cfg.get("num_workers", 2),
        gradient_checkpointing=False,
        max_grad_norm=1.0,
        ddp_find_unused_parameters=False,
    )

    collator = PadCollator(tokenizer.pad_token_id)
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )

    t0 = time.time()
    resume = None
    if not args.smoke:
        ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        if ckpts:
            resume = str(ckpts[-1])
            print(f"resuming from {resume}")
    train_result = trainer.train(resume_from_checkpoint=resume)
    runtime = time.time() - t0
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    meta = {
        "method": args.method,
        "seed": args.seed,
        "config": cfg,
        "dataset_version": args.dataset_version or cfg.get("dataset_version"),
        "data_dir": str(args.data_dir),
        "smoke": args.smoke,
        "train_examples": len(train_items),
        "val_examples": len(val_items),
        "trainable_params": trainable,
        "total_params": total,
        "mean_target_chars": sum(target_lens) / len(target_lens),
        "mean_target_tokens": sum(target_tokens) / len(target_tokens),
        "train_runtime_s": runtime,
        "train_loss": train_result.training_loss,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "global_step": train_result.global_step,
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric_eval_loss": trainer.state.best_metric,
        "log_history": trainer.state.log_history,
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2))
    (out_dir / "DONE.json").write_text(json.dumps({"done": True, "runtime_s": runtime}, indent=2))
    print(json.dumps({k: meta[k] for k in ("method", "seed", "train_runtime_s", "train_loss", "global_step")}, indent=2))


if __name__ == "__main__":
    main()
