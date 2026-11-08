#!/usr/bin/env python
"""Microbenchmark: measure LoRA training step time on the allocated GPU."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model_utils import attach_lora, load_base_model, load_tokenizer  # noqa: E402


def main():
    print("host", os.uname().nodename)
    print("SLURM_JOB_ID", os.environ.get("SLURM_JOB_ID"))
    print("SLURM_JOB_GPUS", os.environ.get("SLURM_JOB_GPUS"))
    print("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"))
    if torch.cuda.is_available():
        print("gpu", torch.cuda.get_device_name(0))
        p = torch.cuda.get_device_properties(0)
        print("gpu_mem_gb", p.total_memory / 1e9, "cc", p.major, p.minor)
    tok = load_tokenizer()
    model = attach_lora(load_base_model())
    model.train()
    model.cuda()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    bsz, seq = 8, 64
    ids = torch.randint(0, 1000, (bsz, seq), device="cuda")
    labels = ids.clone()
    times = []
    for i in range(15):
        torch.cuda.synchronize()
        t0 = time.time()
        out = model(input_ids=ids, labels=labels)
        out.loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt = time.time() - t0
        if i >= 3:
            times.append(dt)
        print(f"step {i}: {dt*1000:.1f} ms loss={out.loss.item():.3f}")
    print(json.dumps({"mean_ms": 1000 * sum(times) / len(times), "min_ms": 1000 * min(times)}))


if __name__ == "__main__":
    main()
