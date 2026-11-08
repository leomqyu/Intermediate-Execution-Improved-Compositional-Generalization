#!/usr/bin/env python
"""Evaluate a trained adapter on compositional and primitive test splits."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import read_jsonl  # noqa: E402
from src.model_utils import load_trained_adapter  # noqa: E402
from src.ops import apply_op as apply_op_v1  # noqa: E402
from src.ops_v2 import apply_op as apply_op_v2  # noqa: E402
from src.prompts import (  # noqa: E402
    answer_set,
    parse_final,
    parse_step1,
    prompt_text,
    user_prompt,
)


def generate(model, tok, prompts, max_new_tokens: int = 48):
    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
    gen = out[:, enc["input_ids"].shape[1]:]
    texts = tok.batch_decode(gen, skip_special_tokens=True)
    n_tokens = [int((row != tok.pad_token_id).sum()) for row in gen]
    return texts, n_tokens


def run_split(model, tok, items, split: str, method: str, batch_size: int = 16, max_new_tokens: int = 48,
              apply_op=apply_op_v1):
    prompts = [prompt_text(tok, user_prompt(it)) for it in items]
    records = []
    for start in range(0, len(items), batch_size):
        batch_items = items[start:start + batch_size]
        batch_prompts = prompts[start:start + batch_size]
        texts, n_tokens = generate(model, tok, batch_prompts, max_new_tokens)
        for it, text, nt in zip(batch_items, texts, n_tokens):
            pred_final, ok_final = parse_final(text)
            pred_step1, ok_step1 = parse_step1(text)
            step2_ok = None
            state_consistent = None
            rec = {
                "id": it["id"],
                "split": split,
                "input": it["input"],
                "program": it["program"],
                "program_str": it["program_str"],
                "category": it["category"],
                "heldout": it["heldout"],
                "gold_states": it["states"],
                "gold_answer": it["answer"],
                "output": text.strip(),
                "pred_final": pred_final,
                "parsed_final": ok_final,
                "gold_final_ok": pred_final == it["answer"],
                "generated_tokens": int(nt),
            }
            if len(it["program"]) == 2:
                rec["pred_step1"] = pred_step1
                rec["parsed_step1"] = ok_step1
                rec["gold_step1"] = it["states"][1]
                rec["step1_ok"] = pred_step1 == it["states"][1]
                if ok_step1:
                    cont = apply_op(it["program"][1], pred_step1)
                    rec["state_consistent_final"] = cont
                    rec["state_consistent_ok"] = pred_final == cont
                    state_consistent = pred_final == cont
                else:
                    rec["state_consistent_final"] = None
                    rec["state_consistent_ok"] = None
            records.append(rec)
    return records


def aggregate(records, method: str, split: str):
    n = len(records)
    final_ok = sum(r["gold_final_ok"] for r in records)
    parse_fail = sum(not r["parsed_final"] for r in records)
    out = {
        "method": method,
        "split": split,
        "n": n,
        "final_accuracy": final_ok / n,
        "parse_failure_rate": parse_fail / n,
        "mean_generated_tokens": sum(r["generated_tokens"] for r in records) / n,
        "mean_output_chars": sum(len(r["output"]) for r in records) / n,
    }
    by_prog = defaultdict(lambda: [0, 0])
    for r in records:
        by_prog[r["program_str"]][1] += 1
        by_prog[r["program_str"]][0] += int(r["gold_final_ok"])
    out["per_program"] = {
        k: {"n": v[1], "accuracy": v[0] / v[1]} for k, v in sorted(by_prog.items())
    }
    if method == "steps":
        two = [r for r in records if len(r["program"]) == 2]
        if two:
            step1_ok = [r["step1_ok"] for r in two]
            cond = [r["gold_final_ok"] for r in two if r["step1_ok"]]
            state_cons = [r["state_consistent_ok"] for r in two if r["state_consistent_ok"] is not None]
            # Error taxonomy over two-step examples.
            tax = Counter()
            for r in two:
                if not r["parsed_final"]:
                    tax["parse_failure"] += 1
                elif r["gold_final_ok"]:
                    tax["correct_final"] += 1
                elif not r["step1_ok"]:
                    tax["step1_error"] += 1
                elif r["state_consistent_ok"] is False:
                    tax["continuation_error_after_correct_step1"] += 1
                else:
                    tax["other_error"] += 1
            out["two_step"] = {
                "n": len(two),
                "step1_accuracy": sum(step1_ok) / len(two),
                "final_given_step1_correct": (sum(cond) / len(cond)) if cond else None,
                "n_step1_correct": len(cond),
                "state_consistent_continuation_accuracy": (
                    sum(state_cons) / len(state_cons) if state_cons else None
                ),
                "error_taxonomy": dict(tax),
            }
        prim = [r for r in records if len(r["program"]) == 1]
        if prim:
            by_op = defaultdict(lambda: [0, 0])
            for r in prim:
                op = r["program"][0]
                by_op[op][1] += 1
                by_op[op][0] += int(r["gold_final_ok"])
            out["primitive_on_two_step_split"] = {
                k: {"n": v[1], "accuracy": v[0] / v[1]} for k, v in by_op.items()
            }
    if method in ("direct", "copy"):
        # No explicit intermediate state is produced; report parse-format stats.
        out["format_counts"] = dict(Counter(
            "answer" if r["parsed_final"] else "unparsed" for r in records
        ))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["direct", "steps", "copy"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--splits", nargs="+", default=["seen_test", "unseen_test", "primitive_test"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--metrics-dir", type=Path, default=ROOT / "outputs" / "metrics")
    ap.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints")
    ap.add_argument("--ops-version", choices=["v1", "v2"], default="v1")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    ckpt = args.checkpoint_dir / f"{args.method}_seed{args.seed}"
    if args.smoke:
        ckpt = args.checkpoint_dir / f"smoke_{args.method}_seed{args.seed}"
    model, tok = load_trained_adapter(ckpt)
    model.eval()
    metrics_dir = args.metrics_dir
    metrics_dir.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        items = read_jsonl(args.data_dir / f"{split}.jsonl")
        if args.smoke:
            items = items[:16]
        records = run_split(
            model, tok, items, split, args.method,
            batch_size=args.batch_size, max_new_tokens=args.max_new_tokens,
            apply_op=apply_op_v2 if args.ops_version == "v2" else apply_op_v1,
        )
        agg = aggregate(records, args.method, split)
        tag = f"{args.method}_seed{args.seed}_{split}" + ("_smoke" if args.smoke else "")
        with (metrics_dir / f"{tag}_predictions.jsonl").open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        (metrics_dir / f"{tag}.json").write_text(json.dumps(agg, indent=2))
        print(json.dumps({k: agg[k] for k in ("method", "split", "n", "final_accuracy", "parse_failure_rate")}))


if __name__ == "__main__":
    main()
