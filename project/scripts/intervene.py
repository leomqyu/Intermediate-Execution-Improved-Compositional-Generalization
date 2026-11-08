#!/usr/bin/env python
"""Textual intermediate-state intervention experiment.

Conditions
----------
1. oracle_control        : correct intermediate state supplied, continue.
2. oracle_modified       : single character of the supplied state is changed.
3. state_only_control    : explicit request to continue from the correct state
                           without re-applying earlier operations.
4. state_only_modified   : same, with the modified state.
5. self_control          : (Steps model) continue from the model's own Step 1.
6. self_modified         : (Steps model) a character of the model's own Step 1
                           is changed before continuing.

The expected answer under a modified state is computed by applying the
remaining operation to the modified state.  This is a *textual* intervention,
not a claim about internal neural mechanisms.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import read_jsonl  # noqa: E402
from src.model_utils import load_trained_adapter  # noqa: E402
from src.ops import apply_op  # noqa: E402
from src.prompts import parse_final, parse_step1, prompt_text, user_prompt  # noqa: E402


def corrupt_state(s: str, salt: str) -> str:
    """Replace one character with 'y' (never present in generated states)."""
    if not s:
        return "y"
    pos = int(hashlib.sha1(f"{salt}:{s}".encode()).hexdigest(), 16) % len(s)
    chars = list(s)
    chars[pos] = "y"
    out = "".join(chars)
    if out == s:  # pragma: no cover
        out = "y" + s[1:]
    return out


def generate_texts(model, tok, prompts, max_new_tokens=48, batch_size=16):
    tok.padding_side = "left"
    texts, ntok = [], []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start:start + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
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
        texts.extend(tok.batch_decode(gen, skip_special_tokens=True))
        ntok.extend(int((row != tok.pad_token_id).sum()) for row in gen)
    return texts, ntok


def make_prompts(tok, items, condition: str, states):
    prompts = []
    for it, st in zip(items, states):
        op2 = it["program"][1]
        if condition in ("oracle_control", "oracle_modified"):
            content = user_prompt(it) + f"\nStep 1: {st}"
        elif condition in ("self_control", "self_modified"):
            content = user_prompt(it) + f"\nStep 1: {st}"
        elif condition in ("state_only_control", "state_only_modified"):
            content = (
                f"Input: {it['input']}\n"
                "The previous operations have already been applied; do not re-apply them.\n"
                f"Intermediate state: {st}\n"
                f"Remaining operation: {op2}\n"
                "Apply only the remaining operation to the intermediate state."
            )
        else:
            raise ValueError(condition)
        prompts.append(prompt_text(tok, content))
    return prompts


def run_condition(model, tok, items, condition: str, states, expected, meta=None,
                  max_new_tokens=48, batch_size=16):
    prompts = make_prompts(tok, items, condition, states)
    texts, ntok = generate_texts(model, tok, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size)
    recs = []
    for it, st, exp, text, nt in zip(items, states, expected, texts, ntok):
        pred, ok = parse_final(text)
        recs.append({
            "id": it["id"],
            "condition": condition,
            "input": it["input"],
            "program_str": it["program_str"],
            "given_state": st,
            "expected": exp,
            "gold_answer": it["answer"],
            "output": text.strip(),
            "pred": pred,
            "parsed": ok,
            "correct": pred == exp,
            "matches_original": pred == it["answer"],
            "generated_tokens": int(nt),
            **(meta or {}),
        })
    return recs


def summarize(recs):
    n = len(recs)
    return {
        "n": n,
        "accuracy": sum(r["correct"] for r in recs) / n if n else None,
        "parse_failure_rate": sum(not r["parsed"] for r in recs) / n if n else None,
        "mean_generated_tokens": sum(r["generated_tokens"] for r in recs) / n if n else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["direct", "steps", "copy"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    ckpt = ROOT / "checkpoints" / f"{args.method}_seed{args.seed}"
    if args.smoke:
        ckpt = ROOT / "checkpoints" / f"smoke_{args.method}_seed{args.seed}"
    model, tok = load_trained_adapter(ckpt)
    model.eval()

    items = read_jsonl(ROOT / "data" / "processed" / "intervention.jsonl")
    if args.smoke:
        items = items[:12]

    s1 = [it["states"][1] for it in items]
    s1_mod = [corrupt_state(it["states"][1], it["id"]) for it in items]
    exp_orig = [it["answer"] for it in items]
    exp_mod = [apply_op(it["program"][1], m) for it, m in zip(items, s1_mod)]

    all_recs = []
    summaries = {}

    for cond, states, expected in (
        ("oracle_control", s1, exp_orig),
        ("oracle_modified", s1_mod, exp_mod),
        ("state_only_control", s1, exp_orig),
        ("state_only_modified", s1_mod, exp_mod),
    ):
        recs = run_condition(model, tok, items, cond, states, expected,
                             max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
        all_recs.extend(recs)
        summaries[cond] = summarize(recs)

    # Directional sensitivity for the oracle modified condition.
    ctrl = {(r["id"]): r for r in all_recs if r["condition"] == "oracle_control"}
    mod = [r for r in all_recs if r["condition"] == "oracle_modified"]
    changed = [r for r in mod if ctrl[r["id"]]["pred"] != r["pred"]]
    toward = [r for r in mod if r["pred"] == r["expected"]]
    summaries["oracle_modified"]["output_changed_rate"] = len(changed) / len(mod)
    summaries["oracle_modified"]["moved_toward_modified_state_rate"] = len(toward) / len(mod)
    summaries["oracle_modified"]["original_answer_rate"] = (
        sum(r["matches_original"] for r in mod) / len(mod)
    )

    # Self-generated state intervention, available for the Steps model.
    if args.method == "steps":
        std_prompts = [prompt_text(tok, user_prompt(it)) for it in items]
        texts, _ = generate_texts(model, tok, std_prompts, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
        model_s1, has_s1 = [], []
        for text in texts:
            st, ok = parse_step1(text)
            model_s1.append(st)
            has_s1.append(ok)
        valid = [i for i, ok in enumerate(has_s1) if ok]
        if valid:
            v_items = [items[i] for i in valid]
            v_s1 = [model_s1[i] for i in valid]
            v_s1_mod = [corrupt_state(s, f"self:{it['id']}") for s, it in zip(v_s1, v_items)]
            v_exp_orig = [it["answer"] for it in v_items]
            v_exp_mod = [apply_op(it["program"][1], m) for it, m in zip(v_items, v_s1_mod)]
            recs_c = run_condition(model, tok, v_items, "self_control", v_s1, v_exp_orig,
                                   max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
            recs_m = run_condition(model, tok, v_items, "self_modified", v_s1_mod, v_exp_mod,
                                   max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
            all_recs.extend(recs_c)
            all_recs.extend(recs_m)
            summaries["self_control"] = summarize(recs_c)
            summaries["self_modified"] = summarize(recs_m)
            ctrl2 = {r["id"]: r for r in recs_c}
            changed2 = [r for r in recs_m if ctrl2[r["id"]]["pred"] != r["pred"]]
            summaries["self_modified"]["output_changed_rate"] = len(changed2) / len(recs_m)
            summaries["self_modified"]["moved_toward_modified_state_rate"] = (
                sum(r["correct"] for r in recs_m) / len(recs_m)
            )
            summaries["self_modified"]["original_answer_rate"] = (
                sum(r["matches_original"] for r in recs_m) / len(recs_m)
            )
        summaries["self_state_available_rate"] = sum(has_s1) / len(has_s1)

    metrics_dir = ROOT / "outputs" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.method}_seed{args.seed}_intervention" + ("_smoke" if args.smoke else "")
    with (metrics_dir / f"{tag}_predictions.jsonl").open("w", encoding="utf-8") as f:
        for r in all_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (metrics_dir / f"{tag}.json").write_text(json.dumps(summaries, indent=2))
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
