#!/usr/bin/env python
"""v2 intermediate-state intervention with in-distribution perturbations.

Conditions:
  oracle_control / oracle_modified
  state_only_control / state_only_modified
  self_control / self_modified

All continuations use an assistant prefix ("Step 1: <state>\\nAnswer:" or
"Answer:") inside the chat template.  The perturbation swaps two characters of
the state, so it never introduces a new symbol.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import read_jsonl  # noqa: E402
from src.intervention_v2 import (  # noqa: E402
    generate_standard,
    generate_with_prefix,
    modify_state,
    step_prefix,
)
from src.model_utils import load_trained_adapter  # noqa: E402
from src.ops_v2 import apply_op  # noqa: E402
from src.prompts import parse_final, parse_step1  # noqa: E402

CONDITIONS = (
    "oracle_control",
    "oracle_modified",
    "state_only_control",
    "state_only_modified",
    "self_control",
    "self_modified",
)


def state_only_content(it: dict, state: str) -> str:
    op2 = it["program"][1]
    return (
        f"Input: {it['input']}\n"
        "The previous operations have already been applied; do not re-apply them.\n"
        f"Intermediate state: {state}\n"
        f"Remaining operation: {op2}\n"
        "Apply only the remaining operation to the intermediate state."
    )


def run_condition(model, tok, items, condition, prefixes, expected, batch_size, max_new_tokens,
                  user_contents=None, meta_by_id=None, given_states=None):
    texts, conts, ntok = generate_with_prefix(
        model, tok, items, prefixes,
        max_new_tokens=max_new_tokens, batch_size=batch_size, user_contents=user_contents,
    )
    recs = []
    states_iter = given_states if given_states is not None else [None] * len(items)
    for it, full, cont, exp, nt, gs in zip(items, texts, conts, expected, ntok, states_iter):
        pred, ok = parse_final(full)
        rec = {
            "id": it["id"],
            "dataset_version": it.get("dataset_version"),
            "condition": condition,
            "input": it["input"],
            "program_str": it["program_str"],
            "heldout": it.get("heldout"),
            "gold_answer": it["answer"],
            "given_state": gs,
            "expected": exp,
            "output": full,
            "continuation": cont,
            "pred": pred,
            "parsed": ok,
            "correct": pred == exp,
            "matches_original": pred == it["answer"],
            "generated_tokens": int(nt),
        }
        if meta_by_id is not None:
            rec.update(meta_by_id.get(it["id"], {}))
        recs.append(rec)
    return recs


def summarize(recs, control=None):
    n = len(recs)
    out = {
        "n": n,
        "accuracy": sum(r["correct"] for r in recs) / n if n else None,
        "parse_failure_rate": sum(not r["parsed"] for r in recs) / n if n else None,
        "original_answer_rate": sum(r["matches_original"] for r in recs) / n if n else None,
        "mean_generated_tokens": sum(r["generated_tokens"] for r in recs) / n if n else None,
    }
    if control:
        ctrl = {r["id"]: r["pred"] for r in control}
        common = [r for r in recs if r["id"] in ctrl]
        out["output_changed_rate"] = (
            sum(r["pred"] != ctrl[r["id"]] for r in common) / len(common) if common else None
        )
    by_prog = defaultdict(list)
    for r in recs:
        by_prog[r["program_str"]].append(1.0 if r["correct"] else 0.0)
    out["per_composition"] = {
        k: {"n": len(v), "accuracy": sum(v) / len(v)} for k, v in sorted(by_prog.items())
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["direct", "steps", "copy"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "clean-permutation-v2")
    ap.add_argument("--metrics-dir", type=Path, default=ROOT / "experiments" / "v2_clean" / "metrics")
    ap.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints" / "v2_clean")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    ckpt = args.checkpoint_dir / f"{args.method}_seed{args.seed}"
    if args.smoke:
        ckpt = args.checkpoint_dir / f"smoke_{args.method}_seed{args.seed}"
    model, tok = load_trained_adapter(ckpt)
    model.eval()

    items = read_jsonl(args.data_dir / "intervention.jsonl")
    if args.smoke:
        items = items[:8]

    oracle_s1 = [it["states"][1] for it in items]
    oracle_mod = [modify_state(s) for s in oracle_s1]
    exp_orig = [it["answer"] for it in items]
    exp_mod = [apply_op(it["program"][1], m) for it, m in zip(items, oracle_mod)]
    for it, a, b in zip(items, exp_orig, exp_mod):
        if a == b:
            raise RuntimeError(f"modification did not change the expected answer: {it['id']}")

    recs_by_cond = {}
    summaries = {}

    # Oracle-order conditions.
    recs_by_cond["oracle_control"] = run_condition(
        model, tok, items, "oracle_control",
        [step_prefix(s) for s in oracle_s1], exp_orig,
        args.batch_size, args.max_new_tokens, given_states=oracle_s1,
    )
    recs_by_cond["oracle_modified"] = run_condition(
        model, tok, items, "oracle_modified",
        [step_prefix(s) for s in oracle_mod], exp_mod,
        args.batch_size, args.max_new_tokens, given_states=oracle_mod,
    )

    # State-only conditions (explicitly remove the original operation history).
    recs_by_cond["state_only_control"] = run_condition(
        model, tok, items, "state_only_control",
        ["Answer:"] * len(items), exp_orig, args.batch_size, args.max_new_tokens,
        user_contents=[state_only_content(it, s) for it, s in zip(items, oracle_s1)],
        given_states=oracle_s1,
    )
    recs_by_cond["state_only_modified"] = run_condition(
        model, tok, items, "state_only_modified",
        ["Answer:"] * len(items), exp_mod, args.batch_size, args.max_new_tokens,
        user_contents=[state_only_content(it, s) for it, s in zip(items, oracle_mod)],
        given_states=oracle_mod,
    )

    # Self-generated state conditions.
    std_texts, _ = generate_standard(
        model, tok, items, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size
    )
    self_states, self_ok = [], []
    for text in std_texts:
        st, ok = parse_step1(text)
        self_states.append(st)
        self_ok.append(bool(ok and st))
    gold_s1 = [it["states"][1] for it in items]
    meta_by_id = {
        it["id"]: {
            "self_step1": st,
            "self_step1_ok": ok,
            "self_step1_matches_gold": bool(ok and st == g),
        }
        for it, st, ok, g in zip(items, self_states, self_ok, gold_s1)
    }
    summaries["self_state_available_rate"] = sum(self_ok) / len(self_ok)
    summaries["self_step1_exact_accuracy"] = (
        sum(meta_by_id[it["id"]]["self_step1_matches_gold"] for it in items) / len(items)
    )

    valid = [i for i, ok in enumerate(self_ok) if ok]
    if valid:
        v_items = [items[i] for i in valid]
        v_s1 = [self_states[i] for i in valid]
        v_mod = [modify_state(s) for s in v_s1]
        v_exp_mod = [apply_op(it["program"][1], m) for it, m in zip(v_items, v_mod)]
        recs_by_cond["self_control"] = run_condition(
            model, tok, v_items, "self_control",
            [step_prefix(s) for s in v_s1], [it["answer"] for it in v_items],
            args.batch_size, args.max_new_tokens, meta_by_id=meta_by_id, given_states=v_s1,
        )
        recs_by_cond["self_modified"] = run_condition(
            model, tok, v_items, "self_modified",
            [step_prefix(s) for s in v_mod], v_exp_mod,
            args.batch_size, args.max_new_tokens, meta_by_id=meta_by_id, given_states=v_mod,
        )
        # Correct-step-1 subset, reported transparently rather than cherry-picked.
        correct_ids = {
            it["id"] for it in v_items
            if meta_by_id[it["id"]]["self_step1_matches_gold"]
        }
        sub = [r for r in recs_by_cond["self_control"] if r["id"] in correct_ids]
        sub_mod = [r for r in recs_by_cond["self_modified"] if r["id"] in correct_ids]
        summaries["self_correct_step1_subset"] = {
            "n": len(correct_ids),
            "self_control_accuracy": summarize(sub)["accuracy"] if sub else None,
            "self_modified_accuracy": summarize(sub_mod)["accuracy"] if sub_mod else None,
        }

    for cond in CONDITIONS:
        if cond not in recs_by_cond:
            continue
        control_name = {
            "oracle_modified": "oracle_control",
            "state_only_modified": "state_only_control",
            "self_modified": "self_control",
        }.get(cond)
        control = recs_by_cond.get(control_name) if control_name else None
        summaries[cond] = summarize(recs_by_cond[cond], control=control)

    args.metrics_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.method}_seed{args.seed}_intervention" + ("_smoke" if args.smoke else "")
    all_recs = []
    for cond in CONDITIONS:
        all_recs.extend(recs_by_cond.get(cond, []))
    with (args.metrics_dir / f"{tag}_predictions.jsonl").open("w", encoding="utf-8") as f:
        for r in all_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (args.metrics_dir / f"{tag}.json").write_text(json.dumps(summaries, indent=2))
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
