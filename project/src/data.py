"""Synthetic compositional string-transformation dataset.

Design summary
--------------
* Alphabet: a-f, strings of length 4-6 with all characters distinct.
* Training compositions (4):  REVERSE->APPEND_X, REVERSE->ROTATE_LEFT,
  APPEND_X->ROTATE_LEFT, ROTATE_LEFT->REVERSE.
* Held-out compositions (2):  APPEND_X->REVERSE, ROTATE_LEFT->APPEND_X.
* Each primitive operation also appears as its own single-step training example.
* Every two-step example is filtered so that the ordered program gives a
  different answer from (i) the input, (ii) the intermediate state, (iii) the
  second operation applied directly to the input, and (iv) the reversed
  operation order.  This prevents degenerate "order does not matter" items.

Splits are generated with a fixed seed and an explicit global uniqueness
constraint on (input, program) pairs, so no exact example is duplicated across
splits.
"""

from __future__ import annotations

import itertools
import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from .ops import (
    ALL_COMPS,
    OP_NAMES,
    TRAIN_COMPS,
    UNSEEN_COMPS,
    apply_op,
    execute,
    final_answer,
    program_str,
    reversed_program,
)

DATA_SEED = 1234

SPLIT_COUNTS = {
    # split: {program: count}
    "train": {
        ("REVERSE", "APPEND_X"): 800,
        ("REVERSE", "ROTATE_LEFT"): 800,
        ("APPEND_X", "ROTATE_LEFT"): 700,
        ("ROTATE_LEFT", "REVERSE"): 700,
        ("REVERSE",): 200,
        ("APPEND_X",): 200,
        ("ROTATE_LEFT",): 200,
    },
    "val": {
        ("REVERSE", "APPEND_X"): 75,
        ("REVERSE", "ROTATE_LEFT"): 75,
        ("APPEND_X", "ROTATE_LEFT"): 75,
        ("ROTATE_LEFT", "REVERSE"): 75,
        ("REVERSE",): 20,
        ("APPEND_X",): 20,
        ("ROTATE_LEFT",): 20,
    },
    "seen_test": {
        ("REVERSE", "APPEND_X"): 100,
        ("REVERSE", "ROTATE_LEFT"): 100,
        ("APPEND_X", "ROTATE_LEFT"): 100,
        ("ROTATE_LEFT", "REVERSE"): 100,
    },
    "unseen_test": {
        ("APPEND_X", "REVERSE"): 200,
        ("ROTATE_LEFT", "APPEND_X"): 200,
    },
    "primitive_test": {
        ("REVERSE",): 50,
        ("APPEND_X",): 50,
        ("ROTATE_LEFT",): 50,
    },
    "intervention": {
        ("APPEND_X", "REVERSE"): 50,
        ("ROTATE_LEFT", "APPEND_X"): 50,
    },
}


def all_candidate_strings(alphabet: str = "abcdef", lengths: Sequence[int] = (4, 5, 6)) -> List[str]:
    out: List[str] = []
    for L in lengths:
        out.extend("".join(p) for p in itertools.permutations(alphabet, L))
    return out


def is_valid_two_op(s: str, program: Sequence[str]) -> bool:
    if len(set(s)) != len(s):
        return False
    if len(program) != 2:
        return False
    states = execute(s, program)
    step1, final = states[1], states[2]
    if final == s or final == step1:
        return False
    if apply_op(program[1], s) == final:
        return False
    rev = reversed_program(program)
    if tuple(rev) in ALL_COMPS and final_answer(s, rev) == final:
        return False
    if step1 == s:
        return False
    return True


def is_valid_primitive(s: str, op: str) -> bool:
    if len(set(s)) != len(s):
        return False
    return apply_op(op, s) != s


def _program_key(program: Sequence[str]) -> str:
    return "->".join(program)


def _draw_examples(
    split: str,
    program: Tuple[str, ...],
    n: int,
    candidates: Sequence[str],
    used_pairs: set,
    seed: int,
) -> List[dict]:
    rng = random.Random(f"{seed}:{split}:{_program_key(program)}")
    pool = list(candidates)
    rng.shuffle(pool)
    valid = is_valid_two_op if len(program) == 2 else is_valid_primitive
    chosen: List[str] = []
    for s in pool:
        if len(chosen) >= n:
            break
        key = (s, program)
        if key in used_pairs:
            continue
        ok = valid(s, program[0]) if len(program) == 1 else valid(s, program)
        if not ok:
            continue
        used_pairs.add(key)
        chosen.append(s)
    if len(chosen) < n:
        raise RuntimeError(
            f"Could not draw {n} examples for split={split} program={program}; got {len(chosen)}"
        )
    items = []
    for i, s in enumerate(chosen):
        states = execute(s, program)
        items.append(
            {
                "id": f"{split}::{_program_key(program)}::{i:04d}",
                "split": split,
                "input": s,
                "program": list(program),
                "program_str": program_str(program),
                "category": "two_op" if len(program) == 2 else "primitive",
                "heldout": tuple(program) in UNSEEN_COMPS,
                "states": states,
                "answer": states[-1],
            }
        )
    return items


def generate_all(seed: int = DATA_SEED) -> Dict[str, List[dict]]:
    candidates = all_candidate_strings()
    # Shuffle the candidate order once with the master seed so that every
    # per-split RNG starts from a deterministic global ordering.
    random.Random(seed).shuffle(candidates)
    used_pairs: set = set()
    splits: Dict[str, List[dict]] = {}
    for split, per_program in SPLIT_COUNTS.items():
        items: List[dict] = []
        for program, n in per_program.items():
            items.extend(_draw_examples(split, program, n, candidates, used_pairs, seed))
        rng = random.Random(f"{seed}:{split}:order")
        rng.shuffle(items)
        splits[split] = items
    return splits


def write_jsonl(path: Path, items: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def validate_splits(splits: Dict[str, List[dict]]) -> Dict[str, object]:
    """Run the scientific sanity checks required by the project brief."""
    problems: List[str] = []
    all_pairs = set()
    program_counts: Dict[str, Dict[str, int]] = {}
    for split, items in splits.items():
        for it in items:
            s = it["input"]
            program = tuple(it["program"])
            key = (s, program)
            if key in all_pairs:
                problems.append(f"duplicate example across splits: {split} {key}")
            all_pairs.add(key)
            # Reference-executor agreement.
            states = execute(s, program)
            if states != it["states"] or states[-1] != it["answer"]:
                problems.append(f"executor mismatch: {it['id']}")
            if len(program) == 2:
                if not is_valid_two_op(s, program):
                    problems.append(f"non-discriminative two-op example: {it['id']}")
            else:
                if not is_valid_primitive(s, program[0]):
                    problems.append(f"invalid primitive example: {it['id']}")
            program_counts.setdefault(it["program_str"], {})
            program_counts[it["program_str"]][split] = (
                program_counts[it["program_str"]].get(split, 0) + 1
            )

    # Held-out compositions must never occur in train/val/seen test.
    for comp in UNSEEN_COMPS:
        p = program_str(comp)
        for forbidden in ("train", "val", "seen_test"):
            if any(tuple(it["program"]) == comp for it in splits.get(forbidden, [])):
                problems.append(f"held-out composition {p} leaks into {forbidden}")

    # Primitive operations must be present in training.
    train_programs = {tuple(it["program"]) for it in splits["train"]}
    for op in OP_NAMES:
        if (op,) not in train_programs:
            problems.append(f"primitive {op} missing from training")

    # Every operation must be used as first and second step in training.
    first_ops = {p[0] for p in train_programs if len(p) == 2}
    second_ops = {p[1] for p in train_programs if len(p) == 2}
    for op in OP_NAMES:
        if op not in first_ops:
            problems.append(f"operation {op} never appears as step 1 in training")
        if op not in second_ops:
            problems.append(f"operation {op} never appears as step 2 in training")

    # Expected counts.
    expected = {split: sum(v.values()) for split, v in SPLIT_COUNTS.items()}
    got = {split: len(items) for split, items in splits.items()}
    if expected != got:
        problems.append(f"split sizes mismatch: expected {expected}, got {got}")

    return {
        "ok": len(problems) == 0,
        "problems": problems,
        "counts": got,
        "program_counts": program_counts,
        "n_unique_pairs": len(all_pairs),
        "first_ops_train": sorted(first_ops),
        "second_ops_train": sorted(second_ops),
    }


def manifest(splits: Dict[str, List[dict]], seed: int = DATA_SEED) -> dict:
    report = validate_splits(splits)
    token_lengths: Dict[str, List[int]] = {}
    for split, items in splits.items():
        token_lengths[split] = [len(it["input"]) for it in items]
    return {
        "seed": seed,
        "alphabet": "abcdef",
        "lengths": [4, 5, 6],
        "train_compositions": [list(p) for p in TRAIN_COMPS],
        "unseen_compositions": [list(p) for p in UNSEEN_COMPS],
        "split_counts": {k: len(v) for k, v in splits.items()},
        "validation": report,
        "mean_input_length": {
            k: (sum(v) / len(v) if v else 0.0) for k, v in token_lengths.items()
        },
    }
