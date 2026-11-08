"""Corrected v2 dataset: permutation-only compositions and disjoint input pools.

Design goals (see the v2 task brief):
* all operations preserve length and character multiset, so no primitive-domain
  shift is possible;
* held-out compositions never appear in train/validation/seen-test;
* every operation appears as a primitive and in both step positions;
* the raw input strings are disjoint across splits, while inputs may be reused
  across programs within a split;
* the per-split length distributions are matched by construction.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .ops_v2 import (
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

DATASET_VERSION = "clean-permutation-v2"
DATA_SEED = 1234

SPLIT_COUNTS: Dict[str, Dict[Tuple[str, ...], int]] = {
    "train": {
        ("REVERSE", "SWAP_FIRST_TWO"): 800,
        ("REVERSE", "ROTATE_LEFT"): 800,
        ("SWAP_FIRST_TWO", "ROTATE_LEFT"): 700,
        ("ROTATE_LEFT", "REVERSE"): 700,
        ("REVERSE",): 200,
        ("ROTATE_LEFT",): 200,
        ("SWAP_FIRST_TWO",): 200,
    },
    "val": {
        ("REVERSE", "SWAP_FIRST_TWO"): 75,
        ("REVERSE", "ROTATE_LEFT"): 75,
        ("SWAP_FIRST_TWO", "ROTATE_LEFT"): 75,
        ("ROTATE_LEFT", "REVERSE"): 75,
        ("REVERSE",): 20,
        ("ROTATE_LEFT",): 20,
        ("SWAP_FIRST_TWO",): 20,
    },
    "seen_test": {
        ("REVERSE", "SWAP_FIRST_TWO"): 100,
        ("REVERSE", "ROTATE_LEFT"): 100,
        ("SWAP_FIRST_TWO", "ROTATE_LEFT"): 100,
        ("ROTATE_LEFT", "REVERSE"): 100,
    },
    "unseen_test": {
        ("SWAP_FIRST_TWO", "REVERSE"): 200,
        ("ROTATE_LEFT", "SWAP_FIRST_TWO"): 200,
    },
    "primitive_test": {
        ("REVERSE",): 50,
        ("ROTATE_LEFT",): 50,
        ("SWAP_FIRST_TWO",): 50,
    },
    "intervention": {
        ("SWAP_FIRST_TWO", "REVERSE"): 50,
        ("ROTATE_LEFT", "SWAP_FIRST_TWO"): 50,
    },
}

# Disjoint input pools.  Sizes are chosen so that every program can draw the
# required number of distinct inputs from its own split pool.
POOL_SIZES = {
    "train": 900,
    "val": 200,
    "seen_test": 200,
    "unseen_test": 250,
    "primitive_test": 150,
    "intervention": 100,
}

# Exact stratified allocation.  Column sums are 360/720/720, the number of
# length-4/5/6 strings with distinct characters over a-f.
LENGTH_ALLOC = {
    "train": {4: 180, 5: 360, 6: 360},
    "val": {4: 40, 5: 80, 6: 80},
    "seen_test": {4: 40, 5: 80, 6: 80},
    "unseen_test": {4: 50, 5: 100, 6: 100},
    "primitive_test": {4: 30, 5: 60, 6: 60},
    "intervention": {4: 20, 5: 40, 6: 40},
}

SPLIT_ORDER = ("train", "val", "seen_test", "unseen_test", "primitive_test", "intervention")


def all_candidate_strings(alphabet: str = "abcdef", lengths: Sequence[int] = (4, 5, 6)) -> List[str]:
    out: List[str] = []
    for L in lengths:
        out.extend("".join(p) for p in itertools.permutations(alphabet, L))
    return out


def build_input_pools(seed: int = DATA_SEED) -> Dict[str, List[str]]:
    by_len: Dict[int, List[str]] = {L: [] for L in (4, 5, 6)}
    for s in all_candidate_strings():
        by_len[len(s)].append(s)
    for L in by_len:
        random.Random(f"{seed}:pool-len:{L}").shuffle(by_len[L])

    cursors = {L: 0 for L in by_len}
    pools: Dict[str, List[str]] = {}
    for split in SPLIT_ORDER:
        pool: List[str] = []
        for L, n in LENGTH_ALLOC[split].items():
            start = cursors[L]
            pool.extend(by_len[L][start:start + n])
            cursors[L] += n
        if len(pool) != POOL_SIZES[split]:
            raise RuntimeError(f"pool size mismatch for {split}: {len(pool)}")
        random.Random(f"{seed}:pool:{split}").shuffle(pool)
        pools[split] = pool
    for L, n in cursors.items():
        if n != len(by_len[L]):
            raise RuntimeError(f"length {L} allocation used {n} of {len(by_len[L])}")
    return pools


def is_valid_two_op(s: str, program: Sequence[str]) -> bool:
    if len(set(s)) != len(s) or len(program) != 2:
        return False
    states = execute(s, program)
    step1, final = states[1], states[2]
    if final == s or final == step1 or step1 == s:
        return False
    if apply_op(program[1], s) == final:
        return False
    rev = reversed_program(program)
    if tuple(rev) in ALL_COMPS and final_answer(s, rev) == final:
        return False
    return True


def is_valid_primitive(s: str, op: str) -> bool:
    return len(set(s)) == len(s) and apply_op(op, s) != s


def _program_key(program: Sequence[str]) -> str:
    return "->".join(program)


def _draw(split: str, program: Tuple[str, ...], n: int, pool: Sequence[str], seed: int) -> List[dict]:
    rng = random.Random(f"{seed}:draw:{split}:{_program_key(program)}")
    valid = is_valid_two_op if len(program) == 2 else is_valid_primitive

    # Stratify by input length so that every split matches the same 20/40/40
    # length mixture.  All required counts are multiples of 20.
    groups: Dict[int, List[str]] = {L: [s for s in pool if len(s) == L] for L in (4, 5, 6)}
    for L in groups:
        rng.shuffle(groups[L])
    quota = {L: n * len(groups[L]) // len(pool) for L in groups}
    remaining = n - sum(quota.values())
    # Distribute any rounding remainder deterministically.
    for L in (5, 6, 4):
        if remaining <= 0:
            break
        quota[L] += 1
        remaining -= 1

    chosen: List[str] = []
    for L in (4, 5, 6):
        for s in groups[L]:
            if sum(1 for x in chosen if len(x) == L) >= quota[L]:
                break
            ok = valid(s, program) if len(program) == 2 else valid(s, program[0])
            if ok:
                chosen.append(s)

    # Fallback (should not trigger): fill from the full pool.
    if len(chosen) < n:
        seen = set(chosen)
        for L in (4, 5, 6):
            for s in groups[L]:
                if len(chosen) >= n:
                    break
                if s in seen:
                    continue
                ok = valid(s, program) if len(program) == 2 else valid(s, program[0])
                if ok:
                    chosen.append(s)
                    seen.add(s)
    if len(chosen) < n:
        raise RuntimeError(f"pool too small for {split} {program}: {len(chosen)}/{n}")
    items = []
    for i, s in enumerate(chosen):
        states = execute(s, program)
        items.append({
            "id": f"{DATASET_VERSION}::{split}::{_program_key(program)}::{i:04d}",
            "dataset_version": DATASET_VERSION,
            "split": split,
            "input": s,
            "program": list(program),
            "program_str": program_str(program),
            "category": "two_op" if len(program) == 2 else "primitive",
            "heldout": tuple(program) in UNSEEN_COMPS,
            "states": states,
            "answer": states[-1],
        })
    return items


def generate_all(seed: int = DATA_SEED) -> Tuple[Dict[str, List[dict]], Dict[str, List[str]]]:
    pools = build_input_pools(seed)
    splits: Dict[str, List[dict]] = {}
    for split in SPLIT_ORDER:
        items: List[dict] = []
        for program, n in SPLIT_COUNTS[split].items():
            items.extend(_draw(split, program, n, pools[split], seed))
        random.Random(f"{seed}:order:{split}").shuffle(items)
        splits[split] = items
    return splits, pools


def input_sets(splits: Dict[str, List[dict]]) -> Dict[str, set]:
    return {split: {it["input"] for it in items} for split, items in splits.items()}


def validate_splits(splits: Dict[str, List[dict]], pools: Dict[str, List[str]] | None = None) -> dict:
    problems: List[str] = []
    insets = input_sets(splits)

    # Cross-split raw-input isolation.
    for a in SPLIT_ORDER:
        for b in SPLIT_ORDER:
            if a >= b:
                continue
            overlap = insets[a] & insets[b]
            if overlap:
                problems.append(f"input overlap {a}/{b}: {len(overlap)}")

    # Counts and reference execution.
    for split, per_prog in SPLIT_COUNTS.items():
        if len(splits.get(split, [])) != sum(per_prog.values()):
            problems.append(f"split size mismatch {split}")
        for it in splits.get(split, []):
            s = it["input"]
            program = tuple(it["program"])
            # Character domain and permutation property.
            if not (4 <= len(s) <= 6) or len(set(s)) != len(s) or not set(s) <= set("abcdef"):
                problems.append(f"invalid input domain: {it['id']}")
            states = execute(s, program)
            if states != it["states"] or states[-1] != it["answer"]:
                problems.append(f"executor mismatch: {it['id']}")
            if any(sorted(st) != sorted(s) for st in states):
                problems.append(f"non-permutation state: {it['id']}")
            if len(program) == 2 and not is_valid_two_op(s, program):
                problems.append(f"non-discriminative two-op example: {it['id']}")
            if len(program) == 1 and not is_valid_primitive(s, program[0]):
                problems.append(f"invalid primitive example: {it['id']}")

    # Held-out compositions must not leak.
    for comp in UNSEEN_COMPS:
        for forbidden in ("train", "val", "seen_test"):
            if any(tuple(it["program"]) == comp for it in splits.get(forbidden, [])):
                problems.append(f"held-out composition {comp} leaks into {forbidden}")
        if not any(tuple(it["program"]) == comp for it in splits.get("unseen_test", [])):
            problems.append(f"held-out composition {comp} missing from unseen_test")

    train_programs = {tuple(it["program"]) for it in splits["train"]}
    for op in OP_NAMES:
        if (op,) not in train_programs:
            problems.append(f"primitive {op} missing from training")
    first_ops = {p[0] for p in train_programs if len(p) == 2}
    second_ops = {p[1] for p in train_programs if len(p) == 2}
    for op in OP_NAMES:
        if op not in first_ops:
            problems.append(f"{op} never appears as step 1 in training")
        if op not in second_ops:
            problems.append(f"{op} never appears as step 2 in training")

    # No exact (input, program) duplicates anywhere.
    pairs = set()
    for items in splits.values():
        for it in items:
            key = (it["input"], tuple(it["program"]))
            if key in pairs:
                problems.append(f"duplicate pair {key}")
            pairs.add(key)

    # Length distributions should be close by construction.
    means = {}
    frac = {}
    for split, items in splits.items():
        lens = [len(it["input"]) for it in items]
        means[split] = sum(lens) / len(lens) if lens else 0.0
        frac[split] = {L: lens.count(L) / len(lens) for L in (4, 5, 6)} if lens else {}
    if max(means.values()) - min(means.values()) > 0.02:
        problems.append(f"length means differ too much: {means}")

    return {
        "ok": len(problems) == 0,
        "problems": problems,
        "input_overlap": {
            a: {b: len(insets[a] & insets[b]) for b in SPLIT_ORDER} for a in SPLIT_ORDER
        },
        "input_pool_sizes": {k: len(v) for k, v in pools.items()} if pools else None,
        "length_means": means,
        "length_fractions": frac,
        "program_counts": {
            split: {program_str(p): n for p, n in per.items()} for split, per in SPLIT_COUNTS.items()
        },
        "unique_inputs": {split: len(s) for split, s in insets.items()},
    }


def write_jsonl(path: Path, items: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(splits, pools, seed: int, file_hashes: dict) -> dict:
    report = validate_splits(splits, pools)
    return {
        "dataset_version": DATASET_VERSION,
        "seed": seed,
        "alphabet": "abcdef",
        "lengths": [4, 5, 6],
        "operations": list(OP_NAMES),
        "train_compositions": [list(p) for p in TRAIN_COMPS],
        "unseen_compositions": [list(p) for p in UNSEEN_COMPS],
        "split_counts": {k: len(v) for k, v in splits.items()},
        "validation": report,
        "file_sha256": file_hashes,
    }
