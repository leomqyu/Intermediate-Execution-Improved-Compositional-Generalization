#!/usr/bin/env python
"""Supplementary diagnostic: does a primitive transfer to a new input domain?

The main held-out composition APPEND_X -> REVERSE applies REVERSE to a string
that contains the symbol x.  In training, REVERSE is only ever applied to
strings over a-f.  This diagnostic isolates that domain shift without changing
the main test sets.  It is an analysis experiment, not a replacement test.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import DATA_SEED, all_candidate_strings, write_jsonl  # noqa: E402
from src.ops import apply_op, execute  # noqa: E402


def make_item(split: str, cond: str, i: int, s: str, program):
    states = execute(s, program)
    return {
        "id": f"diagnostic::{cond}::{i:04d}",
        "split": split,
        "input": s,
        "program": list(program),
        "program_str": " -> ".join(program),
        "category": "primitive",
        "heldout": False,
        "states": states,
        "answer": states[-1],
        "diagnostic_condition": cond,
    }


def main():
    seed = DATA_SEED
    candidates = all_candidate_strings()
    random.Random(f"{seed}:diagnostic").shuffle(candidates)
    n = 50
    items = []
    i = 0
    for s in candidates:
        if len(items) >= n * 4:
            break
        # REVERSE on an ordinary a-f string (fully in-distribution primitive).
        if len([x for x in items if x["diagnostic_condition"] == "reverse_plain"]) < n:
            items.append(make_item("diagnostic", "reverse_plain", i, s, ("REVERSE",)))
            i += 1
            continue
        # REVERSE on a string that ends in x (new input domain for REVERSE).
        if len([x for x in items if x["diagnostic_condition"] == "reverse_with_x"]) < n:
            items.append(make_item("diagnostic", "reverse_with_x", i, s + "x", ("REVERSE",)))
            i += 1
            continue
        # APPEND_X on a rotated string (familiar domain, shifted content).
        if len([x for x in items if x["diagnostic_condition"] == "append_rotated"]) < n:
            rot = apply_op("ROTATE_LEFT", s)
            items.append(make_item("diagnostic", "append_rotated", i, rot, ("APPEND_X",)))
            i += 1
            continue
        break
    out = ROOT / "data" / "processed" / "diagnostic.jsonl"
    write_jsonl(out, items)
    counts = {}
    for it in items:
        counts[it["diagnostic_condition"]] = counts.get(it["diagnostic_condition"], 0) + 1
    h = hashlib.sha256(out.read_bytes()).hexdigest()
    man = {
        "purpose": "supplementary primitive-domain diagnostic; not used for training or model selection",
        "seed": seed,
        "path": str(out.relative_to(ROOT)),
        "n": len(items),
        "counts": counts,
        "sha256": h,
    }
    (ROOT / "data" / "diagnostic_manifest.json").write_text(json.dumps(man, indent=2))
    print(json.dumps(man, indent=2))


if __name__ == "__main__":
    main()
