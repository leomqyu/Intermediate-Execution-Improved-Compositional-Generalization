"""Permutation-only string operations for the corrected v2 experiment.

All three primitives are bijections on strings and preserve both length and the
multiset of characters.  No operation introduces a new symbol, so the input
character domain is identical in training and test.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

OP_NAMES: Tuple[str, ...] = ("REVERSE", "ROTATE_LEFT", "SWAP_FIRST_TWO")

TRAIN_COMPS: Tuple[Tuple[str, str], ...] = (
    ("REVERSE", "SWAP_FIRST_TWO"),
    ("REVERSE", "ROTATE_LEFT"),
    ("SWAP_FIRST_TWO", "ROTATE_LEFT"),
    ("ROTATE_LEFT", "REVERSE"),
)

UNSEEN_COMPS: Tuple[Tuple[str, str], ...] = (
    ("SWAP_FIRST_TWO", "REVERSE"),
    ("ROTATE_LEFT", "SWAP_FIRST_TWO"),
)

ALL_COMPS: Tuple[Tuple[str, str], ...] = TRAIN_COMPS + UNSEEN_COMPS


def reverse(s: str) -> str:
    return s[::-1]


def rotate_left(s: str) -> str:
    if not s:
        return s
    return s[1:] + s[0]


def swap_first_two(s: str) -> str:
    if len(s) < 2:
        return s
    return s[1] + s[0] + s[2:]


_OP_FUNCS = {
    "REVERSE": reverse,
    "ROTATE_LEFT": rotate_left,
    "SWAP_FIRST_TWO": swap_first_two,
}


def apply_op(op: str, s: str) -> str:
    if op not in _OP_FUNCS:
        raise ValueError(f"Unknown operation: {op}")
    return _OP_FUNCS[op](s)


def is_op(op: str) -> bool:
    return op in _OP_FUNCS


def execute(s: str, program: Sequence[str]) -> List[str]:
    states = [s]
    cur = s
    for op in program:
        cur = apply_op(op, cur)
        states.append(cur)
    return states


def final_answer(s: str, program: Sequence[str]) -> str:
    return execute(s, program)[-1]


def program_str(program: Sequence[str]) -> str:
    return " -> ".join(program)


def parse_program(text: str) -> Tuple[str, ...]:
    parts = [p.strip().upper() for p in text.replace("→", "->").split("->")]
    parts = [p for p in parts if p]
    if not all(is_op(p) for p in parts):
        raise ValueError(f"Invalid program: {text!r}")
    return tuple(parts)


def reversed_program(program: Sequence[str]) -> Tuple[str, ...]:
    return tuple(reversed(tuple(program)))
