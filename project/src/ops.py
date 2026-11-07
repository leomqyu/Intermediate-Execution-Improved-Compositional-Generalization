"""Deterministic string operations used by the DATA8014 project.

The three primitives are intentionally simple and deterministic:

    REVERSE(s)      -> s[::-1]
    APPEND_X(s)     -> s + "x"
    ROTATE_LEFT(s)  -> s[1:] + s[:1]   (empty string maps to empty string)

A program is a tuple/list of operation names applied left to right.
"""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

OP_NAMES: Tuple[str, ...] = ("REVERSE", "APPEND_X", "ROTATE_LEFT")

TRAIN_COMPS: Tuple[Tuple[str, str], ...] = (
    ("REVERSE", "APPEND_X"),
    ("REVERSE", "ROTATE_LEFT"),
    ("APPEND_X", "ROTATE_LEFT"),
    ("ROTATE_LEFT", "REVERSE"),
)

UNSEEN_COMPS: Tuple[Tuple[str, str], ...] = (
    ("APPEND_X", "REVERSE"),
    ("ROTATE_LEFT", "APPEND_X"),
)

ALL_COMPS: Tuple[Tuple[str, str], ...] = TRAIN_COMPS + UNSEEN_COMPS


def reverse(s: str) -> str:
    return s[::-1]


def append_x(s: str) -> str:
    return s + "x"


def rotate_left(s: str) -> str:
    if not s:
        return s
    return s[1:] + s[0]


_OP_FUNCS = {
    "REVERSE": reverse,
    "APPEND_X": append_x,
    "ROTATE_LEFT": rotate_left,
}


def apply_op(op: str, s: str) -> str:
    if op not in _OP_FUNCS:
        raise ValueError(f"Unknown operation: {op}")
    return _OP_FUNCS[op](s)


def is_op(op: str) -> bool:
    return op in _OP_FUNCS


def execute(s: str, program: Sequence[str]) -> List[str]:
    """Return the full state trajectory [input, state_after_1, ..., final]."""
    states = [s]
    cur = s
    for op in program:
        cur = apply_op(op, cur)
        states.append(cur)
    return states


def final_answer(s: str, program: Sequence[str]) -> str:
    states = execute(s, program)
    return states[-1]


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
