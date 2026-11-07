"""Prompt construction, supervised targets, and output parsing."""

from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

SYSTEM = (
    "You are a precise string manipulation assistant. "
    "Apply the operations in the given order and give your final answer."
)

METHODS = ("direct", "steps", "copy")

ANSWER_RE = re.compile(r"Answer\s*:\s*([A-Za-z]+)")
STEP1_RE = re.compile(r"Step\s*1\s*:\s*([A-Za-z]+)")
STEP2_RE = re.compile(r"Step\s*2\s*:\s*([A-Za-z]+)")


def user_prompt(item: dict) -> str:
    return f"Input: {item['input']}\nOperations: {item['program_str']}"


def target_text(item: dict, method: str) -> str:
    if method == "direct":
        return f"Answer: {item['answer']}"
    if method == "steps":
        if len(item["program"]) == 2:
            return f"Step 1: {item['states'][1]}\nAnswer: {item['answer']}"
        return f"Answer: {item['answer']}"
    if method == "copy":
        return f"Copy: {item['input']}\nAnswer: {item['answer']}"
    raise ValueError(method)


def messages_for(item: dict, method: str) -> List[dict]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user_prompt(item)},
        {"role": "assistant", "content": target_text(item, method)},
    ]


def prompt_text(tokenizer, user_content: str) -> str:
    return tokenizer.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_content},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )


def build_training_ids(tokenizer, item: dict, method: str, max_length: int = 256):
    prompt_ids = tokenizer(
        prompt_text(tokenizer, user_prompt(item)), add_special_tokens=False
    )["input_ids"]
    target = target_text(item, method)
    target_ids = tokenizer(
        target + tokenizer.eos_token, add_special_tokens=False
    )["input_ids"]
    input_ids = prompt_ids + target_ids
    labels = [-100] * len(prompt_ids) + list(target_ids)
    if len(input_ids) > max_length:
        # Keep the prompt prefix intact but truncate the remainder. This should
        # never trigger for this dataset (asserted in the data tests).
        raise ValueError(
            f"Example {item['id']} exceeds max_length={max_length}: {len(input_ids)}"
        )
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": [1] * len(input_ids),
        "prompt_len": len(prompt_ids),
        "target_len": len(target_ids),
    }


def parse_final(text: str) -> Tuple[str | None, bool]:
    """Return (answer, parsed_ok). Uses the last 'Answer:' occurrence."""
    matches = ANSWER_RE.findall(text)
    if matches:
        return matches[-1].lower(), True
    # Tolerate a 'Step 2:' continuation when no explicit Answer field appears.
    matches = STEP2_RE.findall(text)
    if matches:
        return matches[-1].lower(), True
    return None, False


def parse_step1(text: str) -> Tuple[str | None, bool]:
    matches = STEP1_RE.findall(text)
    if matches:
        return matches[0].lower(), True
    return None, False


def parse_step2(text: str) -> Tuple[str | None, bool]:
    matches = STEP2_RE.findall(text)
    if matches:
        return matches[-1].lower(), True
    return None, False


def answer_set(s: str) -> bool:
    return all(c in "abcdefx" for c in s)
