"""In-distribution state perturbation and assistant-prefix continuation.

The intervention swaps two characters of the intermediate state.  It never
introduces a new symbol, keeps the length and the character set unchanged, and
stays inside the training input domain.  Continuation uses an assistant prefix
inside the chat template, so the model is conditioned on its own response
format rather than on an extra user instruction.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import torch

from .prompts import prompt_text, user_prompt


def modify_state(s: str) -> str:
    """Swap the last two characters (deterministic, in-distribution)."""
    if len(s) < 2:
        raise ValueError("state too short")
    return s[:-2] + s[-1] + s[-2]


def step_prefix(state: str) -> str:
    return f"Step 1: {state}\nAnswer:"


def prefix_ids(tokenizer, item: dict, prefix: str, user_content: str | None = None) -> Tuple[List[int], List[int]]:
    ptext = prompt_text(tokenizer, user_content if user_content is not None else user_prompt(item))
    p_ids = tokenizer(ptext, add_special_tokens=False)["input_ids"]
    x_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    return p_ids, x_ids


def generate_with_prefix(model, tok, items: Sequence[dict], prefixes: Sequence[str],
                         max_new_tokens: int = 24, batch_size: int = 16,
                         user_contents: Sequence[str] | None = None):
    """Generate continuations after an assistant prefix.

    Returns (full_texts, continuations, n_new_tokens).  ``full_texts`` include
    the prefix so that the answer can be parsed as if the model had produced the
    whole assistant message.
    """
    tok.padding_side = "left"
    full_texts: List[str] = []
    continuations: List[str] = []
    counts: List[int] = []
    for start in range(0, len(items), batch_size):
        batch_items = items[start:start + batch_size]
        batch_prefixes = prefixes[start:start + batch_size]
        ucs = (user_contents[start:start + batch_size] if user_contents is not None
               else [None] * len(batch_items))
        seqs = [prefix_ids(tok, it, pf, uc) for it, pf, uc in zip(batch_items, batch_prefixes, ucs)]
        input_ids = [p + x for p, x in seqs]
        max_len = max(len(ids) for ids in input_ids)
        pad_id = tok.pad_token_id
        padded, attn = [], []
        for ids in input_ids:
            pad = max_len - len(ids)
            padded.append([pad_id] * pad + ids)
            attn.append([0] * pad + [1] * len(ids))
        input_tensor = torch.tensor(padded, dtype=torch.long, device=model.device)
        attn_tensor = torch.tensor(attn, dtype=torch.long, device=model.device)
        with torch.inference_mode():
            out = model.generate(
                input_ids=input_tensor,
                attention_mask=attn_tensor,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=pad_id,
                eos_token_id=tok.eos_token_id,
            )
        gen = out[:, input_tensor.shape[1]:]
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        for prefix, text, row in zip(batch_prefixes, texts, gen):
            full_texts.append(prefix + text)
            continuations.append(text)
            counts.append(int((row != tok.pad_token_id).sum()))
    return full_texts, continuations, counts


def generate_standard(model, tok, items: Sequence[dict], max_new_tokens: int = 32,
                      batch_size: int = 16):
    """Generate the full assistant response from the normal prompt."""
    tok.padding_side = "left"
    texts: List[str] = []
    counts: List[int] = []
    for start in range(0, len(items), batch_size):
        batch = items[start:start + batch_size]
        prompts = [prompt_text(tok, user_prompt(it)) for it in batch]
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
        texts.extend(tok.batch_decode(gen, skip_special_tokens=True))
        counts.extend(int((row != tok.pad_token_id).sum()) for row in gen)
    return texts, counts
