"""Static verification of data generation, ordering, and answer execution."""

from __future__ import annotations

import itertools
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import (  # noqa: E402
    DATA_SEED,
    SPLIT_COUNTS,
    all_candidate_strings,
    generate_all,
    is_valid_two_op,
    manifest,
)
from src.ops import (  # noqa: E402
    ALL_COMPS,
    OP_NAMES,
    UNSEEN_COMPS,
    apply_op,
    execute,
    final_answer,
    reversed_program,
)


class TestOps(unittest.TestCase):
    def test_reverse(self):
        self.assertEqual(apply_op("REVERSE", "abcd"), "dcba")

    def test_append(self):
        self.assertEqual(apply_op("APPEND_X", "abcd"), "abcdx")

    def test_rotate(self):
        self.assertEqual(apply_op("ROTATE_LEFT", "abcd"), "bcda")

    def test_order_matters_for_all_pairs(self):
        for comp in ALL_COMPS:
            rev = reversed_program(comp)
            for s in all_candidate_strings()[:200]:
                if len(set(s)) != len(s):
                    continue
                if not is_valid_two_op(s, comp):
                    continue
                self.assertNotEqual(
                    final_answer(s, comp),
                    final_answer(s, rev),
                    msg=f"order-insensitive pair {comp} on {s}",
                )


class TestData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits = generate_all(seed=DATA_SEED)
        cls.report = manifest(cls.splits, seed=DATA_SEED)

    def test_validation_ok(self):
        self.assertTrue(self.report["validation"]["ok"], self.report["validation"]["problems"])

    def test_expected_counts(self):
        for split, per_prog in SPLIT_COUNTS.items():
            self.assertEqual(len(self.splits[split]), sum(per_prog.values()))

    def test_heldout_absent_from_train_val_seen(self):
        for comp in UNSEEN_COMPS:
            for split in ("train", "val", "seen_test"):
                self.assertFalse(
                    any(tuple(it["program"]) == comp for it in self.splits[split]),
                    msg=f"{comp} leaked into {split}",
                )

    def test_no_exact_duplicates(self):
        pairs = set()
        for items in self.splits.values():
            for it in items:
                key = (it["input"], tuple(it["program"]))
                self.assertNotIn(key, pairs)
                pairs.add(key)

    def test_all_programs_have_both_steps_in_train(self):
        progs = {tuple(it["program"]) for it in self.splits["train"]}
        two = [p for p in progs if len(p) == 2]
        for op in OP_NAMES:
            self.assertIn(op, {p[0] for p in two})
            self.assertIn(op, {p[1] for p in two})

    def test_reference_executor(self):
        for items in self.splits.values():
            for it in items:
                states = execute(it["input"], it["program"])
                self.assertEqual(states, it["states"])
                self.assertEqual(states[-1], it["answer"])

    def test_answers_in_alphabet(self):
        for items in self.splits.values():
            for it in items:
                self.assertTrue(set(it["answer"]) <= set("abcdefx"), it["answer"])

    def test_inputs_have_unique_characters(self):
        for items in self.splits.values():
            for it in items:
                self.assertEqual(len(set(it["input"])), len(it["input"]))

    def test_determinism(self):
        again = generate_all(seed=DATA_SEED)
        for split in self.splits:
            self.assertEqual(self.splits[split], again[split])

    def test_every_example_discriminative(self):
        for items in self.splits.values():
            for it in items:
                if len(it["program"]) != 2:
                    continue
                s, p = it["input"], tuple(it["program"])
                self.assertTrue(is_valid_two_op(s, p), it["id"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
