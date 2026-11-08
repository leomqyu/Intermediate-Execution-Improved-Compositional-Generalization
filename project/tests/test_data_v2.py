"""Static verification of the corrected clean-permutation-v2 dataset."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_v2 import (  # noqa: E402
    DATA_SEED,
    DATASET_VERSION,
    POOL_SIZES,
    SPLIT_COUNTS,
    build_input_pools,
    generate_all,
    input_sets,
    is_valid_two_op,
    validate_splits,
)
from src.ops_v2 import (  # noqa: E402
    ALL_COMPS,
    OP_NAMES,
    UNSEEN_COMPS,
    apply_op,
    execute,
    final_answer,
    reversed_program,
)


class TestOpsV2(unittest.TestCase):
    def test_primitives(self):
        self.assertEqual(apply_op("REVERSE", "abcd"), "dcba")
        self.assertEqual(apply_op("ROTATE_LEFT", "abcd"), "bcda")
        self.assertEqual(apply_op("SWAP_FIRST_TWO", "abcd"), "bacd")

    def test_permutation_property(self):
        for op in OP_NAMES:
            for s in ("abcd", "abcdef", "fcaeb"):
                out = apply_op(op, s)
                self.assertEqual(sorted(out), sorted(s))
                self.assertEqual(len(out), len(s))

    def test_order_matters(self):
        for comp in ALL_COMPS:
            rev = reversed_program(comp)
            checked = 0
            for s in ("abcd", "acfbde", "fcaeb", "bdface"):
                if not is_valid_two_op(s, comp):
                    continue
                self.assertNotEqual(final_answer(s, comp), final_answer(s, rev))
                checked += 1
            self.assertGreater(checked, 0, msg=str(comp))


class TestDataV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pools = build_input_pools(seed=DATA_SEED)
        cls.splits, _ = generate_all(seed=DATA_SEED)
        cls.report = validate_splits(cls.splits, cls.pools)

    def test_version(self):
        self.assertEqual(DATASET_VERSION, "clean-permutation-v2")

    def test_validation_ok(self):
        self.assertTrue(self.report["ok"], self.report["problems"])

    def test_expected_counts(self):
        for split, per_prog in SPLIT_COUNTS.items():
            self.assertEqual(len(self.splits[split]), sum(per_prog.values()))

    def test_inputs_disjoint_across_splits(self):
        sets = input_sets(self.splits)
        names = list(sets)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                self.assertFalse(sets[a] & sets[b], msg=f"{a} and {b} share inputs")

    def test_pool_sizes(self):
        for split, n in POOL_SIZES.items():
            self.assertEqual(len(self.pools[split]), n)

    def test_input_domain(self):
        for items in self.splits.values():
            for it in items:
                s = it["input"]
                self.assertTrue(4 <= len(s) <= 6)
                self.assertEqual(len(set(s)), len(s))
                self.assertTrue(set(s) <= set("abcdef"))

    def test_permutation_states(self):
        for items in self.splits.values():
            for it in items:
                for st in it["states"]:
                    self.assertEqual(sorted(st), sorted(it["input"]))

    def test_heldout_absent_from_train_val_seen(self):
        for comp in UNSEEN_COMPS:
            for split in ("train", "val", "seen_test"):
                self.assertFalse(any(tuple(it["program"]) == comp for it in self.splits[split]))

    def test_heldout_present_in_unseen(self):
        for comp in UNSEEN_COMPS:
            self.assertTrue(any(tuple(it["program"]) == comp for it in self.splits["unseen_test"]))

    def test_all_ops_both_positions_in_train(self):
        progs = {tuple(it["program"]) for it in self.splits["train"]}
        two = [p for p in progs if len(p) == 2]
        for op in OP_NAMES:
            self.assertIn(op, {p[0] for p in two})
            self.assertIn(op, {p[1] for p in two})
            self.assertIn((op,), progs)

    def test_reference_executor(self):
        for items in self.splits.values():
            for it in items:
                states = execute(it["input"], it["program"])
                self.assertEqual(states, it["states"])
                self.assertEqual(states[-1], it["answer"])

    def test_no_duplicate_pairs(self):
        pairs = set()
        for items in self.splits.values():
            for it in items:
                key = (it["input"], tuple(it["program"]))
                self.assertNotIn(key, pairs)
                pairs.add(key)

    def test_every_two_op_is_discriminative(self):
        for items in self.splits.values():
            for it in items:
                if len(it["program"]) == 2:
                    self.assertTrue(is_valid_two_op(it["input"], tuple(it["program"])), it["id"])

    def test_length_distributions_match(self):
        means = self.report["length_means"]
        self.assertLessEqual(max(means.values()) - min(means.values()), 0.02)

    def test_determinism(self):
        again, _ = generate_all(seed=DATA_SEED)
        for split in self.splits:
            self.assertEqual(self.splits[split], again[split])


if __name__ == "__main__":
    unittest.main(verbosity=2)
