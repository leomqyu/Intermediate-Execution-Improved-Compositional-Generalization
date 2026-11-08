"""Static verification of in-distribution intervention and assistant prefixes."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

cache = ROOT / ".cache" / "hf_test"
cache.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(cache)
os.environ["HF_HUB_CACHE"] = str(cache / "hub")
os.environ["HF_HUB_DISABLE_XET"] = "1"

from src.data_v2 import DATA_SEED, generate_all  # noqa: E402
from src.intervention_v2 import modify_state, prefix_ids, step_prefix  # noqa: E402
from src.model_utils import load_tokenizer  # noqa: E402
from src.ops_v2 import apply_op  # noqa: E402


class TestModification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        splits, _ = generate_all(seed=DATA_SEED)
        cls.items = splits["intervention"]

    def test_in_distribution_and_expected_change(self):
        for it in self.items:
            s1 = it["states"][1]
            mod = modify_state(s1)
            self.assertEqual(len(mod), len(s1))
            self.assertEqual(sorted(mod), sorted(s1))
            self.assertEqual(len(set(mod)), len(mod))
            self.assertNotEqual(mod, s1)
            self.assertTrue(set(mod) <= set("abcdef"))
            self.assertEqual(mod, modify_state(s1))  # deterministic
            rem = it["program"][1]
            self.assertNotEqual(apply_op(rem, mod), apply_op(rem, s1))

    def test_all_characters_preserved(self):
        for it in self.items:
            mod = modify_state(it["states"][1])
            self.assertEqual(sorted(mod), sorted(it["states"][1]))


class TestAssistantPrefix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = load_tokenizer()
        splits, _ = generate_all(seed=DATA_SEED)
        cls.items = splits["intervention"][:5]

    def test_prefix_is_in_assistant_message(self):
        for it in self.items:
            prefix = step_prefix(it["states"][1])
            p_ids, x_ids = prefix_ids(self.tok, it, prefix)
            prompt = self.tok.decode(p_ids)
            self.assertTrue(prompt.rstrip().endswith("assistant"))
            self.assertEqual(self.tok.decode(x_ids), prefix)
            self.assertNotIn("<|im_end|>", prefix)
            full = self.tok.decode(p_ids + x_ids)
            self.assertTrue(full.endswith(prefix))

    def test_control_and_modified_prefixes_match_outside_state(self):
        for it in self.items:
            a = step_prefix(it["states"][1])
            b = step_prefix(modify_state(it["states"][1]))
            self.assertEqual(a.replace(it["states"][1], "<STATE>"),
                             b.replace(modify_state(it["states"][1]), "<STATE>"))
            self.assertEqual(a.count("\n"), b.count("\n"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
