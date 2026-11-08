"""Static verification of prompt construction, label masking, and parsing."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# The cluster sets HF_HOME to a read-only shared path.  Fall back to a writable
# repository-local cache when the configured cache is unusable.
cache = ROOT / ".cache" / "hf_test"
cache.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(cache)
os.environ["HF_HUB_CACHE"] = str(cache / "hub")
os.environ["HF_HUB_DISABLE_XET"] = "1"

from src.model_utils import load_tokenizer  # noqa: E402
from src.prompts import (  # noqa: E402
    build_training_ids,
    parse_final,
    parse_step1,
    target_text,
)


class TestParsing(unittest.TestCase):
    def test_parse_final(self):
        self.assertEqual(parse_final("Answer: dcbax"), ("dcbax", True))
        self.assertEqual(parse_final("Step 1: dcba\nAnswer: dcbax\n"), ("dcbax", True))
        self.assertEqual(parse_final("Step 2: xdcba"), ("xdcba", True))
        self.assertEqual(parse_final("no answer here")[1], False)

    def test_parse_step1(self):
        self.assertEqual(parse_step1("Step 1: dcba\nAnswer: dcbax"), ("dcba", True))
        self.assertFalse(parse_step1("Answer: dcba")[1])


class TestPromptsAndMasking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = load_tokenizer()

    def _item(self, program, states):
        return {
            "id": "t",
            "input": states[0],
            "program": program,
            "program_str": " -> ".join(program),
            "states": states,
            "answer": states[-1],
        }

    def test_steps_target(self):
        it = self._item(["REVERSE", "APPEND_X"], ["dafc", "cfad", "cfadx"])
        self.assertEqual(target_text(it, "steps"), "Step 1: cfad\nAnswer: cfadx")

    def test_case_round_trip_and_masking(self):
        it = self._item(["REVERSE", "APPEND_X"], ["dafc", "cfad", "cfadx"])
        for method in ("direct", "steps", "copy"):
            ex = build_training_ids(self.tok, it, method)
            n = ex["prompt_len"]
            self.assertEqual(ex["labels"][:n], [-100] * n)
            self.assertTrue(all(x != -100 for x in ex["labels"][n:]))
            decoded = self.tok.decode(ex["input_ids"][n:])
            self.assertTrue(decoded.startswith(target_text(it, method)))
            self.assertTrue(decoded.endswith("<|im_end|>"))
            prompt = self.tok.decode(ex["input_ids"][:n])
            self.assertIn("Input: dafc", prompt)
            self.assertTrue(prompt.rstrip().endswith("assistant"))

    def test_direct_has_no_step(self):
        it = self._item(["APPEND_X", "REVERSE"], ["dafc", "dafcx", "xcfad"])
        self.assertNotIn("Step", target_text(it, "direct"))
        self.assertNotIn("Step", target_text(it, "copy"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
