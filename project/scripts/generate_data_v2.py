#!/usr/bin/env python
"""Generate the corrected clean-permutation-v2 dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_v2 import (  # noqa: E402
    DATA_SEED,
    build_manifest,
    generate_all,
    sha256_file,
    write_jsonl,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=DATA_SEED)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "clean-permutation-v2")
    args = ap.parse_args()

    splits, pools = generate_all(seed=args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, items in splits.items():
        path = args.out / f"{name}.jsonl"
        write_jsonl(path, items)
        hashes[name] = sha256_file(path)
        print(f"{name:16s} {len(items):6d}  {path}")

    man = build_manifest(splits, pools, seed=args.seed, file_hashes=hashes)
    man_path = args.out / "manifest.json"
    man_path.write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(f"manifest -> {man_path}")
    if not man["validation"]["ok"]:
        print("VALIDATION FAILED")
        for p in man["validation"]["problems"]:
            print(" -", p)
        raise SystemExit(1)
    print("validation: OK")
    print(json.dumps({
        "split_counts": man["split_counts"],
        "input_pool_sizes": man["validation"]["input_pool_sizes"],
        "length_means": man["validation"]["length_means"],
    }, indent=2))


if __name__ == "__main__":
    main()
