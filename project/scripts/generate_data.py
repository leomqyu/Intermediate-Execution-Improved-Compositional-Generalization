#!/usr/bin/env python
"""Generate all dataset splits and a manifest with integrity checks."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import DATA_SEED, generate_all, manifest, write_jsonl  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=DATA_SEED)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "processed")
    args = ap.parse_args()

    splits = generate_all(seed=args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, items in splits.items():
        path = args.out / f"{name}.jsonl"
        write_jsonl(path, items)
        hashes[name] = sha256_file(path)
        print(f"{name:16s} {len(items):6d}  {path}")

    man = manifest(splits, seed=args.seed)
    man["file_sha256"] = hashes
    man_path = ROOT / "data" / "manifest.json"
    man_path.write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(f"manifest -> {man_path}")
    if not man["validation"]["ok"]:
        print("VALIDATION FAILED")
        for p in man["validation"]["problems"]:
            print(" -", p)
        raise SystemExit(1)
    print("validation: OK")


if __name__ == "__main__":
    main()
