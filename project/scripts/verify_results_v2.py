#!/usr/bin/env python
"""Final consistency checks for the corrected v2 experiment."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "v2_clean"
METRICS = EXP / "metrics"
CKPT = ROOT / "checkpoints" / "v2_clean"
FINAL = ROOT / "reports" / "final"
V1 = ROOT / "experiments" / "v1_original"
METHODS = ("direct", "steps", "copy")
SPLITS = ("seen_test", "unseen_test", "primitive_test")


def read_jsonl(p):
    return [json.loads(line) for line in p.open() if line.strip()]


def main() -> int:
    problems = []
    summary = json.loads((METRICS / "summary.json").read_text())

    manifest = json.loads((ROOT / "data" / "clean-permutation-v2" / "manifest.json").read_text())
    if manifest.get("dataset_version") != "clean-permutation-v2":
        problems.append("wrong dataset version")
    if not manifest.get("validation", {}).get("ok"):
        problems.append("v2 data validation failed")
    overlap = manifest["validation"]["input_overlap"]
    for a in overlap:
        for b, n in overlap[a].items():
            if a != b and n:
                problems.append(f"input overlap {a}/{b}: {n}")

    for m in METHODS:
        done = CKPT / f"{m}_seed42" / "DONE.json"
        meta_path = CKPT / f"{m}_seed42" / "train_meta.json"
        if not done.exists():
            problems.append(f"missing DONE for {m}")
        if not meta_path.exists():
            problems.append(f"missing train_meta for {m}")
        else:
            meta = json.loads(meta_path.read_text())
            if meta.get("dataset_version") != "clean-permutation-v2":
                problems.append(f"{m} trained on wrong dataset version")
        for split in SPLITS:
            path = METRICS / f"{m}_seed42_{split}_predictions.jsonl"
            if not path.exists():
                problems.append(f"missing {path.name}")
                continue
            recs = read_jsonl(path)
            acc = float(np.mean([1.0 if r["gold_final_ok"] else 0.0 for r in recs]))
            expected = summary["main"][m]["details"][split]["mean"]
            if abs(acc - expected) > 1e-9:
                problems.append(f"accuracy mismatch {m} {split}: {acc} vs {expected}")
            expected_n = {"seen_test": 400, "unseen_test": 400, "primitive_test": 150}[split]
            if len(recs) != expected_n:
                problems.append(f"size mismatch {m} {split}: {len(recs)}")

    # Steps error decomposition recomputation.
    for split in ("seen_test", "unseen_test"):
        recs = [r for r in read_jsonl(METRICS / f"steps_seed42_{split}_predictions.jsonl")
                if len(r["program"]) == 2]
        e = summary["error_decomposition"][split]
        if abs(np.mean([r["step1_ok"] for r in recs]) - e["step1"]) > 1e-9:
            problems.append(f"step1 mismatch {split}")
        if abs(np.mean([r["gold_final_ok"] for r in recs]) - e["final"]) > 1e-9:
            problems.append(f"final mismatch {split}")

    # Intervention recomputation.
    for m in METHODS:
        path = METRICS / f"{m}_seed42_intervention_predictions.jsonl"
        if not path.exists():
            problems.append(f"missing intervention predictions for {m}")
            continue
        recs = read_jsonl(path)
        for cond in ("oracle_control", "oracle_modified", "state_only_control", "state_only_modified"):
            sub = [r for r in recs if r["condition"] == cond]
            if not sub:
                problems.append(f"missing condition {m}/{cond}")
                continue
            acc = float(np.mean([r["correct"] for r in sub]))
            exp = summary["intervention"][m][cond]["accuracy"]
            if abs(acc - exp) > 1e-9:
                problems.append(f"intervention mismatch {m}/{cond}: {acc} vs {exp}")
            if cond in ("oracle_modified", "state_only_modified"):
                ctrl_name = cond.replace("_modified", "_control")
                ctrl = {r["id"]: r["pred"] for r in recs if r["condition"] == ctrl_name}
                changed = float(np.mean([r["pred"] != ctrl[r["id"]] for r in sub if r["id"] in ctrl]))
                exp_changed = summary["intervention"][m][cond]["output_changed_rate"]
                if exp_changed is not None and abs(changed - exp_changed) > 1e-9:
                    problems.append(f"changed-rate mismatch {m}/{cond}: {changed} vs {exp_changed}")

    # Macros match summary.
    macros = (FINAL / "numbers.tex").read_text()
    checks = {
        "DirectUnseen": summary["main"]["direct"]["unseen"],
        "StepsUnseen": summary["main"]["steps"]["unseen"],
        "CopyUnseen": summary["main"]["copy"]["unseen"],
        "StepsSR": summary["per_composition"]["steps"]["SWAP_FIRST_TWO -> REVERSE"]["unseen"],
        "StepsRLS": summary["per_composition"]["steps"]["ROTATE_LEFT -> SWAP_FIRST_TWO"]["unseen"],
    }
    for name, value in checks.items():
        m = re.search(rf"\\newcommand{{\\{name}}}{{([^}}]+)}}", macros)
        if not m:
            problems.append(f"missing macro {name}")
        elif abs(float(m.group(1)) - 100.0 * value) > 0.06:
            problems.append(f"macro {name}={m.group(1)} vs {100*value:.2f}")
    for name in ("table_main", "table_per_composition", "table_primitive", "table_steps_summary",
                 "table_intervention", "table_intervention_by_comp", "table_cost"):
        if not (FINAL / "tables" / f"{name}.tex").exists():
            problems.append(f"missing table {name}.tex")
    for name in ("fig_main_accuracy", "fig_heldout_compositions", "fig_error_taxonomy", "fig_intervention"):
        if not (EXP / "figures" / f"{name}.png").exists():
            problems.append(f"missing figure {name}.png")

    # v1 archive must remain intact.
    for rel in ("metrics/summary.json", "report/report.pdf", "environment.txt"):
        if not (V1 / rel).exists():
            problems.append(f"missing v1 archive {rel}")

    # PDF and page limit.
    pdf = FINAL / "report.pdf"
    if not pdf.exists():
        problems.append("missing report.pdf")
    else:
        try:
            info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True, check=True)
            pages = int(re.search(r"Pages:\s+(\d+)", info.stdout).group(1))
            ref_page = None
            for i in range(1, pages + 1):
                txt = subprocess.run(["pdftotext", "-f", str(i), "-l", str(i), str(pdf), "-"],
                                     capture_output=True, text=True).stdout
                if "references" in txt.lower():
                    ref_page = i
                    break
            if ref_page is None or ref_page > 9:
                problems.append(f"main text exceeds 9 pages (references start p{ref_page})")
        except FileNotFoundError:
            pass

    if problems:
        print("FAILED")
        for p in problems:
            print(" -", p)
        return 1
    print("ALL V2 CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
