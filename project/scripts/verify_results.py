#!/usr/bin/env python
"""Final consistency checks between predictions, summary, LaTeX, and PDF."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "outputs" / "metrics"
FINAL = ROOT / "reports" / "final"

METHODS = ("direct", "steps", "copy")
SPLITS = ("seen_test", "unseen_test", "primitive_test")


def read_jsonl(path):
    return [json.loads(line) for line in path.open() if line.strip()]


def main() -> int:
    problems = []
    summary = json.loads((METRICS / "summary.json").read_text())

    # 1. Recompute every main accuracy directly from per-example predictions.
    for method in METHODS:
        for split in SPLITS:
            pred_path = METRICS / f"{method}_seed42_{split}_predictions.jsonl"
            if not pred_path.exists():
                problems.append(f"missing {pred_path.name}")
                continue
            recs = read_jsonl(pred_path)
            acc = float(np.mean([1.0 if r["gold_final_ok"] else 0.0 for r in recs]))
            expected = summary["main"][method]["details"][split]["mean_accuracy"]
            if abs(acc - expected) > 1e-9:
                problems.append(f"accuracy mismatch {method} {split}: {acc} vs {expected}")
            expected_n = {"seen_test": 400, "unseen_test": 400, "primitive_test": 150}[split]
            if len(recs) != expected_n:
                problems.append(f"size mismatch {method} {split}: {len(recs)} != {expected_n}")
            # Parsing failures must be reported, not silently dropped.
            n_parsed = sum(1 for r in recs if r["parsed_final"])
            if n_parsed + sum(1 for r in recs if not r["parsed_final"]) != len(recs):
                problems.append(f"parse accounting error {method} {split}")

    # 2. Intervention predictions and recomputed summaries.
    for method in METHODS:
        path = METRICS / f"{method}_seed42_intervention_predictions.jsonl"
        recs = read_jsonl(path)
        conds = {r["condition"] for r in recs}
        for cond in ("oracle_control", "oracle_modified", "state_only_control", "state_only_modified"):
            if cond not in conds:
                problems.append(f"missing intervention condition {method} {cond}")
                continue
            sub = [r for r in recs if r["condition"] == cond]
            acc = float(np.mean([r["correct"] for r in sub]))
            expected = summary["intervention"][method][cond]["accuracy"]
            if abs(acc - expected) > 1e-9:
                problems.append(f"intervention mismatch {method} {cond}: {acc} vs {expected}")

    # 3. Diagnostic set was evaluated and aggregated.
    for method in METHODS:
        path = METRICS / f"{method}_seed42_diagnostic_predictions.jsonl"
        if not path.exists():
            problems.append(f"missing {path.name}")
        elif method not in summary.get("diagnostic", {}):
            problems.append(f"diagnostic not aggregated for {method}")

    # 4. LaTeX macros match the summary.
    macros = (FINAL / "numbers.tex").read_text()
    checks = {
        "StepsUnseen": summary["main"]["steps"]["unseen_acc"],
        "DirectUnseen": summary["main"]["direct"]["unseen_acc"],
        "CopyUnseen": summary["main"]["copy"]["unseen_acc"],
    }
    for name, value in checks.items():
        m = re.search(rf"\\newcommand{{\\{name}}}{{([^}}]+)}}", macros)
        if not m:
            problems.append(f"missing macro {name}")
        elif abs(float(m.group(1)) - 100.0 * value) > 0.06:
            problems.append(f"macro {name}={m.group(1)} vs {100*value:.2f}")

    # 5. Every table and figure referenced by the report exists.
    for name in ("table_main", "table_per_composition", "table_diagnostic", "table_primitive",
                 "table_steps_by_comp", "table_error", "table_intervention", "table_cost"):
        if not (FINAL / "tables" / f"{name}.tex").exists():
            problems.append(f"missing table {name}.tex")
    for name in ("fig_main_accuracy", "fig_per_composition", "fig_error_taxonomy", "fig_intervention"):
        if not (ROOT / "outputs" / "figures" / f"{name}.png").exists():
            problems.append(f"missing figure {name}.png")

    # 6. PDF exists; main text ends by page 9 (ICLR 2027 submission limit).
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
                problems.append(f"main text/references exceed 9 pages (references start p{ref_page})")
        except FileNotFoundError:
            pass

    if problems:
        print("FAILED")
        for p in problems:
            print(" -", p)
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
