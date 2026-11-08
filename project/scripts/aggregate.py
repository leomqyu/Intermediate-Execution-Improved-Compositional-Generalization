#!/usr/bin/env python
"""Aggregate real experimental results into tables, JSON, and figures.

All reported numbers are derived directly from the per-example prediction
files written by evaluate.py / intervene.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

METHODS = ("direct", "steps", "copy")
SPLITS = ("seen_test", "unseen_test", "primitive_test")
CONDITIONS = (
    "oracle_control",
    "oracle_modified",
    "state_only_control",
    "state_only_modified",
    "self_control",
    "self_modified",
)


def load_json(path: Path):
    return json.loads(path.read_text())


def load_jsonl(path: Path):
    out = []
    with path.open() as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def bootstrap_ci(values, n_boot=2000, seed=0):
    rng = random.Random(seed)
    n = len(values)
    if n == 0:
        return (None, None)
    means = []
    for _ in range(n_boot):
        s = 0
        for _ in range(n):
            s += values[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    return (means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1])


def seed_dirs():
    out = {}
    for method in METHODS:
        seeds = []
        for p in (ROOT / "checkpoints").glob(f"{method}_seed*"):
            if (p / "DONE.json").exists():
                try:
                    seeds.append(int(p.name.split("seed")[1]))
                except ValueError:
                    pass
        seeds.sort()
        out[method] = seeds
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--require-seeds", type=int, default=1)
    args = ap.parse_args()

    metrics = ROOT / "outputs" / "metrics"
    figures = ROOT / "outputs" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    available = seed_dirs()
    summary = {"seeds": available, "main": {}, "per_composition": {}, "primitive": {},
               "error_decomposition": {}, "intervention": {}, "cost": {}, "diagnostic": {}, "steps_by_comp": {}, "intervention_by_comp": {}}

    # ---------- Main accuracy table ----------
    main_rows = []
    for method in args.methods:
        seeds = available.get(method, [])
        if len(seeds) < args.require_seeds:
            print(f"[warn] skipping {method}: seeds={seeds}")
            continue
        per_split_acc = {}
        for split in SPLITS:
            accs, cis = [], []
            for seed in seeds:
                recs = load_jsonl(metrics / f"{method}_seed{seed}_{split}_predictions.jsonl")
                vals = [1.0 if r["gold_final_ok"] else 0.0 for r in recs]
                accs.append(float(np.mean(vals)))
                cis.append(bootstrap_ci(vals, seed=seed))
            per_split_acc[split] = {
                "mean_accuracy": float(np.mean(accs)),
                "per_seed": accs,
                "bootstrap_ci_per_seed": cis,
                "n": len(recs),
            }
        gap = per_split_acc["seen_test"]["mean_accuracy"] - per_split_acc["unseen_test"]["mean_accuracy"]
        row = {
            "method": method,
            "seeds": seeds,
            "seen_acc": per_split_acc["seen_test"]["mean_accuracy"],
            "unseen_acc": per_split_acc["unseen_test"]["mean_accuracy"],
            "generalization_gap": gap,
            "primitive_acc": per_split_acc["primitive_test"]["mean_accuracy"],
        }
        main_rows.append(row)
        summary["main"][method] = {**row, "details": per_split_acc}

    # ---------- Per-composition table ----------
    comp_rows = []
    for method in args.methods:
        seeds = available.get(method, [])
        if len(seeds) < args.require_seeds:
            continue
        agg = defaultdict(lambda: defaultdict(list))
        for seed in seeds:
            for split in ("seen_test", "unseen_test"):
                for r in load_jsonl(metrics / f"{method}_seed{seed}_{split}_predictions.jsonl"):
                    agg[r["program_str"]][split].append(1.0 if r["gold_final_ok"] else 0.0)
        for prog in sorted(agg):
            vals = agg[prog]
            row = {
                "method": method,
                "composition": prog,
                "seen": float(np.mean(vals["seen_test"])) if vals["seen_test"] else None,
                "unseen": float(np.mean(vals["unseen_test"])) if vals["unseen_test"] else None,
            }
            comp_rows.append(row)
            summary["per_composition"].setdefault(method, {})[prog] = row

    # ---------- Primitive table ----------
    primitive_rows = []
    for method in args.methods:
        seeds = available.get(method, [])
        if len(seeds) < args.require_seeds:
            continue
        by_op = defaultdict(list)
        for seed in seeds:
            for r in load_jsonl(metrics / f"{method}_seed{seed}_primitive_test_predictions.jsonl"):
                by_op[r["program"][0]].append(1.0 if r["gold_final_ok"] else 0.0)
        for op in sorted(by_op):
            row = {"method": method, "op": op, "accuracy": float(np.mean(by_op[op])), "n": len(by_op[op])}
            primitive_rows.append(row)
            summary["primitive"].setdefault(method, {})[op] = row

    # ---------- Error decomposition (Steps model) ----------
    err_rows = []
    for method in args.methods:
        seeds = available.get(method, [])
        if len(seeds) < args.require_seeds:
            continue
        for split in ("seen_test", "unseen_test"):
            all_two = []
            for seed in seeds:
                recs = load_jsonl(metrics / f"{method}_seed{seed}_{split}_predictions.jsonl")
                all_two.extend([r for r in recs if len(r["program"]) == 2])
            if not all_two:
                continue
            n = len(all_two)
            final = float(np.mean([r["gold_final_ok"] for r in all_two]))
            parse_fail = float(np.mean([not r["parsed_final"] for r in all_two]))
            row = {"method": method, "split": split, "n": n, "final": final,
                   "parse_failure": parse_fail}
            if method == "steps":
                s1_ok = [r for r in all_two if r.get("step1_ok")]
                cont = [r for r in all_two if r.get("state_consistent_ok") is not None]
                row.update({
                    "step1_accuracy": float(np.mean([r["step1_ok"] for r in all_two])),
                    "n_step1_correct": len(s1_ok),
                    "final_given_step1_correct": (
                        float(np.mean([r["gold_final_ok"] for r in s1_ok])) if s1_ok else None
                    ),
                    "state_consistent_continuation_accuracy": (
                        float(np.mean([r["state_consistent_ok"] for r in cont])) if cont else None
                    ),
                })
                tax = defaultdict(int)
                for r in all_two:
                    if not r["parsed_final"]:
                        tax["parse_failure"] += 1
                    elif r["gold_final_ok"]:
                        tax["correct"] += 1
                    elif not r["step1_ok"]:
                        tax["step1_error"] += 1
                    elif r["state_consistent_ok"] is False:
                        tax["continuation_error"] += 1
                    else:
                        tax["other"] += 1
                row["taxonomy"] = {k: v / n for k, v in tax.items()}
            err_rows.append(row)
            summary["error_decomposition"].setdefault(method, {})[split] = row

    # ---------- Steps model: decomposition by held-out composition ----------
    if "steps" in args.methods:
        seeds = available.get("steps", [])
        if len(seeds) >= args.require_seeds:
            for prog in ("APPEND_X -> REVERSE", "ROTATE_LEFT -> APPEND_X"):
                rs = []
                for seed in seeds:
                    recs = load_jsonl(metrics / f"steps_seed{seed}_unseen_test_predictions.jsonl")
                    rs.extend([r for r in recs if r["program_str"] == prog and len(r["program"]) == 2])
                if not rs:
                    continue
                s1c = [r for r in rs if r["step1_ok"]]
                summary["steps_by_comp"][prog] = {
                    "n": len(rs),
                    "final": float(np.mean([r["gold_final_ok"] for r in rs])),
                    "step1": float(np.mean([r["step1_ok"] for r in rs])),
                    "final_given_step1": float(np.mean([r["gold_final_ok"] for r in s1c])) if s1c else None,
                    "state_consistent": float(np.mean([r["state_consistent_ok"] for r in rs
                                                       if r["state_consistent_ok"] is not None])),
                }
            # intervention by composition for steps
            int_by_comp = {}
            for seed in seeds:
                path = metrics / f"steps_seed{seed}_intervention_predictions.jsonl"
                if not path.exists():
                    continue
                for r in load_jsonl(path):
                    if r["condition"] not in ("oracle_control", "oracle_modified"):
                        continue
                    key = (r["program_str"], r["condition"])
                    int_by_comp.setdefault(key, []).append(1.0 if r["correct"] else 0.0)
            for (prog, cond), vals in int_by_comp.items():
                summary["intervention_by_comp"].setdefault(prog, {})[cond] = float(np.mean(vals))

    # ---------- Intervention table ----------
    int_rows = []
    for method in args.methods:
        seeds = available.get(method, [])
        if len(seeds) < args.require_seeds:
            continue
        for cond in CONDITIONS:
            per_seed = []
            for seed in seeds:
                path = metrics / f"{method}_seed{seed}_intervention_predictions.jsonl"
                if not path.exists():
                    continue
                recs = [r for r in load_jsonl(path) if r["condition"] == cond]
                if not recs:
                    continue
                ctrl_name = {
                    "oracle_modified": "oracle_control",
                    "state_only_modified": "state_only_control",
                    "self_modified": "self_control",
                }.get(cond)
                changed_rate = None
                if ctrl_name:
                    ctrl_recs = [r for r in load_jsonl(path) if r["condition"] == ctrl_name]
                    ctrl = {r["id"]: r["pred"] for r in ctrl_recs}
                    common = [r for r in recs if r["id"] in ctrl]
                    if common:
                        changed_rate = float(np.mean([r["pred"] != ctrl[r["id"]] for r in common]))
                per_seed.append({
                    "seed": seed,
                    "n": len(recs),
                    "accuracy": float(np.mean([r["correct"] for r in recs])),
                    "changed_rate": changed_rate,
                    "original_answer_rate": float(np.mean([r["matches_original"] for r in recs])),
                })
            if per_seed:
                row = {
                    "method": method,
                    "condition": cond,
                    "accuracy": float(np.mean([x["accuracy"] for x in per_seed])),
                    "original_answer_rate": float(np.mean([x["original_answer_rate"] for x in per_seed])),
                    "output_changed_rate": (
                        float(np.mean([x["changed_rate"] for x in per_seed]))
                        if all(x["changed_rate"] is not None for x in per_seed) else None
                    ),
                    "seeds": [x["seed"] for x in per_seed],
                    "per_seed": per_seed,
                }
                int_rows.append(row)
                summary["intervention"].setdefault(method, {})[cond] = row

    # ---------- Diagnostic: primitive transfer to new input domain ----------
    for method in args.methods:
        seeds = available.get(method, [])
        if len(seeds) < args.require_seeds:
            continue
        conds = {}
        for seed in seeds:
            path = metrics / f"{method}_seed{seed}_diagnostic_predictions.jsonl"
            if not path.exists():
                continue
            recs = load_jsonl(path)
            for cond in ("reverse_plain", "reverse_with_x", "append_rotated"):
                sub = [r for r in recs if cond in r["id"]]
                if sub:
                    conds.setdefault(cond, []).extend([1.0 if r["gold_final_ok"] else 0.0 for r in sub])
        for cond, vals in conds.items():
            summary["diagnostic"].setdefault(method, {})[cond] = {
                "n": len(vals), "accuracy": float(np.mean(vals))
            }

    # ---------- Cost accounting ----------
    cost_rows = []
    for method in args.methods:
        seeds = available.get(method, [])
        if len(seeds) < args.require_seeds:
            continue
        metas = [load_json(ROOT / "checkpoints" / f"{method}_seed{s}" / "train_meta.json") for s in seeds]
        gen = []
        for seed in seeds:
            recs = load_jsonl(metrics / f"{method}_seed{seed}_unseen_test_predictions.jsonl")
            gen.append(float(np.mean([r["generated_tokens"] for r in recs])))
        best = []
        for seed in seeds:
            ckdir = ROOT / "checkpoints" / f"{method}_seed{seed}"
            states = []
            for st in ckdir.glob("checkpoint-*/trainer_state.json"):
                try:
                    sd = json.loads(st.read_text())
                    if sd.get("best_metric") is not None:
                        states.append(sd)
                except Exception:
                    pass
            if states:
                sd = min(states, key=lambda x: x["best_metric"])
                best.append({
                    "best_metric_eval_loss": sd["best_metric"],
                    "best_checkpoint": Path(sd["best_model_checkpoint"]).name if sd.get("best_model_checkpoint") else None,
                })
            else:
                best.append({})
        row = {
            "method": method,
            "seeds": seeds,
            "mean_target_chars": float(np.mean([m["mean_target_chars"] for m in metas])),
            "mean_target_tokens": float(np.mean([m.get("mean_target_tokens", 0) for m in metas])),
            "mean_generated_tokens_unseen": float(np.mean(gen)),
            "train_runtime_s": [m["train_runtime_s"] for m in metas],
            "train_loss": [m["train_loss"] for m in metas],
            "global_step": [m["global_step"] for m in metas],
            "best_checkpoint_info": best,
        }
        cost_rows.append(row)
        summary["cost"][method] = row

    # ---------- Paired bootstrap comparisons ----------
    paired = []
    for split in SPLITS:
        for i, a in enumerate(args.methods):
            for b in args.methods[i + 1:]:
                sa, sb = available.get(a, []), available.get(b, [])
                common = sorted(set(sa) & set(sb))
                if len(common) < args.require_seeds:
                    continue
                diffs = []
                for seed in common:
                    ra = load_jsonl(metrics / f"{a}_seed{seed}_{split}_predictions.jsonl")
                    rb = load_jsonl(metrics / f"{b}_seed{seed}_{split}_predictions.jsonl")
                    da = {r["id"]: int(r["gold_final_ok"]) for r in ra}
                    db = {r["id"]: int(r["gold_final_ok"]) for r in rb}
                    ids = sorted(set(da) & set(db))
                    diffs.append([da[k] - db[k] for k in ids])
                # paired bootstrap averaged over seeds
                rng = random.Random(0)
                boots = []
                for _ in range(2000):
                    vals = []
                    for d in diffs:
                        n_d = len(d)
                        s = 0
                        for _ in range(n_d):
                            s += d[rng.randrange(n_d)]
                        vals.append(s / n_d)
                    boots.append(float(np.mean(vals)))
                boots.sort()
                paired.append({
                    "split": split, "a": a, "b": b,
                    "mean_diff": float(np.mean([np.mean(d) for d in diffs])),
                    "ci95": [boots[50], boots[1949]],
                    "seeds": common,
                })
    summary["paired_comparisons"] = paired

    # ---------- Write outputs ----------
    (metrics / "summary.json").write_text(json.dumps(summary, indent=2))
    for name, rows in (
        ("table_main.csv", main_rows),
        ("table_per_composition.csv", comp_rows),
        ("table_primitive.csv", primitive_rows),
        ("table_error_decomposition.csv", err_rows),
        ("table_intervention.csv", int_rows),
        ("table_cost.csv", cost_rows),
    ):
        keys = sorted({k for r in rows for k in r})
        with (metrics / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()})

    # ---------- Figures ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        methods = [r["method"] for r in main_rows]
        x = np.arange(len(methods))
        fig, ax = plt.subplots(figsize=(6, 3.2))
        seen = [next(r for r in main_rows if r["method"] == m)["seen_acc"] for m in methods]
        unseen = [next(r for r in main_rows if r["method"] == m)["unseen_acc"] for m in methods]
        w = 0.36
        ax.bar(x - w / 2, seen, w, label="Seen")
        ax.bar(x + w / 2, unseen, w, label="Unseen")
        ax.set_xticks(x)
        ax.set_xticklabels(methods)
        ax.set_ylabel("Exact-match accuracy")
        ax.set_ylim(0, 1)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(figures / "fig_main_accuracy.png", dpi=200)
        plt.close(fig)

        # Per-composition accuracy for unseen compositions.
        fig, ax = plt.subplots(figsize=(6, 3.2))
        progs = sorted({r["composition"] for r in comp_rows})
        width = 0.8 / max(1, len(methods))
        for j, m in enumerate(methods):
            vals = []
            for p in progs:
                row = next((r for r in comp_rows if r["method"] == m and r["composition"] == p), None)
                v = row["unseen"] if row and row["unseen"] is not None else row["seen"] if row else 0
                vals.append(v or 0)
            ax.bar(np.arange(len(progs)) + j * width, vals, width, label=m)
        ax.set_xticks(np.arange(len(progs)) + width * (len(methods) - 1) / 2)
        ax.set_xticklabels([p.replace(" -> ", "→") for p in progs], rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("Exact-match accuracy")
        ax.set_ylim(0, 1)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(figures / "fig_per_composition.png", dpi=200)
        plt.close(fig)

        # Error taxonomy for the Steps model.
        steps_err = [r for r in err_rows if r["method"] == "steps" and "taxonomy" in r]
        if steps_err:
            cats = ["correct", "step1_error", "continuation_error", "parse_failure", "other"]
            fig, ax = plt.subplots(figsize=(5.5, 3.0))
            labels = [r["split"] for r in steps_err]
            bottom = np.zeros(len(steps_err))
            for cat in cats:
                vals = np.array([r["taxonomy"].get(cat, 0) for r in steps_err])
                ax.bar(labels, vals, bottom=bottom, label=cat)
                bottom += vals
            ax.set_ylabel("Fraction of two-step examples")
            ax.legend(frameon=False, fontsize=7, ncol=2)
            fig.tight_layout()
            fig.savefig(figures / "fig_error_taxonomy.png", dpi=200)
            plt.close(fig)

        # Intervention accuracies.
        if int_rows:
            conds = ["oracle_control", "oracle_modified", "state_only_control", "state_only_modified"]
            fig, ax = plt.subplots(figsize=(6, 3.2))
            for j, m in enumerate(methods):
                vals = []
                for c in conds:
                    row = next((r for r in int_rows if r["method"] == m and r["condition"] == c), None)
                    vals.append(row["accuracy"] if row else 0)
                ax.bar(np.arange(len(conds)) + j * 0.8 / len(methods), vals, 0.8 / len(methods), label=m)
            ax.set_xticks(np.arange(len(conds)) + 0.4 * (len(methods) - 1) / len(methods))
            ax.set_xticklabels([c.replace("_", "\n") for c in conds], fontsize=8)
            ax.set_ylabel("Accuracy")
            ax.set_ylim(0, 1)
            ax.legend(frameon=False, fontsize=8)
            fig.tight_layout()
            fig.savefig(figures / "fig_intervention.png", dpi=200)
            plt.close(fig)
    except Exception as e:  # pragma: no cover
        print(f"[warn] figure generation failed: {e}")

    write_numbers_tex(summary, ROOT / "reports" / "final" / "numbers.tex")
    write_tables_tex(summary, ROOT / "reports" / "final" / "tables")
    print(json.dumps(summary["main"], indent=2))
    print("wrote", metrics / "summary.json")


def _pct(x):
    return "n/a" if x is None else f"{100.0 * x:.1f}"


def write_numbers_tex(summary, path: Path):
    lines = ["% Auto-generated by project/scripts/aggregate.py; do not edit by hand."]
    cap = {"direct": "Direct", "steps": "Steps", "copy": "Copy"}
    for method, capname in cap.items():
        info = summary["main"].get(method)
        if not info:
            continue
        lines.append(f"\\newcommand{{\\{capname}Seen}}{{{_pct(info['seen_acc'])}}}")
        lines.append(f"\\newcommand{{\\{capname}Unseen}}{{{_pct(info['unseen_acc'])}}}")
        lines.append(f"\\newcommand{{\\{capname}Gap}}{{{_pct(info['generalization_gap'])}}}")
        lines.append(f"\\newcommand{{\\{capname}Prim}}{{{_pct(info['primitive_acc'])}}}")
        lines.append(f"\\newcommand{{\\Row{capname}}}{{{capname} & {_pct(info['seen_acc'])} & {_pct(info['unseen_acc'])} & {_pct(info['generalization_gap'])} & {_pct(info['primitive_acc'])} \\\\}}")
        cost = summary["cost"].get(method, {})
        if cost:
            lines.append(f"\\newcommand{{\\{capname}TargetTokens}}{{{cost.get('mean_target_tokens', 0):.2f}}}")
            lines.append(f"\\newcommand{{\\{capname}GenTokens}}{{{cost.get('mean_generated_tokens_unseen', 0):.2f}}}")
        prim = summary["primitive"].get(method, {})
        for op, short in (("REVERSE", "Rev"), ("APPEND_X", "App"), ("ROTATE_LEFT", "Rot")):
            if op in prim:
                lines.append(f"\\newcommand{{\\{capname}Prim{short}}}{{{_pct(prim[op]['accuracy'])}}}")
        diag = summary.get("diagnostic", {}).get(method, {})
        for cond, short in (("reverse_plain", "RevPlain"), ("reverse_with_x", "RevX"),
                            ("append_rotated", "AppRot")):
            if cond in diag:
                lines.append(f"\\newcommand{{\\{capname}{short}}}{{{_pct(diag[cond]['accuracy'])}}}")
    for split, short in (("seen_test", "Seen"), ("unseen_test", "Unseen")):
        for method, capname in cap.items():
            err = summary["error_decomposition"].get(method, {}).get(split)
            if not err:
                continue
            lines.append(f"\\newcommand{{\\{capname}{short}Final}}{{{_pct(err['final'])}}}")
            if "step1_accuracy" in err:
                lines.append(f"\\newcommand{{\\StepsStepOne{short}}}{{{_pct(err['step1_accuracy'])}}}")
                lines.append(f"\\newcommand{{\\StepsFinalGiven{short}}}{{{_pct(err['final_given_step1_correct'])}}}")
                lines.append(f"\\newcommand{{\\StepsCont{short}}}{{{_pct(err['state_consistent_continuation_accuracy'])}}}")
                for cat, names in (("step1_error", "StepOneErr"), ("continuation_error", "ContErr"),
                                   ("parse_failure", "ParseErr"), ("correct", "Correct")):
                    lines.append(f"\\newcommand{{\\Steps{names}{short}}}{{{_pct(err['taxonomy'].get(cat, 0))}}}")
    for method, capname in cap.items():
        ints = summary["intervention"].get(method, {})
        for cond, names in (("oracle_control", "OracleCtrl"), ("oracle_modified", "OracleMod"),
                            ("state_only_control", "StateCtrl"), ("state_only_modified", "StateMod"),
                            ("self_control", "SelfCtrl"), ("self_modified", "SelfMod")):
            if cond in ints:
                lines.append(f"\\newcommand{{\\{capname}{names}}}{{{_pct(ints[cond]['accuracy'])}}}")
                if "output_changed_rate" in ints[cond] and ints[cond]["output_changed_rate"] is not None:
                    lines.append(f"\\newcommand{{\\{capname}{names}Changed}}{{{_pct(ints[cond]['output_changed_rate'])}}}")
                lines.append(f"\\newcommand{{\\{capname}{names}Orig}}{{{_pct(ints[cond]['original_answer_rate'])}}}")
    for method, capname in cap.items():
        for prog, short in (("APPEND_X -> REVERSE", "AR"), ("ROTATE_LEFT -> APPEND_X", "RLA")):
            row = summary.get("per_composition", {}).get(method, {}).get(prog)
            if row and row.get("unseen") is not None:
                lines.append(f"\\newcommand{{\\{capname}{short}}}{{{_pct(row['unseen'])}}}")
    for prog, short in (("APPEND_X -> REVERSE", "AR"), ("ROTATE_LEFT -> APPEND_X", "RLA")):
        e = summary.get("steps_by_comp", {}).get(prog)
        if e:
            lines.append(f"\\newcommand{{\\Steps{short}Final}}{{{_pct(e['final'])}}}")
            lines.append(f"\\newcommand{{\\Steps{short}StepOne}}{{{_pct(e['step1'])}}}")
            lines.append(f"\\newcommand{{\\Steps{short}FinalGiven}}{{{_pct(e['final_given_step1'])}}}")
            lines.append(f"\\newcommand{{\\Steps{short}Cont}}{{{_pct(e['state_consistent'])}}}")
        ic = summary.get("intervention_by_comp", {}).get(prog, {})
        if ic:
            lines.append(f"\\newcommand{{\\Steps{short}OracleCtrl}}{{{_pct(ic.get('oracle_control'))}}}")
            lines.append(f"\\newcommand{{\\Steps{short}OracleMod}}{{{_pct(ic.get('oracle_modified'))}}}")
    for p in summary["paired_comparisons"]:
        a, b = p["a"].capitalize(), p["b"].capitalize()
        short = {"seen_test": "Seen", "unseen_test": "Unseen", "primitive_test": "Prim"}[p["split"]]
        lo, hi = p["ci95"]
        lines.append(
            f"\\newcommand{{\\Diff{a}{b}{short}}}{{{100*p['mean_diff']:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]}}"
        )
        lines.append(
            f"\\newcommand{{\\Gain{a}{b}{short}}}{{{-100*p['mean_diff']:+.1f} [{-100*hi:+.1f}, {-100*lo:+.1f}]}}"
        )
    path.write_text("\n".join(lines) + "\n")
    print("wrote", path)




def _tex_comp(s):
    return s.replace("_", r"\_").replace(" -> ", r"$\to$")


def _cell(x):
    return "--" if x is None else f"{100.0*x:.1f}"


def write_tables_tex(summary, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    cap = {"direct": "Direct", "steps": "Steps", "copy": "Copy"}
    methods = [m for m in ("direct", "steps", "copy") if m in summary["main"]]

    # Main accuracy table (full float).
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\begin{tabular}{lcccc}", r"\toprule",
             r"Method & Seen acc. & Unseen acc. & Gen. gap & Primitive acc. \\", r"\midrule"]
    def ci(m, split):
        info = summary["main"][m]
        d = info["details"][split]
        lo, hi = d["bootstrap_ci_per_seed"][0]
        return f"{_cell(d['mean_accuracy'])} [{100*lo:.1f}, {100*hi:.1f}]"
    for m in methods:
        info = summary["main"][m]
        lines.append(f"{cap[m]} & {ci(m, 'seen_test')} & {ci(m, 'unseen_test')} & "
                     f"{_cell(info['generalization_gap'])} & {_cell(info['primitive_acc'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Exact-match accuracy (\%) on unseen compositional generalization. "
              r"Gen. gap = seen $-$ unseen. All numbers are measured on the seed-42 run.}",
              r"\label{tab:main}", r"\end{table}"]
    (outdir / "table_main.tex").write_text("\n".join(lines) + "\n")

    # Per-composition table.
    comps = sorted({r["composition"] for rows in summary["per_composition"].values() for r in rows.values()})
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
             r"\begin{tabular}{l" + "cc" * len(methods) + "}", r"\toprule",
             "Composition & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{cap[m]}}}" for m in methods) + r" \\"]
    lines.append(" & " + " & ".join(["seen & unseen"] * len(methods)) + r" \\")
    lines.append(r"\midrule")
    for c in comps:
        cells = []
        for m in methods:
            r = summary["per_composition"].get(m, {}).get(c)
            cells.extend([_cell(r["seen"] if r else None), _cell(r["unseen"] if r else None)])
        lines.append(f"{_tex_comp(c)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Accuracy (\%) by composition. Held-out compositions have no seen-test column.}",
              r"\label{tab:percomp}", r"\end{table}"]
    (outdir / "table_per_composition.tex").write_text("\n".join(lines) + "\n")

    # Primitive table.
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\begin{tabular}{lccc}", r"\toprule",
             r"Method & REVERSE & APPEND\_X & ROTATE\_LEFT \\", r"\midrule"]
    for m in methods:
        prim = summary["primitive"].get(m, {})
        vals = [_cell(prim.get(op, {}).get("accuracy")) for op in ("REVERSE", "APPEND_X", "ROTATE_LEFT")]
        lines.append(f"{cap[m]} & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Primitive-operation exact-match accuracy (\%) on the held-out primitive test.}",
              r"\label{tab:primitive}", r"\end{table}"]
    (outdir / "table_primitive.tex").write_text("\n".join(lines) + "\n")

    # Error decomposition for Steps.
    if "steps" in summary["error_decomposition"]:
        lines = [r"\begin{table}[t]", r"\centering", r"\small",
                 r"\begin{tabular}{lccccccc}", r"\toprule",
                 r"Split & Final & Step 1 & Final$|$S1 ok & State-cons. & S1 err. & Cont. err. & Parse err. \\",
                 r"\midrule"]
        for split, name in (("seen_test", "Seen"), ("unseen_test", "Unseen")):
            e = summary["error_decomposition"]["steps"].get(split)
            if not e:
                continue
            lines.append(
                f"{name} & {_cell(e['final'])} & {_cell(e['step1_accuracy'])} & "
                f"{_cell(e['final_given_step1_correct'])} & "
                f"{_cell(e['state_consistent_continuation_accuracy'])} & "
                f"{_cell(e['taxonomy'].get('step1_error', 0))} & "
                f"{_cell(e['taxonomy'].get('continuation_error', 0))} & "
                f"{_cell(e['taxonomy'].get('parse_failure', 0))} \\\\"
            )
        lines += [r"\bottomrule", r"\end{tabular}",
                  r"\caption{Steps model error decomposition (\%). Final$|$S1 ok is final accuracy "
                  r"conditional on a correct first step; state-cons. is continuation accuracy when the "
                  r"second operation is applied to the model's own predicted first state. S1/Cont./Parse err. are "
                  r"fractions of all two-step examples.}",
                  r"\label{tab:error}", r"\end{table}"]
        (outdir / "table_error.tex").write_text("\n".join(lines) + "\n")

    # Intervention table.
    conds = [("oracle_control", "Oracle state"), ("oracle_modified", "Oracle state perturbed"),
             ("state_only_control", "State-only, correct"), ("state_only_modified", "State-only, perturbed"),
             ("self_control", "Self state"), ("self_modified", "Self state perturbed")]
    methods_i = [m for m in methods if summary["intervention"].get(m)]
    if methods_i:
        lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
                 r"\begin{tabular}{l" + "c" * len(methods_i) + "}", r"\toprule",
                 "Condition & " + " & ".join(cap[m] for m in methods_i) + r" \\", r"\midrule"]
        for key, label in conds:
            vals = []
            for m in methods_i:
                e = summary["intervention"][m].get(key)
                if not e:
                    vals.append("--")
                else:
                    s = f"{100*e['accuracy']:.1f}"
                    if e.get("output_changed_rate") is not None:
                        s += f" ({100*e['output_changed_rate']:.0f})"
                    vals.append(s)
            lines.append(f"{label} & " + " & ".join(vals) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}",
                  r"\caption{Textual intermediate-state intervention accuracy (\%). For perturbed "
                  r"conditions, parentheses show the percentage of outputs that changed relative to the "
                  r"unperturbed control. Entries are omitted when a condition does not apply.}",
                  r"\label{tab:intervention}", r"\end{table}"]
        (outdir / "table_intervention.tex").write_text("\n".join(lines) + "\n")

    # Steps by-composition decomposition table.
    if summary.get("steps_by_comp"):
        lines = [r"\begin{table}[t]", r"\centering", r"\small",
                 r"\begin{tabular}{lccccc}", r"\toprule",
                 r"Held-out composition & Final & Step 1 & Final$|$S1 & State-cons. & Oracle mod. \\",
                 r"\midrule"]
        for prog, short in (("APPEND_X -> REVERSE", "AR"), ("ROTATE_LEFT -> APPEND_X", "RLA")):
            e = summary["steps_by_comp"].get(prog)
            if not e:
                continue
            mod = summary.get("intervention_by_comp", {}).get(prog, {}).get("oracle_modified")
            lines.append(f"{_tex_comp(prog)} & {_cell(e['final'])} & {_cell(e['step1'])} & "
                         f"{_cell(e['final_given_step1'])} & {_cell(e['state_consistent'])} & "
                         f"{_cell(mod)} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}",
                  r"\caption{Steps model decomposition by held-out composition (\%). Oracle mod.~is "
                  r"state-consistent accuracy when the oracle first state is perturbed.}",
                  r"\label{tab:stepscomp}", r"\end{table}"]
        (outdir / "table_steps_by_comp.tex").write_text("\n".join(lines) + "\n")

    # Diagnostic table.
    if summary.get("diagnostic"):
        dm = [m for m in methods if m in summary["diagnostic"]]
        dconds = [("reverse_plain", "REVERSE, a--f input"),
                  ("reverse_with_x", "REVERSE, input contains x"),
                  ("append_rotated", "APPEND\\_X, rotated input")]
        lines = [r"\begin{table}[t]", r"\centering", r"\small",
                 r"\begin{tabular}{l" + "c" * len(dm) + "}", r"\toprule",
                 "Diagnostic condition & " + " & ".join(cap[m] for m in dm) + r" \\", r"\midrule"]
        for key, label in dconds:
            vals = []
            for m in dm:
                e = summary["diagnostic"][m].get(key)
                vals.append(_cell(e["accuracy"]) if e else "--")
            lines.append(f"{label} & " + " & ".join(vals) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}",
                  r"\caption{Supplementary diagnostic (\%): primitive transfer when the input domain changes. "
                  r"The main held-out composition APPEND\_X$\\to$REVERSE requires applying REVERSE to a string "
                  r"that contains x, which never happens in training.}",
                  r"\label{tab:diagnostic}", r"\end{table}"]
        (outdir / "table_diagnostic.tex").write_text("\n".join(lines) + "\n")

    # Cost table.
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\begin{tabular}{lcccc}", r"\toprule",
             r"Method & Target tokens & Generated tokens & Train time (s) & Best val loss \\", r"\midrule"]
    for m in methods:
        c = summary["cost"].get(m, {})
        best = c.get("best_checkpoint_info", [{}])
        bestloss = best[0].get("best_metric_eval_loss") if best and best[0] else None
        lines.append(
            f"{cap[m]} & {c.get('mean_target_tokens', 0):.2f} & "
            f"{c.get('mean_generated_tokens_unseen', 0):.2f} & "
            f"{c.get('train_runtime_s', [0])[0]:.0f} & "
            f"{'--' if bestloss is None else f'{bestloss:.4f}'} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Compute and output-length accounting. Target and generated token counts are "
              r"means per example; training uses the same 3{,}600 examples for every method.}",
              r"\label{tab:cost}", r"\end{table}"]
    (outdir / "table_cost.tex").write_text("\n".join(lines) + "\n")
    print("wrote LaTeX tables to", outdir)


if __name__ == "__main__":
    main()
