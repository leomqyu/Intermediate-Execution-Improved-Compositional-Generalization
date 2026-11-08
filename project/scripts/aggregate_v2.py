#!/usr/bin/env python
"""Aggregate the corrected v2 clean-permutation experiment.

Reads per-example predictions from an explicit experiment directory and writes
metrics, figures, LaTeX tables, and LaTeX number macros for the final report.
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
METHODS = ("direct", "steps", "copy")
CAP = {"direct": "Direct", "steps": "Steps", "copy": "Copy"}
SPLITS = ("seen_test", "unseen_test", "primitive_test")
HELDOUT = ("SWAP_FIRST_TWO -> REVERSE", "ROTATE_LEFT -> SWAP_FIRST_TWO")
SHORT = {"SWAP_FIRST_TWO -> REVERSE": "SR", "ROTATE_LEFT -> SWAP_FIRST_TWO": "RLS"}
CONDS = ("oracle_control", "oracle_modified", "state_only_control", "state_only_modified",
         "self_control", "self_modified")
CTRL = {"oracle_modified": "oracle_control", "state_only_modified": "state_only_control",
        "self_modified": "self_control"}


def load_jsonl(p: Path):
    return [json.loads(line) for line in p.open() if line.strip()]


def load_json(p: Path):
    return json.loads(p.read_text())


def boot_ci(vals, n_boot=2000, seed=0):
    rng = random.Random(seed)
    n = len(vals)
    if n == 0:
        return (None, None)
    means = []
    for _ in range(n_boot):
        s = 0
        for _ in range(n):
            s += vals[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    return (means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1])


def pct(x):
    return "n/a" if x is None else f"{100*x:.1f}"


def cell(x):
    return "--" if x is None else f"{100*x:.1f}"


def texcomp(s):
    return s.replace("_", r"\_").replace(" -> ", r"$\to$")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment-dir", type=Path,
                    default=ROOT / "experiments" / "v2_clean")
    ap.add_argument("--checkpoint-dir", type=Path,
                    default=ROOT / "checkpoints" / "v2_clean")
    ap.add_argument("--report-dir", type=Path, default=ROOT / "reports" / "final")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    args = ap.parse_args()

    exp = args.experiment_dir
    metrics = exp / "metrics"
    figures = exp / "figures"
    tables = args.report_dir / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    seeds = {}
    for m in METHODS:
        seeds[m] = [s for s in args.seeds
                    if (args.checkpoint_dir / f"{m}_seed{s}" / "DONE.json").exists()]
        if not seeds[m]:
            raise SystemExit(f"missing completed checkpoint for {m}")

    summary = {"experiment": exp.name, "seeds": seeds, "main": {}, "per_composition": {},
               "primitive": {}, "error_decomposition": {}, "steps_by_comp": {},
               "intervention": {}, "intervention_by_comp": {}, "cost": {},
               "paired_comparisons": {}}
    main_rows, comp_rows, prim_rows = [], [], []

    for m in METHODS:
        s = seeds[m]
        # Main accuracies and CIs.
        details = {}
        for split in SPLITS:
            accs, cis = [], []
            for seed in s:
                recs = load_jsonl(metrics / f"{m}_seed{seed}_{split}_predictions.jsonl")
                vals = [1.0 if r["gold_final_ok"] else 0.0 for r in recs]
                accs.append(float(np.mean(vals)))
                cis.append(boot_ci(vals, seed=seed))
            details[split] = {"mean": float(np.mean(accs)), "per_seed": accs,
                              "ci": cis, "n": len(recs)}
        row = {"method": m, "seeds": s,
               "seen": details["seen_test"]["mean"],
               "unseen": details["unseen_test"]["mean"],
               "gap": details["seen_test"]["mean"] - details["unseen_test"]["mean"],
               "primitive": details["primitive_test"]["mean"]}
        main_rows.append(row)
        summary["main"][m] = {**row, "details": details}

        # Per-composition accuracy.
        agg = defaultdict(lambda: defaultdict(list))
        for seed in s:
            for split in ("seen_test", "unseen_test"):
                for r in load_jsonl(metrics / f"{m}_seed{seed}_{split}_predictions.jsonl"):
                    agg[r["program_str"]][split].append(1.0 if r["gold_final_ok"] else 0.0)
        for prog in sorted(agg):
            cr = {"method": m, "composition": prog,
                  "seen": float(np.mean(agg[prog]["seen_test"])) if agg[prog]["seen_test"] else None,
                  "unseen": float(np.mean(agg[prog]["unseen_test"])) if agg[prog]["unseen_test"] else None}
            comp_rows.append(cr)
            summary["per_composition"].setdefault(m, {})[prog] = cr

        # Primitive accuracy.
        by_op = defaultdict(list)
        for seed in s:
            for r in load_jsonl(metrics / f"{m}_seed{seed}_primitive_test_predictions.jsonl"):
                by_op[r["program"][0]].append(1.0 if r["gold_final_ok"] else 0.0)
        for op in sorted(by_op):
            pr = {"method": m, "op": op, "accuracy": float(np.mean(by_op[op])), "n": len(by_op[op])}
            prim_rows.append(pr)
            summary["primitive"].setdefault(m, {})[op] = pr

        # Intervention summary and per-composition breakdown.
        for cond in CONDS:
            per_seed, per_comp = [], defaultdict(list)
            for seed in s:
                path = metrics / f"{m}_seed{seed}_intervention_predictions.jsonl"
                if not path.exists():
                    continue
                recs_all = load_jsonl(path)
                recs = [r for r in recs_all if r["condition"] == cond]
                if not recs:
                    continue
                changed = None
                if cond in CTRL:
                    ctrl = {r["id"]: r["pred"] for r in recs_all if r["condition"] == CTRL[cond]}
                    common = [r for r in recs if r["id"] in ctrl]
                    if common:
                        changed = float(np.mean([r["pred"] != ctrl[r["id"]] for r in common]))
                per_seed.append({
                    "seed": seed, "n": len(recs),
                    "accuracy": float(np.mean([r["correct"] for r in recs])),
                    "parse_failure": float(np.mean([not r["parsed"] for r in recs])),
                    "original_answer_rate": float(np.mean([r["matches_original"] for r in recs])),
                    "changed": changed,
                })
                for r in recs:
                    per_comp[r["program_str"]].append(1.0 if r["correct"] else 0.0)
            if per_seed:
                summary["intervention"].setdefault(m, {})[cond] = {
                    "n": per_seed[0]["n"],
                    "accuracy": float(np.mean([x["accuracy"] for x in per_seed])),
                    "parse_failure_rate": float(np.mean([x["parse_failure"] for x in per_seed])),
                    "original_answer_rate": float(np.mean([x["original_answer_rate"] for x in per_seed])),
                    "output_changed_rate": (float(np.mean([x["changed"] for x in per_seed]))
                                            if all(x["changed"] is not None for x in per_seed) else None),
                    "per_composition": {k: {"n": len(v), "accuracy": float(np.mean(v))}
                                        for k, v in sorted(per_comp.items())},
                }
                if m == "steps":
                    summary["intervention_by_comp"][cond] = summary["intervention"][m][cond]["per_composition"]

        # Cost / checkpoint accounting.
        metas = [load_json(args.checkpoint_dir / f"{m}_seed{seed}" / "train_meta.json") for seed in s]
        best = []
        for seed in s:
            states = []
            for st in (args.checkpoint_dir / f"{m}_seed{seed}").glob("checkpoint-*/trainer_state.json"):
                try:
                    sd = load_json(st)
                    if sd.get("best_metric") is not None:
                        states.append(sd)
                except Exception:
                    pass
            if states:
                sd = min(states, key=lambda x: x["best_metric"])
                best.append({"best_metric_eval_loss": sd["best_metric"],
                             "best_checkpoint": Path(sd["best_model_checkpoint"]).name
                             if sd.get("best_model_checkpoint") else None})
            else:
                best.append({})
        gen = []
        for seed in s:
            recs = load_jsonl(metrics / f"{m}_seed{seed}_unseen_test_predictions.jsonl")
            gen.append(float(np.mean([r["generated_tokens"] for r in recs])))
        summary["cost"][m] = {
            "seeds": s,
            "mean_target_tokens": float(np.mean([meta.get("mean_target_tokens", 0) for meta in metas])),
            "mean_target_chars": float(np.mean([meta.get("mean_target_chars", 0) for meta in metas])),
            "mean_generated_tokens_unseen": float(np.mean(gen)),
            "train_runtime_s": [meta["train_runtime_s"] for meta in metas],
            "best": best,
        }

        # Steps error decomposition.
        if m == "steps":
            for split in ("seen_test", "unseen_test"):
                recs = []
                for seed in s:
                    recs.extend([r for r in load_jsonl(metrics / f"steps_seed{seed}_{split}_predictions.jsonl")
                                 if len(r["program"]) == 2])
                n = len(recs)
                s1c = [r for r in recs if r["step1_ok"]]
                tax = defaultdict(int)
                for r in recs:
                    if not r["parsed_final"]:
                        tax["parse_failure"] += 1
                    elif r["gold_final_ok"]:
                        tax["correct"] += 1
                    elif not r["step1_ok"]:
                        tax["step1_error"] += 1
                    elif r.get("state_consistent_ok") is False:
                        tax["continuation_error"] += 1
                    else:
                        tax["other"] += 1
                summary["error_decomposition"][split] = {
                    "n": n,
                    "final": float(np.mean([r["gold_final_ok"] for r in recs])),
                    "step1": float(np.mean([r["step1_ok"] for r in recs])),
                    "final_given_step1": float(np.mean([r["gold_final_ok"] for r in s1c])) if s1c else None,
                    "state_consistent": float(np.mean([r["state_consistent_ok"] for r in recs
                                                       if r["state_consistent_ok"] is not None])),
                    "taxonomy": {k: v / n for k, v in tax.items()},
                }
            for prog in HELDOUT:
                recs = []
                for seed in s:
                    recs.extend([r for r in load_jsonl(metrics / f"steps_seed{seed}_unseen_test_predictions.jsonl")
                                 if r["program_str"] == prog and len(r["program"]) == 2])
                if not recs:
                    continue
                s1c = [r for r in recs if r["step1_ok"]]
                summary["steps_by_comp"][prog] = {
                    "n": len(recs),
                    "final": float(np.mean([r["gold_final_ok"] for r in recs])),
                    "step1": float(np.mean([r["step1_ok"] for r in recs])),
                    "final_given_step1": float(np.mean([r["gold_final_ok"] for r in s1c])) if s1c else None,
                    "state_consistent": float(np.mean([r["state_consistent_ok"] for r in recs
                                                       if r["state_consistent_ok"] is not None])),
                }
            # Self-step statistics.
            self_stats = []
            for seed in s:
                p_json = metrics / f"steps_seed{seed}_intervention.json"
                if p_json.exists():
                    d = load_json(p_json)
                    self_stats.append({
                        "available": d.get("self_state_available_rate"),
                        "exact": d.get("self_step1_exact_accuracy"),
                    })
            if self_stats:
                summary["self_stats"] = {
                    "state_available_rate": float(np.mean([x["available"] for x in self_stats])),
                    "step1_exact_accuracy": float(np.mean([x["exact"] for x in self_stats])),
                }
            sc = summary["intervention"]["steps"].get("self_control")
            sm = summary["intervention"]["steps"].get("self_modified")
            if sc:
                # Recover correct-step subset from predictions.
                ids, n_total = set(), 0
                for seed in s:
                    for r in load_jsonl(metrics / f"steps_seed{seed}_intervention_predictions.jsonl"):
                        if r["condition"] == "self_control":
                            n_total += 1
                            if r.get("self_step1_matches_gold"):
                                ids.add(r["id"])
                sub_c, sub_m = [], []
                for seed in s:
                    for r in load_jsonl(metrics / f"steps_seed{seed}_intervention_predictions.jsonl"):
                        if r["id"] not in ids:
                            continue
                        if r["condition"] == "self_control":
                            sub_c.append(1.0 if r["correct"] else 0.0)
                        elif r["condition"] == "self_modified":
                            sub_m.append(1.0 if r["correct"] else 0.0)
                summary["self_subset"] = {
                    "n_correct_step1": len(ids),
                    "n_parseable_step1": n_total,
                    "n_total": summary["intervention"]["steps"]["oracle_control"]["n"],
                    "self_control_accuracy": float(np.mean(sub_c)) if sub_c else None,
                    "self_modified_accuracy": float(np.mean(sub_m)) if sub_m else None,
                }

    # Paired comparisons.
    for split in SPLITS:
        for i, a in enumerate(METHODS):
            for b in METHODS[i + 1:]:
                da_all, db_all = [], []
                for seed in args.seeds:
                    pa = metrics / f"{a}_seed{seed}_{split}_predictions.jsonl"
                    pb = metrics / f"{b}_seed{seed}_{split}_predictions.jsonl"
                    if not pa.exists() or not pb.exists():
                        continue
                    da = {r["id"]: int(r["gold_final_ok"]) for r in load_jsonl(pa)}
                    db = {r["id"]: int(r["gold_final_ok"]) for r in load_jsonl(pb)}
                    ids = sorted(set(da) & set(db))
                    da_all.append([da[k] for k in ids])
                    db_all.append([db[k] for k in ids])
                if not da_all:
                    continue
                diffs = [[x - y for x, y in zip(da, db)] for da, db in zip(da_all, db_all)]
                rng = random.Random(0)
                boots = []
                for _ in range(2000):
                    vals = []
                    for d in diffs:
                        n = len(d)
                        vals.append(sum(d[rng.randrange(n)] for _ in range(n)) / n)
                    boots.append(float(np.mean(vals)))
                boots.sort()
                summary["paired_comparisons"][f"{a}_vs_{b}_{split}"] = {
                    "mean_diff": float(np.mean([np.mean(d) for d in diffs])),
                    "ci95": [boots[50], boots[1949]],
                }

    # Write JSON and CSV.
    (metrics / "summary.json").write_text(json.dumps(summary, indent=2))
    def write_csv(name, rows):
        keys = sorted({k for r in rows for k in r})
        with (metrics / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()})
    write_csv("table_main.csv", main_rows)
    write_csv("table_per_composition.csv", comp_rows)
    write_csv("table_primitive.csv", prim_rows)

    # LaTeX numbers.
    lines = ["% Auto-generated by project/scripts/aggregate_v2.py"]
    for m in METHODS:
        c = CAP[m]
        info = summary["main"][m]
        lines += [
            f"\\newcommand{{\\{c}Seen}}{{{pct(info['seen'])}}}",
            f"\\newcommand{{\\{c}Unseen}}{{{pct(info['unseen'])}}}",
            f"\\newcommand{{\\{c}Gap}}{{{pct(info['gap'])}}}",
            f"\\newcommand{{\\{c}Prim}}{{{pct(info['primitive'])}}}",
            f"\\newcommand{{\\Row{c}}}{{{c} & {cell(info['seen'])} & {cell(info['unseen'])} & "
            f"{cell(info['gap'])} & {cell(info['primitive'])} \\\\}}",
        ]
        cost = summary["cost"][m]
        lines.append(f"\\newcommand{{\\{c}TargetTokens}}{{{cost['mean_target_tokens']:.2f}}}")
        lines.append(f"\\newcommand{{\\{c}GenTokens}}{{{cost['mean_generated_tokens_unseen']:.2f}}}")
        for op, short in (("REVERSE", "Rev"), ("ROTATE_LEFT", "Rot"), ("SWAP_FIRST_TWO", "Swap")):
            if op in summary["primitive"].get(m, {}):
                lines.append(f"\\newcommand{{\\{c}Prim{short}}}{{{pct(summary['primitive'][m][op]['accuracy'])}}}")
        for prog in HELDOUT:
            cr = summary["per_composition"].get(m, {}).get(prog)
            if cr:
                lines.append(f"\\newcommand{{\\{c}{SHORT[prog]}}}{{{pct(cr['unseen'])}}}")
        ints = summary["intervention"].get(m, {})
        for cond, name in (("oracle_control", "OracleCtrl"), ("oracle_modified", "OracleMod"),
                           ("state_only_control", "StateCtrl"), ("state_only_modified", "StateMod"),
                           ("self_control", "SelfCtrl"), ("self_modified", "SelfMod")):
            if cond in ints:
                lines.append(f"\\newcommand{{\\{c}{name}}}{{{pct(ints[cond]['accuracy'])}}}")
                lines.append(f"\\newcommand{{\\{c}{name}Orig}}{{{pct(ints[cond]['original_answer_rate'])}}}")
                if ints[cond]["output_changed_rate"] is not None:
                    lines.append(f"\\newcommand{{\\{c}{name}Changed}}{{{pct(ints[cond]['output_changed_rate'])}}}")
                for prog in HELDOUT:
                    pc = ints[cond]["per_composition"].get(prog)
                    if pc:
                        lines.append(f"\\newcommand{{\\{c}{name}{SHORT[prog]}}}{{{pct(pc['accuracy'])}}}")
    for split, short in (("seen_test", "Seen"), ("unseen_test", "Unseen")):
        e = summary["error_decomposition"].get(split)
        if not e:
            continue
        for name, val in (("Final", e["final"]), ("StepOne", e["step1"]),
                          ("FinalGiven", e["final_given_step1"]), ("Cont", e["state_consistent"])):
            lines.append(f"\\newcommand{{\\Steps{name}{short}}}{{{pct(val)}}}")
        for cat, nm in (("step1_error", "StepOneErr"), ("continuation_error", "ContErr"),
                        ("parse_failure", "ParseErr"), ("correct", "Correct")):
            lines.append(f"\\newcommand{{\\Steps{nm}{short}}}{{{pct(e['taxonomy'].get(cat, 0))}}}")
    for prog in HELDOUT:
        e = summary["steps_by_comp"].get(prog)
        if not e:
            continue
        s = SHORT[prog]
        lines += [
            f"\\newcommand{{\\Steps{s}Final}}{{{pct(e['final'])}}}",
            f"\\newcommand{{\\Steps{s}StepOne}}{{{pct(e['step1'])}}}",
            f"\\newcommand{{\\Steps{s}FinalGiven}}{{{pct(e['final_given_step1'])}}}",
            f"\\newcommand{{\\Steps{s}Cont}}{{{pct(e['state_consistent'])}}}",
        ]
    sf = summary.get("self_stats", {})
    if sf:
        lines += [
            f"\\newcommand{{\\StepsSelfAvailable}}{{{pct(sf['state_available_rate'])}}}",
            f"\\newcommand{{\\StepsSelfStepOneAcc}}{{{pct(sf['step1_exact_accuracy'])}}}",
        ]
    ss = summary.get("self_subset", {})
    if ss:
        lines += [
            f"\\newcommand{{\\SelfN}}{{{ss['n_correct_step1']}}}",
            f"\\newcommand{{\\SelfTotal}}{{{ss['n_total']}}}",
            f"\\newcommand{{\\SelfParseable}}{{{ss['n_parseable_step1']}}}",
            f"\\newcommand{{\\SelfCtrlCorrect}}{{{pct(ss['self_control_accuracy'])}}}",
            f"\\newcommand{{\\SelfModCorrect}}{{{pct(ss['self_modified_accuracy'])}}}",
        ]
    for key, p in summary["paired_comparisons"].items():
        split = next(sp for sp in SPLITS if key.endswith("_" + sp))
        core = key[: -(len(split) + 1)]
        a, b = core.split("_vs_")
        short = {"seen_test": "Seen", "unseen_test": "Unseen", "primitive_test": "Prim"}[split]
        lo, hi = p["ci95"]
        lines.append(f"\\newcommand{{\\Diff{CAP[a]}{CAP[b]}{short}}}"
                     f"{{{100*p['mean_diff']:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]}}")
        lines.append(f"\\newcommand{{\\Gain{CAP[a]}{CAP[b]}{short}}}"
                     f"{{{-100*p['mean_diff']:+.1f} [{-100*hi:+.1f}, {-100*lo:+.1f}]}}")
    (args.report_dir / "numbers.tex").write_text("\n".join(lines) + "\n")

    # LaTeX tables.
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\begin{tabular}{lcccc}", r"\toprule",
             r"Method & Seen acc. & Unseen acc. & Gen. gap & Primitive acc. \\", r"\midrule"]
    for m in METHODS:
        info = summary["main"][m]
        def ci(split):
            d = info["details"][split]
            lo, hi = d["ci"][0]
            return f"{cell(d['mean'])} [{100*lo:.1f}, {100*hi:.1f}]"
        lines.append(f"{CAP[m]} & {ci('seen_test')} & {ci('unseen_test')} & {cell(info['gap'])} & {cell(info['primitive'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{v2 clean-permutation exact-match accuracy (\%) with 95\% bootstrap intervals over test examples (single training seed).}",
              r"\label{tab:main}", r"\end{table}"]
    (tables / "table_main.tex").write_text("\n".join(lines) + "\n")

    progs = sorted({r["composition"] for r in comp_rows})
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
             r"\begin{tabular}{l" + "cc" * len(METHODS) + "}", r"\toprule",
             "Composition & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{CAP[m]}}}" for m in METHODS) + r" \\",
             " & " + " & ".join(["seen & unseen"] * len(METHODS)) + r" \\", r"\midrule"]
    for prog in progs:
        vals = []
        for m in METHODS:
            r = summary["per_composition"].get(m, {}).get(prog)
            vals += [cell(r["seen"] if r else None), cell(r["unseen"] if r else None)]
        lines.append(f"{texcomp(prog)} & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{v2 accuracy (\%) by composition. Held-out compositions have no seen-test entry.}",
              r"\label{tab:percomp}", r"\end{table}"]
    (tables / "table_per_composition.tex").write_text("\n".join(lines) + "\n")

    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\begin{tabular}{lccc}", r"\toprule",
             r"Method & REVERSE & ROTATE\_LEFT & SWAP\_FIRST\_TWO \\", r"\midrule"]
    for m in METHODS:
        lines.append(CAP[m] + " & " + " & ".join(
            cell(summary["primitive"].get(m, {}).get(op, {}).get("accuracy"))
            for op in ("REVERSE", "ROTATE_LEFT", "SWAP_FIRST_TWO")) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{v2 primitive-operation accuracy (\%) on held-out inputs.}",
              r"\label{tab:primitive}", r"\end{table}"]
    (tables / "table_primitive.tex").write_text("\n".join(lines) + "\n")

    # Compact steps summary: aggregate and per held-out composition.
    rows = []
    for split, name in (("seen_test", "Seen (all)"), ("unseen_test", "Unseen (all)")):
        e = summary["error_decomposition"].get(split)
        if e:
            rows.append((name, e["final"], e["step1"], e["final_given_step1"], e["state_consistent"]))
    for prog in HELDOUT:
        e = summary["steps_by_comp"].get(prog)
        if e:
            rows.append((texcomp(prog), e["final"], e["step1"], e["final_given_step1"], e["state_consistent"]))
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\begin{tabular}{lcccc}", r"\toprule",
             r"Split / composition & Final & Step 1 & Final$|$S1 ok & State-cons. \\", r"\midrule"]
    for name, a, b, c, d in rows:
        lines.append(f"{name} & {cell(a)} & {cell(b)} & {cell(c)} & {cell(d)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{v2 Steps-model accuracy (\%) overall and by held-out composition. "
              r"State-cons.~is continuation accuracy from the model's own predicted first state.}",
              r"\label{tab:steps}", r"\end{table}"]
    (tables / "table_steps_summary.tex").write_text("\n".join(lines) + "\n")

    # Cost table.
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\begin{tabular}{lccc}", r"\toprule",
             r"Method & Target tokens & Generated tokens & Train time (s) \\", r"\midrule"]
    for m in METHODS:
        c = summary["cost"][m]
        lines.append(f"{CAP[m]} & {c['mean_target_tokens']:.2f} & "
                     f"{c['mean_generated_tokens_unseen']:.2f} & "
                     f"{c['train_runtime_s'][0]:.0f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{v2 compute accounting. Token counts are means per example.}",
              r"\label{tab:cost}", r"\end{table}"]
    (tables / "table_cost.tex").write_text("\n".join(lines) + "\n")


    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\begin{tabular}{l" + "c" * len(METHODS) + "}", r"\toprule",
             "Intervention & " + " & ".join(CAP[m] for m in METHODS) + r" \\", r"\midrule"]
    for cond, name in (("oracle_control", "Oracle state"), ("oracle_modified", "Oracle state perturbed"),
                       ("state_only_control", "State-only, correct"),
                       ("state_only_modified", "State-only, perturbed"),
                       ("self_control", "Self state"), ("self_modified", "Self state perturbed")):
        vals = []
        for m in METHODS:
            e = summary["intervention"].get(m, {}).get(cond)
            if not e:
                vals.append("--")
            else:
                s = cell(e["accuracy"])
                if e["output_changed_rate"] is not None:
                    s += f" ({100*e['output_changed_rate']:.0f})"
                vals.append(s)
        lines.append(f"{name} & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{v2 intervention accuracy (\%). Numbers in parentheses are output-changed rates relative to the paired control.}",
              r"\label{tab:intervention}", r"\end{table}"]
    (tables / "table_intervention.tex").write_text("\n".join(lines) + "\n")

    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\begin{tabular}{lcc}", r"\toprule",
             r"Condition & SWAP\_FIRST\_TWO$\to$REVERSE & ROTATE\_LEFT$\to$SWAP\_FIRST\_TWO \\", r"\midrule"]
    for cond, name in (("oracle_control", "Oracle state"), ("oracle_modified", "Oracle modified"),
                       ("self_control", "Self state"), ("self_modified", "Self modified")):
        vals = []
        for prog in HELDOUT:
            e = summary["intervention_by_comp"].get(cond, {}).get(prog)
            vals.append(cell(e["accuracy"]) if e else "--")
        lines.append(f"{name} & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{v2 Steps intervention accuracy (\%) split by held-out composition.}",
              r"\label{tab:intcomp}", r"\end{table}"]
    (tables / "table_intervention_by_comp.tex").write_text("\n".join(lines) + "\n")

    # Figures.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        x = np.arange(len(METHODS))
        seen = [summary["main"][m]["seen"] for m in METHODS]
        unseen = [summary["main"][m]["unseen"] for m in METHODS]
        fig, ax = plt.subplots(figsize=(6, 3.2))
        w = 0.36
        ax.bar(x - w / 2, seen, w, label="Seen")
        ax.bar(x + w / 2, unseen, w, label="Unseen")
        ax.set_xticks(x)
        ax.set_xticklabels([CAP[m] for m in METHODS])
        ax.set_ylabel("Exact-match accuracy")
        ax.set_ylim(0, 1)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(figures / "fig_main_accuracy.png", dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6, 3.2))
        width = 0.8 / len(METHODS)
        for j, m in enumerate(METHODS):
            vals = [summary["per_composition"].get(m, {}).get(p, {}).get("unseen") or 0 for p in HELDOUT]
            ax.bar(np.arange(len(HELDOUT)) + j * width, vals, width, label=CAP[m])
        ax.set_xticks(np.arange(len(HELDOUT)) + width * (len(METHODS) - 1) / 2)
        ax.set_xticklabels([texcomp(p) for p in HELDOUT], fontsize=8)
        ax.set_ylabel("Unseen exact-match accuracy")
        ax.set_ylim(0, 1)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(figures / "fig_heldout_compositions.png", dpi=200)
        plt.close(fig)

        e = summary["error_decomposition"].get("unseen_test")
        if e:
            cats = ["correct", "step1_error", "continuation_error", "parse_failure", "other"]
            fig, ax = plt.subplots(figsize=(4.5, 3.0))
            bottom = 0
            for cat in cats:
                v = e["taxonomy"].get(cat, 0)
                if v:
                    ax.bar(["Unseen"], [v], bottom=bottom, label=cat)
                    bottom += v
            ax.set_ylabel("Fraction of two-step examples")
            ax.legend(frameon=False, fontsize=7, ncol=2)
            fig.tight_layout()
            fig.savefig(figures / "fig_error_taxonomy.png", dpi=200)
            plt.close(fig)

        conds = [("oracle_control", "Oracle\ncontrol"), ("oracle_modified", "Oracle\nmodified"),
                 ("self_control", "Self\ncontrol"), ("self_modified", "Self\nmodified")]
        fig, ax = plt.subplots(figsize=(6, 3.2))
        width = 0.8 / len(METHODS)
        for j, m in enumerate(METHODS):
            vals = []
            for key, _ in conds:
                e = summary["intervention"].get(m, {}).get(key)
                vals.append(e["accuracy"] if e else 0)
            ax.bar(np.arange(len(conds)) + j * width, vals, width, label=CAP[m])
        ax.set_xticks(np.arange(len(conds)) + width * (len(METHODS) - 1) / 2)
        ax.set_xticklabels([lab for _, lab in conds], fontsize=8)
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0, 1)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(figures / "fig_intervention.png", dpi=200)
        plt.close(fig)
    except Exception as exc:  # pragma: no cover
        print(f"[warn] figure generation failed: {exc}")

    (exp / "manifest.json").write_text(json.dumps({
        "experiment": exp.name,
        "dataset_version": "clean-permutation-v2",
        "seeds": seeds,
        "main": {m: {k: summary["main"][m][k] for k in ("seen", "unseen", "gap", "primitive")}
                 for m in METHODS},
        "summary_file": str((metrics / "summary.json").relative_to(ROOT)),
    }, indent=2))
    print(json.dumps({m: {k: summary["main"][m][k] for k in ("seen", "unseen", "gap", "primitive")}
                      for m in METHODS}, indent=2))
    print("wrote", metrics / "summary.json")


if __name__ == "__main__":
    main()
