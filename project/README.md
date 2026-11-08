# DATA8014 Project: Intermediate Execution Steps and Compositional Generalization

## Scientific goal

Does supervised learning of correct intermediate execution states improve
compositional generalization to unseen combinations of familiar operations?  We
compare three LoRA fine-tuning schemes on the same synthetic two-step
string-transformation task:

1. **Direct** — supervise only the final answer.
2. **Steps** — supervise the correct first intermediate state and the final answer.
3. **Copy Control** — supervise a copy of the input plus the final answer,
   approximately matching the extra output length of Steps without providing an
   intermediate execution result.

The project answers three questions: (RQ1) seen vs. unseen-composition accuracy,
(RQ2) where errors arise, and (RQ3) whether the model actually continues from a
textual intermediate state.

## Versions: v1 exploratory vs. v2 corrected primary experiment

The repository contains two clearly separated experiment versions.

- **v1_original** (`project/experiments/v1_original/`) — the first exploratory
  run.  It used `APPEND_X`, which introduced the symbol `x`.  The held-out
  composition `APPEND_X -> REVERSE` therefore required applying `REVERSE` to an
  `x`-containing string, a primitive-input combination never seen in training.
  This conflated unseen ordering with a primitive-domain shift.  v1 metrics,
  figures, logs, report snapshot, and environment record are archived unchanged.
- **v2_clean** (`project/experiments/v2_clean/`) — the corrected primary
  experiment reported here.  All three operations are permutations, and the raw
  input strings are disjoint across splits.  All reported numbers and the final
  report use only v2.

## Actual model and hardware

- Base model: `Qwen/Qwen2.5-0.5B-Instruct`.
- Adaptation: PEFT LoRA rank 8, alpha 16, dropout 0, all attention and MLP
  projection modules; 0.883% of parameters trainable.
- Precision: BF16.
- Hardware: one NVIDIA L40S (48 GB) on the HKU AI-Research2 **interactive**
  partition (`SPGL-1-1`).  Reported runs use an interactive Slurm allocation and
  `srun`; no `gpu`/`gpu_shared` partition, no `sbatch`, and no multi-GPU work.
  The v2 run used interactive job `118486` (see
  `project/experiments/v2_clean/environment.txt`).

## v2 data generation

All data are generated deterministically from seed `1234` by
`project/scripts/generate_data_v2.py` and validated by
`project/tests/test_data_v2.py`.

- Alphabet `a`–`f`, lengths 4–6, all characters distinct.
- Operations (all preserve length and character multiset):
  - `REVERSE(s) = s[::-1]`
  - `ROTATE_LEFT(s) = s[1:] + s[:1]`
  - `SWAP_FIRST_TWO(s) = s[1] + s[0] + s[2:]`
- Training compositions (4): `REVERSE->SWAP_FIRST_TWO`,
  `REVERSE->ROTATE_LEFT`, `SWAP_FIRST_TWO->ROTATE_LEFT`,
  `ROTATE_LEFT->REVERSE`.
- Held-out compositions (2): `SWAP_FIRST_TWO->REVERSE`,
  `ROTATE_LEFT->SWAP_FIRST_TWO`.
- Every operation appears as a primitive, as step 1, and as step 2 in training.
- Every two-step example is discriminative: its answer differs from the input,
  from the intermediate state, from applying only the second operation, and from
  the reversed operation order.
- **Raw input strings are disjoint across all splits.**  Each split draws from
  its own input pool (train 900, validation 200, seen test 200, unseen test 250,
  primitive test 150, intervention 100; total 1,800 strings).  Inputs may be
  reused across programs within a split, but never across splits.
- All splits have the same input-length mixture (20% length 4, 40% length 5,
  40% length 6; mean 5.2), eliminating a length-distribution confound.

| Split | Examples |
|---|---:|
| Training | 3600 |
| Validation | 360 |
| Seen-composition test | 400 |
| Unseen-composition test | 400 |
| Primitive-operation test | 150 |
| Intervention | 100 |

The dataset version is `clean-permutation-v2`; manifest, per-program counts,
input-pool sizes, overlap checks, length distributions, and SHA256 hashes are in
`project/data/clean-permutation-v2/manifest.json`.

## Prompt and target formats

System: "You are a precise string manipulation assistant. Apply the operations
in the given order and give your final answer."

User: `Input: <string>` / `Operations: <OP1> -> <OP2>`

Assistant targets:
- Direct: `Answer: <final>`
- Steps: `Step 1: <intermediate>` then `Answer: <final>` (two-step examples only)
- Copy: `Copy: <input>` then `Answer: <final>`

Loss is applied only to assistant target tokens; prompt tokens are masked with
`-100`.

## Training configuration

Identical for all three methods (`project/experiments/v2_clean/configs/`):

- 10 epochs, effective batch size 16 (8 per device × gradient accumulation 2)
- learning rate 2e-4, cosine schedule, warmup ratio 0.03
- AdamW, weight decay 0, gradient clipping 1.0, max sequence length 256
- LoRA r=8, alpha=16, dropout 0
- training seed 42; data seed 1234
- best checkpoint selected by validation loss (no test data used)

## v2 intervention

`project/scripts/intervene_v2.py` uses **in-distribution** perturbations and
**assistant-prefix continuation**:

- The intermediate state is perturbed by swapping its last two characters.  No
  new symbol is introduced; length and character set are preserved, and the
  perturbed state stays inside the training input domain.
- Continuation uses a prefix inside the assistant response:
  `Step 1: <state>` followed by `Answer:`.  The user message is unchanged
  between control and perturbed conditions.  A state-only condition explicitly
  removes the original operation history.
- Conditions: oracle control/modified, state-only control/modified, and
  self-generated control/modified (the model first generates its own Step 1).
- We report both **Output Changed Rate** and **State-Consistent Accuracy**, and
  for self-generated states we report the correct-Step-1 subset alongside the
  full set (with subset size and filtering rule).

## Reproducing v2

```bash
source project/configs/env.sh

# Static generation and checks (CPU)
.venv/bin/python project/scripts/generate_data_v2.py
.venv/bin/python -m unittest discover -s project/tests -v

# Interactive L40S allocation (interactive partition only)
salloc -p interactive --gres=gpu:1 --cpus-per-task=8 --mem=64G \
       --time=08:00:00 --no-shell
# JOB=<job id>
srun --jobid=$JOB --overlap --ntasks=1 --cpus-per-task=8 \
     bash project/scripts/run_seed_v2.sh 42

# Aggregate v2 results, tables, figures, and report macros
.venv/bin/python project/scripts/aggregate_v2.py

# Rebuild the report
cd project/reports/final && tectonic report.tex
```

Individual stages:

```bash
.venv/bin/python project/scripts/train.py \
  --config project/experiments/v2_clean/configs/train_steps.json \
  --method steps --seed 42 \
  --data-dir project/data/clean-permutation-v2 \
  --output-dir project/checkpoints/v2_clean/steps_seed42 \
  --dataset-version clean-permutation-v2

.venv/bin/python project/scripts/evaluate.py --method steps --seed 42 \
  --data-dir project/data/clean-permutation-v2 \
  --metrics-dir project/experiments/v2_clean/metrics \
  --checkpoint-dir project/checkpoints/v2_clean \
  --splits seen_test unseen_test primitive_test --ops-version v2 \
  --batch-size 32 --max-new-tokens 32

.venv/bin/python project/scripts/intervene_v2.py --method steps --seed 42 \
  --data-dir project/data/clean-permutation-v2 \
  --metrics-dir project/experiments/v2_clean/metrics \
  --checkpoint-dir project/checkpoints/v2_clean \
  --batch-size 32 --max-new-tokens 24
```

## Layout

```text
project/
  configs/                       v1 shared configs and env.sh
  src/                           ops/data/prompts/model + v2 modules
  tests/                         static data, prompt, and intervention tests
  scripts/                       generation, training, evaluation, aggregation
  data/clean-permutation-v2/     v2 JSONL + manifest
  checkpoints/v1_*               archived v1 adapters (server-only)
  checkpoints/v2_clean/          v2 adapters and train_meta.json (server-only)
  experiments/v1_original/       archived v1 metrics/figures/logs/report
  experiments/v2_clean/          v2 configs, metrics, figures, logs, manifest
  reports/final/                 v2 ICLR 2027 report.tex / report.pdf
```

## v2 results overview

Filled from `project/experiments/v2_clean/metrics/summary.json` after the final
run.  See `project/reports/final/report.pdf` for the full analysis.

| Method | Seen Acc | Unseen Acc | Generalization Gap | Primitive Acc |
|---|---:|---:|---:|---:|
| Direct | 84.2 | 0.2 | 84.0 | 76.0 |
| Steps | 88.5 | 85.0 | 3.5 | 94.7 |
| Copy | 79.0 | 0.2 | 78.8 | 74.0 |

Per held-out composition (unseen accuracy):
`SWAP_FIRST_TWO -> REVERSE`: Direct 0.0%, Steps 86.5%, Copy 0.0%.
`ROTATE_LEFT -> SWAP_FIRST_TWO`: Direct 0.5%, Steps 83.5%, Copy 0.5%.

Steps error decomposition on held-out compositions: final 85.0%, Step 1 92.5%,
final given correct Step 1 91.4%, state-consistent continuation 91.0%; Step-1
errors 7.0% and continuation errors 8.0% of all two-step examples (parse
failures 0.0%).

In-distribution assistant-prefix intervention (Steps): oracle control 94.0%,
oracle modified state-consistent 92.0% (output changed 99.0%, original answer
1.0%); self-state control 90.0%, self-modified state-consistent 92.0% (changed
99.0%, original 2.0%); state-only control/modified 72.0%/67.0%. The model
produces the gold Step 1 for 96.0% of intervention items.

## Known limitations

- One small model (Qwen2.5-0.5B-Instruct) and one training seed (42).
- Synthetic two-step permutation task.
- Copy Control only approximately matches output length.
- Textual intervention does not establish internal neural mechanisms.
- With one seed, bootstrap intervals reflect test-sample uncertainty only, not
  training-seed variability.
