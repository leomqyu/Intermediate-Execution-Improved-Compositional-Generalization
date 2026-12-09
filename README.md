# Do Intermediate Execution Steps Improve Compositional Generalization?

DATA8014 course project studying whether supervision on intermediate execution states helps a language model apply familiar operations in unseen combinations. Read the [final report](final/report.pdf) for the full analysis and the [experiment guide](project/README.md) for the protocol and detailed reproduction commands.

## Approach

We fine-tune Qwen2.5-0.5B-Instruct with LoRA on synthetic two-step string transformations. **Direct** predicts the answer, **Steps** predicts the first intermediate state and the answer, and **Copy** predicts the input and answer as an output-length control. The corrected v2 dataset uses three permutation operations and disjoint input strings across splits. An intervention tests whether the model's continuation responds to a changed intermediate state.

## Main results

Accuracy (%) on the corrected v2 experiment, training seed 42:

| Method | Seen compositions | Unseen compositions | Primitive operations |
| --- | ---: | ---: | ---: |
| Direct | 84.25 | 0.25 | 76.00 |
| Steps | 88.50 | 85.00 | 94.67 |
| Copy | 79.00 | 0.25 | 74.00 |

These results concern one model, one training seed, and a synthetic task. See the [metrics](project/experiments/v2_clean/metrics/table_main.csv) and report for details and limitations.

## Repository layout

```text
final/                         Final report PDF, LaTeX, figures and tables
project/
  src/                         Task, prompts and model utilities
  scripts/                     Data generation, training and evaluation
  configs/                     Environment and original experiment configs
  data/clean-permutation-v2/   Corrected dataset and manifest
  experiments/v2_clean/        Primary configurations, logs and results
  experiments/v1_original/     Exploratory results and report snapshot
  reports/final/               Report working snapshot
  presentation/                Slides and presentation scripts
  tests/                       Data, prompt and intervention tests
```

The original v1 experiment had a primitive-domain confound; v2 is the primary corrected experiment. Model checkpoints are not included in the repository.

## Getting started

From the repository root, on Linux with Python and a suitable NVIDIA GPU for training:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cu124 -r project/requirements.txt
python -m unittest discover -s project/tests -v
```

The pinned PyTorch build targets CUDA 12.4; adjust it to match your environment if needed. The original runs used a single L40S GPU. To reproduce v2, set up the environment and run the pipeline from the repository root:

```bash
source project/configs/env.sh
bash project/scripts/run_seed_v2.sh 42
```

Training downloads the base model and writes checkpoints and experiment outputs locally. The pipeline overwrites matching seed-42 logs and metrics; preserve them first if needed. For individual stages, dataset generation, Slurm examples, and report compilation, see the [experiment guide](project/README.md).
