# Reproducing SCG-LM

The public release includes the model code, training configurations, corpus manifests, experiment records and the data behind the figures. For the shortest path to inference, use the [README example](README.md#try-the-submitted-model).

## Setup (fresh clone)

From the repository root, create a Python 3.10 environment and install the versions used for the training run.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock.txt
```

The CPU demo uses the [published weights](checkpoints/README.md). Corpus preparation additionally needs fastText. The official evaluator checks the Git revision of the upstream harness.

```bash
python -m pip install --target vendor/pydeps fasttext-numpy2-wheel==0.9.2
git clone --branch v0.4.12 --depth 1 https://github.com/EleutherAI/lm-evaluation-harness.git vendor/lm-evaluation-harness
```

## Code map

| Stage | Code | Configuration |
| --- | --- | --- |
| 1. Base corpus, byte-level BPE tokenizer, benchmark-exclusion index | `src/scglm/prepare_data.py` | [configs/data.json](configs/data.json) |
| 2. Extension corpus (URL/exact/MinHash dedup, filtering) | `src/scglm/prepare_extension.py` | [configs/data_extension.json](configs/data_extension.json) |
| 3a. Download new pinned sources | `src/scglm_v2/download.py` | [v2/configs/prep.json](v2/configs/prep.json) |
| 3b. Benchmark-train texts (classifier positives + held-out development items) | `src/scglm_v2/benchmarks.py` | same |
| 3c. Targeted-slice classifier | `src/scglm_v2/targeted.py` | same |
| 3d. Tokenizer decision (study; kept V1's) | `src/scglm_v2/tokenizer_study.py` | same |
| 3e. Corpus build: filter, dedup, route, tokenize, manifest | `src/scglm_v2/build.py`, `sources.py`, `common.py` | same |
| 4. Pretraining (WSD, compile) + auto-resume | `src/scglm/{model,data,train}.py`, `src/scglm_v2/train.py`, [scripts/supervise_main.sh](scripts/supervise_main.sh) | [v2/configs/main.json](v2/configs/main.json), [configs/model.json](configs/model.json) |
| 5a. Development-only endpoint selection | `src/scglm_v2/devevaluate.py`, `select_endpoint.py` | rule in [v2/phases/final_selection/registration.json](v2/phases/final_selection/registration.json) |
| 5b. Official evaluation (pinned protocol) | [scripts/run_final_evaluation.py](scripts/run_final_evaluation.py), `scripts/validation_history.py`, `src/scglm/evaluate.py`, `vendor/lm-evaluation-harness` | [configs/evaluation.json](configs/evaluation.json) |
| 5c. Comparison with the V1 baseline | `src/scglm_v2/v1_vs_v2.py` | same registration |
| 6. Demo, figures, verification | [scripts/demo.py](scripts/demo.py), `src/scglm_v2/figures.py`, [scripts/verify_v2.py](scripts/verify_v2.py) | — |
| 7a. Task tuning on the benchmarks' train splits (harness format) | `src/scglm_v2/task_format.py`, `task_tune.py`, [scripts/run_task_tune.sh](scripts/run_task_tune.sh) | [v2/phases/task_tune/config.json](v2/phases/task_tune/config.json) |
| 7b. Development-only selection of tuned candidates; WiSE-FT interpolation | `src/scglm_v2/task_select.py`, `wiseft.py`, [scripts/run_wiseft.sh](scripts/run_wiseft.sh) | [v2/phases/wiseft/config.json](v2/phases/wiseft/config.json) |

**Frozen files**

- **The recorded `src/scglm` modules** are kept byte-identical to the hashes in the [training run record](v2/phases/main/run.json). The official protocol also pins `src/scglm/evaluate.py`.
- **`scripts/run_final_evaluation.py` and `validation_history.py`** are the runner whose hash is in every evaluation record. Its `--selection-record` help text still names V1's `scripts/select_endpoint.py`; V2 produces that record with `scglm_v2.select_endpoint`.
- **V1's CLI default:** `scglm.train` keeps `configs/train_baseline.json` as its default `--config`. V2 always calls `scglm_v2.train` with an explicit config.

## Verification

Run the CPU test suite with `python -m pytest`. After downloading the weights, run the [integrity checks](checkpoints/README.md) for the submitted and base checkpoints. Regenerate the nine submission figures from the committed experiment records with `PYTHONPATH=src python -m scglm_v2.figures`.

## Reproduce

Preparation writes corpora under `v2/data/` and training writes checkpoints under `v2/runs/`. Both are local working directories. The published run records and evaluation summaries live in [v2/phases](v2/phases/). For another run, use separate output directories for your data, checkpoints and selection results.

```bash
export PYTHONPATH=src:vendor/pydeps
# Stages 1-2: V1 data lineage (tokenizer, exclusion index, extension text reused by V2)
python -m scglm.prepare_data --config configs/data.json
python -m scglm.prepare_extension --config configs/data_extension.json
# Stage 3: V2 corpus
python -m scglm_v2.download --config v2/configs/prep.json
python -m scglm_v2.benchmarks --config v2/configs/prep.json
python -m scglm_v2.targeted --config v2/configs/prep.json
python -m scglm_v2.tokenizer_study --config v2/configs/prep.json
python -m scglm_v2.build --config v2/configs/prep.json --stage reused --workers 36
python -m scglm_v2.build --config v2/configs/prep.json --stage new --workers 20
python -m scglm_v2.build --config v2/configs/prep.json --stage manifest
# Stage 4: pretraining on one GPU (about 32 h at ~395k tokens/s)
CUDA_VISIBLE_DEVICES=<gpu> python -m scglm_v2.train --config <copy of v2/configs/main.json with a new run_dir>
#   decay: write <run_dir>/decay.json atomically, e.g. {"decay_start_step": 617981, "decay_steps": 68664}
#   resume: add --resume <run_dir>/checkpoint_latest.json   (scripts/supervise_main.sh automates this for v2/runs/main)
# Stage 5: selection (development data only), official evaluation, V1 comparison
python -m scglm_v2.select_endpoint --baseline <run_dir> --out <new>/selection.json --device cuda
python scripts/run_final_evaluation.py --final-evaluation --model <run_dir>/export \
    --selection-record <new>/selection.json --device cuda:0 --output <fresh dir> --history-dir <history dir>
python -m scglm_v2.v1_vs_v2 --v2-summary <fresh dir>/summary.json --out <new>/v1_vs_v2.json
# Stage 7: task tuning of the V2 export (submitted model = arm lr2e-5_r0.5, epoch 3); copy the config and set new data_dir/run_dir values
python -m scglm_v2.task_tune prepare --config <copy of v2/phases/task_tune/config.json>
CUDA_VISIBLE_DEVICES=<gpu> python -m scglm_v2.task_tune train --config <copy> --arm lr2e-5_r0.5
python -m scglm_v2.task_select --config <copy> --out <new>/selection.json --device cuda
#   the official runner resolves dataset revisions online: do not set HF_HUB_OFFLINE for it
# Stage 6
python -m scglm_v2.figures
python scripts/demo.py --prompt "The water cycle begins when"
```

Actual execution of the selected model: [v2/phases/](v2/phases/) (registration, report, status and dated events per phase) and [TRAINING_PHASES.md](TRAINING_PHASES.md). In the frozen records, launch commands from before 2026-10-01 used `PYTHONPATH=src:v2/src` (the code was in `v2/src/scglm_v2/` then); module names are unchanged.
