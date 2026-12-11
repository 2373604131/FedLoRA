# Federated CLIP/LoRA with G1-P

Source code for module-level G1-P deployment calibration of federated CLIP/LoRA
models on CIFAR-100-LT and Places-LT. The pipeline trains a global model, estimates
module responses using unlabeled local training images, and merges calibrated
LoRA updates into one global visual encoder.

This repository contains the implementation, reproduction commands, and small
tests. Datasets, pretrained weights, trained adapters, predictions, and experiment
results are generated or obtained separately.

The main comparisons and supplementary experiment recipes are listed in
[docs/experiments.md](docs/experiments.md). They include the three-seed ablation,
client heterogeneity and imbalance-factor studies, lambda sweep, module/depth diagnostics, training-versus-
deployment control, head-tail curves, and reference-budget protocol.

## Installation

Use Python 3.10 and a virtual environment. From the repository root:

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

The CUDA command follows the [PyTorch version-specific installation instructions](https://pytorch.org/get-started/previous-versions/#v260).
Choose the matching CPU or CUDA wheel if required by your machine. Training is
intended for a CUDA GPU; `--device cpu` is available for small development runs.
The [official OpenAI CLIP package](https://github.com/openai/CLIP) is pinned to a
source commit. Its ViT-B/16 weights download into `cache/models/` on first use.

## CIFAR-100-LT

Run all commands from the repository root. The default setting is Dirichlet
0.5, seed 42, imbalance factor 100. Preparation creates the training subset,
client partitions, round participation schedule, and shared LoRA initialization.

```bash
python -m fedclip.run prepare --download
python -m fedclip.run train --method FedAvg
python -m fedclip.run calibrate --method FedAvg
python -m fedclip.run evaluate --method FedAvg
```

Outputs go to `runs/cifar100-dir05-seed42/`. Training saves its own checkpoints;
calibration reads the final round-100 checkpoint and writes 36 G1-P module
weights plus merged projection matrices. Evaluation writes a CSV with macro
All/Head/Middle/Tail and Many/Medium/Few accuracies, and per-image predictions.
Test data are read only during evaluation, after calibration weights are fixed.

To interrupt at a round boundary and resume:

```bash
python -m fedclip.run train --method FedAvg --stop-round 1
python -m fedclip.run train --method FedAvg --resume
```

Use the same `--dataset`, `--seed`, `--concentration`, `--output`, and environment
for all stages of a run. Use a separate output directory when changing the
protocol. `--workers 0` can help when multiprocessing is unavailable.

For paired training-seed experiments, explicitly set `--data-seed 42`. This holds
client membership fixed while `--seed` controls initialization, participation,
minibatches, augmentation, and dropout. CIFAR `--imbalance` supports 1, 50, 100,
200 and 500; the balanced IF1 control uses 108 images per class.

## Experiment recipes and figures

Recipes print their complete command plan by default. Add `--execute` to run it:

```bash
python -m fedclip.reproduce experiments/ablation.json --download
python -m fedclip.reproduce experiments/ablation.json --download --execute
python -m fedclip.report --input runs/reproduction --output runs/summary
python -m fedclip.plot --input runs/summary --output figures
```

Use the other recipes under `experiments/` for the main tables and supplementary
studies. Each recipe trains its required models from scratch when checkpoints
are absent. Matching cases share output directories across recipes. Training
resumes its own completed rounds; study prediction caches are checked against
their protocol. `--stage` selects one stage when prerequisites already exist.
The report command exports CSVs, including paired ablation statistics; the plot
command exports PDF, SVG and PNG from those CSVs. No plotted measurements or
experiment results are embedded in the source tree.

## Baselines

Change `--method` in the train, calibrate, and evaluate commands to reproduce a
different backbone under the same split and initialization:

| CLI method | Training / aggregation |
| --- | --- |
| `FedAvg` | Sample-weighted averaging of LoRA factors |
| `FFA-LoRA` | Fixed initial A, train and aggregate B |
| `LoRA-FAIR` | Factor averaging followed by the FAIR B correction |
| `Fed-GraB` | Fed-GraB* adaptation using a global training-frequency prior |
| `FedPuReL_GM` | Temperature-aligned KL and per-tensor gradient purification |
| `Fed-LIFT` | Client-local logit adjustment with factor FedAvg |
| `FedAdam` | FedAdam server update on LoRA factors |

`evaluate` compares the same completed backbone with Zero-Shot, Unedited-GM,
G1-P, WiSE-FT (0.5), both LiNeS directions (0.5 to 1.0 and 0.0 to 1.0),
and MonoSoup (Auto Effective-Rank).
The baselines use the common protocol described in [docs/protocol.md](docs/protocol.md);
adaptations are documented there and in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Places-LT

Obtain the Places images and `Places_LT_train.txt` / `Places_LT_test.txt` from
the [OLTR dataset instructions](https://github.com/zhmiao/OpenLongTailRecognition-OLTR#datasets).
Keep the official image paths and class IDs. Set `--data` to the image root so
that paths in the lists resolve relative to it. Class names are derived from
the standard Places category directory names.

```bash
python -m fedclip.run prepare --dataset places --data data/places --train-list data/places/Places_LT_train.txt --output runs/places-dir05-seed42
python -m fedclip.run train --dataset places --data data/places --train-list data/places/Places_LT_train.txt --output runs/places-dir05-seed42 --method FedAvg
python -m fedclip.run calibrate --dataset places --data data/places --train-list data/places/Places_LT_train.txt --output runs/places-dir05-seed42 --method FedAvg
python -m fedclip.run evaluate --dataset places --data data/places --train-list data/places/Places_LT_train.txt --test-list data/places/Places_LT_test.txt --output runs/places-dir05-seed42 --method FedAvg
```

## Validation and layout

```bash
python -m unittest discover -s tests -v
python -m fedclip.run --help
```

Tests use small synthetic models and images; they require no dataset, pretrained
weights, or private experiment files. They cover moment aggregation, dense merging,
label-free reference loading, baseline training, and round-boundary resume.
They do not replace complete 100-round dataset experiments.

Supplementary tests cover matched ablation budgets, the lambda formula, fixed
partitions across training seeds, the IF sample counts, disabled-V gradients,
centralized minibatch budgets, reference sampling, statistical units, and recipes.
This release adds runnable experiment scripts; full dataset runs and agreement
with paper numbers have not been revalidated after this packaging change.

| Location | Purpose |
| --- | --- |
| `fedclip/run.py` | Reproduction CLI |
| `fedclip/runtime.py`, `partition.py`, `places.py` | Data and model preparation |
| `fedclip/model.py`, `architecture.py` | Frozen CLIP with Q/K/V LoRA |
| `fedclip/training.py`, `baselines.py`, `protection.py`, `fedgrab.py` | Training methods |
| `fedclip/moments.py`, `responses.py`, `calibration.py` | Module-level G1-P |
| `fedclip/evaluation.py` | Fixed deployment comparisons and metrics |
| `docs/protocol.md` | Reproduction settings and method boundaries |
| `experiments/`, `fedclip/reproduce.py` | Declared experiment grids and runner |
| `fedclip/studies.py`, `ablation_weights.py`, `lambda_weights.py` | Supplementary experiments |
| `fedclip/analysis.py`, `report.py`, `plot.py` | Diagnostics, statistics and figure export |

The original repository's MIT license and attribution are retained. See
[LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
