# FedLoRA

Post-training calibration for federated CLIP/LoRA on long-tailed image
classification. The main method, **G1-P+ (MC + AG + SR)**, estimates how much
of each update's effect is shared across images. It adjusts the strength of
calibration using the global model's predictions on semantically reweighted
reference images. The result is a single merged visual encoder.

The release includes training, deployment, evaluation and figure scripts for
CIFAR-100-LT, Places-LT and ImageNet-LT. It contains no datasets, checkpoints,
predictions or paper results.

- [Method and training protocol](docs/protocol.md)
- [Experiment recipes, tables and diagnostics](docs/experiments.md)
- [Attribution and dependencies](THIRD_PARTY_NOTICES.md)

## Install

Use Python 3.10 in a virtual environment. From the repository root, run

```bash
python -m venv .venv
# Linux or macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

Choose the [PyTorch wheel](https://pytorch.org/get-started/previous-versions/#v260)
that matches your system. The benchmark uses CUDA. Small development runs can
use `--device cpu --workers 0`. OpenAI CLIP downloads ViT-B/16 into
`cache/models/` on first use.

## Run one CIFAR-100-LT experiment

```bash
python -m fedclip.run prepare --download
python -m fedclip.run train --method FedAvg --resume
python -m fedclip.run calibrate --method FedAvg
python -m fedclip.run evaluate --method FedAvg
```

The default directory is `runs/cifar100-dir05-seed42/`. Preparation fixes the
long-tailed subset, client assignments, participation and initialization.
Training resumes at round boundaries. Use `--stop-round 1` on the first
training call for a quick check. Calibration requires round 100.

Each of the five draws uses up to 32 unlabeled training images per client.
Calibration saves each draw's sampling plan, global moments, adaptive gate and
36 coefficients. The draw-0 merged projection matrices are in
`FedAvg/calibration/merged_projections.pt`. Evaluation scores each merged model
individually. See `FedAvg/evaluation/metrics.csv` for means and
`draw_metrics.csv` for individual measurements. `G1-P+` is the complete method.
`G1-P` is the fixed-strength control with λ = 1.

## Prepare additional inputs

CIFAR-100 is available through `--download`. To use the full recipe grid,
prepare the following inputs once.

- **Places-LT**. Follow the [OLTR dataset instructions](https://github.com/zhmiao/OpenLongTailRecognition-OLTR#datasets).
  Place the images under `data/places/` so the paths in
  `Places_LT_train.txt` and `Places_LT_test.txt` resolve there. Keep both lists
  in the same directory. Category names are derived from the official paths.
- **ImageNet-LT**. Provide the ImageNet images under `data/imagenet/` with
  `train/<synset>/` and `val/<synset>/` subdirectories. Run the metadata command
  below to fetch the public LT lists and build `clip_classes.json` by matching
  WordNet IDs to OpenAI CLIP names. This command downloads no images.
- **FedYoYo**. The second command retrieves the exact upstream augmentation
  policy into `cache/fedyoyo/`. The training command can also fetch it with
  `--download`. The file is checked against the pinned SHA-256 before loading.

```bash
python -m fedclip.assets imagenet
python -m fedclip.assets fedyoyo
```

The metadata helper verifies each source and reuses local files. For offline
setup, place the two ImageNet-LT lists, CLIP prompt notebook (`clip.ipynb`)
and WordNet index (`index.json`) in the metadata directory before running it.
Sources and checksums are listed in [assets.py](fedclip/assets.py).

## Reproduce the paper experiments

Recipes print commands by default. Add `--execute` to run them. This example
runs the six trainers on CIFAR-100-LT only, then collects and plots the outputs.

```bash
python -m fedclip.reproduce experiments/main.json --dataset cifar100 --download --execute
python -m fedclip.report --input runs/reproduction --output runs/summary
python -m fedclip.plot --input runs/summary --output figures
```

Omit `--dataset` for all datasets in a recipe. Use
[main.json](experiments/main.json) for Table 1,
[post_training.json](experiments/post_training.json) for Table 2 and its
FedAdam extension, and [ablation.json](experiments/ablation.json) for Table 3.
See the [experiment guide](docs/experiments.md) for the full commands, data
paths, matched controls, budget scans and aggregation rules. The
[deep V analysis](docs/experiments.md#deep-v-analysis) adds the direction and
matched score suppression panels.

Recipes share matching checkpoints under `runs/reproduction/`. Keep the same
code, environment and run settings when resuming. Use a fresh output directory
when switching from the previous fixed G1-P release. The earlier release is
available at [7de268e](https://github.com/2373604131/FedLoRA/tree/7de268efb7f694c7f57ba7d66e53d3827b7f8879).

## Checks

```bash
python -m unittest discover -s tests -v
python -m fedclip.run --help
```

The tests use synthetic inputs. They cover client aggregation, gate direction,
energy decomposition, reference sampling, training, resume and paired statistics.
Full benchmark reruns require the datasets and complete training schedules.

The original MIT license and attribution are retained in [LICENSE](LICENSE).
