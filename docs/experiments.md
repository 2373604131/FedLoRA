# Experiment reproduction guide

Run commands from the repository root after installing `requirements.txt`. The
recipes contain only settings, not measured results. No archived report,
checkpoint, private cluster account, or internal approval file is required.

## Coverage and commands

| Recipe | Scope | Required training |
| --- | --- | --- |
| `main.json` | CIFAR-100-LT / Places-LT, seven backbones and fixed deployments | 14 runs |
| `heterogeneity.json` | CIFAR Dirichlet 1.0, 0.5, 0.1 | FedAvg, LoRA-FAIR, FedPuReL_GM per concentration |
| `ablation.json` | GM, UNI, LYR, MAG, SHF, Ours; fixed CIFAR split | FedAvg seeds 42, 43, 44 |
| `imbalance.json` | CIFAR IF 1, 50, 100, 200, 500 | FedAvg, LoRA-FAIR, FedPuReL_GM per IF |
| `lambda.json` | λ = 0, 0.25, 0.5, 1, 2, 4 | Fed-GraB* / FedPuReL_GM on two datasets |
| `interventions.json` | 36 single-module removals, V depth scans, matched UNI, gain decomposition | Reuses the three ablation backbones |
| `training_deployment.json` | Full training versus disabling layers 9–12 V during training; post-training depth interventions | Two CIFAR FedAvg runs |
| `centralized.json` | Same per-round sample union and minibatch sizes in centralized/federated training, Dir 1.0 | Two CIFAR FedAvg runs |
| `pareto.json` | Head–Tail interpolation curves | CIFAR FedAvg / LoRA-FAIR, Places FedAvg |
| `reference_budget.json` | Caps 16, 32, 64, 128, 256; five independent reference draws | One fixed CIFAR FedAvg checkpoint |

All runs have 100 rounds. Counts in the last column describe independent model
configurations; recipes reuse the same case directory where settings coincide.
`reference_budget.json` implements the prescribed supplemental budget design; it
does not represent a previously completed benchmark or supply measured values.

For each recipe, inspect the plan and then execute:

```bash
python -m fedclip.reproduce experiments/main.json
python -m fedclip.reproduce experiments/main.json --download --execute
python -m fedclip.reproduce experiments/heterogeneity.json --download --execute
python -m fedclip.reproduce experiments/ablation.json --download --execute
python -m fedclip.reproduce experiments/imbalance.json --download --execute
python -m fedclip.reproduce experiments/lambda.json --download --execute
python -m fedclip.reproduce experiments/interventions.json --download --execute
python -m fedclip.reproduce experiments/training_deployment.json --download --execute
python -m fedclip.reproduce experiments/centralized.json --download --execute
python -m fedclip.reproduce experiments/pareto.json --download --execute
python -m fedclip.reproduce experiments/reference_budget.json --download --execute
```

For recipes containing Places-LT, supply its files if they are not in the defaults:

```bash
python -m fedclip.reproduce experiments/lambda.json --places-data data/places --places-train-list data/places/Places_LT_train.txt --places-test-list data/places/Places_LT_test.txt --execute
```

All recipes accept `--output`, `--data`, `--model-cache`, `--device`, and
`--workers`. `--stage train` resumes training without automatically evaluating;
`--stage ablation`, `--stage lambda`, etc. run a single study after preparation,
training and calibration are complete. A failed command stops the queue.

Fixed evaluations include both LiNeS 0.5→1 (`LiNeS`) and 0→1 (`LiNeS-0to1`).
The latter preserves the comparator used by the Dir 1.0 / 0.1 heterogeneity
experiments. The reported rule must be identified explicitly when comparing rows.

## Six-row ablation

Training seeds are **42, 43, 44**, while the data seed stays **42**. The
initialization and participant sequence vary with the training seed; class
subsampling and client membership do not. The reference plan is fixed at up to
256 images per client with `RandomState(42 + client_id)`.

Let `b_s = ||M[:,s]||²`, `e_s = S[s,s]`, and `r_s = b_s/e_s` with the declared
zero-energy handling. The control shrinkage scores are:

| Variant | Definition |
| --- | --- |
| GM | Original endpoint, w=1 |
| UNI | Same shrinkage score for every module |
| LYR | Per-layer sum(b)/sum(e), shared across Q/K/V |
| MAG | e/mean(e) |
| SHF | Permute r within Q, K and V independently across 12 layers |
| Ours | Frozen module G1-P weights |

UNI/LYR/MAG/SHF use `w=1-min(1,c*r)`. The nonnegative scalar c matches
`sum_s e_s*(1-w_s)²` to Ours, with relative tolerance 1e-8. This is the
independent-module response budget, not the nonlinear joint model displacement.
Unreachable budgets are recorded and prevent a complete summary.

SHF uses 20 permutations per training seed, with `RandomState(1000+j)` for
j=0..19, drawing Q, K, V permutations in that order. Each merged model is
evaluated separately. The report first averages permutations within each
training seed, then reports the mean and sample standard deviation (ddof=1)
across the three training seeds. It also writes paired control-minus-Ours
differences. Missing seeds or permutations fail the complete-table check.

## IF, lambda and depth controls

IF100 reproduces the original 500-to-5 class counts. Other long-tail settings use
`int(500*(1/IF)**(c/99))`. IF1 uses **108 images per class**, approximately matching
the long-tail sample budget. Nominal IF200 has an effective maximum/minimum ratio
of 250 after flooring. Sample totals are 10,800 / 12,608 / 10,847 / 9,502 / 8,155
for the five IF settings. Keep the original floor-based Dirichlet boundaries,
including singleton-class assignment, and fixed class-ID Head/Middle/Tail bands.

For lambda sensitivity, let `v=e-b`. The rule is `w=v/(v+lambda*b)` with the
original zero-energy handling and clipping. Lambda 0 gives w=1; lambda 1 is the
main G1-P rule. All declared values are evaluated; test scores do not choose a
lambda for the main method.

`--disable-deep-v` bypasses both the V adapter and its input dropout in layers
9–12 and excludes its factors from optimization. The inactive slots are retained
in checkpoints, with B identically zero. The control transmits the full factor
state in the simulator; do not infer a communication saving from its lower
trainable-parameter count. This diagnostic intervention is distinct from the
automatic G1-P formula.

`--mode central` shuffles the selected clients' image union once per round, then
slices it by the exact ordered list of their original minibatch sizes. Thus the
sample presentations, SGD updates and round LR schedule match the federated
control. Momentum resets per virtual round. Centralized training has no simulated
client/server communication.

## Mechanism, tradeoff and budget analyses

`interventions` evaluates every single Q/K/V module removal on the full test
split, plus shallow/middle/deep V removals and V boundary scans. It writes module
responses, update norms, signed head–tail projections and real ΔAll/ΔHead/ΔTail.
Spearman associations include all modules, V-only, and the set excluding 12V.
These are descriptive associations, not independent training replicates.

GM/UNI/Ours predictions are paired with zero-shot predictions. All eight
correctness states are saved. Gains use class-balanced group denominators and
verify the identity `ΔAcc=100*(p101+p001-p110-p010)`. Cross-group Tail→Head and
Head→Tail error rates use all true samples of the corresponding group.

Head–Tail curves use beta=0,0.1,...,1 for uniform WiSE-FT, WiSE-FT times the
LiNeS 0.5→1 direction, and WiSE-FT times frozen G1-P. The supplementary LiNeS
0→1 direction uses the full grid on CIFAR FedAvg and only beta=1 in the other
two panels, matching the declared study. `--study-variant extended` exposes
the complete secondary curve explicitly.

The reference-budget runner declares reference seeds **1001–1005**. Each repeat
draws a fresh maximum-256 pool from each client's complete training indices;
smaller budgets use nested prefixes of that pool. Every budget recomputes fresh
responses, with population weights n_k/N, and saves its sampling plan. It reports
mean/SD across reference draws at a fixed trained checkpoint. Calibration timing
includes fresh image reading, preprocessing, responses, statistics, fit and merge
with the model already resident; test evaluation and model loading are separate.
No cached subset timing is substituted for a real response pass.

## Summaries and figures

```bash
python -m fedclip.report --input runs/reproduction --output runs/summary
python -m fedclip.plot --input runs/summary --output figures
```

The summary includes main results, ablation per-seed / mean-SD / paired tables,
lambda and IF measurements, module diagnostics, gain decompositions, budget
tables, and time/communication records when corresponding runs exist. Balancedness
uses FP64 class accuracies in [0,1], sigma=0.01, and all ordered class pairs,
including the diagonal; this is the declared evaluation convention, not an
assertion about an upstream default.

Studies enter the aggregate report only after their completion record has been
written. An interrupted study can reuse its checked prediction caches on rerun.

The plotting command creates only plots supported by available generated tables:
ablation, lambda, IF curves, depth scans, training controls, Head–Tail trajectories, module diagnostics, gain
decomposition, module-weight heatmaps, and reference-budget figures. Exports are
PDF/SVG/PNG. Diagnostic plots and all outputs remain ignored by Git.

Communication figures are logical numerical payloads in a local simulation, not
measured network traffic. FFA-LoRA's trainable B payload is counted separately
from the full checkpoint state; the Fed-GraB* prior has a separate one-time
upload/broadcast record. G1-P records FP64 M, mu and upper(S) client payloads.

## Validation status

The supplement has automated protocol/math tests and synthetic end-to-end
checks: 20 unit checks, a tiny-model three-seed ablation pipeline, and real CLIP
GPU execution on 12 synthetic images for two training rounds and the analysis
stages. CPU checks used PyTorch 2.11; the GPU check used PyTorch 2.10. These are
execution checks, not validation under the pinned PyTorch 2.6 benchmark environment.
Complete 100-round dataset experiments and equality with the paper's
reported numbers have **not** been rerun for this packaging change. A script's
presence, passing tests, and an original experiment result are different forms of
evidence; no benchmark outcome is inferred from the synthetic checks.

Protocol and source signatures prevent mixing runs. Use a new output directory
when upgrading from a different source revision; retain that revision to resume
its old checkpoints.
