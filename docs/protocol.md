# Reproduction protocol

This page describes the shared protocol. Declared supplementary grids, controls,
statistical units and commands are in [experiments.md](experiments.md).

## Model and training

- OpenAI CLIP ViT-B/16, frozen visual backbone, frozen text embeddings and logit scale.
- Prompt: `a photo of a {}.`; underscores and slashes in class names become spaces.
- LoRA on Q, K and V in all 12 visual transformer blocks; rank 8, scale alpha/r = 2,
  input dropout 0.25; Kaiming-uniform A and zero B. Joint training has 442,368
  trainable parameters; FFA-LoRA trains the 221,184 B parameters.
- FP32, TF32 disabled, activation checkpointing across all adapted blocks.
- 20 clients, 100 rounds. Round 1 uses all clients; later rounds sample 8 without
  replacement using `RandomState(seed + 100000)`.
- One local epoch, batch size 32, keep the final incomplete batch. Fresh SGD per
  client per round, momentum 0.9, weight decay 0.0005, no Nesterov.
- Round 1 learning rate: 0.00001. For rounds 2 through 100:
  `0.001 * (1 + cos(pi * (round - 2) / 99)) / 2`.
- Client seed: `seed + 1000 * round + client_id`. Aggregation weights are client
  training sample counts normalized over participating clients.
- Training uses random resized crop to 224 (scale 0.08 to 1), bicubic
  interpolation, random horizontal flip and CLIP normalization. Reference and
  test images use the deterministic CLIP preprocessing transform.
- The primary model is the round-100 checkpoint. Test scores do not select
  rounds, learning rates, module coefficients, or baseline parameters.

## Data

CIFAR-100-LT is sampled from the official 50,000-image training set, with
`int(500 * 0.01 ** (class_id / 99))` images per class in class-ID order.
Client assignment is classwise Dirichlet, default concentration 0.5. The test set
is the official balanced 10,000-image test split. Head/Middle/Tail use class IDs
0-29 / 30-69 / 70-99.

Places-LT uses the official long-tail training list without additional long-tail
subsampling. Client assignment uses the same training-only Dirichlet procedure.
Head/Middle/Tail are the top 30%, next 40%, and remaining classes sorted by
descending training frequency with stable tie-breaking.

All grouped accuracies are macro averages over classes present in the test set.
Many/Medium/Few use training counts >100, 21-100, and <=20. `All_micro` is also
reported separately. Accuracy values in the evaluation CSV are percentages.

## G1-P

For each client, sample up to 256 local training images uniformly without labels,
with `RandomState(42 + client_id)`. Let `p_k = n_k / sum_j n_j`; each reference
image from client k has weight `p_k / m_k`.

For each of the 36 Q/K/V modules, compare the full adapted encoder with the
encoder omitting that module's effective update. Project the normalized feature
difference onto the fixed text features, center across classes, and divide by
the square root of the number of classes. These vectors are the module responses.

Compute client means and then aggregate them with p_k. Let M contain the global
mean responses and S the global second-moment Gram matrix. With fixed lambda=1:

`w_s = clip(1 - ||M[:, s]||^2 / S[s, s], 0, 1)`

A module with zero response energy receives weight 1. There is no epsilon,
test-fitted parameter, SVD, or layer-index rule in G1-P. The final visual
projection is `W_s + w_s * (2 * B_s @ A_s)`. Calibration saves these actual merged
projection matrices. Reference statistics are computed before test evaluation.

The implementation simulates clients locally. Linear aggregation of moments is
compatible with secure aggregation, but a network or cryptographic secure
aggregation protocol is not implemented here.

## Baseline conventions

- FFA-LoRA copies the initial A factors exactly; only B is optimized and averaged.
- LoRA-FAIR uses 1,000 SGD correction steps, learning rate 0.01, regularization 1,
  and sample-weighted client aggregation. Its server RNG is
  `seed + 2000000 + round`.
- Fed-GraB means **Fed-GraB*** in comparisons: SGB/PID with a global
  training-frequency prior in place of the original norm-based DPA. It accesses
  training class histograms and retains per-client controller state. This extra
  prior information is specific to this adaptation, not an input to G1-P.
- FedPuReL_GM uses only the global-model variant, temperature-aligned KL, and
  per-tensor gradient purification. The common scale, data partition and isolated
  optimizer states above define this reproduction, rather than all defaults of
  the upstream implementation.
- Fed-LIFT is a federated local logit-adjustment adaptation: each client uses its
  own empirical class prior; it is not the entire centralized LIFT pipeline.
- FedAdam uses beta1=0.9, beta2=0.99, tau=0.001, server step size 0.01, initial
  first moment 0, and initial second moment tau squared.
- WiSE-FT scales all effective updates by 0.5. LiNeS scales layers linearly from
  0.5 to 1.0; `LiNeS-0to1` also evaluates the 0.0 to 1.0 direction used in the
  Dir 1.0 / 0.1 comparisons. MonoSoup uses Auto Effective-Rank on each Q/K/V update.

## Reproducibility limits

Seeds, splits, initialization, protocol, runtime versions, and source hashes are
recorded in generated run files. Resume restores the server optimizer and
Fed-GraB controller state where applicable. Use the same code and environment
when resuming. Hardware and numerical-library differences can still change
floating-point trajectories; full benchmark reproduction requires the datasets,
pretrained model, and complete training runs.
