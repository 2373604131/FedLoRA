# Training and calibration protocol

The [experiment guide](experiments.md) lists the dataset grids, table
definitions and commands. The primary metric is macro top-1 accuracy (All).

## Training

The base model is OpenAI CLIP ViT-B/16. The original visual weights, text
prototypes and logit scale are frozen. Each class has one prompt,
`a photo of a {}.`, with underscores and slashes replaced by spaces.
Each of the 12 visual transformer blocks receives one rank-8 LoRA adapter
on each Q, K and V projection. There are 36 effective updates, with
`D_s = 2 B_s @ A_s`, Kaiming-uniform A, zero B and input dropout 0.25.
Joint training updates 442,368 parameters. FFA-LoRA updates 221,184.

The simulation uses 20 clients and 100 rounds. All clients participate in
round one. An independent `RandomState(seed + 100000)` selects 8 without
replacement in each later round. Each starts from the same current state.
Client seeds are `seed + 1000 * round + client_id`. Participating clients
are weighted by their local training set size.

Each client takes one epoch of fresh SGD, batch size 32, momentum 0.9, weight
decay 0.0005, no Nesterov, retaining the incomplete final batch. The learning
rate is 0.00001 in round one and
`0.001 * (1 + cos(pi * (round - 2) / 99)) / 2` in rounds 2 to 100.
The model uses FP32, disables TF32, and checkpoints activations during training.
Training applies a random resized crop to 224 (scale 0.08 to 1, bicubic), random
horizontal flip and CLIP normalization. Reference and test images use deterministic
CLIP preprocessing. Calibration always loads the global model (GM) from round 100.

## Data and metrics

CIFAR-100-LT starts from the official 50,000 training images. At IF100,
class c contributes `int(500 * 0.01 ** (c / 99))` examples, for 10,847
in total. Classwise Dirichlet allocation uses concentration 0.5 by default,
with boundaries floored after multiplying cumulative proportions by class
size. The balanced 10,000-image test split is unchanged. Head, Middle and
Tail use class IDs 0–29, 30–69 and 70–99.

Places-LT and ImageNet-LT use their official long-tailed training lists directly.
They use classwise client allocation and stable sorting by descending training
frequency. Groups split at floor(0.3 C) and floor(0.7 C). The group sizes are
109/146/110 and 300/400/300, respectively. ImageNet-LT prompts are resolved by
synset ID and encoded in batches of 128.

All, Head, Middle and Tail are percentages averaged equally over classes.
Many, Medium and Few use training counts above 100, from 20 through 100,
and below 20. `All_micro` weights images equally. The additional Balancedness
statistic averages `exp(-(a_i-a_j)^2 / 0.01)` over all ordered class pairs
including the diagonal, using FP64 class accuracies in [0, 1]. Tail-to-head
errors use all true tail images as the denominator.

## G1-P+ calibration

[Calibration](../fedclip/calibration.py) measures the frozen model without
gradients or reference labels. [Federated moments](../fedclip/federated_moments.py)
implements the two client uploads, one server broadcast and closed-form solution.

**Reference sampling.** The calibration protocol revisits all training clients.
For draw r in 0 through 4, client k samples up to 512 local training indices
without replacement using `RandomState(1000 * r + k)`. Take the first
`min(32, n_k)` samples for the main comparison. This gives 640 images per draw
when each client has at least 32. Define α_k as the client's fraction of the
training population. Each sampled image on that client has mass α_k / m_k.
Write E for the weighted average of local means using these masses.

**Module calibration (MC).** For an image x, let h_G and h_{−s} denote
normalized features from the full GM and the GM with only update s removed.
The latter restores the pretrained projection rows. A prefix cache reuses
unchanged transformer blocks. Project the difference onto the C normalized
text prototypes, subtract the mean over classes, and divide by √C to obtain
the vector a_s(x). The response uses cosine scores before logit scaling.
Each μ_s is the population-weighted mean of the clients’ response vectors.

```text
μ_s = Σ_k α_k mean_k(a_s)       b_s = ||μ_s||²
e_s = Σ_k α_k mean_k(||a_s||²)  v_s = max(0, e_s - b_s)
```

The server sums the signed mean vectors before squaring. Opposing client
responses can therefore cancel. The second moment is a single energy per
module. Both moments use the original sample masses throughout.

**Semantic reweighting (SR).** Let q₀ and p_G be the zero-shot and GM softmax
probabilities, computed using CLIP's frozen logit scale in FP64. Each client
uploads its mean q₀. The server broadcasts the aggregate prior π. Each client
computes ρ for the same images and sends the mean numerator, mean denominator,
response means and diagonal energies.

```text
π = E[q₀]                    ρ(x) = mean_c (q₀,c(x) / max(π_c, 1e-12))
p̄ = E[ρ p_G] / E[ρ]
```

**Adaptive gate (AG).** The shared strength uses twice the KL divergence
from the uniform distribution U to this marginal. A probability floor is
applied inside the log.

```text
λ = max(0, 2 mean_c log((1/C) / max(p̄_c, 1e-12)))
w_s = v_s / (v_s + λ b_s)   if the denominator is positive, else 1
W_s* = W_s + w_s D_s
```

Each deployment merges 36 updates into 12 dense attention projection matrices.
Inference uses a single visual path and the original text prototypes. Report
the mean of the five independently measured accuracies. The weights and
predictions are never averaged into an ensemble.

**Communication.** The simulator encodes client and broadcast packets in
little-endian FP32 and aggregates decoded values in FP64. Each nonempty client
uploads C values, receives C, then uploads C + 1 + 36C + 36. The cost per
draw is the sum of these numerical payloads. Offline comparisons such as
`ClientLocal` are separate from the deployed protocol. The simulator provides
no network transport or formal privacy guarantee.

## Baseline conventions

- FedAvg averages A and B separately. FFA-LoRA keeps the original A fixed.
- LoRA-FAIR applies 1,000 B-correction SGD steps at learning rate 0.01 with
  regularization 1. Server RNG uses `seed + 2000000 + round`.
- Fed-GraB* uses SGB/PID with a global training-frequency prior in place of
  norm-based DPA. Each client retains its own controller state.
- FedYoYo estimates effective class counts in two deterministic-view feature
  passes with independent shuffles. The server updates its running counts.
  Each local step mixes the prior with the local frequency (0.1) and uses
  weak and strong views, prior exponent 1.5, temperature 1.5, 50-round warmup
  and masked distillation weight 4. The upstream policy uses a 112-pixel cutout.
- FedPuReL_GM uses the global model variant, temperature-aligned KL and
  per-tensor gradient purification.
- Additional trainers include FedAdam (β₁ = 0.9, β₂ = 0.99, τ = 0.001,
  step 0.01, initial moments 0 and τ²) and a client-local Fed-LIFT adaptation.
- WiSE-FT scales every update by 0.5. LiNeS increases linearly from 0.5 to
  1.0 with depth. `LiNeS-0to1` is a separate comparator. MonoSoup applies Auto
  Effective-Rank to each effective Q/K/V update.

Training and calibration are separate. The released calibration rule is fixed
and uses no test labels during fitting. Earlier method development considered
benchmark feedback when choosing the gate, reference cap and semantic weighting.
