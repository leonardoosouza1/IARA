# Garimpo-Guided Training

> Pruning DURING training, not after. Using the Lei do Garimpo (RIC) as a
> principled threshold for which parameters are paying their cost and which
> are free-riding on noise.
>
> Updated: 2026-12-15.

---

## 1. The Core Idea

### The standard approach (and its waste)

Standard deep learning training follows a **two-phase** pattern:

```
Phase 1:  Train ALL N parameters for K steps  →  full cost = N·K
Phase 2:  Prune the trained model             →  keep M << N parameters
```

The pruning literature (Lottery Ticket, SparseGPT, Wanda) confirms that
the pruned model can match or approach the full model's quality. But the
COST was paid in Phase 1 — you trained N parameters when only M mattered.

**The waste is proportional to (N − M) · K.** For typical pruning ratios
(50–90%), this is 50–90% of the total compute. Billions of FLOPs spent
updating parameters that will be thrown away.

### Garimpo-Guided Training: prune as you go

Instead of two phases, one continuous process:

```
Step 0..W:          Warm-up. Train all N parameters.
                    (The model needs to explore before we can judge.)

Step W:             First Garimpo evaluation.
                    Measure σ² (noise variance) from recent loss.
                    For each neuron j: compute cost_j = 2σ²·ln(fan_in_j).
                    For each neuron j: compute contribution_j.
                    If cost_j > contribution_j: FREEZE j.

Step W+P, W+2P, …: Repeat Garimpo evaluation every P steps.
                    As σ² drops (training converges), more neurons
                    may become prunable. Frozen neurons may also
                    be REVIVED if conditions change.

Result:             Same final quality, but 60–80% of effective compute.
                    Active parameter count declines over training.
```

The key insight: **the Garimpo penalty is a principled, information-theoretic
threshold** — not a magic number, not a heuristic, not a percentile. It
answers the precise question: "is this neuron's contribution larger than
what we'd expect from pure noise, given how many neurons we searched?"

---

## 2. Mathematical Foundation

### 2.1 The Risk Inflation Criterion (RIC)

**Source:** Foster & George, "The Risk Inflation Criterion for Multiple
Regression," *Annals of Statistics*, 1994.

**Setup:** You have data `y = Xβ + ε` where `ε ~ N(0, σ²I)`, and you want
to select which of `p` predictor variables to include.

**The RIC model selection criterion:**

```
RIC(k) = RSS(k) + 2σ² · k · ln(p)
```

Where:
- `RSS(k)` = residual sum of squares with `k` variables included
- `σ²` = noise variance
- `k` = number of selected variables
- `p` = total number of candidate variables

**Interpretation:** The penalty `2σ²·k·ln(p)` has two parts:
- `2σ²·k` = the AIC penalty (overfitting cost of k parameters)
- `ln(p)` = the SEARCH multiplier (searched among p candidates)

For a SINGLE candidate, the threshold for inclusion is:

```
Δ_j = improvement from including variable j

Include j if Δ_j > 2σ²·ln(p)
```

This is the **per-variable Garimpo threshold**.

### 2.2 Extreme value origin

Why `2σ²·ln(p)`? From extreme value theory.

If you draw `p` independent samples from `N(0, σ²)`, the expected maximum
follows the Gumbel distribution with:

```
E[max(Z₁², Z₂², …, Zₚ²)] ≈ 2σ² · ln(p)    for large p
```

**Proof sketch:**
- `P(Z² > t) = P(|Z| > √t) = 2(1 - Φ(√t/σ))`
- `P(max Z² ≤ t) = [1 - 2(1-Φ(√t/σ))]^p`
- Setting `P(max Z² ≤ t) = 1/2` and solving: `t ≈ 2σ²·ln(p)`

So `2σ²·ln(p)` is the **expected best performance of pure noise**. Any
result below this threshold is indistinguishable from the best of p
random guesses.

### 2.3 Connection to the Universal Threshold

Donoho & Johnstone (1994) independently derived the same formula for
wavelet denoising:

```
λ_universal = σ · √(2·ln(n))
```

This is the soft-thresholding level that optimally separates signal from
noise in the wavelet domain. Squaring: `λ² = 2σ²·ln(n)`. Same formula,
different domain.

### 2.4 Connection to the Deflated Sharpe Ratio

Bailey & López de Prado (2014) applied the same extreme-value correction
to financial backtesting:

```
E[max Sharpe of M strategies] ≈ √(2·ln(M))
```

A strategy's Sharpe ratio must exceed `√(2·ln(M))` to be "real" (better
than the best of M random strategies). Same formula, finance domain.

### 2.5 Degeneration to AIC (our Metabolismo)

When `p = e ≈ 2.718` (you searched among ~3 candidates):

```
2σ²·ln(e) = 2σ²·1 = 2σ²
```

This is exactly the AIC penalty. **AIC is the special case of Garimpo
when you don't search.** Our Metabolismo law `met_c = σ²(1 + 2·dof)` is
AIC written per-parameter.

The hierarchy:

```
BIC:       2σ²·ln(n)/2    (conservative, penalizes by sample size)
AIC:       2σ²             (moderate, assumes no search)
Garimpo:   2σ²·ln(M)       (honest, accounts for actual search)
```

For neural networks where `M` = fan-in width (thousands), the Garimpo
penalty is significantly higher than AIC. This explains why AIC-based
pruning is too aggressive — it underestimates the search cost.

### 2.6 Neural network adaptation

In a neural network, each neuron `j` in a layer receives inputs from
`M_j` neurons in the previous layer (its fan-in). The parameter selection
problem is: **should neuron j be active?**

This maps directly to the RIC framework:

```
M_j     = fan-in of neuron j (number of incoming connections)
σ²_j    = noise variance at the layer where j operates
Δ_j     = contribution of neuron j to loss reduction
cost_j  = 2 · σ²_j · ln(M_j)
```

**Decision rule:**

```
If Δ_j > cost_j:   neuron j is ACTIVE   (contributing more than noise)
If Δ_j ≤ cost_j:   neuron j is FROZEN   (not distinguishable from noise)
```

The challenge is measuring `σ²_j` and `Δ_j` during training. Section 3
gives the concrete algorithm.

---

## 3. The Algorithm

### 3.1 Measuring σ² (noise variance)

We need an estimate of "how noisy is the training signal?" during training.

**Method: loss variance over a window.**

```
σ²_global = Var(L_{t-W}, L_{t-W+1}, …, L_t)
```

Where `L_t` = loss at step `t` and `W` = window size (default: 100 steps).

**Per-layer refinement:** different layers have different noise levels.

```
σ²_layer_l = Var(||∇_l||)    over the same window
```

Where `||∇_l||` = gradient norm of layer `l`. High gradient variance =
high noise = higher Garimpo threshold (harder to distinguish signal).

**Why not per-neuron σ²?** Too noisy itself. Layer-level is the right
granularity: enough samples for a stable estimate, fine enough to capture
the layer-by-layer noise structure.

### 3.2 Measuring contribution Δ_j

The contribution of neuron `j` to the model's output. Several options,
listed from simplest to most principled:

**A. Magnitude × Gradient (cheapest, used by Wanda):**

```
Δ_j = ||w_j|| · ||x_j||

Where:
  w_j = outgoing weight vector of neuron j
  x_j = average activation of neuron j (computed over last B batches)
```

Intuition: a neuron contributes if it has large weights AND fires strongly.

**B. Taylor expansion (more principled, used by Fisher pruning):**

```
Δ_j = |∂L/∂a_j · a_j|

Where:
  a_j = activation of neuron j
  ∂L/∂a_j = gradient of loss w.r.t. that activation
```

This is the first-order approximation of "how much does loss change if
we remove neuron j?"

**C. Running EMA (cheapest in memory):**

```
Δ_j^{(t)} = α · |g_j · w_j| + (1 - α) · Δ_j^{(t-1)}     α = 0.01
```

An exponential moving average of the gradient-weight product. Almost free:
one scalar per neuron, updated every step.

**Recommendation:** Use (C) during training (zero cost), validate with
(B) at prune checkpoints (every P steps).

### 3.3 The pruning decision

Every `P` steps (default: 500), evaluate all neurons:

```
FOR each layer l:
    σ²_l = Var(||∇_l||)  over last 100 steps

    FOR each neuron j in layer l:
        M_j    = fan_in(j)                   // number of incoming connections
        cost_j = 2 · σ²_l · ln(M_j)         // Garimpo threshold
        Δ_j    = running EMA contribution    // from §3.2(C)

        IF Δ_j ≤ cost_j:
            FREEZE(j)    // zero grad mask, don't update
        ELSE IF j is frozen AND Δ_j > 1.5 · cost_j:
            REVIVE(j)    // restore gradient flow
```

**The 1.5× hysteresis for revival:** a frozen neuron must exceed the
threshold by 50% to be revived. Without hysteresis, neurons oscillate
between frozen and active on the boundary.

### 3.4 The complete algorithm

```
GARIMPO-GUIDED TRAINING

Input:
  model         — transformer with N parameters
  dataset       — training data
  W = 1000      — warmup steps (all params active)
  P = 500       — prune evaluation interval
  α = 0.01      — EMA decay for contribution tracking
  hysteresis = 1.5

State:
  frozen[j]     — boolean mask per neuron (all False initially)
  ema_Δ[j]      — running contribution per neuron (all 0 initially)
  loss_history   — ring buffer of last 100 losses
  grad_history[l] — ring buffer of last 100 gradient norms per layer

Procedure:
  FOR step t = 1, 2, 3, …:

    // ── Standard training step ──────────────────────────
    batch = next_batch(dataset)
    logits = model.forward(batch, frozen_mask=frozen)
    loss = cross_entropy(logits, batch.targets)
    loss.backward()

    // Zero gradients for frozen neurons
    FOR each neuron j WHERE frozen[j]:
        grad[j] = 0

    optimizer.step()    // AdamW update (only unfrozen params move)

    // ── Track metrics ───────────────────────────────────
    loss_history.push(loss)
    FOR each layer l:
        grad_history[l].push(||∇_l||)

    // Update running contribution
    FOR each neuron j:
        ema_Δ[j] = α · |grad[j] · weight[j]| + (1 - α) · ema_Δ[j]

    // ── Garimpo evaluation (every P steps, after warmup) ─
    IF t > W AND t % P == 0:

        active_before = count(!frozen)

        FOR each layer l:
            σ²_l = Var(grad_history[l])

            FOR each neuron j in layer l:
                cost_j = 2 · σ²_l · ln(fan_in(j))

                IF NOT frozen[j] AND ema_Δ[j] ≤ cost_j:
                    frozen[j] = True
                    zero_momentum(j)    // reset Adam m,v for j

                ELSE IF frozen[j] AND ema_Δ[j] > hysteresis · cost_j:
                    frozen[j] = False

        active_after = count(!frozen)
        log("step {t}: {active_before} → {active_after} active neurons, "
            "σ² = {mean(σ²_l):.6f}")

  RETURN model, frozen
```

### 3.5 Computational cost

| Operation | Cost per step | Notes |
|---|---|---|
| EMA contribution update | O(N) scalar ops | Negligible vs forward/backward |
| Gradient zeroing (frozen) | O(N_frozen) | Saves the BLAS work, not just the write |
| σ² estimation (every P steps) | O(L · 100) | L layers × window, trivial |
| Garimpo evaluation (every P steps) | O(N) comparisons | One comparison per neuron |
| **Total overhead** | **< 1% of training FLOP** | Almost free |

The savings come from the FORWARD and BACKWARD passes: frozen neurons
skip both the matmul and the gradient computation. If 60% of neurons are
frozen, the effective FLOP is 40% of the original.

---

## 4. Falsifiable Predictions

### Prediction 1: Same loss, less compute

> Garimpo-Guided Training on Qwen2.5-0.5B fine-tuning achieves the same
> final validation loss as standard training, using 60–80% of the total
> FLOPs (measured as sum of active parameters × steps).

**Test protocol:**
- Model: Qwen2.5-0.5B (494M params)
- Dataset: wiki_pt.txt, same train/val split
- Seeds: 3 (for statistical validity)
- Steps: 10,000 (standard) vs 10,000 (Garimpo, W=1000, P=500)
- Metric: final val loss, total effective FLOPs
- Control: standard training with same optimizer, LR, batch size

**Success criterion:** Garimpo val loss within 0.02 nats of standard,
with effective FLOPs < 80% of standard (at least 20% savings).

**Failure mode:** if Garimpo loss is significantly worse (> 0.05 nats),
the pruning threshold is too aggressive for neural networks (the
linear-model assumption in RIC doesn't transfer).

### Prediction 2: Pruning clusters in redundant heads

> Frozen neurons cluster disproportionately in attention heads with high
> redundancy (heads whose output can be linearly predicted from other heads
> in the same layer).

**Test protocol:**
- After Garimpo training: measure per-head freeze ratio
- Compute head redundancy: R_h = 1 − ||head_h − proj(head_h, other_heads)||²/||head_h||²
- Predict: correlation(freeze_ratio, R_h) > 0.5

**Why this matters:** if confirmed, Garimpo discovers GQA-like structure
automatically — it freezes the heads that GQA would have shared.

### Prediction 3: σ² decreases monotonically during stable training

> The global noise variance σ² (measured as loss variance over a window)
> decreases monotonically during stable training phases, and increases
> during distribution shifts.

**Test protocol:**
- Track σ² every 100 steps during standard training
- Expect: σ² decreases as loss converges
- Inject a distribution shift (switch to different text domain) at step 5000
- Expect: σ² spikes, then decreases again

**Why this matters:** if σ² doesn't decrease during stable training, the
Garimpo threshold doesn't tighten over time, and the algorithm can't
progressively freeze more neurons.

### Prediction 4: Garimpo beats magnitude pruning at same sparsity

> At the same sparsity level (same % of neurons frozen), Garimpo-frozen
> models have lower validation loss than magnitude-pruned models.

This extends the existing validation (lei_garimpo.py test C) from
regression to neural networks.

**Test protocol:**
- Train Qwen2.5-0.5B for 5000 steps (standard)
- Prune to 50% neurons, two methods:
  - (A) Magnitude: freeze the 50% with smallest ||w_j||
  - (B) Garimpo: freeze until 50% are frozen (adjust threshold)
- Fine-tune both for 2000 more steps
- Compare final val loss

**Success criterion:** Garimpo loss < magnitude loss (3/3 seeds).

### Prediction 5: Active parameter count follows a learning curve

> The number of active (unfrozen) neurons decreases roughly as a power law:
> `active(t) ≈ N · (t/W)^{-β}` for some β > 0, with β increasing when
> learning rate decreases (more neurons become redundant as training
> converges).

**Why this matters:** a smooth, predictable decline enables compute
budgeting — you can estimate total FLOPs before the run finishes.

---

## 5. Connection to BRASA

BRASA (Byte-Raw Adaptive Sequence Architecture) uses the same Garimpo
framework, but applied to a different level of granularity: **byte
resolution** instead of **neuron activity**.

### 5.1 Garimpo determines byte pooling

In BRASA's Adaptive Resolution Layer (see `docs/RESEARCH-BYTE-MODEL.md` §4):

```
At each position i in the byte sequence:

  S(i) = entropy of model's prediction at position i (stress signal)
  M(i) = number of pooling candidates at this position
         (how many ways could we group bytes here?)

  Garimpo threshold:  τ(i) = 2 · σ² · ln(M(i))

  IF S(i) > τ(i):   KEEP at byte level    (too uncertain to pool)
  IF S(i) ≤ τ(i):   POOL with neighbors   (safe to merge)
```

**The parallel to neuron pruning is exact:**

| Concept | Neuron pruning | Byte pooling |
|---|---|---|
| Subject of decision | Individual neuron | Byte position |
| "Active" state | Unfrozen (receives gradients) | Byte-level (fine resolution) |
| "Frozen" state | Frozen (zero gradient) | Pooled (coarse resolution) |
| Cost metric | 2σ²·ln(fan_in) | 2σ²·ln(M_local) |
| Benefit metric | Neuron contribution Δ_j | Information gain from fine resolution |
| Signal | Gradient magnitude | Entropy (stress) |

### 5.2 High entropy = keep byte-level

When the model is uncertain (high stress), the entropy S is high, which
exceeds the Garimpo threshold τ. The model keeps byte-level resolution
because **the cost of a wrong merge is too high.**

Formally: a wrong merge at a high-entropy position throws away information
worth O(S) bits. The Garimpo criterion ensures we only merge when the
information loss is less than the noise floor.

### 5.3 Low entropy = pool safely

When the model is confident (low stress), S < τ. The merge is safe
because the information at this position is already captured in the
pooled representation — the byte-level detail is redundant.

The metabolic cost of maintaining byte-level resolution at a confident
position is `σ²(1 + 2·dof_byte)` per the Metabolismo law. If the
prediction quality is the same with the coarser representation, the
byte-level resolution is WASTING metabolic budget.

### 5.4 Unified view

Both Garimpo-Guided Training and BRASA adaptive resolution are instances
of the same principle:

> **Allocate representation where uncertainty is high. Compress
> representation where uncertainty is low. The Garimpo formula gives the
> exact threshold.**

In training: allocate gradient flow to uncertain neurons.
In tokenization: allocate byte resolution to uncertain positions.
In both cases: the cost of searching (the ln(M) term) prevents false
positives — keeping structure that is indistinguishable from noise.

---

## 6. Implementation Plan in IARA

### 6.1 Crate placement

```
iara-optim/src/garimpo.rs    — the GarimpoScheduler struct
  - Tracks σ² per layer (gradient norm variance)
  - Tracks contribution EMA per neuron
  - Evaluates the Garimpo criterion
  - Returns a frozen mask

iara-train/src/trainer.rs     — integration point
  - Calls garimpo.evaluate() every P steps
  - Applies frozen mask to zero gradients
  - Logs active neuron count and σ²
```

The GarimpoScheduler lives in `iara-optim` because it's fundamentally
an optimization-level decision (like learning rate scheduling), not a
model-level decision. It operates on the same `Param` structs as AdamW.

### 6.2 Data structures

```rust
/// Garimpo-Guided Training scheduler.
pub struct GarimpoScheduler {
    /// Per-neuron frozen mask (true = frozen).
    frozen: Vec<bool>,
    /// Per-neuron contribution EMA.
    ema_delta: Vec<f32>,
    /// Per-layer gradient norm history (ring buffer).
    grad_norms: Vec<RingBuffer<f32>>,
    /// Configuration.
    warmup_steps: u64,
    prune_interval: u64,
    ema_alpha: f32,
    hysteresis: f32,
    /// Current step counter.
    step: u64,
}
```

### 6.3 GPU kernel for contribution tracking

The EMA update `ema_Δ[j] = α·|g_j·w_j| + (1-α)·ema_Δ[j]` is
element-wise and can run in a fused kernel alongside the AdamW step:

```c
// kernels/garimpo.hip
__global__ void garimpo_ema_f32(
    const float* __restrict__ grad,
    const float* __restrict__ weight,
    float*       __restrict__ ema,
    float alpha,
    int n
) {
    GS_LOOP(i, n) {
        float contrib = fabsf(grad[i] * weight[i]);
        ema[i] = alpha * contrib + (1.0f - alpha) * ema[i];
    }
}
```

This runs in the same stream as the optimizer step — zero overhead.

### 6.4 GPU kernel for masked gradient zeroing

```c
// kernels/garimpo.hip
__global__ void garimpo_mask_grad_f32(
    float*       __restrict__ grad,
    const int*   __restrict__ frozen,  // 0 or 1 per neuron
    int n
) {
    GS_LOOP(i, n) {
        grad[i] *= (1 - frozen[i]);
    }
}
```

Multiply-by-mask is branchless and memory-bound — cheaper than the
allreduce it replaces.

### 6.5 Metrics to track

| Metric | Computed | Logged every |
|---|---|---|
| `active_params` | count of unfrozen neurons | P steps |
| `active_ratio` | active / total | P steps |
| `sigma2_per_layer` | gradient norm variance | P steps |
| `sigma2_global` | mean of per-layer σ² | P steps |
| `mean_contribution` | mean EMA Δ of active neurons | P steps |
| `mean_threshold` | mean 2σ²ln(M) | P steps |
| `frozen_per_layer` | histogram of freeze ratios | P steps |
| `revived_count` | neurons unfrozen this cycle | P steps |
| `effective_flops` | active_params × batch_flops | Every step |

### 6.6 Integration with existing training loop

The integration is minimal — three touch points in `trainer.rs`:

```rust
// In train_step():

// 1. After backward, before optimizer step:
if let Some(garimpo) = &self.garimpo {
    garimpo.zero_frozen_grads(&mut self.nn_params, gpu);
}

// 2. After optimizer step:
if let Some(garimpo) = &mut self.garimpo {
    garimpo.update_ema(&self.nn_params, gpu);
}

// 3. Every P steps:
if let Some(garimpo) = &mut self.garimpo {
    if garimpo.should_evaluate(self.global_step) {
        let stats = garimpo.evaluate(&self.nn_params, gpu);
        log_garimpo_stats(stats);
    }
}
```

---

## 7. Relationship to Prior Work

### 7.1 What exists

| Method | When it prunes | Criterion | Search correction |
|---|---|---|---|
| Lottery Ticket (Frankle 2018) | After training | Magnitude | None |
| SparseGPT (Frantar 2023) | After training | Hessian inverse | None |
| Wanda (Sun 2023) | After training | Magnitude × activation | None |
| Gradual Magnitude Pruning | During training | Magnitude schedule | None |
| Movement Pruning (Sanh 2020) | During training | Gradient direction | None |
| **Garimpo-Guided (ours)** | **During training** | **Information-theoretic** | **Yes: ln(M)** |

### 7.2 What's novel

1. **Principled threshold.** All prior during-training methods use a
   schedule (prune X% every Y steps) or a percentile (prune the bottom
   Z%). The Garimpo threshold is DERIVED from the noise level and search
   space — no hyperparameters to tune per model.

2. **Search correction.** No prior method accounts for the multiple-testing
   problem: when you evaluate M neurons, the bar for significance must
   rise with M. The ln(M) term provides this correction.

3. **Automatic adaptation.** As σ² decreases during training, the threshold
   tightens, and more neurons become prunable. No schedule needed — the
   algorithm discovers the right sparsity by itself.

4. **Revival.** Frozen neurons can be revived if their contribution rises
   (e.g., after a distribution shift). Most pruning methods are one-way.

5. **Connection to tokenization.** The same framework applies to BRASA's
   adaptive byte pooling, unifying parameter pruning and resolution
   adaptation under one information-theoretic law.

### 7.3 What could go wrong

1. **Linear model assumption.** RIC assumes the response is linear in the
   predictors. Neural networks are not. The ln(M) correction is exact for
   linear regression but only approximate for deep networks.

2. **σ² estimation.** Using gradient norm variance as a proxy for the
   true noise variance is an approximation. It may over- or under-estimate.

3. **Neuron independence assumption.** The Garimpo formula assumes the M
   candidates are independent. In a neural network, neurons in the same
   layer are correlated (they share inputs). This reduces the effective M,
   making our threshold potentially too conservative (too hard to freeze).

4. **Interaction effects.** Freezing neuron A may change the contribution
   of neuron B. The greedy per-neuron evaluation ignores these interactions.

**Mitigation:** the hysteresis + revival mechanism provides a safety net.
If freezing a neuron hurts the model, the loss rises, σ² rises, the
threshold loosens, and other neurons compensate or the frozen neuron gets
revived.

---

## 8. Experimental Roadmap

### Phase 1: Validate σ² tracking (no pruning)

**Goal:** Confirm that σ² (gradient norm variance) is a useful signal.

```
1. Train Qwen2.5-0.5B fine-tune for 5000 steps (standard)
2. Track σ²_l for each layer every 100 steps
3. Track per-neuron contribution Δ_j every 100 steps
4. Plot σ² curves — expect monotonic decrease during stable training
5. Plot Δ_j distributions — expect power law (few high, many low)
6. Inject domain shift at step 3000 — expect σ² spike
```

**Compute cost:** ~1 hour on RX 6750 XT. No pruning, just measurement.

### Phase 2: Static Garimpo pruning (prune once, then fine-tune)

**Goal:** Confirm that the Garimpo threshold selects better neurons than
magnitude pruning.

```
1. Train standard for 5000 steps
2. At step 5000, compute cost_j and Δ_j for all neurons
3. Freeze neurons where Δ_j ≤ cost_j → record sparsity S%
4. As control: magnitude-prune to same S%
5. Fine-tune both for 2000 steps
6. Compare final val loss (3 seeds)
```

This extends `lei_garimpo.py` test C from regression to neural networks.

### Phase 3: Full Garimpo-Guided Training

**Goal:** The main experiment. Prune during training.

```
1. Standard training: 10K steps, all params
2. Garimpo training: 10K steps, W=1000, P=500
3. Compare: final loss, effective FLOPs, active_ratio over time
4. Run 3 seeds each
5. Expected: same loss, 60-80% effective FLOPs
```

### Phase 4: Cross-model validation

**Goal:** Confirm the algorithm generalizes.

```
1. Test on Qwen2.5-0.5B, Qwen2.5-1.5B, Llama-3.2-1B
2. Same protocol as Phase 3
3. Expected: savings scale with model size (larger model = more redundancy)
```

---

## 9. References

| Paper | Authors | Year | Relevance |
|---|---|---|---|
| Risk Inflation Criterion | Foster & George | 1994 | The Garimpo formula |
| Information Theory and an Extension of the Maximum Likelihood Principle | Akaike | 1973 | Metabolismo = AIC |
| Ideal Spatial Adaptation by Wavelet Shrinkage | Donoho & Johnstone | 1994 | Universal threshold (same formula) |
| The Deflated Sharpe Ratio | Bailey & López de Prado | 2014 | Same formula in finance |
| The Lottery Ticket Hypothesis | Frankle & Carlin | 2018 | Sparse subnetworks exist |
| SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot | Frantar & Alistarh | 2023 | SOTA post-hoc pruning |
| A Simple and Effective Pruning Approach for Large Language Models (Wanda) | Sun et al | 2023 | Magnitude × activation pruning |
| Movement Pruning: Adaptive Sparsity during Fine-Tuning | Sanh et al | 2020 | During-training pruning |
| Training Compute-Optimal Large Language Models (Chinchilla) | Hoffmann et al | 2022 | Optimal data/param ratio |
| Scaling Laws for Neural Language Models | Kaplan et al | 2020 | The power law |

---

## 10. Summary

Garimpo-Guided Training is a principled during-training pruning method
that uses the information-theoretic threshold `2σ²·ln(M)` to decide which
neurons are contributing real signal vs. riding on noise. It unifies:

- **Metabolismo** (the per-parameter cost) as the M=e special case
- **Stress** (the uncertainty signal) as the trigger for where to look
- **Selector-not-Generator** (the paradigm) as the high-level framing
- **BRASA** (the byte model) where the same formula governs resolution

The algorithm is cheap (< 1% overhead), principled (no schedule tuning),
and reversible (frozen neurons can revive). The key falsifiable prediction
is: **same loss at 60–80% of the compute.**

If validated, this is a contribution to both the ML pruning literature
(first search-corrected during-training threshold) and the IARA engine
(native Garimpo support in `iara-optim`).
