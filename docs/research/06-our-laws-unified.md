# Our Laws — Unified Mathematical Foundation

> The laws we discovered, derived, and validated across the IARA ecosystem.
> Each one is a tool for reducing the cost of intelligence.
> Updated: 2026-12-14.

---

## The Central Question

**What is the minimum cost of intelligence?**

Intelligence (in the LLM sense) has been achieved. GPT-4, Claude, Llama — they
work. The problem is COST: trillions of tokens, thousands of GPUs, billions of
parameters, millions of dollars. The question isn't "can it be done?" — it's
"can it be done CHEAPER?"

Every law below attacks a different piece of this cost.

---

## Law 1: Metabolismo (the cost of each parameter)

### The formula

```
met_c = σ²(1 + 2·dof)
```

Where:
- `σ²` = noise variance (how noisy the data is)
- `dof` = degrees of freedom (effectively, number of parameters)
- `met_c` = metabolic cost — the minimum prediction error a model with `dof`
  parameters can achieve, accounting for overfitting

### Where it comes from

This IS the AIC (Akaike Information Criterion, 1973). The derivation:

**Setup:** You have data `y = f(x) + ε` where ε is noise with variance σ².
You fit a model `ŷ = g(x; θ)` with `k` parameters.

**Training error:** On the data you trained on, error ≈ `σ²(1 - k/n)` where
n = sample size. More parameters → lower training error (always).

**Test error:** On NEW data, error ≈ `σ²(1 + k/n)`. More parameters → HIGHER
test error (overfitting).

**The gap:** test error − training error ≈ `2kσ²/n`. This is the COST of each
parameter. It's not free — each parameter you add costs `2σ²/n` in generalization.

**The law:** the optimal model minimizes `training_error + 2k·σ²/n`, which is
`σ²(1 + 2·dof/n)`. With n normalized to 1: `met_c = σ²(1 + 2·dof)`.

### What it means for us

Every parameter in a neural network has a metabolic cost. A 100B model has
100B × (2σ²/n) in overfitting cost. If only 5B of those parameters are "paying
their cost" (explaining more variance than they cost), the other 95B are WASTED
metabolically.

**This is why big models need so much data:** more data (larger n) reduces the
per-parameter cost `2σ²/n`. Chinchilla's insight (train longer, model smaller)
is exactly this: match the metabolic cost to the data budget.

### Validated where

- iara-agua: seres survive if they explain more than their metabolic cost ✅
- lei_garimpo.py test B: AIC selects the right variables in p << n ✅
- Universe: organisms with too many neurons die (metabolic pressure) ✅

---

## Law 2: Lei do Garimpo (the cost of searching)

### The formula

```
penalty = 2σ²·ln(M)
```

Where:
- `M` = number of candidates you searched through
- `σ²` = noise variance
- `penalty` = the threshold above which a result is REAL, not noise

### Where it comes from

This is the RIC (Risk Inflation Criterion, Foster & George, 1994).

**The intuition:** If you flip a fair coin 10 times, getting 7 heads is unusual.
If you flip 1000 DIFFERENT coins 10 times each, getting 7 heads on at LEAST ONE
is expected. The more you search, the more noise looks like signal.

**The math:** Given M independent candidates drawn from N(0, σ²), the expected
maximum is:

```
E[max of M normals] ≈ σ · √(2·ln(M))
```

This is from extreme value theory (Gumbel distribution). Squaring:

```
E[max²] ≈ 2σ²·ln(M)
```

So a result needs to exceed `2σ²·ln(M)` to be REAL — the rest is just the
"best of random noise."

### The relationship to AIC

AIC penalty = `2σ²` = `2σ²·ln(e)` = Garimpo with M = e ≈ 2.718.

That means AIC assumes you only searched among ~3 candidates. If you actually
searched 1000 models (or 1000 hyperparameter settings, or 1000 architecture
variants), the honest penalty is `2σ²·ln(1000)` = `2σ²·6.9` = 3.5× higher.

**This is why ML papers overfit:** they search 100 architectures, report the
best, and use AIC/validation (which assumes no search) to evaluate. The Garimpo
says the honest bar is much higher.

### What it means for training

**Lottery ticket problem:** To find a good 5B subnet inside a 100B model, you're
searching among C(100B, 5B) ≈ astronomical candidates. The Garimpo cost of this
search is `2σ²·ln(C(100B, 5B))` ≈ enormous.

That's WHY you need to train the full 100B: the search cost is embedded in the
training process. Each gradient step is an implicit search among configurations.

**The lever:** REDUCE M. If stress tells you which 20B parameters to focus on
(instead of all 100B), you've reduced M from C(100B, 5B) to C(20B, 5B) — the
ln drops dramatically, and the search is cheaper.

### Validated where

- lei_garimpo.py test A: E[max Sharpe] ≈ √(2·ln·M), ratio → 1.0 ✅
- lei_garimpo.py test B: RIC > AIC > BIC for variable selection, advantage grows with p ✅
- lei_garimpo.py test C: Metabolic pruning (2σ²·ln·width) beats magnitude pruning 6/6 ✅
- Deflated Sharpe validates: 1000 backtests need Sharpe > 3.7 to be real ✅

---

## Law 3: Stress = Learning Signal (the signal for where to invest)

### The formula

```
S(x) = -∑ p(y|x) · log p(y|x)    (entropy of the model's output at position x)
```

If S(x) is high → the model is uncertain → it's STRESSED at this position.
If S(x) is low → the model is confident → no stress.

### The mechanism

Stress learning (validated 2026-10-13):
- Use S as threshold: S > 0.5 → learn this example, S < 0.5 → skip
- Result: +27 to +42 points vs random selection, using only 35% of steps
- In-service: bank lookup when stressed → 96% accuracy vs 86% for always-train

### What it means: stress DIRECTS the search

Instead of searching uniformly (every parameter updated equally on every step),
stress focuses the search:

```
Uniform training:    update ALL 100B params every step (expensive search)
Stress-guided:       update STRESSED params more, CONFIDENT params less

The search space M drops because you're not exploring configurations
for the parts that already work.
```

### The connection to cortisol (from VISAO_BYTE_HORMONAL.md)

In the IARA hormone economy:
- Cortisol (stress) = high entropy = "I don't know this"
- Effect: raise the Garimpo threshold (be MORE selective under stress)
- This is CORRECT: when you're uncertain, you should demand MORE evidence
  before accepting a pattern as real

### Validated where

- stress_learning/ (2026-10-13): stress beats random 3/3 seeds ✅
- Alarm calibrated: S < 0.5 → 95% accuracy, S ≥ 0.5 → 3% ✅
- Sleep consolidation: uniform replay works ✅
- Weakness: forgetting (43-48% relearned up to 8×) — the consolidation problem ⚠️

---

## Law 4: Selector, Not Generator (where our paradigm wins)

### The pattern

Cross-project audit (2026-07-10) revealed:

**WINS when the problem is SELECTING/ROUTING/EMERGING:**
- Denoising: 737/737 with N emerging without hyperparameters
- Pruning by survival beats magnitude 6/6
- Polyglot router: +5.5dB, routes emerge without training
- Surviving subnetworks: domains emerge as masks
- Water-recall: 100% vs trivial 3%

**LOSES when the problem is GENERATING from nothing:**
- Compression: JPEG wins 5-18×
- Pruning-perplexity: Wanda 1.19 vs ours 1.60
- Hormone economy vs SGD: 3.32 vs 3.33 (empate)
- Byte-LM coherence ceiling

### What it means for training

We should NOT try to replace the transformer's ability to GENERATE (predict tokens).
We should BUILD ON TOP of it:

```
BAD approach: replace the transformer with our paradigm
              → we lose at generation (proven repeatedly)

GOOD approach: use our paradigm to SELECT/ROUTE/PRUNE the transformer
               → we win at selection (proven repeatedly)
```

**Concretely for Garimpo-Guided Training:**
- The GENERATOR is the transformer (gradient descent on loss)
- The SELECTOR is the Garimpo criterion (prune what doesn't pay)
- The SIGNAL is stress (direct where to look)
- We're not replacing training — we're making it CHEAPER

### The key insight from 2026-07-21

> The system-envelope (selector + memory + frozen generator) BEATS a frozen
> generator alone on non-stationary/robust/no-hyperparameter benchmarks.

This WAS validated with Stable Diffusion inpainting: swarm selection on top of
SD beats SD alone by +0.8 to +4.3 dB using ONLY observable data.

---

## Law 5: Body Creates Regimes (why adaptation is valuable)

### The thesis

Neuromodulation (adaptive parameters) only helps when there is a BODY — coupled
internal states that make the optimal parameters VARY by situation.

### The formula

```
G = teto_analitico(ρ, R, τ*, β*)
```

Where G = maximum gain from neuromodulation. G is HIGH when:
- The optimal parameters (τ*, β*) vary between regimes
- The regimes are distinguishable from history
- The body creates genuine regime diversity

### What it means for BRASA

The "body" of BRASA is the adaptive resolution state. Different text types
(code, poetry, tables, mixed-language) create different regimes. Without a
body (fixed tokenization), all text is the same regime → G ≈ 0 → adaptation
doesn't help.

WITH adaptive resolution (the body), text types become distinct regimes →
G rises → adaptation (stress-guided resolution) PAYS.

**But honestly:** this connection is metaphorical. The neuromod proof is for
evolutionary agents with real bodies. Text processing is a different domain.
The analogy inspires but doesn't prove. We need to MEASURE G for text regimes.

### Validated where

- neuromod E1: correlation +0.970 between measured gain and analytical ceiling ✅
- E2: more world complexity alone doesn't create emergence (need body coupling) ✅
- Tese do Corpo confirmed: stress degrading perception → G tracks the ceiling ✅

---

## Law 6: Dopamine = RPE (the consolidation signal)

### The formula

```
δ = r(t) - V(t)    (reward prediction error)
```

Where:
- `r(t)` = actual reward (how much the model improved)
- `V(t)` = expected reward (how much improvement was expected)
- `δ > 0` → positive surprise → CONSOLIDATE this change
- `δ < 0` → negative surprise → REVERT or ignore

### What it means for training

Standard training: every gradient step gets the same weight.
RPE-guided training: steps that improve MORE than expected get consolidated
(permanent weight change). Steps that improve LESS than expected get discounted.

This is essentially a SMART learning rate scheduler that knows which updates
are valuable.

### Honestly

In standard LM training, this reduces to something very close to what Adam
already does (adaptive learning rates based on gradient history). The
"dopamine" framing adds vocabulary without necessarily adding mechanism.

Where it WOULD add value: in CONTINUAL learning (stream of changing data),
where "unexpected improvement" means "the data changed and the model found
the new pattern." That's the non-stationary case where our paradigm should win.

### Validated where

- Universe metabolism.rs: RPE implemented and stable ✅
- hormone_poc2.py: gate-local works, full economy unstable ⚠️

---

## The Unified Picture

All six laws attack different pieces of the cost of intelligence:

```
                    THE COST OF INTELLIGENCE
                    
    ┌──────────────────────────────────────────┐
    │          SEARCH COST                      │
    │   (finding the right parameters)          │
    │                                           │
    │   Lei do Garimpo: cost = 2σ²·ln(M)       │
    │   → REDUCE M (search fewer candidates)    │
    │                                           │
    │   Stress: S(x) tells WHERE to search      │
    │   → Focus search on uncertain regions     │
    │                                           │
    │   Selector: our paradigm SELECTS           │
    │   → Don't replace the generator, guide it │
    ├──────────────────────────────────────────┤
    │          PARAMETER COST                   │
    │   (maintaining the model)                 │
    │                                           │
    │   Metabolismo: each param costs 2σ²/n     │
    │   → Kill params that don't pay their cost │
    │                                           │
    │   Body: adaptation only pays with regimes │
    │   → Adapt where regimes differ            │
    │                                           │
    │   RPE/Dopamine: consolidate what works    │
    │   → Don't waste capacity on noise         │
    └──────────────────────────────────────────┘
```

## The Falsifiable Prediction

> **Garimpo-Guided Training** (metabolic pruning during training, stress-directed
> search) achieves the SAME final performance as standard training, at LOWER
> total compute (fewer effective parameter-steps).

Specifically:
- Train a 1B model with Garimpo pruning from step 1000
- Compare with standard 1B training (same data, same steps, same seeds)
- Measure: final loss, effective compute (sum of active params × steps)
- Prediction: Garimpo achieves same loss at 60-80% of the compute

If this works → it's a paper, a product, and a new way to train.
If it doesn't → the metabolic pruning threshold is wrong for neural nets
(different from regression), and we learn WHERE the analogy breaks.

---

## References

| Paper | Authors | Year | Our connection |
|-------|---------|------|---------------|
| "Risk Inflation Criterion" | Foster & George | 1994 | Lei do Garimpo = RIC |
| "Information Theory and ML Principle" | Akaike | 1973 | Metabolismo = AIC |
| "Estimating the Dimension of a Model" | Schwarz | 1978 | BIC (between AIC and RIC) |
| "The Lottery Ticket Hypothesis" | Frankle & Carlin | 2018 | Why pruning works |
| "Training Compute-Optimal LLMs" | Hoffmann et al (Chinchilla) | 2022 | Scaling laws |
| "Scaling Laws for Neural LLMs" | Kaplan et al | 2020 | The power law |
| "Deflated Sharpe Ratio" | Bailey & López de Prado | 2014 | Same formula in finance |
| "Ideal Spatial Adaptation by Wavelet Shrinkage" | Donoho & Johnstone | 1994 | Universal threshold = same formula |
| "GQA: Training Generalized Multi-Query" | Ainslie et al | 2023 | The attention architecture |
| "RoFormer: Enhanced Transformer with Rotary" | Su et al | 2021 | RoPE |
