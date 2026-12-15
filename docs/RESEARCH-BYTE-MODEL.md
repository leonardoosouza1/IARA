# BRASA — Byte-Raw Adaptive Sequence Architecture

> A research track within the IARA engine for a novel language model architecture.
> Updated: 2026-12-14.

---

## 1. What BRASA Is

A language model that starts at the atomic level (raw bytes, vocab 256) but
**adapts its resolution dynamically** — grouping bytes into larger units where
it's confident, keeping byte-level detail where it's uncertain.

The name encodes the thesis:

- **B**yte — the atomic substrate (256 values, universal)
- **R**aw — no tokenizer, no preprocessing, text as it is
- **A**daptive — the vocab is ALIVE, not fixed
- **S**equence — operates on sequential data (text, code, any stream)
- **A**rchitecture — a complete model design, not a trick on top of a transformer

**The key difference from all prior byte models (ByT5, MegaByte, MEGALODON):**
they all use a FIXED byte vocab. BRASA adapts: the model itself decides where
to zoom in (byte level) and where to zoom out (merge into larger tokens).

---

## 2. The Core Mechanism: Stress-Guided Adaptive Resolution

### The signal: stress (uncertainty)

The model measures its own uncertainty at each position. This IS the stress
signal — the same concept that drives the entire IARA ecosystem:

| Model stress | Meaning | Action on vocab |
|---|---|---|
| **Low** (confident) | "I know this pattern" | Merge bytes → coarser tokens (save compute) |
| **High** (uncertain) | "I need to look closer" | Keep byte-level resolution (learn harder) |
| **Medium** | "Familiar but tricky" | Bigrams/trigrams (intermediate) |

This is the **opposite of BPE**:
- BPE: fixed vocab, decided before training, never changes
- BRASA: living vocab, adapts during training AND inference

### The analogy: human vision

- **Fovea** (center of gaze): maximum resolution — where you're paying attention
- **Periphery**: low resolution — what's already predictable
- BRASA does this with text: high resolution on the surprising parts, low on the
  predictable parts

### The concrete mechanism

```
1. Forward pass on raw bytes
2. Measure entropy (uncertainty) per position
3. High entropy = high stress → keep fine resolution
4. Low entropy = low stress → pool neighboring bytes into chunks
5. Next layer receives SHORTER sequence
6. The model learns WHEN and WHERE to group
7. Backprop teaches the grouping to minimize loss
```

---

## 3. The Laws That Ground BRASA

BRASA isn't built on intuition — it's built on LAWS we already measured and
validated across the IARA ecosystem. Every mechanism has a formula.

### Law 1: Lei do Garimpo (Mining Law) — the selection penalty

**Formula:** `penalty = 2σ²·ln(M)` where M = number of candidates searched

**Source:** RIC (Risk Inflation Criterion, Foster & George 1994), validated
in iara-agua (`scripts/lei_garimpo.py`) across three independent tests:
- (A) Max Sharpe of M random strategies → √(2·ln·M) ✅ (ratio → 1.0)
- (B) Variable selection p>>n: RIC beats AIC, advantage grows with p ✅
- (C) Metabolic pruning: `2σ²·ln(width)` beats magnitude pruning ✅

**How it applies to BRASA:**
When the model searches M possible groupings at a position, the threshold for
a grouping being REAL (not noise) is `2σ²·ln(M)`. More candidates = higher bar.
This prevents the model from hallucinating structure that's just noise.

**Stress = cortisol in the IARA hormone economy:**
High stress → higher threshold (`ln M` grows with exploration) → conservative
grouping → stay at byte level. This is EXACTLY the sarrafo (bar) mechanism
from `docs/VISAO_BYTE_HORMONAL.md`.

### Law 2: Metabolismo (AIC) — the cost of complexity

**Formula:** `met_c = σ²(1 + 2·dof)` — each parameter costs σ² of explained
variance (the metabolic cost)

**Source:** AIC, validated in iara-agua. It's the DEGENERATE case of the
Garimpo Law when M ≈ e (you didn't search).

**How it applies to BRASA:**
Each byte-group the model maintains has a metabolic COST. Keeping fine-grained
resolution is expensive (more positions = more attention = more parameters
effectively used). The model only keeps fine resolution where the GAIN
(better prediction) exceeds the metabolic COST.

**This is automatic pruning:** byte groups that don't pay their metabolic cost
get merged into coarser groups. Groups that DO pay stay fine.

### Law 3: Selector, Not Generator

**The organizing thesis of the entire IARA ecosystem** (discovered 2026-07-10
by cross-project audit):

> Our paradigm is a SELECTOR, not a GENERATOR. It wins when the problem is
> choosing/routing/emerging; it loses when the problem is generating from nothing.

**How it applies to BRASA:**
The adaptive resolution is a SELECTION problem — choosing which bytes to group
and which to keep fine. This is exactly where our paradigm excels. We're not
asking the model to generate a tokenizer (that fails). We're asking it to
SELECT the right resolution per position, using stress as the signal.

### Law 4: Body Creates Regimes (Tese do Corpo)

**The thesis:** neuromodulation only has a high ceiling (large G) when there
is a BODY — coupled internal states that make the optimal parameters vary.

**Source:** Confirmed in neuromod-lab E1 (correlation +0.970 between measured
neuromodulation gain and analytical ceiling G).

**How it applies to BRASA:**
The "body" of the BRASA model is its adaptive resolution state. Different
text types (code, prose, mixed-language) create different internal regimes.
The stress signal varies BECAUSE the body (resolution state) is coupled to
the data stream. Without the adaptive resolution (without the "body"), all
text looks the same to a fixed tokenizer — there are no regimes to exploit.

### Law 5: Stress Learning — learn on demand

**Source:** Validated 2026-10-13, bytebrain/research/stress_learning/.
- Stress (S = NLL) selects WHAT to learn: S > 0.5 → learn, S < 0.5 → skip
- Beats random selection +27 to +42 points across 3 seeds
- Achieves 86-94% accuracy with only 35% of the training steps
- Sleep/consolidation: uniform replay works, fading replay fails

**How it applies to BRASA:**
The stress signal doesn't just control resolution — it also controls LEARNING.
High-stress positions get more gradient. Low-stress positions get less.
Combined with adaptive resolution: the model zooms in AND learns harder
at the same positions. Double the effect.

### Law 6: Dopamine = RPE (Reward Prediction Error)

**Formula:** dopamine = marginal improvement in prediction (the food the
byte "eats" = how much variance it explains beyond expectation)

**Source:** Already implemented in Universe (metabolism.rs), grounded in
neuroscience RPE literature.

**How it applies to BRASA:**
When a byte grouping IMPROVES prediction more than expected → dopamine signal
→ consolidate that grouping (make it more permanent). When it doesn't help →
the grouping dissolves. The vocabulary evolves by reward, not by frequency
counting (which is what BPE does).

---

## 4. The Complete BRASA Architecture

```
Raw UTF-8 bytes
     │
     ▼
┌──────────────────────┐
│  Bit-Aware Embedding │  embed(byte) + linear([b7..b0])
│  256 + 8 bit features│  (bit 5 = case is explicit)
└──────────┬───────────┘
           │
     ▼
┌──────────────────────┐
│  Conv N-gram Front   │  Conv1D(k=3) + Conv1D(k=5) + Conv1D(k=7)
│  (byte-level patterns│  Learns local byte combinations
│   before transformer)│
└──────────┬───────────┘
           │
     ▼
┌──────────────────────┐
│  Stress Measurement  │  Entropy per position from previous layer
│                      │  → stress signal S(pos)
└──────────┬───────────┘
           │
     ▼
┌──────────────────────────────────────┐
│  Adaptive Resolution Layer           │
│                                      │
│  S(pos) HIGH → keep at byte level    │
│  S(pos) LOW  → pool with neighbors   │
│  Threshold = 2σ²·ln(M_local)        │  ← Lei do Garimpo
│  Cost = σ²(1 + 2·dof_group)         │  ← Metabolismo
│                                      │
│  Output: variable-length sequence    │
│  (shorter where pooled, full where   │
│   stressed)                          │
└──────────┬───────────────────────────┘
           │
     ▼
┌──────────────────────┐
│  Transformer Layers  │  Standard attention + SwiGLU MLP
│  (on adaptive-length │  RoPE positional encoding
│   sequence)          │  GQA attention
└──────────┬───────────┘
           │
     ▼
┌──────────────────────┐
│  Upsample to bytes   │  Reconstruct byte-level predictions
│  (for generation)    │  from pooled representations
└──────────┬───────────┘
           │
     ▼
  Next byte prediction (vocab 256 or micro-vocab)
```

### Vocabulary options

| Vocab | Description | Trade-off |
|---|---|---|
| 256 (pure bytes) | Raw UTF-8, nothing added | Maximum universality, hardest to learn |
| 512-1024 | Bytes + learned frequent bigrams | Good middle ground |
| 2048-4096 (micro-vocab) | BPE stopping early, or evolved by stress | Sweet spot: still universal, less pressure |
| Adaptive (stress-evolved) | Starts at 256, groups EMERGE from stress | The BRASA thesis: vocab grows where needed |

The adaptive option is the most ambitious: the vocab itself evolves during
training, guided by the stress/metabolismo laws. Groups that consistently
reduce stress get promoted to permanent vocab entries. Groups that don't
pay their metabolic cost dissolve.

---

## 5. What We Already Validated (Across the Ecosystem)

| Component | Validated? | Where | Result |
|---|---|---|---|
| Bytes as substrate | ✅ | GPU trace 2026-05-11 | bit 5 = case, KL = 0.003 |
| Stress selects learning | ✅ | stress_learning/ | +27 to +42 pts vs random |
| Lei do Garimpo threshold | ✅ | lei_garimpo.py | 3/3 tests pass |
| Metabolic pruning | ✅ | lei_garimpo.py test C | Beats magnitude 6/6 seeds |
| Selector beats generator | ✅ | cross-project audit | Pattern across 10+ projects |
| Body creates regimes | ✅ | neuromod E1 | corr +0.970 |
| Dopamine = RPE | ✅ | Universe metabolism.rs | Implemented, stable |
| Hormone economy (complete) | ⚠️ | hormone_poc2.py | Gate local works, full economy unstable |
| Sleep consolidation | ✅ | stress_learning/ | Uniform replay works (+3 to +7 pts) |
| Adaptive pooling | ❌ | Not yet tested | The core BRASA mechanism |
| Byte n-gram conv | ❌ | Not yet tested | Experiment A |
| Bit-aware embedding | ❌ | Not yet tested | Experiment B |

---

## 6. What Makes BRASA Different from Everything

| Aspect | ByT5 | MegaByte | BPE models | **BRASA** |
|---|---|---|---|---|
| Vocab | 256 fixed | 256 fixed | 32k-151k fixed | **256 → adaptive** |
| Resolution | Uniform | Patch-based (fixed) | Uniform (token) | **Stress-guided (dynamic)** |
| Bit structure | Ignored | Ignored | N/A | **Exploited (bit 5 = case)** |
| Selection law | None | None | Frequency (BPE) | **Garimpo (2σ²·ln M)** |
| Pruning law | None | None | None | **Metabolismo (σ²(1+2·dof))** |
| Learning signal | Loss only | Loss only | Loss only | **Loss + stress + dopamine** |
| Hardware | TPU | GPU generic | GPU generic | **AMD-native HIP (IARA engine)** |
| Engine | JAX | PyTorch | PyTorch | **Rust + HIP** |

---

## 7. Concrete Experiments

### Experiment A: Byte N-gram Front-end

(unchanged from previous version — convolutional pre-transformer layer)

### Experiment B: Bit-Aware Embedding

(unchanged — bit decomposition, especially bit 5 = case)

### Experiment C: Adaptive Resolution (THE CORE BRASA EXPERIMENT)

**Hypothesis:** A stress-guided pooling layer that dynamically groups bytes
produces better bits/byte than fixed-resolution models, with less compute.

**Architecture:** As described in §4 above.

**Key measurement:**
- Effective sequence length after pooling (should be < input length)
- bits/byte vs a fixed byte model at same compute budget
- Recovery speed after distribution shift (the stress hypothesis: adaptive
  resolution handles non-stationarity better)

**Variants:**
- Pooling method: average vs learned linear vs attention-weighted
- Stress signal: entropy vs NLL vs gradient magnitude
- Threshold: fixed vs Lei do Garimpo (2σ²·ln M)
- Metabolic cost: none vs AIC vs Garimpo
- Vocab evolution: static (always 256) vs growing (promote frequent groups)

**Baselines:**
- Fixed byte transformer (same params)
- MegaByte (patch-based, fixed resolution)
- BPE model (Qwen tokenizer, same params)
- Funnel/hourglass (fixed pooling schedule)

### Experiment D: Extended Context with FlashAttention

(unchanged — test 512 → 16384 byte context)

### Experiment E: Stress-Guided Learning Rate

**Hypothesis:** Modulating the learning rate per-position by stress improves
convergence (learn harder on hard parts, coast on easy parts).

**Source:** stress_learning/ (2026-10-13) already proved this for LoRA.
Now test it for full training.

**Key measurement:**
- Convergence speed (steps to same bits/byte)
- Final bits/byte at same step budget
- Catastrophic forgetting under distribution shift

---

## 8. The Falsifiable Test (from Selector-Not-Generator)

> Does BRASA (adaptive resolution + stress + metabolic pruning) beat a fixed
> byte model AND come within striking distance of a BPE model on a
> non-stationary benchmark?

If YES → the adaptive paradigm is real, the IARA thesis produces a novel
and competitive language model architecture.

If NO → report honestly, with the mechanism of failure. Every negative tells
us something (the stress learning negative — catastrophic forgetting — pointed
to consolidation as the next lever).

---

## 9. Dataset Question

Same text corpus works for BRASA as for any byte model — it reads raw UTF-8.

| Source | Size | Status |
|---|---|---|
| wiki_pt.txt | 2.5 GB | Available (don't open in agents) |
| d1-train40 corpus | ~500 MB | Used in prior 40M training |
| Web crawl (OSCAR PT, mC4 PT) | 50-200 GB | Needs download approval |

For 40M experiments: wiki_pt is enough.
For 1B+ training: need more data (Leonardo's approval required).

---

## 10. Next Steps

1. ✅ **Named: BRASA** — Byte-Raw Adaptive Sequence Architecture
2. ✅ **Laws connected:** Garimpo, Metabolismo, Selector, Body, Stress, Dopamine
3. **Market track first:** prove IARA engine on standard models (Qwen/Llama)
4. **BRASA research in parallel:** when GPU is idle or as dedicated batches
5. **First BRASA experiment:** Experiment C (adaptive resolution) on 40M, local GPU
6. **Build the benchmark:** non-stationary + robustness + no-hyperparameter
   (the benchmark that measures OUR axis, not the transformer's axis)
