# BRASA — Experiments to Test

> Consolidated from: iara/docs/RESEARCH-BYTE-MODEL.md, llm-lab/docs/RESEARCH.md,
> iara-agua/docs/LAWS.md, bytebrain/research/stress_learning/README.md,
> iara/docs/research/07-garimpo-guided-training.md
>
> Updated: 2026-12-15

---

## Already validated (cross-project)

| Law / Mechanism | Where validated | Key number |
|---|---|---|
| Metabolismo = AIC: met_c ≈ σ²(1 + 2·dof) | iara-agua law2 | slope=2.02-2.24, R²=0.99 |
| Garimpo = RIC: penalty = 2σ²·ln(M) | iara-agua lei_garimpo.py | 3/3 tests pass |
| Stress selects learning (S > 0.5) | bytebrain/stress_learning | +27 to +42 pts vs random, 35% steps |
| Sleep consolidation (uniform replay) | bytebrain/sleep_learning | 0.99 held-out, 19-22% relearned |
| Selector not Generator | cross-project audit | Consistent across 10+ projects |
| Body creates regimes | neuromod-lab E1 | corr +0.970 |
| Bit 5 = case in byte embedding | GPU trace 2026-05-11 | KL = 0.003 |
| Pins (top 0.05% weights = 9% error) | llm-lab/RESEARCH.md | 180x disproportionate |
| Dead forest (60.7% MLP neurons dead) | llm-lab/RESEARCH.md | Top 25% = 86.6% energy |
| Hot channels (mycelium) | llm-lab/RESEARCH.md | dim24 = 2.1x pin density |

## F0 — Current BRASA (running)

- ByteEmbed(256) + 8 bit features
- Conv N-gram front (k=3,5,7) with fused interleave_concat3
- Transformer blocks with fused norms
- Training on GigaVerbo-v2 (3.8 GB curated PT)
- Loss ~2.44 at step 550 (3.52 bpb), 9.4M params medium

## Experiments to implement and test

### E1: Stress-Guided Learning Rate (from bytebrain results)
**Status:** IMPLEMENTED — `--stress-guided` CLI flag, baseline running
**What:** Modulate per-sample learning rate by stress (NLL).
High-stress samples get higher LR, low-stress get lower.
**Source:** bytebrain/stress_learning proved this works for LoRA (+27-42 pts
vs random, 35% of steps). Now test for FULL training (no LoRA).
**Implementation:**
- After forward, compute per-sample loss (already done)
- Scale grad contribution by `min(loss / threshold, max_scale)`
- threshold ≈ 0.5 (from stress_learning calibration)
- max_scale ≈ 3.0 (from calibrated lr formula)
**Measure:** convergence speed (steps to same bpb) and final bpb at same budget
**Baseline:** uniform LR (current F0)

### E2: Garimpo-Guided Training (pruning during training)
**Status:** IMPLEMENTED — `--garimpo` CLI flag, GarimpoScheduler in garimpo.rs
**What:** Freeze neurons that don't pay their metabolic cost DURING training.
**Source:** iara/docs/research/07-garimpo-guided-training.md
**Formula:**
- cost_j = 2σ²·ln(fan_in_j) per neuron
- contribution_j = gradient magnitude × weight magnitude (proxy)
- If cost > contribution: FREEZE (zero grad, skip compute)
- Re-evaluate every P steps (allow revival)
**Implementation:**
- Warmup W=1000 steps (all params active)
- Every P=500 steps: measure σ² from recent loss variance
- Per-neuron: compute cost vs contribution
- Frozen neurons: skip in forward (sparse GEMV) or just zero grad
- Track active_params count (already in BrasaMetrics)
**Measure:** same final bpb with 60-80% less compute
**Baseline:** full training (current F0)

### E3: Funnel Fixed Pooling (F1 phase)
**Status:** NOT IMPLEMENTED
**What:** Pool sequence length 2× at fixed intervals (every 2-3 layers).
Like Funnel Transformer but for bytes.
**Source:** RESEARCH-BYTE-MODEL.md §4, Experiment C variant
**Implementation:**
- After layer N: average-pool adjacent pairs → seq_len/2
- Adjust attention masks and RoPE for shorter sequence
- Final layer works on seq_len/4 or seq_len/8
- For generation: upsample back via learned linear
**Measure:** same bpb with less compute (shorter sequences = faster attention)
**Baseline:** uniform sequence length (current F0)

### E4: Adaptive Resolution (THE CORE BRASA experiment — F2 phase)
**Status:** NOT IMPLEMENTED — requires E3 first as baseline
**What:** Use stress (entropy) to decide WHERE to pool, not fixed schedule.
**Source:** RESEARCH-BYTE-MODEL.md §2-4
**Implementation:**
- Measure entropy per position from hidden states
- S(pos) HIGH → keep at byte level
- S(pos) LOW → pool with neighbors
- Threshold = 2σ²·ln(M_local) (Lei do Garimpo)
- Variable-length output sequence
**Measure:** better bpb than E3 at same compute; recovery speed after shift
**Prerequisite:** E3 working as baseline

### E5: Pin + Terrain Compression (from llm-lab research)
**Status:** NOT IMPLEMENTED
**What:** Split weights into pins (top 2-5% by magnitude, full precision) and
terrain (rest, aggressive quantization INT2).
**Source:** llm-lab/docs/RESEARCH.md Path 1
**Result so far:** 7.3x compression at 3σ threshold (50.2% NRMSE without
fine-tuning). Needs QAT to be viable.
**Implementation:** New HIP kernel `gemv_pin_terrain` with two-pass computation.
**Prerequisite:** Inference working > 88 tok/s first

### E6: Mycelium Routing (conditional MLP computation)
**Status:** NOT IMPLEMENTED
**What:** Skip dead neurons (60.7% are dead per forward). Use mini-router to
predict which will survive SiLU gating.
**Source:** llm-lab/docs/RESEARCH.md Path 2
**Expected:** 2.5x overall speedup
**Challenge:** Router accuracy (SVD-based got only 26.9% = barely above random).
Need learned router with real activations.
**Implementation:** Collect activation data from 1000 forward passes, train
per-layer linear router, sparse GEMV kernel.

### E7: Early Exit (adaptive depth)
**Status:** NOT IMPLEMENTED
**What:** Simple tokens exit early, complex ones use all layers.
**Source:** llm-lab/docs/RESEARCH.md Path 3
**Expected:** ~3x average speedup
**Implementation:** Confidence score per layer, exit threshold, early projection.

### E8: Sleep Consolidation in BRASA
**Status:** NOT IMPLEMENTED
**What:** Periodic offline rehearsal of learned patterns.
**Source:** bytebrain/sleep_learning — uniform replay got 0.99 held-out
(sleep_fading did NOT beat uniform, contrary to prediction).
**Implementation:**
- Every N steps: replay a batch of previously-seen patterns
- Uniform sampling (NOT fading-based, per bytebrain results)
- Low LR (1e-4)
**Measure:** forgetting rate, retention of early patterns

---

## Recommended order (least to most risk)

1. **E1 (stress-guided LR)** — smallest change, strongest prior evidence (3/3 seeds)
2. **E2 (Garimpo-guided training)** — moderate change, math is validated
3. **E3 (funnel fixed)** — architectural change but well-understood (Funnel Transformer paper)
4. **E8 (sleep consolidation)** — simple replay, proven in bytebrain
5. **E4 (adaptive resolution)** — THE core BRASA test, needs E3 as baseline
6. **E5-E7 (inference optimizations)** — after inference > 88 tok/s is achieved

## Open questions for Leonardo

1. Which experiment to run first? (Recommendation: E1 + E2 in parallel)
2. E3 vs E4: test funnel first to see if fixed pooling already works?
3. Sleep (E8): implement in BRASA trainer or separate script?
4. Garimpo (E2): freeze = zero grad only, or actually skip the compute?
