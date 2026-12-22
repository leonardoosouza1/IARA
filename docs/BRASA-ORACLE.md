# The whole-model CPU oracle of BRASA

How the GPU engine is checked against an independent, whole-model implementation of BRASA in 64-bit floats, where
each tolerance comes from, what the checks found, and what they cannot see. Code: `crates/iara-brasa/tests/oracle/mod.rs`
(the oracle), `tests/oracle_cpu.rs` (CPU tests), `tests/gpu_oracle.rs` (the engine against the oracle).
Section numbers are cited from the code comments.

## 1. The problem

The engine's kernels were each tested against a CPU version. Two things were missing: (1) a reference for the WHOLE
model, which catches assembly mistakes (a swapped buffer, a wrong order or shape, a cached path that differs from the
full one), the kind of bug that escaped before; (2) the f64 `reference` module of `iara-nn` was only ever compared with
itself by finite differences, never with a kernel.

## 2. What exists

### 2.1 The oracle (`tests/oracle/mod.rs`, test-only code)

A whole BRASA in f64, written from the model's equations. It calls no kernel and no engine function: it reads the same
`cfg.json` and `.safetensors` with its own reader. It covers:

- byte → table (E dims) + 8 bit features → projection (stored as `[inputs, d]`, transposed against the other
  matrices) + an optional position table;
- three causal convolutions of 3, 5 and 7 taps (tap j reads byte t−j, zero before the window) and the gate that
  joins them;
- the block: RMSNorm, grouped-query attention with "halves" RoPE (base 10000), the local window
  `max(0, 64⌊i/64⌋ + 64 − win)` only in the byte blocks of multi-scale models, SwiGLU;
- the liquid layer in place of attention (form A: input channel 0 becomes 1; gate open, or frozen at `ln(e^{1/τ} − 1)`)
  and beside attention (form B: bias β, gains γa and γl);
- two and three scales with the fixed cut (a word closes at an ASCII space or punctuation or after 16 bytes; a phrase
  at `. ! ?`, a line break or 32 words; a budget of one word per 4 bytes and one phrase per 32): up
  `up·last + mean`, down `x + down·norm(above)[closed word − 1]`;
- final norm, head, mean cross-entropy per window;
- a hand-written reverse pass of every piece;
- the AdamW step as the code does it (factor 1/B, clip by the global norm `clip/(norm + 1e-6)`, decay on every
  parameter, β1 0.9, β2 0.999, ε 1e-8) and the cosine schedule with warm-up.

The oracle refuses what it does not model (copier, byte bank, hippocampus, memories, adaptive or random cuts) with
"not covered".

### 2.2 CPU tests (`tests/oracle_cpu.rs`)

| Test | What it shows |
|---|---|
| `reverse_pass_matches_finite_differences` | the hand reverse pass agrees with central differences on 5 entries of every tensor in 10 configurations (2,680 entries); worst error 3 % of the tolerance |
| `oracle_does_not_look_ahead` | the oracle does not read the future, and changing the future does change something |
| `training_step_moves_by_the_sign_and_lowers_the_loss` | the first Adam step is −lr·sign(g); 6 steps lower the loss (5.515 → 5.120) |
| `engine_schedule_matches_the_definition` | the engine's `lr_value` equals the schedule computed in f64 (50 points, ≤ 16u·lr) |
| `engine_config_parser_matches_the_oracle` | the engine reads the same configuration from 11 JSON files, the 177 M one included |
| `engine_block_tables_match_the_oracle` | the engine's word and phrase tables equal the oracle's (81 tables) |
| `composition_mistakes_exceed_the_tolerance` | control: window 64 → 65, a swapped KV head, an ignored frozen gate, a shifted position move the logits 1,800x to 10,000x the tolerance |
| `oracle_refuses_what_it_does_not_model` | 15 configurations with unmodelled pieces are refused; 9 extra tensors make the check fail with "not a parameter" |
| `real_model_file_matches_its_config` (manual) | a real checkpoint has every tensor with the shapes of its config; without its environment variables the test fails instead of passing silently |
| `real_model_oracle_logits` (manual) | the oracle's logits on a real model and a fixed 256-byte prompt |

### 2.3 GPU tests (`tests/gpu_oracle.rs`)

The same weights in the engine and in the oracle (drawn in f32, loaded by name). Ten small configurations (d 32,
4 heads of 8, 2 KV heads, ff 48, E 8, T 128, B 2): position table, rotary only, liquid in place, liquid in place and
frozen, liquid beside, two scales, two scales with a table and no window, three scales, two and three scales with
liquid beside. Two more with head size 64 and T 512 (d 128, 2 heads, 1 KV head): liquid beside, and two scales with
liquid beside and a window of 256 (the shape of the 177 M model with one scale on top).

Measured on an RX 6750 XT (gfx1030):

| Test | Largest difference | Derived tolerance |
|---|---|---|
| logits f32 | 2.5e-6; top-1 equal on every row | 1.2e-4 to 6.2e-4 |
| logits fp16 | 2.7e-3; top-1 differs on a few rows, all near-ties | 2.1e-2 to 5.3e-2 |
| logits bf16 (bf16 products with f32 sums, emulated on RDNA2) | 2.1e-2; top-1 differs on 1 to 18 rows per configuration | 0.16 to 0.42 |
| cached generation, byte by byte, with 3 window rebuilds | 1.3e-6; top-1 equal everywhere | 1.2e-4 to 6.2e-4 |
| gradient of every tensor, f32 stored and recomputed | 1.8e-6 | 2.6e-4 to 1.2e-3 |
| weights after 3 steps (warm-up, clip, decay) | worst ratio difference/bound 0.44 | bound of section 3.3 |

The engine's f32 loss matched the oracle's in all printed digits in every configuration. No engine fix was needed.

### 2.4 The `reference` module of `iara-nn` against the GPU (`crates/iara-nn/src/reference_gpu.rs`)

Linear (one-row GEMV, GEMM plus bias; dW, db, dx), RMSNorm and LayerNorm (forward and backward), SwiGLU MLP, GQA
attention (forward and backward with identity rotation), `adam_step_f32` (3 steps), SiLU and SwiGLU element-wise,
cross-entropy with ignored targets. Worst ratio difference/bound: 0.99 (a one-row dW, a single rounded product whose
bound u is exact); everything else ≤ 0.53.

### 2.5 A hand-computed anchor (`anchor_oracle_matches_the_hand_computation` on the CPU, `anchor_engine_matches_the_hand_computation` on the GPU)

Input "ab" (bytes 97 and 98). Model: d 8, one block, one head of 8, no position table, ε = 1e-6 in f32
(9.999999974752427e-7). Byte table 0; input projection: bit 0 of the byte → channel 1, bit 1 → channel 5. So 'a'
becomes e1 and 'b' becomes e5. conv3 tap 0 = identity, other taps and all biases 0; gate = [I | 0 | 0];
Q = K = V = out = gate = up = down = identity; norms 1; head: row 97 = e1, row 98 = e5, all others 0.

Position by position:
1. x0 = e1, x1 = e5. Norm 1: rms = √(1/8 + ε), c = 1/rms = 2.8284158111056015. n1(0) = c·e1, n1(1) = c·e5.
2. q = k = v = n1. RoPE in halves, pairs (i, i+4), angle t·10000^(−i/4). Position 0: no rotation. Position 1, pair
   (1, 5), angle 0.1: q1 = k1 = (dim 1: −c·sin 0.1; dim 5: c·cos 0.1).
3. Scores scaled by 1/√8. Row 0 sees only itself: o0 = v0 = c·e1. Row 1: s10 = q1·k0/√8 = −c²·sin 0.1/√8 =
   −0.2823692846457051; s11 = c²/√8 = 2.828404497510267 (rotation keeps the norm). Softmax: p0 = 0.042665028113457,
   p1 = 0.957334971886543. o1 = p0·v0 + p1·v1 = (dim 1: p0·c; dim 5: p1·c) (V is not rotated).
4. Residual: r0 = (1 + c)·e1 = 3.8284158111056015·e1; r1 = (dim 1: 0.12067444009736678; dim 5: 3.7077413710082348).
5. Norm 2: n2 = r/√(mean(r²) + ε): n2(0) dim 1 = 2.828426352836303; n2(1) = (0.09200699113659529; 2.8269294407655283).
6. Identity MLP: y = r + silu(n2)·n2, silu(x) = x/(1 + e^−x): y(0) dim 1 = 11.381953609161348; y(1) =
   (0.1251016624448301; 11.252655275765806).
7. Final norm and head: logit[97] = y_dim1/rms(y), logit[98] = y_dim5/rms(y):
   - position 0: logit[97] = 2.828427037414605; the other 255 = 0;
   - position 1: logit[97] = 0.031443161666100825, logit[98] = 2.828252255759119; the other 254 = 0.

These numbers come from the formulas above, worked out with a calculator, not from either implementation. The oracle
matches them to 1e-12; the f32 engine to 6.3e-8 of the row (bound 1.1e-5).

## 3. The tolerances and where they come from

Unit roundoff: u32 = 2^-24 (f32), u16 = 2^-11 (fp16). Formulas in `oracle/mod.rs` (`chain_fwd`, `product_stages`,
`tol_logits`, `tol_grads`), fixed before any GPU run.

**3.1 Logits.** Metric: largest |GPU − oracle| of a row divided by the largest |logit| of the row. Bound `C·u32`, with
C the longest chain of accumulated operations from a byte to a logit (a worst-case bound, adding the errors as if
they all went the same way):
- input: (E+8) + 1 + 7d (7-tap conv) + 1 + 3d (gate) + 1;
- each block: d (norm) + mixing + 1 (residual) + d (norm) + d (gate/up) + 1 + ff (down) + 1;
  - attention: d (Q/K/V) + 2R (rotation angle, an f32 table of t·base^(−2i/dh), error growing with the row R) + dh
    (Q·K) + 2·(rows seen) (softmax) + H·dh (output);
  - liquid beside: max(attention, d + 2R + S) + 2; liquid in place: d + 2R + S (the R-step recurrence adds 2 per step);
- scale up d + d + 32 + 1, down d + d + 1; final norm and head 2d.
In fp16, add 3·P·u16, P = number of matrix products in the chain (each rounds both inputs and the output to 16 bits).
Example, d 32 and 3 blocks: C ≈ 2,600, tolerance 1.55e-4. The 177 M model with T 256: 7.0e-3 (f32), 0.115 (fp16).

**3.2 Gradients.** Per tensor, ‖g_gpu − g_oracle‖ / max(‖g_oracle‖, 1e-3·‖g_all‖) ≤ (2C + B·T)·u32 (forward and
backward plus the sum over B·T rows in each weight gradient), plus 6·P·u16 in fp16. The floor 1e-3·‖g_all‖ avoids
dividing by a near-zero gradient (frozen gate, weights that receive nothing).

**3.3 Weights after 3 steps.** Per element. An element is "determined" if at every step |g| ≥ 10·tg·‖g_tensor‖
(tg = the tolerance of 3.2); its relative gradient error is then ε ≤ tg·(‖g_tensor‖/|g| + 1) (the +1 for the clip
factor), and the Adam update u = m̂/√v̂ moves by at most 2εA/(1−ε), A = Σw|g|/√(Σw'g²) (the weights of m̂ and v̂).
Other elements: |Δu| ≤ 2C', C' = √(Σw²/w') (Cauchy-Schwarz). The η of each step is added, plus a floor
4u|θ| + 8u·Ση. The drift of the weights between steps (order η·ε, 1e-6 relative) is left out because it is smaller
than tg.

**3.4 `iara-nn`.** Product: |fl(x·w) − x·w| ≤ γ_K·Σ|x||w|, γ_K = Ku/(1−Ku), valid for any summation order (the GPU's
included). Norms: γ_(2d+8) on the scale of each term. Chained layers (MLP, attention): relative L2 (d+ff+8)u and
(2d+2T+dh+8)u forward, twice that plus the rows backward.

**3.5 f32 logits, probabilistic bound.** Higham and Mary (2019), Theorem 2.4: taking each rounding error as an
independent zero-mean variable, the product of the C factors (1+δ) of the chain satisfies
|θ| ≤ exp(λ√C·u + C·u²/(1−u)) − 1 with probability ≥ 1 − 2·exp(−λ²(1−u)²/2). λ is set so that the union over the N
compared logits fails with probability ≤ 1e-3: λ = √(2·ln(2N/1e-3)). For non-negative sums the model only breaks
down from about 10⁶ terms in f32; here the largest sums are norms of d ≤ 1,024 terms and softmax denominators of
≤ T terms. 177 M (C ≈ 1.18e5, N = 65,536): λ = 6.11, tolerance 1.25e-4, 56x tighter than the worst case (7.0e-3).
Small shapes (C ≈ 2,600): about 1.9e-5. The worst-case tolerance still holds and is asserted too.

**3.6 fp16/bf16 logits against the oracle with the rounding EMULATED.** `Model::forward16` applies to the f64 oracle
every point where the engine stores 16 bits, each with its code line (listed in `oracle/mod.rs`): every weight matrix
(once per step), the folded front Wg·Wall, the attention and liquid outputs times their gains, the unfolded input, the
OUTPUT of every matrix product (front, Q|K|V, attention output, liquid input and output, gate|up, down, head, that is
the logits themselves), the normalised rows n1, n2 and the final one, the SwiGLU product, the attention output before
its product, the liquid output y and the sum attention + liquid. The residual, the rotation, the attention and the
liquid scan are f32 in the engine and f64 in the oracle. The emulation does not cover scales or liquid in place
(the worst-case bound stays there), nor fp16 attention scores (`half_scores`, off by default).

A first bound, 2·2u·(√n + 1) with n = 1 + 2·blocks, was withdrawn before any GPU run: on the 177 M model it gives
1.17e-2 (fp16), while the WHOLE effect of 16-bit rounding in the oracle (emulated against unrounded) is a Frobenius
norm of 2.77e-4 (fp16) and 2.25e-3 (bf16). A bound 40x larger than the whole effect sees nothing.

Bound in use: tol = 2·√12·E + tol_f32. E = the same metric between the emulated and the unrounded oracle, computed in
the oracle, not measured on the engine. Engine and emulation round the same weights the same way. A stored value only
differs when an f32-level difference pushes it across a rounding boundary, and then by one spacing s. An ordinary
rounding error is uniform in ±s/2 (RMS s/√12). Even if EVERY value fell on the other side, the propagated difference
would be at most √12 times the rounding effect; the factor 2 covers the sample. Metric: relative Frobenius norm of all
logits. For the top-1 margin the same with E = the largest row difference. 177 M: fp16 2.04e-3; bf16 1.57e-2.

What this gives and what it does not: in a deep model a few rounding points are enough for the engine-versus-emulation
difference to reach the order of u16 itself, so the emulation does not give 16-bit runs the teeth of f32. It replaces a
worst-case bound (a sum over P = 72 stages) by one proportional to the real rounding effect, about 50x tighter on the
177 M model (0.115 → 2.0e-3 in fp16; 0.87 → 1.6e-2 in bf16).

No test needed a tolerance larger than the derived one.

## 4. Findings

**4.1 No divergence between engine and oracle.** In f32 the engine stays about 1e-6 from the oracle in logits, cached
generation and gradients, 100x below the bound, in every configuration.

**4.2 GELU in `iara-nn`: the GPU uses the tanh form, the reference the erf form.** Both are published definitions and
differ by up to about 3e-4; BRASA does not use GELU. The GELU test stays off until one form is chosen.

**4.3 A blind spot of the worst-case bound.** Changing the norm ε from 1e-6 to 1e-5 moves the logits by 1.8e-5, below
the derived bound (1.5e-4). A bound built from the measured difference would catch it, but that would be a tolerance
chosen after looking at the result.

**4.4 A usage risk, not a bug.** A model with a frozen liquid layer loaded with `load_weights` alone, without
`init_weights` first, would keep its gate open (the constants are created in `init_weights`). Every current path
(training, probe, CLI) calls `init_weights` first.

**4.5 The real 177 M model.** Fixed 256-byte Portuguese prompt; the oracle on the CPU takes 31 s and 160 MB of RAM.
See 4.7 for the result with the current tolerances: the first, worst-case tolerances (7.0e-3 / 0.115 / 0.87) could
not see a planted mistake of the size the small shapes catch, so they did not prove much on the large model.

**4.6 Negative control through the GPU comparison code.** `negative_controls` breaks the ENGINE (swaps rows 0 and 1 of
the K projection of block 1) and runs the SAME comparison functions that pass the healthy engine (`logits_gap`,
`grads_gap`, `cache_gap`). On the small shapes the broken engine is caught at 1,516x to 1,808x the tolerance (T 128)
and 35x to 56x (head 64, T 512, two scales). The test fails if any of the three comparisons lets the mistake through.

**4.7 The 177 M model with the current tolerances.** Logits on the fixed 256-byte prompt:

| Precision | Metric and reference | Measured | Tolerance | Top-1 |
|---|---|---|---|---|
| f32 | largest row, f64 oracle, probabilistic bound | 2.92e-6 | 1.25e-4 | 256/256; tested at all 256 positions |
| fp16 | Frobenius, oracle with fp16 emulated | 3.06e-4 | 2.04e-3 | 256/256; 18 near-ties excused, 0 disagreements at the other 238 |
| bf16 | Frobenius, oracle with bf16 emulated | 2.46e-3 | 1.57e-2 | 256/256; 77 near-ties excused, 0 disagreements at the other 179 |

Planted mistakes in the real model, through the same comparison code (`real_model_planted_mistakes`; multiple of the
tolerance; "due" = the effect in the f64 oracle is at least 2x the tolerance):

| Mistake | f32 | fp16 | bf16 |
|---|---|---|---|
| K rows swapped, block 1 | **12x, caught** | 0.20x (not due) | 0.16x (not due) |
| head 0 masked, block 0 | **237x, caught** | 1.05x | 0.22x |
| head 0 masked, block 6 | **44x, caught** | 0.51x | 0.18x |
| head 0 masked, block 11 | **51x, caught** | 0.75x | 0.20x |
| MLP skipped, block 6 | **3,408x, caught** | **22.6x, caught** | **2.95x, caught** |
| liquid branch dropped, block 6 | **1,882x, caught** | **19.3x, caught** | **2.53x, caught** |
| q one position ahead, block 0 | **185x, caught** | 1.41x | 0.25x |
| norm ε 1e-6 → 1e-5 | 0.02x (effect 9.9e-8, not due) | 0.15x | 0.16x |

Every due mistake was caught, and the test fails if one is not. f32 has teeth on the 177 M model; in fp16 and bf16 a
swapped K or a masked head stays below the model's own 16-bit noise, so only f32 sees them. A defect that exists only in
the 16-bit kernels and is that small would pass.

**4.8 The block norms do not start at 1.** `initialisation_matches_documented_rule` checks the initialisation against
the written rule: norms 1, gains 1, liquid bias ln(e^{1/τ}−1) with τ spread on a log scale, everything else Kaiming
uniform. All of it matches except the block norm weights `brasa.layer.{i}.ln1.weight` and `ln2.weight`: they are drawn
in ±√(3/d). `init_weights` decides by NAME (it must contain "norm" or end in ".scale"), and the blocks call their norms
`ln1`/`ln2`. The final norm passes the name test and starts at 1. The engine was not changed: changing it changes every
future training run and the golden tests. The test reports the divergence and will say so if the rule is ever
followed. The cost of the defect was measured afterwards; see the README.

**4.9 The τ floor.** The engine uses τ_min = max(τmin/ratio, 1). At the phrase scale 8/32 < 1, so the floor changes
the result. The initialisation test follows the code.

## 5. What the oracle does NOT catch

**5.1 Definitions copied from the engine.** The oracle uses no engine code, but these DEFINITIONS were transcribed from
it. Where no independent source exists, engine and oracle can agree on a design mistake:

| Definition | From | Independent source |
|---|---|---|
| config defaults (liquid beside forces τ (8, 2048); scales force (2, 2, 256, rotary); 3 scales, 2 phrase blocks) | `config.rs` | none |
| τ spread of the frozen gate and the floor τ_min ≥ 1 | `config.rs` | none |
| window start aligned to blocks of 64, `64·⌊t/64⌋ + 64 − win` (not sliding) | `flash_train.hip` | none |
| end of word / phrase rule | `side.rs` | none |
| clip epsilon `clip/(norm + 1e-6)` | `brasa_batch.hip` | none; harmless at realistic norms |
| decay on every parameter, δ = 1 − lr·wd | `brasa_batch.hip`, `batched.rs` | partial: the AdamW form (Loshchilov and Hutter) |
| schedule: warm-up from lr_min, cosine to lr_min | `trainer.rs` | partial: cosine is standard; the call site is checked against hand values |
| RoPE in halves, θ_i = 10000^(−2i/dh) | `brasa_batch.hip` | yes: RoFormer; "halves" is a convention that matches the checkpoints |
| Adam β1, β2, ε | trainer | yes: AdamW |

The hand-computed anchor (2.5) checks the composition independently of these copies: it has no window, scales, liquid
or schedule.

**5.2 Mistakes that would pass.**
- norm ε 1e-6 → 1e-5 (4.3);
- the initialisation in the logits and gradient tests, which load the oracle's weights on top (4.8 checks only the
  statistics: mean, spread, bounds, zeros and ones; not the seed or the draw order);
- any defect that exists only in fp16 and moves about 1 % of a row; bf16 tolerances are about 10x larger still;
- an equal position shift in q and k (invisible, and harmless because the rotation is relative);
- on the 177 M model: in f32, only what moves less than 1.25e-4 of a row; in fp16 and bf16, what stays below about
  2e-3 and 1.6e-2 (a swapped K, a masked head, a shifted q);
- the MFMA attention of gfx942, T 4096 and batch 16 (the 177 M model's training path) do not run on the RX 6750 XT;
  the same tests run unchanged on an MI300X;
- configurations the oracle accepts but never checked by finite differences: `liquid_channels` ≠ 0, liquid in place
  together with scales, kv = heads, and liquid in place and beside in the same model.

**5.3 What the oracle refuses** (`oracle_refuses_what_it_does_not_model`): the copier (on, shuffled, bank,
bank_shifted, bank_mix), the bank (bank_alpha, bank_lag), adaptive and random cuts (boundaries ≠ fixed,
surprise_table), the hippocampus, and the memory, copy-gate and hippocampus-gate tensors. For them there is no
whole-model GPU == CPU contract.

## 6. Adding a new layer to the oracle

1. Write the equation from its paper or design note, not from the kernel. Put the forward in `Model::block` (or in a
   new function called from `forward`) and keep in `BlockCache` what the backward needs.
2. Write the backward by hand in `block_bwd` (or in the backward of `forward` for pieces between blocks), accumulating
   into `Grads` by the parameter's file name.
3. Add the parameters to `Cfg::params()` with the file's name and shape, the config field to `Cfg` and the key to
   `Cfg::from_json` (an unknown key is an error, so the oracle never silently accepts what it does not model).
4. Add a case to `cases()` in `oracle_cpu.rs` and run `reverse_pass_matches_finite_differences`: the backward must match
   finite differences on every new tensor before any GPU run.
5. Add the piece's chain of operations to `chain_fwd` (and its products to `product_stages`) BEFORE running the GPU.
6. Add the same case to `gpu_oracle.rs` (and the mapping in `engine_cfg`) and run logits (f32, fp16, bf16), cache,
   gradients and 3 steps. If the piece has its own initialisation, add the written rule to
   `initialisation_matches_documented_rule`; if it has new parameters, check that `negative_controls` still finds the
   planted mistake.
7. If the GPU goes over the bound, that is a finding. Decide from the equation which side is wrong, write the failing
   test, fix the engine only if it is wrong, and if trained weights depend on the current behaviour, report rather than
   change it.

Commands: CPU `HIP_VISIBLE_DEVICES= cargo test -p iara-brasa --release --test oracle_cpu -- --test-threads 3`;
GPU, one test per process, `cargo test -p iara-brasa --features gpu-tests --release --test gpu_oracle -- --exact <test> --test-threads 1`.
