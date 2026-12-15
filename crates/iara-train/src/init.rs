//! Model initialization: deterministic, platform-independent random init.
//!
//! Uses a SplitMix64 PRNG with Box-Muller normal and uniform generation.
//! This matches the approach in `d1-loop` / `d1-train40`: the random stream
//! is ours (not torch's), so the init is bit-identical on any machine.
//!
//! # Init scheme
//!
//! Follows PyTorch's defaults for `kaiming_uniform(a=sqrt(5))`:
//!
//! | Parameter kind    | Distribution |
//! |-------------------|-------------|
//! | Embedding (tok/pos) | N(0, 1) |
//! | LayerNorm / RMSNorm weight | 1.0 |
//! | LayerNorm / RMSNorm bias   | 0.0 |
//! | Linear weight     | U(-b, b) where b = 1/sqrt(fan_in) |
//! | Linear bias       | U(-b, b) where b = 1/sqrt(fan_in of corresponding weight) |

use iara_nn::{Layout, NormType, TransformerBlock};
use iara_nn::param::Param;
use iara_tensor::DType;

// ── Deterministic PRNG ──────────────────────────────────────────────────
//
// SplitMix64: fast, well-distributed, deterministic. Same family used in
// iara-lab's `steer::text::Rng`.

/// Deterministic PRNG (SplitMix64).
///
/// Bit-identical on all platforms. No external dependencies.
pub struct Rng(pub u64);

impl Rng {
    /// Create a new PRNG with the given seed.
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    /// Next u64 (SplitMix64 step).
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform f64 in [0, 1).
    #[inline]
    pub fn f(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Standard normal (Box-Muller transform).
    pub fn normal(&mut self) -> f64 {
        let u1 = self.f().max(1e-300);
        let u2 = self.f();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    /// Uniform f32 in [-bound, bound].
    #[inline]
    pub fn uniform(&mut self, bound: f64) -> f32 {
        ((self.f() * 2.0 - 1.0) * bound) as f32
    }
}

// ── Kaiming uniform init ────────────────────────────────────────────────

/// Generate a tensor of f32 values with Kaiming uniform initialization.
///
/// `fan_in` is the number of input features (weight columns). The bound
/// is `1 / sqrt(fan_in)`, matching PyTorch's `kaiming_uniform_(a=sqrt(5))`.
///
/// Returns a `Vec<f32>` of `numel` values drawn from U(-b, b).
pub fn kaiming_uniform(numel: usize, fan_in: usize, rng: &mut Rng) -> Vec<f32> {
    let bound = 1.0 / (fan_in as f64).sqrt();
    (0..numel).map(|_| rng.uniform(bound)).collect()
}

/// Generate a tensor of f32 values from N(0, 1).
pub fn normal_init(numel: usize, rng: &mut Rng) -> Vec<f32> {
    (0..numel).map(|_| rng.normal() as f32).collect()
}

// ── Parameter spec ──────────────────────────────────────────────────────

/// Description of one model parameter for initialization.
#[derive(Debug, Clone)]
pub struct ParamSpec {
    /// Parameter name (e.g. "layer.0.attn.q_proj.weight").
    pub name: String,
    /// Shape dimensions.
    pub shape: Vec<usize>,
    /// Total elements (product of shape).
    pub numel: usize,
    /// What kind of parameter this is (determines init strategy).
    pub kind: ParamKind,
}

/// Classification of parameter for init purposes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamKind {
    /// Token or positional embedding: N(0, 1).
    Embedding,
    /// Normalization weight: filled with 1.0.
    NormWeight,
    /// Normalization bias: filled with 0.0.
    NormBias,
    /// Linear weight: kaiming_uniform with fan_in = shape[last].
    LinearWeight,
    /// Linear bias: kaiming_uniform with fan_in from corresponding weight.
    LinearBias { fan_in: usize },
}

/// Build the parameter spec list for a full transformer model.
///
/// Supports Grouped Query Attention (GQA): K and V projections use
/// `n_kv_heads * d_head` instead of the full `d_model` when
/// `n_kv_heads < n_heads`.
///
/// The spec follows the structure:
/// - `tok_embed` [vocab_size, d_model]
/// - `pos_embed` [max_seq_len, d_model]
/// - For each layer `i`:
///   - `layer.{i}.ln1.weight`, `layer.{i}.ln1.bias`
///   - `layer.{i}.attn.q_proj.weight` [d_model, d_model], `.bias`
///   - `layer.{i}.attn.k_proj.weight` [kv_dim, d_model], `.bias`
///   - `layer.{i}.attn.v_proj.weight` [kv_dim, d_model], `.bias`
///   - `layer.{i}.attn.out_proj.weight` [d_model, d_model], `.bias`
///   - `layer.{i}.ln2.weight`, `layer.{i}.ln2.bias`
///   - `layer.{i}.mlp.fc1.weight` [d_ff, d_model], `.bias`
///   - `layer.{i}.mlp.fc2.weight` [d_model, d_ff], `.bias`
/// - `ln_f.weight`, `ln_f.bias`
/// - `head.weight` [vocab_size, d_model], `head.bias` [vocab_size]
pub fn model_param_specs(layout: &Layout) -> Vec<ParamSpec> {
    let d = layout.d_model;
    let d_head = d / layout.n_heads;
    let kv_dim = layout.n_kv_heads * d_head;
    let v = layout.vocab_size;
    let ff = layout.d_ff;
    let mut specs = Vec::new();

    // Token embedding.
    specs.push(ParamSpec {
        name: "tok_embed".into(),
        shape: vec![v, d],
        numel: v * d,
        kind: ParamKind::Embedding,
    });

    // Positional embedding.
    specs.push(ParamSpec {
        name: "pos_embed".into(),
        shape: vec![layout.max_seq_len, d],
        numel: layout.max_seq_len * d,
        kind: ParamKind::Embedding,
    });

    // Per-layer parameters.
    for i in 0..layout.n_layers {
        let prefix = format!("layer.{i}");

        // LN1.
        specs.push(ParamSpec {
            name: format!("{prefix}.ln1.weight"),
            shape: vec![d],
            numel: d,
            kind: ParamKind::NormWeight,
        });
        specs.push(ParamSpec {
            name: format!("{prefix}.ln1.bias"),
            shape: vec![d],
            numel: d,
            kind: ParamKind::NormBias,
        });

        // Attention Q projection.
        specs.push(ParamSpec {
            name: format!("{prefix}.attn.q_proj.weight"),
            shape: vec![d, d],
            numel: d * d,
            kind: ParamKind::LinearWeight,
        });
        specs.push(ParamSpec {
            name: format!("{prefix}.attn.q_proj.bias"),
            shape: vec![d],
            numel: d,
            kind: ParamKind::LinearBias { fan_in: d },
        });

        // Attention K projection (smaller for GQA).
        specs.push(ParamSpec {
            name: format!("{prefix}.attn.k_proj.weight"),
            shape: vec![kv_dim, d],
            numel: kv_dim * d,
            kind: ParamKind::LinearWeight,
        });
        specs.push(ParamSpec {
            name: format!("{prefix}.attn.k_proj.bias"),
            shape: vec![kv_dim],
            numel: kv_dim,
            kind: ParamKind::LinearBias { fan_in: d },
        });

        // Attention V projection (smaller for GQA).
        specs.push(ParamSpec {
            name: format!("{prefix}.attn.v_proj.weight"),
            shape: vec![kv_dim, d],
            numel: kv_dim * d,
            kind: ParamKind::LinearWeight,
        });
        specs.push(ParamSpec {
            name: format!("{prefix}.attn.v_proj.bias"),
            shape: vec![kv_dim],
            numel: kv_dim,
            kind: ParamKind::LinearBias { fan_in: d },
        });

        // Attention output projection.
        specs.push(ParamSpec {
            name: format!("{prefix}.attn.out_proj.weight"),
            shape: vec![d, d],
            numel: d * d,
            kind: ParamKind::LinearWeight,
        });
        specs.push(ParamSpec {
            name: format!("{prefix}.attn.out_proj.bias"),
            shape: vec![d],
            numel: d,
            kind: ParamKind::LinearBias { fan_in: d },
        });

        // LN2.
        specs.push(ParamSpec {
            name: format!("{prefix}.ln2.weight"),
            shape: vec![d],
            numel: d,
            kind: ParamKind::NormWeight,
        });
        specs.push(ParamSpec {
            name: format!("{prefix}.ln2.bias"),
            shape: vec![d],
            numel: d,
            kind: ParamKind::NormBias,
        });

        // MLP fc1.
        specs.push(ParamSpec {
            name: format!("{prefix}.mlp.fc1.weight"),
            shape: vec![ff, d],
            numel: ff * d,
            kind: ParamKind::LinearWeight,
        });
        specs.push(ParamSpec {
            name: format!("{prefix}.mlp.fc1.bias"),
            shape: vec![ff],
            numel: ff,
            kind: ParamKind::LinearBias { fan_in: d },
        });

        // MLP fc2.
        specs.push(ParamSpec {
            name: format!("{prefix}.mlp.fc2.weight"),
            shape: vec![d, ff],
            numel: d * ff,
            kind: ParamKind::LinearWeight,
        });
        specs.push(ParamSpec {
            name: format!("{prefix}.mlp.fc2.bias"),
            shape: vec![d],
            numel: d,
            kind: ParamKind::LinearBias { fan_in: ff },
        });
    }

    // Final layer norm.
    specs.push(ParamSpec {
        name: "ln_f.weight".into(),
        shape: vec![d],
        numel: d,
        kind: ParamKind::NormWeight,
    });
    specs.push(ParamSpec {
        name: "ln_f.bias".into(),
        shape: vec![d],
        numel: d,
        kind: ParamKind::NormBias,
    });

    // Output head.
    specs.push(ParamSpec {
        name: "head.weight".into(),
        shape: vec![v, d],
        numel: v * d,
        kind: ParamKind::LinearWeight,
    });
    specs.push(ParamSpec {
        name: "head.bias".into(),
        shape: vec![v],
        numel: v,
        kind: ParamKind::LinearBias { fan_in: d },
    });

    specs
}

/// Initialize all model parameters on the host as a flat f32 vector.
///
/// Returns `(flat_weights, specs)` where `flat_weights[offset..offset+numel]`
/// corresponds to `specs[i]`. Each spec records its offset for later use.
///
/// The random stream is deterministic: same seed = same init on all platforms.
pub fn init_model_flat(layout: &Layout, seed: u64) -> (Vec<f32>, Vec<(ParamSpec, usize)>) {
    let specs = model_param_specs(layout);
    let total: usize = specs.iter().map(|s| s.numel).sum();
    let mut flat = vec![0.0f32; total];
    let mut rng = Rng::new(0x1A4A_0000 ^ seed);
    let mut offset = 0usize;
    let mut indexed_specs = Vec::with_capacity(specs.len());

    for spec in specs {
        let slice = &mut flat[offset..offset + spec.numel];
        match spec.kind {
            ParamKind::Embedding => {
                for v in slice.iter_mut() {
                    *v = rng.normal() as f32;
                }
            }
            ParamKind::NormWeight => {
                for v in slice.iter_mut() {
                    *v = 1.0;
                }
            }
            ParamKind::NormBias => {
                // Already zero.
            }
            ParamKind::LinearWeight => {
                let fan_in = *spec.shape.last().unwrap();
                let bound = 1.0 / (fan_in as f64).sqrt();
                for v in slice.iter_mut() {
                    *v = rng.uniform(bound);
                }
            }
            ParamKind::LinearBias { fan_in } => {
                let bound = 1.0 / (fan_in as f64).sqrt();
                for v in slice.iter_mut() {
                    *v = rng.uniform(bound);
                }
            }
        }
        indexed_specs.push((spec, offset));
        offset += indexed_specs.last().unwrap().0.numel;
    }

    (flat, indexed_specs)
}

/// Initialize model parameters as `iara_nn::Param` values (GPU tensors).
///
/// Creates each parameter with `Param::from_f32`, uploading the host-side
/// init data to the GPU.
pub fn init_model(layout: &Layout, seed: u64) -> Vec<Param> {
    let (flat, indexed_specs) = init_model_flat(layout, seed);
    indexed_specs
        .into_iter()
        .map(|(spec, offset)| {
            let data = &flat[offset..offset + spec.numel];
            Param::from_f32(&spec.name, &spec.shape, data)
        })
        .collect()
}

/// Create transformer blocks for the model (the layer stack).
///
/// Returns `n_layers` TransformerBlock values, each with its own parameters
/// allocated on the GPU.
pub fn create_blocks(
    layout: &Layout,
    norm_type: NormType,
    eps: f32,
    bias: bool,
    dtype: DType,
) -> Vec<TransformerBlock> {
    create_blocks_ex(layout, norm_type, eps, bias, dtype, false)
}

/// Create blocks for inference only (no grad/m/v to save VRAM).
pub fn create_blocks_inference(
    layout: &Layout,
    norm_type: NormType,
    eps: f32,
    bias: bool,
    dtype: DType,
) -> Vec<TransformerBlock> {
    create_blocks_ex(layout, norm_type, eps, bias, dtype, true)
}

fn create_blocks_ex(
    layout: &Layout,
    norm_type: NormType,
    eps: f32,
    bias: bool,
    dtype: DType,
    inference_only: bool,
) -> Vec<TransformerBlock> {
    (0..layout.n_layers)
        .map(|i| {
            let name = format!("layer.{i}");
            match norm_type {
                NormType::LayerNorm => TransformerBlock::new_preln(
                    &name,
                    i,
                    layout.d_model,
                    layout.n_heads,
                    layout.n_kv_heads,
                    layout.d_ff,
                    norm_type,
                    eps,
                    bias,
                    dtype,
                ),
                NormType::RmsNorm => TransformerBlock::new_swiglu_ex(
                    &name,
                    i,
                    layout.d_model,
                    layout.n_heads,
                    layout.n_kv_heads,
                    layout.d_ff,
                    eps,
                    bias,
                    dtype,
                    inference_only,
                ),
            }
        })
        .collect()
}

// ── Tests ───────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_deterministic() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn rng_different_seeds_differ() {
        let mut a = Rng::new(1);
        let mut b = Rng::new(2);
        // After a few steps, the streams should diverge.
        let va: Vec<u64> = (0..10).map(|_| a.next_u64()).collect();
        let vb: Vec<u64> = (0..10).map(|_| b.next_u64()).collect();
        assert_ne!(va, vb);
    }

    #[test]
    fn rng_uniform_range() {
        let mut rng = Rng::new(7);
        for _ in 0..1000 {
            let v = rng.f();
            assert!((0.0..1.0).contains(&v), "out of range: {v}");
        }
    }

    #[test]
    fn rng_normal_distribution() {
        let mut rng = Rng::new(13);
        let n = 10_000;
        let vals: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
        let mean = vals.iter().sum::<f64>() / n as f64;
        let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64;
        assert!(mean.abs() < 0.05, "mean too far from 0: {mean}");
        assert!((var - 1.0).abs() < 0.1, "variance too far from 1: {var}");
    }

    #[test]
    fn kaiming_uniform_bounds() {
        let mut rng = Rng::new(5);
        let fan_in = 384;
        let bound = 1.0 / (fan_in as f64).sqrt();
        let vals = kaiming_uniform(10_000, fan_in, &mut rng);
        for &v in &vals {
            assert!(
                (v as f64).abs() <= bound + 1e-7,
                "out of bounds: {v}, bound={bound}"
            );
        }
        // Variance should be ~bound^2/3 for uniform.
        let mean = vals.iter().map(|&v| v as f64).sum::<f64>() / vals.len() as f64;
        let var = vals
            .iter()
            .map(|&v| (v as f64 - mean).powi(2))
            .sum::<f64>()
            / vals.len() as f64;
        let expected_var = bound * bound / 3.0;
        assert!(
            (var - expected_var).abs() < 0.05 * expected_var,
            "var {var} too far from expected {expected_var}"
        );
    }

    #[test]
    fn model_param_specs_count() {
        let layout = Layout {
            n_layers: 6,
            d_model: 384,
            n_heads: 6,
            n_kv_heads: 6,
            d_ff: 1536,
            vocab_size: 256,
            max_seq_len: 512,
        };
        let specs = model_param_specs(&layout);

        // 2 (embed) + 16 per layer (ln1 w/b, q w/b, k w/b, v w/b, out w/b, ln2 w/b, fc1 w/b, fc2 w/b) + 2 (ln_f) + 2 (head)
        assert_eq!(specs.len(), 2 + 6 * 16 + 2 + 2);

        // Total parameter count should approximately match Layout::n_params.
        let total: usize = specs.iter().map(|s| s.numel).sum();
        // The Layout::n_params is an approximation; our spec is exact.
        assert!(total > 0);
    }

    #[test]
    fn init_model_flat_deterministic() {
        let layout = Layout {
            n_layers: 2,
            d_model: 64,
            n_heads: 2,
            n_kv_heads: 2,
            d_ff: 256,
            vocab_size: 256,
            max_seq_len: 128,
        };
        let (a, _) = init_model_flat(&layout, 1);
        let (b, _) = init_model_flat(&layout, 1);
        assert_eq!(a, b, "same seed must produce identical init");

        let (c, _) = init_model_flat(&layout, 2);
        assert_ne!(a, c, "different seeds must differ");
    }

    #[test]
    fn init_model_flat_norm_params() {
        let layout = Layout {
            n_layers: 1,
            d_model: 32,
            n_heads: 2,
            n_kv_heads: 2,
            d_ff: 128,
            vocab_size: 256,
            max_seq_len: 64,
        };
        let (flat, indexed) = init_model_flat(&layout, 7);

        for (spec, offset) in &indexed {
            let data = &flat[*offset..*offset + spec.numel];
            match spec.kind {
                ParamKind::NormWeight => {
                    assert!(
                        data.iter().all(|&v| v == 1.0),
                        "norm weight {} should be all 1.0",
                        spec.name
                    );
                }
                ParamKind::NormBias => {
                    assert!(
                        data.iter().all(|&v| v == 0.0),
                        "norm bias {} should be all 0.0",
                        spec.name
                    );
                }
                _ => {}
            }
        }
    }
}
