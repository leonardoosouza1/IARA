//! Autoregressive generation: one byte per forward pass, fixed buffers.
//!
//! The reference, and the path of the models that `cache.rs` refuses.
//! `cache::CachedGenerator` does one row of work per byte instead.

use iara_hip::dispatch::{GpuContext, GpuPtr};

use crate::batched::{batched_supported, BatchInput};
use crate::config::BrasaConfig;
use crate::model::{BrasaModel, SimpleRng};

/// Sequence lengths are rounded up to this many positions, so a growing text
/// uses few distinct launch sizes. Positions past the text do not influence
/// the ones before them.
const LENGTH_STEP: usize = 128;

/// Next-byte logits for a growing text.
///
/// All device memory is allocated by [`new`](Self::new) for the model's full
/// context; [`next_logits`](Self::next_logits) neither allocates nor frees.
pub struct Generator {
    /// Device copy of the context window.
    input: GpuPtr,
    /// Host copy of the context window, padded to `max_seq_len`.
    window: Vec<u8>,
    logits: Vec<f32>,
    batched: bool,
}

impl Generator {
    /// Allocate the buffers for `model`. Release them with [`free`](Self::free).
    pub fn new(model: &mut BrasaModel, gpu: &mut GpuContext) -> Self {
        let max_seq = model.config.max_seq_len;
        let batched = batched_supported(&model.config);
        if batched {
            model.ensure_batch(1, max_seq, 1, gpu);
        } else {
            model.reserve_forward(max_seq, gpu);
        }
        Self {
            input: gpu.alloc_bytes(max_seq).expect("alloc generation window"),
            window: vec![b' '; max_seq],
            logits: vec![0.0; BrasaConfig::VOCAB_SIZE],
            batched,
        }
    }

    /// Logits of the byte that follows `text` (its last `max_seq_len` bytes
    /// are the context). `text` must not be empty.
    pub fn next_logits(&mut self, model: &mut BrasaModel, text: &[u8], gpu: &mut GpuContext) -> &[f32] {
        let max_seq = self.window.len();
        let context = &text[text.len().saturating_sub(max_seq)..];
        let len = context.len();
        assert!(len > 0, "generation needs at least one byte of context");
        if self.batched {
            self.window[..len].copy_from_slice(context);
            let seq_len = len.next_multiple_of(LENGTH_STEP).min(max_seq);
            model.upload_windows(&self.window, self.input, max_seq, 1, seq_len, gpu).expect("generation window");
            // The forward also computes a loss; it is not read, so any valid
            // target will do.
            model.forward_eval(&BatchInput { input: self.input, target: self.input, stride: max_seq, batch: 1, seq_len }, gpu);
            model.logits_row(len - 1, &mut self.logits, gpu);
        } else {
            let all = model.forward_gpu(context, gpu);
            self.logits.copy_from_slice(&all[(len - 1) * BrasaConfig::VOCAB_SIZE..]);
        }
        &self.logits
    }

    /// Release the device window.
    pub fn free(self, model: &mut BrasaModel, gpu: &mut GpuContext) {
        model.forget_windows(self.input, gpu);
        // SAFETY: allocated in `new`, freed once (`self` is consumed).
        unsafe { gpu.free(self.input).expect("free generation window"); }
    }
}

/// Error unless `temperature` is zero or a positive number.
pub fn check_temperature(temperature: f64) -> Result<(), String> {
    if temperature.is_finite() && temperature >= 0.0 {
        Ok(())
    } else {
        Err(format!("temperature must be zero or a positive number, got {temperature}"))
    }
}

/// One byte drawn from `softmax(logits / temperature)`; the most likely byte
/// when `temperature` is zero.
///
/// Logits without a distribution (a NaN, an infinity, all `-inf`) and invalid
/// temperatures are errors. Single `-inf` logits are bytes of probability zero.
pub fn draw(logits: &[f32], temperature: f64, rng: &mut SimpleRng) -> Result<u8, String> {
    check_temperature(temperature)?;
    if let Some(i) = logits.iter().position(|x| x.is_nan() || *x == f32::INFINITY) {
        return Err(format!("the model returned {} as the logit of byte {i}", logits[i]));
    }
    let (top, max) = logits.iter().copied().enumerate()
        .fold((0, f32::NEG_INFINITY), |best, (i, x)| if x > best.1 { (i, x) } else { best });
    if max == f32::NEG_INFINITY {
        return Err("the model gave no byte a finite logit".into());
    }
    if temperature == 0.0 {
        return Ok(top as u8);
    }
    let weight = |x: f32| ((x - max) as f64 / temperature).exp();
    let mut u = rng.next_f64() * logits.iter().map(|&x| weight(x)).sum::<f64>();
    for (byte, &x) in logits.iter().enumerate() {
        u -= weight(x);
        if u < 0.0 {
            return Ok(byte as u8);
        }
    }
    // Rounding left a sliver of `u`.
    Ok(top as u8)
}

/// Uniform number in [0, 1) with 24 bits, number `index` of the stream `seed` (SplitMix64
/// of `seed + (index + 1) * golden`). `bd_pick` computes the same on the device.
pub fn uniform24(seed: u64, index: u64) -> f32 {
    let mut z = seed.wrapping_add(index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 40) as f32 * (1.0 / 16_777_216.0)
}

/// Sort key of a logit: larger first, ties to the lower byte; -0 counts as +0.
fn order_key(x: f32, byte: usize) -> u64 {
    let u = (if x == 0.0 { 0.0f32 } else { x }).to_bits();
    let o = if u & 0x8000_0000 != 0 { !u } else { u | 0x8000_0000 };
    (o as u64) << 32 | (255 - byte) as u64
}

/// Byte drawn among the `k` largest logits (`k` = 1: the largest, ties to the lower byte, as
/// [`draw`] with T = 0), with weights `exp((l - l_max) inv_t)` in f32, summed in order from
/// the largest: the first byte whose running sum passes `u` times the total. The rule of
/// `bd_pick` (brasa_decode.hip), which the device path is tested against. NaN or +inf: error.
pub fn pick_top_k(logits: &[f32], k: usize, inv_t: f32, u: f32) -> Result<u8, String> {
    assert_eq!(logits.len(), 256, "one logit per byte value");
    if let Some(i) = logits.iter().position(|x| x.is_nan() || *x == f32::INFINITY) {
        return Err(format!("the model returned {} as the logit of byte {i}", logits[i]));
    }
    let mut keys = [0u64; 256];
    for (i, k) in keys.iter_mut().enumerate() { *k = order_key(logits[i], i); }
    keys.sort_unstable_by(|a, b| b.cmp(a));
    let byte = |key: u64| 255 - (key & 0xFFFF_FFFF) as usize;
    let k = k.clamp(1, 256);
    if k == 1 { return Ok(byte(keys[0]) as u8); }
    let top = logits[byte(keys[0])];
    let mut w = [0f32; 256];
    let mut sum = 0f32;
    for i in 0..k {
        w[i] = ((logits[byte(keys[i])] - top) * inv_t).exp();
        sum += w[i];
    }
    let r = u * sum;
    let mut run = 0f32;
    for i in 0..k {
        run += w[i];
        if run > r { return Ok(byte(keys[i]) as u8); }
    }
    Ok(byte(keys[0]) as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pick_top_k_greedy_is_draw_at_zero_temperature() {
        let mut rng = SimpleRng::new(3);
        for _ in 0..200 {
            let mut l: Vec<f32> = (0..256).map(|_| (rng.next_f64() * 8.0 - 4.0) as f32).collect();
            // Ties, including -0 against +0, go to the lower byte in both.
            l[17] = 9.0;
            l[200] = 9.0;
            assert_eq!(pick_top_k(&l, 1, 1.0, 0.5).unwrap(), draw(&l, 0.0, &mut rng).unwrap());
            let mut z = vec![-1.0f32; 256];
            z[40] = -0.0;
            z[30] = 0.0;
            assert_eq!(pick_top_k(&z, 1, 1.0, 0.5).unwrap(), draw(&z, 0.0, &mut rng).unwrap());
        }
        let mut bad = vec![0.0f32; 256];
        bad[3] = f32::NAN;
        assert!(pick_top_k(&bad, 1, 1.0, 0.5).is_err());
    }

    #[test]
    fn pick_top_k_stays_in_the_top_k_and_follows_the_weights() {
        let mut l = vec![-30.0f32; 256];
        for (b, v) in [(b'a', 2.0f32), (b'b', 1.0), (b'c', 0.0), (b'd', -1.0)] { l[b as usize] = v; }
        let (n, k) = (200_000u64, 3usize);
        let mut count = [0u64; 256];
        for i in 0..n { count[pick_top_k(&l, k, 1.0, uniform24(11, i)).unwrap() as usize] += 1; }
        assert_eq!(count[b'd' as usize], 0, "outside the top 3");
        let z: f64 = [2.0f64, 1.0, 0.0].iter().map(|x| (x - 2.0f64).exp()).sum();
        for (b, v) in [(b'a', 2.0f64), (b'b', 1.0), (b'c', 0.0)] {
            let want = (v - 2.0).exp() / z;
            let got = count[b as usize] as f64 / n as f64;
            assert!((got - want).abs() < 0.01, "byte {b}: {got} against {want}");
        }
        // The uniform numbers fill [0, 1).
        let u: Vec<f32> = (0..10_000).map(|i| uniform24(5, i)).collect();
        assert!(u.iter().all(|&x| (0.0..1.0).contains(&x)));
        let mean = u.iter().map(|&x| x as f64).sum::<f64>() / u.len() as f64;
        assert!((mean - 0.5).abs() < 0.02);
    }

    #[test]
    fn uniform_covers_the_unit_interval() {
        let mut rng = SimpleRng::new(1);
        let n = 100_000;
        let mut tenths = [0usize; 10];
        for _ in 0..n {
            let u = rng.next_f64();
            assert!((0.0..1.0).contains(&u), "{u} outside [0, 1)");
            tenths[(u * 10.0) as usize] += 1;
        }
        // Expected 10000 per tenth, standard deviation 95.
        for (i, &c) in tenths.iter().enumerate() {
            assert!((9_500..=10_500).contains(&c), "tenth {i}: {c} of {n} draws");
        }
    }

    #[test]
    fn draw_reproduces_a_known_distribution() {
        // Mass on both ends of the byte range: a generator that never passes
        // 0.5 cannot reach the second half.
        let mut p = [0.0f64; 256];
        for (byte, q) in [(b' ', 0.30), (b'a', 0.15), (b'e', 0.05), (b't', 0.25), (0xC3, 0.20), (0xFF, 0.05)] {
            p[byte as usize] = q;
        }
        for temperature in [1.0, 0.6] {
            let logits: Vec<f32> = p.iter().map(|q| q.ln() as f32).collect();
            let z: f64 = p.iter().map(|q| q.powf(1.0 / temperature)).sum();
            let n = 100_000;
            let mut rng = SimpleRng::new(7);
            let mut count = [0usize; 256];
            for _ in 0..n {
                count[draw(&logits, temperature, &mut rng).unwrap() as usize] += 1;
            }
            for (byte, (&c, q)) in count.iter().zip(&p).enumerate() {
                let want = q.powf(1.0 / temperature) / z;
                let sd = (want * (1.0 - want) / n as f64).sqrt();
                let got = c as f64 / n as f64;
                assert!((got - want).abs() <= 5.0 * sd, "T {temperature}, byte {byte}: {got:.4}, expected {want:.4}");
            }
        }
    }

    #[test]
    fn broken_logits_and_temperatures_are_errors() {
        let mut rng = SimpleRng::new(1);
        for t in [0.0, 0.8] {
            assert!(draw(&[f32::NAN; 256], t, &mut rng).unwrap_err().contains("NaN"));
            assert!(draw(&[f32::NEG_INFINITY; 256], t, &mut rng).is_err());
            let mut one = [0.0f32; 256];
            one[65] = f32::NAN;
            assert!(draw(&one, t, &mut rng).unwrap_err().contains("byte 65"));
            one[65] = f32::INFINITY;
            assert!(draw(&one, t, &mut rng).is_err());
        }
        for t in [f64::NAN, f64::INFINITY, -0.5] {
            assert!(draw(&[0.0; 256], t, &mut rng).unwrap_err().contains("temperature"));
        }
    }

    #[test]
    fn sixteen_bit_logits_are_refused() {
        use crate::precision::Precision;
        assert!(Precision::F32.require_f32("logits_row").is_ok());
        for p in [Precision::Fp16, Precision::Bf16] {
            assert!(p.require_f32("logits_row").unwrap_err().contains(p.name()));
        }
    }

    #[test]
    fn zero_temperature_is_greedy_and_seeds_repeat() {
        let mut logits = vec![0.0f32; 256];
        logits[200] = 1.0;
        assert_eq!(draw(&logits, 0.0, &mut SimpleRng::new(3)), Ok(200));
        let text = |seed| { let mut r = SimpleRng::new(seed); (0..64).map(|_| draw(&logits, 0.8, &mut r).unwrap()).collect::<Vec<_>>() };
        assert_eq!(text(5), text(5));
        assert_ne!(text(5), text(6));
    }
}
