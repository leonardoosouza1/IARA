//! Speed of the bf16 products of one transformer block, by width and slicing.
//!
//!   gemm_shapes model N d ff [parts...]        all 12 products of a block (Q|K|V, out, gate|up, down)
//!   gemm_shapes pad N M K pad [pad...]         one weight [M, K], rows padded by `pad` elements
//!
//! Several commands can be given, separated by `,`. Times are the best of 4 rounds of 2 calls,
//! after 5 s of warm-up.

use std::ffi::c_void;
use std::time::Instant;

use iara_hip::blas::{gemm_half_strided_batched, HalfType};
use iara_hip::dispatch::{GpuContext, GpuPtr};

struct Bench { gpu: GpuContext, x: GpuPtr, y: GpuPtr, w: GpuPtr }

impl Bench {
    /// Seconds of op 0 (forward), 1 (input gradient) or 2 (weight gradient) in `p` row slices.
    fn time(&mut self, op: usize, n: usize, m: usize, k: usize, p: usize, pad: usize) -> f64 {
        let (x, y, w) = (self.x.0 as *const c_void, self.y.0, self.w.0);
        let (c, lk, lm) = (n / p, k + pad, m + pad);
        let i = |v: usize| v as i32;
        let mut best = f64::MAX;
        for _ in 0..4 {
            self.gpu.synchronize().unwrap();
            let t = Instant::now();
            for _ in 0..2 {
                let (b, sx, sy) = (self.gpu.blas(), (c * lk) as i64, (c * lm) as i64);
                unsafe {
                    match op {
                        0 => gemm_half_strided_batched(b, HalfType::Bf16, (false, true), (i(c), i(m), i(k)), false,
                            (x, i(lk), sx), (w, i(lk), 0), (y, i(lm), sy), i(p)),
                        1 => gemm_half_strided_batched(b, HalfType::Bf16, (false, false), (i(c), i(k), i(m)), false,
                            (y, i(lm), sy), (w, i(lk), 0), (x as *mut c_void, i(lk), sx), i(p)),
                        _ => gemm_half_strided_batched(b, HalfType::Bf16, (true, false), (i(m), i(k), i(c)), false,
                            (y, i(lm), sy), (x, i(lk), sx), (w, i(lk), (m * lk) as i64), i(p)),
                    }.unwrap();
                }
            }
            self.gpu.synchronize().unwrap();
            best = best.min(t.elapsed().as_secs_f64() / 2.0);
        }
        best
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(!args.is_empty(), "usage: gemm_shapes model N D FF [PARTS...] | pad N M K PAD...  (several commands: separate them with a comma of its own)");
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu");
    let alloc = |b: usize| gpu.alloc_bytes(b).expect("alloc");
    let (x, y, w) = (alloc(4 << 30), alloc(4 << 30), alloc(4 << 30));
    for p in [x, y, w] { unsafe { gpu.fill_f32(p, 0.0, (4usize << 30) / 4).unwrap(); } }
    let mut b = Bench { gpu, x, y, w };
    // Clocks and memory need seconds to settle: early calls are up to a quarter slower.
    let t = Instant::now();
    while t.elapsed().as_secs_f64() < 5.0 { b.time(0, 65536, 4096, 1024, 1, 0); }
    for cmd in args.split(|a| a == ",") {
        let v: Vec<usize> = cmd[1..].iter().map(|s| s.parse().expect("number")).collect();
        match cmd[0].as_str() {
            "model" => {
                let (n, d, ff) = (v[0], v[1], v[2]);
                let parts: Vec<usize> = if v.len() > 3 { v[3..].to_vec() } else { vec![1, 2, 4, 8, 16, 32] };
                let (mut one, mut best, mut flops) = (0.0, 0.0, 0.0);
                let mut line = String::new();
                for (name, m, k) in [("qkv", 2 * d, d), ("out", d, d), ("gu", 2 * ff, d), ("down", d, ff)] {
                    for op in 0..3 {
                        let f = 2.0 * (n * m * k) as f64;
                        let t: Vec<(f64, usize)> = parts.iter().filter(|p| n % **p == 0 && (op != 2 || **p * m * k * 2 <= 4 << 30))
                            .map(|&p| (b.time(op, n, m, k, p, 0), p)).collect();
                        let t1 = t[0].0;
                        let tb = t.iter().copied().fold((f64::MAX, 0), |a, c| if c.0 < a.0 { c } else { a });
                        one += t1; best += tb.0; flops += f;
                        line += &format!(" {name}.{} {:.0}/{:.0}@{}", ["fwd", "dx", "dw"][op], f / t1 / 1e12, f / tb.0 / 1e12, tb.1);
                    }
                }
                println!("N={n} d={d} ff={ff}: block {:.1} ms unsplit ({:.0} TFLOPS), {:.1} ms best split ({:.0} TFLOPS) |{line}",
                    one * 1e3, flops / one / 1e12, best * 1e3, flops / best / 1e12);
            }
            "pad" => {
                let (n, m, k) = (v[0], v[1], v[2]);
                for &pad in &v[3..] {
                    let t: Vec<String> = (0..3).map(|op| format!("{:.0}", 2.0 * (n * m * k) as f64 / b.time(op, n, m, k, 1, pad) / 1e12)).collect();
                    println!("N={n} M={m} K={k} pad={pad}: fwd {} dx {} dw {} TFLOPS", t[0], t[1], t[2]);
                }
            }
            other => panic!("unknown command {other}"),
        }
    }
}
