//! Independent host F64 forward of a Qwen2-style model, for gradient checks by
//! central differences. Plain loops, written from the model definition, sharing
//! nothing with the GPU code but the parameter layout.

use iara_finetune::arch::Arch;

/// All parameters as F64: matrices, vectors, and optional dense deltas.
pub struct Oracle<'a> {
    pub a: &'a Arch,
    pub tok: &'a [i32],
    pub starts: &'a [i32],
    pub t: usize,
}

fn rms(x: &[f64], g: &[f64], eps: f64) -> Vec<f64> {
    let r = (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + eps).sqrt();
    x.iter().zip(g).map(|(v, g)| v / r * g).collect()
}

fn mul(w: &[f64], x: &[f64]) -> Vec<f64> {
    w.chunks_exact(x.len()).map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum()).collect()
}

impl Oracle<'_> {
    /// Loss of every token, `[B * T]`, given the effective weights.
    pub fn losses(&self, mats: &[f64], vecs: &[f64]) -> Vec<f64> {
        let a = self.a;
        let (d, dh, t) = (a.d, a.dh(), self.t);
        let eps = a.eps as f64;
        let mut out = Vec::new();
        for &s in self.starts {
            let ids = &self.tok[s as usize..s as usize + t + 1];
            let mut x: Vec<Vec<f64>> = ids[..t].iter().map(|&i| mats[i as usize * d..][..d].to_vec()).collect();
            for l in 0..a.layers {
                let m = |site: usize| { let (o, m, k) = a.site(l, site); &mats[o..o + m * k] };
                let (bias, n1, n2) = a.vecs(l);
                let rows: Vec<Vec<f64>> = x.iter().enumerate().map(|(pos, x)| {
                    let mut r = mul(m(0), &rms(x, &vecs[n1..n1 + d], eps));
                    for (v, b) in r.iter_mut().zip(&vecs[bias..]) { *v += b; }
                    for h in 0..a.heads + a.kv {
                        for i in 0..dh / 2 {
                            let ang = pos as f64 * (a.theta as f64).powf(-2.0 * i as f64 / dh as f64);
                            let (p, q) = (r[h * dh + i], r[h * dh + i + dh / 2]);
                            r[h * dh + i] = p * ang.cos() - q * ang.sin();
                            r[h * dh + i + dh / 2] = q * ang.cos() + p * ang.sin();
                        }
                    }
                    r
                }).collect();
                for pos in 0..t {
                    let mut o = vec![0.0; d];
                    for h in 0..a.heads {
                        let k = (a.heads + h / (a.heads / a.kv)) * dh;
                        let score: Vec<f64> = (0..=pos).map(|j| (0..dh).map(|c| rows[pos][h * dh + c] * rows[j][k + c]).sum::<f64>() / (dh as f64).sqrt()).collect();
                        let top = score.iter().cloned().fold(f64::MIN, f64::max);
                        let z: f64 = score.iter().map(|s| (s - top).exp()).sum();
                        for j in 0..=pos {
                            let p = (score[j] - top).exp() / z;
                            for c in 0..dh { o[h * dh + c] += p * rows[j][k + a.kv * dh + c]; }
                        }
                    }
                    for (x, y) in x[pos].iter_mut().zip(mul(m(1), &o)) { *x += y; }
                    let gu = mul(m(2), &rms(&x[pos], &vecs[n2..n2 + d], eps));
                    let hid: Vec<f64> = (0..a.ff).map(|i| gu[i] / (1.0 + (-gu[i]).exp()) * gu[a.ff + i]).collect();
                    for (x, y) in x[pos].iter_mut().zip(mul(m(3), &hid)) { *x += y; }
                }
            }
            for (pos, x) in x.iter().enumerate() {
                let h = rms(x, &vecs[a.final_norm()..], eps);
                let lg = mul(&mats[a.head_off()..a.head_off() + a.vocab * d], &h);
                let top = lg.iter().cloned().fold(f64::MIN, f64::max);
                out.push(top + lg.iter().map(|v| (v - top).exp()).sum::<f64>().ln() - lg[ids[pos + 1] as usize]);
            }
        }
        out
    }
}
