//! Predicted surprise for the adaptive block boundaries: how open the next byte
//! is, given the last bytes read.
//!
//! The table is counted once from TRAINING text and never changes: the entropy
//! of the next byte after every context of 4 bytes (3 or 2 where the longer one
//! is rare). A block closes after byte `t` when that entropy RISES by more than
//! a threshold from `t - 1` to `t`: what comes next is less certain than what
//! came last, so a unit ended. Both values depend on bytes `<= t` only.
//!
//! The threshold is set so that windows get as many blocks as the fixed rule
//! gives them, and the random control closes with one probability everywhere that
//! gives the same number again: the three rules differ in WHERE they cut.

use std::path::Path;

use crate::side::{count_blocks, Cut};

const MAGIC: u64 = u64::from_le_bytes(*b"BRASASU1");
/// Entropies are stored in units of 1 / 4096 bit.
const UNIT: f64 = 4096.0;
/// A context counts from this many occurrences on.
const MIN_COUNT: usize = 16;
/// Value bits of a slot; the key sits above.
const VALUE: u64 = 0xFFFF;

/// Entropy of the next byte per context, and the two calibrated thresholds.
#[derive(Debug)]
pub struct SurpriseTable {
    /// Open addressing, `key << 16 | entropy`, 0 = empty.
    slots: Vec<u64>,
    /// Entropy without a known context.
    open: u16,
    /// Rise that closes a block (units of 1 / 4096 bit).
    pub rise: i32,
    /// Chance of a close per byte for the random rule, in units of 2^-32.
    pub chance: u32,
    /// Blocks per 4096 bytes of the calibration text: fixed, adaptive, random.
    pub rates: [f32; 3],
}

/// `n` bytes of context (the last one lowest), tagged with `n`.
fn key(n: usize, bytes: u32) -> u64 { (n as u64) << 32 | (bytes as u64 & ((1u64 << (8 * n)) - 1)) }

fn mix(x: u64) -> u64 {
    let x = (x ^ x >> 31).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    (x ^ x >> 32).wrapping_mul(0xD6E8_FEB8_6659_FD93)
}

impl SurpriseTable {
    /// Count `text` and calibrate on windows of `t` bytes of it.
    pub fn build(text: &[u8], t: usize) -> Self {
        assert!(text.len() > 4 * t, "too little text for a surprise table");
        let mut found: Vec<(u64, u16)> = Vec::new();
        for n in 2..=4usize {
            let mut grams: Vec<u64> = text.windows(n + 1).map(|w| w.iter().fold(0u64, |k, &b| k << 8 | b as u64)).collect();
            grams.sort_unstable();
            for ctx in grams.chunk_by(|a, b| a >> 8 == b >> 8) {
                if ctx.len() < MIN_COUNT { continue; }
                let total = ctx.len() as f64;
                let (mut h, mut kinds) = (0.0, 0);
                for same in ctx.chunk_by(|a, b| a == b) {
                    let p = same.len() as f64 / total;
                    h -= p * p.log2();
                    kinds += 1;
                }
                // Miller-Madow: the plain estimate is too low for rare contexts.
                h += (kinds - 1) as f64 / (2.0 * total * std::f64::consts::LN_2);
                found.push((key(n, (ctx[0] >> 8) as u32), (h.min(8.0) * UNIT) as u16));
            }
        }
        let mut s = Self { slots: vec![0; (found.len() * 2).next_power_of_two().max(1024)], open: (4.0 * UNIT) as u16, rise: 0, chance: 0, rates: [0.0; 3] };
        for (k, h) in found {
            let mut i = s.start(k);
            while s.slots[i] != 0 { i = (i + 1) & (s.slots.len() - 1); }
            s.slots[i] = k << 16 | h as u64;
        }
        s.calibrate(text, t);
        s
    }

    fn start(&self, k: u64) -> usize { (mix(k) >> 20) as usize & (self.slots.len() - 1) }

    fn get(&self, k: u64) -> Option<u16> {
        let mut i = self.start(k);
        while self.slots[i] != 0 {
            if self.slots[i] >> 16 == k { return Some((self.slots[i] & VALUE) as u16); }
            i = (i + 1) & (self.slots.len() - 1);
        }
        None
    }

    /// Entropy of the byte after `x[t]`, in units of 1 / 4096 bit; reads `x[..=t]` only.
    pub fn after(&self, x: &[u8], t: usize) -> u16 {
        let ctx = x[(t + 1).saturating_sub(4)..=t].iter().fold(0u32, |k, &b| k << 8 | b as u32);
        (2..=(t + 1).min(4)).rev().find_map(|n| self.get(key(n, ctx))).unwrap_or(self.open)
    }

    /// Whether the random rule closes after byte `t`: a hash of the last bytes
    /// read and the position, nothing later.
    pub fn chance_closes(&self, x: &[u8], t: usize) -> bool {
        let h = x[(t + 1).saturating_sub(8)..=t].iter().fold(t as u64 + 1, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3));
        ((mix(h) >> 32) as u32) < self.chance
    }

    fn calibrate(&mut self, text: &[u8], t: usize) {
        let n = (text.len() / t).min(256);
        let windows: Vec<&[u8]> = (0..n).map(|k| &text[k * (text.len() / n)..][..t]).collect();
        let total = |s: &Self, cut: Cut| windows.iter().map(|x| count_blocks(x, cut, Some(s))).sum::<usize>();
        let want = total(self, Cut::Fixed);
        // More blocks with a lower threshold and with a higher chance.
        let (mut lo, mut hi) = (-(8.0 * UNIT) as i32, (8.0 * UNIT) as i32);
        while lo < hi {
            self.rise = lo + (hi - lo) / 2;
            if total(self, Cut::Adaptive) > want { lo = self.rise + 1 } else { hi = self.rise }
        }
        self.rise = lo;
        let (mut lo, mut hi) = (0u32, u32::MAX);
        while hi - lo > 1 << 12 {
            self.chance = lo + (hi - lo) / 2;
            if total(self, Cut::Random) > want { hi = self.chance } else { lo = self.chance }
        }
        let per = |x: usize| x as f32 * 4096.0 / (n * t) as f32;
        self.rates = [per(want), per(total(self, Cut::Adaptive)), per(total(self, Cut::Random))];
    }

    /// Share of the positions of `text` whose rise exceeds `k` standard deviations.
    pub fn share_above(&self, text: &[u8], k: f64) -> f64 {
        let r: Vec<f64> = (1..text.len()).map(|t| self.after(text, t) as f64 - self.after(text, t - 1) as f64).collect();
        let mean = r.iter().sum::<f64>() / r.len() as f64;
        let sd = (r.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / r.len() as f64).sqrt();
        r.iter().filter(|x| **x > mean + k * sd).count() as f64 / r.len() as f64
    }

    /// Contexts known.
    pub fn contexts(&self) -> usize { self.slots.iter().filter(|s| **s != 0).count() }

    /// Write to `path` (aside, then renamed).
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let head = [MAGIC, self.slots.len() as u64, self.open as u64, self.rise as u32 as u64, self.chance as u64,
            self.rates[0].to_bits() as u64, self.rates[1].to_bits() as u64, self.rates[2].to_bits() as u64, 0];
        let sum = self.slots.iter().fold(0u64, |h, s| mix(h ^ s));
        let mut out: Vec<u8> = Vec::with_capacity((head.len() + self.slots.len()) * 8);
        for (k, v) in head.iter().enumerate() { out.extend((if k == 8 { sum } else { *v }).to_le_bytes()); }
        for v in &self.slots { out.extend(v.to_le_bytes()); }
        let tmp = path.with_extension(format!("tmp{}", std::process::id()));
        std::fs::write(&tmp, out).and_then(|()| std::fs::rename(&tmp, path)).map_err(|e| format!("cannot write {}: {e}", path.display()))
    }

    /// Read a table written by [`save`](Self::save).
    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read(path).map_err(|e| format!("cannot read surprise table {}: {e}", path.display()))?;
        let v: Vec<u64> = raw.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
        let bad = || format!("{} is not a surprise table", path.display());
        if v.len() < 10 || v[0] != MAGIC || v[1] as usize != v.len() - 9 || !(v.len() - 9).is_power_of_two() { return Err(bad()); }
        if v[9..].iter().fold(0u64, |h, s| mix(h ^ s)) != v[8] { return Err(format!("{} is damaged", path.display())); }
        // Contract: at least one empty slot, so that every probe sequence ends.
        if !v[9..].contains(&0) { return Err(format!("{} has no empty slot", path.display())); }
        let f = |k: usize| f32::from_bits(v[k] as u32);
        Ok(Self { open: v[2] as u16, rise: v[3] as u32 as i32, chance: v[4] as u32, rates: [f(5), f(6), f(7)], slots: v[9..].to_vec() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entropies_thresholds_and_file() {
        // After "ab" comes c or d, evenly; after "bc" always x.
        let mut text = Vec::new();
        let mut r = 7u64;
        for _ in 0..40_000 {
            r = mix(r + 1);
            text.extend_from_slice(if r & 1 == 0 { b"abcx " } else { b"abdy " });
        }
        let s = SurpriseTable::build(&text, 1024);
        let bits = |x: &[u8]| s.after(x, x.len() - 1) as f64 / UNIT;
        assert!((bits(b" ab") - 1.0).abs() < 0.01 && bits(b"abc") < 0.01);
        assert!((s.rates[0] - s.rates[2]).abs() < 0.02 * s.rates[0], "{:?}", s.rates);
        let p = crate::test_scratch().join(format!("brasa-surprise-{}", std::process::id()));
        s.save(&p).unwrap();
        let l = SurpriseTable::load(&p).unwrap();
        assert!((l.slots == s.slots) && (l.rise, l.chance, l.open, l.rates) == (s.rise, s.chance, s.open, s.rates));
        let mut raw = std::fs::read(&p).unwrap();
        raw[2000] ^= 1;
        std::fs::write(&p, raw).unwrap();
        assert!(SurpriseTable::load(&p).unwrap_err().contains("damaged"));
        std::fs::write(&p, b"x").unwrap();
        assert!(SurpriseTable::load(&p).is_err());
    }

    /// Contract: a lookup ends. A table with no empty slot would make `get`
    /// probe forever, so `load` must refuse it even with a valid checksum.
    #[test]
    fn full_table_is_refused() {
        let text: Vec<u8> = b"abcx abdy ".iter().copied().cycle().take(20_000).collect();
        let mut s = SurpriseTable::build(&text, 1024);
        for (i, x) in s.slots.iter_mut().enumerate() { *x = (key(4, i as u32 + 7)) << 16 | 5; }
        let p = crate::test_scratch().join(format!("brasa-surprise-full-{}", std::process::id()));
        s.save(&p).unwrap();
        let r = SurpriseTable::load(&p);
        std::fs::remove_file(&p).ok();
        assert!(r.is_err(), "a table with no empty slot was accepted");
    }
}
