//! Contracts for the CPU side of IARA.
//!
//! The HIP kernels do the arithmetic; the Rust host code builds batches, checks
//! sizes, reads and writes weights and launches kernels. The bugs of that host
//! code were of one kind: a wrong size, a null buffer, swapped halves, two
//! parameters sharing a gradient slot. Each public host function that feeds a
//! kernel or touches a file therefore states its precondition and postcondition
//! (`docs/CONTRACTS.md`) and checks them with the macros of this crate:
//!
//! | Macro | Cost | Debug and tests | Release |
//! |---|---|---|---|
//! | [`contract!`] | O(1) | on | on, off with feature `cheap-off` |
//! | [`contract_full!`] | O(n) | on | off, on with feature `full` |
//! | [`ensure!`] | any | on | always on: returns an error, never panics |
//!
//! [`contract!`] and [`contract_full!`] are for the program's own mistakes
//! (a caller passing a wrong size): they panic with the condition and a
//! message. [`ensure!`] is for data from outside (files, JSON, command line):
//! it returns `Err`, so a hostile file cannot crash a reader.
//!
//! Feature `count` counts every evaluated contract ([`checks_run`]); it exists
//! to measure what the checks cost per training step.

#[cfg(feature = "count")]
static CHECKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether release builds check the O(1) contracts (no `cheap-off` feature).
pub const CHEAP_IN_RELEASE: bool = !cfg!(feature = "cheap-off");

/// Whether release builds check the O(n) contracts (feature `full`).
pub const FULL_IN_RELEASE: bool = cfg!(feature = "full");

/// Contracts evaluated since the start of the process (0 without feature `count`).
pub fn checks_run() -> u64 {
    #[cfg(feature = "count")]
    {
        CHECKS.load(std::sync::atomic::Ordering::Relaxed)
    }
    #[cfg(not(feature = "count"))]
    {
        0
    }
}

/// Count one evaluated contract (a no-op without feature `count`).
#[doc(hidden)]
#[inline(always)]
pub fn tick() {
    #[cfg(feature = "count")]
    CHECKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Report a broken contract. Out of line so the check itself stays one branch.
#[doc(hidden)]
#[cold]
#[inline(never)]
#[track_caller]
pub fn violated(condition: &str, message: std::fmt::Arguments<'_>) -> ! {
    panic!("contract violated: {condition}: {message}")
}

/// Check an O(1) contract: panics with the condition and the message when it
/// does not hold. On in debug builds and tests; on in release unless feature
/// `cheap-off` is set.
///
/// ```should_panic
/// let n = 3;
/// iara_contract::contract!(n % 2 == 0, "d_head {n} must be even");
/// ```
#[macro_export]
macro_rules! contract {
    ($cond:expr $(,)?) => {
        $crate::contract!($cond, "")
    };
    ($cond:expr, $($arg:tt)+) => {
        if cfg!(any(debug_assertions, test)) || $crate::CHEAP_IN_RELEASE {
            $crate::tick();
            if !($cond) {
                $crate::violated(stringify!($cond), format_args!($($arg)+));
            }
        }
    };
}

/// Check an O(n) contract (a scan over a buffer or a list). On in debug builds
/// and tests; off in release unless feature `full` is set.
#[macro_export]
macro_rules! contract_full {
    ($cond:expr $(,)?) => {
        $crate::contract_full!($cond, "")
    };
    ($cond:expr, $($arg:tt)+) => {
        if cfg!(any(debug_assertions, test)) || $crate::FULL_IN_RELEASE {
            $crate::tick();
            if !($cond) {
                $crate::violated(stringify!($cond), format_args!($($arg)+));
            }
        }
    };
}

/// Check a condition on outside data and return `Err(err.into())` from the
/// enclosing function when it does not hold. Always on, in every build.
///
/// ```
/// fn read(len: u64, file: u64) -> Result<u64, String> {
///     iara_contract::ensure!(len <= file, format!("length {len} past the end {file}"));
///     Ok(len)
/// }
/// assert!(read(9, 4).is_err());
/// ```
#[macro_export]
macro_rules! ensure {
    ($cond:expr, $err:expr $(,)?) => {{
        $crate::tick();
        if !($cond) {
            return Err(($err).into());
        }
    }};
}

/// Check that each device pointer is non-null when `n > 0` elements go
/// through it (O(1)). `contract_nonnull!(n; a, b, c)`.
#[macro_export]
macro_rules! contract_nonnull {
    ($n:expr; $($p:expr),+ $(,)?) => {{
        $( $crate::contract!(($n) == 0 || !($p).is_null(), "{} is null with {} elements", stringify!($p), $n); )+
    }};
}

/// A tiny deterministic generator (xorshift64*) for the property tests of
/// every crate: no external crate, the same cases on every machine.
#[derive(Clone, Debug)]
pub struct TestRng(u64);

impl TestRng {
    /// Generator from a seed (0 is replaced by a fixed odd constant).
    pub fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }

    /// Next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `0..n` (`n > 0`).
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    /// Uniform in `lo..=hi`.
    pub fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + self.below(hi - lo + 1)
    }

    /// True with probability `num / den`.
    pub fn chance(&mut self, num: u64, den: u64) -> bool {
        self.next_u64() % den < num
    }

    /// `n` random bytes.
    pub fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next_u64() as u8).collect()
    }

    /// A value that hostile files like to hold: 0, 1, small, powers of two
    /// near the limits, `u64::MAX` and its neighbours, or random bits.
    pub fn hostile_u64(&mut self) -> u64 {
        match self.below(10) {
            0 => 0,
            1 => 1,
            2 => self.below(64) as u64,
            3 => u64::MAX,
            4 => u64::MAX - self.below(16) as u64,
            5 => 1u64 << self.below(64),
            6 => (1u64 << 63) + self.below(16) as u64,
            7 => u32::MAX as u64 + self.below(3) as u64,
            8 => (i64::MAX as u64).wrapping_add(self.below(3) as u64),
            _ => self.next_u64(),
        }
    }

    /// Apply one random damage to a file image: truncate, flip a byte, write a
    /// hostile 8-byte or 4-byte word somewhere, append garbage, or swap two runs.
    pub fn damage(&mut self, bytes: &mut Vec<u8>) {
        if bytes.is_empty() {
            let n = self.below(16);
            bytes.extend(self.bytes(n));
            return;
        }
        let at = self.below(bytes.len());
        match self.below(6) {
            0 => bytes.truncate(at),
            1 => bytes[at] ^= 1 << self.below(8),
            2 => {
                let w = self.hostile_u64().to_le_bytes();
                let end = (at + 8).min(bytes.len());
                bytes[at..end].copy_from_slice(&w[..end - at]);
            }
            3 => {
                let w = (self.hostile_u64() as u32).to_le_bytes();
                let end = (at + 4).min(bytes.len());
                bytes[at..end].copy_from_slice(&w[..end - at]);
            }
            4 => {
                let n = self.below(64);
                bytes.extend(self.bytes(n));
            }
            _ => {
                let b = self.below(bytes.len());
                let n = self.below(8).min(bytes.len() - at.max(b));
                for k in 0..n {
                    bytes.swap(at + k, b + k);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contract_holds_and_breaks() {
        contract!(1 + 1 == 2, "arithmetic");
        contract_full!([1, 2, 3].iter().sum::<i32>() == 6);
        let r = std::panic::catch_unwind(|| contract!(1 > 2, "one is {}", 1));
        let msg = *r.unwrap_err().downcast::<String>().unwrap();
        assert!(msg.contains("1 > 2") && msg.contains("one is 1"), "{msg}");
    }

    #[test]
    fn nonnull() {
        let p: *const f32 = std::ptr::null();
        contract_nonnull!(0usize; p);
        assert!(std::panic::catch_unwind(|| contract_nonnull!(4usize; p)).is_err());
    }

    #[test]
    fn ensure_returns_error() {
        fn f(x: u32) -> Result<u32, String> {
            ensure!(x < 10, format!("{x} too large"));
            Ok(x)
        }
        assert_eq!(f(3), Ok(3));
        assert_eq!(f(30), Err("30 too large".to_string()));
    }

    #[test]
    fn rng_is_deterministic_and_covers() {
        let (mut a, mut b) = (TestRng::new(5), TestRng::new(5));
        let mut seen = [false; 10];
        for _ in 0..1000 {
            let x = a.below(10);
            assert_eq!(x, b.below(10));
            seen[x] = true;
        }
        assert!(seen.iter().all(|s| *s));
        let mut v = vec![0u8; 32];
        for _ in 0..1000 {
            a.damage(&mut v);
        }
    }

    /// Cost of one O(1) contract as the launch path evaluates it. Run with
    /// `cargo test --release -p iara-contract -- --ignored --nocapture cost`.
    #[test]
    #[ignore = "timing, run by hand in release"]
    fn cost_of_one_check() {
        let shape = std::hint::black_box([(80u32, 1u32, 1u32), (256, 1, 1)]);
        let n = 100_000_000u64;
        let t = std::time::Instant::now();
        let mut acc = 0u64;
        for i in 0..n {
            let (g, b) = (shape[0], std::hint::black_box(shape[1]));
            contract!(g.0 >= 1 && g.1 >= 1 && g.2 >= 1 && (1..=1024).contains(&(b.0 as u128 * b.1 as u128 * b.2 as u128)), "shape {i}");
            acc = acc.wrapping_add(std::hint::black_box(i));
        }
        let with = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        for i in 0..n { acc = acc.wrapping_add(std::hint::black_box(i)); }
        let without = t.elapsed().as_secs_f64();
        println!("CONTRACT-NS per check: {:.3} ns (loop with {:.3} s, without {:.3} s, {acc})", (with - without) / n as f64 * 1e9, with, without);
    }
}
