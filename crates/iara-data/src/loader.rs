//! DataLoader: iterator over batches from a Dataset.
//!
//! Wraps any `Dataset`, yields `Batch` values in order or shuffled.
//! Shuffle uses Fisher-Yates on sample indices, seeded deterministically.

use crate::dataset::{Batch, Dataset};

/// A simple xorshift64 PRNG (same family used in iara-lab's `steer::text::Rng`).
///
/// Deterministic, fast, no external crate needed.
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0xDEAD_BEEF_CAFE_1234 } else { seed },
        }
    }

    /// Next u64 value.
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    /// Random index in `0..n`.
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

/// Configuration for a `DataLoader`.
pub struct DataLoaderConfig {
    pub batch_size: usize,
    pub seq_len: usize,
    pub shuffle: bool,
    pub seed: u64,
}

/// Iterator over batches drawn from a dataset.
///
/// When `shuffle` is true, sample (chunk) indices are permuted once at
/// construction via Fisher-Yates with the given `seed`. Each epoch gets
/// the same permutation for reproducibility — call `reshuffle` or
/// construct a new loader with a different seed for the next epoch.
pub struct DataLoader<'a, D: Dataset> {
    dataset: &'a D,
    batch_size: usize,
    seq_len: usize,
    /// Permuted batch indices (identity if not shuffled).
    order: Vec<usize>,
    /// Current position in `order`.
    cursor: usize,
}

impl<'a, D: Dataset> DataLoader<'a, D> {
    /// Create a new loader.
    pub fn new(dataset: &'a D, config: DataLoaderConfig) -> Self {
        let n_batches = dataset.num_batches(config.batch_size, config.seq_len);
        let mut order: Vec<usize> = (0..n_batches).collect();

        if config.shuffle {
            fisher_yates(&mut order, config.seed);
        }

        Self {
            dataset,
            batch_size: config.batch_size,
            seq_len: config.seq_len,
            order,
            cursor: 0,
        }
    }

    /// Total number of batches this loader will yield in one pass.
    pub fn num_batches(&self) -> usize {
        self.order.len()
    }

    /// Reset the cursor to the beginning for another epoch.
    pub fn reset(&mut self) {
        self.cursor = 0;
    }

    /// Reshuffle with a new seed and reset the cursor.
    pub fn reshuffle(&mut self, seed: u64) {
        let n = self.order.len();
        self.order = (0..n).collect();
        fisher_yates(&mut self.order, seed);
        self.cursor = 0;
    }
}

impl<D: Dataset> Iterator for DataLoader<'_, D> {
    type Item = Batch;

    fn next(&mut self) -> Option<Batch> {
        if self.cursor >= self.order.len() {
            return None;
        }
        let batch_idx = self.order[self.cursor];
        self.cursor += 1;
        let batch = self.dataset.get_batch(batch_idx, self.batch_size, self.seq_len);
        if batch.batch_size == 0 {
            None
        } else {
            Some(batch)
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.order.len() - self.cursor;
        (remaining, Some(remaining))
    }
}

impl<D: Dataset> ExactSizeIterator for DataLoader<'_, D> {}

/// Fisher-Yates shuffle with a deterministic xorshift seed.
fn fisher_yates(v: &mut [usize], seed: u64) {
    let mut rng = Rng::new(seed);
    for i in (1..v.len()).rev() {
        let j = rng.below(i + 1);
        v.swap(i, j);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{Batch, Dataset};

    /// A trivial in-memory dataset for testing the loader.
    struct FakeDataset {
        num_tokens: usize,
    }

    impl Dataset for FakeDataset {
        fn len(&self) -> usize {
            self.num_tokens
        }

        fn get_batch(&self, batch_idx: usize, batch_size: usize, seq_len: usize) -> Batch {
            let window = seq_len + 1;
            let total_samples = self.num_tokens / window;
            let mut input_ids = Vec::new();
            let mut target_ids = Vec::new();
            let mut actual = 0;
            for i in 0..batch_size {
                let s = batch_idx * batch_size + i;
                if s >= total_samples {
                    break;
                }
                let off = s * window;
                for j in 0..seq_len {
                    input_ids.push((off + j) as u32);
                    target_ids.push((off + j + 1) as u32);
                }
                actual += 1;
            }
            Batch {
                input_ids,
                target_ids,
                seq_len,
                batch_size: actual,
            }
        }

        fn num_batches(&self, batch_size: usize, seq_len: usize) -> usize {
            let window = seq_len + 1;
            let total_samples = self.num_tokens / window;
            (total_samples + batch_size - 1) / batch_size
        }
    }

    #[test]
    fn loader_sequential() {
        let ds = FakeDataset { num_tokens: 100 };
        // seq_len=4 -> window=5 -> 20 samples -> 10 batches of 2
        let loader = DataLoader::new(
            &ds,
            DataLoaderConfig {
                batch_size: 2,
                seq_len: 4,
                shuffle: false,
                seed: 0,
            },
        );
        assert_eq!(loader.num_batches(), 10);

        let batches: Vec<Batch> = loader.collect();
        assert_eq!(batches.len(), 10);

        // First batch should start at token 0.
        assert_eq!(batches[0].input_ids[0], 0);
        // Second batch starts at sample 2 -> offset 10.
        assert_eq!(batches[1].input_ids[0], 10);
    }

    #[test]
    fn loader_shuffled_deterministic() {
        let ds = FakeDataset { num_tokens: 100 };

        let loader1 = DataLoader::new(
            &ds,
            DataLoaderConfig {
                batch_size: 2,
                seq_len: 4,
                shuffle: true,
                seed: 42,
            },
        );
        let batches1: Vec<Batch> = loader1.collect();

        let loader2 = DataLoader::new(
            &ds,
            DataLoaderConfig {
                batch_size: 2,
                seq_len: 4,
                shuffle: true,
                seed: 42,
            },
        );
        let batches2: Vec<Batch> = loader2.collect();

        // Same seed -> same order.
        for (b1, b2) in batches1.iter().zip(batches2.iter()) {
            assert_eq!(b1.input_ids, b2.input_ids);
        }
    }

    #[test]
    fn loader_shuffled_differs_from_sequential() {
        let ds = FakeDataset { num_tokens: 500 };

        let seq_loader = DataLoader::new(
            &ds,
            DataLoaderConfig {
                batch_size: 2,
                seq_len: 4,
                shuffle: false,
                seed: 0,
            },
        );
        let seq_starts: Vec<u32> = seq_loader.map(|b| b.input_ids[0]).collect();

        let shuf_loader = DataLoader::new(
            &ds,
            DataLoaderConfig {
                batch_size: 2,
                seq_len: 4,
                shuffle: true,
                seed: 123,
            },
        );
        let shuf_starts: Vec<u32> = shuf_loader.map(|b| b.input_ids[0]).collect();

        // With 100 samples the shuffle should change the order.
        assert_ne!(seq_starts, shuf_starts);
        // But same number of batches.
        assert_eq!(seq_starts.len(), shuf_starts.len());
    }

    #[test]
    fn loader_exact_size() {
        let ds = FakeDataset { num_tokens: 50 };
        let loader = DataLoader::new(
            &ds,
            DataLoaderConfig {
                batch_size: 3,
                seq_len: 4,
                shuffle: false,
                seed: 0,
            },
        );
        // 50 / 5 = 10 samples, ceil(10/3) = 4 batches
        assert_eq!(loader.len(), 4);
    }

    #[test]
    fn loader_reset() {
        let ds = FakeDataset { num_tokens: 50 };
        let mut loader = DataLoader::new(
            &ds,
            DataLoaderConfig {
                batch_size: 2,
                seq_len: 4,
                shuffle: false,
                seed: 0,
            },
        );

        let first_pass: Vec<Batch> = loader.by_ref().collect();
        assert!(loader.next().is_none());

        loader.reset();
        let second_pass: Vec<Batch> = loader.collect();
        assert_eq!(first_pass.len(), second_pass.len());
        for (a, b) in first_pass.iter().zip(second_pass.iter()) {
            assert_eq!(a.input_ids, b.input_ids);
        }
    }
}
