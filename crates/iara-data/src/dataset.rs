//! Dataset trait and token-file dataset backed by mmap.
//!
//! A `TokenDataset` memory-maps a flat binary file of token IDs (u16 or u32,
//! little-endian) and serves (input, target) pairs where `target[i] = input[i+1]`
//! — the standard next-token-prediction setup.

use crate::mmap::MmapFile;
use std::io;
use std::path::Path;

// ── Batch ──────────────────────────────────────────────────────────────────

/// A CPU-side batch of token sequences ready for training.
///
/// Layout: both `input_ids` and `target_ids` are flat `[batch_size * seq_len]`
/// vectors in row-major order. Row `r` starts at `r * seq_len`.
#[derive(Debug, Clone)]
pub struct Batch {
    /// Input token IDs, shape `[batch_size, seq_len]` flattened.
    pub input_ids: Vec<u32>,
    /// Target token IDs (shifted by 1), same shape.
    pub target_ids: Vec<u32>,
    /// Sequence length per sample.
    pub seq_len: usize,
    /// Number of samples in this batch.
    pub batch_size: usize,
}

impl Batch {
    /// Upload this batch to a GPU `DeviceBuffer`.
    ///
    /// This will allocate device memory and perform a synchronous H2D copy
    /// for both input and target tensors.
    pub fn to_device(&self) -> (/* DeviceBuffer<u32>, DeviceBuffer<u32> */) {
        todo!("H2D batch upload — depends on iara_hip::DeviceBuffer being linked to a live GPU")
    }
}

// ── Dataset trait ──────────────────────────────────────────────────────────

/// A dataset that serves indexed batches of (input, target) token pairs.
pub trait Dataset {
    /// Total number of tokens in the dataset.
    fn len(&self) -> usize;

    /// Whether the dataset is empty.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Fetch batch number `batch_idx` with the given `batch_size` and
    /// `seq_len`. Each sample is a contiguous window of `seq_len + 1`
    /// tokens; the first `seq_len` are inputs, the last `seq_len` are
    /// targets (offset by 1).
    fn get_batch(&self, batch_idx: usize, batch_size: usize, seq_len: usize) -> Batch;

    /// How many full batches fit in the dataset for the given parameters.
    fn num_batches(&self, batch_size: usize, seq_len: usize) -> usize;
}

// ── TokenDataset ───────────────────────────────────────────────────────────

/// Token width of the binary file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenWidth {
    /// 2-byte (u16) tokens — common for BPE vocabularies up to 65535.
    U16,
    /// 4-byte (u32) tokens — needed for larger vocabularies or byte+special.
    U32,
}

/// A dataset backed by a memory-mapped binary token file.
///
/// The file is a flat sequence of little-endian token IDs (u16 or u32).
/// Each sample is a contiguous window of `seq_len + 1` tokens; windows
/// tile the file without overlap.
pub struct TokenDataset {
    mmap: MmapFile,
    width: TokenWidth,
    /// Number of tokens in the file.
    num_tokens: usize,
}

impl TokenDataset {
    /// Open a binary token file.
    ///
    /// `width` says whether each token is 2 or 4 bytes. The file size must
    /// be an exact multiple of the token width.
    pub fn open(path: impl AsRef<Path>, width: TokenWidth) -> io::Result<Self> {
        let mmap = MmapFile::open(path)?;
        let elem_size = match width {
            TokenWidth::U16 => 2,
            TokenWidth::U32 => 4,
        };
        if mmap.len() % elem_size != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "file size {} is not a multiple of token width {elem_size}",
                    mmap.len()
                ),
            ));
        }
        let num_tokens = mmap.len() / elem_size;
        Ok(Self {
            mmap,
            width,
            num_tokens,
        })
    }

    /// Open a u32 binary token file (convenience).
    pub fn open_u32(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::open(path, TokenWidth::U32)
    }

    /// Open a u16 binary token file (convenience).
    pub fn open_u16(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::open(path, TokenWidth::U16)
    }

    /// Read one token at the given index.
    #[inline]
    fn token_at(&self, idx: usize) -> u32 {
        match self.width {
            TokenWidth::U32 => self.mmap.as_u32_slice()[idx],
            TokenWidth::U16 => self.mmap.as_u16_slice()[idx] as u32,
        }
    }

    /// The token width of this dataset.
    pub fn token_width(&self) -> TokenWidth {
        self.width
    }
}

impl Dataset for TokenDataset {
    fn len(&self) -> usize {
        self.num_tokens
    }

    fn get_batch(&self, batch_idx: usize, batch_size: usize, seq_len: usize) -> Batch {
        let window = seq_len + 1; // each sample needs seq_len inputs + 1 target
        let samples_per_epoch = self.num_tokens / window;
        let mut input_ids = Vec::with_capacity(batch_size * seq_len);
        let mut target_ids = Vec::with_capacity(batch_size * seq_len);
        let mut actual_batch_size = 0;

        for i in 0..batch_size {
            let sample_idx = batch_idx * batch_size + i;
            if sample_idx >= samples_per_epoch {
                break;
            }
            let offset = sample_idx * window;
            for j in 0..seq_len {
                input_ids.push(self.token_at(offset + j));
                target_ids.push(self.token_at(offset + j + 1));
            }
            actual_batch_size += 1;
        }

        Batch {
            input_ids,
            target_ids,
            seq_len,
            batch_size: actual_batch_size,
        }
    }

    fn num_batches(&self, batch_size: usize, seq_len: usize) -> usize {
        let window = seq_len + 1;
        let total_samples = self.num_tokens / window;
        (total_samples + batch_size - 1) / batch_size
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn make_token_file(dir: &Path, name: &str, tokens: &[u32]) -> std::path::PathBuf {
        let path = dir.join(name);
        let bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(&bytes).unwrap();
        path
    }

    #[test]
    fn dataset_basic() {
        let dir = std::env::temp_dir().join("iara_data_dataset_basic");
        std::fs::create_dir_all(&dir).unwrap();

        // 20 tokens: 0,1,2,...,19
        let tokens: Vec<u32> = (0..20).collect();
        let path = make_token_file(&dir, "tok.bin", &tokens);

        let ds = TokenDataset::open_u32(&path).unwrap();
        assert_eq!(ds.len(), 20);

        // seq_len=4 -> window=5 -> 20/5 = 4 samples -> 2 batches of 2
        let batch = ds.get_batch(0, 2, 4);
        assert_eq!(batch.batch_size, 2);
        assert_eq!(batch.seq_len, 4);
        // Sample 0: tokens 0..4 input, 1..5 target
        assert_eq!(&batch.input_ids[0..4], &[0, 1, 2, 3]);
        assert_eq!(&batch.target_ids[0..4], &[1, 2, 3, 4]);
        // Sample 1: tokens 5..9 input, 6..10 target
        assert_eq!(&batch.input_ids[4..8], &[5, 6, 7, 8]);
        assert_eq!(&batch.target_ids[4..8], &[6, 7, 8, 9]);

        // Cleanup.
        std::fs::remove_file(&path).unwrap();
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn dataset_last_batch_partial() {
        let dir = std::env::temp_dir().join("iara_data_dataset_partial");
        std::fs::create_dir_all(&dir).unwrap();

        // 11 tokens, seq_len=4 -> window=5 -> 2 samples -> 1 full batch of 2
        // but requesting batch_idx=1 with batch_size=2 yields 0 samples
        let tokens: Vec<u32> = (0..11).collect();
        let path = make_token_file(&dir, "tok.bin", &tokens);

        let ds = TokenDataset::open_u32(&path).unwrap();
        assert_eq!(ds.num_batches(2, 4), 1);

        let batch = ds.get_batch(0, 2, 4);
        assert_eq!(batch.batch_size, 2);

        std::fs::remove_file(&path).unwrap();
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn dataset_u16() {
        let dir = std::env::temp_dir().join("iara_data_dataset_u16");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tok16.bin");

        let tokens: Vec<u16> = (0..20).collect();
        let bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&bytes).unwrap();
        }

        let ds = TokenDataset::open_u16(&path).unwrap();
        assert_eq!(ds.len(), 20);

        let batch = ds.get_batch(0, 1, 4);
        assert_eq!(&batch.input_ids[..4], &[0, 1, 2, 3]);
        assert_eq!(&batch.target_ids[..4], &[1, 2, 3, 4]);

        std::fs::remove_file(&path).unwrap();
        let _ = std::fs::remove_dir(&dir);
    }
}
