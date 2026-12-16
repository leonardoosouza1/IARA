//! Byte-level data pipeline for BRASA.
//!
//! No tokenizer — raw bytes ARE the tokens. The pipeline memory-maps a
//! file and serves sliding windows of bytes as (input, target) pairs
//! where `target[i] = input[i + 1]`.

use std::io;
use std::path::Path;

// ── ByteBatch ────────────────────────────────────────────────────────────

/// A batch of byte sequences for training.
///
/// Layout: `input` and `target` are flat `[batch_size * seq_len]` vectors.
/// Row `r` occupies indices `r * seq_len .. (r + 1) * seq_len`.
#[derive(Debug, Clone)]
pub struct ByteBatch {
    /// Input bytes, shape `[batch_size, seq_len]` flattened.
    pub input: Vec<u8>,
    /// Target bytes (shifted by 1), same shape.
    pub target: Vec<u8>,
    /// Sequence length per sample.
    pub seq_len: usize,
    /// Number of samples in this batch.
    pub batch_size: usize,
}

// ── ByteDataset ──────────────────────────────────────────────────────────

/// A memory-mapped byte file for BRASA training.
///
/// The file is treated as a flat stream of bytes. Each sample is a
/// contiguous window of `seq_len + 1` bytes; the first `seq_len` bytes
/// are inputs and the last `seq_len` are targets (offset by 1).
pub struct ByteDataset {
    ptr: *const u8,
    len: usize,
    /// Set when the bytes were built in memory instead of mapped.
    owned: Option<Vec<u8>>,
}

unsafe impl Send for ByteDataset {}
unsafe impl Sync for ByteDataset {}

impl ByteDataset {
    /// Open and memory-map a file for reading.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = std::fs::File::open(path.as_ref())?;
        let meta = file.metadata()?;
        let len = meta.len() as usize;
        if len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "cannot mmap an empty file",
            ));
        }

        use std::os::unix::io::AsRawFd;
        let fd = file.as_raw_fd();

        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                fd,
                0,
            )
        };

        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }

        unsafe {
            libc::madvise(ptr as *mut libc::c_void, len, libc::MADV_SEQUENTIAL);
        }

        Ok(Self { ptr: ptr as *const u8, len, owned: None })
    }

    /// A dataset over bytes built in memory.
    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        Self { ptr: bytes.as_ptr(), len: bytes.len(), owned: Some(bytes) }
    }

    /// Total number of bytes in the dataset.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the dataset is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The whole file as a byte slice.
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` maps `len` readable bytes for the lifetime of `self`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Read one byte at the given index.
    #[inline]
    fn byte_at(&self, idx: usize) -> u8 {
        debug_assert!(idx < self.len);
        unsafe { *self.ptr.add(idx) }
    }

    /// Total number of non-overlapping samples for the given `seq_len`.
    pub fn num_samples(&self, seq_len: usize) -> usize {
        let window = seq_len + 1;
        if window > self.len {
            return 0;
        }
        self.len / window
    }

    /// How many full batches fit for the given `batch_size` and `seq_len`.
    pub fn num_batches(&self, batch_size: usize, seq_len: usize) -> usize {
        let n = self.num_samples(seq_len);
        if batch_size == 0 {
            return 0;
        }
        (n + batch_size - 1) / batch_size
    }

    /// Fetch a batch by index.
    ///
    /// Each sample is a contiguous window of `seq_len + 1` bytes; the
    /// first `seq_len` are inputs, the last `seq_len` are targets.
    pub fn get_batch(&self, batch_idx: usize, batch_size: usize, seq_len: usize) -> ByteBatch {
        let window = seq_len + 1;
        let total_samples = self.num_samples(seq_len);
        let mut input = Vec::with_capacity(batch_size * seq_len);
        let mut target = Vec::with_capacity(batch_size * seq_len);
        let mut actual = 0;

        for i in 0..batch_size {
            let sample_idx = batch_idx * batch_size + i;
            if sample_idx >= total_samples {
                break;
            }
            let offset = sample_idx * window;
            let src = unsafe {
                std::slice::from_raw_parts(self.ptr.add(offset), window)
            };
            input.extend_from_slice(&src[..seq_len]);
            target.extend_from_slice(&src[1..]);
            actual += 1;
        }

        ByteBatch { input, target, seq_len, batch_size: actual }
    }

    /// Fill a pre-allocated batch in-place (zero allocation in hot loop).
    ///
    /// `batch.input` and `batch.target` must be large enough for `batch_size * seq_len`.
    /// Returns the actual number of samples filled.
    pub fn fill_batch(&self, batch_idx: usize, batch_size: usize, seq_len: usize, batch: &mut ByteBatch) -> usize {
        let window = seq_len + 1;
        let total_samples = self.num_samples(seq_len);
        let cap = batch_size * seq_len;

        if batch.input.len() < cap {
            batch.input.resize(cap, 0);
        }
        if batch.target.len() < cap {
            batch.target.resize(cap, 0);
        }

        let mut actual = 0;
        for i in 0..batch_size {
            let sample_idx = batch_idx * batch_size + i;
            if sample_idx >= total_samples {
                break;
            }
            let offset = sample_idx * window;
            let dst_offset = i * seq_len;
            let src = unsafe {
                std::slice::from_raw_parts(self.ptr.add(offset), window)
            };
            batch.input[dst_offset..dst_offset + seq_len].copy_from_slice(&src[..seq_len]);
            batch.target[dst_offset..dst_offset + seq_len].copy_from_slice(&src[1..]);
            actual += 1;
        }

        batch.seq_len = seq_len;
        batch.batch_size = actual;
        actual
    }
}

impl Drop for ByteDataset {
    fn drop(&mut self) {
        if self.owned.is_none() && !self.ptr.is_null() && self.len > 0 {
            unsafe {
                libc::munmap(self.ptr as *mut libc::c_void, self.len);
            }
        }
    }
}

// ── ByteLoader ───────────────────────────────────────────────────────────

/// Iterator over byte batches from a [`ByteDataset`].
pub struct ByteLoader<'a> {
    dataset: &'a ByteDataset,
    batch_size: usize,
    seq_len: usize,
    current_batch: usize,
    num_batches: usize,
    epoch: usize,
    /// Pre-allocated batch buffer — reused every step (zero alloc in hot loop).
    reusable_batch: ByteBatch,
}

impl<'a> ByteLoader<'a> {
    /// Create a new loader over the dataset.
    pub fn new(dataset: &'a ByteDataset, batch_size: usize, seq_len: usize) -> Self {
        let num_batches = dataset.num_batches(batch_size, seq_len);
        let cap = batch_size * seq_len;
        Self {
            dataset,
            batch_size,
            seq_len,
            current_batch: 0,
            num_batches,
            epoch: 0,
            reusable_batch: ByteBatch {
                input: vec![0u8; cap],
                target: vec![0u8; cap],
                seq_len,
                batch_size,
            },
        }
    }

    /// Current epoch (increments when the dataset is exhausted).
    pub fn epoch(&self) -> usize {
        self.epoch
    }

    /// Total batches per epoch.
    pub fn batches_per_epoch(&self) -> usize {
        self.num_batches
    }

    /// Reset to the beginning of the dataset (starts a new epoch).
    pub fn reset(&mut self) {
        self.current_batch = 0;
        self.epoch += 1;
    }

    /// Fetch the next batch into the pre-allocated buffer (zero allocation).
    ///
    /// Returns a reference to the internal batch, or None if epoch is done.
    pub fn next_batch(&mut self) -> Option<&ByteBatch> {
        if self.current_batch >= self.num_batches {
            return None;
        }
        let actual = self.dataset.fill_batch(
            self.current_batch, self.batch_size, self.seq_len, &mut self.reusable_batch,
        );
        self.current_batch += 1;
        if actual == 0 {
            return None;
        }
        Some(&self.reusable_batch)
    }
}

impl<'a> Iterator for ByteLoader<'a> {
    type Item = ByteBatch;

    fn next(&mut self) -> Option<ByteBatch> {
        if self.current_batch >= self.num_batches {
            return None;
        }
        let batch = self.dataset.get_batch(self.current_batch, self.batch_size, self.seq_len);
        self.current_batch += 1;
        if batch.batch_size == 0 {
            return None;
        }
        Some(batch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn make_byte_file(dir: &Path, name: &str, data: &[u8]) -> std::path::PathBuf {
        let path = dir.join(name);
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(data).unwrap();
        path
    }

    #[test]
    fn dataset_basic() {
        let dir = std::env::temp_dir().join("iara_brasa_data_basic");
        std::fs::create_dir_all(&dir).unwrap();

        let data: Vec<u8> = (0..20).collect();
        let path = make_byte_file(&dir, "test.bin", &data);

        let ds = ByteDataset::open(&path).unwrap();
        assert_eq!(ds.len(), 20);

        // seq_len=4 -> window=5 -> 20/5 = 4 samples
        assert_eq!(ds.num_samples(4), 4);
        assert_eq!(ds.num_batches(2, 4), 2);

        let batch = ds.get_batch(0, 2, 4);
        assert_eq!(batch.batch_size, 2);
        assert_eq!(batch.seq_len, 4);
        // Sample 0: bytes 0..4 input, 1..5 target
        assert_eq!(&batch.input[0..4], &[0, 1, 2, 3]);
        assert_eq!(&batch.target[0..4], &[1, 2, 3, 4]);
        // Sample 1: bytes 5..9 input, 6..10 target
        assert_eq!(&batch.input[4..8], &[5, 6, 7, 8]);
        assert_eq!(&batch.target[4..8], &[6, 7, 8, 9]);

        std::fs::remove_file(&path).unwrap();
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn dataset_single_byte_seq() {
        let dir = std::env::temp_dir().join("iara_brasa_data_single");
        std::fs::create_dir_all(&dir).unwrap();

        let data = b"Hello, world!";
        let path = make_byte_file(&dir, "hello.bin", data);

        let ds = ByteDataset::open(&path).unwrap();
        assert_eq!(ds.len(), 13);

        // seq_len=1 -> window=2 -> 13/2 = 6 samples
        assert_eq!(ds.num_samples(1), 6);

        let batch = ds.get_batch(0, 3, 1);
        assert_eq!(batch.batch_size, 3);
        assert_eq!(batch.input[0], b'H');
        assert_eq!(batch.target[0], b'e');
        assert_eq!(batch.input[1], b'l');
        assert_eq!(batch.target[1], b'l');

        std::fs::remove_file(&path).unwrap();
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn loader_iterates_all() {
        let dir = std::env::temp_dir().join("iara_brasa_data_loader");
        std::fs::create_dir_all(&dir).unwrap();

        let data: Vec<u8> = (0..100).collect();
        let path = make_byte_file(&dir, "stream.bin", &data);

        let ds = ByteDataset::open(&path).unwrap();
        let mut loader = ByteLoader::new(&ds, 4, 9); // window=10, 10 samples, ~3 batches

        assert_eq!(loader.batches_per_epoch(), 3);
        assert_eq!(loader.epoch(), 0);

        let mut total_samples = 0;
        while let Some(batch) = loader.next() {
            total_samples += batch.batch_size;
        }
        assert_eq!(total_samples, 10);

        // After exhausting, next returns None
        assert!(loader.next().is_none());

        // Reset for next epoch
        loader.reset();
        assert_eq!(loader.epoch(), 1);
        assert!(loader.next().is_some());

        std::fs::remove_file(&path).unwrap();
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn dataset_too_short() {
        let dir = std::env::temp_dir().join("iara_brasa_data_short");
        std::fs::create_dir_all(&dir).unwrap();

        let data = b"AB"; // 2 bytes
        let path = make_byte_file(&dir, "short.bin", data);

        let ds = ByteDataset::open(&path).unwrap();
        // seq_len=4 -> window=5 > 2 bytes: 0 samples
        assert_eq!(ds.num_samples(4), 0);
        assert_eq!(ds.num_batches(1, 4), 0);

        // seq_len=1 -> window=2 -> 1 sample
        assert_eq!(ds.num_samples(1), 1);
        let batch = ds.get_batch(0, 1, 1);
        assert_eq!(batch.batch_size, 1);
        assert_eq!(batch.input[0], b'A');
        assert_eq!(batch.target[0], b'B');

        std::fs::remove_file(&path).unwrap();
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn utf8_text_as_bytes() {
        let dir = std::env::temp_dir().join("iara_brasa_data_utf8");
        std::fs::create_dir_all(&dir).unwrap();

        let text = "café";
        let path = make_byte_file(&dir, "utf8.bin", text.as_bytes());

        let ds = ByteDataset::open(&path).unwrap();
        // "café" = [99, 97, 102, 195, 169] = 5 bytes
        assert_eq!(ds.len(), 5);

        let batch = ds.get_batch(0, 1, 4);
        assert_eq!(batch.batch_size, 1);
        assert_eq!(batch.input[0], b'c');
        assert_eq!(batch.input[1], b'a');
        assert_eq!(batch.input[2], b'f');
        assert_eq!(batch.input[3], 195); // first byte of é (UTF-8: 0xC3 0xA9)
        assert_eq!(batch.target[3], 169); // second byte of é

        std::fs::remove_file(&path).unwrap();
        let _ = std::fs::remove_dir(&dir);
    }
}
