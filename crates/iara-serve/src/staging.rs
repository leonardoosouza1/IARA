//! Double-buffered host-to-device uploads for model loading.
//!
//! Two pinned host buffers take turns: while the copy of one runs on the default
//! stream, the host fills the other (repacking weights or reading a cache file).
//! Before a filled buffer is copied, one wait on the stream makes sure the previous
//! copy (from the other buffer) has finished; the buffer being filled was copied two
//! rounds ago and that copy was already waited for. Host memory stays bounded at
//! two buffers. If pinned memory cannot be had, the uploads fall back to one
//! pageable buffer and blocking copies (the behaviour before double buffering).

use iara_hip::PinnedBuffer;
use iara_hip::dispatch::{GpuContext, GpuPtr};

/// Staging buffers of one load.
pub(crate) struct Staging<'g> {
    gpu: &'g GpuContext,
    /// The two pinned buffers, or `None` when pinned allocation failed.
    pinned: Option<[PinnedBuffer<u32>; 2]>,
    /// Pageable buffer of the fallback path and of pieces larger than a pinned buffer.
    pageable: Vec<u32>,
    /// Index of the pinned buffer to fill next.
    next: usize,
    /// Words in each pinned buffer.
    words: usize,
    /// Where the time of the uploads went (for the load phases).
    pub(crate) stats: StagingStats,
}

/// Time spent by [`Staging`]: filling buffers on the host versus waiting for copies.
#[derive(Clone, Copy, Debug, Default)]
pub struct StagingStats {
    /// Seconds in the fill callbacks (reading the mapped file, repacking, cache reads).
    pub fill_s: f64,
    /// Seconds the host waited for copies to the device (the part of the upload that
    /// the fills did not hide), blocking copies included.
    pub wait_s: f64,
    /// Pieces uploaded.
    pub pieces: usize,
    /// Bytes uploaded.
    pub bytes: usize,
}

impl<'g> Staging<'g> {
    /// Staging of `words` 32-bit words per buffer on `gpu`.
    pub(crate) fn new(gpu: &'g GpuContext, words: usize) -> Self {
        let pair = PinnedBuffer::<u32>::alloc(words).and_then(|a| Ok([a, PinnedBuffer::<u32>::alloc(words)?]));
        let pinned = match pair {
            Ok(p) => Some(p),
            Err(e) => {
                eprintln!("[iara-serve] pinned staging memory unavailable ({e}); uploading with blocking copies");
                None
            }
        };
        Self { gpu, pinned, pageable: Vec::new(), next: 0, words, stats: StagingStats::default() }
    }

    /// Fill `words` words with `fill`, then copy them to `dst`.
    ///
    /// With pinned buffers the copy is only started; `fill` of the next call runs while
    /// it proceeds. An error of `fill` leaves nothing copied.
    pub(crate) fn put<E>(
        &mut self,
        words: usize,
        dst: GpuPtr,
        fill: impl FnOnce(&mut [u32]) -> Result<(), E>,
    ) -> Result<(), E>
    where
        E: From<String>,
    {
        let err = |e: iara_hip::HipError| E::from(e.to_string());
        match self.pinned.as_mut() {
            Some(bufs) if words <= self.words => {
                let buf = &mut bufs[self.next].as_mut_slice()[..words];
                let t = std::time::Instant::now();
                fill(buf)?;
                let t1 = std::time::Instant::now();
                // The copy of the other buffer must end before this one starts, so that
                // the other buffer is free when the next call fills it.
                self.gpu.wait_copies().map_err(err)?;
                self.stats.fill_s += (t1 - t).as_secs_f64();
                self.stats.wait_s += t1.elapsed().as_secs_f64();
                self.stats.pieces += 1;
                self.stats.bytes += words * 4;
                // SAFETY: the caller reserved `words * 4` device bytes at `dst`; the pinned
                // buffer is not written again before the wait of the next call (or of
                // `finish` / drop) has returned.
                unsafe {
                    let bytes = std::slice::from_raw_parts(buf.as_ptr() as *const u8, words * 4);
                    self.gpu.copy_h2d_bytes_async(bytes, dst).map_err(err)?;
                }
                self.next ^= 1;
                Ok(())
            }
            _ => {
                // Pieces larger than a pinned buffer (or no pinned memory): blocking copy.
                let t = std::time::Instant::now();
                self.gpu.wait_copies().map_err(err)?;
                if self.pageable.len() < words {
                    self.pageable.resize(words, 0);
                }
                let buf = &mut self.pageable[..words];
                let t1 = std::time::Instant::now();
                fill(buf)?;
                let t2 = std::time::Instant::now();
                // SAFETY: plain u32 data viewed as bytes; the caller reserved the device room.
                unsafe {
                    let bytes = std::slice::from_raw_parts(buf.as_ptr() as *const u8, words * 4);
                    self.gpu.copy_h2d_bytes(bytes, dst).map_err(err)?;
                }
                self.stats.fill_s += (t2 - t1).as_secs_f64();
                self.stats.wait_s += (t1 - t).as_secs_f64() + t2.elapsed().as_secs_f64();
                self.stats.pieces += 1;
                self.stats.bytes += words * 4;
                Ok(())
            }
        }
    }

    /// Wait until every started copy has completed.
    pub(crate) fn finish(&mut self) -> Result<(), String> {
        let t = std::time::Instant::now();
        let r = self.gpu.wait_copies().map_err(|e| e.to_string());
        self.stats.wait_s += t.elapsed().as_secs_f64();
        r
    }
}

impl Drop for Staging<'_> {
    fn drop(&mut self) {
        // The pinned buffers must outlive the copies that read them.
        if self.pinned.is_some() {
            let _ = self.gpu.wait_copies();
        }
    }
}
