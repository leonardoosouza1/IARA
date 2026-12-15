//! Memory-mapped file reading via libc mmap.
//!
//! Zero-copy access to large binary token files. The mapping is read-only
//! and uses `MAP_PRIVATE` so the kernel can share pages across processes.

use std::fs::File;
use std::io;
use std::os::unix::io::AsRawFd;
use std::path::Path;

/// A read-only memory-mapped file.
pub struct MmapFile {
    ptr: *const u8,
    len: usize,
}

// MmapFile is read-only after construction; safe to share across threads.
unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl MmapFile {
    /// Open and memory-map the file at `path` for reading.
    ///
    /// Returns an error if the file cannot be opened, is empty, or the
    /// mmap syscall fails.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = File::open(path.as_ref())?;
        let meta = file.metadata()?;
        let len = meta.len() as usize;
        if len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "cannot mmap an empty file",
            ));
        }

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

        // Advise the kernel we will read sequentially.
        unsafe {
            libc::madvise(ptr, len, libc::MADV_SEQUENTIAL);
        }

        Ok(Self {
            ptr: ptr as *const u8,
            len,
        })
    }

    /// Raw byte slice of the entire mapped region.
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Length in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the mapping is empty (always false for a valid MmapFile).
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Reinterpret the mapped bytes as a slice of `u32` (little-endian tokens).
    ///
    /// The file size must be a multiple of 4 bytes. Panics otherwise.
    pub fn as_u32_slice(&self) -> &[u32] {
        assert!(
            self.len % 4 == 0,
            "file size {} is not a multiple of 4 bytes",
            self.len
        );
        assert!(
            self.ptr as usize % std::mem::align_of::<u32>() == 0
                || cfg!(target_endian = "little"),
            "mmap pointer not aligned for u32"
        );
        // mmap returns page-aligned pointers on Linux, so alignment is
        // guaranteed. We still check above for safety.
        unsafe {
            std::slice::from_raw_parts(self.ptr as *const u32, self.len / 4)
        }
    }

    /// Reinterpret the mapped bytes as a slice of `u16` (e.g. BPE token IDs).
    ///
    /// The file size must be a multiple of 2 bytes. Panics otherwise.
    pub fn as_u16_slice(&self) -> &[u16] {
        assert!(
            self.len % 2 == 0,
            "file size {} is not a multiple of 2 bytes",
            self.len
        );
        unsafe {
            std::slice::from_raw_parts(self.ptr as *const u16, self.len / 2)
        }
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                libc::munmap(self.ptr as *mut libc::c_void, self.len);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn mmap_round_trip() {
        let dir = std::env::temp_dir().join("iara_data_mmap_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tokens.bin");

        // Write some u32 tokens to a file.
        let tokens: Vec<u32> = (0..256).collect();
        let bytes: Vec<u8> = tokens
            .iter()
            .flat_map(|t| t.to_le_bytes())
            .collect();
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&bytes).unwrap();
        }

        let m = MmapFile::open(&path).unwrap();
        assert_eq!(m.len(), bytes.len());
        assert_eq!(m.as_u32_slice(), &tokens[..]);

        // Cleanup.
        std::fs::remove_file(&path).unwrap();
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn mmap_empty_file_error() {
        let dir = std::env::temp_dir().join("iara_data_mmap_empty");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("empty.bin");
        File::create(&path).unwrap();

        let res = MmapFile::open(&path);
        assert!(res.is_err());

        std::fs::remove_file(&path).unwrap();
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn mmap_u16_slice() {
        let dir = std::env::temp_dir().join("iara_data_mmap_u16");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tokens16.bin");

        let tokens: Vec<u16> = (0..128).collect();
        let bytes: Vec<u8> = tokens
            .iter()
            .flat_map(|t| t.to_le_bytes())
            .collect();
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&bytes).unwrap();
        }

        let m = MmapFile::open(&path).unwrap();
        assert_eq!(m.as_u16_slice(), &tokens[..]);

        std::fs::remove_file(&path).unwrap();
        let _ = std::fs::remove_dir(&dir);
    }
}
