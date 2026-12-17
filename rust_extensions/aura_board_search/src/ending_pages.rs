//! Read committed table pages through an already opened descriptor.

use sha2::{Digest, Sha256};
use std::collections::VecDeque;
use std::fs::File;
use std::os::fd::FromRawFd;
use std::os::unix::fs::FileExt;
use std::sync::{Arc, Mutex};

const PAGE_BYTES: usize = 256 * 1024;
const CACHE_PAGES: usize = 32;
type Page = Arc<[u8]>;

pub struct EndingPages {
    file: File,
    length: usize,
    hashes: Vec<[u8; 32]>,
    cache: Mutex<VecDeque<(usize, Page)>>,
}

impl EndingPages {
    pub fn open(descriptor: i32, length: usize, hashes: Vec<[u8; 32]>) -> std::io::Result<Self> {
        if descriptor < 0 || length == 0 || length % 2 != 0 || hashes.len() != length.div_ceil(PAGE_BYTES) {
            return Err(std::io::Error::other("ending pages do not cover the declared data length"));
        }
        // The caller retains its descriptor for the duration of this call.
        // Duplicate it before releasing the Python reference.
        let duplicate = unsafe { libc::fcntl(descriptor, libc::F_DUPFD_CLOEXEC, 0) };
        if duplicate < 0 {
            return Err(std::io::Error::last_os_error());
        }
        let file = unsafe { File::from_raw_fd(duplicate) };
        let metadata = file.metadata()?;
        if !metadata.is_file() || metadata.len() != length as u64 {
            return Err(std::io::Error::other("the retained ending file has the wrong size or type"));
        }
        Ok(Self { file, length, hashes, cache: Mutex::new(VecDeque::new()) })
    }

    pub fn slots(&self) -> usize {
        self.length / 2
    }

    pub fn verified_values(&self, cancelled: impl Fn() -> bool) -> Option<Vec<i16>> {
        let mut values = Vec::new();
        values.try_reserve_exact(self.slots()).ok()?;
        for index in 0..self.hashes.len() {
            if cancelled() {
                return None;
            }
            let bytes = self.read_verified(index)?;
            values.extend(bytes.chunks_exact(2).map(|row| i16::from_ne_bytes([row[0], row[1]])));
        }
        Some(values)
    }

    fn read_verified(&self, index: usize) -> Option<Vec<u8>> {
        let at = index * PAGE_BYTES;
        let mut bytes = vec![0; PAGE_BYTES.min(self.length - at)];
        self.file.read_exact_at(&mut bytes, at as u64).ok()?;
        (Sha256::digest(&bytes)[..] == self.hashes[index]).then_some(bytes)
    }

    pub fn get(&self, slot: usize) -> Option<i16> {
        let byte = slot.checked_mul(2)?;
        if byte >= self.length {
            return None;
        }
        let (page, offset) = (byte / PAGE_BYTES, byte % PAGE_BYTES);
        let block = self.page(page)?;
        Some(i16::from_le_bytes([block[offset], block[offset + 1]]))
    }

    fn page(&self, index: usize) -> Option<Page> {
        {
            let mut cache = self.cache.lock().ok()?;
            if let Some(position) = cache.iter().position(|(at, _)| *at == index) {
                let entry = cache.remove(position)?;
                let held = Arc::clone(&entry.1);
                cache.push_back(entry);
                return Some(held);
            }
        }
        // I/O and hashing run outside the cache mutex. Every page is
        // authenticated before any worker can use its values.
        let block: Page = self.read_verified(index)?.into();
        let mut cache = self.cache.lock().ok()?;
        if let Some((_, kept)) = cache.iter().find(|(at, _)| *at == index) {
            return Some(Arc::clone(kept));
        }
        if cache.len() == CACHE_PAGES {
            cache.pop_front();
        }
        cache.push_back((index, Arc::clone(&block)));
        Some(block)
    }
}

pub const ENDING_PAGE_BYTES: usize = PAGE_BYTES;
