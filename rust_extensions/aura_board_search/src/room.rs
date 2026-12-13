//! The memory a table lies in: asked of the host itself where it is large, and given back to it when let go.
//!
//! MEASURED 13 December 2026 on macOS: a table of a gigabyte given back through the allocator stays in the process as an
//! empty block, still written to as far as the host knows. The process went on holding all of it, with nothing that
//! would make the allocator let go, and the host can only squeeze such memory. A table that grew through every doubling
//! to 16 GB left as much again behind it.

use std::ops::Deref;
use std::sync::atomic::AtomicU64;

/// One place: a word of key and one of what is known.
pub type Place = (AtomicU64, AtomicU64);

/// From how many bytes the host is asked: below it, the allocator's way costs less and keeps little.
#[cfg(unix)]
const LARGE: usize = 1 << 20;

/// So many places, each of them nothing until it is written.
pub struct Room {
    at: *mut Place,
    places: usize,
    /// How many bytes the host mapped for it; nought where they are the allocator's.
    mapped: usize,
}

// The places are atomics, shared between searchers as a Vec of them is.
unsafe impl Send for Room {}
unsafe impl Sync for Room {}

impl Room {
    pub fn of(places: usize) -> Room {
        #[cfg(unix)]
        {
            let bytes = places * std::mem::size_of::<Place>();
            if bytes >= LARGE {
                // Memory the host maps afresh reads as nothing until it is written: no place has to be set.
                let at = unsafe {
                    libc::mmap(std::ptr::null_mut(), bytes, libc::PROT_READ | libc::PROT_WRITE,
                               libc::MAP_PRIVATE | libc::MAP_ANON, -1, 0)
                };
                if at != libc::MAP_FAILED {
                    return Room { at: at.cast(), places, mapped: bytes };
                }
            }
        }
        let all: Box<[Place]> = (0..places).map(|_| (AtomicU64::new(0), AtomicU64::new(0))).collect();
        Room { at: Box::into_raw(all).cast(), places, mapped: 0 }
    }

    /// Keeps the first ``places`` and gives the memory of the rest back.
    pub fn cut_to(&mut self, places: usize) {
        if places >= self.places {
            return;
        }
        if self.mapped == 0 {
            let all = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(self.at, self.places)) };
            let mut all = all.into_vec();
            all.truncate(places);
            self.at = Box::into_raw(all.into_boxed_slice()).cast();
        }
        #[cfg(unix)]
        if self.mapped > 0 {
            let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(1) as usize;
            let kept = (places.max(1) * std::mem::size_of::<Place>()).next_multiple_of(page);
            if kept < self.mapped {
                unsafe { libc::munmap(self.at.cast::<u8>().add(kept).cast(), self.mapped - kept) };
                self.mapped = kept;
            }
        }
        self.places = places;
    }
}

impl Deref for Room {
    type Target = [Place];

    #[inline(always)]
    fn deref(&self) -> &[Place] {
        unsafe { std::slice::from_raw_parts(self.at, self.places) }
    }
}

impl Drop for Room {
    fn drop(&mut self) {
        if self.mapped == 0 {
            drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(self.at, self.places)) });
            return;
        }
        #[cfg(unix)]
        unsafe {
            libc::munmap(self.at.cast(), self.mapped);
        }
    }
}
