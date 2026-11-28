//! The device memory that the engine owns on its card.

use std::ffi::c_void;

use nagaya_mk_bmg::level_zero::B70Card;

use crate::spec::{STAGING_BYTES, rounded};
use crate::weights::Upload;

/// The device memory of the engine on one card. Each allocation stays until `free_all`, so a drop of the engine frees
/// all of it (engine-abi "`close` in Rust").
pub struct Device {
    allocs: Vec<*mut c_void>,
    staging: *mut u8,
    /// The device bytes that the engine allocated.
    pub bytes: usize,
}

impl Device {
    pub fn new(card: &B70Card) -> Self {
        Self {
            allocs: Vec::new(),
            staging: card.alloc_host_usm::<u8>(STAGING_BYTES),
            bytes: 0,
        }
    }

    /// Device memory of `bytes` bytes, filled with zeros.
    pub fn zeros(&mut self, card: &B70Card, bytes: usize) -> u64 {
        let bytes = rounded(bytes);
        let ptr = card.alloc_device_usm::<u8>(bytes) as *mut c_void;
        card.fill_zero_sync(ptr, bytes);
        self.allocs.push(ptr);
        self.bytes += bytes;
        ptr as u64
    }

    /// Zeroed GPU-addressable system RAM. It is tracked separately from VRAM.
    pub(crate) fn host_zeros(&mut self, card: &B70Card, bytes: usize) -> u64 {
        let bytes = rounded(bytes);
        let ptr = card.alloc_host_usm::<u8>(bytes);
        // SAFETY: this CPU allocation holds all the requested bytes and has no outstanding GPU use.
        unsafe { ptr.write_bytes(0, bytes) };
        self.allocs.push(ptr.cast());
        ptr as u64
    }

    /// Move an owned allocation to GPU-addressable system RAM and release its VRAM.
    #[cfg(feature = "oracle-pages")]
    pub fn move_to_host(&mut self, card: &B70Card, address: u64, bytes: usize) -> u64 {
        let bytes = rounded(bytes);
        let device = address as *mut c_void;
        let entry = self
            .allocs
            .iter_mut()
            .find(|entry| **entry == device)
            .expect("owned KV plane");
        let host = card.alloc_host_usm::<u8>(bytes).cast::<c_void>();
        card.memcpy_sync(host, device, bytes);
        card.free(device);
        *entry = host;
        self.bytes -= bytes;
        host as u64
    }

    /// Fill `bytes` bytes at `at` with zeros.
    pub fn zero(&self, card: &B70Card, at: u64, bytes: usize) {
        card.fill_zero_sync(at as *mut c_void, bytes);
    }

    /// Copy `data` to the device at `at`.
    pub fn write(&self, card: &B70Card, at: u64, data: &[u8]) {
        for (i, chunk) in data.chunks(STAGING_BYTES).enumerate() {
            // SAFETY: the staging buffer holds STAGING_BYTES bytes, and a chunk is at most that long.
            unsafe { std::ptr::copy_nonoverlapping(chunk.as_ptr(), self.staging, chunk.len()) };
            card.memcpy_sync(
                (at as usize + i * STAGING_BYTES) as *mut c_void,
                self.staging as *const c_void,
                chunk.len(),
            );
        }
    }

    /// Copy `out.len()` bytes from the device at `at` into `out`.
    pub fn read_into(&self, card: &B70Card, at: u64, out: &mut [u8]) {
        for (i, chunk) in out.chunks_mut(STAGING_BYTES).enumerate() {
            card.memcpy_sync(
                self.staging as *mut c_void,
                (at as usize + i * STAGING_BYTES) as *const c_void,
                chunk.len(),
            );
            // SAFETY: as in `write`.
            unsafe { std::ptr::copy_nonoverlapping(self.staging, chunk.as_mut_ptr(), chunk.len()) };
        }
    }

    /// Copy `len` bytes from the device at `at`.
    pub fn read(&self, card: &B70Card, at: u64, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        self.read_into(card, at, &mut out);
        out
    }

    /// Free every allocation and the staging buffer. The engine runs no ring after this.
    pub fn free_all(&mut self, card: &B70Card) {
        for ptr in self.allocs.drain(..) {
            card.free(ptr);
        }
        if !self.staging.is_null() {
            card.free(self.staging as *mut c_void);
            self.staging = std::ptr::null_mut();
        }
        self.bytes = 0;
    }
}

/// Own allocations while the engine is being opened.
pub(crate) struct OpeningDevice<'a> {
    card: &'a B70Card,
    device: Option<Device>,
}

impl<'a> OpeningDevice<'a> {
    pub(crate) fn new(card: &'a B70Card) -> Self {
        Self {
            card,
            device: Some(Device::new(card)),
        }
    }

    pub(crate) fn finish(mut self) -> Device {
        self.device.take().expect("opening device holds allocations")
    }
}

impl std::ops::Deref for OpeningDevice<'_> {
    type Target = Device;

    fn deref(&self) -> &Device {
        self.device.as_ref().expect("opening device holds allocations")
    }
}

impl std::ops::DerefMut for OpeningDevice<'_> {
    fn deref_mut(&mut self) -> &mut Device {
        self.device.as_mut().expect("opening device holds allocations")
    }
}

impl Drop for OpeningDevice<'_> {
    fn drop(&mut self) {
        if let Some(device) = &mut self.device {
            device.free_all(self.card);
        }
    }
}

/// The device memory of the engine with its card, for an upload.
pub struct OnCard<'a> {
    pub device: &'a mut Device,
    pub card: &'a B70Card,
}

impl Upload for OnCard<'_> {
    fn alloc(&mut self, bytes: usize) -> u64 {
        self.device.zeros(self.card, bytes)
    }

    fn write(&mut self, at: u64, data: &[u8]) {
        self.device.write(self.card, at, data);
    }

    fn writes(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nagaya_mk_bmg::{INKLING2_KERNEL, KERNEL_ENTRY, level_zero::L0Cluster, vram::card_memory};

    #[test]
    #[ignore = "requires an exclusive B70 card"]
    fn failed_open_guard_releases_device_memory() {
        let pci = nagaya_mk_bmg::test_cards::card();
        let cluster = L0Cluster::init_at(INKLING2_KERNEL, KERNEL_ENTRY, std::slice::from_ref(&pci)).unwrap();
        let card = &cluster.cards[0];
        let before = card_memory(&pci).unwrap().vram;
        let bytes = 64 << 20;
        {
            let mut opening = OpeningDevice::new(card);
            opening.zeros(card, bytes);
            assert!(card_memory(&pci).unwrap().vram >= before + bytes as u64);
        }
        assert!(card_memory(&pci).unwrap().vram < before + bytes as u64);
    }
}
