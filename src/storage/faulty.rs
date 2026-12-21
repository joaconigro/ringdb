//! A fault-injecting storage backend for crash and error testing.
//!
//! [`FaultyStorage`] models a disk with a volatile write cache:
//!
//! - **Durable state** is what survives a power loss. Only [`Storage::sync`]
//!   adds to it.
//! - **Pending writes** are everything written since the last sync. Reads see
//!   them, but a crash may lose any of them, keep any of them, or keep part of
//!   one (a torn write), at a configurable sector granularity.
//!
//! A test arms a fault, runs a workload until it fails, then builds the disk
//! image a crash would leave behind ([`FaultyStorage::crash_image`]) and checks
//! that recovery from that image is correct. Everything is deterministic for a
//! given seed, so any failure can be replayed.
//!
//! The usual pattern is a crash-point sweep:
//!
//! 1. Run the workload once without faults and read [`FaultyStorage::ops`].
//! 2. For every `k` in `0..ops`, rerun it with [`FaultyStorage::crash_after`]`(k)`.
//! 3. For each crash, check recovery from several crash images.
//!
//! Several files can live on one simulated disk ([`FaultyStorage::on_same_disk`]):
//! they share the operation count and the crash, so one power loss hits a
//! database file and its log at the same instant.

use std::io;
use std::sync::{Arc, Mutex};

use crate::error::{Error, Result};
use crate::storage::vfs::Storage;

/// Which unsynced writes survive in a [`FaultyStorage::crash_image`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrashMode {
    /// Every unsynced write is lost.
    LoseUnsynced,
    /// Every unsynced write reached the disk, but nothing was synced.
    KeepUnsynced,
    /// Each sector of each unsynced write independently survives or not,
    /// chosen by a deterministic RNG with this seed. This covers lost,
    /// reordered and torn writes.
    Random(u64),
}

#[derive(Debug, Clone)]
enum Pending {
    Write { offset: u64, data: Vec<u8> },
    Resize(u64),
}

#[derive(Debug)]
struct State {
    /// What reads see: durable state plus every pending write.
    current: Vec<u8>,
    /// What survives a crash for sure.
    durable: Vec<u8>,
    /// Mutations since the last successful sync, in order.
    pending: Vec<Pending>,
    /// Number of upcoming syncs that fail without crashing.
    failing_syncs: u32,
    /// Granularity of torn writes, in bytes.
    sector: usize,
    /// Syncs of this file that succeeded.
    syncs: u64,
}

/// The state every file on one simulated disk shares.
#[derive(Debug, Default)]
struct Clock {
    /// Mutating operations (write, resize, sync) attempted so far.
    ops: u64,
    /// The mutating operation index at which the simulated crash happens.
    crash_at: Option<u64>,
    crashed: bool,
}

/// A [`Storage`] that can crash, fail syncs and tear writes on demand.
#[derive(Debug)]
pub struct FaultyStorage {
    state: Mutex<State>,
    clock: Arc<Mutex<Clock>>,
}

impl Default for FaultyStorage {
    fn default() -> Self {
        Self::from_vec(Vec::new())
    }
}

fn crashed_error() -> Error {
    Error::Io(io::Error::other("simulated crash"))
}

fn grow_and_copy(buf: &mut Vec<u8>, offset: usize, data: &[u8]) {
    let end = offset + data.len();
    if buf.len() < end {
        buf.resize(end, 0);
    }
    buf[offset..end].copy_from_slice(data);
}

/// Applies `pending` to `image` in order. With an RNG, each resize and each
/// sector of each write survives only if a coin flip says so.
fn apply(image: &mut Vec<u8>, pending: &[Pending], sector: usize, mut rng: Option<&mut Rng>) {
    let mut keep = || rng.as_deref_mut().is_none_or(Rng::coin);
    for op in pending {
        match op {
            Pending::Resize(len) => {
                if keep() {
                    image.resize(*len as usize, 0);
                }
            }
            Pending::Write { offset, data } => {
                let offset = *offset as usize;
                // Split at absolute sector boundaries so each chunk is one
                // sector, or part of one at either end.
                let mut pos = 0;
                while pos < data.len() {
                    let abs = offset + pos;
                    let len = (sector - abs % sector).min(data.len() - pos);
                    if keep() {
                        grow_and_copy(image, abs, &data[pos..pos + len]);
                    }
                    pos += len;
                }
            }
        }
    }
}

/// SplitMix64: tiny, fast and good enough for choosing which sectors survive.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn coin(&mut self) -> bool {
        self.next() & 1 == 1
    }
}

impl FaultyStorage {
    /// An empty store with 512-byte sectors.
    pub fn new() -> Self {
        Self::default()
    }

    /// A store whose durable contents are `data`, as after a reboot.
    pub fn from_vec(data: Vec<u8>) -> Self {
        Self::with_clock(data, 512, Arc::default())
    }

    fn with_clock(data: Vec<u8>, sector: usize, clock: Arc<Mutex<Clock>>) -> Self {
        FaultyStorage {
            state: Mutex::new(State {
                current: data.clone(),
                durable: data,
                pending: Vec::new(),
                failing_syncs: 0,
                sector,
                syncs: 0,
            }),
            clock,
        }
    }

    /// Another, empty file on the same disk: it shares this one's operation
    /// count, armed crash and sector size.
    pub fn on_same_disk(&self) -> Self {
        self.on_same_disk_with(Vec::new())
    }

    /// Like [`FaultyStorage::on_same_disk`], with durable contents `data`.
    pub fn on_same_disk_with(&self, data: Vec<u8>) -> Self {
        Self::with_clock(data, self.lock().sector, self.clock.clone())
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().expect("poisoned")
    }

    fn clock(&self) -> std::sync::MutexGuard<'_, Clock> {
        self.clock.lock().expect("poisoned")
    }

    /// Sets the granularity at which writes can tear. Real disks usually
    /// write 512-byte or 4 KiB sectors atomically, but that is not
    /// guaranteed, so tests should also try smaller values.
    pub fn with_sector_size(self, sector: usize) -> Self {
        assert!(sector > 0, "sector size must be positive");
        self.lock().sector = sector;
        self
    }

    /// Number of mutating operations (writes, resizes, syncs) attempted so
    /// far, on every file of this disk.
    pub fn ops(&self) -> u64 {
        self.clock().ops
    }

    /// Number of syncs of this file that succeeded so far.
    pub fn syncs(&self) -> u64 {
        self.lock().syncs
    }

    /// Arms a crash: the next `n` mutating operations succeed, and the one
    /// after them fails, as does every operation after it, reads included.
    /// If the crashing operation is a write, part of it may still reach the
    /// disk.
    pub fn crash_after(&self, n: u64) {
        let mut c = self.clock();
        c.crash_at = Some(c.ops + n);
    }

    /// True once the simulated crash has happened.
    pub fn crashed(&self) -> bool {
        self.clock().crashed
    }

    /// Makes the next `n` syncs fail with an I/O error, without crashing.
    ///
    /// This models the worst case seen on Linux: after a failed `fsync` the
    /// kernel may mark the dirty pages clean and drop them. Reads still return
    /// the new data, but it never reaches the disk, not even after a later
    /// sync that succeeds. Correct callers must treat a failed sync as fatal.
    pub fn fail_syncs(&self, n: u32) {
        self.lock().failing_syncs = n;
    }

    /// The disk contents a power loss right now would leave behind.
    pub fn crash_image(&self, mode: CrashMode) -> Vec<u8> {
        let s = self.lock();
        let mut image = s.durable.clone();
        match mode {
            CrashMode::LoseUnsynced => {}
            CrashMode::KeepUnsynced => apply(&mut image, &s.pending, s.sector, None),
            CrashMode::Random(seed) => {
                apply(&mut image, &s.pending, s.sector, Some(&mut Rng(seed)))
            }
        }
        image
    }

    /// Counts a mutating operation and returns an error if it is the one
    /// armed to crash, or if the crash already happened.
    fn begin_op(&self) -> Result<()> {
        let mut c = self.clock();
        if c.crashed {
            return Err(crashed_error());
        }
        let op = c.ops;
        c.ops += 1;
        if c.crash_at == Some(op) {
            c.crashed = true;
            return Err(crashed_error());
        }
        Ok(())
    }

    fn check_alive(&self) -> Result<()> {
        if self.crashed() {
            return Err(crashed_error());
        }
        Ok(())
    }
}

impl Storage for FaultyStorage {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        self.check_alive()?;
        let s = self.lock();
        let start = offset as usize;
        let src = s.current.get(start..start + buf.len()).ok_or_else(|| {
            Error::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "read past end",
            ))
        })?;
        buf.copy_from_slice(src);
        Ok(())
    }

    fn write_at(&self, offset: u64, buf: &[u8]) -> Result<()> {
        self.check_alive()?;
        let mut s = self.lock();
        let result = self.begin_op();
        // The write that crashes may still partly land, so record it as
        // pending either way. Reads can't see it after a crash anyway.
        s.pending.push(Pending::Write {
            offset,
            data: buf.to_vec(),
        });
        grow_and_copy(&mut s.current, offset as usize, buf);
        result
    }

    fn size(&self) -> Result<u64> {
        self.check_alive()?;
        Ok(self.lock().current.len() as u64)
    }

    fn set_size(&self, len: u64) -> Result<()> {
        self.begin_op()?;
        let mut s = self.lock();
        s.pending.push(Pending::Resize(len));
        s.current.resize(len as usize, 0);
        Ok(())
    }

    fn sync(&self) -> Result<()> {
        self.begin_op()?;
        let mut s = self.lock();
        let pending = std::mem::take(&mut s.pending);
        if s.failing_syncs > 0 {
            s.failing_syncs -= 1;
            // The pending writes are dropped: visible to reads, never durable.
            return Err(Error::Io(io::Error::other("simulated sync failure")));
        }
        let sector = s.sector;
        apply(&mut s.durable, &pending, sector, None);
        s.syncs += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn behaves_like_storage_without_faults() {
        let s = FaultyStorage::new();
        s.write_at(4, b"abcd").unwrap();
        let mut buf = [0u8; 8];
        s.read_at(0, &mut buf).unwrap();
        assert_eq!(&buf, b"\0\0\0\0abcd");
        assert!(s.read_at(6, &mut [0; 4]).is_err());
        assert_eq!(s.size().unwrap(), 8);
        s.set_size(2).unwrap();
        s.sync().unwrap();
        assert_eq!(s.size().unwrap(), 2);
        assert_eq!(s.ops(), 3);
    }

    #[test]
    fn only_synced_writes_are_durable() {
        let s = FaultyStorage::new();
        s.write_at(0, b"old").unwrap();
        s.sync().unwrap();
        s.write_at(0, b"new").unwrap();
        assert_eq!(s.crash_image(CrashMode::LoseUnsynced), b"old");
        assert_eq!(s.crash_image(CrashMode::KeepUnsynced), b"new");
    }

    #[test]
    fn crash_stops_everything() {
        let s = FaultyStorage::new();
        s.crash_after(1);
        s.write_at(0, b"a").unwrap();
        assert!(s.write_at(1, b"b").is_err());
        assert!(s.crashed());
        assert!(s.read_at(0, &mut [0]).is_err());
        assert!(s.sync().is_err());
        assert!(s.write_at(2, b"c").is_err());
        // The crashing write may have landed; writes after the crash cannot.
        assert_eq!(s.crash_image(CrashMode::KeepUnsynced), b"ab");
        assert_eq!(s.crash_image(CrashMode::LoseUnsynced), b"");
    }

    #[test]
    fn files_on_one_disk_share_the_crash() {
        let db = FaultyStorage::new().with_sector_size(64);
        let log = db.on_same_disk();
        db.crash_after(2);
        db.write_at(0, b"d").unwrap();
        log.write_at(0, b"l").unwrap();
        assert!(
            log.sync().is_err(),
            "the third operation on the disk crashes"
        );
        assert!(db.crashed() && log.crashed());
        assert!(db.read_at(0, &mut [0]).is_err());
        assert_eq!(db.ops(), 3);
        assert_eq!(
            log.on_same_disk_with(b"x".to_vec())
                .crash_image(CrashMode::LoseUnsynced),
            b"x"
        );
    }

    #[test]
    fn failed_sync_loses_writes_for_good() {
        let s = FaultyStorage::new();
        s.write_at(0, b"x").unwrap();
        s.fail_syncs(1);
        assert!(s.sync().is_err());
        let mut buf = [0u8];
        s.read_at(0, &mut buf).unwrap();
        assert_eq!(&buf, b"x", "reads still see the lost write");
        s.sync().unwrap();
        assert_eq!(
            s.crash_image(CrashMode::KeepUnsynced),
            b"",
            "a later sync doesn't save it"
        );
        s.write_at(1, b"y").unwrap();
        s.sync().unwrap();
        assert_eq!(s.crash_image(CrashMode::LoseUnsynced), b"\0y");
    }

    #[test]
    fn random_crashes_tear_at_sector_boundaries() {
        let s = FaultyStorage::new().with_sector_size(4);
        s.write_at(0, &[0; 16]).unwrap();
        s.sync().unwrap();
        s.write_at(2, &[1; 12]).unwrap(); // sectors: [2,4) [4,8) [8,12) [12,14)

        let mut seen_torn = false;
        for seed in 0..64 {
            let image = s.crash_image(CrashMode::Random(seed));
            assert_eq!(
                image,
                s.crash_image(CrashMode::Random(seed)),
                "deterministic"
            );
            for chunk in [2..4, 4..8, 8..12, 12..14] {
                let c = &image[chunk];
                assert!(c.iter().all(|&b| b == c[0]), "a sector never tears inside");
            }
            let ones = image.iter().filter(|&&b| b == 1).count();
            seen_torn |= ones > 0 && ones < 12;
        }
        assert!(seen_torn, "some seeds keep only part of the write");
    }
}
