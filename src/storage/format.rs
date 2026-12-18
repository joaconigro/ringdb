//! The single-file layout: a versioned header, fixed-size checksummed pages,
//! and the free-page list.
//!
//! # Layout
//!
//! ```text
//! page 0:  [header slot A: 512 B][header slot B: 512 B][unused]
//! page 1…: [payload: page_size - 4 B][crc32: 4 B]
//! ```
//!
//! **Header slots.** There are two copies of the header, and commits write
//! them in turn (by sequence number parity). A crash in the middle of a header
//! write can tear at most the slot being written; the other still holds the
//! last committed state. On open, the valid slot with the highest sequence
//! wins. Each slot fits in one 512-byte sector.
//!
//! **Pages.** The checksum covers the page id as well as the payload, so a
//! page written to the wrong offset is detected, not just bit rot.
//!
//! **Commit order.** Data pages are written and synced first, then the new
//! header is written and synced. Pages are never overwritten in place by a
//! commit (copy-on-write is the tree's job), so the previous header always
//! points at intact data.
//!
//! # Free pages
//!
//! A page is in one of these states:
//!
//! - **live:** reachable from the committed root (tracked by the tree, not here);
//! - **free:** not referenced by the last commit, so safe to overwrite now;
//! - **pending:** freed since the last commit, but still referenced by it. It
//!   must not be overwritten until the next commit is durable, or a crash
//!   would leave the last commit pointing at garbage. A commit turns pending
//!   pages into free pages.
//!
//! The free list is stored as a chain of pages, each
//! `[next: u64][count: u32][count × page id: u64]`, whose head and length are
//! in the header. It is rewritten copy-on-write on each commit: the new chain
//! goes into pages that are already free (or new pages at the end of the
//! file), and the old chain's pages become free once the commit lands.
//!
//! When snapshots arrive (MVCC), pending pages will instead wait until no
//! reader can still see the commit that referenced them.
//!
//! All integers are little-endian.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::error::{Error, Result};
use crate::storage::vfs::Storage;

/// Identifies a page. Page 0 is the header page, so 0 doubles as "none".
pub type PageId = u64;

pub const MAGIC: [u8; 8] = *b"pathdb\0\x1a";
pub const FORMAT_VERSION: u32 = 1;
pub const DEFAULT_PAGE_SIZE: u32 = 4096;
pub const MIN_PAGE_SIZE: u32 = 1024;
pub const MAX_PAGE_SIZE: u32 = 64 * 1024;

const SLOT_SIZE: usize = 512;
const HEADER_LEN: usize = 128;
const CHECKSUM_LEN: usize = 4;
/// `next` and `count` at the start of each free-list page.
const FREELIST_PAGE_HEADER: usize = 12;

/// The committed database state recorded in a header slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    pub page_size: u32,
    /// Incremented by every commit. Picks the newer of the two slots.
    pub sequence: u64,
    /// Number of pages in the file, the header page included.
    pub page_count: u64,
    /// Root page of the tree, or 0 for an empty database.
    pub root: PageId,
    /// First page of the free-list chain, or 0 if no page is free.
    pub freelist: PageId,
    /// Number of free page ids stored in the chain.
    pub free_count: u64,
    /// Random id chosen when the database is created. The log records it
    /// too, so a log file from another database is never replayed.
    pub db_id: u64,
    /// The last log transaction whose changes this commit includes. Recovery
    /// replays only later log records.
    pub checkpoint_txn: u64,
}

impl Header {
    fn encode(&self) -> [u8; SLOT_SIZE] {
        let mut b = [0u8; SLOT_SIZE];
        b[0..8].copy_from_slice(&MAGIC);
        b[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        b[12..16].copy_from_slice(&self.page_size.to_le_bytes());
        b[16..24].copy_from_slice(&self.sequence.to_le_bytes());
        b[24..32].copy_from_slice(&self.page_count.to_le_bytes());
        b[32..40].copy_from_slice(&self.root.to_le_bytes());
        b[40..48].copy_from_slice(&self.freelist.to_le_bytes());
        b[48..56].copy_from_slice(&self.free_count.to_le_bytes());
        b[56..64].copy_from_slice(&self.db_id.to_le_bytes());
        b[64..72].copy_from_slice(&self.checkpoint_txn.to_le_bytes());
        // 72..124 reserved, zero.
        let crc = crc32fast::hash(&b[..HEADER_LEN - CHECKSUM_LEN]);
        b[HEADER_LEN - CHECKSUM_LEN..HEADER_LEN].copy_from_slice(&crc.to_le_bytes());
        b
    }

    fn decode(b: &[u8]) -> SlotState {
        let u32_at = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
        let u64_at = |i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
        if b[0..8] != MAGIC {
            return SlotState::NoMagic;
        }
        if crc32fast::hash(&b[..HEADER_LEN - CHECKSUM_LEN]) != u32_at(HEADER_LEN - CHECKSUM_LEN) {
            return SlotState::Invalid;
        }
        let version = u32_at(8);
        if version != FORMAT_VERSION {
            return SlotState::Unsupported(version);
        }
        let h = Header {
            page_size: u32_at(12),
            sequence: u64_at(16),
            page_count: u64_at(24),
            root: u64_at(32),
            freelist: u64_at(40),
            free_count: u64_at(48),
            db_id: u64_at(56),
            checkpoint_txn: u64_at(64),
        };
        let sane = valid_page_size(h.page_size)
            && h.page_count >= 1
            && h.root < h.page_count
            && h.freelist < h.page_count
            && h.free_count < h.page_count
            && (h.freelist == 0) == (h.free_count == 0);
        if sane {
            SlotState::Valid(h)
        } else {
            SlotState::Invalid
        }
    }
}

enum SlotState {
    NoMagic,
    Invalid,
    Unsupported(u32),
    Valid(Header),
}

fn valid_page_size(size: u32) -> bool {
    size.is_power_of_two() && (MIN_PAGE_SIZE..=MAX_PAGE_SIZE).contains(&size)
}

fn corrupt(what: impl Into<String>) -> Error {
    Error::Corrupt(what.into())
}

/// Reads and writes checksummed pages, allocates and frees them, and commits.
///
/// `allocate`, `free` and `write_page` change the file but not the committed
/// state: only [`Pager::commit`] makes them visible to the next
/// [`Pager::open`], and [`Pager::rollback`] forgets them.
///
/// A failed write or sync **poisons** the pager: every later call returns
/// [`Error::Poisoned`]. After a failed `fsync` the OS may already have dropped
/// the dirty pages while reads still return them, so a retried commit could
/// durably point at data that was never written. Reopening is the only safe
/// way forward: it recovers the last commit that is known to be on disk.
pub struct Pager<S: Storage> {
    storage: S,
    /// The last committed header.
    header: Header,
    /// Page count including pages allocated since the last commit.
    page_count: u64,
    /// Pages free as of the last commit.
    committed_free: BTreeSet<PageId>,
    /// Pages that may be handed out now: the committed free pages not yet
    /// reallocated, plus pages both allocated and freed since the commit.
    free: BTreeSet<PageId>,
    /// Pages freed since the last commit that it still references.
    pending: BTreeSet<PageId>,
    /// Pages allocated since the last commit.
    allocated: BTreeSet<PageId>,
    /// The pages holding the committed free-list chain, in chain order.
    freelist_pages: Vec<PageId>,
    poisoned: AtomicBool,
}

impl<S: Storage> Pager<S> {
    fn new(storage: S, header: Header) -> Self {
        Pager {
            storage,
            page_count: header.page_count,
            header,
            committed_free: BTreeSet::new(),
            free: BTreeSet::new(),
            pending: BTreeSet::new(),
            allocated: BTreeSet::new(),
            freelist_pages: Vec::new(),
            poisoned: AtomicBool::new(false),
        }
    }

    /// Initializes an empty database on `storage`, which must be empty.
    pub fn create(storage: S, page_size: u32) -> Result<Self> {
        if !valid_page_size(page_size) {
            return Err(Error::InvalidArgument(
                "page size must be a power of two in 1 KiB..=64 KiB",
            ));
        }
        if storage.size()? != 0 {
            return Err(Error::InvalidArgument("storage is not empty"));
        }
        let header = Header {
            page_size,
            sequence: 0,
            page_count: 1,
            root: 0,
            freelist: 0,
            free_count: 0,
            db_id: crate::storage::random_u64(),
            checkpoint_txn: 0,
        };
        storage.set_size(page_size as u64)?;
        // Both slots start valid, so a crash right after creation is harmless.
        storage.write_at(0, &header.encode())?;
        storage.write_at(SLOT_SIZE as u64, &header.encode())?;
        storage.sync()?;
        Ok(Pager::new(storage, header))
    }

    /// Opens an existing database, recovering the last committed header and
    /// its free list.
    pub fn open(storage: S) -> Result<Self> {
        if storage.size()? < (2 * SLOT_SIZE) as u64 {
            return Err(Error::NotADatabase);
        }
        let mut buf = [0u8; 2 * SLOT_SIZE];
        storage.read_at(0, &mut buf)?;
        let slots = [
            Header::decode(&buf[..SLOT_SIZE]),
            Header::decode(&buf[SLOT_SIZE..]),
        ];

        let newest = slots
            .iter()
            .filter_map(|s| match s {
                SlotState::Valid(h) => Some(*h),
                _ => None,
            })
            .max_by_key(|h| h.sequence);
        let header = match newest {
            Some(h) => h,
            None => {
                if let Some(v) = slots.iter().find_map(|s| match s {
                    SlotState::Unsupported(v) => Some(*v),
                    _ => None,
                }) {
                    return Err(Error::UnsupportedVersion(v));
                }
                if slots.iter().all(|s| matches!(s, SlotState::NoMagic)) {
                    return Err(Error::NotADatabase);
                }
                return Err(corrupt("both header slots are damaged"));
            }
        };

        let needed = header.page_count * header.page_size as u64;
        if storage.size()? < needed {
            return Err(corrupt(format!(
                "file is shorter than its header claims ({needed} bytes)"
            )));
        }
        // Pages past page_count belong to a commit that never finished; they
        // are simply overwritten by later allocations.
        let mut pager = Pager::new(storage, header);
        pager.load_freelist()?;
        Ok(pager)
    }

    /// Reads and validates the committed free-list chain.
    fn load_freelist(&mut self) -> Result<()> {
        let h = self.header;
        let mut free = BTreeSet::new();
        let mut chain = Vec::new();
        let mut next = h.freelist;
        while next != 0 {
            if next >= h.page_count {
                return Err(corrupt(format!("free-list page {next} is out of range")));
            }
            if chain.contains(&next) {
                return Err(corrupt("free-list chain has a cycle"));
            }
            let page = self.read_page(next)?;
            let count = u32::from_le_bytes(page[8..12].try_into().unwrap()) as usize;
            if count > self.freelist_capacity() {
                return Err(corrupt(format!("free-list page {next} is overfull")));
            }
            for raw in page[FREELIST_PAGE_HEADER..][..count * 8].chunks_exact(8) {
                let id = u64::from_le_bytes(raw.try_into().unwrap());
                if id == 0 || id >= h.page_count || id == h.root {
                    return Err(corrupt(format!("free list holds invalid page {id}")));
                }
                if !free.insert(id) {
                    return Err(corrupt(format!("free list holds page {id} twice")));
                }
            }
            chain.push(next);
            next = u64::from_le_bytes(page[0..8].try_into().unwrap());
        }
        if let Some(id) = chain.iter().find(|id| free.contains(id)) {
            return Err(corrupt(format!(
                "page {id} is both free and part of the free list"
            )));
        }
        if free.len() as u64 != h.free_count {
            return Err(corrupt(format!(
                "free list holds {} pages, header says {}",
                free.len(),
                h.free_count
            )));
        }
        self.committed_free = free.clone();
        self.free = free;
        self.freelist_pages = chain;
        Ok(())
    }

    pub fn header(&self) -> &Header {
        &self.header
    }

    pub fn page_size(&self) -> usize {
        self.header.page_size as usize
    }

    /// Bytes available to callers in each page.
    pub fn payload_size(&self) -> usize {
        self.page_size() - CHECKSUM_LEN
    }

    /// Page ids that fit in one free-list page.
    pub fn freelist_capacity(&self) -> usize {
        (self.payload_size() - FREELIST_PAGE_HEADER) / 8
    }

    /// Pages in the file, counting uncommitted allocations.
    pub fn page_count(&self) -> u64 {
        self.page_count
    }

    /// Pages that are free now or will be after the next commit.
    pub fn free_page_count(&self) -> usize {
        self.free.len() + self.pending.len()
    }

    /// True if `id` is free now or will be after the next commit.
    pub fn is_free(&self, id: PageId) -> bool {
        self.free.contains(&id) || self.pending.contains(&id)
    }

    /// Pages used to store the committed free list.
    pub fn freelist_page_count(&self) -> usize {
        self.freelist_pages.len()
    }

    pub fn storage(&self) -> &S {
        &self.storage
    }

    /// Returns a page that is safe to write: a free page if there is one
    /// (lowest id first, to keep the file compact), else a new page at the
    /// end of the file.
    pub fn allocate(&mut self) -> PageId {
        let id = self.free.pop_first().unwrap_or_else(|| {
            self.page_count += 1;
            self.page_count - 1
        });
        self.allocated.insert(id);
        id
    }

    /// Releases a page. A page allocated since the last commit can be reused
    /// at once; any other page stays untouched until the next commit, because
    /// the last commit may still point at it.
    pub fn free(&mut self, id: PageId) -> Result<()> {
        self.check_poisoned()?;
        self.check_id(id)?;
        if self.is_free(id) {
            return Err(Error::InvalidArgument("page is already free"));
        }
        if self.freelist_pages.contains(&id) {
            return Err(Error::InvalidArgument("page belongs to the free list"));
        }
        if self.allocated.remove(&id) {
            self.free.insert(id);
        } else {
            self.pending.insert(id);
        }
        Ok(())
    }

    /// Forgets every allocation and free since the last commit. Pages written
    /// since then keep their bytes, but nothing references them.
    pub fn rollback(&mut self) {
        self.page_count = self.header.page_count;
        self.free = self.committed_free.clone();
        self.pending.clear();
        self.allocated.clear();
    }

    fn check_poisoned(&self) -> Result<()> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(Error::Poisoned);
        }
        Ok(())
    }

    /// Runs a mutating storage operation, poisoning the pager if it fails.
    fn mutate<T>(&self, op: impl FnOnce(&S) -> Result<T>) -> Result<T> {
        op(&self.storage).inspect_err(|_| self.poisoned.store(true, Ordering::Release))
    }

    fn check_id(&self, id: PageId) -> Result<()> {
        if id == 0 || id >= self.page_count {
            return Err(Error::InvalidArgument("page id out of range"));
        }
        Ok(())
    }

    fn page_crc(id: PageId, payload: &[u8]) -> u32 {
        let mut h = crc32fast::Hasher::new();
        h.update(&id.to_le_bytes());
        h.update(payload);
        h.finalize()
    }

    /// Writes `payload` to page `id`. Shorter payloads are zero-padded.
    pub fn write_page(&self, id: PageId, payload: &[u8]) -> Result<()> {
        self.check_poisoned()?;
        self.check_id(id)?;
        if payload.len() > self.payload_size() {
            return Err(Error::InvalidArgument("payload larger than a page"));
        }
        let mut page = vec![0u8; self.page_size()];
        page[..payload.len()].copy_from_slice(payload);
        let (body, crc) = page.split_at_mut(self.payload_size());
        crc.copy_from_slice(&Self::page_crc(id, body).to_le_bytes());
        self.mutate(|s| s.write_at(id * self.page_size() as u64, &page))
    }

    /// Reads page `id` and verifies its checksum. Returns the payload.
    pub fn read_page(&self, id: PageId) -> Result<Vec<u8>> {
        self.check_poisoned()?;
        self.check_id(id)?;
        let mut page = vec![0u8; self.page_size()];
        self.storage
            .read_at(id * self.page_size() as u64, &mut page)?;
        let stored = u32::from_le_bytes(page[self.payload_size()..].try_into().unwrap());
        page.truncate(self.payload_size());
        if Self::page_crc(id, &page) != stored {
            return Err(corrupt(format!("checksum mismatch on page {id}")));
        }
        Ok(page)
    }

    /// Durably commits every page written so far, with `root` as the new tree
    /// root, and writes the new free list. Syncs the data before the header,
    /// so a crash at any point leaves either the old or the new state, never
    /// a mix. Keeps the header's `checkpoint_txn`.
    pub fn commit(&mut self, root: PageId) -> Result<()> {
        self.commit_checkpoint(root, self.header.checkpoint_txn)
    }

    /// Like [`Pager::commit`], and records that this commit includes every
    /// log transaction up to `checkpoint_txn`.
    pub fn commit_checkpoint(&mut self, root: PageId, checkpoint_txn: u64) -> Result<()> {
        self.check_poisoned()?;
        if root >= self.page_count {
            return Err(Error::InvalidArgument("root page out of range"));
        }
        if root != 0 && self.is_free(root) {
            return Err(Error::InvalidArgument("root page is free"));
        }

        // After this commit, the old chain's pages are free too. Like other
        // pending pages, they must not host the new chain: the last commit
        // still points at them.
        let mut reusable = self.free.clone();
        let mut entries: Vec<PageId> = self.pending.iter().copied().collect();
        entries.extend(&self.freelist_pages);

        // Choose pages for the new chain. Taking a free page also removes it
        // from the list, so recompute how many are needed after each one.
        let capacity = self.freelist_capacity();
        let mut chain = Vec::new();
        while chain.len() < (reusable.len() + entries.len()).div_ceil(capacity) {
            chain.push(reusable.pop_first().unwrap_or_else(|| {
                self.page_count += 1;
                self.page_count - 1
            }));
        }
        entries.extend(&reusable);
        entries.sort_unstable();

        // Write the chain. The loop above can end with one page more than
        // strictly needed; that page is written with no entries.
        let mut page = vec![0u8; self.payload_size()];
        for (i, &id) in chain.iter().enumerate() {
            let start = (i * capacity).min(entries.len());
            let ids = &entries[start..(start + capacity).min(entries.len())];
            let next = chain.get(i + 1).copied().unwrap_or(0);
            page.fill(0);
            page[0..8].copy_from_slice(&next.to_le_bytes());
            page[8..12].copy_from_slice(&(ids.len() as u32).to_le_bytes());
            for (slot, id) in page[FREELIST_PAGE_HEADER..].chunks_exact_mut(8).zip(ids) {
                slot.copy_from_slice(&id.to_le_bytes());
            }
            self.write_page(id, &page)?;
        }

        self.mutate(|s| s.sync())?;
        let next = Header {
            page_size: self.header.page_size,
            sequence: self.header.sequence + 1,
            page_count: self.page_count,
            root,
            freelist: chain.first().copied().unwrap_or(0),
            free_count: entries.len() as u64,
            db_id: self.header.db_id,
            checkpoint_txn,
        };
        let slot = (next.sequence % 2) as usize;
        // If either step fails, the new header may or may not be on disk, so
        // only a reopen can tell which commit won.
        self.mutate(|s| {
            s.write_at((slot * SLOT_SIZE) as u64, &next.encode())?;
            s.sync()
        })?;

        self.header = next;
        self.committed_free = entries.into_iter().collect();
        self.free = self.committed_free.clone();
        self.pending.clear();
        self.allocated.clear();
        self.freelist_pages = chain;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::vfs::MemStorage;

    fn reopen(p: Pager<MemStorage>) -> Result<Pager<MemStorage>> {
        Pager::open(MemStorage::from_vec(p.storage.to_vec()))
    }

    fn empty_header() -> Header {
        Header {
            page_size: MIN_PAGE_SIZE,
            sequence: 0,
            page_count: 1,
            root: 0,
            freelist: 0,
            free_count: 0,
            db_id: 7,
            checkpoint_txn: 0,
        }
    }

    #[test]
    fn create_open_round_trip() {
        let mut p = Pager::create(MemStorage::new(), DEFAULT_PAGE_SIZE).unwrap();
        let a = p.allocate();
        let b = p.allocate();
        p.write_page(a, b"hello").unwrap();
        p.write_page(b, &vec![7; p.payload_size()]).unwrap();
        p.commit(a).unwrap();

        let p = reopen(p).unwrap();
        assert_eq!(p.header().root, a);
        assert_eq!(p.page_count(), 3);
        assert_eq!(&p.read_page(a).unwrap()[..5], b"hello");
        assert_eq!(p.read_page(b).unwrap(), vec![7; p.payload_size()]);
    }

    #[test]
    fn uncommitted_pages_are_invisible_after_reopen() {
        let mut p = Pager::create(MemStorage::new(), MIN_PAGE_SIZE).unwrap();
        let a = p.allocate();
        p.write_page(a, b"x").unwrap();
        p.commit(a).unwrap();
        let b = p.allocate();
        p.write_page(b, b"y").unwrap(); // no commit

        let p = reopen(p).unwrap();
        assert_eq!(p.page_count(), 2);
        assert!(p.read_page(b).is_err());
    }

    #[test]
    fn detects_bit_rot_and_misplaced_pages() {
        let mut p = Pager::create(MemStorage::new(), MIN_PAGE_SIZE).unwrap();
        let a = p.allocate();
        let b = p.allocate();
        p.write_page(a, b"aaa").unwrap();
        p.write_page(b, b"bbb").unwrap();
        p.commit(a).unwrap();
        let ps = p.page_size() as u64;

        // Flip one bit in page a.
        let mut byte = [0u8];
        p.storage.read_at(a * ps + 1, &mut byte).unwrap();
        p.storage.write_at(a * ps + 1, &[byte[0] ^ 1]).unwrap();
        assert!(matches!(p.read_page(a), Err(Error::Corrupt(_))));

        // Copy page a's bytes, checksum and all, over page b.
        p.write_page(a, b"aaa").unwrap();
        let mut page = vec![0u8; ps as usize];
        p.storage.read_at(a * ps, &mut page).unwrap();
        p.storage.write_at(b * ps, &page).unwrap();
        assert!(matches!(p.read_page(b), Err(Error::Corrupt(_))));
    }

    #[test]
    fn torn_header_write_falls_back_to_previous_commit() {
        let mut p = Pager::create(MemStorage::new(), MIN_PAGE_SIZE).unwrap();
        let a = p.allocate();
        p.write_page(a, b"v1").unwrap();
        p.commit(a).unwrap(); // sequence 1, slot B
        let b = p.allocate();
        p.write_page(b, b"v2").unwrap();
        p.commit(b).unwrap(); // sequence 2, slot A

        // Tear slot A (the newest) as if the crash hit mid-write.
        p.storage.write_at(20, &[0xFF; 8]).unwrap();
        let p = reopen(p).unwrap();
        assert_eq!(p.header().sequence, 1);
        assert_eq!(p.header().root, a);
    }

    #[test]
    fn rejects_foreign_and_damaged_files() {
        assert!(matches!(
            Pager::open(MemStorage::new()),
            Err(Error::NotADatabase)
        ));
        assert!(matches!(
            Pager::open(MemStorage::from_vec(vec![0x42; 4096])),
            Err(Error::NotADatabase)
        ));

        let p = Pager::create(MemStorage::new(), MIN_PAGE_SIZE).unwrap();
        let mut bytes = p.storage.to_vec();
        bytes[20] ^= 1;
        bytes[SLOT_SIZE + 20] ^= 1;
        assert!(matches!(
            Pager::open(MemStorage::from_vec(bytes)),
            Err(Error::Corrupt(_))
        ));

        let mut future = empty_header().encode();
        future[8..12].copy_from_slice(&99u32.to_le_bytes());
        let crc = crc32fast::hash(&future[..HEADER_LEN - CHECKSUM_LEN]);
        future[HEADER_LEN - CHECKSUM_LEN..HEADER_LEN].copy_from_slice(&crc.to_le_bytes());
        let mut bytes = vec![0u8; MIN_PAGE_SIZE as usize];
        bytes[..SLOT_SIZE].copy_from_slice(&future);
        bytes[SLOT_SIZE..2 * SLOT_SIZE].copy_from_slice(&future);
        assert!(matches!(
            Pager::open(MemStorage::from_vec(bytes)),
            Err(Error::UnsupportedVersion(99))
        ));
    }

    #[test]
    fn rejects_bad_arguments() {
        assert!(Pager::create(MemStorage::new(), 3000).is_err());
        assert!(Pager::create(MemStorage::new(), 512).is_err());
        assert!(Pager::create(MemStorage::from_vec(vec![1]), MIN_PAGE_SIZE).is_err());
        let mut p = Pager::create(MemStorage::new(), MIN_PAGE_SIZE).unwrap();
        assert!(p.read_page(0).is_err(), "page 0 is the header");
        assert!(p.write_page(1, b"x").is_err(), "not allocated");
        let a = p.allocate();
        assert!(
            p.write_page(a, &vec![0; MIN_PAGE_SIZE as usize]).is_err(),
            "too large"
        );
        assert!(p.commit(5).is_err());
        assert!(p.free(0).is_err());
        p.free(a).unwrap();
        assert!(p.free(a).is_err(), "double free");
        assert!(p.commit(a).is_err(), "root is free");
    }

    #[test]
    fn freed_pages_wait_for_the_next_commit() {
        let mut p = Pager::create(MemStorage::new(), MIN_PAGE_SIZE).unwrap();
        let old = p.allocate();
        p.write_page(old, b"old root").unwrap();
        p.commit(old).unwrap();

        // Replacing the root: the old one must not be handed out again
        // before the commit that stops referencing it.
        p.free(old).unwrap();
        let new = p.allocate();
        assert_ne!(new, old, "a page the last commit uses was reused");
        p.write_page(new, b"new root").unwrap();
        p.commit(new).unwrap();

        // Now it is free, and the next allocation reuses it.
        assert!(p.is_free(old));
        assert_eq!(p.allocate(), old);
    }

    #[test]
    fn pages_allocated_and_freed_in_one_transaction_are_reused_at_once() {
        let mut p = Pager::create(MemStorage::new(), MIN_PAGE_SIZE).unwrap();
        let scratch = p.allocate();
        p.free(scratch).unwrap();
        assert_eq!(p.allocate(), scratch);
    }

    #[test]
    fn rollback_forgets_allocations_and_frees() {
        let mut p = Pager::create(MemStorage::new(), MIN_PAGE_SIZE).unwrap();
        let ids: Vec<_> = (0..4).map(|_| p.allocate()).collect();
        for &id in &ids {
            p.write_page(id, b"x").unwrap();
        }
        p.commit(ids[0]).unwrap();
        p.free(ids[2]).unwrap();
        p.free(ids[3]).unwrap();
        p.commit(ids[0]).unwrap(); // root ids[0]; some pages free, some hold the list
        let state = (p.page_count(), p.free_page_count());
        let free_before: Vec<_> = (1..p.page_count()).filter(|&id| p.is_free(id)).collect();
        assert!(!free_before.is_empty());

        p.free(ids[0]).unwrap();
        p.free(ids[1]).unwrap();
        for _ in 0..5 {
            p.allocate();
        }
        p.rollback();
        assert_eq!((p.page_count(), p.free_page_count()), state);
        let free_after: Vec<_> = (1..p.page_count()).filter(|&id| p.is_free(id)).collect();
        assert_eq!(free_after, free_before);
        assert!(!p.is_free(ids[0]) && !p.is_free(ids[1]));
    }

    #[test]
    fn free_list_survives_reopen_across_many_pages() {
        let mut p = Pager::create(MemStorage::new(), MIN_PAGE_SIZE).unwrap();
        let n = 3 * p.freelist_capacity() + 5; // forces a chain of several pages
        let ids: Vec<_> = (0..n).map(|_| p.allocate()).collect();
        for &id in &ids {
            p.write_page(id, b"data").unwrap();
        }
        p.commit(ids[0]).unwrap();
        for &id in &ids[1..] {
            p.free(id).unwrap();
        }
        p.commit(ids[0]).unwrap();
        let (pages, free, chain) = (p.page_count(), p.free_page_count(), p.freelist_page_count());
        assert!(chain >= 3);
        assert_eq!(pages as usize, 1 + 1 + free + chain, "no page is leaked");

        let mut p = reopen(p).unwrap();
        assert_eq!(p.free_page_count(), free);
        assert_eq!(p.freelist_page_count(), chain);
        // Every free page is handed out before the file grows.
        for _ in 0..free {
            assert!(p.allocate() < pages);
        }
        assert_eq!(p.allocate(), pages);
    }

    #[test]
    fn the_file_stops_growing_under_steady_churn() {
        let mut p = Pager::create(MemStorage::new(), MIN_PAGE_SIZE).unwrap();
        let mut live: Vec<PageId> = Vec::new();
        let mut sizes = Vec::new();
        for round in 0..50u8 {
            let fresh: Vec<_> = (0..10).map(|_| p.allocate()).collect();
            for &id in &fresh {
                p.write_page(id, &[round]).unwrap();
            }
            for id in live.drain(..) {
                p.free(id).unwrap();
            }
            p.commit(fresh[0]).unwrap();
            live = fresh;
            sizes.push(p.page_count());
        }
        assert_eq!(sizes[49], sizes[10], "page count must reach a steady state");
        assert!(
            sizes[49] <= 1 + 2 * 10 + 2,
            "two generations plus free list"
        );
    }

    #[test]
    fn rejects_damaged_free_lists() {
        let mut p = Pager::create(MemStorage::new(), MIN_PAGE_SIZE).unwrap();
        let ids: Vec<_> = (0..4).map(|_| p.allocate()).collect();
        for &id in &ids {
            p.write_page(id, b"x").unwrap();
        }
        p.commit(ids[0]).unwrap();
        p.free(ids[1]).unwrap();
        p.free(ids[2]).unwrap();
        p.commit(ids[0]).unwrap();
        let head = p.header().freelist;
        assert_ne!(head, 0);

        // Rewrite the chain page with valid checksums but bad contents.
        let tamper = |ids: &[u64], next: u64| {
            let p = reopen_ref(&p);
            let mut page = vec![0u8; p.payload_size()];
            page[0..8].copy_from_slice(&next.to_le_bytes());
            page[8..12].copy_from_slice(&(ids.len() as u32).to_le_bytes());
            for (i, id) in ids.iter().enumerate() {
                page[12 + 8 * i..20 + 8 * i].copy_from_slice(&id.to_le_bytes());
            }
            p.write_page(head, &page).unwrap();
            Pager::open(MemStorage::from_vec(p.storage.to_vec()))
        };
        assert!(
            tamper(&[ids[1], ids[2]], 0).is_ok(),
            "the untouched list is valid"
        );
        for (bad, next) in [
            (vec![ids[1], ids[1]], 0),    // duplicate
            (vec![ids[0], ids[2]], 0),    // the root
            (vec![ids[1], 999], 0),       // out of range
            (vec![ids[1], head], 0),      // its own page
            (vec![ids[1]], 0),            // count disagrees with the header
            (vec![ids[1], ids[2]], head), // cycle
        ] {
            assert!(
                matches!(tamper(&bad, next), Err(Error::Corrupt(_))),
                "{bad:?} next={next} should be rejected"
            );
        }
    }

    fn reopen_ref(p: &Pager<MemStorage>) -> Pager<MemStorage> {
        Pager::open(MemStorage::from_vec(p.storage.to_vec())).unwrap()
    }
}
