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
//! **Pages are never overwritten in place** by a commit (copy-on-write is
//! the tree's job): a commit writes only pages the previous commit does not
//! use, so the previous header always points at intact data.
//!
//! # Commits
//!
//! A commit writes its pages and units, then a **manifest**, then the header,
//! and syncs once ([`CommitSyncs::One`], the default). The manifest is a
//! chain of pages, `[next: u64][count: u32][count × entry]`, each entry
//! `[page id: u64][offset: u32][length: u32][hash: u128]`: every page and
//! run of units the commit wrote and uses, with an XXH3-128 hash of the bytes
//! written. The header points at the chain and holds a hash of its pages.
//!
//! A crash during the sync can leave the new header on disk without some of
//! its pages. A page that missed its write still holds older contents with
//! a valid checksum, which is why the manifest carries a hash of the new
//! ones. Opening checks the newest commit against its manifest. If any of
//! it is missing, it uses the other header slot instead: the commit before,
//! which was durable before this one started, and whose pages this one left
//! alone. The log still holds every transaction since then, since it is
//! reset only after a checkpoint's commit returns. Opening then syncs, so
//! that a commit found only in the OS cache is durable before the next one
//! builds on it.
//!
//! The manifest lists only what the commit uses: a page or unit freed again
//! before the commit may be overwritten by the next one, and must not make
//! this one fail its check after a crash in that one. The manifest's pages
//! are freed by the next commit, like the free list's.
//!
//! [`CommitSyncs::Two`] syncs the pages before writing the header, then
//! syncs again, and writes no manifest: the header never lands before its
//! pages, so opening checks nothing. It is for files whose crashes an
//! attacker could shape, since XXH3 is not a cryptographic hash.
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
//! Pages freed while snapshots may still read them wait in **limbo** until
//! [`Pager::reclaim`] says no such reader is left (see `free_deferred`).
//!
//! # Units
//!
//! The tails of large values are packed into **unit pages**: pages split into
//! 512-byte units, each tail taking one run of units, or two runs when that
//! fills leftover units ([`Pager::allocate_units`]). Unit pages carry no page
//! checksum; the value's owner keeps a checksum of its bytes.
//!
//! - New units are written in place, into units the last commit does not
//!   use, with a write that covers only those units. Units are 512-byte
//!   aligned, so the write never shares a disk sector with live data: the
//!   same assumption the two header slots make.
//! - Freed units follow the rules of freed pages: pending until the next
//!   commit, in limbo while readers may read them. A unit page whose last
//!   unit is freed is freed as a page.
//! - Which units are live is recorded in the **unit table**: for every page,
//!   a bitmask of its live units (`units per page / 8` bytes, at least 1),
//!   stored densely by page id in table pages. A chain of directory pages,
//!   `[next: u64][count: u32][count × table page id: u64]`, lists the table
//!   pages by index (0 for a table page with no unit page), and the header
//!   points at it. A commit rewrites only the table pages that changed,
//!   copy-on-write, and then the directory.
//!
//! All integers are little-endian.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use xxhash_rust::xxh3::{Xxh3, xxh3_128};

use crate::error::{Error, Result};
use crate::storage::vfs::Storage;

/// Identifies a page. Page 0 is the header page, so 0 doubles as "none".
pub type PageId = u64;

pub const MAGIC: [u8; 8] = *b"ringdb\0\x1a";
/// Version 3 added the commit manifest.
pub const FORMAT_VERSION: u32 = 3;
pub const DEFAULT_PAGE_SIZE: u32 = 4096;
pub const MIN_PAGE_SIZE: u32 = 1024;
pub const MAX_PAGE_SIZE: u32 = 64 * 1024;

const SLOT_SIZE: usize = 512;
const HEADER_LEN: usize = 128;
const CHECKSUM_LEN: usize = 4;
/// `next` and `count` at the start of each free-list page.
const FREELIST_PAGE_HEADER: usize = 12;
/// Size of the units that unit pages are split into.
pub const UNIT_SIZE: usize = 512;
/// The most bytes [`Pager::write_pages`] writes in one call.
const WRITE_RUN_BYTES: usize = 1 << 20;
/// A manifest entry: page id, offset, length, 128-bit hash.
const MANIFEST_ENTRY: usize = 32;

/// How a commit makes itself durable.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CommitSyncs {
    /// Write the pages, a manifest of their hashes and the header, then sync
    /// once. Opening checks the newest commit against its manifest, and
    /// falls back to the commit before it if anything is missing.
    #[default]
    One,
    /// Write the pages, sync, then write the header and sync again: the
    /// header never lands before its pages, so nothing needs checking. For
    /// files whose crashes an attacker could shape, since the manifest's
    /// hash is not cryptographic.
    Two,
}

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
    /// First page of the unit table's directory chain, or 0 if no page
    /// holds units.
    pub units: PageId,
    /// First page of the commit's manifest chain, or 0 if the commit has
    /// none (see "Commits").
    pub manifest: PageId,
    /// Hash of the manifest pages' payloads, in chain order.
    pub manifest_hash: u128,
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
        b[72..80].copy_from_slice(&self.units.to_le_bytes());
        b[80..88].copy_from_slice(&self.manifest.to_le_bytes());
        b[88..104].copy_from_slice(&self.manifest_hash.to_le_bytes());
        // 104..124 reserved, zero.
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
            units: u64_at(72),
            manifest: u64_at(80),
            manifest_hash: u128::from_le_bytes(b[88..104].try_into().unwrap()),
        };
        let sane = valid_page_size(h.page_size)
            // The next commit adds one; a real database never gets here.
            && h.sequence < u64::MAX
            && h.page_count >= 1
            && h.root < h.page_count
            && h.freelist < h.page_count
            && h.free_count < h.page_count
            && h.units < h.page_count
            && h.manifest < h.page_count
            // A free-list chain may hold no entries: when the only free
            // page becomes the chain's own page, nothing is left to list.
            && (h.freelist != 0 || h.free_count == 0);
        if sane {
            SlotState::Valid(h)
        } else {
            SlotState::Insane(h.sequence)
        }
    }
}

enum SlotState {
    NoMagic,
    /// Torn or damaged: the checksum does not match.
    Invalid,
    /// The checksum matches but the contents are impossible. A torn write
    /// cannot do that, only a bug or deliberate tampering, so this is never
    /// silently skipped in favor of an older commit.
    Insane(u64),
    Unsupported(u32),
    Valid(Header),
}

/// Turns arbitrary bytes into a database file a fuzzer can explore: pages of
/// the smallest size, header slots with the magic, version and page size,
/// fields in range, and every checksum recomputed, so the fuzzer reaches
/// what lies behind them. A real database file of that page size comes out
/// unchanged, except for unit pages whose last units are in use.
pub(crate) fn fuzz_fix_file(file: &mut Vec<u8>) {
    let ps = MIN_PAGE_SIZE as usize;
    let pages = file.len().div_ceil(ps).max(1);
    file.resize(pages * ps, 0);
    let pages = pages as u64;
    for slot in 0..2 {
        let b = &mut file[slot * SLOT_SIZE..(slot + 1) * SLOT_SIZE];
        b[0..8].copy_from_slice(&MAGIC);
        b[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        b[12..16].copy_from_slice(&MIN_PAGE_SIZE.to_le_bytes());
        b[24..32].copy_from_slice(&pages.to_le_bytes());
        for at in [32, 40, 48, 72, 80] {
            let v = u64::from_le_bytes(b[at..at + 8].try_into().unwrap()) % pages;
            b[at..at + 8].copy_from_slice(&v.to_le_bytes());
        }
        let crc = crc32fast::hash(&b[..HEADER_LEN - CHECKSUM_LEN]);
        b[HEADER_LEN - CHECKSUM_LEN..HEADER_LEN].copy_from_slice(&crc.to_le_bytes());
    }
    for id in 1..pages {
        let page = &mut file[id as usize * ps..(id as usize + 1) * ps];
        let (body, crc) = page.split_at_mut(ps - CHECKSUM_LEN);
        crc.copy_from_slice(
            &PageIo::<crate::storage::vfs::MemStorage>::page_crc(id, body).to_le_bytes(),
        );
    }
}

/// Checks that the pages and units a commit wrote are on disk as written,
/// against its manifest. Returns the manifest's pages. Fails with
/// [`Error::Corrupt`] if anything is missing.
fn verify_commit<S: Storage>(storage: &S, h: &Header) -> Result<Vec<PageId>> {
    if h.manifest == 0 {
        return Ok(Vec::new());
    }
    let page_size = h.page_size as usize;
    if storage.size()? < h.page_count * page_size as u64 {
        return Err(corrupt("file is shorter than the newest commit"));
    }
    let io = PageIo {
        storage,
        page_size,
        poisoned: AtomicBool::new(false),
    };
    let capacity = (io.payload_size() - FREELIST_PAGE_HEADER) / MANIFEST_ENTRY;
    let mut hash = Xxh3::new();
    let mut pages = Vec::new();
    let mut entries = Vec::new();
    let mut next = h.manifest;
    while next != 0 {
        if next >= h.page_count || pages.len() as u64 >= h.page_count {
            return Err(corrupt("manifest chain is out of range or cyclic"));
        }
        let page = io.read_page(next)?;
        hash.update(&page);
        pages.push(next);
        let count = u32::from_le_bytes(page[8..12].try_into().unwrap()) as usize;
        if count > capacity {
            return Err(corrupt(format!("manifest page {next} is overfull")));
        }
        for e in page[FREELIST_PAGE_HEADER..]
            .chunks_exact(MANIFEST_ENTRY)
            .take(count)
        {
            let id = u64::from_le_bytes(e[0..8].try_into().unwrap());
            let offset = u32::from_le_bytes(e[8..12].try_into().unwrap());
            let len = u32::from_le_bytes(e[12..16].try_into().unwrap());
            let want = u128::from_le_bytes(e[16..32].try_into().unwrap());
            entries.push((id, offset, len, want));
        }
        next = u64::from_le_bytes(page[0..8].try_into().unwrap());
    }
    if hash.digest128() != h.manifest_hash {
        return Err(corrupt("the manifest does not match its header"));
    }
    let mut buf = vec![0u8; page_size];
    for (id, offset, len, want) in entries {
        // In u64: a damaged entry must not wrap a 32-bit usize.
        if id == 0 || id >= h.page_count || offset as u64 + len as u64 > page_size as u64 {
            return Err(corrupt(format!(
                "manifest entry for page {id} is out of range"
            )));
        }
        let data = &mut buf[..len as usize];
        storage.read_at(id * page_size as u64 + offset as u64, data)?;
        if xxh3_128(data) != want {
            return Err(corrupt(format!("page {id} of the last commit is missing")));
        }
    }
    Ok(pages)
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
    io: Arc<PageIo<S>>,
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
    /// Freed pages that a reader may still be using, by id: the epoch tag
    /// from [`Pager::free_deferred`], and whether the page was freed since
    /// the last commit. A commit records them as free (no reader survives a
    /// reopen), but they are only handed out after [`Pager::reclaim`].
    limbo: BTreeMap<PageId, (u64, bool)>,
    /// Pages holding units, as of the transaction so far.
    units: BTreeMap<PageId, UnitPage>,
    /// Unit pages with available units, by their longest run of them.
    unit_room: BTreeSet<(u32, PageId)>,
    /// Unit pages holding limbo units.
    unit_limbo: BTreeSet<PageId>,
    /// Each unit page as it was before this transaction first changed it
    /// (`None`: not a unit page then).
    unit_undo: BTreeMap<PageId, Option<UnitPage>>,
    /// The committed unit table: its page for each index, 0 for none.
    unit_table: Vec<PageId>,
    /// The pages holding the committed unit directory, in chain order.
    unit_dir_pages: Vec<PageId>,
    /// The pages holding the committed manifest, in chain order.
    manifest_pages: Vec<PageId>,
    /// What was written since the last commit, for the next manifest: by
    /// page and offset, the length and hash.
    written: Mutex<BTreeMap<(PageId, u32), (u32, u128)>>,
    commit_syncs: CommitSyncs,
}

/// The units of one unit page, as bitmasks (bit `i` is unit `i`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct UnitPage {
    /// Units holding data.
    live: u128,
    /// Units freed since the last commit that it still references.
    pending: u128,
    /// Units allocated since the last commit.
    allocated: u128,
    /// Freed units a reader may still read: their mask, epoch tag, and
    /// whether they were freed since the last commit.
    limbo: Vec<(u128, u64, bool)>,
}

impl UnitPage {
    /// Units that may be written now.
    fn available(&self, all: u128) -> u128 {
        let limbo = self.limbo.iter().fold(0, |m, l| m | l.0);
        all & !self.live & !self.pending & !limbo
    }
}

/// A run of units in one unit page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnitRun {
    pub page: PageId,
    pub unit: u32,
    pub units: u32,
}

impl UnitRun {
    fn mask(&self) -> u128 {
        unit_mask(self.unit, self.units)
    }
}

/// Bits `first..first + n`.
fn unit_mask(first: u32, n: u32) -> u128 {
    let ones = if n >= 128 {
        u128::MAX
    } else {
        (1u128 << n) - 1
    };
    ones << first
}

/// The first run of `n` set bits in `mask`.
fn find_run(mask: u128, n: u32) -> Option<u32> {
    (0..=128u32.saturating_sub(n)).find(|&i| mask & unit_mask(i, n) == unit_mask(i, n))
}

/// The length of the longest run of set bits in `mask`.
fn longest_run(mut mask: u128) -> u32 {
    let mut best = 0;
    while mask != 0 {
        mask &= mask << 1;
        best += 1;
    }
    best
}

/// Reading and writing pages: the part of a [`Pager`] that readers share.
/// Reads do not check the page count, which only the pager knows; they check
/// each page's checksum, which covers its id.
pub struct PageIo<S: Storage> {
    storage: S,
    page_size: usize,
    poisoned: AtomicBool,
}

impl<S: Storage> PageIo<S> {
    pub fn storage(&self) -> &S {
        &self.storage
    }

    pub fn page_size(&self) -> usize {
        self.page_size
    }

    /// Bytes available to callers in each page.
    pub fn payload_size(&self) -> usize {
        self.page_size - CHECKSUM_LEN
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

    fn page_crc(id: PageId, payload: &[u8]) -> u32 {
        let mut h = crc32fast::Hasher::new();
        h.update(&id.to_le_bytes());
        h.update(payload);
        h.finalize()
    }

    /// Fills `page` (one page long) with `payload`, zero padding and the
    /// checksum.
    fn encode_page(&self, id: PageId, payload: &[u8], page: &mut [u8]) -> Result<()> {
        if payload.len() > self.payload_size() {
            return Err(Error::InvalidArgument("payload larger than a page"));
        }
        page[..payload.len()].copy_from_slice(payload);
        page[payload.len()..].fill(0);
        let (body, crc) = page.split_at_mut(self.payload_size());
        crc.copy_from_slice(&Self::page_crc(id, body).to_le_bytes());
        Ok(())
    }

    /// Writes pages with one call per run of consecutive ids, of at most
    /// [`WRITE_RUN_BYTES`]. Pages in increasing id order form the longest
    /// runs. `record` sees each page as written.
    fn write_pages<'a>(
        &self,
        pages: impl IntoIterator<Item = (PageId, &'a [u8])>,
        record: &mut dyn FnMut(PageId, &[u8]),
    ) -> Result<()> {
        self.check_poisoned()?;
        let per_run = (WRITE_RUN_BYTES / self.page_size).max(1);
        let mut run: Vec<u8> = Vec::new();
        let mut first = 0;
        for (id, payload) in pages {
            let count = run.len() / self.page_size;
            if count > 0 && (id != first + count as u64 || count == per_run) {
                self.write_run(first, &run)?;
                run.clear();
            }
            if run.is_empty() {
                first = id;
            }
            let at = run.len();
            run.resize(at + self.page_size, 0);
            self.encode_page(id, payload, &mut run[at..])?;
            record(id, &run[at..]);
        }
        if !run.is_empty() {
            self.write_run(first, &run)?;
        }
        Ok(())
    }

    /// Writes the pages laid out in `pages`, one page size each, to `ids`.
    /// Each page holds its payload, padded; the checksum is filled in here.
    /// One write call per run of consecutive ids.
    fn write_laid_out(
        &self,
        ids: &[PageId],
        pages: &mut [u8],
        record: &mut dyn FnMut(PageId, &[u8]),
    ) -> Result<()> {
        self.check_poisoned()?;
        if pages.len() != ids.len() * self.page_size {
            return Err(Error::InvalidArgument("one page per id"));
        }
        let payload = self.payload_size();
        for (&id, page) in ids.iter().zip(pages.chunks_exact_mut(self.page_size)) {
            let (body, crc) = page.split_at_mut(payload);
            crc.copy_from_slice(&Self::page_crc(id, body).to_le_bytes());
            record(id, page);
        }
        let mut start = 0;
        for end in 1..=ids.len() {
            if end == ids.len() || ids[end] != ids[end - 1] + 1 {
                let run = &pages[start * self.page_size..end * self.page_size];
                self.write_run(ids[start], run)?;
                start = end;
            }
        }
        Ok(())
    }

    /// Writes whole, encoded pages starting at page `first`.
    fn write_run(&self, first: PageId, pages: &[u8]) -> Result<()> {
        self.mutate(|s| s.write_at(first * self.page_size as u64, pages))
    }

    fn unit_offset(&self, id: PageId, unit: u32) -> u64 {
        id * self.page_size as u64 + (unit as usize * UNIT_SIZE) as u64
    }

    fn write_units(&self, id: PageId, unit: u32, data: &[u8]) -> Result<()> {
        self.check_poisoned()?;
        self.mutate(|s| s.write_at(self.unit_offset(id, unit), data))
    }

    /// Reads `len` bytes from the units of page `id`, starting at `unit`.
    /// Units carry no checksum: their owner keeps one.
    pub fn read_units(&self, id: PageId, unit: u32, len: usize) -> Result<Vec<u8>> {
        self.check_poisoned()?;
        if id == 0 || unit as usize * UNIT_SIZE + len > self.page_size {
            return Err(corrupt(format!(
                "units {unit}+{len} B of page {id} are out of range"
            )));
        }
        let offset = id
            .checked_mul(self.page_size as u64)
            .ok_or_else(|| corrupt(format!("page {id} is out of range")))?
            + (unit as usize * UNIT_SIZE) as u64;
        let mut data = vec![0u8; len];
        self.storage.read_at(offset, &mut data)?;
        Ok(data)
    }

    /// Reads page `id` and verifies its checksum. Returns the payload.
    pub fn read_page(&self, id: PageId) -> Result<Vec<u8>> {
        self.check_poisoned()?;
        if id == 0 {
            return Err(Error::InvalidArgument("page 0 is the header"));
        }
        // A damaged reference may hold any id, so the offset may not fit.
        let offset = id
            .checked_mul(self.page_size as u64)
            .ok_or_else(|| corrupt(format!("page {id} is out of range")))?;
        let mut page = vec![0u8; self.page_size];
        self.storage.read_at(offset, &mut page)?;
        let stored = u32::from_le_bytes(page[self.payload_size()..].try_into().unwrap());
        page.truncate(self.payload_size());
        if Self::page_crc(id, &page) != stored {
            return Err(corrupt(format!("checksum mismatch on page {id}")));
        }
        Ok(page)
    }
}

impl<S: Storage> Pager<S> {
    fn new(storage: S, header: Header) -> Self {
        Pager {
            io: Arc::new(PageIo {
                storage,
                page_size: header.page_size as usize,
                poisoned: AtomicBool::new(false),
            }),
            page_count: header.page_count,
            header,
            committed_free: BTreeSet::new(),
            free: BTreeSet::new(),
            pending: BTreeSet::new(),
            allocated: BTreeSet::new(),
            freelist_pages: Vec::new(),
            limbo: BTreeMap::new(),
            units: BTreeMap::new(),
            unit_room: BTreeSet::new(),
            unit_limbo: BTreeSet::new(),
            unit_undo: BTreeMap::new(),
            unit_table: Vec::new(),
            unit_dir_pages: Vec::new(),
            manifest_pages: Vec::new(),
            written: Mutex::default(),
            commit_syncs: CommitSyncs::default(),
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
            units: 0,
            manifest: 0,
            manifest_hash: 0,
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

        let mut valid: Vec<Header> = slots
            .iter()
            .filter_map(|s| match s {
                SlotState::Valid(h) => Some(*h),
                _ => None,
            })
            .collect();
        valid.sort_by_key(|h| std::cmp::Reverse(h.sequence));
        let newest = valid.first().copied();
        let insane = slots.iter().find_map(|s| match s {
            SlotState::Insane(seq) => Some(*seq),
            _ => None,
        });
        if let Some(seq) = insane
            && newest.is_none_or(|h| seq > h.sequence)
        {
            return Err(corrupt(format!(
                "header {seq} has a valid checksum but impossible contents"
            )));
        }
        if newest.is_none() {
            {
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
        }
        // A commit made with one sync may have lost pages its header points
        // at. The other slot then holds the commit before it, which was
        // durable before this one began, and whose pages it left alone.
        let mut chosen = None;
        for (i, header) in valid.iter().enumerate() {
            match verify_commit(&storage, header) {
                Ok(manifest_pages) => {
                    chosen = Some((*header, manifest_pages));
                    break;
                }
                Err(Error::Corrupt(_)) if i == 0 && valid.len() > 1 => continue,
                Err(e) => return Err(e),
            }
        }
        let (header, manifest_pages) = chosen.expect("a header verifies, or open failed");

        let needed = header.page_count * header.page_size as u64;
        if storage.size()? < needed {
            return Err(corrupt(format!(
                "file is shorter than its header claims ({needed} bytes)"
            )));
        }
        // Pages past page_count belong to a commit that never finished; they
        // are simply overwritten by later allocations.
        let mut pager = Pager::new(storage, header);
        pager.manifest_pages = manifest_pages;
        pager.load_freelist()?;
        pager.load_units()?;
        if header.manifest != 0 {
            // The commit may sit in the OS cache only. Make it durable before
            // the next commit builds on it, or a crash in that one could
            // leave neither to fall back to.
            pager.mutate(|s| s.sync())?;
        }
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

    /// Reads and validates the committed unit table.
    fn load_units(&mut self) -> Result<()> {
        let h = self.header;
        let all = self.all_units();
        let (dir_pages, table) = self.read_id_chain(h.units, "unit directory")?;
        let entries = self.unit_table_entries();
        let mask_bytes = self.unit_mask_bytes();
        let mut meta: BTreeSet<PageId> = dir_pages.iter().copied().collect();
        meta.extend(&self.freelist_pages);
        for &id in table.iter().filter(|&&id| id != 0) {
            if id >= h.page_count || self.is_free(id) || !meta.insert(id) {
                return Err(corrupt(format!("unit table page {id} is invalid")));
            }
        }
        for (i, &table_page) in table.iter().enumerate() {
            if table_page == 0 {
                continue;
            }
            let page = self.read_page(table_page)?;
            for (j, raw) in page.chunks_exact(mask_bytes).take(entries).enumerate() {
                let mut bytes = [0u8; 16];
                bytes[..mask_bytes].copy_from_slice(raw);
                let live = u128::from_le_bytes(bytes);
                if live == 0 {
                    continue;
                }
                let id = (i * entries + j) as PageId;
                if live & !all != 0
                    || id == 0
                    || id >= h.page_count
                    || id == h.root
                    || self.is_free(id)
                    || meta.contains(&id)
                {
                    return Err(corrupt(format!("unit page {id} is invalid")));
                }
                self.units.insert(
                    id,
                    UnitPage {
                        live,
                        ..UnitPage::default()
                    },
                );
            }
        }
        let ids: Vec<PageId> = self.units.keys().copied().collect();
        for id in ids {
            self.index_unit_page(id);
        }
        self.unit_table = table;
        self.unit_dir_pages = dir_pages;
        Ok(())
    }

    /// Reads a chain of `[next][count][count × id]` pages. Returns its pages
    /// and the ids it lists, in order.
    fn read_id_chain(&self, first: PageId, what: &str) -> Result<(Vec<PageId>, Vec<PageId>)> {
        let mut chain = Vec::new();
        let mut ids = Vec::new();
        let mut next = first;
        while next != 0 {
            if next >= self.header.page_count || chain.contains(&next) || self.is_free(next) {
                return Err(corrupt(format!("{what} page {next} is invalid")));
            }
            let page = self.read_page(next)?;
            let count = u32::from_le_bytes(page[8..12].try_into().unwrap()) as usize;
            if count > self.freelist_capacity() {
                return Err(corrupt(format!("{what} page {next} is overfull")));
            }
            for raw in page[FREELIST_PAGE_HEADER..][..count * 8].chunks_exact(8) {
                ids.push(u64::from_le_bytes(raw.try_into().unwrap()));
            }
            chain.push(next);
            next = u64::from_le_bytes(page[0..8].try_into().unwrap());
        }
        Ok((chain, ids))
    }

    pub fn header(&self) -> &Header {
        &self.header
    }

    /// Units in each unit page.
    pub fn units_per_page(&self) -> u32 {
        (self.page_size() / UNIT_SIZE) as u32
    }

    fn all_units(&self) -> u128 {
        unit_mask(0, self.units_per_page())
    }

    fn unit_mask_bytes(&self) -> usize {
        (self.units_per_page() as usize / 8).max(1)
    }

    /// Pages whose masks fit in one unit table page.
    fn unit_table_entries(&self) -> usize {
        self.payload_size() / self.unit_mask_bytes()
    }

    /// The live units of every unit page, as bitmasks.
    pub fn unit_pages(&self) -> impl Iterator<Item = (PageId, u128)> + '_ {
        self.units.iter().map(|(&id, p)| (id, p.live))
    }

    /// Pages holding the committed manifest.
    pub fn manifest_page_count(&self) -> usize {
        self.manifest_pages.len()
    }

    /// Pages holding metadata: the free list, the unit table and its
    /// directory, and the manifest.
    pub fn meta_page_count(&self) -> usize {
        self.freelist_pages.len()
            + self.unit_table.iter().filter(|&&id| id != 0).count()
            + self.unit_dir_pages.len()
            + self.manifest_pages.len()
    }

    /// Records a unit page's new state, saving its state from before this
    /// transaction first if needed. `None` makes it an ordinary page.
    fn set_unit_page(&mut self, id: PageId, page: Option<UnitPage>) {
        if !self.unit_undo.contains_key(&id) {
            let before = self.units.get(&id).cloned();
            self.unit_undo.insert(id, before);
        }
        self.put_unit_page(id, page);
    }

    fn put_unit_page(&mut self, id: PageId, page: Option<UnitPage>) {
        self.unindex_unit_page(id);
        match page {
            Some(page) => {
                self.units.insert(id, page);
                self.index_unit_page(id);
            }
            None => {
                self.units.remove(&id);
            }
        }
    }

    fn index_unit_page(&mut self, id: PageId) {
        let all = self.all_units();
        let page = &self.units[&id];
        let run = longest_run(page.available(all));
        if run > 0 {
            self.unit_room.insert((run, id));
        }
        if !page.limbo.is_empty() {
            self.unit_limbo.insert(id);
        }
    }

    fn unindex_unit_page(&mut self, id: PageId) {
        let all = self.all_units();
        if let Some(page) = self.units.get(&id) {
            self.unit_room
                .remove(&(longest_run(page.available(all)), id));
        }
        self.unit_limbo.remove(&id);
    }

    /// Takes `n` units (1 to a page's worth) that are safe to write: one run
    /// in the unit page whose longest free run fits best, or else two runs,
    /// the first filling the longest free run anywhere, so that leftover
    /// units get used. New unit pages are taken only when no unit is free.
    pub fn allocate_units(&mut self, n: u32) -> Vec<UnitRun> {
        assert!((1..=self.units_per_page()).contains(&n), "{n} units");
        if self.unit_room.range((n, 0)..).next().is_none()
            && let Some(&(longest, _)) = self.unit_room.last()
        {
            let first = self.allocate_run(longest);
            return vec![first, self.allocate_run(n - longest)];
        }
        vec![self.allocate_run(n)]
    }

    /// Takes one run of `n` units: best fit, else in a new unit page.
    fn allocate_run(&mut self, n: u32) -> UnitRun {
        let all = self.all_units();
        let (page, mut state) = match self.unit_room.range((n, 0)..).next() {
            Some(&(_, id)) => (id, self.units[&id].clone()),
            None => (self.allocate(), UnitPage::default()),
        };
        let unit = find_run(state.available(all), n).expect("indexed by its longest run");
        let run = UnitRun {
            page,
            unit,
            units: n,
        };
        state.live |= run.mask();
        state.allocated |= run.mask();
        self.set_unit_page(page, Some(state));
        run
    }

    /// Writes `data` (at most `run.units` units) to a run allocated since the
    /// last commit. Only those units' bytes are written.
    pub fn write_units(&self, run: UnitRun, data: &[u8]) -> Result<()> {
        let ours = data.len() <= run.units as usize * UNIT_SIZE
            && run.unit + run.units <= self.units_per_page()
            && self
                .units
                .get(&run.page)
                .is_some_and(|p| p.allocated & run.mask() == run.mask());
        if !ours {
            return Err(Error::InvalidArgument(
                "units were not allocated in this transaction",
            ));
        }
        self.io.write_units(run.page, run.unit, data)?;
        self.record(run.page, run.unit * UNIT_SIZE as u32, data);
        Ok(())
    }

    /// Releases a run of units that readers may still be using: like
    /// [`Pager::free_deferred`] for pages. Freeing a page's last live unit
    /// frees the page.
    pub fn free_units_deferred(&mut self, run: UnitRun, epoch: u64) -> Result<()> {
        self.check_poisoned()?;
        let id = run.page;
        if run.units == 0 || run.unit + run.units > self.units_per_page() {
            return Err(Error::InvalidArgument("units out of range"));
        }
        let bits = run.mask();
        let Some(mut page) = self.units.get(&id).cloned() else {
            return Err(Error::InvalidArgument("not a unit page"));
        };
        if page.live & bits != bits {
            return Err(Error::InvalidArgument("units are not live"));
        }
        page.live &= !bits;
        page.limbo.push((bits, epoch, true));
        if page.live == 0 {
            // The page as a whole now waits like any freed page; its limbo
            // units go with it.
            self.set_unit_page(id, None);
            self.free_deferred(id, epoch)
        } else {
            self.set_unit_page(id, Some(page));
            Ok(())
        }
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

    /// Pages that are free now, will be after the next commit, or wait in
    /// limbo for readers to finish.
    pub fn free_page_count(&self) -> usize {
        self.free.len() + self.pending.len() + self.limbo.len()
    }

    /// True if `id` is free now, will be after the next commit, or waits in
    /// limbo for readers to finish.
    pub fn is_free(&self, id: PageId) -> bool {
        self.free.contains(&id) || self.pending.contains(&id) || self.limbo.contains_key(&id)
    }

    /// True if `id` was freed but may still be read by a reader.
    pub fn in_limbo(&self, id: PageId) -> bool {
        self.limbo.contains_key(&id)
    }

    /// Pages used to store the committed free list.
    pub fn freelist_page_count(&self) -> usize {
        self.freelist_pages.len()
    }

    pub fn storage(&self) -> &S {
        &self.io.storage
    }

    /// Page I/O, to share with readers.
    pub fn io(&self) -> &Arc<PageIo<S>> {
        &self.io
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
        if self.units.contains_key(&id) {
            return Err(Error::InvalidArgument("page holds units"));
        }
        if self.allocated.remove(&id) {
            self.free.insert(id);
        } else {
            self.pending.insert(id);
        }
        Ok(())
    }

    /// Releases a page that readers may still be using. It waits in limbo,
    /// tagged with `epoch`, until [`Pager::reclaim`] is told that no reader
    /// older than that epoch remains.
    pub fn free_deferred(&mut self, id: PageId, epoch: u64) -> Result<()> {
        self.check_poisoned()?;
        self.check_id(id)?;
        if self.is_free(id) {
            return Err(Error::InvalidArgument("page is already free"));
        }
        if self.freelist_pages.contains(&id) {
            return Err(Error::InvalidArgument("page belongs to the free list"));
        }
        if self.units.contains_key(&id) {
            return Err(Error::InvalidArgument("page holds units"));
        }
        self.limbo.insert(id, (epoch, true));
        Ok(())
    }

    /// Releases the limbo pages tagged `<= oldest_reader` (pass `u64::MAX`
    /// when there are no readers), as [`Pager::free`] would. Returns them,
    /// so that caches can drop them.
    pub fn reclaim(&mut self, oldest_reader: u64) -> Vec<PageId> {
        let ready: Vec<(PageId, bool)> = self
            .limbo
            .iter()
            .filter(|(_, (tag, _))| *tag <= oldest_reader)
            .map(|(&id, &(_, since_commit))| (id, since_commit))
            .collect();
        for &(id, since_commit) in &ready {
            self.limbo.remove(&id);
            if !since_commit {
                // An earlier commit already recorded it as free.
                self.free.insert(id);
            } else if self.allocated.remove(&id) {
                self.free.insert(id);
            } else {
                self.pending.insert(id);
            }
        }
        let waiting: Vec<PageId> = self.unit_limbo.iter().copied().collect();
        for id in waiting {
            let mut page = self.units[&id].clone();
            if page.limbo.iter().all(|l| l.1 > oldest_reader) {
                continue;
            }
            let (released, kept) = page.limbo.into_iter().partition(|l| l.1 <= oldest_reader);
            page.limbo = kept;
            for (bits, _, since_commit) in released {
                if !since_commit {
                    // Free as of the last commit already.
                } else if page.allocated & bits == bits {
                    page.allocated &= !bits;
                } else {
                    page.pending |= bits;
                }
            }
            self.set_unit_page(id, Some(page));
        }
        ready.into_iter().map(|(id, _)| id).collect()
    }

    /// Forgets every allocation and free since the last commit. Pages written
    /// since then keep their bytes, but nothing references them.
    pub fn rollback(&mut self) {
        self.page_count = self.header.page_count;
        self.limbo.retain(|_, (_, since_commit)| !*since_commit);
        self.free = &self.committed_free - &self.limbo.keys().copied().collect();
        self.pending.clear();
        self.allocated.clear();
        self.written().clear();
        for (id, before) in std::mem::take(&mut self.unit_undo) {
            self.put_unit_page(id, before);
        }
    }

    fn check_poisoned(&self) -> Result<()> {
        self.io.check_poisoned()
    }

    fn mutate<T>(&self, op: impl FnOnce(&S) -> Result<T>) -> Result<T> {
        self.io.mutate(op)
    }

    fn check_id(&self, id: PageId) -> Result<()> {
        if id == 0 || id >= self.page_count {
            return Err(Error::InvalidArgument("page id out of range"));
        }
        Ok(())
    }

    /// Writes `payload` to page `id`. Shorter payloads are zero-padded.
    pub fn write_page(&self, id: PageId, payload: &[u8]) -> Result<()> {
        self.write_pages([(id, payload)])
    }

    fn written(&self) -> MutexGuard<'_, BTreeMap<(PageId, u32), (u32, u128)>> {
        self.written.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Notes that `data` was written at `offset` in page `id`, for the
    /// manifest. Earlier writes it overlaps are gone.
    fn record(&self, id: PageId, offset: u32, data: &[u8]) {
        let end = offset + data.len() as u32;
        let mut written = self.written();
        let stale: Vec<(PageId, u32)> = written
            .range((id, 0)..=(id, u32::MAX))
            .filter(|&(&(_, at), &(len, _))| at < end && offset < at + len)
            .map(|(&key, _)| key)
            .collect();
        for key in stale {
            written.remove(&key);
        }
        written.insert((id, offset), (data.len() as u32, xxh3_128(data)));
    }

    /// Writes several pages, like [`Pager::write_page`], with one write call
    /// per run of consecutive ids (up to 1 MiB each). Give them in
    /// increasing id order for the longest runs.
    pub fn write_pages<'a>(
        &self,
        pages: impl IntoIterator<Item = (PageId, &'a [u8])>,
    ) -> Result<()> {
        let mut bad_id = Ok(());
        let checked = pages.into_iter().map_while(|(id, payload)| {
            bad_id = self.check_id(id);
            bad_id.is_ok().then_some((id, payload))
        });
        self.io
            .write_pages(checked, &mut |id, page| self.record(id, 0, page))?;
        bad_id
    }

    /// Writes pages laid out one page size each in `pages`, the payload at
    /// the start of each, to `ids`, filling in their checksums. Like
    /// [`Pager::write_pages`], without copying them.
    pub fn write_laid_out(&self, ids: &[PageId], pages: &mut [u8]) -> Result<()> {
        for &id in ids {
            self.check_id(id)?;
        }
        self.io
            .write_laid_out(ids, pages, &mut |id, page| self.record(id, 0, page))
    }

    /// Reads page `id` and verifies its checksum. Returns the payload.
    pub fn read_page(&self, id: PageId) -> Result<Vec<u8>> {
        self.check_poisoned()?;
        self.check_id(id)?;
        self.io.read_page(id)
    }

    /// Durably commits every page written so far, with `root` as the new tree
    /// root, and writes the new free list. A crash at any point leaves either
    /// the old or the new state, never a mix (see "Commits"). Keeps the
    /// header's `checkpoint_txn`.
    pub fn commit(&mut self, root: PageId) -> Result<()> {
        self.commit_checkpoint(root, self.header.checkpoint_txn)
    }

    /// Like [`Pager::commit`], and records that this commit includes every
    /// log transaction up to `checkpoint_txn`.
    pub fn commit_checkpoint(&mut self, root: PageId, checkpoint_txn: u64) -> Result<()> {
        self.check_poisoned()?;
        // Headers at the last sequence number are refused as impossible, so
        // never write one. (2^64 commits are out of reach of a real database.)
        if self.header.sequence >= u64::MAX - 1 {
            return Err(corrupt("header sequence numbers are exhausted"));
        }
        if root >= self.page_count {
            return Err(Error::InvalidArgument("root page out of range"));
        }
        if root != 0 && self.is_free(root) {
            return Err(Error::InvalidArgument("root page is free"));
        }
        self.write_unit_table()?;

        // After this commit, the old chain's pages are free too. Like other
        // pending pages, they must not host the new chain: the last commit
        // still points at them.
        let mut reusable = self.free.clone();
        let mut entries: Vec<PageId> = self.pending.iter().copied().collect();
        entries.extend(&self.freelist_pages);
        entries.extend(&self.manifest_pages);
        // Limbo pages are free on disk: no reader survives a reopen.
        entries.extend(self.limbo.keys());
        let one_sync = self.commit_syncs == CommitSyncs::One;
        let mut manifest = if one_sync {
            self.manifest_entries()
        } else {
            Vec::new()
        };

        // Choose pages for the new free-list chain and the manifest. Taking
        // a free page also removes it from the list, so recompute how many
        // are needed after each one. The manifest lists the chain's pages
        // too, but not its own: the header holds their hash.
        let capacity = self.freelist_capacity();
        let per_manifest_page = self.manifest_capacity();
        let mut chain = Vec::new();
        let mut manifest_chain = Vec::new();
        loop {
            let page = if chain.len() < (reusable.len() + entries.len()).div_ceil(capacity) {
                &mut chain
            } else if one_sync
                && manifest_chain.len() < (manifest.len() + chain.len()).div_ceil(per_manifest_page)
            {
                &mut manifest_chain
            } else {
                break;
            };
            page.push(reusable.pop_first().unwrap_or_else(|| {
                self.page_count += 1;
                self.page_count - 1
            }));
        }
        entries.extend(&reusable);
        entries.sort_unstable();

        // Write the chain. The loop above can end with one page more than
        // strictly needed; that page is written with no entries. Its pages
        // were taken lowest first, so they are in increasing order.
        let pages: Vec<Vec<u8>> = (0..chain.len())
            .map(|i| {
                let start = (i * capacity).min(entries.len());
                let ids = &entries[start..(start + capacity).min(entries.len())];
                let next = chain.get(i + 1).copied().unwrap_or(0);
                let mut page = vec![0u8; FREELIST_PAGE_HEADER + 8 * ids.len()];
                page[0..8].copy_from_slice(&next.to_le_bytes());
                page[8..12].copy_from_slice(&(ids.len() as u32).to_le_bytes());
                for (slot, id) in page[FREELIST_PAGE_HEADER..].chunks_exact_mut(8).zip(ids) {
                    slot.copy_from_slice(&id.to_le_bytes());
                }
                page
            })
            .collect();
        self.write_pages(chain.iter().copied().zip(pages.iter().map(Vec::as_slice)))?;

        // The manifest: every page and unit run this commit wrote and uses.
        let mut manifest_hash = Xxh3::new();
        if one_sync {
            let written = self.written();
            for &id in &chain {
                let (len, hash) = written[&(id, 0)];
                manifest.push((id, 0, len, hash));
            }
            drop(written);
            let mut pages = Vec::with_capacity(manifest_chain.len());
            for (i, part) in manifest.chunks(per_manifest_page).enumerate() {
                let mut page = vec![0u8; self.payload_size()];
                let next = manifest_chain.get(i + 1).copied().unwrap_or(0);
                page[0..8].copy_from_slice(&next.to_le_bytes());
                page[8..12].copy_from_slice(&(part.len() as u32).to_le_bytes());
                let slots = page[FREELIST_PAGE_HEADER..].chunks_exact_mut(MANIFEST_ENTRY);
                for (slot, &(id, offset, len, hash)) in slots.zip(part) {
                    slot[0..8].copy_from_slice(&id.to_le_bytes());
                    slot[8..12].copy_from_slice(&offset.to_le_bytes());
                    slot[12..16].copy_from_slice(&len.to_le_bytes());
                    slot[16..32].copy_from_slice(&hash.to_le_bytes());
                }
                manifest_hash.update(&page);
                pages.push(page);
            }
            debug_assert_eq!(pages.len(), manifest_chain.len());
            self.write_pages(
                manifest_chain
                    .iter()
                    .copied()
                    .zip(pages.iter().map(Vec::as_slice)),
            )?;
        }

        // A page at the end can be allocated and freed in one transaction
        // without ever being written. The file must still cover every page
        // the header counts, or the next open refuses it.
        let needed = self.page_count * self.page_size() as u64;
        if self.storage().size()? < needed {
            self.mutate(|s| s.set_size(needed))?;
        }
        if !one_sync {
            self.mutate(|s| s.sync())?;
        }
        let next = Header {
            page_size: self.header.page_size,
            sequence: self.header.sequence + 1, // checked above
            page_count: self.page_count,
            root,
            freelist: chain.first().copied().unwrap_or(0),
            free_count: entries.len() as u64,
            db_id: self.header.db_id,
            checkpoint_txn,
            units: self.unit_dir_pages.first().copied().unwrap_or(0),
            manifest: manifest_chain.first().copied().unwrap_or(0),
            manifest_hash: if manifest_chain.is_empty() {
                0
            } else {
                manifest_hash.digest128()
            },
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
        self.free = &self.committed_free - &self.limbo.keys().copied().collect();
        for (_, since_commit) in self.limbo.values_mut() {
            *since_commit = false;
        }
        self.pending.clear();
        self.allocated.clear();
        self.freelist_pages = chain;
        self.manifest_pages = manifest_chain;
        self.written().clear();
        // Units pending or allocated in this transaction are ordinary free
        // or live units now.
        for id in std::mem::take(&mut self.unit_undo).into_keys() {
            if let Some(mut page) = self.units.get(&id).cloned() {
                page.pending = 0;
                page.allocated = 0;
                for l in &mut page.limbo {
                    l.2 = false;
                }
                self.put_unit_page(id, Some(page));
            }
        }
        Ok(())
    }

    /// Entries a manifest holds.
    fn manifest_capacity(&self) -> usize {
        (self.payload_size() - FREELIST_PAGE_HEADER) / MANIFEST_ENTRY
    }

    /// The writes since the last commit that the commit uses: whole pages
    /// allocated since then and not freed again, and units it holds. A
    /// page or unit freed again may be overwritten after the commit, so it
    /// must not be checked.
    fn manifest_entries(&self) -> Vec<(PageId, u32, u32, u128)> {
        let units_per_page = self.units_per_page();
        self.written()
            .iter()
            .filter(|&(&(id, offset), &(len, _))| match self.units.get(&id) {
                Some(page) => {
                    let first = offset / UNIT_SIZE as u32;
                    let end = (offset + len)
                        .div_ceil(UNIT_SIZE as u32)
                        .min(units_per_page);
                    let mask = unit_mask(first, end - first);
                    page.live & page.allocated & mask == mask
                }
                None => {
                    offset == 0 && self.allocated.contains(&id) && !self.limbo.contains_key(&id)
                }
            })
            .map(|(&(id, offset), &(len, hash))| (id, offset, len, hash))
            .collect()
    }

    /// Sets how commits make themselves durable (one sync by default).
    pub fn set_commit_syncs(&mut self, syncs: CommitSyncs) {
        self.commit_syncs = syncs;
    }

    /// Rewrites the unit table pages whose masks changed in this transaction,
    /// copy-on-write, and then the directory. Old pages are freed: only
    /// [`Pager::open`] reads them, so no reader needs them.
    fn write_unit_table(&mut self) -> Result<()> {
        let live = |p: Option<&UnitPage>| p.map_or(0, |p| p.live);
        let entries = self.unit_table_entries();
        let changed: BTreeSet<usize> = self
            .unit_undo
            .iter()
            .filter(|(id, before)| live(before.as_ref()) != live(self.units.get(id)))
            .map(|(&id, _)| id as usize / entries)
            .collect();
        if changed.is_empty() {
            return Ok(());
        }
        let mask_bytes = self.unit_mask_bytes();
        let mut page = vec![0u8; self.payload_size()];
        for i in changed {
            page.fill(0);
            let start = (i * entries) as PageId;
            for (&id, unit_page) in self.units.range(start..start + entries as PageId) {
                let at = (id - start) as usize * mask_bytes;
                page[at..at + mask_bytes]
                    .copy_from_slice(&unit_page.live.to_le_bytes()[..mask_bytes]);
            }
            let new = if page.iter().all(|&b| b == 0) {
                0
            } else {
                let id = self.allocate();
                self.write_page(id, &page)?;
                id
            };
            if self.unit_table.len() <= i {
                self.unit_table.resize(i + 1, 0);
            }
            let old = std::mem::replace(&mut self.unit_table[i], new);
            if old != 0 {
                self.free(old)?;
            }
        }
        while self.unit_table.last() == Some(&0) {
            self.unit_table.pop();
        }
        // The directory.
        let capacity = self.freelist_capacity();
        let chain: Vec<PageId> = (0..self.unit_table.len().div_ceil(capacity))
            .map(|_| self.allocate())
            .collect();
        for (i, &id) in chain.iter().enumerate() {
            let ids =
                &self.unit_table[i * capacity..((i + 1) * capacity).min(self.unit_table.len())];
            page.fill(0);
            page[0..8].copy_from_slice(&chain.get(i + 1).copied().unwrap_or(0).to_le_bytes());
            page[8..12].copy_from_slice(&(ids.len() as u32).to_le_bytes());
            for (slot, id) in page[FREELIST_PAGE_HEADER..].chunks_exact_mut(8).zip(ids) {
                slot.copy_from_slice(&id.to_le_bytes());
            }
            self.write_page(id, &page)?;
        }
        for old in std::mem::replace(&mut self.unit_dir_pages, chain) {
            self.free(old)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::vfs::MemStorage;

    fn reopen(p: Pager<MemStorage>) -> Result<Pager<MemStorage>> {
        Pager::open(MemStorage::from_vec(p.storage().to_vec()))
    }

    /// Found by the `db_file` fuzz target: a damaged overflow chain named a
    /// page whose offset overflowed.
    /// Found by the `db_file` fuzz target: the next commit overflowed.
    #[test]
    fn a_header_at_the_last_sequence_number_is_corrupt() {
        let p = Pager::create(MemStorage::new(), MIN_PAGE_SIZE).unwrap();
        let mut file = p.storage().to_vec();
        for slot in 0..2 {
            let mut h = *p.header();
            h.sequence = u64::MAX - slot as u64;
            let at = (h.sequence % 2) as usize * SLOT_SIZE;
            file[at..at + SLOT_SIZE].copy_from_slice(&h.encode());
        }
        assert!(matches!(
            Pager::open(MemStorage::from_vec(file.clone())),
            Err(Error::Corrupt(_))
        ));
        // One before it opens, but refuses to commit into it.
        let mut h = *p.header();
        h.sequence = u64::MAX - 1;
        let at = (h.sequence % 2) as usize * SLOT_SIZE;
        file[at..at + SLOT_SIZE].copy_from_slice(&h.encode());
        let other = SLOT_SIZE - at;
        file[other..other + SLOT_SIZE].fill(0);
        let mut p = Pager::open(MemStorage::from_vec(file)).unwrap();
        assert!(matches!(p.commit(0), Err(Error::Corrupt(_))));
    }

    #[test]
    fn page_ids_past_any_offset_are_errors() {
        let p = Pager::create(MemStorage::new(), MIN_PAGE_SIZE).unwrap();
        let huge = u64::MAX / 16;
        // Readers go through the shared page I/O, which knows no page count.
        assert!(matches!(p.io().read_page(huge), Err(Error::Corrupt(_))));
        assert!(matches!(
            p.io().read_units(huge, 0, 10),
            Err(Error::Corrupt(_))
        ));
        assert!(p.io().read_page(1_000).is_err(), "past the end of the file");
        assert!(p.read_page(huge).is_err());
    }

    #[test]
    fn limbo_pages_wait_for_readers() {
        let mut p = Pager::create(MemStorage::new(), MIN_PAGE_SIZE).unwrap();
        let (a, b, c) = (p.allocate(), p.allocate(), p.allocate());
        for id in [a, b, c] {
            p.write_page(id, b"data").unwrap();
        }
        p.commit(a).unwrap();
        // A reader from epoch 4 may still use `b`; `c` is freed at epoch 7.
        p.free_deferred(b, 5).unwrap();
        p.free_deferred(c, 7).unwrap();
        assert!(p.is_free(b) && p.in_limbo(b));
        assert!(p.free_deferred(b, 9).is_err(), "already freed");
        assert_eq!(
            p.reclaim(4),
            Vec::<PageId>::new(),
            "the epoch 4 reader is alive"
        );
        assert_eq!(p.reclaim(5), vec![b]);
        assert!(
            p.is_free(b) && !p.in_limbo(b),
            "pending: the last commit uses it"
        );

        // A commit records limbo pages as free on disk, but keeps them out
        // of use until reclaimed.
        p.commit(a).unwrap();
        assert!(p.in_limbo(c));
        for _ in 0..4 {
            assert_ne!(p.allocate(), c);
        }
        p.rollback();
        assert!(p.in_limbo(c), "rollback keeps limbo from earlier commits");
        assert_eq!(p.reclaim(u64::MAX), vec![c]);
        assert_eq!(p.allocate(), b, "reusable after the commit");
        assert_eq!(p.allocate(), c, "reusable once reclaimed");
        p.rollback();
        let reopened = reopen(p).unwrap();
        assert!(reopened.is_free(b) && reopened.is_free(c) && !reopened.in_limbo(c));
    }

    #[test]
    fn rollback_forgets_limbo_pages_freed_since_the_commit() {
        let mut p = Pager::create(MemStorage::new(), MIN_PAGE_SIZE).unwrap();
        let (a, b) = (p.allocate(), p.allocate());
        p.write_page(a, b"root").unwrap();
        p.write_page(b, b"leaf").unwrap();
        p.commit(a).unwrap();
        p.free_deferred(b, 1).unwrap();
        p.rollback();
        assert!(!p.is_free(b));
        assert_eq!(p.free_page_count(), 0);
    }

    #[test]
    fn a_free_list_with_no_entries_is_a_valid_commit() {
        let mut p = Pager::create(MemStorage::new(), MIN_PAGE_SIZE).unwrap();
        let a = p.allocate();
        let b = p.allocate();
        p.write_page(a, b"root").unwrap();
        // `b` is the only free page, so it becomes the free list's own page
        // and the list holds nothing.
        p.free(b).unwrap();
        p.commit(a).unwrap();
        assert_eq!((p.free_page_count(), p.freelist_page_count()), (0, 1));
        let mut p = reopen(p).unwrap();
        assert_eq!(p.header().root, a, "the commit survives the reopen");
        assert_eq!(p.header().sequence, 1);
        // The next commit retires that chain normally.
        let c = p.allocate();
        p.write_page(c, b"next").unwrap();
        p.commit(c).unwrap();
        let p = reopen(p).unwrap();
        assert_eq!(p.header().root, c);
        // Nothing leaked: the header, `a` and `c`, and metadata pages.
        assert_eq!(
            p.page_count() as usize,
            1 + 2 + p.free_page_count() + p.meta_page_count()
        );
    }

    #[test]
    fn a_header_with_a_valid_checksum_but_bad_contents_is_not_skipped() {
        let mut p = Pager::create(MemStorage::new(), MIN_PAGE_SIZE).unwrap();
        let a = p.allocate();
        p.write_page(a, b"root").unwrap();
        p.commit(a).unwrap(); // sequence 1, in slot 1
        let mut image = p.storage().to_vec();
        let slot = &mut image[SLOT_SIZE..SLOT_SIZE + HEADER_LEN];
        slot[32..40].copy_from_slice(&99u64.to_le_bytes()); // root past page_count
        let crc = crc32fast::hash(&slot[..HEADER_LEN - CHECKSUM_LEN]);
        slot[HEADER_LEN - CHECKSUM_LEN..].copy_from_slice(&crc.to_le_bytes());
        let err = Pager::open(MemStorage::from_vec(image)).err().unwrap();
        assert!(matches!(err, Error::Corrupt(_)), "{err:?}");
    }

    #[test]
    fn a_never_written_page_at_the_end_still_counts() {
        // With one sync, the manifest would take `c`.
        let mut p = create_two_syncs(MIN_PAGE_SIZE);
        let a = p.allocate();
        let b = p.allocate();
        let c = p.allocate();
        p.write_page(a, b"root").unwrap();
        // Allocated and freed, never written. The free list takes `b`, so
        // `c`, the last page, stays unwritten.
        p.free(b).unwrap();
        p.free(c).unwrap();
        p.commit(a).unwrap();
        let p = reopen(p).unwrap();
        assert!(p.is_free(c));
        assert_eq!(&p.read_page(a).unwrap()[..4], b"root");
    }

    /// A pager whose commits sync twice, so they have no manifest: for
    /// tests of exact layouts, and of metadata damaged with valid checksums
    /// (which a manifest would catch first, falling back a commit).
    fn create_two_syncs(page_size: u32) -> Pager<MemStorage> {
        let mut p = Pager::create(MemStorage::new(), page_size).unwrap();
        p.set_commit_syncs(CommitSyncs::Two);
        p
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
            units: 0,
            manifest: 0,
            manifest_hash: 0,
        }
    }

    /// Every page is the header, live (as the caller says), a unit page,
    /// free, or metadata.
    fn assert_accounted(p: &Pager<MemStorage>, live: usize) {
        assert_eq!(
            p.page_count() as usize,
            1 + live + p.unit_pages().count() + p.free_page_count() + p.meta_page_count()
        );
    }

    /// Allocates `n` units, which must come as one run.
    fn take(p: &mut Pager<MemStorage>, n: u32) -> UnitRun {
        let runs = p.allocate_units(n);
        assert_eq!(runs.len(), 1, "{runs:?}");
        runs[0]
    }

    fn run(page: PageId, unit: u32, units: u32) -> UnitRun {
        UnitRun { page, unit, units }
    }

    #[test]
    fn units_pack_values_and_survive_reopen() {
        let mut p = Pager::create(MemStorage::new(), DEFAULT_PAGE_SIZE).unwrap();
        assert_eq!(p.units_per_page(), 8);
        let a = take(&mut p, 3);
        let b = take(&mut p, 1);
        assert_eq!((a.unit, b), (0, run(a.page, 3, 1)), "same page");
        // No page has 8 free units in a row: the 4 left in `a`'s page are
        // used first, and the rest goes to a new page.
        let c = p.allocate_units(8);
        assert_eq!(c[0], run(a.page, 4, 4));
        assert_eq!((c[1].unit, c[1].units), (0, 4));
        assert_ne!(c[1].page, a.page);
        p.write_units(a, &[1; 1500]).unwrap();
        p.write_units(b, &[2; 512]).unwrap();
        p.write_units(c[0], &[3; 2048]).unwrap();
        p.write_units(c[1], &[4; 1000]).unwrap();
        assert!(p.write_units(b, &[2; 513]).is_err(), "longer than the run");
        p.commit(0).unwrap();
        assert_accounted(&p, 0);

        let mut p = reopen(p).unwrap();
        let pages: Vec<_> = p.unit_pages().collect();
        assert_eq!(pages, vec![(a.page, 0xff), (c[1].page, 0x0f)]);
        assert_eq!(p.io().read_units(a.page, 0, 1500).unwrap(), vec![1; 1500]);
        assert_eq!(p.io().read_units(a.page, 3, 512).unwrap(), vec![2; 512]);
        assert_eq!(p.io().read_units(a.page, 4, 2048).unwrap(), vec![3; 2048]);
        assert_eq!(
            p.io().read_units(c[1].page, 0, 1000).unwrap(),
            vec![4; 1000]
        );
        // The units left in a page are used before a new page.
        assert_eq!(take(&mut p, 4), run(c[1].page, 4, 4));
        assert!(
            p.write_units(a, b"x").is_err(),
            "live units of the last commit"
        );
        assert_accounted(&p, 0);
    }

    #[test]
    fn freed_units_wait_for_the_commit_and_for_readers() {
        let mut p = Pager::create(MemStorage::new(), DEFAULT_PAGE_SIZE).unwrap();
        let a = take(&mut p, 2); // units 0-1
        let _keep = take(&mut p, 1); // unit 2
        p.commit(0).unwrap();
        // Freed while a reader of epoch 3 may read them.
        p.free_units_deferred(a, 4).unwrap();
        assert!(p.free_units_deferred(a, 4).is_err(), "already freed");
        assert_eq!(take(&mut p, 2), run(a.page, 3, 2), "in limbo: not reused");
        p.reclaim(3);
        assert_eq!(take(&mut p, 2), run(a.page, 5, 2), "the reader is alive");
        p.reclaim(4);
        assert_eq!(take(&mut p, 1), run(a.page, 7, 1));
        assert_ne!(take(&mut p, 1).page, a.page, "pending until the commit");
        p.commit(0).unwrap();
        assert_eq!(take(&mut p, 2), run(a.page, 0, 2), "free after the commit");
    }

    #[test]
    fn units_allocated_and_freed_in_one_transaction_are_reusable() {
        let mut p = Pager::create(MemStorage::new(), DEFAULT_PAGE_SIZE).unwrap();
        let a = take(&mut p, 2);
        let b = take(&mut p, 2);
        p.free_units_deferred(a, 1).unwrap();
        p.reclaim(u64::MAX);
        assert_eq!(take(&mut p, 2), a);
        // Its last unit freed, the page is free, and reusable at once.
        p.free_units_deferred(a, 1).unwrap();
        p.free_units_deferred(b, 1).unwrap();
        assert!(p.is_free(a.page));
        p.reclaim(u64::MAX);
        assert_eq!(p.allocate(), a.page);
    }

    #[test]
    fn freeing_the_last_unit_frees_the_page() {
        let mut p = Pager::create(MemStorage::new(), DEFAULT_PAGE_SIZE).unwrap();
        let a = take(&mut p, 2);
        let b = take(&mut p, 2);
        assert_eq!(a.page, b.page);
        p.commit(0).unwrap();
        p.free_units_deferred(a, 1).unwrap();
        assert!(!p.is_free(a.page));
        p.free_units_deferred(b, 1).unwrap();
        assert!(p.is_free(a.page) && p.unit_pages().count() == 0);
        p.reclaim(u64::MAX);
        p.commit(0).unwrap();
        assert_accounted(&p, 0);
        let p = reopen(p).unwrap();
        assert_eq!(p.unit_pages().count(), 0);
        assert_eq!(
            p.meta_page_count(),
            p.freelist_page_count() + p.manifest_page_count(),
            "no unit table left"
        );
        assert!(p.is_free(a.page));
    }

    #[test]
    fn rollback_restores_units() {
        let mut p = Pager::create(MemStorage::new(), DEFAULT_PAGE_SIZE).unwrap();
        let a = take(&mut p, 1);
        p.commit(0).unwrap();
        p.free_units_deferred(a, 1).unwrap();
        let _ = p.allocate_units(4);
        p.rollback();
        assert_eq!(p.unit_pages().collect::<Vec<_>>(), vec![(a.page, 1)]);
        assert!(!p.is_free(a.page));
        assert_accounted(&p, 0);
    }

    #[test]
    fn a_damaged_unit_table_is_rejected() {
        let mut p = create_two_syncs(MIN_PAGE_SIZE);
        let a = take(&mut p, 1).page;
        let keep = p.allocate();
        p.write_page(keep, b"root").unwrap();
        p.commit(keep).unwrap();
        let table = p.unit_table[0];
        let image = p.storage().to_vec();
        let damaged = |mask: u8, page_offset: usize| {
            let mut bytes = image.clone();
            let page = table as usize * MIN_PAGE_SIZE as usize;
            let mut payload = bytes[page..page + MIN_PAGE_SIZE as usize - CHECKSUM_LEN].to_vec();
            payload[page_offset] = mask;
            let crc = PageIo::<MemStorage>::page_crc(table, &payload);
            bytes[page..page + payload.len()].copy_from_slice(&payload);
            bytes[page + payload.len()..page + MIN_PAGE_SIZE as usize]
                .copy_from_slice(&crc.to_le_bytes());
            Pager::open(MemStorage::from_vec(bytes))
        };
        assert!(damaged(0b01, a as usize).is_ok(), "the original");
        // 1 KiB pages have 2 units: bit 2 does not exist.
        assert!(matches!(damaged(0b100, a as usize), Err(Error::Corrupt(_))));
        // The root is not a unit page.
        assert!(matches!(
            damaged(0b01, keep as usize),
            Err(Error::Corrupt(_))
        ));
        // Nor is page 0.
        assert!(matches!(damaged(0b01, 0), Err(Error::Corrupt(_))));
    }

    #[test]
    fn pages_are_written_in_runs() {
        use crate::storage::faulty::FaultyStorage;
        let storage = FaultyStorage::new();
        let mut p = Pager::create(&storage, MIN_PAGE_SIZE).unwrap();
        let per_run = WRITE_RUN_BYTES / MIN_PAGE_SIZE as usize;
        let ids: Vec<PageId> = (0..per_run + 10).map(|_| p.allocate()).collect();
        let payload = |id: PageId| format!("page {id}").into_bytes();
        // Two runs of consecutive ids, the second split at the run limit.
        let mut chosen: Vec<PageId> = ids[..3].to_vec();
        chosen.extend(&ids[5..]);
        let payloads: Vec<_> = chosen.iter().map(|&id| payload(id)).collect();
        let before = storage.ops();
        p.write_pages(
            chosen
                .iter()
                .copied()
                .zip(payloads.iter().map(Vec::as_slice)),
        )
        .unwrap();
        assert_eq!(storage.ops() - before, 3, "one write per run");
        for &id in &chosen {
            assert_eq!(
                &p.read_page(id).unwrap()[..payload(id).len()],
                &payload(id)[..]
            );
        }
        // An id out of range fails, after writing the pages before it.
        let end = p.page_count();
        let bad = [(ids[3], &b"ok"[..]), (end, &b"no"[..])];
        assert!(matches!(p.write_pages(bad), Err(Error::InvalidArgument(_))));
        assert_eq!(&p.read_page(ids[3]).unwrap()[..2], b"ok");

        // Laid out in place: checksums filled in, runs split at gaps.
        let size = MIN_PAGE_SIZE as usize;
        let laid: Vec<PageId> = vec![ids[0], ids[1], ids[4]];
        let mut pages = vec![0u8; laid.len() * size];
        for (page, &id) in pages.chunks_mut(size).zip(&laid) {
            page[..payload(id).len()].copy_from_slice(&payload(id));
        }
        let before = storage.ops();
        p.write_laid_out(&laid, &mut pages).unwrap();
        assert_eq!(storage.ops() - before, 2);
        for &id in &laid {
            assert_eq!(
                &p.read_page(id).unwrap()[..payload(id).len()],
                &payload(id)[..]
            );
        }
        assert!(p.write_laid_out(&laid, &mut pages[size..]).is_err());
    }

    /// Damages the header slot of the newest commit, as a torn write would.
    fn tear_newest_header(image: &mut [u8], sequence: u64) {
        let slot = (sequence % 2) as usize * SLOT_SIZE;
        image[slot + 20] ^= 1;
    }

    #[test]
    fn a_one_sync_commit_with_a_missing_page_falls_back() {
        let mut p = Pager::create(MemStorage::new(), MIN_PAGE_SIZE).unwrap();
        let a = p.allocate();
        let b = p.allocate();
        p.write_page(a, b"a1").unwrap();
        p.write_page(b, b"b1").unwrap();
        p.commit(a).unwrap();
        p.free(b).unwrap();
        p.commit(a).unwrap(); // `b` is free from here on
        let before = p.storage().to_vec();
        let c = p.allocate();
        assert_eq!(c, b, "reuses the freed page");
        p.write_page(c, b"c3").unwrap();
        p.commit(c).unwrap();
        assert_ne!(p.header().manifest, 0);

        // The newest commit, whole.
        let after = p.storage().to_vec();
        let q = Pager::open(MemStorage::from_vec(after.clone())).unwrap();
        assert_eq!((q.header().sequence, q.header().root), (3, c));

        // Its write of `c` lost: the page holds `b1`, with a valid checksum.
        let mut image = after;
        let at = c as usize * MIN_PAGE_SIZE as usize;
        let page = at..at + MIN_PAGE_SIZE as usize;
        image[page.clone()].copy_from_slice(&before[page]);
        let q = Pager::open(MemStorage::from_vec(image)).unwrap();
        assert_eq!((q.header().sequence, q.header().root), (2, a));
        assert_eq!(&q.read_page(a).unwrap()[..2], b"a1");
        assert!(q.is_free(b));
    }

    #[test]
    fn the_manifest_skips_pages_freed_in_the_same_transaction() {
        let mut p = Pager::create(MemStorage::new(), MIN_PAGE_SIZE).unwrap();
        let root = p.allocate();
        p.write_page(root, b"root").unwrap();
        let scratch: Vec<PageId> = (0..5).map(|_| p.allocate()).collect();
        for &id in &scratch {
            p.write_page(id, b"scratch").unwrap();
        }
        for &id in &scratch {
            p.free(id).unwrap(); // free again before the commit
        }
        p.commit(root).unwrap();
        // The next commit may overwrite every free page at once...
        let free: Vec<PageId> = (1..p.page_count()).filter(|&id| p.is_free(id)).collect();
        assert!(free.iter().any(|id| scratch.contains(id)));
        for _ in &free {
            let id = p.allocate();
            p.write_page(id, b"reused").unwrap();
        }
        p.commit(root).unwrap();
        // ...so when it is torn, the commit before it must still verify.
        let mut image = p.storage().to_vec();
        tear_newest_header(&mut image, 2);
        let q = Pager::open(MemStorage::from_vec(image)).unwrap();
        assert_eq!((q.header().sequence, q.header().root), (1, root));
    }

    #[test]
    fn two_sync_commits_have_no_manifest() {
        let mut p = create_two_syncs(MIN_PAGE_SIZE);
        let a = p.allocate();
        p.write_page(a, b"a").unwrap();
        p.commit(a).unwrap();
        assert_eq!((p.header().manifest, p.manifest_page_count()), (0, 0));
        // Switching to one sync later works, and the next commit retires
        // nothing it should not.
        let mut p = reopen(p).unwrap();
        let b = p.allocate();
        p.write_page(b, b"b").unwrap();
        p.commit(b).unwrap();
        assert_ne!(p.header().manifest, 0);
        let p = reopen(p).unwrap();
        assert_eq!(&p.read_page(b).unwrap()[..1], b"b");
        assert_eq!(
            p.page_count() as usize,
            1 + 2 + p.free_page_count() + p.meta_page_count()
        );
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
        assert_eq!(p.page_count(), 4, "`a`, `b` and a manifest page");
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
        assert_eq!(p.page_count(), 3, "`a` and a manifest page");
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
        p.storage().read_at(a * ps + 1, &mut byte).unwrap();
        p.storage().write_at(a * ps + 1, &[byte[0] ^ 1]).unwrap();
        assert!(matches!(p.read_page(a), Err(Error::Corrupt(_))));

        // Copy page a's bytes, checksum and all, over page b.
        p.write_page(a, b"aaa").unwrap();
        let mut page = vec![0u8; ps as usize];
        p.storage().read_at(a * ps, &mut page).unwrap();
        p.storage().write_at(b * ps, &page).unwrap();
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
        p.storage().write_at(20, &[0xFF; 8]).unwrap();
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
        let mut bytes = p.storage().to_vec();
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
        let manifest = p.manifest_page_count();
        assert_eq!(
            pages as usize,
            1 + 1 + free + chain + manifest,
            "no page is leaked"
        );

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
            sizes[49] <= 1 + 2 * 10 + 2 + 2,
            "two generations plus free lists and manifests"
        );
    }

    #[test]
    fn rejects_damaged_free_lists() {
        let mut p = create_two_syncs(MIN_PAGE_SIZE);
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
            Pager::open(MemStorage::from_vec(p.storage().to_vec()))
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
        Pager::open(MemStorage::from_vec(p.storage().to_vec())).unwrap()
    }
}
