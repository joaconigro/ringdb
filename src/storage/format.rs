//! The single-file layout: a versioned header and fixed-size checksummed pages.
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
//! All integers are little-endian.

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
const HEADER_LEN: usize = 64;
const CHECKSUM_LEN: usize = 4;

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
        // 40..60 reserved, zero.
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
        };
        let sane = valid_page_size(h.page_size) && h.page_count >= 1 && h.root < h.page_count;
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

/// Reads and writes checksummed pages and commits headers.
///
/// `write_page` and `allocate` change the file but not the committed state:
/// only [`Pager::commit`] makes them visible to the next [`Pager::open`].
pub struct Pager<S: Storage> {
    storage: S,
    /// The last committed header.
    header: Header,
    /// Page count including pages allocated since the last commit.
    page_count: u64,
}

impl<S: Storage> Pager<S> {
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
        };
        storage.set_size(page_size as u64)?;
        // Both slots start valid, so a crash right after creation is harmless.
        storage.write_at(0, &header.encode())?;
        storage.write_at(SLOT_SIZE as u64, &header.encode())?;
        storage.sync()?;
        Ok(Pager {
            storage,
            header,
            page_count: 1,
        })
    }

    /// Opens an existing database, recovering the last committed header.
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
            .filter_map(|s| {
                if let SlotState::Valid(h) = s {
                    Some(*h)
                } else {
                    None
                }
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
                return Err(Error::Corrupt("both header slots are damaged".into()));
            }
        };

        let needed = header.page_count * header.page_size as u64;
        if storage.size()? < needed {
            return Err(Error::Corrupt(format!(
                "file is shorter than its header claims ({needed} bytes)"
            )));
        }
        // Pages past page_count belong to a commit that never finished; they
        // are simply reused by later allocations.
        Ok(Pager {
            storage,
            page_count: header.page_count,
            header,
        })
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

    /// Pages in the file, counting uncommitted allocations.
    pub fn page_count(&self) -> u64 {
        self.page_count
    }

    pub fn storage(&self) -> &S {
        &self.storage
    }

    /// Reserves a new page at the end of the file and returns its id.
    pub fn allocate(&mut self) -> PageId {
        let id = self.page_count;
        self.page_count += 1;
        id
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
        self.check_id(id)?;
        if payload.len() > self.payload_size() {
            return Err(Error::InvalidArgument("payload larger than a page"));
        }
        let mut page = vec![0u8; self.page_size()];
        page[..payload.len()].copy_from_slice(payload);
        let (body, crc) = page.split_at_mut(self.payload_size());
        crc.copy_from_slice(&Self::page_crc(id, body).to_le_bytes());
        self.storage.write_at(id * self.page_size() as u64, &page)
    }

    /// Reads page `id` and verifies its checksum. Returns the payload.
    pub fn read_page(&self, id: PageId) -> Result<Vec<u8>> {
        self.check_id(id)?;
        let mut page = vec![0u8; self.page_size()];
        self.storage
            .read_at(id * self.page_size() as u64, &mut page)?;
        let stored = u32::from_le_bytes(page[self.payload_size()..].try_into().unwrap());
        page.truncate(self.payload_size());
        if Self::page_crc(id, &page) != stored {
            return Err(Error::Corrupt(format!("checksum mismatch on page {id}")));
        }
        Ok(page)
    }

    /// Durably commits every page written so far, with `root` as the new tree
    /// root. Syncs the data before the header, so a crash at any point leaves
    /// either the old or the new state, never a mix.
    pub fn commit(&mut self, root: PageId) -> Result<()> {
        if root >= self.page_count {
            return Err(Error::InvalidArgument("root page out of range"));
        }
        self.storage.sync()?;
        let next = Header {
            page_size: self.header.page_size,
            sequence: self.header.sequence + 1,
            page_count: self.page_count,
            root,
        };
        let slot = (next.sequence % 2) as usize;
        self.storage
            .write_at((slot * SLOT_SIZE) as u64, &next.encode())?;
        self.storage.sync()?;
        self.header = next;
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

        let mut future = Header {
            page_size: MIN_PAGE_SIZE,
            sequence: 0,
            page_count: 1,
            root: 0,
        }
        .encode();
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
    }
}
