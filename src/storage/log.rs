//! The append-only log: cheap commits and group commit.
//!
//! A commit appends one record with its changes and makes it durable with a
//! single sync. The tree is not touched on disk: its changed nodes stay in
//! memory until a checkpoint writes them all at once (see
//! [`crate::storage::store`]), after which the log is reset.
//!
//! # Layout
//!
//! ```text
//! 0..1024:  [header slot A: 512 B][header slot B: 512 B]
//! 1024..:   records, back to back. A transaction record:
//!           [len: u32][crc: u32][txn: u64][payload: len bytes]
//!           A blob record:
//!           [len: u32][crc: u32][u64::MAX][value: len bytes]
//! payload:  [count: u32], then count × [tag: u8][klen: u32][key] and
//!           for a put (tag 0): [vlen: u32][value]
//!           for a blob put (tag 2): [offset: u64][vlen: u32][value crc: u32]
//!           tag 1 is a delete
//! ```
//!
//! A header slot holds the magic, the format version, a `generation`, a
//! random `salt`, the database id, the `base_txn` (records continue from
//! `base_txn + 1`) and a CRC. Opening takes the valid slot with the highest
//! generation.
//!
//! # Resets
//!
//! A reset starts a new generation once a checkpoint holds every record: it
//! writes the new header and truncates the log, and does **not** sync. Losing
//! the reset in a crash is harmless. Recovery then finds the previous header,
//! whose records the checkpoint already holds and skips. The next sync of the
//! log, which any commit that needs durability makes, covers the header
//! before the records behind it.
//!
//! Without that sync, two resets in a row could tear the only durable header,
//! so a reset never writes over the slot known to be durable: it writes the
//! other one, and keeps writing it until a sync makes it durable in turn.
//! A crash then leaves either a header the log wrote since, or that durable
//! one. Every header but the newest belongs to records a checkpoint holds.
//!
//! # Large values: blob records
//!
//! A large value is written to the log as soon as it is put, in a **blob
//! record** of its own, straight from the caller's buffer or reader
//! ([`Log::write_blob`]). The transaction record that commits it later
//! holds only its offset, length and checksum. Every layer above then holds
//! a [`Blob`] that reads the value from the log on demand, until a
//! checkpoint copies it into overflow pages, a page at a time. So a value
//! is never held in memory whole between `put` and a read that asks for it.
//!
//! - A blob record is reserved under the log's lock (its header is written
//!   then), and its value is written without the lock, so a large blob
//!   does not hold up other commits. Its checksum covers the salt and its
//!   length only: the value is checked by the transaction that refers to
//!   it, which carries the value's CRC.
//! - Recovery skips blob records, and verifies a blob when it replays the
//!   transaction that refers to it. A blob that fails its checksum ends the
//!   log there, like a torn record: the transaction cannot have been synced,
//!   since a sync covers the blob written before it.
//! - Blobs of transactions that never commit are left in the log until the
//!   next reset.
//! - A blob is **pinned** from when it is written until its transaction
//!   commits or is dropped ([`Log::unpin`]), and a reset waits for no pins
//!   ([`Log::reset`] returns `false`), since it would discard the value.
//! - A reset moves every committed blob: the checkpoint before it has
//!   copied them into pages. The store resets a log only once no reader can
//!   still hold one ([`Log::has_blobs`]); a read of a blob of an old
//!   generation fails with [`Error::Stale`], which would mean a bug. Blob
//!   reads take the generation lock for one chunk at a time, so a reset
//!   never waits for a whole value to be read.
//!
//! # Which records count
//!
//! Recovery reads records in order and stops at the first one that is
//! truncated, fails its CRC, or does not carry the next transaction number.
//! The CRC covers the salt, so records from an earlier generation never
//! count, even if a reset's truncation was lost in a crash.
//!
//! The salt and the sequence check back each other up: each alone already
//! rejects the stale records ordinary crashes leave. Tests build the narrow
//! layouts that need both.
//!
//! A crash can tear a record and still leave later records of the same,
//! unsynced batch intact. Appending over the torn record could then let a
//! later recovery read on into those stale records. So recovery always ends
//! with a reset under a new salt ([`Log::ensure_fresh`]).
//!
//! # Group commit
//!
//! Appends are serialized, but a sync runs without holding the lock. A commit
//! that wants durability calls [`Log::sync_through`]. If a sync is already
//! running, it waits for that sync. When the sync finishes, one sync covers
//! every record appended before it started. Commits that arrive during a sync
//! share the next one.

use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, RwLock};

use crate::error::{Error, Result};
use crate::storage::blob::{Blob, BlobSource, Data, READ_CHUNK};
use crate::storage::vfs::Storage;

/// One change in a transaction: a key and its new value, or `None` to delete.
pub type Change = (Vec<u8>, Option<Data>);

/// Transactions to replay after opening a log: `(number, changes)`, in order.
pub type Replay = Vec<(u64, Vec<Change>)>;

pub const LOG_MAGIC: [u8; 8] = *b"pathlog\x1a";
/// Version 2 added blob records. Version 1 logs are still read.
const LOG_VERSION: u32 = 2;
const MIN_LOG_VERSION: u32 = 1;
const SLOT_SIZE: usize = 512;
const SLOT_LEN: usize = 48;
/// Where the first record starts.
pub const RECORDS_START: u64 = 2 * SLOT_SIZE as u64;
const RECORD_HEADER: usize = 16;
/// The largest record payload accepted, to bound memory during recovery.
pub const MAX_RECORD: usize = 1 << 30;
/// The largest blob accepted.
pub const MAX_BLOB: u64 = u32::MAX as u64;
/// The log grows in zero-filled chunks of this size. Appends then overwrite
/// allocated space instead of growing the file, so a sync does not also have
/// to commit a file-size change: on ext4 that halves the cost of a durable
/// commit. Zeros never form a valid record (transaction 0 is never expected).
const GROW: u64 = 64 << 10;
/// The transaction number field of a blob record.
const BLOB_MARK: u64 = u64::MAX;

const TAG_PUT: u8 = 0;
const TAG_DELETE: u8 = 1;
const TAG_BLOB: u8 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LogHeader {
    version: u32,
    generation: u64,
    salt: u64,
    db_id: u64,
    base_txn: u64,
}

enum Slot {
    NoMagic,
    Invalid,
    Unsupported(u32),
    Valid(LogHeader),
}

impl LogHeader {
    fn encode(&self) -> [u8; SLOT_SIZE] {
        let mut b = [0u8; SLOT_SIZE];
        b[0..8].copy_from_slice(&LOG_MAGIC);
        b[8..12].copy_from_slice(&self.version.to_le_bytes());
        b[12..20].copy_from_slice(&self.generation.to_le_bytes());
        b[20..28].copy_from_slice(&self.salt.to_le_bytes());
        b[28..36].copy_from_slice(&self.db_id.to_le_bytes());
        b[36..44].copy_from_slice(&self.base_txn.to_le_bytes());
        let crc = crc32fast::hash(&b[..SLOT_LEN - 4]);
        b[SLOT_LEN - 4..SLOT_LEN].copy_from_slice(&crc.to_le_bytes());
        b
    }

    fn decode(b: &[u8]) -> Slot {
        let u32_at = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
        let u64_at = |i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
        if b[0..8] != LOG_MAGIC {
            return Slot::NoMagic;
        }
        if crc32fast::hash(&b[..SLOT_LEN - 4]) != u32_at(SLOT_LEN - 4) {
            return Slot::Invalid;
        }
        match u32_at(8) {
            version @ MIN_LOG_VERSION..=LOG_VERSION => Slot::Valid(LogHeader {
                version,
                generation: u64_at(12),
                salt: u64_at(20),
                db_id: u64_at(28),
                base_txn: u64_at(36),
            }),
            v => Slot::Unsupported(v),
        }
    }
}

fn record_crc(salt: u64, txn: u64, payload: &[u8]) -> u32 {
    let mut h = crc32fast::Hasher::new();
    h.update(&salt.to_le_bytes());
    h.update(&txn.to_le_bytes());
    h.update(&(payload.len() as u32).to_le_bytes());
    h.update(payload);
    h.finalize()
}

/// The checksum of a blob record's header. Its value is checked by the
/// transaction that refers to it.
fn blob_header_crc(salt: u64, len: u32) -> u32 {
    record_crc(salt, BLOB_MARK, &len.to_le_bytes())
}

/// A value in a decoded record.
enum Decoded {
    Bytes(Vec<u8>),
    /// A blob record's value: where it starts, its length and checksum.
    Blob {
        offset: u64,
        len: u32,
        crc: u32,
    },
}

fn decode_payload(payload: &[u8]) -> Result<Vec<(Vec<u8>, Option<Decoded>)>> {
    let bad = || Error::Corrupt("log record with a valid checksum is malformed".into());
    let mut pos = 0;
    let mut take = |n: usize| -> Result<&[u8]> {
        let out = payload.get(pos..pos + n).ok_or_else(bad)?;
        pos += n;
        Ok(out)
    };
    let u32_of = |b: &[u8]| u32::from_le_bytes(b.try_into().unwrap());
    let count = u32_of(take(4)?) as usize;
    let mut changes = Vec::with_capacity(count.min(1 << 16));
    for _ in 0..count {
        let tag = take(1)?[0];
        let klen = u32_of(take(4)?) as usize;
        let key = take(klen)?.to_vec();
        let value = match tag {
            TAG_PUT => {
                let vlen = u32_of(take(4)?) as usize;
                Some(Decoded::Bytes(take(vlen)?.to_vec()))
            }
            TAG_BLOB => {
                let offset = u64::from_le_bytes(take(8)?.try_into().unwrap());
                let len = u32_of(take(4)?);
                let crc = u32_of(take(4)?);
                Some(Decoded::Blob { offset, len, crc })
            }
            TAG_DELETE => None,
            _ => return Err(bad()),
        };
        changes.push((key, value));
    }
    if pos != payload.len() {
        return Err(bad());
    }
    Ok(changes)
}

/// Decodes a record payload, for fuzzing: never panics.
pub(crate) fn fuzz_payload(payload: &[u8]) {
    let _ = decode_payload(payload);
}

/// Builds a log from arbitrary bytes and opens it, for fuzzing. The input
/// is a flags byte, then operations, each `[op][len: u16][len bytes]`:
/// a transaction record, a blob record, a transaction that puts the last
/// blob (with its checksum right or wrong), or raw bytes. Records get valid
/// checksums, so the fuzzer reaches what recovery does with them. Opening
/// must never panic, replay consecutive transactions, and leave a log that
/// takes new records.
pub(crate) fn fuzz_log_file(data: &[u8]) {
    use crate::storage::vfs::MemStorage;
    let Some((&flags, mut rest)) = data.split_first() else {
        return;
    };
    let header = LogHeader {
        version: if flags & 1 == 0 { LOG_VERSION } else { 1 },
        generation: 1 + (flags >> 6) as u64,
        salt: 0x5eed,
        db_id: 7,
        base_txn: 0,
    };
    let storage = MemStorage::new();
    let write = |at: u64, bytes: &[u8]| storage.write_at(at, bytes).unwrap();
    write(slot_offset(header.generation), &header.encode());
    storage.set_size(RECORDS_START).unwrap();
    let mut pos = RECORDS_START;
    let mut txn = 1u64;
    let mut last_blob: Option<(u64, u32, u32)> = None;
    while rest.len() >= 3 {
        let op = rest[0];
        let len = (u16::from_le_bytes([rest[1], rest[2]]) as usize).min(rest.len() - 3);
        let body = &rest[3..3 + len];
        rest = &rest[3 + len..];
        let record = |pos: &mut u64, txn_field: u64, crc: u32, body: &[u8]| {
            let mut head = [0u8; RECORD_HEADER];
            head[0..4].copy_from_slice(&(body.len() as u32).to_le_bytes());
            head[4..8].copy_from_slice(&crc.to_le_bytes());
            head[8..16].copy_from_slice(&txn_field.to_le_bytes());
            write(*pos, &head);
            write(*pos + RECORD_HEADER as u64, body);
            *pos += (RECORD_HEADER + body.len()) as u64;
        };
        match op % 4 {
            0 => {
                record(&mut pos, txn, record_crc(header.salt, txn, body), body);
                txn += 1;
            }
            1 => {
                let len = body.len() as u32;
                last_blob = Some((pos + RECORD_HEADER as u64, len, crc32fast::hash(body)));
                record(&mut pos, BLOB_MARK, blob_header_crc(header.salt, len), body);
            }
            2 => {
                let Some((offset, len, crc)) = last_blob else {
                    continue;
                };
                let crc = if op & 4 == 0 { crc } else { !crc };
                let mut payload = Vec::new();
                payload.extend(1u32.to_le_bytes());
                payload.push(TAG_BLOB);
                payload.extend(1u32.to_le_bytes());
                payload.push(b'k');
                payload.extend(offset.to_le_bytes());
                payload.extend(len.to_le_bytes());
                payload.extend(crc.to_le_bytes());
                record(
                    &mut pos,
                    txn,
                    record_crc(header.salt, txn, &payload),
                    &payload,
                );
                txn += 1;
            }
            _ => {
                write(pos, body);
                pos += body.len() as u64;
            }
        }
    }
    let checkpoint = ((flags >> 1) & 7) as u64;
    let Ok((log, replay)) = Log::open(storage, 7, checkpoint, flags & 0x10 != 0) else {
        return;
    };
    for (i, (t, changes)) in replay.iter().enumerate() {
        assert_eq!(*t, checkpoint + 1 + i as u64, "replayed in order");
        for value in changes.iter().filter_map(|(_, v)| v.as_ref()) {
            // A replayed blob was verified: it reads back intact.
            value.to_vec().expect("a replayed value reads back");
        }
    }
    let last = log.last_txn().max(checkpoint);
    log.ensure_fresh(last).unwrap();
    let next = log.append(&[(b"after".to_vec(), Some(Data::Inline(b"ok".to_vec())))]);
    assert_eq!(next.unwrap(), last + 1, "numbering continues");
    let image = MemStorage::from_vec(log.storage().to_vec());
    let (_, replay) = Log::open(image, 7, last, false).unwrap();
    assert_eq!(replay.len(), 1, "the new record replays");
}

/// Where a committed or pending blob's value is in a log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LogRef {
    /// Identifies the log (the address of its shared state).
    log: usize,
    generation: u64,
    /// Where the value starts.
    offset: u64,
    len: u32,
    crc: u32,
}

/// What blobs share with the log.
struct Shared<S: Storage> {
    storage: S,
    /// The current generation. Blob reads hold it for reading, a reset for
    /// writing, so a blob is never read while its bytes are discarded.
    generation: RwLock<u64>,
}

impl<S: Storage> Shared<S> {
    fn id(self: &Arc<Self>) -> usize {
        Arc::as_ptr(self) as *const () as usize
    }
}

/// A blob record's value, read from the log.
struct LogBlob<S: Storage> {
    shared: Arc<Shared<S>>,
    at: LogRef,
}

impl<S: Storage + 'static> BlobSource for LogBlob<S> {
    fn len(&self) -> u64 {
        self.at.len as u64
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        if offset
            .checked_add(buf.len() as u64)
            .is_none_or(|end| end > self.len())
        {
            return Err(Error::InvalidArgument("read past the end of a value"));
        }
        let generation = self
            .shared
            .generation
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        if *generation != self.at.generation {
            return Err(Error::Stale);
        }
        self.shared.storage.read_at(self.at.offset + offset, buf)
    }

    fn checksum(&self) -> Option<u32> {
        Some(self.at.crc)
    }

    fn log_ref(&self) -> Option<LogRef> {
        Some(self.at)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

struct LogState {
    header: LogHeader,
    /// Where the next record goes.
    end: u64,
    /// The last transaction appended.
    appended: u64,
    /// The last transaction known to be on disk.
    durable: u64,
    /// The file size as far as appends are concerned: bytes up to here exist
    /// or are reserved for a blob.
    allocated: u64,
    /// Where this generation's header is.
    header_slot: u64,
    /// The slot whose header is known to be on disk, if any: a reset must
    /// not write over it. Unknown after opening, until the first sync.
    durable_slot: Option<u64>,
    /// True while this generation's header is written, the file truncated
    /// behind it, and nothing appended since. Only then is the log known
    /// to hold no stale bytes.
    pristine: bool,
    /// Blobs written but not yet committed or dropped.
    pinned: usize,
    /// True if a blob may have been written since the last reset.
    blobs: bool,
    syncing: bool,
    poisoned: bool,
}

/// The append-only log. Shareable between threads: appends are serialized,
/// and concurrent [`Log::sync_through`] calls share syncs.
pub struct Log<S: Storage> {
    shared: Arc<Shared<S>>,
    state: Mutex<LogState>,
    synced: Condvar,
}

impl<S: Storage> Log<S> {
    /// Starts an empty log on `storage`, discarding anything in it. The
    /// first record will be transaction `base_txn + 1`.
    pub fn create(storage: S, db_id: u64, base_txn: u64) -> Result<Self> {
        let header = LogHeader {
            version: LOG_VERSION,
            generation: 1,
            salt: crate::storage::random_u64(),
            db_id,
            base_txn,
        };
        storage.set_size(0)?;
        storage.write_at(slot_offset(header.generation), &header.encode())?;
        storage.set_size(RECORDS_START)?;
        storage.sync()?;
        let log = Log::with_state(
            Log::share(storage, &header),
            header,
            RECORDS_START,
            RECORDS_START,
            true,
        );
        {
            let mut s = log.lock();
            s.durable_slot = Some(s.header_slot);
        }
        Ok(log)
    }

    fn share(storage: S, header: &LogHeader) -> Arc<Shared<S>> {
        Arc::new(Shared {
            storage,
            generation: RwLock::new(header.generation),
        })
    }

    fn with_state(
        shared: Arc<Shared<S>>,
        header: LogHeader,
        end: u64,
        allocated: u64,
        pristine: bool,
    ) -> Self {
        Log {
            shared,
            state: Mutex::new(LogState {
                header,
                end,
                appended: header.base_txn,
                durable: header.base_txn,
                allocated,
                header_slot: slot_offset(header.generation),
                durable_slot: None,
                pristine,
                pinned: 0,
                // A pristine log holds nothing; any other may hold blobs.
                blobs: !pristine,
                syncing: false,
                poisoned: false,
            }),
            synced: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, LogState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Resets the log so the next record is transaction `base_txn + 1`, unless
    /// it is already empty, starts there, and has the current version. The
    /// caller must have made every transaction up to `base_txn` durable
    /// elsewhere (a checkpoint), and must hold no blob.
    pub fn ensure_fresh(&self, base_txn: u64) -> Result<()> {
        let fresh = {
            let s = self.lock();
            s.pristine && s.header.base_txn == base_txn && s.header.version == LOG_VERSION
        };
        if fresh {
            return Ok(());
        }
        if self.reset(base_txn)? {
            Ok(())
        } else {
            Err(Error::InvalidArgument(
                "cannot reset a log with pending blobs",
            ))
        }
    }

    /// Starts a new generation: new salt, no records, next transaction
    /// `base_txn + 1`. The caller must have made every transaction up to
    /// `base_txn` durable elsewhere (a checkpoint). Returns `false`, doing
    /// nothing, while a blob is pinned: resetting would discard it.
    ///
    /// The reset is not synced (see "Resets" in the module documentation),
    /// except the first one after opening, which first syncs the header it
    /// found.
    pub fn reset(&self, base_txn: u64) -> Result<bool> {
        let mut s = self.lock();
        if s.poisoned {
            return Err(Error::Poisoned);
        }
        if s.pinned > 0 {
            return Ok(false);
        }
        let header = LogHeader {
            version: LOG_VERSION,
            generation: s.header.generation + 1,
            salt: crate::storage::random_u64(),
            db_id: s.header.db_id,
            base_txn,
        };
        // Waits for blob reads in progress, and fails the later ones.
        let mut generation = self
            .shared
            .generation
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        *generation = header.generation;
        let storage = &self.shared.storage;
        let durable_slot = match s.durable_slot {
            Some(slot) => slot,
            None => {
                if let Err(e) = storage.sync() {
                    s.poisoned = true;
                    return Err(e);
                }
                s.header_slot
            }
        };
        s.durable_slot = Some(durable_slot);
        let slot = other_slot(durable_slot);
        // Header first: once it lands, old records fail the new salt, so
        // losing the truncation in a crash is harmless.
        let result = storage
            .write_at(slot, &header.encode())
            .and_then(|_| storage.set_size(RECORDS_START));
        if let Err(e) = result {
            s.poisoned = true;
            return Err(e);
        }
        s.header = header;
        s.header_slot = slot;
        s.end = RECORDS_START;
        s.allocated = RECORDS_START;
        s.pristine = true;
        s.blobs = false;
        s.appended = base_txn;
        s.durable = base_txn;
        Ok(true)
    }

    /// Where a blob of this log's current generation is, or `None` if `blob`
    /// is anything else.
    fn own_blob(&self, blob: &Blob, generation: u64) -> Option<LogRef> {
        blob.source()
            .log_ref()
            .filter(|r| r.log == self.shared.id() && r.generation == generation)
    }

    fn encode_payload(&self, changes: &[Change], generation: u64) -> Result<Vec<u8>> {
        let too_big = || Error::InvalidArgument("transaction too large for one log record");
        let len32 = |n: usize| u32::try_from(n).map_err(|_| too_big());
        // Room for the record header, filled in by `append`.
        let mut out = vec![0u8; RECORD_HEADER];
        out.extend(len32(changes.len())?.to_le_bytes());
        for (key, value) in changes {
            let tag = match value {
                None => TAG_DELETE,
                Some(Data::Blob(b)) if self.own_blob(b, generation).is_some() => TAG_BLOB,
                Some(_) => TAG_PUT,
            };
            out.push(tag);
            out.extend(len32(key.len())?.to_le_bytes());
            out.extend(key);
            match value {
                None => {}
                Some(Data::Inline(v)) => {
                    out.extend(len32(v.len())?.to_le_bytes());
                    out.extend(v);
                }
                Some(Data::Blob(b)) => match self.own_blob(b, generation) {
                    Some(r) => {
                        out.extend(r.offset.to_le_bytes());
                        out.extend(r.len.to_le_bytes());
                        out.extend(r.crc.to_le_bytes());
                    }
                    // A blob from elsewhere is copied into the record.
                    None => {
                        let len = usize::try_from(b.len()).map_err(|_| too_big())?;
                        if out.len() + len > MAX_RECORD {
                            return Err(too_big());
                        }
                        out.extend(len32(len)?.to_le_bytes());
                        out.extend(b.to_vec()?);
                    }
                },
            }
            if out.len() - RECORD_HEADER > MAX_RECORD {
                return Err(too_big());
            }
        }
        Ok(out)
    }

    /// Appends a transaction and returns its number. The record is written
    /// but not synced: see [`Log::sync_through`]. Blobs of this log are
    /// recorded by reference; any other blob is copied into the record.
    pub fn append(&self, changes: &[Change]) -> Result<u64> {
        let generation = self.lock().header.generation;
        let mut record = self.encode_payload(changes, generation)?;
        let payload_len = record.len() - RECORD_HEADER;
        let mut s = self.lock();
        if s.poisoned {
            return Err(Error::Poisoned);
        }
        if s.header.generation != generation {
            // Only an unpinned blob could have moved; the store pins them.
            return Err(Error::Stale);
        }
        let txn = s.appended + 1;
        let crc = record_crc(s.header.salt, txn, &record[RECORD_HEADER..]);
        record[0..4].copy_from_slice(&(payload_len as u32).to_le_bytes());
        record[4..8].copy_from_slice(&crc.to_le_bytes());
        record[8..16].copy_from_slice(&txn.to_le_bytes());
        let end = s.end + record.len() as u64;
        let grow_to = (end > s.allocated).then(|| end.div_ceil(GROW) * GROW);
        let storage = &self.shared.storage;
        let result = grow_to
            .map_or(Ok(()), |to| {
                let zeros = vec![0u8; (to - s.allocated) as usize];
                storage.write_at(s.allocated, &zeros)
            })
            .and_then(|_| storage.write_at(s.end, &record));
        if let Err(e) = result {
            s.poisoned = true;
            return Err(e);
        }
        if let Some(to) = grow_to {
            s.allocated = to;
        }
        s.end = end;
        s.appended = txn;
        s.pristine = false;
        Ok(txn)
    }

    /// Returns once transaction `txn` and everything before it is durable,
    /// sharing a sync with concurrent callers when possible.
    pub fn sync_through(&self, txn: u64) -> Result<()> {
        let mut s = self.lock();
        loop {
            if s.durable >= txn {
                return Ok(());
            }
            if s.poisoned {
                return Err(Error::Poisoned);
            }
            if s.syncing {
                s = self.synced.wait(s).unwrap_or_else(PoisonError::into_inner);
                continue;
            }
            // Lead a sync. It covers what was appended before it starts,
            // and the header, unless a reset writes a new one meanwhile.
            s.syncing = true;
            let target = s.appended;
            let generation = s.header.generation;
            drop(s);
            let result = self.shared.storage.sync();
            s = self.lock();
            s.syncing = false;
            match result {
                Ok(()) => {
                    s.durable = s.durable.max(target);
                    if s.header.generation == generation {
                        s.durable_slot = Some(s.header_slot);
                    }
                }
                Err(_) => s.poisoned = true,
            }
            self.synced.notify_all();
            result?;
        }
    }

    /// Makes every appended transaction durable.
    pub fn sync_all(&self) -> Result<()> {
        let target = self.lock().appended;
        self.sync_through(target)
    }

    /// Releases `count` blobs pinned by [`Log::write_blob`], once the
    /// transaction that wrote them has committed or been dropped.
    pub fn unpin(&self, count: usize) {
        if count > 0 {
            let mut s = self.lock();
            s.pinned = s.pinned.checked_sub(count).expect("pinned blobs");
        }
    }

    /// True while a blob is pinned, which postpones resets.
    pub fn is_pinned(&self) -> bool {
        self.lock().pinned > 0
    }

    /// True if a blob may have been written since the last reset, so a
    /// reset may move a value someone still holds. Assumed after opening a
    /// log with records.
    pub fn has_blobs(&self) -> bool {
        self.lock().blobs
    }

    /// The last transaction appended.
    pub fn last_txn(&self) -> u64 {
        self.lock().appended
    }

    /// The transaction the log's records continue from.
    pub fn base_txn(&self) -> u64 {
        self.lock().header.base_txn
    }

    /// The last transaction known to be durable in the log.
    pub fn durable_txn(&self) -> u64 {
        self.lock().durable
    }

    /// Bytes of records since the last reset, blobs included.
    pub fn records_len(&self) -> u64 {
        self.lock().end - RECORDS_START
    }

    /// True after a failed write or sync: the log must be reopened.
    pub fn is_poisoned(&self) -> bool {
        self.lock().poisoned
    }

    pub fn storage(&self) -> &S {
        &self.shared.storage
    }
}

impl<S: Storage + 'static> Log<S> {
    /// Opens the log of database `db_id`, whose tree already includes every
    /// transaction up to `checkpoint_txn`. Returns the log and the later
    /// transactions to replay, in order. Their large values stay in the log,
    /// as blobs, and must be copied out before the log is reset.
    ///
    /// A log with no valid header is recreated if it is empty, or if
    /// `fresh_db` says the database has never committed anything, which is
    /// how a crash while creating the log looks. Otherwise it is corrupt.
    ///
    /// Call [`Log::ensure_fresh`] once the replayed transactions are
    /// checkpointed, before appending.
    pub fn open(
        storage: S,
        db_id: u64,
        checkpoint_txn: u64,
        fresh_db: bool,
    ) -> Result<(Self, Replay)> {
        let size = storage.size()?;
        let header = if size < RECORDS_START {
            None
        } else {
            let mut buf = [0u8; 2 * SLOT_SIZE];
            storage.read_at(0, &mut buf)?;
            let slots = [
                LogHeader::decode(&buf[..SLOT_SIZE]),
                LogHeader::decode(&buf[SLOT_SIZE..]),
            ];
            if let Some(v) = slots.iter().find_map(|s| match s {
                Slot::Unsupported(v) => Some(*v),
                _ => None,
            }) {
                return Err(Error::UnsupportedVersion(v));
            }
            slots
                .iter()
                .enumerate()
                .filter_map(|(i, s)| match s {
                    Slot::Valid(h) => Some((*h, (i * SLOT_SIZE) as u64)),
                    _ => None,
                })
                .max_by_key(|(h, _)| h.generation)
        };
        let Some((header, header_slot)) = header else {
            if size == 0 || fresh_db {
                return Ok((Log::create(storage, db_id, checkpoint_txn)?, Vec::new()));
            }
            return Err(Error::Corrupt("log header is damaged".into()));
        };
        if header.db_id != db_id {
            return Err(Error::Corrupt(
                "log file belongs to another database".into(),
            ));
        }
        // A log may start after the checkpoint: the second segment of a
        // checkpoint in progress (see `crate::storage::segments`), which
        // checks that the two together continue the tree.

        let shared = Log::share(storage, &header);
        let storage = &shared.storage;
        let mut replay = Vec::new();
        // Blob records seen so far: where each value starts, and its length.
        let mut blobs = HashMap::new();
        let mut expected = header.base_txn + 1;
        let mut pos = RECORDS_START;
        'scan: while pos + RECORD_HEADER as u64 <= size {
            let mut head = [0u8; RECORD_HEADER];
            storage.read_at(pos, &mut head)?;
            let len = u32::from_le_bytes(head[0..4].try_into().unwrap());
            let crc = u32::from_le_bytes(head[4..8].try_into().unwrap());
            let txn = u64::from_le_bytes(head[8..16].try_into().unwrap());
            let body = pos + RECORD_HEADER as u64;
            if txn == BLOB_MARK && header.version >= 2 {
                if crc != blob_header_crc(header.salt, len) || body + len as u64 > size {
                    break;
                }
                blobs.insert(body, len);
                pos = body + len as u64;
                continue;
            }
            let len = len as usize;
            if len > MAX_RECORD || body + len as u64 > size || txn != expected {
                break;
            }
            let mut payload = vec![0u8; len];
            storage.read_at(body, &mut payload)?;
            if record_crc(header.salt, txn, &payload) != crc {
                break;
            }
            if txn > checkpoint_txn {
                let mut changes = Vec::new();
                for (key, value) in decode_payload(&payload)? {
                    let value = match value {
                        None => None,
                        Some(Decoded::Bytes(v)) => Some(Data::Inline(v)),
                        Some(Decoded::Blob { offset, len, crc }) => {
                            if blobs.get(&offset) != Some(&len) {
                                return Err(Error::Corrupt(
                                    "log record refers to a missing blob".into(),
                                ));
                            }
                            if !blob_intact(storage, offset, len, crc)? {
                                break 'scan; // lost in a crash: never synced
                            }
                            let at = LogRef {
                                log: shared.id(),
                                generation: header.generation,
                                offset,
                                len,
                                crc,
                            };
                            Some(Data::Blob(Blob::new(LogBlob {
                                shared: shared.clone(),
                                at,
                            })))
                        }
                    };
                    changes.push((key, value));
                }
                replay.push((txn, changes));
            }
            expected += 1;
            pos = body + len as u64;
        }
        let log = Log::with_state(shared, header, pos, size.max(pos), false);
        {
            let mut s = log.lock();
            s.header_slot = header_slot;
            s.appended = expected - 1;
            s.durable = expected - 1;
        }
        Ok((log, replay))
    }

    /// Writes `value` to the log as a blob record, and returns a blob that
    /// reads it back. The blob is pinned until [`Log::unpin`]: commit it, by
    /// passing it to [`Log::append`], before unpinning it.
    pub fn write_blob(&self, value: &[u8]) -> Result<Blob> {
        let (at, guard) = self.reserve_blob(value.len() as u64)?;
        for (i, chunk) in value.chunks(READ_CHUNK).enumerate() {
            self.write_blob_part(at.offset + (i * READ_CHUNK) as u64, chunk)?;
        }
        Ok(guard.finish(crc32fast::hash(value)))
    }

    /// Like [`Log::write_blob`], with the value's `len` bytes read from
    /// `reader`. Fails if the reader ends early.
    pub fn write_blob_from(&self, len: u64, mut reader: impl std::io::Read) -> Result<Blob> {
        let (at, guard) = self.reserve_blob(len)?;
        let mut buf = vec![0u8; READ_CHUNK.min(len as usize)];
        let mut crc = crc32fast::Hasher::new();
        let mut done = 0u64;
        while done < len {
            let n = (len - done).min(buf.len() as u64) as usize;
            reader.read_exact(&mut buf[..n])?;
            crc.update(&buf[..n]);
            self.write_blob_part(at.offset + done, &buf[..n])?;
            done += n as u64;
        }
        Ok(guard.finish(crc.finalize()))
    }

    /// Reserves room for a blob of `len` bytes, writes its header, and pins
    /// it. The guard unpins it unless it is finished.
    fn reserve_blob(&self, len: u64) -> Result<(LogRef, Reserved<'_, S>)> {
        if len > MAX_BLOB {
            return Err(Error::InvalidArgument("value too large"));
        }
        let mut s = self.lock();
        if s.poisoned {
            return Err(Error::Poisoned);
        }
        let len32 = len as u32;
        let mut head = [0u8; RECORD_HEADER];
        head[0..4].copy_from_slice(&len32.to_le_bytes());
        head[4..8].copy_from_slice(&blob_header_crc(s.header.salt, len32).to_le_bytes());
        head[8..16].copy_from_slice(&BLOB_MARK.to_le_bytes());
        if let Err(e) = self.shared.storage.write_at(s.end, &head) {
            s.poisoned = true;
            return Err(e);
        }
        let at = LogRef {
            log: self.shared.id(),
            generation: s.header.generation,
            offset: s.end + RECORD_HEADER as u64,
            len: len32,
            crc: 0,
        };
        s.end = at.offset + len;
        // Later appends must not zero-fill over the value being written.
        s.allocated = s.allocated.max(s.end);
        s.pristine = false;
        s.pinned += 1;
        s.blobs = true;
        Ok((
            at,
            Reserved {
                log: self,
                at,
                done: false,
            },
        ))
    }

    fn write_blob_part(&self, offset: u64, bytes: &[u8]) -> Result<()> {
        self.shared
            .storage
            .write_at(offset, bytes)
            .inspect_err(|_| {
                self.lock().poisoned = true;
            })
    }
}

/// A blob being written. Dropped unfinished (on an error), it unpins it.
struct Reserved<'a, S: Storage> {
    log: &'a Log<S>,
    at: LogRef,
    done: bool,
}

impl<S: Storage + 'static> Reserved<'_, S> {
    fn finish(mut self, crc: u32) -> Blob {
        self.done = true;
        Blob::new(LogBlob {
            shared: self.log.shared.clone(),
            at: LogRef { crc, ..self.at },
        })
    }
}

impl<S: Storage> Drop for Reserved<'_, S> {
    fn drop(&mut self) {
        if !self.done {
            self.log.unpin(1);
        }
    }
}

/// True if the blob value at `offset` matches its checksum.
fn blob_intact<S: Storage>(storage: &S, offset: u64, len: u32, crc: u32) -> Result<bool> {
    let mut h = crc32fast::Hasher::new();
    let mut buf = vec![0u8; READ_CHUNK.min(len as usize)];
    let mut done = 0u64;
    while done < len as u64 {
        let n = (len as u64 - done).min(buf.len() as u64) as usize;
        storage.read_at(offset + done, &mut buf[..n])?;
        h.update(&buf[..n]);
        done += n as u64;
    }
    Ok(h.finalize() == crc)
}

/// Where a new log puts the header of `generation`.
fn slot_offset(generation: u64) -> u64 {
    (generation % 2) * SLOT_SIZE as u64
}

fn other_slot(slot: u64) -> u64 {
    SLOT_SIZE as u64 - slot
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::faulty::{CrashMode, FaultyStorage};
    use crate::storage::vfs::MemStorage;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn put(k: &str, v: &str) -> Change {
        (
            k.as_bytes().to_vec(),
            Some(Data::Inline(v.as_bytes().to_vec())),
        )
    }

    fn del(k: &str) -> Change {
        (k.as_bytes().to_vec(), None)
    }

    fn reopen(log: &Log<MemStorage>, checkpoint: u64) -> Result<(Log<MemStorage>, Replay)> {
        Log::open(
            MemStorage::from_vec(log.storage().to_vec()),
            7,
            checkpoint,
            false,
        )
    }

    #[test]
    fn records_replay_in_order() {
        let log = Log::create(MemStorage::new(), 7, 10).unwrap();
        assert_eq!(log.append(&[put("a", "1"), del("b")]).unwrap(), 11);
        assert_eq!(log.append(&[]).unwrap(), 12);
        assert_eq!(log.append(&[put("c", "")]).unwrap(), 13);
        log.sync_all().unwrap();
        assert_eq!(log.durable_txn(), 13);

        let (reopened, replay) = reopen(&log, 10).unwrap();
        assert_eq!(
            replay,
            vec![
                (11, vec![put("a", "1"), del("b")]),
                (12, vec![]),
                (13, vec![put("c", "")]),
            ]
        );
        assert_eq!(reopened.last_txn(), 13);

        // Transactions already in the tree are not replayed.
        let (_, replay) = reopen(&log, 12).unwrap();
        assert_eq!(replay.iter().map(|r| r.0).collect::<Vec<_>>(), vec![13]);
    }

    #[test]
    fn a_torn_tail_ends_the_log() {
        let log = Log::create(MemStorage::new(), 7, 0).unwrap();
        log.append(&[put("a", "1")]).unwrap();
        log.append(&[put("b", "2")]).unwrap();
        let end = log.lock().end as usize; // the file continues with zeros
        let mut bytes = log.storage().to_vec();
        assert!(bytes.len() > end, "the log grows ahead of its records");
        bytes[end - 1] ^= 1; // corrupt the second record's payload
        let (_, replay) = Log::open(MemStorage::from_vec(bytes.clone()), 7, 0, false).unwrap();
        assert_eq!(replay.len(), 1);
        bytes[end - 1] ^= 1;
        bytes.truncate(end - 3); // or cut it short
        let (_, replay) = Log::open(MemStorage::from_vec(bytes.clone()), 7, 0, false).unwrap();
        assert_eq!(replay.len(), 1);
        let mut intact = log.storage().to_vec();
        let (_, replay) = Log::open(MemStorage::from_vec(intact.clone()), 7, 0, false).unwrap();
        assert_eq!(
            replay.len(),
            2,
            "zero padding after the records is not an error"
        );
        intact.truncate(end);
        let (_, replay) = Log::open(MemStorage::from_vec(intact), 7, 0, false).unwrap();
        assert_eq!(replay.len(), 2);
    }

    #[test]
    fn records_from_before_a_reset_never_count() {
        let log = Log::create(MemStorage::new(), 7, 0).unwrap();
        for _ in 0..3 {
            log.append(&[put("old", "x")]).unwrap();
        }
        let stale = log.storage().to_vec();
        log.reset(3).unwrap();
        // Simulate a reset whose truncation was lost: the old records are
        // still in the file behind the new header.
        let mut bytes = log.storage().to_vec();
        bytes.extend_from_slice(&stale[RECORDS_START as usize..]);
        let (_, replay) = Log::open(MemStorage::from_vec(bytes), 7, 3, false).unwrap();
        assert!(replay.is_empty());
    }

    /// The case the salt exists for. A crash tears record 2 but leaves
    /// record 3 intact. Recovery replays record 1 and resets, but the reset's
    /// truncation is lost. The next generation's first record (also number 2)
    /// happens to end exactly where the stale record 3 begins, so a reader
    /// that ignored the salt would replay a transaction that was never
    /// acknowledged.
    #[test]
    fn a_stale_record_behind_a_new_one_is_not_replayed() {
        let log = Log::create(MemStorage::new(), 7, 0).unwrap();
        log.append(&[put("a", "1")]).unwrap();
        log.append(&[put("b", &"x".repeat(100))]).unwrap();
        let stale_end = log.lock().end;
        log.append(&[put("stale", "never acknowledged")]).unwrap();
        let mut old = log.storage().to_vec();
        let r3_start = stale_end as usize;
        old[r3_start - 1] ^= 1; // tear record 2

        let (log, replay) = Log::open(MemStorage::from_vec(old.clone()), 7, 0, false).unwrap();
        assert_eq!(replay.len(), 1);
        log.reset(1).unwrap();
        // The truncation was lost: put the old records back behind the new
        // header, then append a record exactly as long as records 1 and 2.
        let mut bytes = log.storage().to_vec();
        bytes.extend_from_slice(&old[RECORDS_START as usize..]);
        let size = bytes.len() as u64;
        let header = log.lock().header;
        let log = Log::with_state(
            Log::share(MemStorage::from_vec(bytes), &header),
            header,
            RECORDS_START,
            size,
            false,
        );
        log.lock().appended = 1;
        let filler = r3_start - RECORDS_START as usize - RECORD_HEADER - (4 + 1 + 4 + 1 + 4);
        log.append(&[put("c", &"y".repeat(filler))]).unwrap();
        assert_eq!(
            log.lock().end as usize,
            r3_start,
            "the layout this test needs"
        );

        let (_, replay) =
            Log::open(MemStorage::from_vec(log.storage().to_vec()), 7, 1, false).unwrap();
        assert_eq!(replay.iter().map(|r| r.0).collect::<Vec<_>>(), vec![2]);
    }

    /// The case `ensure_fresh` after recovery exists for. A crash tears the
    /// first record of a generation and leaves the second intact. Nothing is
    /// replayed, so the log looks empty. Without a reset (and a new salt),
    /// the next record would go where the torn one was and, being exactly as
    /// long, would lead a later recovery straight into the stale second one.
    #[test]
    fn recovery_resets_even_when_nothing_was_replayed() {
        let log = Log::create(MemStorage::new(), 7, 0).unwrap();
        log.append(&[put("a", "first")]).unwrap();
        let first_end = log.lock().end as usize;
        log.append(&[put("stale", "never acknowledged")]).unwrap();
        let mut bytes = log.storage().to_vec();
        bytes[first_end - 1] ^= 1; // tear record 1

        let (log, replay) = Log::open(MemStorage::from_vec(bytes), 7, 0, false).unwrap();
        assert!(replay.is_empty());
        log.ensure_fresh(0).unwrap();
        assert_eq!(log.lock().header.generation, 2, "recovery must reset");
        log.append(&[put("b", "other")]).unwrap(); // same length as record 1
        assert_eq!(log.lock().end as usize, first_end);

        let (_, replay) =
            Log::open(MemStorage::from_vec(log.storage().to_vec()), 7, 0, false).unwrap();
        assert_eq!(replay.len(), 1, "only the new record");
    }

    /// The case the sequence check exists for: a record with a valid
    /// checksum that appears twice is replayed once.
    #[test]
    fn a_duplicated_record_is_replayed_once() {
        let log = Log::create(MemStorage::new(), 7, 0).unwrap();
        log.append(&[put("a", "1")]).unwrap();
        let mut bytes = log.storage().to_vec();
        let record = bytes[RECORDS_START as usize..].to_vec();
        bytes.extend_from_slice(&record);
        let (_, replay) = Log::open(MemStorage::from_vec(bytes), 7, 0, false).unwrap();
        assert_eq!(replay.len(), 1);
    }

    #[test]
    fn rejects_foreign_and_inconsistent_logs() {
        let log = Log::create(MemStorage::new(), 7, 5).unwrap();
        let bytes = log.storage().to_vec();
        let open = |db_id, checkpoint, fresh| {
            Log::open(
                MemStorage::from_vec(bytes.clone()),
                db_id,
                checkpoint,
                fresh,
            )
            .map(|_| ())
        };
        assert!(
            matches!(open(8, 5, false), Err(Error::Corrupt(_))),
            "another database"
        );
        // A log that starts after the tree is one segment of two: see
        // `Segments::open`, which checks the pair.
        assert!(open(7, 5, false).is_ok());

        let mut damaged = bytes.clone();
        damaged[SLOT_SIZE + 20] ^= 1; // generation 1 lives in slot B
        let damaged_open =
            |fresh| Log::open(MemStorage::from_vec(damaged.clone()), 7, 5, fresh).map(|_| ());
        assert!(matches!(damaged_open(false), Err(Error::Corrupt(_))));
        assert!(
            damaged_open(true).is_ok(),
            "a fresh database recreates its log"
        );
        assert!(
            Log::open(MemStorage::new(), 7, 0, false).is_ok(),
            "an empty file is a new log"
        );
    }

    #[test]
    fn ensure_fresh_only_resets_when_needed() {
        let log = Log::create(MemStorage::new(), 7, 0).unwrap();
        log.ensure_fresh(0).unwrap();
        assert_eq!(log.lock().header.generation, 1, "already fresh");
        log.append(&[put("a", "1")]).unwrap();
        log.ensure_fresh(1).unwrap();
        assert_eq!(log.lock().header.generation, 2);
        assert_eq!(log.append(&[]).unwrap(), 2, "numbering continues");
    }

    #[test]
    fn a_failed_sync_poisons_the_log() {
        let log = Log::create(FaultyStorage::new(), 7, 0).unwrap();
        let txn = log.append(&[put("a", "1")]).unwrap();
        log.storage().fail_syncs(1);
        assert!(log.sync_through(txn).is_err());
        assert!(log.is_poisoned());
        assert!(matches!(log.sync_through(txn), Err(Error::Poisoned)));
        assert!(matches!(log.append(&[]), Err(Error::Poisoned)));
        // Nothing from after the failed sync can be trusted to be on disk.
        let image = log.storage().crash_image(CrashMode::KeepUnsynced);
        let (_, replay) = Log::open(FaultyStorage::from_vec(image), 7, 0, false).unwrap();
        assert!(replay.is_empty());
    }

    fn blob_put(k: &str, b: &Blob) -> Change {
        (k.as_bytes().to_vec(), Some(Data::Blob(b.clone())))
    }

    fn bytes(n: usize, seed: u8) -> Vec<u8> {
        (0..n).map(|i| (i as u8).wrapping_mul(31) ^ seed).collect()
    }

    #[test]
    fn blobs_are_recorded_by_reference_and_replayed() {
        let log = Log::create(MemStorage::new(), 7, 0).unwrap();
        let big = bytes(3 * READ_CHUNK + 17, 1);
        let a = log.write_blob(&big).unwrap();
        let b = log
            .write_blob_from(1000, std::io::Cursor::new(bytes(1000, 2)))
            .unwrap();
        assert!(log.is_pinned());
        // Another transaction commits while the blobs wait for theirs.
        log.append(&[put("other", "x")]).unwrap();
        let end = log.lock().end;
        log.append(&[blob_put("a", &a), blob_put("b", &b), del("c")])
            .unwrap();
        let record = log.lock().end - end;
        assert!(
            record < 200,
            "the record refers to the blobs: {record} bytes"
        );
        log.unpin(2);
        assert!(!log.is_pinned());
        assert_eq!(a.to_vec().unwrap(), big);

        let (reopened, replay) = reopen(&log, 0).unwrap();
        assert_eq!(replay.len(), 2);
        let changes = &replay[1].1;
        let Some(Data::Blob(a2)) = &changes[0].1 else {
            panic!("expected a blob, got {:?}", changes[0].1);
        };
        assert_eq!(a2.to_vec().unwrap(), big);
        assert_eq!(
            changes[1].1.as_ref().unwrap().to_vec().unwrap(),
            bytes(1000, 2)
        );
        assert_eq!(changes[2], del("c"));
        // A reset moves the blobs: readers of the old ones must look again.
        assert!(reopened.reset(2).unwrap());
        assert!(matches!(a2.read_at(0, &mut [0u8; 4]), Err(Error::Stale)));
    }

    #[test]
    fn a_reset_waits_for_pinned_blobs() {
        let log = Log::create(MemStorage::new(), 7, 0).unwrap();
        let blob = log.write_blob(b"pending").unwrap();
        assert!(!log.reset(0).unwrap(), "would discard a pending blob");
        log.append(&[blob_put("k", &blob)]).unwrap();
        log.unpin(1);
        assert!(log.reset(1).unwrap());
        // A blob whose reader failed is unpinned at once.
        let short = std::io::Cursor::new(vec![0u8; 10]);
        assert!(log.write_blob_from(100, short).is_err());
        assert!(!log.is_pinned());
        assert!(!log.is_poisoned());
    }

    #[test]
    fn a_damaged_blob_ends_the_log_at_its_transaction() {
        let log = Log::create(MemStorage::new(), 7, 0).unwrap();
        log.append(&[put("a", "1")]).unwrap();
        let blob = log.write_blob(&bytes(5000, 3)).unwrap();
        let blob_at = log.lock().end as usize - 5000;
        log.append(&[blob_put("b", &blob)]).unwrap();
        log.append(&[put("c", "3")]).unwrap();
        log.unpin(1);
        let mut image = log.storage().to_vec();
        assert_eq!(reopen(&log, 0).unwrap().1.len(), 3);
        // A blob lost in a crash: its transaction was never synced.
        image[blob_at + 4000] ^= 1;
        let (_, replay) = Log::open(MemStorage::from_vec(image.clone()), 7, 0, false).unwrap();
        assert_eq!(replay.len(), 1);
        // Already checkpointed, it is not even read.
        let (_, replay) = Log::open(MemStorage::from_vec(image.clone()), 7, 2, false).unwrap();
        assert_eq!(replay.len(), 1, "transaction 3 only");
        // A torn blob header ends the log before it.
        image[blob_at + 4000] ^= 1;
        image[blob_at - 2] ^= 1;
        let (_, replay) = Log::open(MemStorage::from_vec(image), 7, 0, false).unwrap();
        assert_eq!(replay.len(), 1);
    }

    #[test]
    fn appends_do_not_zero_fill_over_a_blob_being_written() {
        let log = Arc::new(Log::create(MemStorage::new(), 7, 0).unwrap());
        // Far past the zero-filled chunk the log has allocated.
        let big = bytes(3 * GROW as usize, 4);
        let (at, guard) = log.reserve_blob(big.len() as u64).unwrap();
        // Another commit appends while the blob's bytes are still unwritten.
        log.append(&[put("other", "x")]).unwrap();
        log.write_blob_part(at.offset, &big).unwrap();
        let blob = guard.finish(crc32fast::hash(&big));
        log.append(&[blob_put("big", &blob)]).unwrap();
        log.unpin(1);
        let (_, replay) = reopen(&log, 0).unwrap();
        assert_eq!(replay.len(), 2);
        assert_eq!(replay[1].1[0].1.as_ref().unwrap().to_vec().unwrap(), big);
    }

    #[test]
    fn foreign_blobs_are_copied_into_the_record() {
        let log = Log::create(MemStorage::new(), 7, 0).unwrap();
        let other = Log::create(MemStorage::new(), 7, 0).unwrap();
        let theirs = other.write_blob(b"from another log").unwrap();
        let mine = Blob::from_vec(b"in memory".to_vec());
        log.append(&[blob_put("a", &theirs), blob_put("b", &mine)])
            .unwrap();
        let (_, replay) = reopen(&log, 0).unwrap();
        assert_eq!(
            replay[0].1,
            vec![put("a", "from another log"), put("b", "in memory")]
        );
    }

    #[test]
    fn version_1_logs_are_read_and_then_upgraded() {
        let log = Log::create(MemStorage::new(), 7, 0).unwrap();
        log.append(&[put("a", "1")]).unwrap();
        // Rewrite the header as version 1 (records are unchanged).
        let mut header = log.lock().header;
        header.version = 1;
        let mut image = log.storage().to_vec();
        let at = log.lock().header_slot as usize;
        image[at..at + SLOT_SIZE].copy_from_slice(&header.encode());
        let (log, replay) = Log::open(MemStorage::from_vec(image), 7, 0, false).unwrap();
        assert_eq!(replay.len(), 1);
        log.ensure_fresh(1).unwrap();
        assert_eq!(log.lock().header.version, LOG_VERSION);
        // A version from the future is refused.
        let mut header = log.lock().header;
        header.version = LOG_VERSION + 1;
        let mut image = log.storage().to_vec();
        let at = log.lock().header_slot as usize;
        image[at..at + SLOT_SIZE].copy_from_slice(&header.encode());
        assert!(matches!(
            Log::open(MemStorage::from_vec(image), 7, 0, false),
            Err(Error::UnsupportedVersion(_))
        ));
    }

    /// Storage whose sync is slow, like a real fsync, and counted.
    struct SlowSync {
        inner: MemStorage,
        syncs: AtomicU64,
    }

    impl Storage for SlowSync {
        fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
            self.inner.read_at(offset, buf)
        }
        fn write_at(&self, offset: u64, buf: &[u8]) -> Result<()> {
            self.inner.write_at(offset, buf)
        }
        fn size(&self) -> Result<u64> {
            self.inner.size()
        }
        fn set_size(&self, len: u64) -> Result<()> {
            self.inner.set_size(len)
        }
        fn sync(&self) -> Result<()> {
            std::thread::sleep(std::time::Duration::from_millis(2));
            self.syncs.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
    }

    #[test]
    fn concurrent_commits_share_syncs() {
        let storage = SlowSync {
            inner: MemStorage::new(),
            syncs: AtomicU64::new(0),
        };
        let log = Arc::new(Log::create(storage, 7, 0).unwrap());
        let before = log.storage().syncs.load(Ordering::Relaxed);
        let (threads, per_thread) = (8, 25);
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let log = log.clone();
                std::thread::spawn(move || {
                    for i in 0..per_thread {
                        let txn = log.append(&[put(&format!("{t}/{i}"), "v")]).unwrap();
                        log.sync_through(txn).unwrap();
                        assert!(log.durable_txn() >= txn);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        let commits = threads * per_thread;
        let syncs = log.storage().syncs.load(Ordering::Relaxed) - before;
        assert!(syncs < commits / 2, "{syncs} syncs for {commits} commits");
        let (_, replay) = Log::open(
            MemStorage::from_vec(log.storage().inner.to_vec()),
            7,
            0,
            false,
        )
        .unwrap();
        assert_eq!(replay.len() as u64, commits);
    }
}
