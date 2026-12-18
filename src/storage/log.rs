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
//! 1024..:   records, back to back:
//!           [len: u32][crc: u32][txn: u64][payload: len bytes]
//! payload:  [count: u32], then count × [tag: u8][klen: u32][key]
//!           and, for a put (tag 0), [vlen: u32][value]; tag 1 is a delete
//! ```
//!
//! A header slot holds the magic, the format version, a `generation`, a
//! random `salt`, the database id, the `base_txn` (records continue from
//! `base_txn + 1`) and a CRC. A reset writes the next generation into the
//! other slot, so a torn header write leaves the previous one readable.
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

use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

use crate::error::{Error, Result};
use crate::storage::vfs::Storage;

/// One change in a transaction: a key and its new value, or `None` to delete.
pub type Change = (Vec<u8>, Option<Vec<u8>>);

/// Transactions to replay after opening a log: `(number, changes)`, in order.
pub type Replay = Vec<(u64, Vec<Change>)>;

pub const LOG_MAGIC: [u8; 8] = *b"pathlog\x1a";
const LOG_VERSION: u32 = 1;
const SLOT_SIZE: usize = 512;
const SLOT_LEN: usize = 48;
/// Where the first record starts.
pub const RECORDS_START: u64 = 2 * SLOT_SIZE as u64;
const RECORD_HEADER: usize = 16;
/// The largest record payload accepted, to bound memory during recovery.
pub const MAX_RECORD: usize = 1 << 30;
/// The log grows in zero-filled chunks of this size. Appends then overwrite
/// allocated space instead of growing the file, so a sync does not also have
/// to commit a file-size change: on ext4 that halves the cost of a durable
/// commit. Zeros never form a valid record (transaction 0 is never expected).
const GROW: u64 = 64 << 10;

const TAG_PUT: u8 = 0;
const TAG_DELETE: u8 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LogHeader {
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
        b[8..12].copy_from_slice(&LOG_VERSION.to_le_bytes());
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
            LOG_VERSION => Slot::Valid(LogHeader {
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

fn encode_payload(changes: &[Change]) -> Result<Vec<u8>> {
    let too_big = || Error::InvalidArgument("transaction too large for one log record");
    let mut out = Vec::new();
    out.extend(
        u32::try_from(changes.len())
            .map_err(|_| too_big())?
            .to_le_bytes(),
    );
    for (key, value) in changes {
        let len32 = |n: usize| u32::try_from(n).map_err(|_| too_big());
        out.push(if value.is_some() { TAG_PUT } else { TAG_DELETE });
        out.extend(len32(key.len())?.to_le_bytes());
        out.extend(key);
        if let Some(v) = value {
            out.extend(len32(v.len())?.to_le_bytes());
            out.extend(v);
        }
        if out.len() > MAX_RECORD {
            return Err(too_big());
        }
    }
    Ok(out)
}

fn decode_payload(payload: &[u8]) -> Result<Vec<Change>> {
    let bad = || Error::Corrupt("log record with a valid checksum is malformed".into());
    let mut pos = 0;
    let mut take = |n: usize| -> Result<&[u8]> {
        let out = payload.get(pos..pos + n).ok_or_else(bad)?;
        pos += n;
        Ok(out)
    };
    let u32_of = |b: &[u8]| u32::from_le_bytes(b.try_into().unwrap()) as usize;
    let count = u32_of(take(4)?);
    let mut changes = Vec::with_capacity(count.min(1 << 16));
    for _ in 0..count {
        let tag = take(1)?[0];
        let klen = u32_of(take(4)?);
        let key = take(klen)?.to_vec();
        let value = match tag {
            TAG_PUT => {
                let vlen = u32_of(take(4)?);
                Some(take(vlen)?.to_vec())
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

struct LogState {
    header: LogHeader,
    /// Where the next record goes.
    end: u64,
    /// The last transaction appended.
    appended: u64,
    /// The last transaction known to be on disk.
    durable: u64,
    /// The file size as far as appends are concerned: bytes up to here exist.
    allocated: u64,
    /// True while this generation's header is written, the file truncated
    /// behind it, and nothing appended since. Only then is the log known
    /// to hold no stale bytes.
    pristine: bool,
    syncing: bool,
    poisoned: bool,
}

/// The append-only log. Shareable between threads: appends are serialized,
/// and concurrent [`Log::sync_through`] calls share syncs.
pub struct Log<S: Storage> {
    storage: S,
    state: Mutex<LogState>,
    synced: Condvar,
}

impl<S: Storage> Log<S> {
    /// Starts an empty log on `storage`, discarding anything in it. The
    /// first record will be transaction `base_txn + 1`.
    pub fn create(storage: S, db_id: u64, base_txn: u64) -> Result<Self> {
        let header = LogHeader {
            generation: 1,
            salt: crate::storage::random_u64(),
            db_id,
            base_txn,
        };
        storage.set_size(0)?;
        storage.write_at(slot_offset(header.generation), &header.encode())?;
        storage.set_size(RECORDS_START)?;
        storage.sync()?;
        Ok(Log::with_state(
            storage,
            header,
            RECORDS_START,
            RECORDS_START,
            true,
        ))
    }

    fn with_state(storage: S, header: LogHeader, end: u64, allocated: u64, pristine: bool) -> Self {
        Log {
            storage,
            state: Mutex::new(LogState {
                header,
                end,
                appended: header.base_txn,
                durable: header.base_txn,
                allocated,
                pristine,
                syncing: false,
                poisoned: false,
            }),
            synced: Condvar::new(),
        }
    }

    /// Opens the log of database `db_id`, whose tree already includes every
    /// transaction up to `checkpoint_txn`. Returns the log and the later
    /// transactions to replay, in order.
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
                .filter_map(|s| match s {
                    Slot::Valid(h) => Some(*h),
                    _ => None,
                })
                .max_by_key(|h| h.generation)
        };
        let Some(header) = header else {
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
        if header.base_txn > checkpoint_txn {
            return Err(Error::Corrupt(
                "log starts after the tree's checkpoint: commits are missing".into(),
            ));
        }

        let mut replay = Vec::new();
        let mut expected = header.base_txn + 1;
        let mut pos = RECORDS_START;
        while pos + RECORD_HEADER as u64 <= size {
            let mut head = [0u8; RECORD_HEADER];
            storage.read_at(pos, &mut head)?;
            let len = u32::from_le_bytes(head[0..4].try_into().unwrap()) as usize;
            let crc = u32::from_le_bytes(head[4..8].try_into().unwrap());
            let txn = u64::from_le_bytes(head[8..16].try_into().unwrap());
            let body = pos + RECORD_HEADER as u64;
            if len > MAX_RECORD || body + len as u64 > size || txn != expected {
                break;
            }
            let mut payload = vec![0u8; len];
            storage.read_at(body, &mut payload)?;
            if record_crc(header.salt, txn, &payload) != crc {
                break;
            }
            if txn > checkpoint_txn {
                replay.push((txn, decode_payload(&payload)?));
            }
            expected += 1;
            pos = body + len as u64;
        }
        let log = Log::with_state(storage, header, pos, size, false);
        {
            let mut s = log.lock();
            s.appended = expected - 1;
            s.durable = expected - 1;
        }
        Ok((log, replay))
    }

    fn lock(&self) -> MutexGuard<'_, LogState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Resets the log so the next record is transaction `base_txn + 1`, unless
    /// it is already empty and starts there. The caller must have made every
    /// transaction up to `base_txn` durable elsewhere (a checkpoint).
    pub fn ensure_fresh(&self, base_txn: u64) -> Result<()> {
        let fresh = {
            let s = self.lock();
            s.pristine && s.header.base_txn == base_txn
        };
        if fresh {
            return Ok(());
        }
        self.reset(base_txn)
    }

    /// Starts a new generation: new salt, no records, next transaction
    /// `base_txn + 1`. The caller must have made every transaction up to
    /// `base_txn` durable elsewhere (a checkpoint).
    pub fn reset(&self, base_txn: u64) -> Result<()> {
        let mut s = self.lock();
        if s.poisoned {
            return Err(Error::Poisoned);
        }
        let header = LogHeader {
            generation: s.header.generation + 1,
            salt: crate::storage::random_u64(),
            db_id: s.header.db_id,
            base_txn,
        };
        // Header first: once it lands, old records fail the new salt, so
        // losing the truncation in a crash is harmless.
        let result = self
            .storage
            .write_at(slot_offset(header.generation), &header.encode())
            .and_then(|_| self.storage.set_size(RECORDS_START))
            .and_then(|_| self.storage.sync());
        if let Err(e) = result {
            s.poisoned = true;
            return Err(e);
        }
        s.header = header;
        s.end = RECORDS_START;
        s.allocated = RECORDS_START;
        s.pristine = true;
        s.appended = base_txn;
        s.durable = base_txn;
        Ok(())
    }

    /// Appends a transaction and returns its number. The record is written
    /// but not synced: see [`Log::sync_through`].
    pub fn append(&self, changes: &[Change]) -> Result<u64> {
        let payload = encode_payload(changes)?;
        let mut s = self.lock();
        if s.poisoned {
            return Err(Error::Poisoned);
        }
        let txn = s.appended + 1;
        let mut record = Vec::with_capacity(RECORD_HEADER + payload.len());
        record.extend((payload.len() as u32).to_le_bytes());
        record.extend(record_crc(s.header.salt, txn, &payload).to_le_bytes());
        record.extend(txn.to_le_bytes());
        record.extend(&payload);
        let end = s.end + record.len() as u64;
        let grow_to = (end > s.allocated).then(|| end.div_ceil(GROW) * GROW);
        let result = grow_to
            .map_or(Ok(()), |to| {
                let zeros = vec![0u8; (to - s.allocated) as usize];
                self.storage.write_at(s.allocated, &zeros)
            })
            .and_then(|_| self.storage.write_at(s.end, &record));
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
            // Lead a sync. It covers what was appended before it starts.
            s.syncing = true;
            let target = s.appended;
            drop(s);
            let result = self.storage.sync();
            s = self.lock();
            s.syncing = false;
            match result {
                Ok(()) => s.durable = s.durable.max(target),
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

    /// The last transaction appended.
    pub fn last_txn(&self) -> u64 {
        self.lock().appended
    }

    /// The last transaction known to be durable in the log.
    pub fn durable_txn(&self) -> u64 {
        self.lock().durable
    }

    /// Bytes of records since the last reset.
    pub fn records_len(&self) -> u64 {
        self.lock().end - RECORDS_START
    }

    /// True after a failed write or sync: the log must be reopened.
    pub fn is_poisoned(&self) -> bool {
        self.lock().poisoned
    }

    pub fn storage(&self) -> &S {
        &self.storage
    }
}

fn slot_offset(generation: u64) -> u64 {
    (generation % 2) * SLOT_SIZE as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::faulty::{CrashMode, FaultyStorage};
    use crate::storage::vfs::MemStorage;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn put(k: &str, v: &str) -> Change {
        (k.as_bytes().to_vec(), Some(v.as_bytes().to_vec()))
    }

    fn del(k: &str) -> Change {
        (k.as_bytes().to_vec(), None)
    }

    fn reopen(log: &Log<MemStorage>, checkpoint: u64) -> Result<(Log<MemStorage>, Replay)> {
        Log::open(
            MemStorage::from_vec(log.storage.to_vec()),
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
        let mut bytes = log.storage.to_vec();
        assert!(bytes.len() > end, "the log grows ahead of its records");
        bytes[end - 1] ^= 1; // corrupt the second record's payload
        let (_, replay) = Log::open(MemStorage::from_vec(bytes.clone()), 7, 0, false).unwrap();
        assert_eq!(replay.len(), 1);
        bytes[end - 1] ^= 1;
        bytes.truncate(end - 3); // or cut it short
        let (_, replay) = Log::open(MemStorage::from_vec(bytes.clone()), 7, 0, false).unwrap();
        assert_eq!(replay.len(), 1);
        let mut intact = log.storage.to_vec();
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
        let stale = log.storage.to_vec();
        log.reset(3).unwrap();
        // Simulate a reset whose truncation was lost: the old records are
        // still in the file behind the new header.
        let mut bytes = log.storage.to_vec();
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
        let mut old = log.storage.to_vec();
        let r3_start = stale_end as usize;
        old[r3_start - 1] ^= 1; // tear record 2

        let (log, replay) = Log::open(MemStorage::from_vec(old.clone()), 7, 0, false).unwrap();
        assert_eq!(replay.len(), 1);
        log.reset(1).unwrap();
        // The truncation was lost: put the old records back behind the new
        // header, then append a record exactly as long as records 1 and 2.
        let mut bytes = log.storage.to_vec();
        bytes.extend_from_slice(&old[RECORDS_START as usize..]);
        let size = bytes.len() as u64;
        let header = log.lock().header;
        let log = Log::with_state(
            MemStorage::from_vec(bytes),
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
            Log::open(MemStorage::from_vec(log.storage.to_vec()), 7, 1, false).unwrap();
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
        let mut bytes = log.storage.to_vec();
        bytes[first_end - 1] ^= 1; // tear record 1

        let (log, replay) = Log::open(MemStorage::from_vec(bytes), 7, 0, false).unwrap();
        assert!(replay.is_empty());
        log.ensure_fresh(0).unwrap();
        assert_eq!(log.lock().header.generation, 2, "recovery must reset");
        log.append(&[put("b", "other")]).unwrap(); // same length as record 1
        assert_eq!(log.lock().end as usize, first_end);

        let (_, replay) =
            Log::open(MemStorage::from_vec(log.storage.to_vec()), 7, 0, false).unwrap();
        assert_eq!(replay.len(), 1, "only the new record");
    }

    /// The case the sequence check exists for: a record with a valid
    /// checksum that appears twice is replayed once.
    #[test]
    fn a_duplicated_record_is_replayed_once() {
        let log = Log::create(MemStorage::new(), 7, 0).unwrap();
        log.append(&[put("a", "1")]).unwrap();
        let mut bytes = log.storage.to_vec();
        let record = bytes[RECORDS_START as usize..].to_vec();
        bytes.extend_from_slice(&record);
        let (_, replay) = Log::open(MemStorage::from_vec(bytes), 7, 0, false).unwrap();
        assert_eq!(replay.len(), 1);
    }

    #[test]
    fn rejects_foreign_and_inconsistent_logs() {
        let log = Log::create(MemStorage::new(), 7, 5).unwrap();
        let bytes = log.storage.to_vec();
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
        assert!(
            matches!(open(7, 4, false), Err(Error::Corrupt(_))),
            "log ahead of the tree"
        );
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
        log.storage.fail_syncs(1);
        assert!(log.sync_through(txn).is_err());
        assert!(log.is_poisoned());
        assert!(matches!(log.sync_through(txn), Err(Error::Poisoned)));
        assert!(matches!(log.append(&[]), Err(Error::Poisoned)));
        // Nothing from after the failed sync can be trusted to be on disk.
        let image = log.storage.crash_image(CrashMode::KeepUnsynced);
        let (_, replay) = Log::open(FaultyStorage::from_vec(image), 7, 0, false).unwrap();
        assert!(replay.is_empty());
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
        let before = log.storage.syncs.load(Ordering::Relaxed);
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
        let syncs = log.storage.syncs.load(Ordering::Relaxed) - before;
        assert!(syncs < commits / 2, "{syncs} syncs for {commits} commits");
        let (_, replay) = Log::open(
            MemStorage::from_vec(log.storage.inner.to_vec()),
            7,
            0,
            false,
        )
        .unwrap();
        assert_eq!(replay.len() as u64, commits);
    }
}
