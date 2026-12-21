//! The log in two segments, so commits go on while a checkpoint runs.
//!
//! Each segment is a [`Log`] in a file of its own. Commits append to the
//! **active** segment. A checkpoint starts with a **cut** at the last
//! committed transaction: the other segment is reset to continue from the
//! cut and becomes active, and the segment before it is **retiring**. The
//! checkpoint then writes the tree as of the cut to the database file,
//! while commits go to the new active segment. Once the database file holds
//! the cut, the retiring segment is reset too ([`Segments::finish`]). The
//! next checkpoint cuts back to it.
//!
//! # Durability across the cut
//!
//! The records before the cut stay in the retiring segment until the
//! checkpoint is durable. Recovery replays the two segments as one chain of
//! consecutive transactions from the tree's checkpoint (see
//! [`Segments::open`]), so a record after the cut counts only if every
//! record before it does. A sync of the active segment therefore first
//! syncs the retiring segment through the cut ([`Segments::sync_through`]):
//! an acknowledged commit never depends on unsynced records before it.
//!
//! # Large values
//!
//! A blob is written to the active segment and pinned there until its
//! transaction commits or is dropped. A cut waits for no blob to be pinned
//! in the active segment, or being written to it, so a retiring segment
//! holds no pinned blob, and a transaction's blobs are all in the segment
//! its commit record goes to.

use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::error::{Error, Result};
use crate::storage::blob::Blob;
use crate::storage::log::{Change, Log, Replay};
use crate::storage::vfs::Storage;

/// The two segments of the log.
pub struct Segments<L: Storage> {
    logs: [Log<L>; 2],
    state: Mutex<State>,
}

#[derive(Debug, Default)]
struct State {
    /// The segment commits append to.
    active: usize,
    /// The segment a checkpoint is retiring, and the cut it ends at.
    retiring: Option<(usize, u64)>,
    /// Blobs being written to each segment and not yet pinned.
    reserving: [usize; 2],
}

/// Which segment a blob was written to, for [`Segments::unpin`].
pub type Segment = usize;

impl<L: Storage + 'static> Segments<L> {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn with(logs: [Log<L>; 2]) -> Self {
        Segments {
            logs,
            state: Mutex::default(),
        }
    }

    /// Starts two empty segments, discarding anything in them. The first
    /// record will be transaction `base_txn + 1`.
    pub fn create(storages: [L; 2], db_id: u64, base_txn: u64) -> Result<Self> {
        let [a, b] = storages;
        Ok(Self::with([
            Log::create(a, db_id, base_txn)?,
            Log::create(b, db_id, base_txn)?,
        ]))
    }

    /// Resets both segments so the next record is transaction
    /// `base_txn + 1`, as [`Log::ensure_fresh`] does. The caller must have
    /// checkpointed every transaction up to `base_txn`. The first segment
    /// becomes active.
    pub fn ensure_fresh(&self, base_txn: u64) -> Result<()> {
        let mut s = self.lock();
        for log in &self.logs {
            log.ensure_fresh(base_txn)?;
        }
        *s = State::default();
        Ok(())
    }

    /// Appends a transaction to the active segment and returns its number.
    /// The caller serializes appends and cuts (the store's commit lock).
    pub fn append(&self, changes: &[Change]) -> Result<u64> {
        let active = self.lock().active;
        self.logs[active].append(changes)
    }

    /// Writes a blob to the active segment, pinned there: see
    /// [`Log::write_blob`]. Returns it and its segment.
    pub fn write_blob(&self, value: &[u8]) -> Result<(Blob, Segment)> {
        self.reserving(|log| log.write_blob(value))
    }

    /// Like [`Segments::write_blob`], reading the value from `reader`: see
    /// [`Log::write_blob_from`].
    pub fn write_blob_from(&self, len: u64, reader: impl std::io::Read) -> Result<(Blob, Segment)> {
        self.reserving(|log| log.write_blob_from(len, reader))
    }

    /// Runs `write` on the active segment, which no cut can retire until the
    /// blob is pinned (or the write failed).
    fn reserving(&self, write: impl FnOnce(&Log<L>) -> Result<Blob>) -> Result<(Blob, Segment)> {
        let segment = {
            let mut s = self.lock();
            let active = s.active;
            s.reserving[active] += 1;
            active
        };
        let result = write(&self.logs[segment]);
        self.lock().reserving[segment] -= 1;
        Ok((result?, segment))
    }

    /// Releases blobs pinned by [`Segments::write_blob`]: `pins[i]` in
    /// segment `i`.
    pub fn unpin(&self, pins: [usize; 2]) {
        for (log, count) in self.logs.iter().zip(pins) {
            log.unpin(count);
        }
    }

    /// Returns once transaction `txn` and everything before it is durable.
    /// A transaction after a cut needs the retiring segment synced through
    /// the cut first.
    pub fn sync_through(&self, txn: u64) -> Result<()> {
        let (active, retiring) = {
            let s = self.lock();
            (s.active, s.retiring)
        };
        if let Some((segment, cut)) = retiring {
            self.logs[segment].sync_through(txn.min(cut))?;
            if txn <= cut {
                return Ok(());
            }
        }
        // Without a cut in progress, a transaction before the active
        // segment's base is in the database file: the call returns at once.
        self.logs[active].sync_through(txn)
    }

    /// Makes every appended transaction durable.
    pub fn sync_all(&self) -> Result<()> {
        let (active, retiring) = {
            let s = self.lock();
            (s.active, s.retiring)
        };
        if let Some((segment, _)) = retiring {
            self.logs[segment].sync_all()?;
        }
        self.logs[active].sync_all()
    }

    /// The last transaction known to be durable in the log: past the cut
    /// only once the retiring segment is durable through it.
    pub fn durable_txn(&self) -> u64 {
        let s = self.lock();
        match s.retiring {
            Some((segment, cut)) => {
                let durable = self.logs[segment].durable_txn();
                if durable < cut {
                    durable
                } else {
                    self.logs[s.active].durable_txn()
                }
            }
            None => self.logs[s.active].durable_txn(),
        }
    }

    /// Bytes of records in the active segment, blobs included.
    pub fn records_len(&self) -> u64 {
        let active = self.lock().active;
        self.logs[active].records_len()
    }

    /// Bytes of records in both segments.
    pub fn total_len(&self) -> u64 {
        self.logs.iter().map(Log::records_len).sum()
    }

    /// True after a failed write or sync in either segment.
    pub fn is_poisoned(&self) -> bool {
        self.logs.iter().any(Log::is_poisoned)
    }

    /// The cut of the checkpoint in progress, if any.
    pub fn retiring_cut(&self) -> Option<u64> {
        self.lock().retiring.map(|(_, cut)| cut)
    }

    /// Starts a checkpoint at `cut`, the last appended transaction: the
    /// other segment continues from it and becomes active. Returns `false`,
    /// doing nothing, while a checkpoint is in progress, or while a blob is
    /// pinned in the active segment or being written to it. The caller
    /// serializes cuts and appends (the store's commit lock).
    pub fn cut(&self, cut: u64) -> Result<bool> {
        let mut s = self.lock();
        let active = s.active;
        if s.retiring.is_some() || s.reserving[active] > 0 || self.logs[active].is_pinned() {
            return Ok(false);
        }
        debug_assert_eq!(self.logs[active].last_txn(), cut);
        let next = 1 - active;
        // The other segment holds only records the last checkpoint holds,
        // and no pinned blob: see the module documentation.
        if !self.logs[next].reset(cut)? {
            return Ok(false);
        }
        s.active = next;
        s.retiring = Some((active, cut));
        Ok(true)
    }

    /// True if the retiring segment may hold blobs, which
    /// [`Segments::finish`] would move.
    pub fn retiring_has_blobs(&self) -> bool {
        let s = self.lock();
        s.retiring
            .is_some_and(|(segment, _)| self.logs[segment].has_blobs())
    }

    /// Ends the checkpoint in progress, once the database file holds its
    /// cut: resets the retiring segment. Its blobs move, as a reset of the
    /// log moves them.
    pub fn finish(&self) -> Result<()> {
        let mut s = self.lock();
        let Some((segment, cut)) = s.retiring else {
            return Ok(());
        };
        if !self.logs[segment].reset(cut)? {
            return Err(Error::InvalidArgument(
                "a retiring segment holds a pinned blob",
            ));
        }
        s.retiring = None;
        Ok(())
    }

    /// Segment `i` (0 or 1).
    pub fn log(&self, i: usize) -> &Log<L> {
        &self.logs[i]
    }
    /// Opens both segments of database `db_id`, whose tree holds every
    /// transaction up to `checkpoint_txn`, and returns the transactions to
    /// replay: the longest chain of consecutive transactions after the
    /// checkpoint, across the two. A segment that starts after the
    /// checkpoint counts only where the other continues the tree up to it;
    /// if both do, commits are missing. Call [`Segments::ensure_fresh`] once
    /// the replayed transactions are checkpointed. See [`Log::open`] for
    /// `fresh_db`.
    pub fn open(
        storages: [L; 2],
        db_id: u64,
        checkpoint_txn: u64,
        fresh_db: bool,
    ) -> Result<(Self, Replay)> {
        let [a, b] = storages;
        let (a, replay_a) = Log::open(a, db_id, checkpoint_txn, fresh_db)?;
        let (b, replay_b) = Log::open(b, db_id, checkpoint_txn, fresh_db)?;
        if a.base_txn() > checkpoint_txn && b.base_txn() > checkpoint_txn {
            return Err(Error::Corrupt(
                "log starts after the tree's checkpoint: commits are missing".into(),
            ));
        }
        let mut replays = [(a.base_txn(), replay_a), (b.base_txn(), replay_b)];
        replays.sort_by_key(|(base, _)| *base);
        let mut replay = Vec::new();
        let mut next = checkpoint_txn + 1;
        'chain: for (_, records) in replays {
            for (txn, changes) in records {
                if txn != next {
                    break 'chain;
                }
                replay.push((txn, changes));
                next += 1;
            }
        }
        Ok((Self::with([a, b]), replay))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::blob::Data;
    use crate::storage::faulty::{CrashMode, FaultyStorage};
    use crate::storage::vfs::MemStorage;

    fn put(k: &str, v: &str) -> Change {
        (
            k.as_bytes().to_vec(),
            Some(Data::Inline(v.as_bytes().to_vec())),
        )
    }

    fn mem() -> [MemStorage; 2] {
        [MemStorage::new(), MemStorage::new()]
    }

    fn images<S: Storage + 'static>(s: &Segments<S>, f: impl Fn(&S) -> Vec<u8>) -> [MemStorage; 2] {
        [
            MemStorage::from_vec(f(s.log(0).storage())),
            MemStorage::from_vec(f(s.log(1).storage())),
        ]
    }

    fn txns(replay: &Replay) -> Vec<u64> {
        replay.iter().map(|(t, _)| *t).collect()
    }

    #[test]
    fn a_cut_moves_appends_to_the_other_segment() {
        let s = Segments::create(mem(), 7, 0).unwrap();
        s.append(&[put("a", "1")]).unwrap();
        s.append(&[put("a", "2")]).unwrap();
        assert!(s.cut(2).unwrap());
        assert!(!s.cut(2).unwrap(), "one checkpoint at a time");
        assert_eq!(s.retiring_cut(), Some(2));
        assert_eq!(s.append(&[put("b", "3")]).unwrap(), 3);
        assert_eq!(s.log(0).last_txn(), 2);
        assert_eq!(s.log(1).last_txn(), 3);

        // Before the checkpoint, recovery replays both, in order.
        let (_, replay) = Segments::open(images(&s, MemStorage::to_vec), 7, 0, false).unwrap();
        assert_eq!(txns(&replay), vec![1, 2, 3]);
        // After it, only the transactions it does not hold.
        let (_, replay) = Segments::open(images(&s, MemStorage::to_vec), 7, 2, false).unwrap();
        assert_eq!(txns(&replay), vec![3]);

        s.finish().unwrap();
        assert_eq!((s.retiring_cut(), s.log(0).records_len()), (None, 0));
        let (_, replay) = Segments::open(images(&s, MemStorage::to_vec), 7, 2, false).unwrap();
        assert_eq!(txns(&replay), vec![3]);
        // The next cut goes back to the first segment.
        assert!(s.cut(3).unwrap());
        assert_eq!(s.append(&[put("c", "4")]).unwrap(), 4);
        assert_eq!(s.log(0).last_txn(), 4);
    }

    #[test]
    fn a_segment_after_a_gap_is_not_replayed() {
        let s = Segments::create(mem(), 7, 0).unwrap();
        s.append(&[put("a", "1")]).unwrap();
        assert!(s.cut(1).unwrap());
        s.append(&[put("a", "2")]).unwrap();
        // Lose the first segment's record: the second segment's record
        // cannot count either.
        let [_, b] = images(&s, MemStorage::to_vec);
        let a = Log::create(MemStorage::new(), 7, 0).unwrap();
        let a = MemStorage::from_vec(a.storage().to_vec());
        let (_, replay) = Segments::open([a, b], 7, 0, false).unwrap();
        assert_eq!(txns(&replay), Vec::<u64>::new());
    }

    #[test]
    fn segments_both_past_the_checkpoint_are_corrupt() {
        let s = Segments::create(mem(), 7, 5).unwrap();
        let err = Segments::open(images(&s, MemStorage::to_vec), 7, 3, false)
            .err()
            .unwrap();
        assert!(matches!(err, Error::Corrupt(_)), "{err:?}");
    }

    #[test]
    fn syncing_after_the_cut_syncs_the_retiring_segment_first() {
        let disk = FaultyStorage::new();
        let s = Segments::create([disk.on_same_disk(), disk.on_same_disk()], 7, 0).unwrap();
        s.append(&[put("a", "1")]).unwrap();
        assert!(s.cut(1).unwrap());
        let two = s.append(&[put("a", "2")]).unwrap();
        assert_eq!(s.durable_txn(), 0, "nothing synced yet");
        s.sync_through(two).unwrap();
        assert_eq!(s.durable_txn(), 2);
        // A power loss now keeps both.
        let crashed = images(&s, |f| f.crash_image(CrashMode::LoseUnsynced));
        let (_, replay) = Segments::open(crashed, 7, 0, false).unwrap();
        assert_eq!(txns(&replay), vec![1, 2]);
    }

    #[test]
    fn a_pinned_blob_holds_the_cut_back() {
        let s = Segments::create(mem(), 7, 0).unwrap();
        let (blob, segment) = s.write_blob(b"large value").unwrap();
        assert_eq!(segment, 0);
        assert!(
            !s.cut(0).unwrap(),
            "the blob is pinned in the active segment"
        );
        s.append(&[(b"k".to_vec(), Some(Data::Blob(blob)))])
            .unwrap();
        s.unpin([1, 0]);
        assert!(s.cut(1).unwrap());
        let (_, segment) = s.write_blob(b"after the cut").unwrap();
        assert_eq!(segment, 1);
        s.unpin([0, 1]);
    }
}
