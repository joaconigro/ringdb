//! The storage engine: a Bε-tree checkpointed to the database file, plus a
//! log of the transactions since the last checkpoint.
//!
//! # Commit
//!
//! 1. The transaction's changes are appended to the log as one record.
//! 2. They are applied to the tree in memory, where readers see them.
//! 3. The log is synced according to the [`Durability`] setting.
//!
//! The tree's changed nodes stay in memory. A **checkpoint** writes them all
//! to the database file in one copy-on-write commit, records the last
//! included transaction in the header, and then resets the log. It runs when
//! the log reaches [`Options::checkpoint_bytes`], on [`Store::close`], and
//! after recovery.
//!
//! # Recovery
//!
//! [`Store::open`] opens the tree at its last checkpoint, replays the log
//! records after it, checkpoints them, and resets the log. A crash at any
//! point leaves a prefix of the committed transactions, never part of one:
//! every acknowledged transaction under [`Durability::Full`], and every one
//! up to the last sync under the other modes.
//!
//! # Errors
//!
//! An I/O error in a commit or checkpoint **poisons** the store: memory and
//! disk may disagree, so every later call returns [`Error::Poisoned`]. Reopen
//! the store to recover from disk.

use std::collections::BTreeMap;
use std::ops::Bound;
use std::time::{Duration, Instant};

use crate::error::{Error, Result};
use crate::storage::betree::{BeTree, DEFAULT_CACHE_PAGES};
use crate::storage::format::DEFAULT_PAGE_SIZE;
use crate::storage::log::{Change, Log};
use crate::storage::vfs::{FileStorage, Storage};

/// When a commit is made durable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Durability {
    /// Sync the log before `commit` returns. Every acknowledged commit
    /// survives a crash. Concurrent commits share syncs (group commit).
    Full,
    /// Sync the log at a commit when the last sync is at least this old, and
    /// on [`Store::sync`], checkpoints and close. A crash loses at most the
    /// commits since the last sync, and never part of one.
    Batched(Duration),
    /// Never sync the log; only checkpoints sync. For data that can be
    /// rebuilt. A crash still never leaves part of a transaction.
    NoSync,
}

/// Settings for [`Store::open`].
#[derive(Debug, Clone)]
pub struct Options {
    pub durability: Durability,
    /// Log size, in bytes, that triggers a checkpoint. Larger values mean
    /// fewer database writes, but more memory for changed nodes and a longer
    /// replay after a crash.
    pub checkpoint_bytes: u64,
    /// Page size for a new database. Ignored when opening an existing one.
    pub page_size: u32,
    /// Pages held by the page cache.
    pub cache_pages: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            durability: Durability::Full,
            checkpoint_bytes: 4 << 20,
            page_size: DEFAULT_PAGE_SIZE,
            cache_pages: DEFAULT_CACHE_PAGES,
        }
    }
}

/// An ordered key-value store with atomic, durable transactions.
pub struct Store<D: Storage, L: Storage> {
    tree: BeTree<D>,
    log: Log<L>,
    options: Options,
    /// The last committed transaction (applied to the tree in memory).
    last_txn: u64,
    last_sync: Instant,
    poisoned: bool,
}

impl Store<FileStorage, FileStorage> {
    /// Opens or creates the database at `path`, with its log at `path-log`.
    pub fn open_path(path: impl AsRef<std::path::Path>, options: Options) -> Result<Self> {
        let path = path.as_ref();
        let mut log_path = path.as_os_str().to_owned();
        log_path.push("-log");
        Store::open(
            FileStorage::open(path)?,
            FileStorage::open(log_path)?,
            options,
        )
    }
}

impl<D: Storage, L: Storage> Store<D, L> {
    /// Opens the database in `db` with its log in `log`, recovering from a
    /// crash if needed. An empty `db` creates a new database (and discards
    /// whatever `log` holds).
    pub fn open(db: D, log: L, options: Options) -> Result<Self> {
        let new_db = db.size()? == 0;
        let mut tree = if new_db {
            BeTree::create(db, options.page_size)?
        } else {
            BeTree::open(db)?
        };
        tree.set_cache_capacity(options.cache_pages);
        let header = *tree.pager().header();

        let (log, replay) = if new_db {
            (Log::create(log, header.db_id, 0)?, Vec::new())
        } else {
            // A database that never checkpointed may have crashed while
            // creating its log; then a damaged log header is expected.
            let fresh_db = header.sequence == 0 && header.checkpoint_txn == 0;
            Log::open(log, header.db_id, header.checkpoint_txn, fresh_db)?
        };

        let mut last_txn = header.checkpoint_txn;
        for (txn, changes) in replay {
            apply(&mut tree, &changes)?;
            last_txn = txn;
        }
        if last_txn != header.checkpoint_txn {
            tree.commit_checkpoint(last_txn)?;
        }
        log.ensure_fresh(last_txn)?;

        Ok(Store {
            tree,
            log,
            options,
            last_txn,
            last_sync: Instant::now(),
            poisoned: false,
        })
    }

    fn check_poisoned(&self) -> Result<()> {
        if self.poisoned {
            return Err(Error::Poisoned);
        }
        Ok(())
    }

    /// Runs `op`, poisoning the store if it fails.
    fn guard<T>(&mut self, op: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let result = op(self);
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    /// The committed value of `key`.
    pub fn get(&self, key: &[u8]) -> Result<Option<Vec<u8>>> {
        self.check_poisoned()?;
        self.tree.get(key)
    }

    /// Committed `(key, value)` pairs within the bounds, in key order.
    pub fn range(&self, start: Bound<&[u8]>, end: Bound<&[u8]>) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
        self.check_poisoned()?;
        self.tree.range(start, end)
    }

    /// Starts a write transaction. Its changes are invisible until it
    /// commits, and dropping it discards them.
    pub fn write(&mut self) -> Result<WriteTx<'_, D, L>> {
        self.check_poisoned()?;
        Ok(WriteTx {
            store: self,
            writes: BTreeMap::new(),
        })
    }

    /// Makes every commit so far durable.
    pub fn sync(&mut self) -> Result<()> {
        self.check_poisoned()?;
        self.guard(|s| {
            s.log.sync_all()?;
            s.last_sync = Instant::now();
            Ok(())
        })
    }

    /// Writes every committed change to the database file and empties the log.
    pub fn checkpoint(&mut self) -> Result<()> {
        self.check_poisoned()?;
        self.guard(|s| {
            s.tree.commit_checkpoint(s.last_txn)?;
            s.log.reset(s.last_txn)
        })
    }

    /// Checkpoints and closes the store, leaving the log empty.
    pub fn close(mut self) -> Result<()> {
        self.checkpoint()
    }

    /// The last committed transaction.
    pub fn last_txn(&self) -> u64 {
        self.last_txn
    }

    /// The last transaction known to survive a crash.
    pub fn durable_txn(&self) -> u64 {
        self.log
            .durable_txn()
            .max(self.tree.pager().header().checkpoint_txn)
    }

    pub fn tree(&self) -> &BeTree<D> {
        &self.tree
    }

    pub fn log(&self) -> &Log<L> {
        &self.log
    }

    fn commit(&mut self, changes: Vec<Change>) -> Result<u64> {
        self.check_poisoned()?;
        if changes.is_empty() {
            return Ok(self.last_txn);
        }
        let txn = match self.log.append(&changes) {
            Ok(txn) => txn,
            Err(e) => {
                // A transaction too large to log fails cleanly; a write
                // error leaves the log in an unknown state.
                self.poisoned |= self.log.is_poisoned();
                return Err(e);
            }
        };
        self.guard(|s| {
            apply(&mut s.tree, &changes)?;
            s.last_txn = txn;
            match s.options.durability {
                Durability::Full => s.log.sync_through(txn)?,
                Durability::Batched(every) => {
                    if s.last_sync.elapsed() >= every {
                        s.log.sync_all()?;
                        s.last_sync = Instant::now();
                    }
                }
                Durability::NoSync => {}
            }
            if s.log.records_len() >= s.options.checkpoint_bytes {
                s.tree.commit_checkpoint(txn)?;
                s.log.reset(txn)?;
            }
            Ok(txn)
        })
    }
}

fn apply<D: Storage>(tree: &mut BeTree<D>, changes: &[Change]) -> Result<()> {
    for (key, value) in changes {
        match value {
            Some(v) => tree.put(key, v)?,
            None => tree.delete(key)?,
        }
    }
    Ok(())
}

/// A write transaction. Reads through it see its own changes.
pub struct WriteTx<'a, D: Storage, L: Storage> {
    store: &'a mut Store<D, L>,
    writes: BTreeMap<Vec<u8>, Option<Vec<u8>>>,
}

impl<D: Storage, L: Storage> WriteTx<'_, D, L> {
    /// Stores `value` under `key` when the transaction commits.
    pub fn put(&mut self, key: &[u8], value: &[u8]) -> Result<()> {
        // Check the tree's limits now, so a logged transaction can always be
        // applied, during commit and during replay.
        if key.len() > self.store.tree.max_key_len() {
            return Err(Error::InvalidArgument("key too long"));
        }
        if key.len() + value.len() > self.store.tree.max_entry_len() {
            return Err(Error::InvalidArgument(
                "key and value too large for one page",
            ));
        }
        self.writes.insert(key.to_vec(), Some(value.to_vec()));
        Ok(())
    }

    /// Removes `key` when the transaction commits.
    pub fn delete(&mut self, key: &[u8]) {
        self.writes.insert(key.to_vec(), None);
    }

    /// The value of `key` as this transaction sees it.
    pub fn get(&self, key: &[u8]) -> Result<Option<Vec<u8>>> {
        match self.writes.get(key) {
            Some(change) => Ok(change.clone()),
            None => self.store.get(key),
        }
    }

    /// Commits atomically and returns the transaction's number. An empty
    /// transaction commits nothing and returns the last number.
    pub fn commit(self) -> Result<u64> {
        let changes = self.writes.into_iter().collect();
        self.store.commit(changes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::format::MIN_PAGE_SIZE;
    use crate::storage::vfs::MemStorage;

    fn options() -> Options {
        Options {
            page_size: MIN_PAGE_SIZE,
            ..Options::default()
        }
    }

    fn reopen(
        s: &Store<MemStorage, MemStorage>,
        options: Options,
    ) -> Store<MemStorage, MemStorage> {
        let db = MemStorage::from_vec(s.tree.pager().storage().to_vec());
        let log = MemStorage::from_vec(s.log.storage().to_vec());
        Store::open(db, log, options).unwrap()
    }

    #[test]
    fn commits_survive_reopen_without_a_checkpoint() {
        let mut s = Store::open(MemStorage::new(), MemStorage::new(), options()).unwrap();
        let mut tx = s.write().unwrap();
        tx.put(b"a", b"1").unwrap();
        tx.put(b"b", b"2").unwrap();
        assert_eq!(
            tx.get(b"a").unwrap(),
            Some(b"1".to_vec()),
            "reads its own writes"
        );
        assert_eq!(tx.commit().unwrap(), 1);
        let mut tx = s.write().unwrap();
        tx.delete(b"a");
        tx.commit().unwrap();
        assert_eq!(
            s.tree.pager().header().checkpoint_txn,
            0,
            "only the log has them"
        );

        let s = reopen(&s, options());
        assert_eq!(s.last_txn(), 2);
        assert_eq!(s.get(b"a").unwrap(), None);
        assert_eq!(s.get(b"b").unwrap(), Some(b"2".to_vec()));
        assert_eq!(
            s.tree.pager().header().checkpoint_txn,
            2,
            "recovery checkpoints"
        );
        assert_eq!(s.log.records_len(), 0, "and resets the log");
    }

    #[test]
    fn dropped_transactions_change_nothing() {
        let mut s = Store::open(MemStorage::new(), MemStorage::new(), options()).unwrap();
        let mut tx = s.write().unwrap();
        tx.put(b"a", b"1").unwrap();
        drop(tx);
        assert_eq!(s.get(b"a").unwrap(), None);
        assert_eq!(s.write().unwrap().commit().unwrap(), 0, "empty commit");
        assert_eq!(s.log.records_len(), 0);
    }

    #[test]
    fn checkpoints_keep_the_log_small() {
        let opts = Options {
            checkpoint_bytes: 4096,
            ..options()
        };
        let mut s = Store::open(MemStorage::new(), MemStorage::new(), opts.clone()).unwrap();
        for i in 0..500u32 {
            let mut tx = s.write().unwrap();
            tx.put(format!("key{i:05}").as_bytes(), &[7; 40]).unwrap();
            tx.commit().unwrap();
            assert!(s.log.records_len() < 4096);
        }
        assert!(s.tree.pager().header().checkpoint_txn > 400);
        let s = reopen(&s, opts);
        assert_eq!(
            s.range(Bound::Unbounded, Bound::Unbounded).unwrap().len(),
            500
        );
        s.tree.check().unwrap();
    }

    #[test]
    fn checkpoint_and_close_empty_the_log() {
        let (db, log) = (MemStorage::new(), MemStorage::new());
        let records = || log.size().unwrap() - crate::storage::log::RECORDS_START;

        let mut s = Store::open(&db, &log, options()).unwrap();
        let mut tx = s.write().unwrap();
        tx.put(b"k", b"v").unwrap();
        tx.commit().unwrap();
        assert!(records() > 0);
        s.checkpoint().unwrap();
        assert_eq!(s.tree.pager().header().checkpoint_txn, 1);
        assert_eq!(records(), 0);

        let mut tx = s.write().unwrap();
        tx.put(b"k", b"w").unwrap();
        tx.commit().unwrap();
        assert!(records() > 0);
        s.close().unwrap();
        assert_eq!(records(), 0, "close leaves an empty log");

        let s = Store::open(&db, &log, options()).unwrap();
        assert_eq!(s.get(b"k").unwrap(), Some(b"w".to_vec()));
        assert_eq!(s.tree.pager().header().checkpoint_txn, 2);
    }

    #[test]
    fn rejects_oversized_writes_without_poisoning() {
        let mut s = Store::open(MemStorage::new(), MemStorage::new(), options()).unwrap();
        let mut tx = s.write().unwrap();
        assert!(tx.put(&vec![b'k'; 1000], b"").is_err());
        tx.put(b"ok", b"v").unwrap();
        tx.commit().unwrap();
        assert_eq!(s.get(b"ok").unwrap(), Some(b"v".to_vec()));
    }

    #[test]
    fn a_new_database_ignores_a_stale_log() {
        let mut old = Store::open(MemStorage::new(), MemStorage::new(), options()).unwrap();
        let mut tx = old.write().unwrap();
        tx.put(b"old", b"x").unwrap();
        tx.commit().unwrap();
        let stale_log = MemStorage::from_vec(old.log.storage().to_vec());
        let s = Store::open(MemStorage::new(), stale_log, options()).unwrap();
        assert_eq!(s.get(b"old").unwrap(), None);
        assert_eq!(s.last_txn(), 0);
    }

    #[test]
    fn a_log_from_another_database_is_refused() {
        let mut a = Store::open(MemStorage::new(), MemStorage::new(), options()).unwrap();
        let mut tx = a.write().unwrap();
        tx.put(b"a", b"1").unwrap();
        tx.commit().unwrap();
        let b = Store::open(MemStorage::new(), MemStorage::new(), options()).unwrap();
        let db = MemStorage::from_vec(a.tree.pager().storage().to_vec());
        let wrong_log = MemStorage::from_vec(b.log.storage().to_vec());
        assert!(matches!(
            Store::open(db, wrong_log, options()),
            Err(Error::Corrupt(_))
        ));
    }

    #[test]
    fn open_path_uses_two_files() {
        let dir = std::env::temp_dir().join(format!("pathdb-store-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("app.pdb");
        {
            let mut s = Store::open_path(&path, Options::default()).unwrap();
            let mut tx = s.write().unwrap();
            tx.put(b"k", b"v").unwrap();
            tx.commit().unwrap();
            assert!(matches!(
                Store::open_path(&path, Options::default()),
                Err(Error::Locked)
            ));
        } // dropped without close: recovery replays the log
        let s = Store::open_path(&path, Options::default()).unwrap();
        assert_eq!(s.get(b"k").unwrap(), Some(b"v".to_vec()));
        assert!(dir.join("app.pdb-log").exists());
        drop(s);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
