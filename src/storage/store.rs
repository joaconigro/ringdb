//! The storage engine: a Bε-tree checkpointed to the database file, a log of
//! the transactions since the last checkpoint, and MVCC on top.
//!
//! The store is `Sync`: share it between threads (for example in an `Arc`).
//!
//! # Reads
//!
//! [`Store::read`] opens a snapshot of the latest visible transaction. It
//! sees exactly the transactions up to that point, however many commit
//! while it is open. A read checks the version overlay first (see
//! [`crate::storage::mvcc`]) and falls back to the tree.
//!
//! # Writes
//!
//! [`Store::write`] opens a transaction on a snapshot. Its changes are
//! buffered, and its reads see them. At commit:
//!
//! 1. Under the commit lock: if a key it wrote was written by a transaction
//!    that committed after its snapshot, it fails with [`Error::Conflict`]
//!    (first committer wins; retry it). Otherwise its changes are appended to
//!    the log and added to the overlay as versions with a new number.
//! 2. Without the lock: the log is synced according to the [`Durability`]
//!    setting, so concurrent committers share syncs (group commit). The
//!    transaction then becomes visible to new snapshots. Under
//!    [`Durability::Full`], that happens only once it is durable, so no
//!    reader ever sees a commit that a crash could undo.
//! 3. Versions older than every open snapshot are **folded** into the tree.
//!
//! # Checkpoints
//!
//! A checkpoint writes the tree's changed nodes to the database file in one
//! copy-on-write commit, records the last included transaction in the
//! header, and resets the log. It runs when the log reaches
//! [`Options::checkpoint_bytes`], on [`Store::close`], and after recovery.
//! The log can only be reset once every transaction is folded, so a
//! snapshot held open for a long time postpones checkpoints and lets the log
//! grow, as with SQLite's WAL.
//!
//! Readers never wait for transactions. They do wait briefly while a fold
//! applies versions to the tree (microseconds), and during a checkpoint
//! (one sync of the database file).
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
//! An I/O error in a commit, fold or checkpoint **poisons** the store: memory
//! and disk may disagree, so every later call returns [`Error::Poisoned`].
//! Reopen the store to recover from disk.

use std::collections::BTreeMap;
use std::ops::Bound;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::{Duration, Instant};

use crate::error::{Error, Result};
use crate::storage::betree::{BeTree, DEFAULT_CACHE_PAGES};
use crate::storage::format::DEFAULT_PAGE_SIZE;
use crate::storage::log::{Change, Log};
use crate::storage::mvcc::{Snapshots, Versions};
use crate::storage::vfs::{FileStorage, Storage};

type Key = Vec<u8>;
type Val = Vec<u8>;

/// When a commit is made durable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Durability {
    /// Sync the log before `commit` returns, and only then make the commit
    /// visible. Every acknowledged commit survives a crash. Concurrent
    /// commits share syncs (group commit).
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

// Locks are always taken in this order, and readers never hold two at once:
// commit, snapshots, tree, versions. That rules out deadlocks.

/// An ordered key-value store with snapshot reads and atomic, durable,
/// optimistic write transactions.
pub struct Store<D: Storage, L: Storage> {
    /// The state as of the fold point `folded`.
    tree: RwLock<BeTree<D>>,
    log: Log<L>,
    /// Versions of the transactions after the fold point.
    versions: RwLock<Versions>,
    snapshots: Mutex<Snapshots>,
    /// Serializes conflict checks, log appends and version inserts. Holds
    /// the last committed transaction.
    commit: Mutex<u64>,
    /// The newest transaction whose versions are in the overlay or the tree.
    inserted: AtomicU64,
    /// The newest transaction new snapshots see. Never above `inserted`.
    visible: AtomicU64,
    /// The tree holds every transaction up to this one, and no later one.
    folded: AtomicU64,
    last_sync: Mutex<Instant>,
    options: Options,
    max_key_len: usize,
    max_entry_len: usize,
    poisoned: AtomicBool,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn read<T>(l: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    l.read().unwrap_or_else(PoisonError::into_inner)
}

fn write<T>(l: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    l.write().unwrap_or_else(PoisonError::into_inner)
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
            max_key_len: tree.max_key_len(),
            max_entry_len: tree.max_entry_len(),
            tree: RwLock::new(tree),
            log,
            versions: RwLock::default(),
            snapshots: Mutex::default(),
            commit: Mutex::new(last_txn),
            inserted: AtomicU64::new(last_txn),
            visible: AtomicU64::new(last_txn),
            folded: AtomicU64::new(last_txn),
            last_sync: Mutex::new(Instant::now()),
            options,
            poisoned: AtomicBool::new(false),
        })
    }

    fn check_poisoned(&self) -> Result<()> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(Error::Poisoned);
        }
        Ok(())
    }

    /// Runs `op`, poisoning the store if it fails.
    fn guard<T>(&self, op: impl FnOnce() -> Result<T>) -> Result<T> {
        op().inspect_err(|_| self.poisoned.store(true, Ordering::Release))
    }

    // ---- snapshots and reads ----

    /// Registers a snapshot of the latest visible transaction. Reading
    /// `visible` under the registry lock means a fold, which computes its
    /// limit under the same lock, can never pass this snapshot.
    fn begin(&self) -> u64 {
        let mut snapshots = lock(&self.snapshots);
        let txn = self.visible.load(Ordering::Acquire);
        snapshots.register(txn);
        txn
    }

    fn end(&self, snapshot: u64) {
        lock(&self.snapshots).unregister(snapshot);
    }

    /// Opens a read snapshot of the latest visible transaction.
    pub fn read(&self) -> Result<ReadTx<'_, D, L>> {
        self.check_poisoned()?;
        Ok(ReadTx {
            store: self,
            snapshot: self.begin(),
        })
    }

    /// The latest visible value of `key`.
    pub fn get(&self, key: &[u8]) -> Result<Option<Vec<u8>>> {
        self.read()?.get(key)
    }

    /// The latest visible `(key, value)` pairs within the bounds, in order.
    pub fn range(&self, start: Bound<&[u8]>, end: Bound<&[u8]>) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
        self.read()?.range(start, end)
    }

    fn get_at(&self, key: &[u8], snapshot: u64) -> Result<Option<Val>> {
        self.check_poisoned()?;
        // Overlay first, then the tree, never both locks at once. A fold
        // holds both while it moves versions, so whichever side of a fold
        // each read falls on, the version is found in one place or the other.
        if let Some(decided) = read(&self.versions).read(key, snapshot) {
            return Ok(decided);
        }
        read(&self.tree).get(key)
    }

    fn range_at(
        &self,
        start: Bound<&[u8]>,
        end: Bound<&[u8]>,
        snapshot: u64,
    ) -> Result<Vec<(Key, Val)>> {
        self.check_poisoned()?;
        let overlay = read(&self.versions).range(start, end, snapshot);
        let base = read(&self.tree).range(start, end)?;
        Ok(merge(base, overlay))
    }

    // ---- writes ----

    /// Opens a write transaction on a snapshot of the latest visible
    /// transaction.
    pub fn write(&self) -> Result<WriteTx<'_, D, L>> {
        self.check_poisoned()?;
        Ok(WriteTx {
            store: self,
            snapshot: Some(self.begin()),
            writes: BTreeMap::new(),
        })
    }

    /// Commits `changes` made on `snapshot`, and unregisters the snapshot.
    fn commit(&self, snapshot: u64, changes: Vec<Change>) -> Result<u64> {
        // The snapshot stays registered through the conflict check: it keeps
        // the fold from removing versions the check must see.
        struct Release<'a, D: Storage, L: Storage>(&'a Store<D, L>, u64);
        impl<D: Storage, L: Storage> Drop for Release<'_, D, L> {
            fn drop(&mut self) {
                self.0.end(self.1);
            }
        }
        let release = Release(self, snapshot);
        self.check_poisoned()?;

        let txn = {
            let mut last_txn = lock(&self.commit);
            if changes.is_empty() {
                return Ok(*last_txn);
            }
            self.check_poisoned()?;
            {
                let versions = read(&self.versions);
                if changes
                    .iter()
                    .any(|(key, _)| versions.newest_txn(key).is_some_and(|t| t > snapshot))
                {
                    return Err(Error::Conflict);
                }
            }
            let txn = match self.log.append(&changes) {
                Ok(txn) => txn,
                Err(e) => {
                    // A transaction too large to log fails cleanly; a write
                    // error leaves the log in an unknown state.
                    if self.log.is_poisoned() {
                        self.poisoned.store(true, Ordering::Release);
                    }
                    return Err(e);
                }
            };
            write(&self.versions).insert(txn, &changes);
            self.inserted.store(txn, Ordering::Release);
            *last_txn = txn;
            txn
        };
        drop(release);

        self.guard(|| {
            match self.options.durability {
                Durability::Full => {
                    self.log.sync_through(txn)?;
                    self.publish_durable();
                }
                Durability::Batched(every) => {
                    self.visible.fetch_max(txn, Ordering::AcqRel);
                    let mut last_sync = lock(&self.last_sync);
                    if last_sync.elapsed() >= every {
                        self.log.sync_all()?;
                        *last_sync = Instant::now();
                    }
                }
                Durability::NoSync => {
                    self.visible.fetch_max(txn, Ordering::AcqRel);
                }
            }
            self.fold()?;
            if self.log.records_len() >= self.options.checkpoint_bytes {
                self.checkpoint_inner()?;
            }
            Ok(txn)
        })
    }

    /// Makes every durable transaction visible. Another thread's sync can
    /// cover a record whose versions are not inserted yet (the committer
    /// still holds the commit lock between append and insert), so stop at
    /// `inserted`. That window is too narrow for the tests to hit.
    fn publish_durable(&self) {
        let durable = self
            .log
            .durable_txn()
            .min(self.inserted.load(Ordering::Acquire));
        self.visible.fetch_max(durable, Ordering::AcqRel);
    }

    /// Moves versions older than every open snapshot into the tree.
    fn fold(&self) -> Result<()> {
        let limit = {
            let snapshots = lock(&self.snapshots);
            let visible = self.visible.load(Ordering::Acquire);
            snapshots
                .oldest()
                .map_or(visible, |oldest| oldest.min(visible))
        };
        if limit <= self.folded.load(Ordering::Acquire) {
            return Ok(());
        }
        let mut tree = write(&self.tree);
        // Hold the overlay until the tree has the versions, so no reader
        // finds them in neither place.
        let mut versions = write(&self.versions);
        let changes = versions.drain_through(limit);
        apply(&mut tree, &changes)?;
        self.folded.fetch_max(limit, Ordering::AcqRel);
        Ok(())
    }

    /// Makes every commit so far durable and visible.
    pub fn sync(&self) -> Result<()> {
        self.check_poisoned()?;
        self.guard(|| {
            self.log.sync_all()?;
            self.publish_durable();
            *lock(&self.last_sync) = Instant::now();
            Ok(())
        })
    }

    /// Writes every committed change to the database file and empties the
    /// log. Returns `false`, doing nothing, if an open snapshot still needs
    /// versions that only the log and memory hold.
    pub fn checkpoint(&self) -> Result<bool> {
        self.check_poisoned()?;
        self.guard(|| self.checkpoint_inner())
    }

    fn checkpoint_inner(&self) -> Result<bool> {
        // No commits while the log is reset.
        let last_txn = lock(&self.commit);
        self.log.sync_all()?;
        self.publish_durable();
        self.fold()?;
        if self.folded.load(Ordering::Acquire) < *last_txn {
            return Ok(false);
        }
        write(&self.tree).commit_checkpoint(*last_txn)?;
        self.log.reset(*last_txn).map(|_| true)
    }

    /// Checkpoints and closes the store, leaving the log empty.
    pub fn close(self) -> Result<()> {
        // No snapshot can be open: they borrow the store.
        let done = self.checkpoint()?;
        debug_assert!(done);
        Ok(())
    }

    /// The last committed transaction.
    pub fn last_txn(&self) -> u64 {
        *lock(&self.commit)
    }

    /// The newest transaction that new snapshots see.
    pub fn visible_txn(&self) -> u64 {
        self.visible.load(Ordering::Acquire)
    }

    /// The last transaction known to survive a crash.
    pub fn durable_txn(&self) -> u64 {
        let checkpoint = read(&self.tree).pager().header().checkpoint_txn;
        self.log.durable_txn().max(checkpoint)
    }

    /// Snapshots currently open (read and write transactions).
    pub fn open_snapshots(&self) -> usize {
        lock(&self.snapshots).count()
    }

    /// Transactions whose versions are still in memory, not yet in the tree.
    pub fn unfolded_txns(&self) -> usize {
        read(&self.versions).txn_count()
    }

    /// The tree, as of the fold point. For inspection and tests. Drop the
    /// guard before committing or checkpointing: both may need to write the
    /// tree, and would wait for it forever.
    pub fn tree(&self) -> RwLockReadGuard<'_, BeTree<D>> {
        read(&self.tree)
    }

    pub fn log(&self) -> &Log<L> {
        &self.log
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

/// Applies sorted overlay entries (`None` deletes) over sorted base entries.
fn merge(base: Vec<(Key, Val)>, overlay: Vec<(Key, Option<Val>)>) -> Vec<(Key, Val)> {
    let mut out = Vec::with_capacity(base.len() + overlay.len());
    let mut base = base.into_iter().peekable();
    for (key, value) in overlay {
        while let Some(entry) = base.next_if(|(k, _)| *k < key) {
            out.push(entry);
        }
        base.next_if(|(k, _)| *k == key);
        if let Some(v) = value {
            out.push((key, v));
        }
    }
    out.extend(base);
    out
}

/// A read snapshot. It sees the same data however long it stays open, and
/// it holds back folding and checkpoints while it does: keep it short.
pub struct ReadTx<'a, D: Storage, L: Storage> {
    store: &'a Store<D, L>,
    snapshot: u64,
}

impl<D: Storage, L: Storage> ReadTx<'_, D, L> {
    /// The transaction this snapshot sees up to.
    pub fn snapshot(&self) -> u64 {
        self.snapshot
    }

    pub fn get(&self, key: &[u8]) -> Result<Option<Vec<u8>>> {
        self.store.get_at(key, self.snapshot)
    }

    pub fn range(&self, start: Bound<&[u8]>, end: Bound<&[u8]>) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
        self.store.range_at(start, end, self.snapshot)
    }
}

impl<D: Storage, L: Storage> Drop for ReadTx<'_, D, L> {
    fn drop(&mut self) {
        self.store.end(self.snapshot);
    }
}

/// A write transaction on a snapshot. Reads through it see its own changes.
/// Dropping it discards them.
pub struct WriteTx<'a, D: Storage, L: Storage> {
    store: &'a Store<D, L>,
    /// `None` once `commit` has taken over unregistering it.
    snapshot: Option<u64>,
    writes: BTreeMap<Key, Option<Val>>,
}

impl<D: Storage, L: Storage> WriteTx<'_, D, L> {
    fn snapshot(&self) -> u64 {
        self.snapshot.expect("open until commit")
    }

    /// Stores `value` under `key` when the transaction commits.
    pub fn put(&mut self, key: &[u8], value: &[u8]) -> Result<()> {
        // Check the tree's limits now, so a logged transaction can always be
        // applied, during folds and during replay.
        if key.len() > self.store.max_key_len {
            return Err(Error::InvalidArgument("key too long"));
        }
        if key.len() + value.len() > self.store.max_entry_len {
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
            None => self.store.get_at(key, self.snapshot()),
        }
    }

    /// `(key, value)` pairs within the bounds as this transaction sees them.
    pub fn range(&self, start: Bound<&[u8]>, end: Bound<&[u8]>) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
        let base = self.store.range_at(start, end, self.snapshot())?;
        let own = if matches!((start, end), (Bound::Included(s) | Bound::Excluded(s), Bound::Included(e) | Bound::Excluded(e)) if s > e)
        {
            Vec::new()
        } else {
            self.writes
                .range::<[u8], _>((start, end))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect()
        };
        Ok(merge(base, own))
    }

    /// Commits atomically and returns the transaction's number. Fails with
    /// [`Error::Conflict`] if a transaction that committed after this one's
    /// snapshot wrote one of the same keys; retry it on a new snapshot. An
    /// empty transaction commits nothing and returns the last number.
    pub fn commit(mut self) -> Result<u64> {
        let snapshot = self.snapshot.take().expect("open until commit");
        let changes = std::mem::take(&mut self.writes).into_iter().collect();
        self.store.commit(snapshot, changes)
    }
}

impl<D: Storage, L: Storage> Drop for WriteTx<'_, D, L> {
    fn drop(&mut self) {
        if let Some(snapshot) = self.snapshot.take() {
            self.store.end(snapshot);
        }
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

    fn new_store() -> Store<MemStorage, MemStorage> {
        Store::open(MemStorage::new(), MemStorage::new(), options()).unwrap()
    }

    fn reopen(
        s: &Store<MemStorage, MemStorage>,
        options: Options,
    ) -> Store<MemStorage, MemStorage> {
        let db = MemStorage::from_vec(s.tree().pager().storage().to_vec());
        let log = MemStorage::from_vec(s.log.storage().to_vec());
        Store::open(db, log, options).unwrap()
    }

    fn put(s: &Store<MemStorage, MemStorage>, k: &[u8], v: &[u8]) -> u64 {
        let mut tx = s.write().unwrap();
        tx.put(k, v).unwrap();
        tx.commit().unwrap()
    }

    #[test]
    fn commits_survive_reopen_without_a_checkpoint() {
        let s = new_store();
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
            s.tree().pager().header().checkpoint_txn,
            0,
            "only the log has them"
        );

        let s = reopen(&s, options());
        assert_eq!(s.last_txn(), 2);
        assert_eq!(s.get(b"a").unwrap(), None);
        assert_eq!(s.get(b"b").unwrap(), Some(b"2".to_vec()));
        assert_eq!(
            s.tree().pager().header().checkpoint_txn,
            2,
            "recovery checkpoints"
        );
        assert_eq!(s.log.records_len(), 0, "and resets the log");
    }

    #[test]
    fn dropped_transactions_change_nothing() {
        let s = new_store();
        let mut tx = s.write().unwrap();
        tx.put(b"a", b"1").unwrap();
        drop(tx);
        assert_eq!(s.get(b"a").unwrap(), None);
        assert_eq!(s.write().unwrap().commit().unwrap(), 0, "empty commit");
        assert_eq!(s.log.records_len(), 0);
        assert_eq!(s.open_snapshots(), 0);
    }

    #[test]
    fn snapshots_do_not_see_later_commits() {
        let s = new_store();
        put(&s, b"k", b"v1");
        let before = s.read().unwrap();
        put(&s, b"k", b"v2");
        put(&s, b"new", b"x");
        let after = s.read().unwrap();

        assert_eq!(before.get(b"k").unwrap(), Some(b"v1".to_vec()));
        assert_eq!(before.get(b"new").unwrap(), None);
        assert_eq!(
            before
                .range(Bound::Unbounded, Bound::Unbounded)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(after.get(b"k").unwrap(), Some(b"v2".to_vec()));
        assert_eq!(
            after
                .range(Bound::Unbounded, Bound::Unbounded)
                .unwrap()
                .len(),
            2
        );
        assert!(
            s.unfolded_txns() > 0,
            "the old snapshot keeps versions in memory"
        );

        drop(before);
        drop(after);
        put(&s, b"other", b"y"); // folds once nothing pins old versions
        assert_eq!(s.unfolded_txns(), 0);
        assert_eq!(s.get(b"k").unwrap(), Some(b"v2".to_vec()));
    }

    #[test]
    fn write_write_conflicts_fail_the_second_committer() {
        let s = new_store();
        put(&s, b"x", b"0");
        let mut a = s.write().unwrap();
        let mut b = s.write().unwrap();
        a.put(b"x", b"a").unwrap();
        b.put(b"x", b"b").unwrap();
        a.commit().unwrap();
        assert!(matches!(b.commit(), Err(Error::Conflict)));
        assert_eq!(s.get(b"x").unwrap(), Some(b"a".to_vec()));

        // Deletes count as writes too.
        let mut c = s.write().unwrap();
        let mut d = s.write().unwrap();
        c.delete(b"x");
        d.put(b"x", b"d").unwrap();
        c.commit().unwrap();
        assert!(matches!(d.commit(), Err(Error::Conflict)));
        assert_eq!(
            s.open_snapshots(),
            0,
            "failed commits release their snapshot"
        );
    }

    #[test]
    fn writers_on_different_keys_both_commit() {
        let s = new_store();
        let mut a = s.write().unwrap();
        let mut b = s.write().unwrap();
        a.put(b"users/1", b"a").unwrap();
        b.put(b"users/2", b"b").unwrap();
        // Reading a key another transaction writes is not a conflict under
        // snapshot isolation; only writing the same key is.
        assert_eq!(b.get(b"users/1").unwrap(), None);
        a.commit().unwrap();
        b.commit().unwrap();
        assert_eq!(
            s.range(Bound::Unbounded, Bound::Unbounded).unwrap().len(),
            2
        );
    }

    #[test]
    fn write_transactions_range_over_their_own_changes() {
        let s = new_store();
        put(&s, b"a", b"1");
        put(&s, b"c", b"3");
        let mut tx = s.write().unwrap();
        tx.put(b"b", b"2").unwrap();
        tx.delete(b"c");
        let keys: Vec<_> = tx
            .range(Bound::Unbounded, Bound::Unbounded)
            .unwrap()
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        assert_eq!(keys, vec![b"a".to_vec(), b"b".to_vec()]);
        assert!(
            tx.range(Bound::Included(b"z"), Bound::Excluded(b"a"))
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn an_open_snapshot_postpones_checkpoints() {
        let s = new_store();
        put(&s, b"k", b"1");
        let reader = s.read().unwrap();
        put(&s, b"k", b"2");
        assert!(!s.checkpoint().unwrap(), "the reader still needs version 1");
        assert!(s.log.records_len() > 0);
        assert_eq!(reader.get(b"k").unwrap(), Some(b"1".to_vec()));
        drop(reader);
        assert!(s.checkpoint().unwrap());
        assert_eq!(s.log.records_len(), 0);
        assert_eq!(s.tree().pager().header().checkpoint_txn, 2);
        s.tree().check().unwrap();
    }

    #[test]
    fn full_durability_makes_commits_visible_only_once_durable() {
        let s = new_store();
        let txn = put(&s, b"k", b"v");
        assert!(s.durable_txn() >= txn);
        assert_eq!(s.visible_txn(), txn);
    }

    #[test]
    fn checkpoints_keep_the_log_small() {
        let opts = Options {
            checkpoint_bytes: 4096,
            ..options()
        };
        let s = Store::open(MemStorage::new(), MemStorage::new(), opts.clone()).unwrap();
        for i in 0..500u32 {
            put(&s, format!("key{i:05}").as_bytes(), &[7; 40]);
            assert!(s.log.records_len() < 4096);
        }
        assert!(s.tree().pager().header().checkpoint_txn > 400);
        let s = reopen(&s, opts);
        assert_eq!(
            s.range(Bound::Unbounded, Bound::Unbounded).unwrap().len(),
            500
        );
        s.tree().check().unwrap();
    }

    #[test]
    fn checkpoint_and_close_empty_the_log() {
        let (db, log) = (MemStorage::new(), MemStorage::new());
        let records = || log.size().unwrap() - crate::storage::log::RECORDS_START;

        let s = Store::open(&db, &log, options()).unwrap();
        let mut tx = s.write().unwrap();
        tx.put(b"k", b"v").unwrap();
        tx.commit().unwrap();
        assert!(records() > 0);
        assert!(s.checkpoint().unwrap());
        assert_eq!(s.tree().pager().header().checkpoint_txn, 1);
        assert_eq!(records(), 0);

        let mut tx = s.write().unwrap();
        tx.put(b"k", b"w").unwrap();
        tx.commit().unwrap();
        assert!(records() > 0);
        s.close().unwrap();
        assert_eq!(records(), 0, "close leaves an empty log");

        let s = Store::open(&db, &log, options()).unwrap();
        assert_eq!(s.get(b"k").unwrap(), Some(b"w".to_vec()));
        assert_eq!(s.tree().pager().header().checkpoint_txn, 2);
    }

    #[test]
    fn rejects_oversized_writes_without_poisoning() {
        let s = new_store();
        let mut tx = s.write().unwrap();
        assert!(tx.put(&vec![b'k'; 1000], b"").is_err());
        tx.put(b"ok", b"v").unwrap();
        tx.commit().unwrap();
        assert_eq!(s.get(b"ok").unwrap(), Some(b"v".to_vec()));
    }

    #[test]
    fn a_new_database_ignores_a_stale_log() {
        let old = new_store();
        put(&old, b"old", b"x");
        let stale_log = MemStorage::from_vec(old.log.storage().to_vec());
        let s = Store::open(MemStorage::new(), stale_log, options()).unwrap();
        assert_eq!(s.get(b"old").unwrap(), None);
        assert_eq!(s.last_txn(), 0);
    }

    #[test]
    fn a_log_from_another_database_is_refused() {
        let a = new_store();
        put(&a, b"a", b"1");
        let b = new_store();
        let db = MemStorage::from_vec(a.tree().pager().storage().to_vec());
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
            let s = Store::open_path(&path, Options::default()).unwrap();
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

    /// Storage whose syncs block while the gate is closed.
    struct Gated {
        inner: MemStorage,
        closed: std::sync::Mutex<bool>,
        changed: std::sync::Condvar,
    }

    impl Gated {
        fn set_closed(&self, closed: bool) {
            *self.closed.lock().unwrap() = closed;
            self.changed.notify_all();
        }
    }

    impl Storage for Gated {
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
            let mut closed = self.closed.lock().unwrap();
            while *closed {
                closed = self.changed.wait(closed).unwrap();
            }
            self.inner.sync()
        }
    }

    #[test]
    fn under_full_durability_readers_never_see_a_commit_before_it_is_durable() {
        let log = Gated {
            inner: MemStorage::new(),
            closed: std::sync::Mutex::new(false),
            changed: std::sync::Condvar::new(),
        };
        let s = Store::open(MemStorage::new(), &log, options()).unwrap();
        log.set_closed(true);
        // If an assertion fails, open the gate so the committer can finish
        // and the test fails instead of hanging.
        struct Reopen<'a>(&'a Gated);
        impl Drop for Reopen<'_> {
            fn drop(&mut self) {
                self.0.set_closed(false);
            }
        }
        std::thread::scope(|scope| {
            let _reopen = Reopen(&log);
            let committer = scope.spawn(|| {
                let mut tx = s.write().unwrap();
                tx.put(b"k", b"v").unwrap();
                tx.commit().unwrap()
            });
            // Wait until the commit is logged and stuck in its sync.
            while s.last_txn() == 0 {
                std::thread::yield_now();
            }
            assert_eq!(s.read().unwrap().snapshot(), 0);
            assert_eq!(s.get(b"k").unwrap(), None, "not durable, so not visible");
            // Another writer works on the durable state; it conflicts with
            // the pending commit, which will win.
            let mut tx = s.write().unwrap();
            tx.put(b"k", b"other").unwrap();
            assert!(matches!(tx.commit(), Err(Error::Conflict)));

            log.set_closed(false);
            assert_eq!(committer.join().unwrap(), 1);
        });
        assert_eq!(s.visible_txn(), 1);
        assert_eq!(s.get(b"k").unwrap(), Some(b"v".to_vec()));
    }

    #[test]
    fn the_store_is_shareable_between_threads() {
        fn assert_sync<T: Send + Sync>() {}
        assert_sync::<Store<MemStorage, MemStorage>>();
        assert_sync::<Store<FileStorage, FileStorage>>();
    }
}
