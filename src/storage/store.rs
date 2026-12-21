//! The storage engine: a Bε-tree checkpointed to the database file, a log of
//! the transactions since the last checkpoint, and MVCC on top.
//!
//! The store is `Sync`: share it between threads (for example in an `Arc`).
//!
//! # Reads
//!
//! [`Store::read`](Core::read) opens a snapshot of the latest visible transaction. It
//! sees exactly the transactions up to that point, however many commit
//! while it is open. A read checks the version overlay first (see
//! [`crate::storage::mvcc`]) and falls back to the tree.
//!
//! Reads copy nothing: `get` returns [`Bytes`] and iterators yield
//! [`Entry`] pairs, which borrow from the tree's node or the overlay's
//! version and keep it in memory while they live. Large values are read
//! into new buffers. `range` collects owned pairs.
//!
//! # Writes
//!
//! [`Store::write`](Core::write) opens a transaction on a snapshot. Its changes are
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
//! copy-on-write commit and records the last included transaction in the
//! header. It runs when the log reaches [`Options::checkpoint_bytes`], on
//! [`Store::checkpoint`](Core::checkpoint) and [`Store::close`], and after
//! recovery.
//!
//! The log is two segments (see [`crate::storage::segments`]), so commits
//! never wait for a checkpoint. A checkpoint runs in steps:
//!
//! 1. **Cut**, under the commit lock: the log's other segment becomes the
//!    one commits append to, and the last committed transaction is the
//!    checkpoint's cut. Folds stop at the cut from now on.
//! 2. **Fold** every transaction up to the cut into the tree. That waits
//!    for every write transaction older than the cut to close: one held
//!    open for a long time postpones checkpoints and lets the log grow.
//!    Read snapshots hold nothing back.
//! 3. **Write** the tree to the database file, holding the tree lock.
//!    Commits go on, into the overlay; their folds skip the tree meanwhile.
//! 4. **Finish**: reset the segment before the cut. If it holds large
//!    values, that waits for transactions older than the checkpoint to
//!    close (see "Large values").
//!
//! By default the steps run on a thread of the store's own, which commits
//! wake once the log is full. Closing a write transaction wakes it when a
//! checkpoint waits for one; while a reset waits for older transactions,
//! the thread looks again every 10 ms, so closing a read snapshot
//! costs nothing. **Backpressure** keeps a slow disk from letting
//! the log grow without bound: while a checkpoint writes, a commit waits
//! once the log has grown to twice [`Options::checkpoint_bytes`] since the
//! cut. With [`Options::background_checkpoints`] off, or where threads are
//! unavailable, the commit that fills the log cuts it and the next commit
//! does the rest.
//!
//! # Readers never wait
//!
//! The tree and the overlay are both persistent: a commit, fold or
//! checkpoint builds new ones beside the old, sharing what did not change,
//! and then **publishes** them together as one view (a `View`, RocksDB's
//! "super version") by swapping one `Arc`. A transaction takes the view
//! when it begins, a moment's read lock, and reads it with no lock however
//! long it stays open: it never waits for a commit, a fold's tree work or
//! a checkpoint's I/O, and none of them waits for it.
//!
//! - A transaction reads its view at the latest visible transaction, or at
//!   the view's newest if a commit is visible but not yet published in the
//!   view it took. A fold moves only visible transactions into the tree,
//!   so the snapshot is never older than the view's tree.
//! - **Folds** move versions older than every open *write* snapshot into
//!   the tree. A fold freezes the overlay's active layer under the commit
//!   lock, folds the frozen layers outside it while commits go on in a new
//!   active layer, and publishes the new tree with the trimmed layers. See
//!   [`crate::storage::mvcc`].
//! - **Readers never free a view.** A replaced view goes to a retired list,
//!   and the writers free it once no one else holds it. If a reader dropped
//!   the last reference, it would free every node the newer view no longer
//!   shares, tens of milliseconds after a large fold.
//! - **Commits fold in batches** of [`FOLD_BATCH`] transactions, or sooner
//!   once the overlay holds [`FOLD_CHANGES`] changes, so a few large
//!   transactions do not make it grow without bound. A fold applies its
//!   changes in one [`BeTree::write_batch`], so each node on the way is
//!   rebuilt once per fold, not once per change: larger batches are cheaper
//!   per commit, and readers find unfolded versions in the overlay at the
//!   cost of one more lookup. Checkpoints fold everything.
//!
//! # Large values
//!
//! A value over [`Options::blob_threshold`] is written to the log when it is
//! put, as a blob record, and the transaction, its commit record, the
//! overlay and the tree hold only a [`crate::storage::blob::Blob`] that reads
//! it from there (see [`crate::storage::log`]). A checkpoint copies it to
//! overflow pages a page at a time. [`WriteTx::put_from`] streams a value
//! in from a reader, and [`ReadTx::get_reader`] streams one out, so a large
//! value is never held in memory whole. `get` and iterators still return
//! whole values.
//!
//! A transaction that wrote a blob **pins** it until it commits or is
//! dropped, and a checkpoint does not cut the log while a blob is pinned in
//! the segment it would retire: an open transaction holding a large value
//! postpones checkpoints, as an open write snapshot does. One already cut
//! goes on.
//!
//! A checkpoint that resets a segment moves its blobs, and a view from
//! before the checkpoint may still read them there. So the views of each
//! period between two checkpoints share an **era**, each era holding the
//! next, and a reset of a segment that may hold blobs waits until no view
//! from an era before the checkpoint is left: a transaction held open
//! postpones it, and the next cut, until it closes. The checkpoint has
//! written the database file by then, and folds go on. A segment with no
//! blobs is reset at once.
//!
//! # Recovery
//!
//! [`Store::open`] opens the tree at its last checkpoint, replays the log
//! records after it from both segments (in batches of several thousand
//! changes), checkpoints them, and resets the log. A crash at any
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
use std::marker::PhantomData;
use std::ops::Bound;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{
    Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError, RwLock, RwLockReadGuard,
    RwLockWriteGuard, Weak,
};
use std::time::{Duration, Instant};

use crate::error::{Error, Result};
use crate::storage::betree::{
    BeTree, Chunk, DEFAULT_CACHE_PAGES, TreeSnapshot, ValueCursor, as_slice,
};
pub use crate::storage::betree::{Bytes, Entry};
use crate::storage::blob::{Data, READ_CHUNK};
use crate::storage::format::{CommitSyncs, DEFAULT_PAGE_SIZE};
use crate::storage::log::Change;
use crate::storage::mvcc::{Overlay, OverlayCursor, Snapshots};
use crate::storage::segments::Segments;
use crate::storage::vfs::{FileStorage, Storage};

type Key = Vec<u8>;

/// When a commit is made durable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Durability {
    /// Sync the log before `commit` returns, and only then make the commit
    /// visible. Every acknowledged commit survives a crash. Concurrent
    /// commits share syncs (group commit).
    Full,
    /// Sync the log in the background, at most this long after each commit,
    /// and on [`Store::sync`](Core::sync), checkpoints, close and drop. Commits never
    /// wait for a sync. A crash loses at most the commits of the last
    /// interval (plus one sync's duration), and never part of one.
    ///
    /// Where threads are unavailable (WebAssembly in browsers), a commit
    /// syncs instead when the last sync is at least this old, so the last
    /// commits stay unsynced until the next commit, sync or close.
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
    /// Values larger than this are written to the log as soon as they are
    /// put, and held by reference from then on (see "Large values").
    pub blob_threshold: usize,
    /// How checkpoints make themselves durable: one sync, checked against a
    /// manifest after a crash (the default), or two.
    pub commit_syncs: CommitSyncs,
    /// Run checkpoints on a thread of the store's own, so commits never wait
    /// for one (the default). Off, or where threads are unavailable, the
    /// commit that fills the log starts a checkpoint and the next one
    /// finishes it.
    pub background_checkpoints: bool,
}

/// Values above this size are written to the log when they are put.
pub const DEFAULT_BLOB_THRESHOLD: usize = 64 << 10;

impl Default for Options {
    fn default() -> Self {
        Options {
            durability: Durability::Full,
            checkpoint_bytes: 4 << 20,
            page_size: DEFAULT_PAGE_SIZE,
            cache_pages: DEFAULT_CACHE_PAGES,
            blob_threshold: DEFAULT_BLOB_THRESHOLD,
            commit_syncs: CommitSyncs::default(),
            background_checkpoints: true,
        }
    }
}

// Locks are always taken in this order, and readers never hold two at once:
// commit, snapshots, tree, versions, view. That rules out deadlocks. Readers
// only ever take `versions` and `view`, each for a moment.

/// An ordered key-value store with snapshot reads and atomic, durable,
/// optimistic write transactions. Its methods are those of [`Core`], the
/// state it shares with its checkpoint thread.
pub struct Store<D: Storage + 'static, L: Storage + 'static> {
    core: Arc<Core<D, L>>,
    /// Background checkpoints, when enabled and threads are available.
    checkpointer: Option<std::thread::JoinHandle<()>>,
}

impl<D: Storage + 'static, L: Storage + 'static> std::ops::Deref for Store<D, L> {
    type Target = Core<D, L>;

    fn deref(&self) -> &Core<D, L> {
        &self.core
    }
}

/// The state of a [`Store`], shared with its checkpoint thread. Use it
/// through a `Store`.
pub struct Core<D: Storage + 'static, L: Storage + 'static> {
    /// The tree as of the fold point `folded`. Only writers lock it: folds
    /// and checkpoints.
    tree: Mutex<BeTree<D>>,
    /// What transactions read: the tree and the overlay, published together
    /// (see "Readers never wait"). Replaced, never changed.
    current: RwLock<Arc<View<D>>>,
    /// Views since replaced that a transaction may still hold. Only writers
    /// free them.
    retired: Mutex<Vec<Arc<View<D>>>>,
    /// The era of the views before the last checkpoint's: alive while any
    /// such view is (see "Large values").
    old_era: Mutex<Weak<Era>>,
    /// The transaction the database file holds, as of the last checkpoint.
    checkpointed: AtomicU64,
    /// The log's two segments. Shared with the sync timer's thread.
    log: Arc<Segments<L>>,
    /// Background syncs for [`Durability::Batched`].
    timer: Option<SyncTimer>,
    /// The snapshots of open write transactions.
    snapshots: Mutex<Snapshots>,
    /// Serializes conflict checks, log appends and version inserts. Holds
    /// the last committed transaction.
    commit: Mutex<u64>,
    /// The newest transaction whose versions are published.
    inserted: AtomicU64,
    /// The newest transaction new snapshots see. Never above `inserted`.
    visible: AtomicU64,
    /// The tree holds every transaction up to this one, and no later one.
    folded: AtomicU64,
    last_sync: Mutex<Instant>,
    /// Serializes checkpoints, which run in steps (see "Checkpoints").
    checkpointing: Mutex<()>,
    /// What the checkpoint thread is asked to do, and what it is doing.
    ckpt: Mutex<CkptState>,
    /// Signals changes of `ckpt`: requests to the thread, progress to
    /// commits held back.
    ckpt_changed: Condvar,
    /// While a checkpoint is in progress, its cut: folds go no further, so
    /// the tree it writes holds exactly the transactions up to it.
    fold_cap: AtomicU64,
    /// True while a checkpoint waits for an older write snapshot to close.
    checkpoint_waiting: AtomicBool,
    /// True if a thread runs the checkpoints.
    background: AtomicBool,
    options: Options,
    max_key_len: usize,
    max_value_len: usize,
    poisoned: AtomicBool,
}

#[derive(Debug, Default)]
struct CkptState {
    /// A checkpoint is due, or one waiting for snapshots may go on.
    requested: bool,
    /// The store is closing: the thread exits.
    stop: bool,
    /// A checkpoint is writing the tree to the database file.
    writing: bool,
}

/// The tree and the overlay as of one moment, which a transaction reads
/// with no lock however long it stays open (see "Readers never wait").
struct View<D: Storage> {
    /// The tree, holding every transaction up to `folded`.
    tree: Arc<TreeSnapshot<D>>,
    /// The versions of the transactions after `folded`, up to `inserted`.
    overlay: Overlay,
    folded: u64,
    inserted: u64,
    era: Arc<Era>,
}

impl<D: Storage> View<D> {
    /// The value of `key` at `snapshot`, which must be within the view.
    fn get(&self, key: &[u8], snapshot: u64) -> Result<Option<Bytes>> {
        match self.overlay.read(key, snapshot) {
            Some(version) => version.bytes(),
            None => self.tree.get_bytes(key),
        }
    }

    /// Where the value of `key` at `snapshot` is, for reading it in pieces.
    fn locate(&self, key: &[u8], snapshot: u64) -> Result<Option<Source<D>>> {
        match self.overlay.read(key, snapshot) {
            Some(version) => Ok(version.value().cloned().map(Source::Data)),
            None => Ok(self.tree.value(key)?.map(Source::Tree)),
        }
    }

    /// The same view with another overlay.
    fn with_overlay(&self, overlay: Overlay, inserted: u64) -> View<D> {
        View {
            tree: self.tree.clone(),
            overlay,
            folded: self.folded,
            inserted,
            era: self.era.clone(),
        }
    }
}

/// The views published between two checkpoints. Each era holds the next,
/// so a view keeps its own era and every later one alive: the era before a
/// checkpoint's is alive exactly while some view from before it is.
#[derive(Default)]
struct Era {
    next: OnceLock<Arc<Era>>,
}

impl Drop for Era {
    /// Drops a long chain without recursing once per era.
    fn drop(&mut self) {
        let mut next = self.next.take();
        while let Some(era) = next {
            match Arc::try_unwrap(era) {
                Ok(mut era) => next = era.next.take(),
                Err(_) => break,
            }
        }
    }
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
    /// Opens or creates the database at `path`, with its log segments at
    /// `path-log` and `path-log2`.
    pub fn open_path(path: impl AsRef<std::path::Path>, options: Options) -> Result<Self> {
        let path = path.as_ref();
        let log_path = |suffix: &str| {
            let mut log_path = path.as_os_str().to_owned();
            log_path.push(suffix);
            log_path
        };
        Store::open(
            FileStorage::open(path)?,
            [
                FileStorage::open(log_path("-log"))?,
                FileStorage::open(log_path("-log2"))?,
            ],
            options,
        )
    }
}

impl<D: Storage + 'static, L: Storage + 'static> Store<D, L> {
    /// Opens the database in `db` with its log in the two segments `logs`,
    /// recovering from a crash if needed. An empty `db` creates a new
    /// database (and discards whatever `logs` hold).
    pub fn open(db: D, logs: [L; 2], options: Options) -> Result<Self> {
        let new_db = db.size()? == 0;
        let mut tree = if new_db {
            BeTree::create(db, options.page_size)?
        } else {
            BeTree::open(db)?
        };
        tree.set_cache_capacity(options.cache_pages);
        tree.set_commit_syncs(options.commit_syncs);
        let header = *tree.pager().header();

        let (log, replay) = if new_db {
            (Segments::create(logs, header.db_id, 0)?, Vec::new())
        } else {
            // A database that never checkpointed may have crashed while
            // creating its log; then a damaged log header is expected.
            let fresh_db = header.sequence == 0 && header.checkpoint_txn == 0;
            Segments::open(logs, header.db_id, header.checkpoint_txn, fresh_db)?
        };

        let mut last_txn = header.checkpoint_txn;
        let mut batch = Vec::new();
        for (txn, changes) in replay {
            batch.extend(changes);
            last_txn = txn;
            if batch.len() >= REPLAY_BATCH {
                apply(&mut tree, std::mem::take(&mut batch))?;
            }
        }
        apply(&mut tree, batch)?;
        if last_txn != header.checkpoint_txn {
            tree.commit_checkpoint(last_txn)?;
        }
        log.ensure_fresh(last_txn)?;
        let log = Arc::new(log);
        let timer = match options.durability {
            Durability::Batched(_) => SyncTimer::start(log.clone()),
            _ => None,
        };

        let core = Arc::new(Core {
            max_key_len: tree.max_key_len(),
            max_value_len: tree.max_value_len(),
            current: RwLock::new(Arc::new(View {
                tree: Arc::new(tree.snapshot()),
                overlay: Overlay::default(),
                folded: last_txn,
                inserted: last_txn,
                era: Arc::default(),
            })),
            retired: Mutex::new(Vec::new()),
            old_era: Mutex::new(Weak::new()),
            checkpointed: AtomicU64::new(last_txn),
            tree: Mutex::new(tree),
            log,
            timer,
            snapshots: Mutex::default(),
            commit: Mutex::new(last_txn),
            inserted: AtomicU64::new(last_txn),
            visible: AtomicU64::new(last_txn),
            folded: AtomicU64::new(last_txn),
            last_sync: Mutex::new(Instant::now()),
            checkpointing: Mutex::new(()),
            ckpt: Mutex::default(),
            ckpt_changed: Condvar::new(),
            fold_cap: AtomicU64::new(u64::MAX),
            checkpoint_waiting: AtomicBool::new(false),
            background: AtomicBool::new(false),
            options,
            poisoned: AtomicBool::new(false),
        });
        let checkpointer = if core.options.background_checkpoints {
            Checkpointer::start(core.clone())
        } else {
            None
        };
        core.background
            .store(checkpointer.is_some(), Ordering::Release);
        Ok(Store { core, checkpointer })
    }

    /// Checkpoints and closes the store, leaving the log empty.
    pub fn close(mut self) -> Result<()> {
        self.stop_checkpointer();
        // No snapshot can be open: they borrow the store.
        let done = self.core.checkpoint()?;
        debug_assert!(done);
        Ok(())
    }

    /// Stops the checkpoint thread, once any checkpoint it is running is
    /// done.
    fn stop_checkpointer(&mut self) {
        if let Some(thread) = self.checkpointer.take() {
            lock(&self.core.ckpt).stop = true;
            self.core.ckpt_changed.notify_all();
            let _ = thread.join();
            self.core.background.store(false, Ordering::Release);
        }
    }
}

impl<D: Storage + 'static, L: Storage + 'static> Drop for Store<D, L> {
    fn drop(&mut self) {
        self.stop_checkpointer();
    }
}

/// The checkpoint thread: runs checkpoints when commits ask for one, until
/// the store closes or is poisoned.
struct Checkpointer;

impl Checkpointer {
    /// Starts the thread, or returns `None` where threads are unavailable.
    fn start<D: Storage + 'static, L: Storage + 'static>(
        core: Arc<Core<D, L>>,
    ) -> Option<std::thread::JoinHandle<()>> {
        std::thread::Builder::new()
            .name("ringdb-checkpoint".into())
            .spawn(move || {
                loop {
                    {
                        let mut state = lock(&core.ckpt);
                        while !state.requested && !state.stop {
                            if core.reset_pending() {
                                // Views from before the checkpoint close
                                // without a word: look again in a while.
                                let (next, timeout) = core
                                    .ckpt_changed
                                    .wait_timeout(state, RESET_POLL)
                                    .unwrap_or_else(PoisonError::into_inner);
                                state = next;
                                if timeout.timed_out() {
                                    break;
                                }
                            } else {
                                state = core
                                    .ckpt_changed
                                    .wait(state)
                                    .unwrap_or_else(PoisonError::into_inner);
                            }
                        }
                        if state.stop {
                            return;
                        }
                        state.requested = false;
                    }
                    if core.check_poisoned().is_err() {
                        return;
                    }
                    // An error poisons the store; the next loop sees it.
                    let _ = core.guard(|| core.checkpoint_step(true));
                }
            })
            .ok()
    }
}

impl<D: Storage + 'static, L: Storage + 'static> Core<D, L> {
    fn check_poisoned(&self) -> Result<()> {
        // The log is poisoned on its own when a background sync fails.
        if self.poisoned.load(Ordering::Acquire) || self.log.is_poisoned() {
            return Err(Error::Poisoned);
        }
        Ok(())
    }

    /// Runs `op`, poisoning the store if it fails.
    fn guard<T>(&self, op: impl FnOnce() -> Result<T>) -> Result<T> {
        op().inspect_err(|_| self.poisoned.store(true, Ordering::Release))
    }

    // ---- snapshots and reads ----

    /// The published view, and the snapshot a transaction starting now
    /// reads it at: the latest visible transaction, or the view's newest if
    /// a commit is visible but not yet in the view taken. A fold publishes a
    /// tree only up to a visible transaction, so the snapshot is never older
    /// than the view's tree.
    fn capture(&self) -> (Arc<View<D>>, u64) {
        let view = read(&self.current).clone();
        let snapshot = self.visible.load(Ordering::Acquire).min(view.inserted);
        (view, snapshot)
    }

    /// Registers a write snapshot. Taking it under the registry lock means a
    /// fold, which computes its limit under the same lock, can never pass
    /// it.
    fn begin_write(&self) -> (Arc<View<D>>, u64) {
        let mut snapshots = lock(&self.snapshots);
        let (view, snapshot) = self.capture();
        snapshots.register(snapshot);
        (view, snapshot)
    }

    fn end(&self, snapshot: u64) {
        lock(&self.snapshots).unregister(snapshot);
        // A checkpoint may have waited for this snapshot. (It sets the flag
        // before it looks at the snapshots, so this cannot miss it.)
        if self.checkpoint_waiting.load(Ordering::Acquire) {
            self.request_checkpoint();
        }
    }

    /// Opens a read snapshot of the latest visible transaction. It takes no
    /// lock but a moment's read of the published view.
    pub fn read(&self) -> Result<ReadTx<'_, D, L>> {
        self.check_poisoned()?;
        let (view, snapshot) = self.capture();
        Ok(ReadTx {
            store: self,
            view,
            snapshot,
        })
    }

    /// The latest visible value of `key`.
    pub fn get(&self, key: &[u8]) -> Result<Option<Bytes>> {
        self.read()?.get(key)
    }

    /// The latest visible `(key, value)` pairs within the bounds, in order,
    /// copied out. [`ReadTx::iter`] copies nothing.
    pub fn range(&self, start: Bound<&[u8]>, end: Bound<&[u8]>) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
        self.read()?.range(start, end)
    }

    /// The published view. Only writers use it: a transaction reads the
    /// view it took when it began.
    fn current(&self) -> Arc<View<D>> {
        read(&self.current).clone()
    }

    /// Publishes `view` in place of the current one. Call it under the commit
    /// lock, which serializes publishers, holding no reference to the
    /// current view: the replaced view is freed at once if no one else
    /// holds it. Returns the replaced views no one
    /// holds any more, to drop once the caller's locks are released:
    /// readers never free a view (see "Readers never wait").
    #[must_use]
    fn publish(&self, view: Arc<View<D>>) -> Vec<Arc<View<D>>> {
        let old = std::mem::replace(&mut *write(&self.current), view);
        let mut retired = lock(&self.retired);
        retired.push(old);
        Self::collect_retired(&mut retired)
    }

    /// The retired views no one holds any more. A retired view is out of
    /// `current`, so no one can take a new reference to it: once the list
    /// holds the only one, no one holds it.
    fn collect_retired(retired: &mut Vec<Arc<View<D>>>) -> Vec<Arc<View<D>>> {
        retired
            .extract_if(.., |view| Arc::strong_count(view) == 1)
            .collect()
    }

    // ---- writes ----

    /// Opens a write transaction on a snapshot of the latest visible
    /// transaction.
    pub fn write(&self) -> Result<WriteTx<'_, D, L>> {
        self.check_poisoned()?;
        let (view, snapshot) = self.begin_write();
        Ok(WriteTx {
            store: self,
            view: Some(view),
            snapshot: Some(snapshot),
            writes: BTreeMap::new(),
            pins: [0; 2],
        })
    }

    /// Commits `changes` made on `snapshot`, unregisters the snapshot, and
    /// unpins the transaction's blobs: `pins[i]` in log segment `i`.
    fn commit(&self, snapshot: u64, changes: Vec<Change>, pins: [usize; 2]) -> Result<u64> {
        // The snapshot stays registered through the conflict check: it keeps
        // the fold from removing versions the check must see. The blobs stay
        // pinned until the record that refers to them is appended.
        struct Release<'a, D: Storage + 'static, L: Storage + 'static>(
            &'a Core<D, L>,
            u64,
            [usize; 2],
        );
        impl<D: Storage + 'static, L: Storage + 'static> Drop for Release<'_, D, L> {
            fn drop(&mut self) {
                self.0.end(self.1);
                self.0.log.unpin(self.2);
            }
        }
        let release = Release(self, snapshot, pins);
        self.check_poisoned()?;
        if !changes.is_empty() {
            self.wait_for_checkpoint()?;
        }

        let (txn, fold_due, garbage) = {
            let mut last_txn = lock(&self.commit);
            if changes.is_empty() {
                return Ok(*last_txn);
            }
            self.check_poisoned()?;
            let current = self.current();
            if changes.iter().any(|(key, _)| {
                current
                    .overlay
                    .newest_txn(key)
                    .is_some_and(|t| t > snapshot)
            }) {
                return Err(Error::Conflict);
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
            // The keys and values move into the overlay.
            let view = current.with_overlay(current.overlay.insert(txn, changes), txn);
            drop(current);
            let fold_due = view.inserted - view.folded >= FOLD_BATCH as u64
                || view.overlay.change_count() >= FOLD_CHANGES;
            let garbage = self.publish(Arc::new(view));
            self.inserted.store(txn, Ordering::Release);
            *last_txn = txn;
            (txn, fold_due, garbage)
        };
        drop(garbage);
        drop(release);

        self.guard(|| {
            match self.options.durability {
                Durability::Full => {
                    self.log.sync_through(txn)?;
                    self.publish_durable();
                }
                Durability::Batched(every) => {
                    self.visible.fetch_max(txn, Ordering::AcqRel);
                    match &self.timer {
                        Some(timer) => timer.schedule(every),
                        None => {
                            let mut last_sync = lock(&self.last_sync);
                            if last_sync.elapsed() >= every {
                                self.log.sync_all()?;
                                *last_sync = Instant::now();
                            }
                        }
                    }
                }
                Durability::NoSync => {
                    self.visible.fetch_max(txn, Ordering::AcqRel);
                }
            }
            if fold_due {
                // A checkpoint writing the tree holds it: fold later.
                self.fold(false)?;
            }
            let log_full = self.log.records_len() >= self.options.checkpoint_bytes;
            if self.background.load(Ordering::Acquire) {
                if log_full {
                    self.request_checkpoint();
                }
            } else if self.log.retiring_cut().is_some() {
                self.checkpoint_step(true)?;
            } else if log_full {
                // Only the cut: the next commit writes the tree, so commits
                // still come between the two, as with the thread.
                self.checkpoint_step(false)?;
            }
            Ok(txn)
        })
    }

    /// Makes every durable transaction visible. Another thread's sync can
    /// cover a record whose versions are not published yet (the committer
    /// still holds the commit lock between append and publish), so stop at
    /// `inserted`. That window is too narrow for the tests to hit.
    fn publish_durable(&self) {
        let durable = self
            .log
            .durable_txn()
            .min(self.inserted.load(Ordering::Acquire));
        self.visible.fetch_max(durable, Ordering::AcqRel);
    }

    /// Moves versions older than every open write snapshot into the tree,
    /// up to the cut of a checkpoint in progress. Unless `wait`, does
    /// nothing while another thread holds the tree. Read snapshots hold
    /// nothing back: they keep the view they took.
    fn fold(&self, wait: bool) -> Result<()> {
        let limit = {
            let snapshots = lock(&self.snapshots);
            let visible = self.visible.load(Ordering::Acquire);
            // Read after `visible`: a transaction past a cut is visible only
            // after the cut set the cap (both happen under the commit lock),
            // so a fold that sees it also sees the cap.
            let cap = self.fold_cap.load(Ordering::Acquire);
            snapshots
                .oldest()
                .map_or(visible, |oldest| oldest.min(visible))
                .min(cap)
        };
        if limit <= self.folded.load(Ordering::Acquire) {
            return Ok(());
        }
        let mut tree = if wait {
            lock(&self.tree)
        } else {
            match self.tree.try_lock() {
                Ok(tree) => tree,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => return Ok(()),
            }
        };
        if limit <= self.folded.load(Ordering::Acquire) {
            return Ok(()); // another fold got here first
        }
        // Freeze the overlay's active layer: commits go on into a new one
        // while this folds the frozen layers. Only folds change those, and
        // the tree lock serializes folds.
        let (frozen, garbage) = {
            let _commit = lock(&self.commit);
            let current = self.current();
            let view = Arc::new(current.with_overlay(current.overlay.freeze(), current.inserted));
            drop(current);
            (view.clone(), self.publish(view))
        };
        drop(garbage);
        // Every transaction up to the limit was published before the
        // freeze, so the frozen layers hold them all.
        debug_assert!(limit <= frozen.inserted);
        // Build the new tree and the trimmed layers while readers keep
        // reading the published view.
        apply(
            &mut tree,
            frozen.overlay.collect_frozen(frozen.folded, limit),
        )?;
        let trimmed = frozen.overlay.trim_frozen(limit);
        let tree = Arc::new(tree.snapshot());
        let garbage = {
            let _commit = lock(&self.commit);
            let current = self.current();
            let view = View {
                tree,
                overlay: current.overlay.with_frozen(trimmed),
                folded: limit,
                inserted: current.inserted,
                era: current.era.clone(),
            };
            drop(current);
            self.publish(Arc::new(view))
        };
        self.folded.store(limit, Ordering::Release);
        // Free the folded versions and the old tree's nodes outside the
        // locks.
        drop(garbage);
        drop(frozen);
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
    /// log. Returns `false`, doing nothing, if an open write snapshot still
    /// needs versions that only the log and memory hold, or a transaction
    /// still open holds a large value in the log; or, having written the
    /// file, if a transaction older than the checkpoint still holds values
    /// in the log. Waits for a checkpoint in progress to finish first.
    pub fn checkpoint(&self) -> Result<bool> {
        self.check_poisoned()?;
        self.guard(|| {
            let target = self.last_txn();
            // The first step may finish a checkpoint from before `target`.
            while self.checkpointed.load(Ordering::Acquire) < target
                || self.log.retiring_cut().is_some()
            {
                if !self.checkpoint_step(true)? {
                    return Ok(false);
                }
            }
            Ok(true)
        })
    }

    /// Takes a checkpoint one step further: finishes the one in progress
    /// if its snapshots allow, or else starts one with a cut, and finishes
    /// it at once if `finish_new`. Returns `true` if a checkpoint finished,
    /// or none was needed. See "Checkpoints".
    fn checkpoint_step(&self, finish_new: bool) -> Result<bool> {
        let _one_at_a_time = lock(&self.checkpointing);
        let cut = match self.log.retiring_cut() {
            Some(cut) => cut,
            None => {
                // No commits while the log is cut.
                let last_txn = lock(&self.commit);
                if *last_txn == self.checkpointed.load(Ordering::Acquire) {
                    return Ok(true);
                }
                // A transaction still open may hold a blob in the segment;
                // then a later checkpoint cuts.
                if !self.log.cut(*last_txn)? {
                    return Ok(false);
                }
                self.fold_cap.store(*last_txn, Ordering::Release);
                if !finish_new {
                    return Ok(false);
                }
                *last_txn
            }
        };
        if self.checkpointed.load(Ordering::Acquire) < cut && !self.write_checkpoint(cut)? {
            return Ok(false);
        }
        // The retiring segment's blobs move once it is reset. Views from
        // before the checkpoint may still read them; later ones read the
        // tree the checkpoint wrote.
        if self.log.retiring_has_blobs() && !self.old_views_closed() {
            return Ok(false);
        }
        self.checkpoint_waiting.store(false, Ordering::Release);
        self.log.finish()?;
        Ok(true)
    }

    /// Folds every transaction up to `cut` and writes the tree to the
    /// database file. Returns `false` while an open write snapshot holds
    /// the fold back.
    fn write_checkpoint(&self, cut: u64) -> Result<bool> {
        // The fold below takes only visible commits. The log needs no sync
        // for the checkpoint's sake: recovery skips the records the
        // checkpoint holds, and the reset's new salt fails the older ones.
        match self.options.durability {
            // Commits become visible once durable. A commit whose sync is
            // still running has to finish it first; usually none is, and
            // this syncs nothing.
            Durability::Full => {
                self.log.sync_through(cut)?;
                self.publish_durable();
            }
            // Commits are visible before they are durable, and the
            // checkpoint makes them durable. The cut was inserted before it
            // was taken.
            Durability::Batched(_) | Durability::NoSync => {
                self.visible.fetch_max(cut, Ordering::AcqRel);
            }
        }
        // Set before the fold looks at the snapshots, so a snapshot that
        // closes after it wakes the checkpoint thread.
        self.checkpoint_waiting.store(true, Ordering::Release);
        self.fold(true)?;
        if self.folded.load(Ordering::Acquire) < cut {
            return Ok(false);
        }
        self.checkpoint_waiting.store(false, Ordering::Release);
        // A fold past the cut would put transactions in the checkpoint that
        // recovery then replays again, over newer ones.
        debug_assert_eq!(self.folded.load(Ordering::Acquire), cut);
        let garbage = {
            // Folds stop at the cut, so the tree holds exactly the
            // transactions up to it. Commits go on meanwhile; their folds
            // skip the tree while this holds it.
            let mut tree = lock(&self.tree);
            self.set_writing(true);
            let written = tree.commit_checkpoint(cut);
            self.set_writing(false);
            written?;
            // The same data, now read from pages: the nodes it held in
            // memory can go once no view holds them. The views from now on
            // are a new era.
            let tree = Arc::new(tree.snapshot());
            let _commit = lock(&self.commit);
            let current = self.current();
            let era = Arc::new(Era::default());
            let _ = current.era.next.set(era.clone());
            *lock(&self.old_era) = Arc::downgrade(&current.era);
            let view = View {
                tree,
                overlay: current.overlay.clone(),
                folded: current.folded,
                inserted: current.inserted,
                era,
            };
            drop(current);
            self.publish(Arc::new(view))
        };
        drop(garbage);
        self.checkpointed.store(cut, Ordering::Release);
        // Folds may pass the cut: the database file holds it.
        self.fold_cap.store(u64::MAX, Ordering::Release);
        Ok(true)
    }

    /// True once no view from before the last checkpoint is open. Closing
    /// one signals nothing, so that reads stay free of it: while one is
    /// open, the checkpoint thread looks again every [`RESET_POLL`], and
    /// without the thread, every commit does.
    fn old_views_closed(&self) -> bool {
        let garbage = Self::collect_retired(&mut lock(&self.retired));
        drop(garbage);
        lock(&self.old_era).strong_count() == 0
    }

    /// True while a checkpoint has written the file and waits to reset the
    /// log.
    fn reset_pending(&self) -> bool {
        self.log
            .retiring_cut()
            .is_some_and(|cut| self.checkpointed.load(Ordering::Acquire) >= cut)
    }

    /// Marks the checkpoint's write of the tree as running or done, and
    /// wakes the commits held back by it.
    fn set_writing(&self, writing: bool) {
        lock(&self.ckpt).writing = writing;
        if !writing {
            self.ckpt_changed.notify_all();
        }
    }

    /// Asks the checkpoint thread for a checkpoint step.
    fn request_checkpoint(&self) {
        if self.background.load(Ordering::Acquire) {
            lock(&self.ckpt).requested = true;
            self.ckpt_changed.notify_all();
        }
    }

    /// Backpressure: while a checkpoint writes the tree and the log has
    /// grown to twice [`Options::checkpoint_bytes`] since its cut, a commit
    /// waits for it. Without the limit, a checkpoint that falls behind
    /// would leave the log, and the overlay in memory, to grow without
    /// bound.
    fn wait_for_checkpoint(&self) -> Result<()> {
        let limit = self.options.checkpoint_bytes.saturating_mul(2);
        if !self.background.load(Ordering::Acquire) || self.log.records_len() < limit {
            return Ok(());
        }
        let mut state = lock(&self.ckpt);
        while state.writing && self.log.records_len() >= limit {
            state = self
                .ckpt_changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        drop(state);
        self.check_poisoned()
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
        let checkpoint = self.checkpointed.load(Ordering::Acquire);
        self.log.durable_txn().max(checkpoint)
    }

    /// Write transactions currently open. They hold back folds; read
    /// snapshots do not.
    pub fn open_snapshots(&self) -> usize {
        lock(&self.snapshots).count()
    }

    /// Transactions whose versions are still in memory, not yet in the tree.
    pub fn unfolded_txns(&self) -> usize {
        let view = self.current();
        (view.inserted - view.folded) as usize
    }

    /// The tree, as of the fold point. For inspection and tests. Drop the
    /// guard before committing or checkpointing: both need the tree, and
    /// would wait for it forever. Readers do not need it.
    pub fn tree(&self) -> MutexGuard<'_, BeTree<D>> {
        lock(&self.tree)
    }

    /// The log's two segments. For inspection and tests.
    pub fn log(&self) -> &Segments<L> {
        &self.log
    }
}

fn apply<D: Storage>(tree: &mut BeTree<D>, changes: Vec<Change>) -> Result<()> {
    tree.write_batch(changes)
}

/// Syncs the log in the background for [`Durability::Batched`]. A commit
/// marks a sync due one interval later, unless one is due already, and the
/// thread performs it then. Dropping the timer performs a due sync at once.
struct SyncTimer {
    shared: Arc<TimerShared>,
    thread: Option<std::thread::JoinHandle<()>>,
}

struct TimerShared {
    state: Mutex<TimerState>,
    wake: Condvar,
}

#[derive(Default)]
struct TimerState {
    /// When the oldest unsynced commit must be synced by.
    due: Option<Instant>,
    stop: bool,
}

impl SyncTimer {
    /// Starts the thread, or returns `None` where threads are unavailable.
    fn start<L: Storage + 'static>(log: Arc<Segments<L>>) -> Option<Self> {
        let shared = Arc::new(TimerShared {
            state: Mutex::default(),
            wake: Condvar::new(),
        });
        let thread = std::thread::Builder::new()
            .name("ringdb-log-sync".into())
            .spawn({
                let shared = shared.clone();
                move || shared.run(&log)
            })
            .ok()?;
        Some(SyncTimer {
            shared,
            thread: Some(thread),
        })
    }

    /// Asks for a sync within `every`, unless one is due sooner.
    fn schedule(&self, every: Duration) {
        let mut state = lock(&self.shared.state);
        if state.due.is_none() {
            state.due = Some(Instant::now() + every);
            self.shared.wake.notify_one();
        }
    }
}

impl TimerShared {
    fn run<L: Storage + 'static>(&self, log: &Segments<L>) {
        loop {
            let mut state = lock(&self.state);
            let stopping = loop {
                if state.stop {
                    break true;
                }
                match state.due {
                    None => {
                        state = self
                            .wake
                            .wait(state)
                            .unwrap_or_else(PoisonError::into_inner);
                    }
                    Some(due) => {
                        let now = Instant::now();
                        if now >= due {
                            break false;
                        }
                        state = self
                            .wake
                            .wait_timeout(state, due - now)
                            .unwrap_or_else(PoisonError::into_inner)
                            .0;
                    }
                }
            };
            // Commits from now on schedule the next sync. This one covers
            // every commit appended before it starts.
            let due = state.due.take().is_some();
            drop(state);
            // A failed sync poisons the log, and with it the store: stop.
            if due && log.sync_all().is_err() || stopping {
                return;
            }
        }
    }
}

impl Drop for SyncTimer {
    fn drop(&mut self) {
        lock(&self.shared.state).stop = true;
        self.shared.wake.notify_one();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Transactions a commit leaves in the overlay before it folds them into
/// the tree (see "Readers never wait").
pub const FOLD_BATCH: usize = 4096;

/// Changes a commit leaves in the overlay, over all its transactions, before
/// it folds them into the tree, however few transactions they came from.
pub const FOLD_CHANGES: usize = 1 << 16;

/// How often the checkpoint thread looks whether the views a log reset
/// waits for have closed.
const RESET_POLL: Duration = Duration::from_millis(10);

/// Changes recovery applies to the tree at once. Batches are much cheaper
/// than single changes (see [`BeTree::write_batch`]).
const REPLAY_BATCH: usize = 4096;

static NO_WRITES: BTreeMap<Key, Option<Data>> = BTreeMap::new();

/// A streaming range read at a snapshot, from [`ReadTx::iter`] or
/// [`WriteTx::iter`]. It reads the view its transaction took, a tree leaf
/// at a time, and takes no lock: commits, folds and checkpoints proceed
/// while it is open. It sees exactly its snapshot (plus, for a write
/// transaction, that transaction's changes as they were when the iterator
/// was made).
pub struct Iter<'a, D: Storage + 'static, L: Storage + 'static> {
    view: &'a View<D>,
    /// The tree's entries, a chunk at a time.
    tree: Chunk<D>,
    /// The bound the next tree chunk moves from: the start going forward,
    /// the end in reverse. `None` once the tree's part is exhausted.
    next: Option<Bound<Key>>,
    /// The other bound, which stays put.
    fixed: Bound<Key>,
    rev: bool,
    /// The overlay's versions, which override the tree.
    overlay: OverlayCursor,
    /// The write transaction's own changes within the range, in the
    /// iterator's order. They override both.
    own: std::iter::Peekable<OwnWrites<'a>>,
    _store: PhantomData<&'a Core<D, L>>,
}

type OwnWrites<'a> = Box<dyn Iterator<Item = (&'a Key, &'a Option<Data>)> + 'a>;

impl<'a, D: Storage + 'static, L: Storage + 'static> Iter<'a, D, L> {
    fn new(
        view: &'a View<D>,
        start: Bound<&[u8]>,
        end: Bound<&[u8]>,
        snapshot: u64,
        writes: &'a BTreeMap<Key, Option<Data>>,
        rev: bool,
    ) -> Self {
        let empty = crate::storage::is_empty_range(start, end);
        // `BTreeMap::range` panics on empty bounds.
        let own = if empty || writes.is_empty() {
            NO_WRITES.range::<[u8], _>(..)
        } else {
            writes.range::<[u8], _>((start, end))
        };
        let own: OwnWrites<'a> = if rev {
            Box::new(own.rev())
        } else {
            Box::new(own)
        };
        let (moving, fixed) = if rev { (end, start) } else { (start, end) };
        Iter {
            view,
            tree: Chunk::empty(),
            next: (!empty).then(|| moving.map(<[u8]>::to_vec)),
            fixed: fixed.map(<[u8]>::to_vec),
            rev,
            overlay: if view.overlay.is_empty() {
                OverlayCursor::empty()
            } else {
                view.overlay.cursor(start, end, snapshot, rev)
            },
            own: own.peekable(),
            _store: PhantomData,
        }
    }

    /// Reads the tree's next chunk, if the current one is used up and the
    /// range goes on.
    fn refill(&mut self) -> Result<()> {
        while self.tree.is_empty() {
            let Some(from) = self.next.take() else {
                return Ok(());
            };
            let (moving, fixed) = (as_slice(&from), as_slice(&self.fixed));
            let mut chunk = if self.rev {
                self.view.tree.range_chunk_rev(fixed, moving)?
            } else {
                self.view.tree.range_chunk(moving, fixed)?
            };
            let rest = chunk.rest.take().map(|k| {
                if self.rev {
                    Bound::Excluded(k)
                } else {
                    Bound::Included(k)
                }
            });
            crate::storage::betree::no_stall(&rest, &from)?;
            self.tree = chunk;
            self.next = rest;
        }
        Ok(())
    }

    fn fail(&mut self, e: Error) -> Option<Result<Entry>> {
        self.tree = Chunk::empty();
        self.next = None;
        self.overlay = OverlayCursor::empty();
        self.own = (Box::new(std::iter::empty()) as OwnWrites<'_>).peekable();
        Some(Err(e))
    }
}

impl<D: Storage + 'static, L: Storage + 'static> Iterator for Iter<'_, D, L> {
    type Item = Result<Entry>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Err(e) = self.refill() {
                return self.fail(e);
            }
            // The next key of the three sources, which are all in the
            // iterator's order. The tree's chunk is empty here only once its
            // part of the range is exhausted.
            let (in_tree, in_overlay, in_own) = {
                let tree = self.tree.peek_key();
                let overlay = self.overlay.peek_key();
                let own = self.own.peek().map(|(k, _)| k.as_slice());
                let rev = self.rev;
                let next = [tree, overlay, own]
                    .into_iter()
                    .flatten()
                    .reduce(|a, b| if (b < a) != rev && a != b { b } else { a })?;
                (tree == Some(next), overlay == Some(next), own == Some(next))
            };
            if in_tree && (in_overlay || in_own) {
                self.tree.skip_entry();
            }
            // The transaction's own change wins, then the overlay's.
            if in_own {
                if in_overlay {
                    self.overlay.next_version();
                }
                if let Some((k, Some(v))) = self.own.next() {
                    return Some(v.to_vec().map(|v| Entry::new(k.clone().into(), v.into())));
                } // an own delete hides the key
            } else if in_overlay {
                let version = self.overlay.next_version().expect("peeked");
                match version.entry() {
                    Ok(Some(entry)) => return Some(Ok(entry)),
                    Ok(None) => {} // a delete hides the key
                    Err(e) => return self.fail(e),
                }
            } else {
                return match self.tree.next_entry().expect("peeked") {
                    Ok(entry) => Some(Ok(entry)),
                    Err((_, e)) => self.fail(e),
                };
            }
        }
    }
}

/// A read snapshot. It sees the same data however long it stays open, and
/// holds back nothing but the memory of what it sees: commits, folds and
/// checkpoints go on. Only a checkpoint's reset of the log waits for it,
/// if the log holds large values it may read (see "Large values").
pub struct ReadTx<'a, D: Storage + 'static, L: Storage + 'static> {
    store: &'a Core<D, L>,
    view: Arc<View<D>>,
    snapshot: u64,
}

impl<D: Storage + 'static, L: Storage + 'static> ReadTx<'_, D, L> {
    fn view(&self) -> &View<D> {
        &self.view
    }

    /// The transaction this snapshot sees up to.
    pub fn snapshot(&self) -> u64 {
        self.snapshot
    }

    /// The value of `key` in this snapshot: see [`Bytes`].
    pub fn get(&self, key: &[u8]) -> Result<Option<Bytes>> {
        self.store.check_poisoned()?;
        self.view().get(key, self.snapshot)
    }

    /// A reader that streams the value of `key`, a piece at a time, so a
    /// large value is never held in memory whole. It reads this snapshot's
    /// value however long it stays open, and holds back the reuse of the
    /// value's pages while it does.
    pub fn get_reader(&self, key: &[u8]) -> Result<Option<ValueReader<'_, D, L>>> {
        self.store.check_poisoned()?;
        Ok(self
            .view()
            .locate(key, self.snapshot)?
            .map(ValueReader::new))
    }

    /// The `(key, value)` pairs within the bounds, in key order, copied
    /// out. [`Self::iter`] copies nothing.
    pub fn range(&self, start: Bound<&[u8]>, end: Bound<&[u8]>) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
        self.iter(start, end)
            .map(|e| e.map(Entry::into_pair))
            .collect()
    }

    /// Streams the `(key, value)` pairs within the bounds, in key order.
    pub fn iter(&self, start: Bound<&[u8]>, end: Bound<&[u8]>) -> Iter<'_, D, L> {
        Iter::new(self.view(), start, end, self.snapshot, &NO_WRITES, false)
    }

    /// Streams the `(key, value)` pairs within the bounds, last key first.
    pub fn iter_rev(&self, start: Bound<&[u8]>, end: Bound<&[u8]>) -> Iter<'_, D, L> {
        Iter::new(self.view(), start, end, self.snapshot, &NO_WRITES, true)
    }
}

/// A write transaction on a snapshot. Reads through it see its own changes.
/// Dropping it discards them.
pub struct WriteTx<'a, D: Storage + 'static, L: Storage + 'static> {
    store: &'a Core<D, L>,
    /// The view it reads, until it commits.
    view: Option<Arc<View<D>>>,
    /// `None` once `commit` has taken over unregistering it.
    snapshot: Option<u64>,
    writes: BTreeMap<Key, Option<Data>>,
    /// Blobs this transaction wrote to each log segment, which stay pinned
    /// until it commits or is dropped.
    pins: [usize; 2],
}

impl<D: Storage + 'static, L: Storage + 'static> WriteTx<'_, D, L> {
    fn snapshot(&self) -> u64 {
        self.snapshot.expect("open until commit")
    }

    fn view(&self) -> &View<D> {
        self.view.as_deref().expect("open until commit")
    }

    /// Stores `value` under `key` when the transaction commits.
    ///
    /// A value over [`Options::blob_threshold`] is written to the log now,
    /// straight from `value`, and the transaction keeps only a reference to
    /// it: see "Large values".
    pub fn put(&mut self, key: &[u8], value: &[u8]) -> Result<()> {
        self.check_limits(key, value.len() as u64)?;
        let data = if value.len() > self.store.options.blob_threshold {
            let (blob, segment) = self.store.log.write_blob(value)?;
            self.pins[segment] += 1;
            Data::Blob(blob)
        } else {
            Data::Inline(value.to_vec())
        };
        self.insert_put(key, data);
        Ok(())
    }

    /// Like [`WriteTx::put`], with the value's `len` bytes read from
    /// `reader`. A large value is streamed into the log a chunk at a time,
    /// so it is never held in memory whole. Fails if the reader ends early,
    /// leaving the transaction as it was.
    pub fn put_from(&mut self, key: &[u8], len: u64, mut reader: impl std::io::Read) -> Result<()> {
        self.check_limits(key, len)?;
        let data = if len as usize > self.store.options.blob_threshold {
            let (blob, segment) = self.store.log.write_blob_from(len, reader)?;
            self.pins[segment] += 1;
            Data::Blob(blob)
        } else {
            let mut value = vec![0u8; len as usize];
            reader.read_exact(&mut value)?;
            Data::Inline(value)
        };
        self.insert_put(key, data);
        Ok(())
    }

    fn insert_put(&mut self, key: &[u8], data: Data) {
        self.writes.insert(key.to_vec(), Some(data));
    }

    /// Checks the tree's limits now, so a logged transaction can always be
    /// applied, during folds and during replay.
    fn check_limits(&self, key: &[u8], len: u64) -> Result<()> {
        if key.len() > self.store.max_key_len {
            return Err(Error::InvalidArgument("key too long"));
        }
        if len > self.store.max_value_len as u64 {
            return Err(Error::InvalidArgument("value too large"));
        }
        Ok(())
    }

    /// Removes `key` when the transaction commits.
    pub fn delete(&mut self, key: &[u8]) {
        self.writes.insert(key.to_vec(), None);
    }

    /// The value of `key` as this transaction sees it: see [`Bytes`].
    pub fn get(&self, key: &[u8]) -> Result<Option<Bytes>> {
        match self.writes.get(key) {
            Some(change) => change
                .as_ref()
                .map(|v| v.to_vec().map(Bytes::from))
                .transpose(),
            None => {
                self.store.check_poisoned()?;
                self.view().get(key, self.snapshot())
            }
        }
    }

    /// A reader that streams the value of `key` as this transaction sees
    /// it: see [`ReadTx::get_reader`].
    pub fn get_reader(&self, key: &[u8]) -> Result<Option<ValueReader<'_, D, L>>> {
        match self.writes.get(key) {
            // The transaction's own blobs are pinned, so they never move.
            Some(change) => Ok(change
                .clone()
                .map(|data| ValueReader::new(Source::Data(data)))),
            None => {
                self.store.check_poisoned()?;
                Ok(self
                    .view()
                    .locate(key, self.snapshot())?
                    .map(ValueReader::new))
            }
        }
    }

    /// The `(key, value)` pairs within the bounds, in key order, copied
    /// out. [`Self::iter`] copies nothing.
    pub fn range(&self, start: Bound<&[u8]>, end: Bound<&[u8]>) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
        self.iter(start, end)
            .map(|e| e.map(Entry::into_pair))
            .collect()
    }

    /// Streams the `(key, value)` pairs within the bounds as this
    /// transaction sees them, in key order. The iterator borrows the
    /// transaction, so it cannot change while the iterator is open.
    pub fn iter(&self, start: Bound<&[u8]>, end: Bound<&[u8]>) -> Iter<'_, D, L> {
        Iter::new(
            self.view(),
            start,
            end,
            self.snapshot(),
            &self.writes,
            false,
        )
    }

    /// Streams the same pairs as [`WriteTx::iter`], last key first.
    pub fn iter_rev(&self, start: Bound<&[u8]>, end: Bound<&[u8]>) -> Iter<'_, D, L> {
        Iter::new(self.view(), start, end, self.snapshot(), &self.writes, true)
    }

    /// Commits atomically and returns the transaction's number. Fails with
    /// [`Error::Conflict`] if a transaction that committed after this one's
    /// snapshot wrote one of the same keys; retry it on a new snapshot. An
    /// empty transaction commits nothing and returns the last number.
    pub fn commit(mut self) -> Result<u64> {
        let snapshot = self.snapshot.take().expect("open until commit");
        // The commit reads the published view, not this one: let it go, so
        // it is freed once replaced and holds back no log reset.
        self.view = None;
        let changes = std::mem::take(&mut self.writes).into_iter().collect();
        let pins = std::mem::take(&mut self.pins);
        self.store.commit(snapshot, changes, pins)
    }
}

impl<D: Storage + 'static, L: Storage + 'static> Drop for WriteTx<'_, D, L> {
    fn drop(&mut self) {
        if let Some(snapshot) = self.snapshot.take() {
            self.store.end(snapshot);
        }
        // Its blobs stay in the log, unreferenced, until the next reset.
        self.store.log.unpin(std::mem::take(&mut self.pins));
    }
}

/// Where a [`ValueReader`] reads from.
enum Source<D: Storage> {
    /// A version in the overlay, or a write transaction's own change.
    Data(Data),
    /// A value in the tree.
    Tree(ValueCursor<D>),
}

impl<D: Storage> Source<D> {
    fn len(&self) -> u64 {
        match self {
            Source::Data(d) => d.len(),
            Source::Tree(c) => c.len(),
        }
    }
}

/// Streams one value, from [`ReadTx::get_reader`] or
/// [`WriteTx::get_reader`]. Implements [`std::io::Read`].
///
/// It reads the value a piece at a time from wherever it is: memory, a blob
/// in the log, or overflow pages. It borrows its transaction, whose view
/// keeps the value where it is (see "Large values"). The whole value is
/// checked against its checksum once it has been read to the end.
pub struct ValueReader<'a, D: Storage + 'static, L: Storage + 'static> {
    source: Source<D>,
    len: u64,
    pos: u64,
    crc: crc32fast::Hasher,
    expected_crc: Option<u32>,
    _transaction: PhantomData<&'a Core<D, L>>,
}

impl<D: Storage + 'static, L: Storage + 'static> ValueReader<'_, D, L> {
    fn new(source: Source<D>) -> Self {
        let expected_crc = match &source {
            Source::Data(Data::Blob(b)) => b.checksum(),
            _ => None,
        };
        ValueReader {
            len: source.len(),
            source,
            pos: 0,
            crc: crc32fast::Hasher::new(),
            expected_crc,
            _transaction: PhantomData,
        }
    }

    /// The value's length in bytes.
    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Bytes not read yet.
    pub fn remaining(&self) -> u64 {
        self.len - self.pos
    }

    /// Fills the start of `buf` and returns how many bytes it read: 0 only
    /// at the end of the value, or for an empty `buf`.
    pub fn read_some(&mut self, buf: &mut [u8]) -> Result<usize> {
        if self.pos >= self.len || buf.is_empty() {
            return Ok(0);
        }
        let n = match &mut self.source {
            Source::Data(Data::Inline(v)) => {
                let at = self.pos as usize;
                let n = buf.len().min(v.len() - at);
                buf[..n].copy_from_slice(&v[at..at + n]);
                n
            }
            Source::Data(Data::Blob(b)) => {
                let n = (buf.len() as u64)
                    .min(self.len - self.pos)
                    .min(READ_CHUNK as u64);
                b.read_at(self.pos, &mut buf[..n as usize])?;
                n as usize
            }
            Source::Tree(c) => c.read_at(self.pos, buf)?,
        };
        if n == 0 {
            return Err(Error::Corrupt("a value ended before its length".into()));
        }
        self.crc.update(&buf[..n]);
        self.pos += n as u64;
        if self.pos == self.len
            && let Some(want) = self.expected_crc
            && self.crc.clone().finalize() != want
        {
            return Err(Error::Corrupt("checksum mismatch in a large value".into()));
        }
        Ok(n)
    }
}

impl<D: Storage + 'static, L: Storage + 'static> std::io::Read for ValueReader<'_, D, L> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.read_some(buf).map_err(|e| match e {
            Error::Io(e) => e,
            e => std::io::Error::other(e),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::faulty::{CrashMode, FaultyStorage};
    use crate::storage::format::MIN_PAGE_SIZE;
    use crate::storage::vfs::MemStorage;

    /// Checkpoints run on the committing thread, so tests see each step
    /// where it happens. The tests of the checkpoint thread turn it on.
    fn options() -> Options {
        Options {
            page_size: MIN_PAGE_SIZE,
            background_checkpoints: false,
            ..Options::default()
        }
    }

    fn mem_logs() -> [MemStorage; 2] {
        [MemStorage::new(), MemStorage::new()]
    }

    fn new_store() -> Store<MemStorage, MemStorage> {
        Store::open(MemStorage::new(), mem_logs(), options()).unwrap()
    }

    /// Copies of the log's segments, as a crash would leave them with
    /// every write kept.
    fn log_images<D: Storage>(s: &Store<D, MemStorage>) -> [MemStorage; 2] {
        [0, 1].map(|i| MemStorage::from_vec(s.log.log(i).storage().to_vec()))
    }

    fn reopen(
        s: &Store<MemStorage, MemStorage>,
        options: Options,
    ) -> Store<MemStorage, MemStorage> {
        let db = MemStorage::from_vec(s.tree().pager().storage().to_vec());
        Store::open(db, log_images(s), options).unwrap()
    }

    fn put<D: Storage, L: Storage + 'static>(s: &Store<D, L>, k: &[u8], v: &[u8]) -> u64 {
        let mut tx = s.write().unwrap();
        tx.put(k, v).unwrap();
        tx.commit().unwrap()
    }

    #[test]
    fn recovery_replays_logs_longer_than_a_batch() {
        let s = new_store();
        let mut model = BTreeMap::new();
        // Enough changes for several replay batches. Later transactions
        // overwrite and delete keys of earlier ones, across batch boundaries.
        for txn in 0..300u32 {
            let mut tx = s.write().unwrap();
            for j in 0..40u32 {
                let key = format!("k{}", (txn * 7 + j * 13) % 2000).into_bytes();
                if (txn + j) % 5 == 0 {
                    tx.delete(&key);
                    model.remove(&key);
                } else {
                    let value = format!("{txn}/{j}").into_bytes();
                    tx.put(&key, &value).unwrap();
                    model.insert(key, value);
                }
            }
            tx.commit().unwrap();
        }
        const { assert!(300 * 40 > 2 * REPLAY_BATCH) };
        assert_eq!(s.tree().pager().header().checkpoint_txn, 0);

        let s = reopen(&s, options());
        let all: BTreeMap<_, _> = s
            .range(Bound::Unbounded, Bound::Unbounded)
            .unwrap()
            .into_iter()
            .collect();
        assert_eq!(all, model);
        assert_eq!(s.tree().pager().header().checkpoint_txn, 300);
    }

    #[test]
    fn large_transactions_fold_by_size() {
        let options = Options {
            checkpoint_bytes: u64::MAX,
            ..options()
        };
        let s = Store::open(MemStorage::new(), mem_logs(), options).unwrap();
        let n = FOLD_CHANGES / 4;
        let key = |i: usize| format!("k{i:06}").into_bytes();
        let write = |round: u8| {
            let mut tx = s.write().unwrap();
            for i in 0..n {
                tx.put(&key(i), &[round]).unwrap();
            }
            tx.commit().unwrap()
        };
        write(1);
        let old = s.read().unwrap();
        let writer = s.write().unwrap();
        for round in 2..=4 {
            write(round);
        }
        // Four transactions reach the size, far below `FOLD_BATCH`. The open
        // write transaction holds the fold back to transaction 1.
        assert_eq!(s.unfolded_txns(), 3);
        assert_eq!(old.get(&key(7)).unwrap().map(Vec::from), Some(vec![1]));
        assert_eq!(s.get(&key(7)).unwrap().map(Vec::from), Some(vec![4]));
        drop(writer);
        write(5);
        assert_eq!(s.unfolded_txns(), 0, "folded once the writer closed");
        // The read snapshot held nothing back, and still sees its view.
        assert_eq!(old.get(&key(7)).unwrap().map(Vec::from), Some(vec![1]));
        assert_eq!(
            old.range(Bound::Unbounded, Bound::Unbounded).unwrap().len(),
            n
        );
        drop(old);
        assert_eq!(s.get(&key(n - 1)).unwrap().map(Vec::from), Some(vec![5]));
        assert_eq!(
            s.range(Bound::Unbounded, Bound::Unbounded).unwrap().len(),
            n
        );
    }

    #[test]
    fn commits_survive_reopen_without_a_checkpoint() {
        let s = new_store();
        let mut tx = s.write().unwrap();
        tx.put(b"a", b"1").unwrap();
        tx.put(b"b", b"2").unwrap();
        assert_eq!(
            tx.get(b"a").unwrap().map(Vec::from),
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
        assert_eq!(s.get(b"a").unwrap().map(Vec::from), None);
        assert_eq!(s.get(b"b").unwrap().map(Vec::from), Some(b"2".to_vec()));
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
        assert_eq!(s.get(b"a").unwrap().map(Vec::from), None);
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

        assert_eq!(
            before.get(b"k").unwrap().map(Vec::from),
            Some(b"v1".to_vec())
        );
        assert_eq!(before.get(b"new").unwrap().map(Vec::from), None);
        assert_eq!(
            before
                .range(Bound::Unbounded, Bound::Unbounded)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            after.get(b"k").unwrap().map(Vec::from),
            Some(b"v2".to_vec())
        );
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
        // Once nothing pins old versions, commits fold them in batches.
        let mut commits = 0;
        while s.unfolded_txns() > 0 {
            assert!(
                s.unfolded_txns() < FOLD_BATCH,
                "a full batch was not folded"
            );
            put(&s, b"other", b"y");
            commits += 1;
        }
        assert_eq!(commits, FOLD_BATCH - 3, "folded before the batch was full");
        assert_eq!(s.get(b"k").unwrap().map(Vec::from), Some(b"v2".to_vec()));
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
        assert_eq!(s.get(b"x").unwrap().map(Vec::from), Some(b"a".to_vec()));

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
        assert_eq!(b.get(b"users/1").unwrap().map(Vec::from), None);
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
    fn an_open_write_snapshot_postpones_checkpoints() {
        let s = new_store();
        put(&s, b"k", b"1");
        let writer = s.write().unwrap();
        let reader = s.read().unwrap();
        put(&s, b"k", b"2");
        assert!(
            !s.checkpoint().unwrap(),
            "the writer's conflict check still needs version 2"
        );
        assert!(s.log.total_len() > 0);
        for snapshot in [writer.get(b"k"), reader.get(b"k")] {
            assert_eq!(snapshot.unwrap().map(Vec::from), Some(b"1".to_vec()));
        }
        drop(writer);
        // The reader holds nothing back.
        assert!(s.checkpoint().unwrap());
        assert_eq!(
            reader.get(b"k").unwrap().map(Vec::from),
            Some(b"1".to_vec())
        );
        drop(reader);
        put(&s, b"k", b"3");
        assert!(s.checkpoint().unwrap());
        assert_eq!(s.log.total_len(), 0);
        assert_eq!(s.tree().pager().header().checkpoint_txn, 3);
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
        let s = Store::open(MemStorage::new(), mem_logs(), opts.clone()).unwrap();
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
        let db = Arc::new(MemStorage::new());
        let logs = [Arc::new(MemStorage::new()), Arc::new(MemStorage::new())];
        let records = || {
            logs.iter()
                .map(|log| log.size().unwrap() - crate::storage::log::RECORDS_START)
                .sum::<u64>()
        };

        let s = Store::open(db.clone(), logs.clone(), options()).unwrap();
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

        let s = Store::open(db, logs.clone(), options()).unwrap();
        assert_eq!(s.get(b"k").unwrap().map(Vec::from), Some(b"w".to_vec()));
        assert_eq!(s.tree().pager().header().checkpoint_txn, 2);
    }

    #[test]
    fn rejects_oversized_writes_without_poisoning() {
        let s = new_store();
        let mut tx = s.write().unwrap();
        assert!(tx.put(&vec![b'k'; 1000], b"").is_err());
        tx.put(b"ok", b"v").unwrap();
        tx.commit().unwrap();
        assert_eq!(s.get(b"ok").unwrap().map(Vec::from), Some(b"v".to_vec()));
    }

    #[test]
    fn large_values_survive_the_log_replay_and_checkpoints() {
        let big =
            |seed: u8| -> Vec<u8> { (0..200_000u32).map(|i| (i % 251) as u8 ^ seed).collect() };
        let s = new_store();
        put(&s, b"a", &big(1));
        put(&s, b"b", &big(2));
        put(&s, b"a", &big(3)); // supersedes the first
        assert_eq!(s.get(b"a").unwrap().map(Vec::from), Some(big(3)));

        let s = reopen(&s, options()); // replays all three into the tree
        assert_eq!(s.get(b"a").unwrap().map(Vec::from), Some(big(3)));
        assert_eq!(s.get(b"b").unwrap().map(Vec::from), Some(big(2)));
        let mut tx = s.write().unwrap();
        tx.delete(b"b");
        tx.commit().unwrap();
        assert!(s.checkpoint().unwrap());
        {
            let tree = s.tree();
            let stats = tree.check().unwrap();
            assert_eq!(stats.overflow_values, 1, "{stats:?}");
            let p = tree.pager();
            assert_eq!(
                p.page_count() as usize,
                1 + stats.pages + p.free_page_count() + p.meta_page_count(),
                "pages leaked"
            );
        }
        let s = reopen(&s, options());
        assert_eq!(s.get(b"a").unwrap().map(Vec::from), Some(big(3)));
        assert_eq!(s.get(b"b").unwrap().map(Vec::from), None);
    }

    fn k(i: u32) -> Vec<u8> {
        format!("key/{i:05}").into_bytes()
    }

    fn blob_options() -> Options {
        Options {
            blob_threshold: 100,
            ..options()
        }
    }

    fn pattern(n: usize, seed: u8) -> Vec<u8> {
        (0..n).map(|i| (i as u8).wrapping_mul(7) ^ seed).collect()
    }

    fn read_all<R: std::io::Read>(mut r: R) -> Vec<u8> {
        let mut out = Vec::new();
        r.read_to_end(&mut out).unwrap();
        out
    }

    #[test]
    fn large_values_go_to_the_log_once_and_stream_back() {
        let s = Store::open(MemStorage::new(), mem_logs(), blob_options()).unwrap();
        let big = pattern(300_000, 1);
        let mut tx = s.write().unwrap();
        let before = s.log.records_len();
        tx.put(b"a", &big).unwrap();
        assert!(
            s.log.records_len() >= before + big.len() as u64,
            "put writes the value to the log"
        );
        tx.put_from(b"b", 5000, std::io::Cursor::new(pattern(5000, 2)))
            .unwrap();
        tx.put_from(b"small", 3, &b"abc"[..]).unwrap();
        assert!(
            tx.put_from(b"c", 5000, &[0u8; 10][..]).is_err(),
            "reader ended early"
        );
        assert_eq!(tx.get(b"a").unwrap().map(Vec::from), Some(big.clone()));
        assert_eq!(
            read_all(tx.get_reader(b"b").unwrap().unwrap()),
            pattern(5000, 2)
        );
        let logged = s.log.records_len();
        tx.commit().unwrap();
        assert!(
            s.log.records_len() - logged < 200,
            "the commit record refers to the values"
        );

        let r = s.read().unwrap();
        let mut reader = r.get_reader(b"a").unwrap().unwrap();
        assert_eq!(reader.len(), big.len() as u64);
        assert_eq!(read_all(&mut reader), big);
        assert_eq!(
            r.get(b"small").unwrap().map(Vec::from),
            Some(b"abc".to_vec())
        );
        assert!(r.get_reader(b"missing").unwrap().is_none());
        drop(r);

        // Replayed from the log after a crash, then from pages.
        let s = reopen(&s, blob_options());
        assert_eq!(s.get(b"a").unwrap().map(Vec::from), Some(big.clone()));
        let r = s.read().unwrap();
        assert_eq!(read_all(r.get_reader(b"a").unwrap().unwrap()), big);
        assert_eq!(
            read_all(r.get_reader(b"b").unwrap().unwrap()),
            pattern(5000, 2)
        );
        drop(r);
        s.tree().check().unwrap();
    }

    #[test]
    fn views_from_before_a_checkpoint_postpone_the_reset_that_moves_their_values() {
        let s = Store::open(MemStorage::new(), mem_logs(), blob_options()).unwrap();
        let big = pattern(200_000, 3);
        put(&s, b"k", &big);
        let r = s.read().unwrap();
        let mut reader = r.get_reader(b"k").unwrap().unwrap();
        let mut head = vec![0u8; 70_000];
        std::io::Read::read_exact(&mut reader, &mut head).unwrap();
        // The checkpoint writes the value to pages, but leaves the log as it
        // is while the reader may still read it there.
        let last = s.last_txn();
        assert!(!s.checkpoint().unwrap());
        assert_eq!(s.checkpointed.load(Ordering::Acquire), last);
        assert!(s.log.retiring_cut().is_some());
        // Commits go on meanwhile.
        put(&s, b"other", b"v");
        head.extend(read_all(&mut reader));
        assert_eq!(head, big);
        assert_eq!(r.get(b"k").unwrap().map(Vec::from), Some(big.clone()));
        drop(r);
        assert!(s.checkpoint().unwrap());
        assert_eq!(s.log.records_len(), 0);

        // The same for a value folded into the tree before the checkpoint.
        let mut tx = s.write().unwrap();
        tx.put(b"k", &pattern(150_000, 4)).unwrap();
        tx.commit().unwrap();
        for i in 0..FOLD_BATCH as u32 {
            put(&s, &k(i), b"x"); // fold the value into the tree
        }
        assert!(s.unfolded_txns() < FOLD_BATCH);
        let held = s.read().unwrap();
        assert!(!s.checkpoint().unwrap());
        assert_eq!(
            held.get(b"k").unwrap().map(Vec::from),
            Some(pattern(150_000, 4))
        );
        drop(held);
        assert!(s.checkpoint().unwrap());
        assert_eq!(s.log.records_len(), 0);
        assert_eq!(
            s.get(b"k").unwrap().map(Vec::from),
            Some(pattern(150_000, 4))
        );
        let all = s
            .range(Bound::Included(b"k"), Bound::Included(b"k"))
            .unwrap();
        assert_eq!(all, vec![(b"k".to_vec(), pattern(150_000, 4))]);
    }

    #[test]
    fn iterators_postpone_the_reset_that_moves_their_values() {
        let value = |i: u32| pattern(1000 + i as usize, i as u8);
        for rev in [false, true] {
            let s = Store::open(MemStorage::new(), mem_logs(), blob_options()).unwrap();
            // Blobs folded into the tree, which holds them in the log until
            // a checkpoint, and newer blobs in the overlay.
            for i in 0..8 {
                put(&s, &k(i), &value(i));
            }
            for i in 0..FOLD_BATCH as u32 {
                put(&s, format!("pad/{i}").as_bytes(), b"x");
            }
            for i in 8..16 {
                put(&s, &k(i), &value(i));
            }
            assert!(s.unfolded_txns() >= 8);
            let r = s.read().unwrap();
            let range = (Bound::Included(&b"key/"[..]), Bound::Excluded(&b"key0"[..]));
            let mut it = if rev {
                r.iter_rev(range.0, range.1)
            } else {
                r.iter(range.0, range.1)
            };
            let mut got = vec![it.next().unwrap().unwrap().into_pair()];
            // The checkpoint copies the values to pages, and leaves them in
            // the log until the iterator's transaction closes.
            assert!(!s.checkpoint().unwrap());
            assert!(s.log.retiring_cut().is_some());
            got.extend(it.map(|e| e.unwrap().into_pair()));
            let mut want: Vec<_> = (0..16).map(|i| (k(i), value(i))).collect();
            if rev {
                want.reverse();
            }
            assert_eq!(got, want);
            drop(r);
            assert!(s.checkpoint().unwrap());
            assert_eq!(s.log.records_len(), 0);
        }
    }

    #[test]
    fn scans_of_a_large_overlay_start_and_stop_anywhere() {
        let s = new_store();
        let mut tx = s.write().unwrap();
        for i in 0..5000 {
            tx.put(&k(i), b"v").unwrap();
        }
        tx.commit().unwrap();
        let r = s.read().unwrap();
        let mut it = r.iter(Bound::Excluded(&k(16)), Bound::Unbounded);
        assert_eq!(it.next().unwrap().unwrap().into_pair().0, k(17));
        assert_eq!(it.nth(100).unwrap().unwrap().into_pair().0, k(118));
        let got: Vec<_> = r
            .iter_rev(Bound::Unbounded, Bound::Excluded(&k(4000)))
            .take(1000)
            .map(|e| e.unwrap().into_pair().0)
            .collect();
        assert_eq!(got, (3000..4000).rev().map(k).collect::<Vec<_>>());
    }

    #[test]
    fn open_transactions_with_blobs_postpone_log_resets() {
        let s = Store::open(MemStorage::new(), mem_logs(), blob_options()).unwrap();
        put(&s, b"a", b"1");
        let mut pending = s.write().unwrap();
        pending.put(b"big", &pattern(1000, 5)).unwrap();
        assert!(!s.checkpoint().unwrap(), "the reset would discard its blob");
        put(&s, b"b", b"2"); // other commits go on
        assert!(!s.checkpoint().unwrap());
        drop(pending);
        assert!(s.checkpoint().unwrap());

        let mut tx = s.write().unwrap();
        tx.put(b"big", &pattern(1000, 6)).unwrap();
        tx.commit().unwrap();
        assert!(s.checkpoint().unwrap(), "committing unpins");
        assert_eq!(
            s.get(b"big").unwrap().map(Vec::from),
            Some(pattern(1000, 6))
        );
        let s = reopen(&s, blob_options());
        assert_eq!(
            s.get(b"big").unwrap().map(Vec::from),
            Some(pattern(1000, 6))
        );
    }

    #[test]
    fn iterators_keep_their_snapshot_while_commits_continue() {
        let s = new_store();
        // Half the data in the tree (many leaves), half in the overlay,
        // kept there by an open write transaction.
        let mut tx = s.write().unwrap();
        for i in (0..2000).step_by(2) {
            tx.put(&k(i), b"tree").unwrap();
        }
        tx.commit().unwrap();
        assert!(s.checkpoint().unwrap());
        let pin = s.write().unwrap();
        for i in (1..2000).step_by(2) {
            put(&s, &k(i), b"overlay");
        }
        let reader = s.read().unwrap();
        assert!(s.unfolded_txns() >= 1000);
        let expected: Vec<_> = (0..2000).map(k).collect();

        let mut it = reader.iter(Bound::Unbounded, Bound::Unbounded);
        let mut rev = reader.iter_rev(Bound::Unbounded, Bound::Unbounded);
        let mut seen_rev: Vec<_> = rev
            .by_ref()
            .take(700)
            .map(|e| e.unwrap().into_pair().0)
            .collect();
        let mut seen = Vec::new();
        for (n, item) in it.by_ref().enumerate() {
            let (key, value) = item.unwrap().into_pair();
            seen.push(key);
            assert_eq!(
                value,
                if n % 2 == 0 {
                    b"tree".to_vec()
                } else {
                    b"overlay".to_vec()
                }
            );
            if n == 700 {
                break;
            }
        }
        // Commit while the iterator is open: it holds no lock, so this
        // cannot deadlock, and the iterator must not see any of it.
        drop(pin);
        let mut tx = s.write().unwrap();
        for i in 0..2000 {
            if i % 3 == 0 {
                tx.delete(&k(i));
            } else {
                tx.put(&k(i), b"new").unwrap();
            }
        }
        tx.put(b"key/zzz", b"new").unwrap();
        tx.commit().unwrap();
        // The reader holds nothing back: its view keeps what it reads.
        assert!(s.checkpoint().unwrap());
        assert_eq!(s.unfolded_txns(), 0);
        for item in it {
            let (key, value) = item.unwrap().into_pair();
            assert_ne!(value, b"new".to_vec());
            seen.push(key);
        }
        assert_eq!(seen, expected);
        for item in rev {
            let (key, value) = item.unwrap().into_pair();
            assert_ne!(value, b"new".to_vec());
            seen_rev.push(key);
        }
        seen_rev.reverse();
        assert_eq!(seen_rev, expected);
        drop(reader);
        assert!(s.checkpoint().unwrap());
        let after = s.read().unwrap();
        assert_eq!(
            after.iter(Bound::Unbounded, Bound::Unbounded).count(),
            2000 - 667 + 1
        );
    }

    #[test]
    fn iterators_page_through_a_large_overlay_in_one_leaf() {
        // The tree is one leaf, so every key after the first few falls in
        // its range: only the overlay's own limit splits the chunks.
        let s = new_store();
        put(&s, &k(0), b"tree");
        put(&s, &k(5000), b"tree");
        assert!(s.checkpoint().unwrap());
        // An open write transaction keeps the overlay from folding.
        let pin = s.write().unwrap();
        let mut expected = std::collections::BTreeMap::new();
        expected.insert(k(0), b"tree".to_vec());
        for i in 1..1200 {
            put(&s, &k(i), &i.to_le_bytes());
            expected.insert(k(i), i.to_le_bytes().to_vec());
        }
        // Deletes in the overlay hide tree entries; puts replace them.
        let mut tx = s.write().unwrap();
        tx.delete(&k(0));
        tx.put(&k(5000), b"new").unwrap();
        tx.commit().unwrap();
        expected.remove(&k(0));
        expected.insert(k(5000), b"new".to_vec());
        let reader = s.read().unwrap();
        assert!(s.unfolded_txns() > 1000);

        let got: Vec<_> = reader
            .iter(Bound::Unbounded, Bound::Unbounded)
            .map(|e| e.map(Entry::into_pair))
            .collect::<Result<_>>()
            .unwrap();
        let want: Vec<_> = expected.clone().into_iter().collect();
        assert_eq!(got.len(), want.len());
        assert_eq!(got, want);
        let got = reader
            .range(Bound::Excluded(&k(300)), Bound::Included(&k(900)))
            .unwrap();
        assert_eq!(got.len(), 600);
        assert_eq!(got[0].0, k(301));
        let got: Vec<_> = reader
            .iter_rev(Bound::Unbounded, Bound::Unbounded)
            .map(|e| e.map(Entry::into_pair))
            .collect::<Result<_>>()
            .unwrap();
        let want: Vec<_> = expected.clone().into_iter().rev().collect();
        assert_eq!(got, want);
        let got: Vec<_> = reader
            .iter_rev(Bound::Excluded(&k(300)), Bound::Included(&k(900)))
            .map(|e| e.map(Entry::into_pair))
            .collect::<Result<_>>()
            .unwrap();
        assert_eq!(got.len(), 600);
        assert_eq!((&got[0].0, &got[599].0), (&k(900), &k(301)));
        drop((pin, reader));
    }

    #[test]
    fn write_iterators_merge_their_own_changes_across_chunks() {
        let s = new_store();
        let mut tx = s.write().unwrap();
        for i in 0..1500 {
            tx.put(&k(i), b"old").unwrap();
        }
        tx.commit().unwrap();
        let mut tx = s.write().unwrap();
        let mut expected = std::collections::BTreeMap::new();
        for i in 0..1500 {
            expected.insert(k(i), b"old".to_vec());
        }
        for i in (0..1600).step_by(7) {
            tx.put(&k(i), b"mine").unwrap();
            expected.insert(k(i), b"mine".to_vec());
        }
        for i in (3..1500).step_by(5) {
            tx.delete(&k(i));
            expected.remove(&k(i));
        }
        let got: std::collections::BTreeMap<_, _> = tx
            .iter(Bound::Unbounded, Bound::Unbounded)
            .map(|e| e.map(Entry::into_pair))
            .collect::<Result<_>>()
            .unwrap();
        assert_eq!(got, expected);
        let (lo, hi) = (k(400), k(900));
        let got: Vec<_> = tx
            .range(Bound::Excluded(&lo), Bound::Included(&hi))
            .unwrap()
            .into_iter()
            .map(|(key, _)| key)
            .collect();
        let want: Vec<_> = expected
            .range(lo.clone()..=hi.clone())
            .skip(1)
            .map(|(key, _)| key.clone())
            .collect();
        assert_eq!(got.first(), want.first());
        assert_eq!(got, want);
        let got: Vec<_> = tx
            .iter_rev(Bound::Unbounded, Bound::Unbounded)
            .map(|e| e.map(Entry::into_pair))
            .collect::<Result<_>>()
            .unwrap();
        let all: Vec<_> = expected.clone().into_iter().rev().collect();
        assert_eq!(got, all);
        let got: Vec<_> = tx
            .iter_rev(Bound::Excluded(&lo), Bound::Included(&hi))
            .map(|e| e.unwrap().into_pair().0)
            .collect();
        assert_eq!(got, want.iter().rev().cloned().collect::<Vec<_>>());
        // Bounds that BTreeMap::range would panic on.
        assert!(
            tx.range(Bound::Excluded(&lo), Bound::Excluded(&lo))
                .unwrap()
                .is_empty()
        );
        assert!(
            tx.range(Bound::Included(&hi), Bound::Excluded(&lo))
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            tx.iter_rev(Bound::Excluded(&lo), Bound::Excluded(&lo))
                .count(),
            0
        );
        assert_eq!(
            tx.iter_rev(Bound::Included(&hi), Bound::Excluded(&lo))
                .count(),
            0
        );
    }

    #[test]
    fn a_new_database_ignores_a_stale_log() {
        let old = new_store();
        put(&old, b"old", b"x");
        let s = Store::open(MemStorage::new(), log_images(&old), options()).unwrap();
        assert_eq!(s.get(b"old").unwrap().map(Vec::from), None);
        assert_eq!(s.last_txn(), 0);
    }

    #[test]
    fn a_log_from_another_database_is_refused() {
        let a = new_store();
        put(&a, b"a", b"1");
        let b = new_store();
        let db = MemStorage::from_vec(a.tree().pager().storage().to_vec());
        assert!(matches!(
            Store::open(db, log_images(&b), options()),
            Err(Error::Corrupt(_))
        ));
    }

    #[test]
    fn open_path_uses_a_database_file_and_two_log_files() {
        let dir = std::env::temp_dir().join(format!("ringdb-store-{}", std::process::id()));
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
        assert_eq!(s.get(b"k").unwrap().map(Vec::from), Some(b"v".to_vec()));
        assert!(dir.join("app.pdb-log").exists());
        assert!(dir.join("app.pdb-log2").exists());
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
        fn open() -> Gated {
            Gated {
                inner: MemStorage::new(),
                closed: std::sync::Mutex::new(false),
                changed: std::sync::Condvar::new(),
            }
        }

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
        let logs = [(); 2].map(|()| Arc::new(Gated::open()));
        let s = Store::open(MemStorage::new(), logs.clone(), options()).unwrap();
        // Commits go to the first segment until a checkpoint.
        let log = &logs[0];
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
            let _reopen = Reopen(log);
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
            assert_eq!(
                s.get(b"k").unwrap().map(Vec::from),
                None,
                "not durable, so not visible"
            );
            // Another writer works on the durable state; it conflicts with
            // the pending commit, which will win.
            let mut tx = s.write().unwrap();
            tx.put(b"k", b"other").unwrap();
            assert!(matches!(tx.commit(), Err(Error::Conflict)));

            log.set_closed(false);
            assert_eq!(committer.join().unwrap(), 1);
        });
        assert_eq!(s.visible_txn(), 1);
        assert_eq!(s.get(b"k").unwrap().map(Vec::from), Some(b"v".to_vec()));
    }

    type Disk = Arc<FaultyStorage>;

    /// Opens a store on a simulated disk, so tests can see what a power cut
    /// would keep. Commits go to the first log segment until a checkpoint.
    fn on_disk(durability: Durability) -> (Disk, [Disk; 2], Store<Disk, Disk>) {
        let db = Arc::new(FaultyStorage::new());
        let logs = [(); 2].map(|()| Arc::new(db.on_same_disk()));
        let opts = Options {
            durability,
            ..options()
        };
        let s = Store::open(db.clone(), logs.clone(), opts).unwrap();
        (db, logs, s)
    }

    /// What reopening after a power cut right now finds at `key`.
    fn after_power_cut(db: &FaultyStorage, logs: &[Disk; 2], key: &[u8]) -> Option<Vec<u8>> {
        let db = FaultyStorage::from_vec(db.crash_image(CrashMode::LoseUnsynced));
        let logs = logs
            .each_ref()
            .map(|log| db.on_same_disk_with(log.crash_image(CrashMode::LoseUnsynced)));
        Store::open(db, logs, options())
            .unwrap()
            .get(key)
            .unwrap()
            .map(Vec::from)
    }

    #[test]
    fn batched_commits_are_synced_in_the_background() {
        let every = Duration::from_millis(300);
        let (db, logs, s) = on_disk(Durability::Batched(every));
        let start = Instant::now();
        put(&s, b"k", b"v");
        assert!(s.durable_txn() < 1, "the commit waited for a sync");
        assert_eq!(after_power_cut(&db, &logs, b"k"), None);
        // Nothing else happens: the timer alone must sync it.
        while s.durable_txn() < 1 {
            assert!(start.elapsed() < Duration::from_secs(10), "never synced");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(start.elapsed() >= every, "synced before the interval");
        assert_eq!(after_power_cut(&db, &logs, b"k"), Some(b"v".to_vec()));
    }

    #[test]
    fn a_stream_of_batched_commits_does_not_postpone_syncs() {
        let every = Duration::from_millis(100);
        let (_db, _logs, s) = on_disk(Durability::Batched(every));
        let start = Instant::now();
        let mut synced_during_stream = false;
        while start.elapsed() < Duration::from_secs(1) {
            put(&s, b"k", b"v");
            // Each commit is synced at most one interval (plus a sync) after
            // it was made, however many commits follow it.
            if s.durable_txn() > 0 {
                synced_during_stream = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(synced_during_stream, "commits kept postponing the sync");
    }

    #[test]
    fn dropping_a_batched_store_syncs_its_last_commits() {
        let (db, logs, s) = on_disk(Durability::Batched(Duration::from_secs(3600)));
        put(&s, b"k", b"v");
        let start = Instant::now();
        drop(s);
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "waited for the timer"
        );
        assert_eq!(after_power_cut(&db, &logs, b"k"), Some(b"v".to_vec()));
    }

    #[test]
    fn a_failed_background_sync_poisons_the_store() {
        let (_db, logs, s) = on_disk(Durability::Batched(Duration::ZERO));
        logs[0].fail_syncs(1);
        put(&s, b"k", b"v");
        let start = Instant::now();
        while s.get(b"k").is_ok() {
            assert!(start.elapsed() < Duration::from_secs(10), "never poisoned");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(matches!(s.get(b"k"), Err(Error::Poisoned)));
        assert!(matches!(s.write(), Err(Error::Poisoned)));
    }

    #[test]
    fn readers_never_free_a_published_tree() {
        let s = new_store();
        put(&s, b"k", b"v");
        s.checkpoint().unwrap();
        // A reader holds the published tree while a checkpoint replaces it.
        let held = s.read().unwrap();
        put(&s, b"k", b"w");
        s.checkpoint().unwrap();
        let open = s.tree().open_snapshots();
        assert_eq!(held.get(b"k").unwrap().map(Vec::from), Some(b"v".to_vec()));
        // The reader lets go. It is not the last owner: the retired list is.
        drop(held);
        assert_eq!(s.tree().open_snapshots(), open, "the reader freed the tree");
        // The next publish frees it, on the writer's side.
        put(&s, b"k", b"x");
        s.checkpoint().unwrap();
        assert!(s.tree().open_snapshots() < open);
        assert!(lock(&s.retired).is_empty());
    }

    #[test]
    fn readers_do_not_wait_for_a_checkpoint() {
        let db = Arc::new(Gated::open());
        let s = Store::open(db.clone(), mem_logs(), options()).unwrap();
        let mut tx = s.write().unwrap();
        for i in 0..500 {
            tx.put(&k(i), b"v").unwrap();
        }
        tx.commit().unwrap();
        db.set_closed(true);
        struct Reopen<'a>(&'a Gated);
        impl Drop for Reopen<'_> {
            fn drop(&mut self) {
                self.0.set_closed(false);
            }
        }
        std::thread::scope(|scope| {
            let _reopen = Reopen(&db);
            // The checkpoint holds the commit and tree locks while it waits
            // for its sync of the database file.
            let checkpoint = scope.spawn(|| s.checkpoint().unwrap());
            while s.tree.try_lock().is_ok() {
                std::thread::yield_now();
            }
            let (done, wait) = std::sync::mpsc::channel();
            let s = &s;
            scope.spawn(move || {
                let r = s.read().unwrap();
                assert_eq!(r.get(&k(7)).unwrap().map(Vec::from), Some(b"v".to_vec()));
                assert_eq!(r.iter(Bound::Unbounded, Bound::Unbounded).count(), 500);
                assert_eq!(s.get(&k(499)).unwrap().map(Vec::from), Some(b"v".to_vec()));
                done.send(()).unwrap();
            });
            let finished = wait.recv_timeout(std::time::Duration::from_secs(10));
            assert!(finished.is_ok(), "reads waited for the checkpoint");
            assert!(
                !checkpoint.is_finished(),
                "the checkpoint was still blocked"
            );
            db.set_closed(false);
            assert!(checkpoint.join().unwrap());
        });
        assert_eq!(s.durable_txn(), 1);
    }

    /// Checkpoints on the store's thread, after 4 KiB of log.
    fn background_options() -> Options {
        Options {
            background_checkpoints: true,
            checkpoint_bytes: 4096,
            ..options()
        }
    }

    /// Waits, up to 10 seconds, for `done`.
    fn wait_until(what: &str, done: impl Fn() -> bool) {
        let start = Instant::now();
        while !done() {
            assert!(start.elapsed() < Duration::from_secs(10), "never {what}");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Opens the gate when dropped, so a failed assertion fails the test
    /// instead of leaving the checkpoint thread, which the store's drop
    /// joins, stuck in a sync.
    struct OpenOnDrop<'a>(&'a Gated);

    impl Drop for OpenOnDrop<'_> {
        fn drop(&mut self) {
            self.0.set_closed(false);
        }
    }

    /// Opens a store whose checkpoints get stuck in their sync of the
    /// database file, fills the log, and waits until the checkpoint thread
    /// is stuck. Returns the checkpoint's cut.
    fn stuck_checkpoint(db: &Arc<Gated>) -> (Store<Arc<Gated>, MemStorage>, u64) {
        let s = Store::open(db.clone(), mem_logs(), background_options()).unwrap();
        db.set_closed(true);
        let mut i = 0;
        while s.log.records_len() < s.options.checkpoint_bytes {
            put(&s, &k(i), b"v");
            i += 1;
        }
        wait_until("stuck", || lock(&s.ckpt).writing);
        let cut = s.log.retiring_cut().unwrap();
        (s, cut)
    }

    #[test]
    fn commits_do_not_wait_for_a_checkpoint() {
        let db = Arc::new(Gated::open());
        let (s, cut) = stuck_checkpoint(&db);
        let _open = OpenOnDrop(&db);
        for i in 0..10 {
            assert_eq!(put(&s, &k(100_000 + i), b"v"), cut + 1 + i as u64);
        }
        assert_eq!(
            s.get(&k(100_000)).unwrap().map(Vec::from),
            Some(b"v".to_vec())
        );
        assert!(lock(&s.ckpt).writing, "the checkpoint is still stuck");
        assert!(s.checkpointed.load(Ordering::Acquire) < cut);

        db.set_closed(false);
        wait_until("checkpointed", || {
            s.checkpointed.load(Ordering::Acquire) == cut
        });
        assert_eq!(s.log.retiring_cut(), None);
        assert_eq!(s.tree().pager().header().checkpoint_txn, cut);
        s.close().unwrap();
    }

    #[test]
    fn commits_wait_once_checkpoints_fall_behind() {
        let db = Arc::new(Gated::open());
        let (s, cut) = stuck_checkpoint(&db);
        let _open = OpenOnDrop(&db);
        let limit = 2 * s.options.checkpoint_bytes;
        std::thread::scope(|scope| {
            let writer = scope.spawn(|| {
                let mut i = 100_000;
                while s.log.records_len() < limit {
                    put(&s, &k(i), b"v");
                    i += 1;
                }
                put(&s, b"held back", b"v")
            });
            wait_until("filled", || s.log.records_len() >= limit);
            std::thread::sleep(Duration::from_millis(50));
            assert!(!writer.is_finished(), "a commit past the limit went on");
            assert_eq!(s.get(b"held back").unwrap().map(Vec::from), None);
            db.set_closed(false);
            writer.join().unwrap();
        });
        assert!(s.checkpointed.load(Ordering::Acquire) >= cut);
        assert_eq!(
            s.get(b"held back").unwrap().map(Vec::from),
            Some(b"v".to_vec())
        );
    }

    #[test]
    fn a_checkpoint_waiting_for_a_snapshot_resumes_when_it_closes() {
        let s = Store::open(MemStorage::new(), mem_logs(), background_options()).unwrap();
        let writer = s.write().unwrap();
        let mut i = 0;
        while s.log.records_len() < s.options.checkpoint_bytes {
            put(&s, &k(i), b"v");
            i += 1;
        }
        wait_until("cut", || s.log.retiring_cut().is_some());
        let cut = s.log.retiring_cut().unwrap();
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(
            s.checkpointed.load(Ordering::Acquire),
            0,
            "the writer needs txn 0"
        );
        assert_eq!(writer.get(&k(0)).unwrap().map(Vec::from), None);
        // No commit follows: closing the snapshot alone wakes the thread.
        drop(writer);
        wait_until("checkpointed", || {
            s.checkpointed.load(Ordering::Acquire) == cut
        });
        assert_eq!(s.log.retiring_cut(), None);
    }

    #[test]
    fn a_reset_waiting_for_a_reader_resumes_when_it_closes() {
        let options = Options {
            blob_threshold: 100,
            ..background_options()
        };
        let s = Store::open(MemStorage::new(), mem_logs(), options).unwrap();
        put(&s, b"big", &pattern(1000, 1));
        let reader = s.read().unwrap();
        let mut i = 0;
        while s.log.records_len() < s.options.checkpoint_bytes {
            put(&s, &k(i), b"v");
            i += 1;
        }
        // The thread writes the file, and then waits to reset the segment
        // whose blob the reader may read.
        let cut = s.last_txn();
        wait_until("checkpointed", || {
            s.checkpointed.load(Ordering::Acquire) >= cut
        });
        std::thread::sleep(Duration::from_millis(20));
        assert!(
            s.log.retiring_cut().is_some(),
            "the reader may read the blob"
        );
        assert_eq!(
            reader.get(b"big").unwrap().map(Vec::from),
            Some(pattern(1000, 1))
        );
        // No commit follows: the thread notices on its own.
        drop(reader);
        wait_until("reset", || s.log.retiring_cut().is_none());
    }

    #[test]
    fn a_view_postpones_resets_of_later_checkpoints_too() {
        let s = Store::open(MemStorage::new(), mem_logs(), blob_options()).unwrap();
        // Commits leave checkpoints to a thread, which this store has not:
        // the test takes each step.
        s.background.store(true, Ordering::Release);
        put(&s, b"a", b"small");
        // Cut, then commit a blob to the new segment and open a reader
        // that sees it, before the checkpoint writes the file.
        assert!(!s.checkpoint_step(false).unwrap());
        let big = pattern(1000, 9);
        put(&s, b"big", &big);
        let reader = s.read().unwrap();
        // That checkpoint retires a segment with no blobs, so it finishes.
        assert!(s.checkpoint_step(true).unwrap());
        // The next retires the blob's segment: the reader, from two
        // checkpoints back, still holds it there.
        assert!(!s.checkpoint().unwrap());
        assert_eq!(
            reader.get(b"big").unwrap().map(Vec::from),
            Some(big.clone())
        );
        let streamed = read_all(reader.get_reader(b"big").unwrap().unwrap());
        assert_eq!(streamed, big);
        drop(reader);
        assert!(s.checkpoint().unwrap());
        assert_eq!(s.get(b"big").unwrap().map(Vec::from), Some(big));
    }

    #[test]
    fn readers_hold_their_view_across_checkpoints() {
        let s = new_store();
        put(&s, b"k", b"0");
        let first = s.read().unwrap();
        for round in 1..=5u8 {
            for i in 0..300 {
                put(&s, &k(i), &[round]);
            }
            put(&s, b"k", &[round]);
            // Without blobs in the log, a reader holds nothing back.
            assert!(s.checkpoint().unwrap(), "round {round}");
            assert_eq!(s.log.records_len(), 0);
            assert_eq!(s.unfolded_txns(), 0);
        }
        assert_eq!(first.get(b"k").unwrap().map(Vec::from), Some(b"0".to_vec()));
        assert_eq!(first.iter(Bound::Unbounded, Bound::Unbounded).count(), 1);
        drop(first);
        assert_eq!(s.get(b"k").unwrap().map(Vec::from), Some(vec![5]));
        // Its views are freed by the next publish, on the writer's side. At
        // most one stays: the one the last committer read as it published.
        put(&s, b"k", b"6");
        assert!(lock(&s.retired).len() <= 1);
    }

    #[test]
    fn reads_from_the_tree_borrow_from_its_nodes() {
        let s = new_store();
        for i in 0..FOLD_BATCH as u32 + 300 {
            put(&s, &k(i), format!("value {i}").as_bytes());
        }
        // Folded, before a checkpoint: nodes in memory. Then on pages.
        for checkpoint in [false, true] {
            if checkpoint {
                assert!(s.checkpoint().unwrap());
            }
            assert!(s.unfolded_txns() <= 300, "most commits are folded");
            let v = s.get(&k(3)).unwrap().unwrap();
            assert_eq!(v, b"value 3");
            assert!(v.is_borrowed(), "checkpoint {checkpoint}: get copied");
            let r = s.read().unwrap();
            for e in r.iter(Bound::Unbounded, Bound::Included(&k(10))) {
                let e = e.unwrap();
                assert!(e.is_borrowed());
            }
        }
        // A recent commit is in the overlay: its bytes borrow from there.
        put(&s, b"recent", b"r");
        let v = s.get(b"recent").unwrap().unwrap();
        assert_eq!(v, b"r");
        assert!(v.is_borrowed());
        let r = s.read().unwrap();
        let e = r.iter(Bound::Included(b"recent"), Bound::Unbounded).next();
        assert!(e.unwrap().unwrap().is_borrowed());
    }

    #[test]
    fn bytes_outlive_the_nodes_and_pages_they_came_from() {
        let s = new_store();
        for i in 0..300 {
            put(&s, &k(i), format!("old {i}").as_bytes());
        }
        let in_memory = s.get(&k(7)).unwrap().unwrap();
        assert!(s.checkpoint().unwrap());
        let on_page = s.get(&k(8)).unwrap().unwrap();
        let entry = s
            .read()
            .unwrap()
            .iter(Bound::Included(&k(9)), Bound::Unbounded)
            .next()
            .unwrap()
            .unwrap();
        assert!(in_memory.is_borrowed() && on_page.is_borrowed());
        // Overwrite everything, twice, so the old nodes are dropped from
        // the tree and their pages freed and written over.
        for round in 0..2 {
            for i in 0..300 {
                put(&s, &k(i), format!("new {round} {i}").as_bytes());
            }
            assert!(s.checkpoint().unwrap());
        }
        assert_eq!(s.get(&k(7)).unwrap().unwrap(), b"new 1 7");
        assert_eq!(in_memory, b"old 7");
        assert_eq!(on_page, b"old 8");
        assert_eq!((entry.key(), entry.value()), (&k(9)[..], &b"old 9"[..]));
    }

    #[test]
    fn bytes_compare_and_convert_like_byte_slices() {
        let owned = Bytes::from(b"abc".to_vec());
        assert_eq!(owned, b"abc");
        assert_eq!(owned, &b"abc"[..]);
        assert_eq!(owned, b"abc".to_vec());
        assert_eq!(b"abc".to_vec(), owned);
        let later = Bytes::from(&b"abd"[..]);
        assert!(owned < later);
        assert_eq!(format!("{owned:?}"), format!("{:?}", b"abc".as_slice()));
        assert_eq!(owned.clone().into_vec(), b"abc");
        assert_eq!(Vec::from(owned), b"abc");
    }

    #[test]
    fn the_store_is_shareable_between_threads() {
        fn assert_sync<T: Send + Sync>() {}
        assert_sync::<Store<MemStorage, MemStorage>>();
        assert_sync::<Store<FileStorage, FileStorage>>();
    }
}
