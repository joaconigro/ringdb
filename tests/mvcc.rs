//! MVCC tests: a model test of snapshot isolation with interleaved
//! transactions, and threaded stress tests.

use std::collections::BTreeMap;
use std::ops::Bound;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use proptest::prelude::*;
use ringdb::Error;
use ringdb::storage::format::MIN_PAGE_SIZE;
use ringdb::storage::store::{Durability, Entry, Options, ReadTx, Store, WriteTx};
use ringdb::storage::vfs::MemStorage;

type Model = BTreeMap<Vec<u8>, Vec<u8>>;
type S = Store<MemStorage, MemStorage>;

fn options(durability: Durability, checkpoint_bytes: u64) -> Options {
    Options {
        durability,
        checkpoint_bytes,
        page_size: MIN_PAGE_SIZE,
        cache_pages: 16,
        // Low, so a third of the values are blobs in the log until a
        // checkpoint moves them to pages.
        blob_threshold: 100,
        // On the committing thread, so `reopen` copies the files between
        // checkpoint steps, never during one.
        background_checkpoints: false,
        ..Options::default()
    }
}

fn logs() -> [MemStorage; 2] {
    [MemStorage::new(), MemStorage::new()]
}

fn reopen(s: S, opts: Options) -> S {
    let db = MemStorage::from_vec(s.tree().pager().storage().to_vec());
    let logs = [0, 1].map(|i| MemStorage::from_vec(s.log().log(i).storage().to_vec()));
    drop(s); // without close: recovery replays the log
    Store::open(db, logs, opts).unwrap()
}

// ---- model test ----

#[derive(Debug, Clone)]
enum Op {
    /// Open a read snapshot.
    Read,
    /// Check every open reader against the state it should see, then close
    /// the oldest one.
    CloseRead,
    /// Open a write transaction.
    Begin,
    /// Write to the write transaction `i` (modulo the number open).
    Put(usize, u8, u8),
    Delete(usize, u8),
    /// Commit write transaction `i`.
    Commit(usize),
    /// Drop write transaction `i`.
    Abort(usize),
    Checkpoint,
    /// Close everything and reopen from the files.
    Reopen,
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        3 => Just(Op::Read),
        2 => Just(Op::CloseRead),
        3 => Just(Op::Begin),
        8 => (any::<usize>(), 0..24u8, any::<u8>()).prop_map(|(i, k, v)| Op::Put(i, k, v)),
        2 => (any::<usize>(), 0..24u8).prop_map(|(i, k)| Op::Delete(i, k)),
        4 => any::<usize>().prop_map(Op::Commit),
        1 => any::<usize>().prop_map(Op::Abort),
        1 => Just(Op::Checkpoint),
        1 => Just(Op::Reopen),
    ]
}

fn key(k: u8) -> Vec<u8> {
    format!("key/{k:03}").into_bytes()
}

fn value(k: u8, v: u8) -> Vec<u8> {
    // Large enough that a few dozen entries need several tree pages. A
    // third are large values: blobs, then overflow pages.
    let len = if v.is_multiple_of(3) {
        300 + 13 * k as usize
    } else {
        40
    };
    let mut out = vec![v; len];
    out.push(k);
    out
}

/// A write transaction with the model of what it should do.
struct Writer<'a> {
    tx: WriteTx<'a, MemStorage, MemStorage>,
    /// The committed state its snapshot sees.
    base: Model,
    /// The transaction its snapshot is of.
    snapshot: usize,
    writes: BTreeMap<Vec<u8>, Option<Vec<u8>>>,
    /// True once it wrote a blob to the log, which postpones log resets.
    pins_blobs: bool,
}

fn run(ops: Vec<Op>, opts: Options) -> Result<(), TestCaseError> {
    let mut store: S = Store::open(MemStorage::new(), logs(), opts.clone()).unwrap();
    // history[t] is the committed state after transaction t; `written[t]`
    // the keys transaction t wrote.
    let mut history: Vec<Model> = vec![Model::new()];
    let mut written: Vec<Vec<Vec<u8>>> = vec![Vec::new()];

    let mut chunks = ops.split(|op| matches!(op, Op::Reopen)).peekable();
    while let Some(chunk) = chunks.next() {
        {
            let mut readers: Vec<(ReadTx<'_, MemStorage, MemStorage>, usize)> = Vec::new();
            let mut writers: Vec<Writer<'_>> = Vec::new();
            for op in chunk {
                match op {
                    Op::Read => {
                        let r = store.read().unwrap();
                        let t = r.snapshot() as usize;
                        prop_assert_eq!(t, history.len() - 1, "a new snapshot sees every commit");
                        readers.push((r, t));
                    }
                    Op::CloseRead => {
                        for (r, t) in &readers {
                            let all: Model = r
                                .range(Bound::Unbounded, Bound::Unbounded)
                                .unwrap()
                                .into_iter()
                                .collect();
                            prop_assert_eq!(&all, &history[*t], "reader of {} ranges", t);
                            let rev: Vec<_> = r
                                .iter_rev(Bound::Unbounded, Bound::Unbounded)
                                .map(|e| e.map(Entry::into_pair))
                                .collect::<Result<_, _>>()
                                .unwrap();
                            let want: Vec<_> = history[*t].clone().into_iter().rev().collect();
                            prop_assert_eq!(rev, want, "reader of {} ranges in reverse", t);
                            for k in 0..24 {
                                let want = history[*t].get(&key(k)).cloned();
                                prop_assert_eq!(
                                    r.get(&key(k)).unwrap().map(Vec::from),
                                    want.clone(),
                                    "reader of {} gets",
                                    t
                                );
                                let streamed = r.get_reader(&key(k)).unwrap().map(|mut rd| {
                                    let mut out = Vec::new();
                                    std::io::Read::read_to_end(&mut rd, &mut out).unwrap();
                                    out
                                });
                                prop_assert_eq!(streamed, want, "reader of {} streams", t);
                            }
                        }
                        if !readers.is_empty() {
                            readers.remove(0);
                        }
                    }
                    Op::Begin => {
                        let tx = store.write().unwrap();
                        let snapshot = history.len() - 1;
                        writers.push(Writer {
                            tx,
                            base: history[snapshot].clone(),
                            snapshot,
                            writes: BTreeMap::new(),
                            pins_blobs: false,
                        });
                    }
                    Op::Put(i, k, v) | Op::Delete(i, k @ v) if !writers.is_empty() => {
                        let n = writers.len();
                        let w = &mut writers[i % n];
                        let change = match op {
                            Op::Put(..) => Some(value(*k, *v)),
                            _ => None,
                        };
                        match &change {
                            Some(val) => {
                                w.tx.put(&key(*k), val).unwrap();
                                w.pins_blobs |= val.len() > opts.blob_threshold;
                            }
                            None => w.tx.delete(&key(*k)),
                        }
                        w.writes.insert(key(*k), change);
                        // Its reads see its snapshot plus its own changes.
                        let mut expect = w.base.clone();
                        for (k, v) in &w.writes {
                            match v {
                                Some(v) => expect.insert(k.clone(), v.clone()),
                                None => expect.remove(k),
                            };
                        }
                        let all: Model =
                            w.tx.range(Bound::Unbounded, Bound::Unbounded)
                                .unwrap()
                                .into_iter()
                                .collect();
                        let rev: Vec<_> =
                            w.tx.iter_rev(Bound::Unbounded, Bound::Unbounded)
                                .map(|e| e.map(Entry::into_pair))
                                .collect::<Result<_, _>>()
                                .unwrap();
                        let want: Vec<_> = expect.clone().into_iter().rev().collect();
                        prop_assert_eq!(rev, want, "writer ranges over its own changes in reverse");
                        prop_assert_eq!(all, expect, "writer ranges over its own changes");
                    }
                    Op::Commit(i) if !writers.is_empty() => {
                        let n = writers.len();
                        let w = writers.remove(i % n);
                        let conflict = written[w.snapshot + 1..]
                            .iter()
                            .flatten()
                            .any(|k| w.writes.contains_key(k));
                        let result = w.tx.commit();
                        if w.writes.is_empty() {
                            prop_assert_eq!(result.unwrap() as usize, history.len() - 1);
                        } else if conflict {
                            prop_assert!(
                                matches!(result, Err(Error::Conflict)),
                                "expected a conflict, got {:?}",
                                result
                            );
                        } else {
                            let txn = result.unwrap() as usize;
                            prop_assert_eq!(txn, history.len(), "numbers are consecutive");
                            let mut next = history.last().unwrap().clone();
                            for (k, v) in &w.writes {
                                match v {
                                    Some(v) => next.insert(k.clone(), v.clone()),
                                    None => next.remove(k),
                                };
                            }
                            history.push(next);
                            written.push(w.writes.keys().cloned().collect());
                        }
                    }
                    Op::Abort(i) if !writers.is_empty() => {
                        let n = writers.len();
                        writers.remove(i % n);
                    }
                    Op::Checkpoint => {
                        let last = history.len() as u64 - 1;
                        let nothing_new = store.tree().pager().header().checkpoint_txn == last;
                        // A commit that filled the log may have cut it.
                        let cut_at_last = store.log().retiring_cut() == Some(last);
                        let done = store.checkpoint().unwrap();
                        let oldest = writers.iter().map(|w| w.snapshot).min();
                        // It can write the file exactly when no write
                        // snapshot predates the last commit, and no open
                        // transaction has blobs in the log that a new cut
                        // would retire. Read snapshots hold nothing back.
                        // With nothing to write, it is done at once.
                        let pins = writers.iter().any(|w| w.pins_blobs);
                        let can_write = nothing_new
                            || oldest.is_none_or(|t| t as u64 == last) && (cut_at_last || !pins);
                        if readers.is_empty() && writers.is_empty() {
                            prop_assert_eq!(
                                done,
                                can_write,
                                "checkpoint runs iff nothing pins old versions"
                            );
                        } else {
                            // An open transaction may still read blobs in the
                            // segment the checkpoint retires: then the file
                            // holds the cut, and only the reset waits (and,
                            // until it is done, the next cut).
                            prop_assert!(!done || can_write, "checkpoint ran past a writer");
                            if can_write && !done {
                                let cut = store.log().retiring_cut();
                                prop_assert!(cut.is_some(), "a reset waits");
                                prop_assert_eq!(
                                    Some(store.tree().pager().header().checkpoint_txn),
                                    cut,
                                    "only the reset waits for open transactions"
                                );
                            }
                        }
                        if done {
                            prop_assert_eq!(store.unfolded_txns(), 0);
                        }
                    }
                    _ => {}
                }
                prop_assert_eq!(
                    store.open_snapshots(),
                    writers.len(),
                    "snapshots are released"
                );
            }
        }
        // Everything committed is visible to a fresh read, and the tree is sound.
        prop_assert_eq!(store.open_snapshots(), 0);
        let all: Model = store
            .range(Bound::Unbounded, Bound::Unbounded)
            .unwrap()
            .into_iter()
            .collect();
        prop_assert_eq!(&all, history.last().unwrap());
        store.tree().check().unwrap();

        if chunks.peek().is_some() {
            store = reopen(store, opts.clone());
            // Snapshots from before the reopen are gone; so is any record of
            // which keys a transaction wrote, as no snapshot can predate it.
            prop_assert_eq!(store.last_txn() as usize, history.len() - 1);
        }
    }
    store.close().unwrap();
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]

    #[test]
    fn snapshot_isolation_matches_the_model(
        ops in prop::collection::vec(op(), 1..150),
        durability in prop_oneof![
            Just(Durability::Full),
            Just(Durability::NoSync),
            Just(Durability::Batched(std::time::Duration::ZERO)),
        ],
        checkpoint_bytes in prop_oneof![Just(0u64), Just(2000), Just(4 << 20)],
    ) {
        run(ops, options(durability, checkpoint_bytes))?;
    }
}

// ---- threaded stress tests ----

// Enough padded accounts to fill many leaves and, while snapshots pin
// versions, more than one overlay chunk, so range reads cross chunks.
const ACCOUNTS: u32 = 200;
const START: u64 = 1000;

fn account(i: u32) -> Vec<u8> {
    format!("acct/{i:03}").into_bytes()
}

fn encode_balance(n: u64) -> Vec<u8> {
    let mut out = n.to_le_bytes().to_vec();
    out.resize(48, b'.');
    out
}

fn balance(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes[..8].try_into().unwrap())
}

/// Writers move money between accounts with read-modify-write transactions,
/// retrying on conflict, while checkpoints run and readers check that every
/// snapshot sees the same total. A lost update or a torn snapshot changes
/// the total.
fn bank(durability: Durability, checkpoint_bytes: u64) {
    let opts = Options {
        background_checkpoints: true,
        ..options(durability, checkpoint_bytes)
    };
    // Shared, so the files can be reopened once the store, and its
    // checkpoint thread, are gone.
    let db = Arc::new(MemStorage::new());
    let logs = [Arc::new(MemStorage::new()), Arc::new(MemStorage::new())];
    let store = Store::open(db.clone(), logs.clone(), opts.clone()).unwrap();
    {
        let mut tx = store.write().unwrap();
        for i in 0..ACCOUNTS {
            tx.put(&account(i), &encode_balance(START)).unwrap();
        }
        tx.commit().unwrap();
    }
    let total = START * u64::from(ACCOUNTS);
    let done = AtomicBool::new(false);
    let commits = AtomicU64::new(0);
    let conflicts = AtomicU64::new(0);
    let snapshots_checked = AtomicU64::new(0);

    std::thread::scope(|scope| {
        let writers: Vec<_> = (0..4u64)
            .map(|w| {
                let (store, commits, conflicts) = (&store, &commits, &conflicts);
                scope.spawn(move || {
                    let mut seed = w * 7919 + 1;
                    let mut rand = move || {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        seed
                    };
                    for _ in 0..300 {
                        let from = (rand() % u64::from(ACCOUNTS)) as u32;
                        let to = (from + 1 + (rand() % u64::from(ACCOUNTS - 1)) as u32) % ACCOUNTS;
                        loop {
                            let mut tx = store.write().unwrap();
                            let a = balance(&tx.get(&account(from)).unwrap().unwrap());
                            let b = balance(&tx.get(&account(to)).unwrap().unwrap());
                            let amount = rand() % (a + 1);
                            tx.put(&account(from), &encode_balance(a - amount)).unwrap();
                            tx.put(&account(to), &encode_balance(b + amount)).unwrap();
                            match tx.commit() {
                                Ok(_) => break,
                                Err(Error::Conflict) => {
                                    conflicts.fetch_add(1, Ordering::Relaxed);
                                }
                                Err(e) => panic!("commit failed: {e}"),
                            }
                        }
                        commits.fetch_add(1, Ordering::Relaxed);
                    }
                })
            })
            .collect();

        for reader in 0..3 {
            let (store, done, checked) = (&store, &done, &snapshots_checked);
            scope.spawn(move || {
                while !done.load(Ordering::Acquire) {
                    let r = store.read().unwrap();
                    // One reader streams slowly, so commits, folds and
                    // checkpoints happen between its chunks. Another streams
                    // in reverse.
                    let it = if reader == 1 {
                        r.iter_rev(Bound::Unbounded, Bound::Unbounded)
                    } else {
                        r.iter(Bound::Unbounded, Bound::Unbounded)
                    };
                    let range: Vec<_> = it
                        .enumerate()
                        .map(|(n, e)| {
                            if reader == 0 && n % 16 == 0 {
                                std::thread::yield_now();
                            }
                            e.unwrap()
                        })
                        .collect();
                    assert_eq!(range.len(), ACCOUNTS as usize);
                    let sum: u64 = range.iter().map(|e| balance(e.value())).sum();
                    assert_eq!(sum, total, "snapshot {} is torn", r.snapshot());
                    let sum: u64 = (0..ACCOUNTS)
                        .map(|i| balance(&r.get(&account(i)).unwrap().unwrap()))
                        .sum();
                    assert_eq!(sum, total, "snapshot {} changed while open", r.snapshot());
                    checked.fetch_add(1, Ordering::Relaxed);
                }
            });
        }

        {
            let (store, done) = (&store, &done);
            scope.spawn(move || {
                while !done.load(Ordering::Acquire) {
                    store.checkpoint().unwrap();
                    std::thread::yield_now();
                }
            });
        }

        for w in writers {
            w.join().unwrap();
        }
        done.store(true, Ordering::Release);
    });

    assert_eq!(commits.load(Ordering::Relaxed), 4 * 300);
    assert!(snapshots_checked.load(Ordering::Relaxed) > 0);
    assert_eq!(
        store.last_txn(),
        1 + 4 * 300,
        "one transaction per transfer"
    );
    assert_eq!(store.open_snapshots(), 0);
    store.tree().check().unwrap();

    drop(store); // without close: recovery replays the log
    let store = Store::open(db, logs, opts).unwrap();
    let sum: u64 = store
        .range(Bound::Unbounded, Bound::Unbounded)
        .unwrap()
        .iter()
        .map(|(_, v)| balance(v))
        .sum();
    assert_eq!(sum, total, "after recovery");
    store.close().unwrap();
}

#[test]
fn bank_transfers_full_durability() {
    bank(Durability::Full, 4096);
}

#[test]
fn bank_transfers_no_sync() {
    bank(Durability::NoSync, 4096);
}

#[test]
fn bank_transfers_without_checkpoints_by_size() {
    bank(Durability::NoSync, u64::MAX);
}
