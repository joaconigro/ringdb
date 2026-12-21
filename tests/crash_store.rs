//! Crash tests for the storage engine (tree + log). The database file and
//! the log live on one simulated disk, so one crash hits both. Every
//! recovery must land on a whole transaction:
//!
//! - under `Full` durability, the last acknowledged one or the one in flight;
//! - under `NoSync`, any one from the last durable to the last attempted.
//!
//! Checkpoints sync the database file only: the log is not synced before
//! one, nor after its reset. Under `NoSync` nothing syncs the log at all, so
//! resets follow each other with no sync between them. The sweeps with
//! explicit checkpoints add back-to-back ones, with no commit between them.

use std::collections::BTreeMap;
use std::ops::Bound;
use std::sync::Arc;

use ringdb::storage::faulty::{CrashMode, FaultyStorage};
use ringdb::storage::format::{CommitSyncs, MIN_PAGE_SIZE};
use ringdb::storage::store::{Durability, Options, Store};

type Model = BTreeMap<Vec<u8>, Vec<u8>>;

const TXNS: u64 = 60;

fn options(durability: Durability, commit_syncs: CommitSyncs) -> Options {
    Options {
        durability,
        commit_syncs,
        // Small, so the workload checkpoints several times.
        checkpoint_bytes: 1500,
        page_size: MIN_PAGE_SIZE,
        // Low, so the large values below are blob records in the log.
        blob_threshold: 150,
        ..Options::default()
    }
}

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The changes of transaction `n`: one to six puts or deletes. One value
/// in seven is large: a blob in the log, then overflow pages.
fn changes(n: u64) -> Vec<(Vec<u8>, Option<Vec<u8>>)> {
    let r = mix(n);
    (0..1 + r % 6)
        .map(|i| {
            let r = mix(n << 8 | i);
            let key = format!("users/{}/field", r % 300).into_bytes();
            let len = if r.is_multiple_of(7) {
                200 + (r >> 20) as usize % 1200
            } else {
                (r >> 20) as usize % 50
            };
            let value = (!r.is_multiple_of(5))
                .then(|| (0..len).map(|j| (n as u8).wrapping_add(j as u8)).collect());
            (key, value)
        })
        .collect()
}

struct Run {
    /// The model after each transaction (index 0: empty).
    models: Vec<Model>,
    /// The last transaction whose commit returned `Ok`.
    acked: u64,
    /// The last transaction attempted (acked, or acked + 1 if one failed).
    attempted: u64,
    /// The highest `durable_txn` the store reported.
    durable: u64,
}

/// How a workload checkpoints, besides when the log reaches
/// `checkpoint_bytes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Checkpoints {
    BySize,
    /// Twice in a row after every fourth transaction.
    Explicit,
}

fn workload(
    db: &FaultyStorage,
    log: &Arc<FaultyStorage>,
    durability: Durability,
    syncs: CommitSyncs,
    checkpoints: Checkpoints,
) -> Run {
    let mut run = Run {
        models: vec![Model::new()],
        acked: 0,
        attempted: 0,
        durable: 0,
    };
    let Ok(store) = Store::open(db, log.clone(), options(durability, syncs)) else {
        return run; // crashed while creating the database
    };
    for n in 1..=TXNS {
        let mut model = run.models[n as usize - 1].clone();
        for (k, v) in changes(n) {
            match &v {
                Some(v) => model.insert(k, v.clone()),
                None => model.remove(&k),
            };
        }
        run.models.push(model);
        run.attempted = n;
        let Ok(mut tx) = store.write() else { break };
        // A large value is written to the log by `put`, which can fail too.
        let mut failed = false;
        for (k, v) in changes(n) {
            match v {
                Some(v) => failed |= tx.put(&k, &v).is_err(),
                None => tx.delete(&k),
            }
        }
        if failed || tx.commit().is_err() {
            break;
        }
        run.acked = n;
        run.durable = run.durable.max(store.durable_txn());
        if checkpoints == Checkpoints::Explicit && n % 4 == 0 {
            if store.checkpoint().is_err() || store.checkpoint().is_err() {
                break;
            }
            run.durable = run.durable.max(store.durable_txn());
        }
    }
    run
}

fn check_recovery(
    db_image: Vec<u8>,
    log_image: Vec<u8>,
    run: &Run,
    durability: Durability,
    syncs: CommitSyncs,
    what: &str,
) {
    let db = FaultyStorage::from_vec(db_image);
    let log = Arc::new(db.on_same_disk_with(log_image));
    let opts = options(durability, syncs);
    let store = match Store::open(&db, log.clone(), opts.clone()) {
        Ok(store) => store,
        // A crash while creating the database may leave no database at all.
        Err(_) if run.acked == 0 && run.durable == 0 => return,
        Err(e) => panic!("{what}: recovery failed: {e}"),
    };
    let k = store.last_txn();
    let low = match durability {
        Durability::Full => run.acked,
        _ => run.durable,
    };
    assert!(
        (low..=run.attempted).contains(&k),
        "{what}: recovered transaction {k}, expected {low}..={}",
        run.attempted
    );
    let all = store.range(Bound::Unbounded, Bound::Unbounded).unwrap();
    let expected: Vec<_> = run.models[k as usize]
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    assert!(
        all == expected,
        "{what}: contents differ from transaction {k}"
    );
    let stats = store
        .tree()
        .check()
        .unwrap_or_else(|e| panic!("{what}: invariants broken: {e}"));
    {
        // Holding the tree guard while committing would deadlock with the
        // fold, so scope it.
        let tree = store.tree();
        let p = tree.pager();
        assert_eq!(
            p.page_count() as usize,
            1 + stats.pages + p.free_page_count() + p.meta_page_count(),
            "{what}: pages leaked"
        );
    }

    // The recovered store keeps working, and survives another reopen.
    let mut tx = store.write().unwrap();
    tx.put(b"after/recovery", b"ok").unwrap();
    let txn = tx.commit().unwrap();
    assert_eq!(txn, k + 1, "{what}: numbering continues");
    store.sync().unwrap();
    drop(store);
    let store = Store::open(&db, log, opts).unwrap();
    assert_eq!(store.last_txn(), k + 1, "{what}");
    assert_eq!(
        store.get(b"after/recovery").unwrap(),
        Some(b"ok".to_vec()),
        "{what}"
    );
}

fn sweep(durability: Durability, syncs: CommitSyncs, checkpoints: Checkpoints) {
    let total_ops = {
        let db = FaultyStorage::new();
        let log = Arc::new(db.on_same_disk());
        let run = workload(&db, &log, durability, syncs, checkpoints);
        assert_eq!(run.acked, TXNS);
        db.ops()
    };
    // 16-byte sectors can tear a log header (its 48 bytes fit in one sector
    // of 64), which matters when resets follow each other unsynced.
    for sector in [512, 64, 16] {
        for k in 0..=total_ops {
            let db = FaultyStorage::new().with_sector_size(sector);
            let log = Arc::new(db.on_same_disk());
            db.crash_after(k);
            let run = workload(&db, &log, durability, syncs, checkpoints);
            let modes = [
                (CrashMode::LoseUnsynced, CrashMode::LoseUnsynced),
                (CrashMode::KeepUnsynced, CrashMode::KeepUnsynced),
                (CrashMode::KeepUnsynced, CrashMode::LoseUnsynced),
                (CrashMode::LoseUnsynced, CrashMode::KeepUnsynced),
            ]
            .into_iter()
            .chain((0..6).map(|s| (CrashMode::Random(s), CrashMode::Random(s + 1000))));
            for (db_mode, log_mode) in modes {
                let what = format!(
                    "{durability:?}, {syncs:?}, {checkpoints:?}, sector {sector}, crash after op {k}, db {db_mode:?}, log {log_mode:?}"
                );
                check_recovery(
                    db.crash_image(db_mode),
                    log.crash_image(log_mode),
                    &run,
                    durability,
                    syncs,
                    &what,
                );
            }
        }
    }
}

#[test]
fn full_durability_keeps_every_acknowledged_commit() {
    sweep(Durability::Full, CommitSyncs::One, Checkpoints::BySize);
}

#[test]
fn no_sync_still_recovers_whole_transactions() {
    sweep(Durability::NoSync, CommitSyncs::One, Checkpoints::BySize);
}

#[test]
fn full_durability_survives_back_to_back_checkpoints() {
    sweep(Durability::Full, CommitSyncs::One, Checkpoints::Explicit);
}

#[test]
fn no_sync_survives_back_to_back_checkpoints() {
    sweep(Durability::NoSync, CommitSyncs::One, Checkpoints::Explicit);
}

#[test]
fn two_sync_commits_keep_every_acknowledged_commit() {
    sweep(Durability::Full, CommitSyncs::Two, Checkpoints::Explicit);
}

/// A checkpoint syncs the database file once (twice with two-sync commits:
/// its pages, then its header) and the log never, whatever the durability.
#[test]
fn checkpoints_sync_only_the_database_file() {
    let cases = [
        (Durability::Full, CommitSyncs::One, 1),
        (Durability::NoSync, CommitSyncs::One, 1),
        (Durability::Full, CommitSyncs::Two, 2),
        (Durability::NoSync, CommitSyncs::Two, 2),
    ];
    for (durability, syncs, expected) in cases {
        let db = FaultyStorage::new();
        let log = Arc::new(db.on_same_disk());
        let store = Store::open(&db, log.clone(), options(durability, syncs)).unwrap();
        for round in 0..3 {
            let mut tx = store.write().unwrap();
            tx.put(format!("k{round}").as_bytes(), b"v").unwrap();
            tx.commit().unwrap();
            for _ in 0..2 {
                let (db_syncs, log_syncs) = (db.syncs(), log.syncs());
                assert!(store.checkpoint().unwrap());
                let what = format!("{durability:?}, {syncs:?}");
                assert_eq!(db.syncs() - db_syncs, expected, "{what}: database syncs");
                assert_eq!(log.syncs() - log_syncs, 0, "{what}: log syncs");
            }
        }
    }
}
