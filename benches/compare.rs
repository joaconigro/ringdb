//! RingDB against SQLite and redb on the same workloads.
//!
//! ```sh
//! cargo bench --bench compare            # everything
//! cargo bench --bench compare -- get     # groups whose name has "get"
//! ```
//!
//! All three use a file in a temporary directory, a 64 MiB cache, 16-byte
//! keys and 100-byte values. Settings are matched as far as the engines
//! allow:
//!
//! - "durable" commits wait for a full sync: RingDB `Durability::Full`,
//!   SQLite in WAL mode with `synchronous=FULL` and `fullfsync=ON` (Rust's
//!   syncs use `F_FULLFSYNC` on macOS too), redb `Durability::Immediate`.
//! - "nosync" commits never wait for a sync: RingDB `Durability::NoSync`,
//!   SQLite `synchronous=OFF`, redb `Durability::None`.
//! - The `_cold` read groups use a 256 KiB cache, so most node reads miss
//!   it and go to the file (which the OS's file cache serves): they measure
//!   reading and decoding pages.
//! - SQLite stores keys and values in a `WITHOUT ROWID` table, so its
//!   primary key B-tree holds them directly, as the other two do.

use std::hint::black_box;
use std::ops::Bound;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use criterion::{BatchSize, Criterion, Throughput, criterion_group, criterion_main};
use redb::{ReadableDatabase, ReadableTable};
use ringdb::storage::store::{Durability, Options, Store};
use ringdb::storage::vfs::FileStorage;

const VALUE_LEN: usize = 100;
const CACHE_BYTES: usize = 64 << 20;
/// The cache of the cold read groups: far smaller than the 100,000 keys, so
/// most node reads miss it (and are served by the OS's file cache).
const COLD_CACHE_BYTES: usize = 256 << 10;
/// Keys preloaded for the read benchmarks.
const PRELOAD: u64 = 100_000;

fn key(i: u64) -> Vec<u8> {
    format!("key{i:013}").into_bytes()
}

fn value(i: u64) -> Vec<u8> {
    let mut v = vec![(i % 251) as u8; VALUE_LEN];
    v[..8].copy_from_slice(&i.to_le_bytes());
    v
}

/// A fixed pseudo-random sequence, the same for every engine.
fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A fresh directory, removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("ringdb-bench-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

trait Engine: Sized {
    const NAME: &'static str;
    fn open(dir: &Path, durable: bool) -> Self {
        Self::open_with(dir, durable, CACHE_BYTES)
    }
    fn open_with(dir: &Path, durable: bool, cache_bytes: usize) -> Self;
    /// Opens for reads of recent commits, without syncs: an engine that
    /// would move them out of its log in the background leaves them there.
    fn open_unsettled(dir: &Path, cache_bytes: usize) -> Self {
        Self::open_with(dir, false, cache_bytes)
    }
    /// Writes all pairs in one transaction.
    fn put_all(&self, pairs: &[(Vec<u8>, Vec<u8>)]);
    /// Passes the value of `key` to `f`, read in place where the engine
    /// allows it (copied out otherwise).
    fn get_with<R>(&self, key: &[u8], f: impl FnOnce(&[u8]) -> R) -> Option<R>;
    /// Reads `n` pairs from `start` on, and returns their total size.
    fn scan(&self, start: &[u8], n: usize) -> usize;
    /// Moves recent commits into the main structure: a checkpoint for the
    /// engines with a log.
    fn settle(&self) {}
}

// ---- RingDB ----

struct Ring(Store<FileStorage, FileStorage>);

impl Ring {
    fn open_options(dir: &Path, options: Options) -> Self {
        Ring(Store::open_path(dir.join("db.ringdb"), options).unwrap())
    }
}

impl Engine for Ring {
    const NAME: &'static str = "ringdb";

    fn open_with(dir: &Path, durable: bool, cache_bytes: usize) -> Self {
        let options = Options {
            durability: if durable {
                Durability::Full
            } else {
                Durability::NoSync
            },
            cache_pages: cache_bytes / 4096,
            ..Options::default()
        };
        Ring::open_options(dir, options)
    }

    /// Checkpoints on the committing thread: the thread would move the
    /// preloaded keys from the version overlay to the tree within a second.
    fn open_unsettled(dir: &Path, cache_bytes: usize) -> Self {
        let options = Options {
            durability: Durability::NoSync,
            cache_pages: cache_bytes / 4096,
            background_checkpoints: false,
            ..Options::default()
        };
        Ring::open_options(dir, options)
    }

    fn put_all(&self, pairs: &[(Vec<u8>, Vec<u8>)]) {
        let mut tx = self.0.write().unwrap();
        for (k, v) in pairs {
            tx.put(k, v).unwrap();
        }
        tx.commit().unwrap();
    }

    fn get_with<R>(&self, key: &[u8], f: impl FnOnce(&[u8]) -> R) -> Option<R> {
        self.0.get(key).unwrap().map(|v| f(&v))
    }

    fn settle(&self) {
        assert!(self.0.checkpoint().unwrap());
    }

    fn scan(&self, start: &[u8], n: usize) -> usize {
        let r = self.0.read().unwrap();
        r.iter(Bound::Included(start), Bound::Unbounded)
            .take(n)
            .map(|e| {
                let e = e.unwrap();
                black_box(e.key()).len() + black_box(e.value()).len()
            })
            .sum()
    }
}

// ---- SQLite ----

struct Sqlite(rusqlite::Connection);

impl Engine for Sqlite {
    const NAME: &'static str = "sqlite";

    fn open_with(dir: &Path, durable: bool, cache_bytes: usize) -> Self {
        let c = rusqlite::Connection::open(dir.join("db.sqlite")).unwrap();
        c.pragma_update(None, "journal_mode", "WAL").unwrap();
        c.pragma_update(None, "synchronous", if durable { "FULL" } else { "OFF" })
            .unwrap();
        c.pragma_update(None, "fullfsync", "ON").unwrap();
        c.pragma_update(None, "checkpoint_fullfsync", "ON").unwrap();
        c.pragma_update(None, "cache_size", -((cache_bytes / 1024) as i64))
            .unwrap();
        c.execute(
            "CREATE TABLE IF NOT EXISTS kv (k BLOB PRIMARY KEY, v BLOB NOT NULL) WITHOUT ROWID",
            [],
        )
        .unwrap();
        Sqlite(c)
    }

    fn put_all(&self, pairs: &[(Vec<u8>, Vec<u8>)]) {
        let tx = self.0.unchecked_transaction().unwrap();
        {
            let mut stmt = tx
                .prepare_cached("INSERT OR REPLACE INTO kv (k, v) VALUES (?1, ?2)")
                .unwrap();
            for (k, v) in pairs {
                stmt.execute((k, v)).unwrap();
            }
        }
        tx.commit().unwrap();
    }

    fn get_with<R>(&self, key: &[u8], f: impl FnOnce(&[u8]) -> R) -> Option<R> {
        let mut stmt = self
            .0
            .prepare_cached("SELECT v FROM kv WHERE k = ?1")
            .unwrap();
        let mut rows = stmt.query([key]).unwrap();
        rows.next()
            .unwrap()
            .map(|row| f(row.get_ref(0).unwrap().as_blob().unwrap()))
    }

    fn settle(&self) {
        self.0
            .query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(()))
            .unwrap();
    }

    fn scan(&self, start: &[u8], n: usize) -> usize {
        let mut stmt = self
            .0
            .prepare_cached("SELECT k, v FROM kv WHERE k >= ?1 ORDER BY k LIMIT ?2")
            .unwrap();
        let mut rows = stmt.query((start, n as i64)).unwrap();
        let mut total = 0;
        while let Some(row) = rows.next().unwrap() {
            let k = row.get_ref(0).unwrap().as_blob().unwrap();
            let v = row.get_ref(1).unwrap().as_blob().unwrap();
            total += black_box(k).len() + black_box(v).len();
        }
        total
    }
}

// ---- redb ----

const TABLE: redb::TableDefinition<&[u8], &[u8]> = redb::TableDefinition::new("kv");

struct Redb {
    db: redb::Database,
    durable: bool,
}

impl Engine for Redb {
    const NAME: &'static str = "redb";

    fn open_with(dir: &Path, durable: bool, cache_bytes: usize) -> Self {
        let db = redb::Builder::new()
            .set_cache_size(cache_bytes)
            .create(dir.join("db.redb"))
            .unwrap();
        Redb { db, durable }
    }

    fn put_all(&self, pairs: &[(Vec<u8>, Vec<u8>)]) {
        let mut tx = self.db.begin_write().unwrap();
        if !self.durable {
            tx.set_durability(redb::Durability::None).unwrap();
        }
        {
            let mut t = tx.open_table(TABLE).unwrap();
            for (k, v) in pairs {
                t.insert(k.as_slice(), v.as_slice()).unwrap();
            }
        }
        tx.commit().unwrap();
    }

    fn get_with<R>(&self, key: &[u8], f: impl FnOnce(&[u8]) -> R) -> Option<R> {
        let tx = self.db.begin_read().unwrap();
        let t = tx.open_table(TABLE).unwrap();
        t.get(key).unwrap().map(|v| f(v.value()))
    }

    fn scan(&self, start: &[u8], n: usize) -> usize {
        let tx = self.db.begin_read().unwrap();
        let t = tx.open_table(TABLE).unwrap();
        t.range(start..)
            .unwrap()
            .take(n)
            .map(|e| {
                let (k, v) = e.unwrap();
                black_box(k.value()).len() + black_box(v.value()).len()
            })
            .sum()
    }
}

// ---- workloads ----

/// One transaction of 10,000 puts in random key order, into an empty
/// database.
fn insert_batch<E: Engine>(c: &mut Criterion) {
    let n = 10_000u64;
    let pairs: Vec<_> = (0..n)
        .map(|i| {
            let k = mix(i) % (n * 10);
            (key(k), value(k))
        })
        .collect();
    let mut g = c.benchmark_group("insert_10k_in_one_txn");
    g.throughput(Throughput::Elements(n));
    g.bench_function(E::NAME, |b| {
        b.iter_batched(
            || {
                let dir = TempDir::new();
                let db = E::open(&dir.0, false);
                (dir, db)
            },
            |(dir, db)| {
                db.put_all(&pairs);
                (dir, db) // dropped outside the timing
            },
            BatchSize::PerIteration,
        )
    });
    g.finish();

    // RingDB's commit only logs the changes and keeps them in memory; the
    // tree is built when they are folded or checkpointed. This group times
    // that too. (RingDB's checkpoint syncs even without durability, to keep
    // the file consistent: once. SQLite's, under `synchronous=OFF`, does
    // not sync.)
    let mut g = c.benchmark_group("insert_10k_then_checkpoint");
    g.throughput(Throughput::Elements(n));
    g.bench_function(E::NAME, |b| {
        b.iter_batched(
            || {
                let dir = TempDir::new();
                let db = E::open(&dir.0, false);
                (dir, db)
            },
            |(dir, db)| {
                db.put_all(&pairs);
                db.settle();
                (dir, db)
            },
            BatchSize::PerIteration,
        )
    });
    g.finish();
}

/// One put per transaction, at random keys.
fn commits<E: Engine>(c: &mut Criterion, durable: bool) {
    let name = if durable {
        "commit_1_put_durable"
    } else {
        "commit_1_put_nosync"
    };
    let mut g = c.benchmark_group(name);
    g.throughput(Throughput::Elements(1));
    if durable {
        g.sample_size(10).measurement_time(Duration::from_secs(6));
    }
    g.bench_function(E::NAME, |b| {
        let dir = TempDir::new();
        let db = E::open(&dir.0, durable);
        let mut i = 0u64;
        b.iter_custom(|iters| {
            let start = Instant::now();
            for _ in 0..iters {
                let k = mix(i) % 1_000_000;
                db.put_all(&[(key(k), value(k))]);
                i += 1;
            }
            start.elapsed()
        });
    });
    g.finish();
}

/// `PRELOAD` keys in ten transactions. With `settle`, read from the trees,
/// not from RingDB's version overlay or SQLite's WAL. (Ten large
/// transactions are far fewer than RingDB folds into the tree at once, so
/// without it every key is still in RingDB's overlay.)
fn preloaded<E: Engine>(cache_bytes: usize, settle: bool) -> (TempDir, E) {
    let dir = TempDir::new();
    let db = if settle {
        E::open_with(&dir.0, false, cache_bytes)
    } else {
        E::open_unsettled(&dir.0, cache_bytes)
    };
    let pairs: Vec<_> = (0..PRELOAD).map(|i| (key(i), value(i))).collect();
    for chunk in pairs.chunks(10_000) {
        db.put_all(chunk);
    }
    if settle {
        db.settle();
    }
    (dir, db)
}

/// Point reads of random present keys, and scans from random keys, of
/// 100,000, with the 64 MiB cache (`cold`: with a 256 KiB one).
fn reads<E: Engine>(c: &mut Criterion, cold: bool) {
    let (cache, suffix) = if cold {
        (COLD_CACHE_BYTES, "_cold")
    } else {
        (CACHE_BYTES, "")
    };
    let (_dir, db) = preloaded::<E>(cache, true);
    let mut g = c.benchmark_group(format!("get_random_of_100k{suffix}"));
    g.throughput(Throughput::Elements(1));
    let mut i = 0u64;
    g.bench_function(E::NAME, |b| {
        b.iter(|| {
            i += 1;
            let v = db.get_with(&key(mix(i) % PRELOAD), |v| black_box(v).len());
            black_box(v.expect("present"))
        })
    });
    g.finish();

    let mut g = c.benchmark_group(format!("scan_100_of_100k{suffix}"));
    g.throughput(Throughput::Elements(100));
    g.bench_function(E::NAME, |b| {
        b.iter(|| {
            i += 1;
            black_box(db.scan(&key(mix(i) % (PRELOAD - 100)), 100))
        })
    });
    g.finish();
}

/// Scans of 100 keys from random ones, before the preloaded keys settle:
/// RingDB reads them from its version overlay, SQLite from its WAL.
fn recent_scans<E: Engine>(c: &mut Criterion) {
    let (_dir, db) = preloaded::<E>(CACHE_BYTES, false);
    let mut g = c.benchmark_group("scan_100_of_100k_recent");
    g.throughput(Throughput::Elements(100));
    let mut i = 0u64;
    g.bench_function(E::NAME, |b| {
        b.iter(|| {
            i += 1;
            black_box(db.scan(&key(mix(i) % (PRELOAD - 100)), 100))
        })
    });
    g.finish();
}

/// Writing a 1 MiB value in its own transaction, without syncs, and
/// reading it back whole.
fn large_values<E: Engine>(c: &mut Criterion) {
    let len = 1 << 20;
    let big: Vec<u8> = (0..len).map(|i| mix(i as u64) as u8).collect();
    let dir = TempDir::new();
    let db = E::open(&dir.0, false);
    for k in 0..64 {
        db.put_all(&[(key(k), big.clone())]);
    }
    let mut g = c.benchmark_group("put_1mib_value");
    g.throughput(Throughput::Bytes(len as u64));
    let mut i = 0u64;
    g.bench_function(E::NAME, |b| {
        b.iter(|| {
            i += 1;
            db.put_all(&[(key(i % 64), big.clone())]);
        })
    });
    g.finish();
    let mut g = c.benchmark_group("get_1mib_value");
    g.throughput(Throughput::Bytes(len as u64));
    g.bench_function(E::NAME, |b| {
        b.iter(|| {
            i += 1;
            black_box(
                db.get_with(&key(i % 64), |v| black_box(v).len())
                    .expect("present"),
            )
        })
    });
    g.finish();
}

fn all<E: Engine>(c: &mut Criterion) {
    insert_batch::<E>(c);
    commits::<E>(c, false);
    commits::<E>(c, true);
    reads::<E>(c, false);
    reads::<E>(c, true);
    recent_scans::<E>(c);
    large_values::<E>(c);
}

fn benches(c: &mut Criterion) {
    all::<Ring>(c);
    all::<Sqlite>(c);
    all::<Redb>(c);
}

criterion_group! {
    name = compare;
    config = Criterion::default()
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(3))
        .sample_size(20);
    targets = benches
}
criterion_main!(compare);
