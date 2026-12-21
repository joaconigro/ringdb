//! Where the benchmark workloads spend their time: counts each workload's
//! syncs, writes and reads (and the time they take) through a `Storage`
//! wrapper, and times the CPU work alone on memory storage.
//!
//! ```sh
//! cargo run --release --example io_profile          # every workload once
//! cargo run --release --example io_profile -- spin-scan
//! ```
//!
//! The `spin-*` modes loop one workload for a few seconds, for a sampling
//! profiler (on macOS: `sample <pid> 5 -file out.txt`). The numbers are the
//! ones behind "Where the time goes" in `docs/BENCHMARKS.md`; the workloads
//! match `benches/compare.rs` (16-byte keys, 100-byte values, 1 MiB values).

use std::ops::Bound;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use ringdb::storage::store::{Durability, Options, Store};
use ringdb::storage::vfs::{FileStorage, MemStorage, Storage};

/// Calls, bytes and time per kind of storage operation.
#[derive(Default)]
struct Counts {
    reads: AtomicU64,
    read_bytes: AtomicU64,
    read_ns: AtomicU64,
    writes: AtomicU64,
    write_bytes: AtomicU64,
    write_ns: AtomicU64,
    syncs: AtomicU64,
    sync_ns: AtomicU64,
}

#[derive(Clone, Copy)]
struct Snap([u64; 8]);

impl Counts {
    fn snap(&self) -> Snap {
        Snap(
            [
                &self.reads,
                &self.read_bytes,
                &self.read_ns,
                &self.writes,
                &self.write_bytes,
                &self.write_ns,
                &self.syncs,
                &self.sync_ns,
            ]
            .map(|c| c.load(Relaxed)),
        )
    }
}

/// The difference between two snapshots, as one line.
fn since(a: Snap, b: Snap) -> String {
    let d: Vec<u64> = (0..8).map(|i| b.0[i] - a.0[i]).collect();
    let ms = |ns: u64| ns as f64 / 1e6;
    format!(
        "reads {} ({} KiB, {:.2} ms), writes {} ({} KiB, {:.2} ms), syncs {} ({:.2} ms)",
        d[0],
        d[1] / 1024,
        ms(d[2]),
        d[3],
        d[4] / 1024,
        ms(d[5]),
        d[6],
        ms(d[7])
    )
}

/// A storage that counts what goes through it.
struct Counting<S> {
    inner: S,
    counts: Arc<Counts>,
}

fn timed<T>(calls: &AtomicU64, ns: &AtomicU64, op: impl FnOnce() -> T) -> T {
    calls.fetch_add(1, Relaxed);
    let start = Instant::now();
    let out = op();
    ns.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
    out
}

impl<S: Storage> Storage for Counting<S> {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> ringdb::Result<()> {
        let c = &self.counts;
        c.read_bytes.fetch_add(buf.len() as u64, Relaxed);
        timed(&c.reads, &c.read_ns, || self.inner.read_at(offset, buf))
    }
    fn write_at(&self, offset: u64, buf: &[u8]) -> ringdb::Result<()> {
        let c = &self.counts;
        c.write_bytes.fetch_add(buf.len() as u64, Relaxed);
        timed(&c.writes, &c.write_ns, || self.inner.write_at(offset, buf))
    }
    fn size(&self) -> ringdb::Result<u64> {
        self.inner.size()
    }
    fn set_size(&self, len: u64) -> ringdb::Result<()> {
        self.inner.set_size(len)
    }
    fn sync(&self) -> ringdb::Result<()> {
        let c = &self.counts;
        timed(&c.syncs, &c.sync_ns, || self.inner.sync())
    }
}

type Db = Store<Counting<FileStorage>, Counting<FileStorage>>;

/// An open store on files, with the counters of its database and log.
struct Probe {
    db: Db,
    data: Arc<Counts>,
    log: Arc<Counts>,
    _dir: TempDir,
}

impl Probe {
    fn open(cache_bytes: usize) -> Probe {
        let dir = TempDir::new();
        let data = Arc::new(Counts::default());
        let log = Arc::new(Counts::default());
        let file = |name: &str, counts: &Arc<Counts>| Counting {
            inner: FileStorage::open(dir.0.join(name)).unwrap(),
            counts: counts.clone(),
        };
        let options = Options {
            durability: Durability::NoSync,
            cache_pages: cache_bytes / 4096,
            // On the committing thread, so each phase's counts are its own.
            background_checkpoints: false,
            ..Options::default()
        };
        // The log's two segments share one set of counters.
        let logs = [file("db-log", &log), file("db-log2", &log)];
        let db = Store::open(file("db", &data), logs, options).unwrap();
        Probe {
            db,
            data,
            log,
            _dir: dir,
        }
    }

    fn snap(&self) -> (Snap, Snap) {
        (self.data.snap(), self.log.snap())
    }

    fn report(&self, what: &str, (d, l): (Snap, Snap)) {
        println!(
            "  {what}:\n    db  {}\n    log {}",
            since(d, self.data.snap()),
            since(l, self.log.snap())
        );
    }

    fn put_all<'a>(&self, pairs: impl IntoIterator<Item = &'a (Vec<u8>, Vec<u8>)>) {
        put_all(&self.db, pairs);
    }

    /// `PRELOAD` keys in ten transactions, checkpointed with `settle`.
    fn preloaded(cache_bytes: usize, settle: bool) -> Probe {
        let p = Probe::open(cache_bytes);
        let pairs: Vec<_> = (0..PRELOAD).map(|i| (key(i), value(i))).collect();
        for chunk in pairs.chunks(10_000) {
            p.put_all(chunk);
        }
        if settle {
            assert!(p.db.checkpoint().unwrap());
        }
        p
    }
}

fn put_all<'a, D: Storage, L: Storage + 'static>(
    db: &Store<D, L>,
    pairs: impl IntoIterator<Item = &'a (Vec<u8>, Vec<u8>)>,
) {
    let mut tx = db.write().unwrap();
    for (k, v) in pairs {
        tx.put(k, v).unwrap();
    }
    tx.commit().unwrap();
}

const PRELOAD: u64 = 100_000;
const CACHE_BYTES: usize = 64 << 20;
const COLD_CACHE_BYTES: usize = 256 << 10;

fn key(i: u64) -> Vec<u8> {
    format!("key{i:013}").into_bytes()
}

fn value(i: u64) -> Vec<u8> {
    let mut v = vec![(i % 251) as u8; 100];
    v[..8].copy_from_slice(&i.to_le_bytes());
    v
}

/// The same pseudo-random sequence as `benches/compare.rs`.
fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn random_pairs(n: u64) -> Vec<(Vec<u8>, Vec<u8>)> {
    (0..n)
        .map(|i| {
            let k = mix(i) % (n * 10);
            (key(k), value(k))
        })
        .collect()
}

fn big_value() -> Vec<u8> {
    (0..1u64 << 20).map(|i| mix(i) as u8).collect()
}

/// A fresh directory, removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Relaxed);
        let dir =
            std::env::temp_dir().join(format!("ringdb-io-profile-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn per(total: Duration, n: usize) -> f64 {
    total.as_secs_f64() / n as f64
}

/// Insert 10,000 pairs in one transaction, then checkpoint, on files.
fn insert_then_checkpoint() {
    println!("insert 10,000 pairs, then checkpoint (no sync)");
    let pairs = random_pairs(10_000);
    let rounds = 10;
    let (mut commit, mut checkpoint) = (Duration::ZERO, Duration::ZERO);
    for round in 0..rounds {
        let p = Probe::open(CACHE_BYTES);
        let before = p.snap();
        let t = Instant::now();
        p.put_all(&pairs);
        commit += t.elapsed();
        if round == rounds - 1 {
            p.report("commit", before);
        }
        let mid = p.snap();
        let t = Instant::now();
        assert!(p.db.checkpoint().unwrap());
        checkpoint += t.elapsed();
        if round == rounds - 1 {
            p.report("checkpoint", mid);
        }
    }
    println!(
        "  commit {:.2} ms, checkpoint {:.2} ms",
        per(commit, rounds) * 1e3,
        per(checkpoint, rounds) * 1e3
    );
}

/// The same on memory storage: CPU only, no system calls.
fn insert_then_checkpoint_in_memory(rounds: usize) {
    let pairs = random_pairs(10_000);
    let (mut commit, mut checkpoint) = (Duration::ZERO, Duration::ZERO);
    for _ in 0..rounds {
        let options = Options {
            durability: Durability::NoSync,
            cache_pages: CACHE_BYTES / 4096,
            background_checkpoints: false,
            ..Options::default()
        };
        let logs = [MemStorage::new(), MemStorage::new()];
        let db = Store::open(MemStorage::new(), logs, options).unwrap();
        let t = Instant::now();
        put_all(&db, &pairs);
        commit += t.elapsed();
        let t = Instant::now();
        assert!(db.checkpoint().unwrap());
        checkpoint += t.elapsed();
    }
    println!(
        "insert 10,000 pairs, then checkpoint, in memory (CPU only): commit {:.2} ms, checkpoint {:.2} ms",
        per(commit, rounds) * 1e3,
        per(checkpoint, rounds) * 1e3
    );
}

/// Puts and gets of 1 MiB values, over 64 keys.
fn large_values() {
    let big = big_value();
    let p = Probe::open(CACHE_BYTES);
    for k in 0..64 {
        p.put_all(&[(key(k), big.clone())]);
    }
    let n = 200;
    let before = p.snap();
    let t = Instant::now();
    for i in 0..n {
        let mut tx = p.db.write().unwrap();
        tx.put(&key(i % 64), &big).unwrap();
        tx.commit().unwrap();
    }
    println!(
        "put a 1 MiB value (no sync): {:.3} ms",
        per(t.elapsed(), n as usize) * 1e3
    );
    p.report(&format!("{n} puts"), before);

    assert!(p.db.checkpoint().unwrap());
    let n = 500;
    let before = p.snap();
    let t = Instant::now();
    for i in 0..n {
        assert_eq!(p.db.get(&key(i % 64)).unwrap().unwrap().len(), big.len());
    }
    println!(
        "get a 1 MiB value: {:.1} us",
        per(t.elapsed(), n as usize) * 1e6
    );
    p.report(&format!("{n} gets"), before);
}

/// Point reads and scans of 100 keys over `PRELOAD` keys.
fn reads(settle: bool, cache_bytes: usize) {
    let p = Probe::preloaded(cache_bytes, settle);
    println!(
        "reads ({} KiB cache, {}): {} transactions in the overlay",
        cache_bytes / 1024,
        if settle { "checkpointed" } else { "recent" },
        p.db.unfolded_txns()
    );
    let n = 200_000;
    let before = p.snap();
    let t = Instant::now();
    for i in 0..n {
        assert!(p.db.get(&key(mix(i) % PRELOAD)).unwrap().is_some());
    }
    println!("  get: {:.3} us", per(t.elapsed(), n as usize) * 1e6);
    p.report("gets", before);

    let n = 50_000;
    let before = p.snap();
    let t = Instant::now();
    let mut total = 0;
    for i in 0..n {
        total += scan_100(&p.db, i);
    }
    std::hint::black_box(total);
    println!("  scan 100: {:.2} us", per(t.elapsed(), n as usize) * 1e6);
    p.report("scans", before);
}

fn scan_100(db: &Db, i: u64) -> usize {
    let r = db.read().unwrap();
    r.iter(
        Bound::Included(&key(mix(i) % (PRELOAD - 100))),
        Bound::Unbounded,
    )
    .take(100)
    .map(|e| {
        let e = e.unwrap();
        e.key().len() + e.value().len()
    })
    .sum()
}

/// Checksum and copy speed, for comparison with the reads above.
fn crc_and_copy() {
    for size in [4096usize, 1 << 20] {
        let buf: Vec<u8> = (0..size).map(|i| mix(i as u64) as u8).collect();
        let n = (256 << 20) / size;
        let t = Instant::now();
        let mut x = 0;
        for _ in 0..n {
            x ^= crc32fast::hash(std::hint::black_box(&buf));
        }
        std::hint::black_box(x);
        let crc = (n * size) as f64 / t.elapsed().as_secs_f64() / 1e9;
        let mut dst = vec![0u8; size];
        let t = Instant::now();
        for _ in 0..n {
            dst.copy_from_slice(std::hint::black_box(&buf));
            std::hint::black_box(&dst);
        }
        let copy = (n * size) as f64 / t.elapsed().as_secs_f64() / 1e9;
        println!("{size} bytes: crc32 {crc:.1} GB/s, copy {copy:.1} GB/s");
    }
}

/// Runs `op` until `secs` seconds have passed.
fn spin(secs: u64, mut op: impl FnMut(u64)) {
    let end = Instant::now() + Duration::from_secs(secs);
    let mut i = 0;
    while Instant::now() < end {
        for _ in 0..100 {
            op(i);
            i += 1;
        }
    }
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_default();
    println!("pid {}", std::process::id());
    match mode.as_str() {
        "spin-scan" => {
            let p = Probe::preloaded(CACHE_BYTES, true);
            spin(12, |i| {
                std::hint::black_box(scan_100(&p.db, i));
            });
        }
        "spin-insert" => insert_then_checkpoint_in_memory(1000),
        "spin-get-big" => {
            let big = big_value();
            let p = Probe::open(CACHE_BYTES);
            for k in 0..64 {
                p.put_all(&[(key(k), big.clone())]);
            }
            assert!(p.db.checkpoint().unwrap());
            spin(12, |i| {
                std::hint::black_box(p.db.get(&key(i % 64)).unwrap());
            });
        }
        "" => {
            crc_and_copy();
            insert_then_checkpoint();
            insert_then_checkpoint_in_memory(20);
            large_values();
            reads(true, CACHE_BYTES);
            reads(true, COLD_CACHE_BYTES);
            reads(false, CACHE_BYTES);
        }
        other => {
            eprintln!("unknown mode {other:?}: use spin-scan, spin-insert or spin-get-big");
            std::process::exit(2);
        }
    }
}
