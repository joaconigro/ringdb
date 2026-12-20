# Benchmarks

`benches/compare.rs` runs the same workloads on RingDB, SQLite (through
rusqlite, bundled) and redb, with criterion:

```sh
cargo bench --bench compare            # everything, about 6 minutes
cargo bench --bench compare -- scan    # groups whose name has "scan"
```

## Setup

- Each engine uses a file in a temporary directory and a 64 MiB cache.
  Keys are 16 bytes and values 100 bytes, except in the 1 MiB groups.
- **Durable** commits wait for a full sync: RingDB `Durability::Full`,
  SQLite in WAL mode with `synchronous=FULL` and `fullfsync=ON`, and redb
  `Durability::Immediate`. On macOS, Rust's syncs (which RingDB and redb
  use) are `F_FULLFSYNC`, and `fullfsync=ON` makes SQLite do the same.
- **No sync** commits never wait for a sync: RingDB `Durability::NoSync`,
  SQLite `synchronous=OFF`, and redb `Durability::None`. The guarantees
  differ: RingDB still syncs at checkpoints, so a crash loses recent
  commits but never corrupts the file, while SQLite with `synchronous=OFF`
  can corrupt its database on power loss.
- SQLite stores the pairs in a `WITHOUT ROWID` table, so its primary key
  B-tree holds them directly, as the other two do.
- The read groups preload 100,000 keys and then checkpoint (RingDB, and
  SQLite's WAL), so they read from each engine's tree. The `_cold` groups
  give each engine a 256 KiB cache instead (64 RingDB pages), so most
  reads miss it and read from the OS page cache.

## Results

Apple M2 (8 cores, 16 GB), APFS on the internal SSD, macOS 27.2, Rust
1.100, release build. Medians, from the run on 2026-12-19, except the scan
rows, from 2026-12-20 (`cargo bench --bench compare -- scan`):

| Workload | RingDB | SQLite | redb |
|---|---|---|---|
| Insert 10,000 pairs in one transaction | **3.6 ms** (2.8 M/s) | 8.5 ms (1.2 M/s) | 22.0 ms (0.45 M/s) |
| Same, then checkpoint | 20.3 ms (0.49 M/s) | **9.0 ms** (1.1 M/s) | 25.1 ms (0.40 M/s) |
| Commit 1 put, no sync | **5.8 µs** (173 k/s) | 11.0 µs (91 k/s) | 10.5 µs (95 k/s) |
| Commit 1 put, durable | 3.0 ms (332/s) | 2.8 ms (360/s) | 2.9 ms (339/s) |
| Get a random key of 100,000 | **0.63 µs** | 1.63 µs | 0.89 µs |
| Same, 256 KiB cache | **1.67 µs** | 2.48 µs | 3.61 µs |
| Scan 100 keys from a random one | 10.3 µs | 15.7 µs | **3.3 µs** |
| Same, 256 KiB cache | 13.7 µs | 18.5 µs | **11.7 µs** |
| Same, recent keys (before the checkpoint) | 20.6 µs | 15.8 µs | **3.3 µs** |
| Put a 1 MiB value, no sync | 4.6 ms (217 MiB/s) | 1.05 ms (957 MiB/s) | **0.60 ms** (1.6 GiB/s) |
| Get a 1 MiB value | 208 µs (4.7 GiB/s) | 992 µs (1.0 GiB/s) | **99 µs** (9.9 GiB/s) |

## What they show

- **Commits are RingDB's strength.** A commit appends one log record and
  inserts into the in-memory overlay. The tree work happens in batched
  folds and checkpoints, whose cost the single-put commit numbers include,
  amortized. RingDB is about twice as fast as SQLite and redb there.
- **Durable commits are bound by the sync**, about 3 ms for `F_FULLFSYNC`
  on this machine, for all three. Concurrent RingDB commits share syncs
  (group commit), which this single-threaded benchmark does not show.
- **Building the tree costs RingDB more than SQLite.** Timing the checkpoint
  too, the bulk insert takes 20 ms against SQLite's 9 ms. About 9 ms of
  that is three full syncs, which SQLite skips under `synchronous=OFF`; the
  rest is the tree.
- **Point reads are the fastest of the three**, hot or cold. Cached nodes
  are their pages, read in place: a read binary-searches each page on its
  path and copies out only the value. Reading nodes in place instead of
  decoding every page into keys and values halved cold point reads
  (3.4 → 1.7 µs) and made hot ones 15% faster.
- **Scans are 3 times slower than redb's** when cached (10.3 µs against
  3.3 µs), and faster than SQLite's. Reading in place cut them by 20% hot
  and 36% cold (16.9 → 13.5 µs, 29.4 → 18.9 µs), and lazy chunks by
  another 13 to 17% (11.8 → 10.3 µs, 16.4 → 13.7 µs, measured the same
  day): a chunk now holds its leaf's path and copies an entry only when
  the iterator takes it, and finds its leaf in one descent instead of
  two. What remains is mostly the API: RingDB's iterator returns owned
  keys and values, two allocations per entry, while redb's returns
  entries straight from its pages, and this benchmark doesn't copy them.
- **Scans of recent commits cost about twice as much.** Before the
  checkpoint, the 100,000 keys of ten large transactions are all in the
  overlay (a fold needs 256 transactions). Overlay entries sit behind its
  lock, so each chunk copies its slice of them, however few the iterator
  takes. Slices used to be 256 keys: 56 µs per 100 keys. They now start
  at 16 and double, so 100 keys copy 112 overlay entries: 20.6 µs.
- **Large values pay for checkpoints.** Every 4 MiB of log
  (`Options::checkpoint_bytes`) triggers a checkpoint, which copies the
  values into pages and syncs. Without checkpoints, 1 MiB puts run at
  about 4.5 GiB/s, and a checkpoint copies at about 2.6 GB/s in memory, so
  the syncs and the second write dominate. A larger `checkpoint_bytes`
  spreads them over more data.
