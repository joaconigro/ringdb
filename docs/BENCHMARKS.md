# Benchmarks

`benches/compare.rs` runs the same workloads on RingDB, SQLite (through
rusqlite, bundled) and redb, with criterion:

```sh
cargo bench --bench compare            # everything, about 6 minutes
cargo bench --bench compare -- scan    # groups whose name has "scan"
```

To compare two versions, run them back to back, and:

- **Build each in its own target directory**, and share criterion's
  output directory. Cargo treats the package built from two checkouts
  (say a `git worktree` of the old commit) as the same one: in a shared
  target directory, the second build reuses the first's library, and
  both runs measure the same code.
- **Pin the runs to performance cores** on a CPU that also has efficiency
  cores (Intel since the 12th generation, Apple silicon), or the
  scheduler's choice of core decides the result. On the Linux machine (an
  i9-12900K) the same scan takes 7.5 µs on a performance core and 11.1 µs
  on an efficiency core, and unpinned runs of the same binary differed by
  up to 2.3 times.

```sh
git worktree add ../ringdb-old <commit>
export CRITERION_HOME=/tmp/criterion
(cd ../ringdb-old && CARGO_TARGET_DIR=/tmp/target-old \
  taskset -c 2,4,6,8 cargo bench --bench compare -- ringdb --save-baseline old)
taskset -c 2,4,6,8 cargo bench --bench compare -- ringdb --baseline old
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
  can corrupt its database on power loss. SQLite with `synchronous=NORMAL`
  matches RingDB's guarantee; adding it is on the roadmap (M1.5).
- SQLite stores the pairs in a `WITHOUT ROWID` table, so its primary key
  B-tree holds them directly, as the other two do.
- RingDB checkpoints on a thread of its own (the default since M1.5),
  except in the recent-keys scan group: there the thread would move the
  preloaded keys to the tree within a second, and the group measures
  reads from the version overlay.
- The read groups preload 100,000 keys and then checkpoint (RingDB, and
  SQLite's WAL), so they read from each engine's tree. The `_cold` groups
  give each engine a 256 KiB cache instead (64 RingDB pages), so most
  reads miss it and read from the OS page cache.

## Results

Apple M2 (8 cores, 16 GB), APFS on the internal SSD, macOS 27.2, Rust
1.100, release build. Medians, from the run on 2026-12-19, except the scan
rows, from 2026-12-20 (`cargo bench --bench compare -- scan`):

| Workload | RingDB | SQLite | redb |
| --- | --- | --- | --- |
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
- **Checkpoints cost RingDB more than SQLite's unsynced inserts.** Timing
  the checkpoint too, the bulk insert takes 20 ms against SQLite's 9 ms.
  Most of the difference is syncs: a checkpoint synced four times (11.8 of
  its 16.7 ms, below), which SQLite skips under `synchronous=OFF`. It now
  syncs once, the database file only (M1.5; not re-measured here yet). Building
  the tree takes only about 2.6 ms of CPU.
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
  Allocating and freeing those take about half of a hot scan. Since M1.5
  entries borrow from the page instead, at the cost of a reference count
  each; every engine's benchmark now reads values in place where it can
  (`get_with`, and SQLite's borrowed columns). On Linux (i9-12900K, glibc,
  2026-12-21), where small allocations are cheap, that made scans of
  100-byte values 16% slower (6.05 → 7.01 µs, pinned to performance cores)
  and 1 MiB gets 6% faster; with 1,000-byte values a scan takes 16.5 µs
  borrowed against 26.2 µs copied. Not yet measured on the macOS
  machine.
- **Scans of recent commits cost about twice as much.** With
  checkpoints run by the committing thread, the ten large transactions
  that preload the 100,000 keys leave the last 20,000 keys in the overlay
  and the rest in a tree written by checkpoints but not settled. Overlay
  entries used to sit behind its lock, so each chunk copied its slice of
  them: 56 µs per 100 keys with 256-key slices, 20.6 µs with slices that
  start at 16 and double. Since M1.5 (immutable overlay) scans read the
  overlay in place, without a lock: on Linux, pinned, 19.7 → 7.8 µs, about
  what a scan of the settled tree takes.
- **Large values pay for checkpoints and page-sized I/O.** Every 4 MiB of
  log (`Options::checkpoint_bytes`) triggers a checkpoint, which copies the
  values into pages and syncs. With 1 MiB puts that is a checkpoint every
  4 puts, at four syncs each (one since M1.5): 70% of the time. Since
  M1.5 the checkpoint runs on its own thread, so a put waits for it only
  once the log reaches twice that size (on Linux, with syncs that cost
  nothing in `/tmp`: 670 → 567 µs per put). Each value is written twice
  (to the log, then to pages, one write call per page; per MiB since
  M1.5), and overwriting a
  value first reads its old chain of pages to find which ones to free. A
  larger `checkpoint_bytes` spreads the syncs over more data.
- **Large reads go a page at a time.** Getting a 1 MiB value takes 257
  read calls. One call for the whole value takes 61 µs, 69 µs with its
  checksum, against redb's 99 µs.

- **Readers no longer wait on writers (M1.5, immutable overlay).** A
  transaction reads the view it took when it began, with no lock.
  Measured on Linux on 2026-12-21, pinned to the 16 performance-core
  threads, with one thread committing single puts (no syncs) into 100,000
  keys while readers run for 3 s; old → new:

  | Readers | Gets/s | Scans of 100/s | Commits/s, gets running |
  | --- | --- | --- | --- |
  | 1 | 0.78 → 0.95 M | | 459 → 198 k |
  | 4 | 1.68 → 2.42 M | 0.13 → 0.28 M | 338 → 188 k |
  | 8 | 1.62 → 3.04 M | 0.21 → 0.44 M | 247 → 132 k |
  | 4, plus one reader held open | 1.71 → 2.58 M | 0.08 → 0.32 M | 255 → 173 k |

  The reader held open made the old overlay grow to 760,000 unfolded
  transactions in 3 s; it no longer holds folds back. Commits are slower
  with the checkpoint thread: the old checkpoints held the tree long
  enough that commits skipped their folds, folding tens of thousands of
  transactions at once at the next checkpoint, which costs far less per
  commit. Without the thread (or without checkpoints) commits got 20 to
  140% faster, as folds now take 4,096 transactions instead of 256. In
  the single-threaded criterion groups (pinned, back to back): recent-key
  scans 19.7 → 7.8 µs, gets −11%, single-put commits without syncs −15%,
  scans −3%; a checkpoint of 10,000 pairs +5%, and single-put durable
  commits +45% (3.1 → 4.5 µs on `/tmp`), the batching effect above in a
  benchmark whose database keeps growing. 1 MiB values moved by 2 to 3%.
- **A thread of its own costs single-threaded bulk inserts about 10%.**
  Measured on Linux on 2026-12-21: inserting 10,000 pairs in one
  transaction went from 2.05 to 2.28 ms with the checkpoint thread, which
  sits idle during it. An idle thread of any kind costs the same: glibc's
  allocator takes a faster path while a process has a single thread, and
  RingDB's commit allocates each key and value. Single-put commits got
  faster (no sync: 4.6 → 3.3 µs; durable, on `/tmp`: 7.0 → 2.4 µs), as
  they no longer pay for checkpoints.

## Where the time goes

Measured on 2026-12-20 for the design review behind roadmap M1.5, on the
machine above, with `examples/io_profile.rs`
(`cargo run --release --example io_profile`). It wraps `FileStorage` in a
`Storage` that counts calls, bytes and the time each call takes, and runs
each workload on its own. CPU shares come from macOS `sample` on its
`spin-*` modes, which loop one workload. The CPU split of the insert runs on
`MemStorage`, so it has no system calls.
Times differ a little from the criterion medians above.

| Workload | Time | Where it goes |
| --- | --- | --- |
| Insert 10,000 pairs, then checkpoint (no sync) | 5.0 ms commit, 16.7 ms checkpoint | Checkpoint: four syncs 11.8 ms (data file 6.7, log 5.1), 284 page writes 1.8 ms, about 2.6 ms of CPU. Of the CPU of commit and checkpoint together, about 60% moves keys through the write set, the overlay and the fold; building pages is under 10% (M1.5 cut that: 7.3 → 4.4 ms on Linux for the whole insert and checkpoint). |
| Put a 1 MiB value, no sync | 4.6 ms | Syncs 70% (one checkpoint every 4 puts, four syncs each). 259 page writes per put, 0.66 ms. Reading the old value's 256 pages to free them, 0.19 ms. |
| Get a 1 MiB value | 232 µs | 257 read calls, 160 µs. |
| Scan 100 keys, cached | 9.4 µs | About half is allocating and freeing the returned keys and values; the rest finds leaves, merges and compares keys. |
| Same, 256 KiB cache | 13.4 µs | 4.2 page reads per scan, 0.53 µs each. |
| Get a random key, cached | 0.61 µs | No I/O. Reading the code: about seven lock operations per read (the snapshot registry twice, the overlay, the published tree, the page cache once per level). |

Other measurements on this machine: crc32fast checksums 35 to 48 GB/s (not
a bottleneck), one `F_FULLFSYNC` about 3.4 ms, and 1 MiB written in one call
232 µs against 490 µs as 256 page-sized calls.

## Targets

What the M1.5 items should bring, row by row. Each estimate adds up the
measured parts above that an item removes or keeps; none comes from a
prototype. Single-threaded durable commits are the one row no design can
win: every engine waits for one disk flush.

| Workload | RingDB now | Fastest now | M1.5 items | Estimate |
| --- | --- | --- | --- | --- |
| Insert 10,000 pairs in one transaction | 3.6 ms | RingDB | Fewer copies on commit | ~3 ms |
| Same, then checkpoint | 20.3 ms | SQLite 9.0 ms, with no syncs | One sync per checkpoint, pages written in runs, fewer copies | ~9 ms: even with SQLite at `OFF`, and ahead at equal safety (to be measured with `NORMAL`) |
| Commit 1 put, no sync | 5.8 µs | RingDB | | Same |
| Commit 1 put, durable | 3.0 ms | SQLite 2.8 ms | A concurrent benchmark | A tie alone; ahead with concurrent writers (group commit) |
| Get a random key of 100,000 | 0.63 µs | RingDB | Point reads without locks, borrowed reads | ~0.45 µs |
| Same, 256 KiB cache | 1.67 µs | RingDB | Same, and prefix-compressed keys | Faster |
| Scan 100 keys from a random one | 10.3 µs | redb 3.3 µs | Borrowed reads, an immutable overlay (the path kept from leaf to leaf) | ~4 µs: close to redb, not sure to pass it |
| Same, 256 KiB cache | 13.7 µs | redb 11.7 µs | Borrowed reads, prefix-compressed keys | ~9 µs |
| Same, recent keys | 20.6 µs | redb 3.3 µs | An immutable overlay, borrowed reads | ~4 to 5 µs |
| Put a 1 MiB value, no sync | 4.6 ms | redb 0.60 ms | Extents written once, fewer syncs | ~0.3 ms |
| Get a 1 MiB value | 208 µs | redb 99 µs | Extents (one read call) | ~70 µs |
