# Roadmap

Each milestone ends with something usable. Testing is part of every item, not
a final step: the design's risks call for crash and fuzz testing from day one.

## M0: Foundations (done)

- [x] Project setup and design doc
- [x] Paths, path patterns and order-preserving key encoding (`src/path.rs`)
- [x] Value types and their storage encoding (`src/value.rs`)
- [x] Property tests for key ordering, ranges and canonical decoding
      (`tests/key_encoding.rs`, `proptest`)
- [x] Typed path segments (indexes and strings) with `%XX` escapes in text
- [x] Value types Timestamp, Date (`src/time.rs`), Decimal (`src/decimal.rs`)
      and Point (`src/geo.rs`)

## M1: Storage core (done)

- [x] Pluggable storage backends: file and memory (`src/storage/vfs.rs`).
      The WebAssembly build and fault injection both need this.
- [x] Exclusive file lock per open database (`FileStorage::open`)
- [x] Single-file format: double-slot header, pages, checksums
      (`src/storage/format.rs`)
- [x] Fault-injecting backend: lost, torn and reordered writes, failed
      syncs, crash points (`src/storage/faulty.rs`). The pager's crash-point
      sweep is in `tests/crash_pager.rs`. Every item below gets one too.
- [x] Free-page tracking, so copy-on-write pages can be reused: a free list
      stored as a copy-on-write page chain, with a crash sweep that checks
      for leaks (`src/storage/format.rs`, `tests/crash_pager.rs`)
- [x] Bε-tree: point get, put, delete, range scan, with an integrity checker
      (`src/storage/betree.rs`). Model-based property test in
      `tests/betree_model.rs`, crash sweep in `tests/crash_betree.rs`.
- [x] Page cache with CLOCK eviction (`src/storage/cache.rs`).
      Point reads went from about 41k/s to about 347k/s with the default
      1,024 pages, and about 1.36M/s when the whole tree fits.
- [x] Read nodes in place instead of decoding them (`PageNode` in
      `src/storage/betree.rs`). Against decoding, with a cache of 64 pages
      (`_cold` groups in `docs/BENCHMARKS.md`): point reads 3.4 → 1.7 µs,
      scans of 100 keys 29.4 → 18.9 µs. With the tree cached: point reads
      0.74 → 0.63 µs, scans 16.9 → 13.5 µs. Writes are unchanged.
- [x] Overflow pages for values over 1/4 page, up to 256 MiB
      (`src/storage/betree.rs`). Covered by the model test and the crash
      sweep. In memory: about 0.85 to 3.2 GB/s writes and 2.8 to 8.4 GB/s
      reads for 2 KB to 1 MB values.
- [x] Pack the tails of overflow values into shared pages: tails go into
      512-byte units of unit pages, in one or two runs, tracked by a
      copy-on-write unit table (format version 2). 2 KB values now take 1.06
      times their size instead of 2.06, 1.1 KB values 1.46 instead of 3.75
- [x] Streaming reads and writes of large values: values over 64 KiB go to
      the log as blob records when they are put (`WriteTx::put_from` takes a
      reader), and the record, overlay, tree and recovery hold references.
      Checkpoints copy them to pages a page at a time, and
      `ReadTx::get_reader` streams them back (`src/storage/blob.rs`). A
      64 MiB value peaks at about 1 MiB of heap on every path
      (`tests/large_values.rs`). The crash sweep and the MVCC model test
      cover blobs.
- [x] Streaming range iterator: `iter` on the tree, `ReadTx` and `WriteTx`,
      in chunks of one leaf (and at most 256 overlay keys), holding no lock
      between chunks. About 5M entries/s for a full scan in memory.
- [x] Reverse iteration: `iter_rev` on the tree, snapshots, `ReadTx` and
      `WriteTx`, in the same chunks as forward iteration, walking down from
      the leaf that holds the end of the range. Same speed as forward:
      about 6M entries/s for a full scan, 85k "seek and read 10"/s.
- [x] Merge underfull nodes after deletes: a flushed child under 1/4 page
      (leaves) or 1/8 page of pivots (internal) merges with a sibling.
      Deleting 95% of 20,000 keys now leaves 301 pages instead of 1,184.
- [x] Append-only log with group commit, durability modes, checkpoints and
      crash recovery (`src/storage/log.rs`, `src/storage/store.rs`). The
      crash sweep over both files is in `tests/crash_store.rs`.
- [x] MVCC: snapshot reads and optimistic write transactions with write-write
      conflict checks, over a version overlay folded into the tree
      (`src/storage/mvcc.rs`, `src/storage/store.rs`). Model test of snapshot
      isolation and threaded bank-transfer stress tests in `tests/mvcc.rs`.
- [x] Readers that never wait: persistent tree nodes shared through `Arc`, so
      folds and checkpoints build a new root while readers keep the old one.
      Freed pages wait in limbo until no snapshot can read them. Read p99
      under a busy writer went from 239 µs to 2 µs.
- [x] Cheaper folds: a fold applies its changes in one `BeTree::write_batch`
      instead of a put each, so commits without syncs are back to about
      240,000/s (from 155,000/s). Recovery replays in batches too: reopening
      with 100,000 logged transactions takes 150 ms instead of 360 ms.
- [x] A background timer for `Durability::Batched`: a thread per store syncs
      the log at most one interval after each commit, so the last commits
      are synced even when no further commit arrives. Commits no longer wait
      for syncs, and dropping the store syncs what is due
- [x] Fuzz targets for page and log decoding (`cargo-fuzz`, in `fuzz/`):
      whole database files, logs built from records and blobs, node pages
      and record payloads. The harnesses recompute checksums, so the fuzzer
      reaches the structure behind them, and check that a sound file stays
      sound through writes and reopening (`src/storage/fuzzing.rs`).
      `tests/fuzz_smoke.rs` runs them on stable. They found two overflows
      on damaged files (a page offset, the header sequence number), and
      tree descents now stop at 64 levels so a cycle cannot hang a read.
- [x] Benchmarks against SQLite and redb (`criterion`, `benches/compare.rs`,
      results in `docs/BENCHMARKS.md`). RingDB commits about twice as fast
      as both, and its point reads are the fastest of the three. Scans were
      4 times slower than redb's, and checkpoints, which sync four times,
      cost more than SQLite's unsynced inserts (see M1.5).
- [x] Scans copy less: a tree chunk holds its root-to-leaf path and a list
      of the items it yields, and copies an entry out only when the
      iterator takes it (values outside their nodes included, under an
      epoch pin). One descent per chunk instead of two. Overlay slices
      start at 16 keys and double up to 256. Scans of 100 keys: 11.8 →
      10.3 µs cached, 16.4 → 13.7 µs cold, and 56 → 21 µs for recent keys
      still in the overlay (`scan_100_of_100k_recent`).

## M1.5: Performance foundations

From the design review of 2026-12-20. `docs/BENCHMARKS.md` has where each
benchmark spends its time ("Where the time goes") and what these items
should bring ("Targets"); `docs/DESIGN.md` has the design behind them
("Performance plan"). The goal is first place on every benchmark row
except single-threaded durable commits, where every engine waits for one
disk flush and the best is a tie.

No item may weaken a guarantee: every page and value keeps a checksum
verified when it is read, writes stay copy-on-write, and there is no mmap.
The format changes ship together, as one version bump.

Suggested order: the first two items (small), then borrowed reads, before
M2 builds on the read API, then the format changes, then the rest.

### Commits and checkpoints

- [x] Checkpoints sync twice instead of four times: the database file's
      pages, then its header. The log is no longer synced before a
      checkpoint (except under `Durability::Full`, and there only for a
      commit whose sync is still running), nor after its reset. Recovery
      skips log records the tree already holds, and records from before a
      reset fail the new salt. With resets unsynced, two in a row could
      tear the only durable log header, so a reset never writes the slot
      known to be durable (`src/storage/log.rs`, "Resets"). The crash sweep
      in `tests/crash_store.rs` adds back-to-back checkpoints and 16-byte
      sectors, which tear a log header and catch a reset that ignores the
      durable slot; a test there checks the sync counts. On the profiler:
      log syncs per checkpoint 2 → 0, and none for 200 puts of 1 MiB
      (was 100). The four syncs took 11.8 of the 16.7 ms a checkpoint took
      on macOS after inserting 10,000 pairs; not re-measured there yet.
- [x] Write checkpoint pages in runs: one write call per run of
      consecutive pages, up to 1 MiB (`Pager::write_pages`). The tree
      encodes its nodes during the checkpoint and writes them all at the
      end, sorted by id; overflow chains are read into a buffer laid out as
      whole pages and written from it in place (`Pager::write_laid_out`),
      so a 64 MiB value still peaks at about 1.5 MiB of heap; the free list
      is written the same way. Allocation is unchanged (lowest free page
      first), which gives long runs in a growing file and after freeing
      whole chains. Page writes on the profiler: 284 → 3 for a checkpoint
      of 10,000 pairs, 51,862 → 854 for 200 puts of 1 MiB. On macOS one
      1 MiB write took 232 µs against 490 µs as 256 page writes; not
      re-measured there yet.
- [x] One sync per checkpoint, with a checksum-verified commit (what redb
      calls 1PC+C): the pager records an XXH3-128 hash of every page and
      unit run written, and a commit writes a manifest of the ones it keeps,
      then the header, then syncs once. Opening checks the newest commit
      against its manifest, falls back to the other header slot if anything
      is missing, and syncs. `CommitSyncs::Two` keeps the two-sync commit,
      with no manifest, for untrusted input. Format version 3 (`xxhash-rust`
      is a new dependency). The crash sweeps run both modes; without the
      check, or without the fallback, the pager, tree and store sweeps fail.
      Checkpoints: 2 syncs → 1, at about 0.07 ms more CPU for 10,000 pairs.
      Opening verifies only the newest commit, so it reads that commit's
      pages once (usually a small one, as `close` checkpoints last).
- [x] Fewer copies on commit. The overlay took about half the CPU of
      inserting 10,000 pairs and checkpointing them: cloning keys and values
      into it (and freeing the write set), then a lookup per key to collect
      and drain them at the fold. Now the commit moves its write set into
      the overlay, which keeps a key's single version inline and only a
      count per transaction. A sorted write set builds the map in one pass,
      or merges with it when large. Folds walk the map in key order and
      apply each key's state once; a fold of everything swaps the map out
      and frees it outside the lock. Folds also run once the overlay holds
      `FOLD_CHANGES` (65,536) changes, so large transactions cannot make it
      grow without bound. On Linux: 10,000 pairs in one transaction 3.47 →
      2.11 ms, and with a checkpoint 7.32 → 4.44 ms; single-put commits,
      point reads and recent scans unchanged. The fold still copies keys
      and values into the tree: readers may hold the versions it folds.
- [x] Background checkpoints on a second log segment, so commits never
      wait for one, with backpressure when checkpoints fall behind.

### Reads

- [x] Borrowed reads: `get` returns a guard over the cached page (or takes
      a closure), and iterators yield entries that borrow from the page
      instead of two new `Vec`s. Allocating and freeing those take about
      half of a hot scan. Settle this API before M2 builds on it; vector
      search needs it too.
- [x] An immutable overlay that read transactions hold, like RocksDB's
      memtables and "super version": a read captures the overlay and the
      published tree once, as one view, and reads it with no lock. The
      overlay is a persistent B+tree of version chains in layers, frozen at
      each fold; overlay reads borrow from their version, and only write
      transactions still hold back folds and checkpoints. A read
      transaction postpones only a log reset that would move large values
      it may read. Folds take 4,096 transactions now that readers never
      wait on them. On Linux, pinned to performance cores: recent-key
      scans 19.7 → 7.8 µs, gets −11%, single-put commits without syncs
      −15%; with a writer committing, gets 9 to 88% faster from 4 readers
      up, scans 2 to 5 times faster, and a reader held open no longer lets
      the overlay grow (990,000 unfolded transactions before, a few
      thousand at most now). Slower: a checkpoint of 10,000 pairs +5%,
      and single-put commits with the checkpoint thread, about 200,000/s
      against 290,000 to 460,000 before (durable ones +45% in criterion):
      the old checkpoints held the tree long enough that commits skipped
      their folds, batching tens of thousands at once. Not done: iterators
      keeping their root-to-leaf path from leaf to leaf.
- [ ] Folds off the commit path: with the overlay immutable, the
      checkpoint thread can fold (at checkpoints, and when the overlay
      reaches `FOLD_CHANGES`), so commits never pay for one, and in large
      batches. That would recover the commit rate above. Under heavy
      reads, publishing a view per commit also contends with readers
      taking it (about 165,000 commits/s with 4 readers, against 230,000
      alone).
- [ ] Point reads without locks. A `Store::get` took about seven lock
      operations: registering and dropping its snapshot, the overlay, the
      published tree, and the page cache once per level. The view from the
      item above leaves one read lock, held for a moment, and the page
      cache's; a sharded or lock-free page cache removes the rest. Reads
      from pages barely scale today: 0.92 → 1.0 million gets/s from 1 to 4
      threads with no writer.

### Large values

- [ ] Large values in contiguous page runs (extents), written once: stream
      a value into free pages of the database file when it is put, instead
      of into the log, and keep its run, length and checksum in the log
      record and the tree. Checkpoints stop copying values (a 1 MiB put
      now writes the value twice and spends 70% of its time in syncs),
      freeing a value needs no read (overwriting one now reads its whole
      chain to find its pages), and a read is one call into the caller's
      buffer: 69 µs for 1 MiB with its checksum, against 208 µs now as 257
      page reads. Format change.

### Format

- [ ] Prefix-compressed keys in pages, and truncated pivots: path keys
      share long prefixes, so pages hold more entries and scans read fewer
      of them.
- [ ] Room for the encryption and compression flags (M4), so they need no
      further format change.
- [ ] Choose the page size (4, 8 or 16 KiB) by measurement once keys are
      prefix-compressed. Larger pages help scans, inline values and
      vectors: a 384-dimension f32 vector takes 1.5 KiB, over the 1 KiB
      inline limit of 4 KiB pages.

### Reliability

- [ ] Bound memory and log growth. A write transaction left open holds
      back folds and checkpoints, so the overlay, the tree's in-memory nodes
      and the log grow without limit; a reader left open keeps its view in
      memory, and the log while it may read large values there. Add limits that slow writers down or return an
      error, and metrics (overlay size, log size, pinned blobs, checkpoint
      time).
- [ ] Online backup: pin a snapshot and stream its pages to a new file.
- [ ] Deterministic simulation testing with injected crashes and disk
      faults (moved up from M4): the items above add concurrency and
      recovery paths.

### Benchmarks

- [ ] Compare at equal safety: add SQLite with `synchronous=NORMAL`, which
      like RingDB without syncs can lose recent commits but never corrupts
      the file. The current SQLite setting (`OFF`) can corrupt the file on
      power loss, and in exchange syncs nothing, even at checkpoints.
- [ ] More workloads: concurrent durable commits (group commit), reads
      under a busy writer, a dataset larger than the cache, latency
      percentiles, and Linux runs.
- [x] Keep the review's I/O counter (`examples/io_profile.rs`): a
      `Storage` wrapper that counts each workload's syncs, writes and reads
      and the time they take, so every item above can show its effect.

## M2: Path model

- [ ] `put`/`get` of whole objects (explode and reassemble by prefix). This
      settles the open questions on replace vs merge and on values with
      children.
- [ ] Links, backlinks and `follow()`, plus the delete policy for link targets
- [ ] Order-preserving value encoding for index keys, ordered across types
      (Int, Float and Decimal by magnitude)
- [ ] JSON import and export (behind a `serde_json` feature): arrays as index
      segments, markers for empty `{}` and `[]`
- [ ] Parse ISO 8601 text into Timestamp and Date where a constraint declares
      the type
- [ ] Geo indexes on Point patterns via a space-filling curve (Hilbert or S2)
- [ ] Indexes on path patterns, including unique indexes
- [ ] Constraints on path patterns (required, type)
- [ ] Opt-in serializable isolation (read-set validation)

## M2.5: Vector search

Embeddings stored at paths, and a vector index whose entries are ordinary
keys in the same tree, written in the transaction that writes the vector:
the index is atomic with the data, matches each reader's snapshot, survives
crashes, and stays in the one file, WebAssembly included. It builds on
M1.5's borrowed reads and on M2's indexes and constraints. Design:
"Vectors" in `docs/DESIGN.md`.

- [ ] `Vector` value type: f32 first, then f16, int8 and bit vectors. A
      constraint fixes a pattern's dimensions
      (`docs/*/embedding: Vector(384)`).
- [ ] Distance kernels (cosine, dot product, L2, Hamming) using NEON, AVX2
      and WebAssembly SIMD, with a portable fallback.
- [ ] Vector index, phase 1: brute force over compact codes (1 bit or 1
      byte per dimension) kept in one key range, re-ranking the best
      candidates with the full vectors. `nearest(pattern, query, k)`
      returns paths and distances. A selective prefix or index filter runs
      first, and exact distances are computed on its matches.
- [ ] Phase 2: IVF. Centroids in memory, each cluster's codes in their own
      key range, and a query scans a few clusters. Centroids are retrained
      in the background into a new index that one transaction swaps in.
- [ ] Bulk loading, to index existing data quickly.
- [ ] Later, if workloads need it: a graph index for very high recall
      beyond about 10M vectors (libSQL keeps an LM-DiskANN graph in B-tree
      tables), and a full-text index kind for hybrid search.

## M3: Portability

- [ ] C ABI and header file
- [ ] Bindings for Python and Node
- [ ] WebAssembly build (memory and OPFS backends)

## M4: Hardening

- [ ] Give free pages at the end of the file back to the OS (truncate after
      the header that stops using them is durable), plus an explicit compact
- [ ] Encryption at rest (AES-GCM per page and per log record, new format
      version)
- [ ] Shared multi-process access (readers alongside a writer)
