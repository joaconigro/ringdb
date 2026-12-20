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
      as both, and its point reads are the fastest of the three. Scans are
      4 times slower than redb's, and building the tree at checkpoints
      costs more than SQLite's inserts.
- [x] Scans copy less: a tree chunk holds its root-to-leaf path and a list
      of the items it yields, and copies an entry out only when the
      iterator takes it (values outside their nodes included, under an
      epoch pin). One descent per chunk instead of two. Overlay slices
      start at 16 keys and double up to 256. Scans of 100 keys: 11.8 →
      10.3 µs cached, 16.4 → 13.7 µs cold, and 56 → 21 µs for recent keys
      still in the overlay (`scan_100_of_100k_recent`).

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
- [ ] Deterministic simulation testing with injected crashes and disk faults
