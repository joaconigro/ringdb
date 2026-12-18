# Roadmap

Each milestone ends with something usable. Testing is part of every item, not
a final step: the design's risks call for crash and fuzz testing from day one.

## M0: Foundations (done)

- [x] Project setup and design doc
- [x] Paths, path patterns and order-preserving key encoding (`src/path.rs`)
- [x] Value types and their storage encoding (`src/value.rs`)
- [x] Property tests for key ordering, ranges and canonical decoding
      (`tests/key_encoding.rs`, `proptest`)

## M1: Storage core (in progress)

- [x] Pluggable storage backends: file and memory (`src/storage/vfs.rs`).
      The WebAssembly build and fault injection both need this.
- [x] Exclusive file lock per open database (`FileStorage::open`)
- [x] Single-file format: double-slot header, pages, checksums
      (`src/storage/format.rs`)
- [ ] Fault-injecting backend (torn writes, failed syncs, crash points), used
      by the tests of every item below
- [ ] Free-page tracking, so copy-on-write pages can be reused
- [ ] Bε-tree: point get, put, delete, range scan (`src/storage/betree.rs`)
- [ ] Append-only log with group commit and crash recovery (`src/storage/log.rs`)
- [ ] MVCC snapshots and optimistic write transactions with write-write
      conflict checks (`src/storage/mvcc.rs`)
- [ ] Fuzz targets for page and log decoding (`cargo-fuzz`)
- [ ] Benchmarks against SQLite and redb (`criterion`)

## M2: Path model

- [ ] `put`/`get` of whole objects (explode and reassemble by prefix). This
      settles the open questions on replace vs merge and on values with
      children.
- [ ] Links, backlinks and `follow()`, plus the delete policy for link targets
- [ ] Order-preserving value encoding for index keys
- [ ] Indexes on path patterns, including unique indexes
- [ ] Constraints on path patterns (required, type)
- [ ] Opt-in serializable isolation (read-set validation)

## M3: Portability

- [ ] C ABI and header file
- [ ] Bindings for Python and Node
- [ ] WebAssembly build (memory and OPFS backends)

## M4: Hardening

- [ ] Encryption at rest (AES-GCM per page and per log record, new format
      version)
- [ ] Shared multi-process access (readers alongside a writer)
- [ ] Deterministic simulation testing with injected crashes and disk faults
