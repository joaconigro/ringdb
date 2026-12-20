# RingDB

*One RingDB to rule them all*

An embedded, single-file database in Rust that combines the flexibility of
NoSQL with the integrity of SQL. It has no tables and no query language:
everything is a path.

```
users/42/name          → "Ana"
users/42/address/city  → "Salta"
orders/7/customer      → @users/42   (a link, not a copy)
```

**Status:** early. The storage engine works: a crash-safe Bε-tree in one
file, a page cache, and a write-ahead log with atomic, durable transactions
and group commit, with MVCC: snapshot reads that never wait for writers,
and optimistic concurrent writers. Next come performance foundations
(roadmap M1.5), then the path model on top (objects, links, indexes), then
vector search.
See [docs/DESIGN.md](docs/DESIGN.md) for the architecture and
[docs/ROADMAP.md](docs/ROADMAP.md) for the plan.

## Development

```sh
cargo test                       # unit, model, crash and fuzz-smoke tests
cargo bench --bench compare      # against SQLite and redb (docs/BENCHMARKS.md)
cargo run --release --example io_profile   # syncs, writes and reads per workload
```

Fuzzing needs nightly and cargo-fuzz: see [fuzz/README.md](fuzz/README.md).
