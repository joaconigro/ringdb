# Fuzz targets

Coverage-guided fuzzing with [cargo-fuzz](https://github.com/rust-fuzz/cargo-fuzz)
(libFuzzer). It needs a nightly toolchain:

```sh
rustup toolchain install nightly --profile minimal
cargo install cargo-fuzz
cd fuzz
cargo +nightly fuzz run db_file -- -max_total_time=300 -rss_limit_mb=2048
```

| Target | What it feeds | What must hold |
|---|---|---|
| `db_file` | a whole database file of 1 KiB pages | Opening and reading it every way (get, iterate both ways, range chunks, value cursors) never panics or loops. If `BeTree::check` finds it sound, it stays sound through writes, a commit and a reopen. |
| `log_file` | a log built from described records: transactions, blob records, transactions that commit a blob (with its checksum right or wrong), raw bytes | Recovery never panics, replays consecutive transactions, every replayed value reads back, and the log takes new records afterwards. |
| `node_page` | a tree node page payload | Decoding never panics, and a decoded node encodes back to itself. |
| `log_payload` | a log record payload | Decoding never panics. |

Pages and records carry checksums that random bytes almost never match, so
the harnesses (in `src/storage/fuzzing.rs`) recompute them, and the fuzzer
explores the structure behind them.

`corpus/<target>/seed` holds a real database, log, node and payload for
each target to start from. `cargo test --test fuzz_smoke -- --ignored`
regenerates them. `cargo test` runs the same harnesses on random and
mutated inputs on stable Rust (`tests/fuzz_smoke.rs`), so they stay
working between fuzzing runs.

When a target finds a crash, cargo-fuzz writes the input to
`artifacts/<target>/`. Replay it with `cargo +nightly fuzz run <target>
artifacts/<target>/<file>`, fix the bug, and add a regression test next to
the code it was in.

Bugs found so far:

- A damaged overflow chain named a page whose file offset overflowed
  (`PageIo::read_page`, `read_units`).
- A header with the last possible sequence number made the next commit
  overflow; such a header is now reported as corrupt.
