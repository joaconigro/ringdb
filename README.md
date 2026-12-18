# pathdb

An embedded, single-file database in Rust that combines the flexibility of
NoSQL with the integrity of SQL. It has no tables and no query language:
everything is a path.

```
users/42/name          → "Ana"
users/42/address/city  → "Salta"
orders/7/customer      → @users/42   (a link, not a copy)
```

**Status:** early. The foundations (paths, key encoding, values) and the file
format (checksummed pages, crash-safe header) exist. The tree, log and
transactions come next.
See [docs/DESIGN.md](docs/DESIGN.md) for the architecture and
[docs/ROADMAP.md](docs/ROADMAP.md) for the plan.

## Development

```sh
cargo test
```
