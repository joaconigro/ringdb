//! Storage core (milestone M1).
//!
//! - `vfs`: byte-level backends (file, memory).
//! - `faulty`: a fault-injecting backend for crash and error tests.
//! - `cache`: page cache with CLOCK eviction.
//! - `format`: single-file layout: versioned header, fixed-size pages, checksums.
//! - `log` (todo): append-only log with group commit and crash recovery.
//! - `betree`: the Bε-tree (B-tree shape, buffered writes in internal nodes).
//! - `mvcc` (todo): snapshots for readers, optimistic transactions for writers.
//!
//! The storage layer only sees ordered byte keys (from `Path::encode`) and
//! byte values (from `Value::encode`). It knows nothing about paths, links or
//! indexes.

pub mod betree;
pub mod cache;
pub mod faulty;
pub mod format;
pub mod vfs;
