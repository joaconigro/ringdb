//! Storage core (milestone M1).
//!
//! - `vfs`: byte-level backends (file, memory).
//! - `faulty`: a fault-injecting backend for crash and error tests.
//! - `cache`: page cache with CLOCK eviction.
//! - `format`: single-file layout: versioned header, fixed-size pages, checksums.
//! - `log`: append-only log with group commit and crash recovery.
//! - `store`: transactions over the tree and the log, with recovery.
//! - `betree`: the Bε-tree (B-tree shape, buffered writes in internal nodes).
//! - `mvcc`: version overlay and snapshot registry for concurrent transactions.
//!
//! The storage layer only sees ordered byte keys (from `Path::encode`) and
//! byte values (from `Value::encode`). It knows nothing about paths, links or
//! indexes.

pub mod betree;
pub mod cache;
pub mod faulty;
pub mod format;
pub mod log;
pub mod mvcc;
pub mod store;
pub mod vfs;

/// A random 64-bit number, for database ids and log salts. Uses the standard
/// library's randomly seeded hasher, plus the clock, so there is no extra
/// dependency. Unpredictability is not needed, only uniqueness.
pub(crate) fn random_u64() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    h.write_u128(now.as_nanos());
    h.finish()
}
