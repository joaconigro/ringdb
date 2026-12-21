//! Storage core (milestone M1).
//!
//! - `vfs`: byte-level backends (file, memory).
//! - `blob`: large values passed around by reference.
//! - `bytes`: keys and values handed out by reads, borrowed where they can be.
//! - `faulty`: a fault-injecting backend for crash and error tests.
//! - `cache`: page cache with CLOCK eviction.
//! - `format`: single-file layout: versioned header, fixed-size pages, checksums.
//! - `log`: append-only log with group commit and crash recovery.
//! - `segments`: the log in two segments, so commits go on during checkpoints.
//! - `store`: transactions over the tree and the log, with recovery.
//! - `betree`: the Bε-tree (B-tree shape, buffered writes in internal nodes).
//! - `mvcc`: version overlay and snapshot registry for concurrent transactions.
//! - `pmap`: the persistent (copy-on-write) map the overlay is built on.
//! - `fuzzing`: entry points for the fuzz targets.
//!
//! The storage layer only sees ordered byte keys (from `Path::encode`) and
//! byte values (from `Value::encode`). It knows nothing about paths, links or
//! indexes.

pub mod betree;
pub mod blob;
pub mod bytes;
pub mod cache;
pub mod faulty;
pub mod format;
#[doc(hidden)]
pub mod fuzzing;
pub mod log;
pub mod mvcc;
pub mod pmap;
pub mod segments;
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

/// True if no key can lie within the bounds. `BTreeMap::range` panics on
/// inverted bounds and on two equal `Excluded` bounds, so check this first.
pub(crate) fn is_empty_range(start: std::ops::Bound<&[u8]>, end: std::ops::Bound<&[u8]>) -> bool {
    use std::ops::Bound::{Excluded, Included};
    match (start, end) {
        (Included(s), Included(e)) => s > e,
        (Included(s) | Excluded(s), Included(e) | Excluded(e)) => s >= e,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::is_empty_range;
    use std::ops::Bound::{Excluded, Included, Unbounded};

    #[test]
    fn empty_ranges() {
        let (a, b): (&[u8], &[u8]) = (b"a", b"b");
        assert!(!is_empty_range(Included(a), Included(a)));
        assert!(is_empty_range(Included(a), Excluded(a)));
        assert!(is_empty_range(Excluded(a), Included(a)));
        assert!(is_empty_range(Excluded(a), Excluded(a)));
        assert!(is_empty_range(Included(b), Included(a)));
        assert!(!is_empty_range(Excluded(a), Excluded(b)));
        assert!(!is_empty_range(Unbounded, Excluded(a)));
        assert!(!is_empty_range(Excluded(b), Unbounded));
    }
}
