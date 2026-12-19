//! Entry points for the fuzz targets in `fuzz/` (cargo-fuzz, nightly). The
//! stable test `tests/fuzz_smoke.rs` runs them on random and mutated inputs
//! too, so `cargo test` exercises them.
//!
//! Each takes arbitrary bytes and must never panic, hang, or allocate
//! without bound: damaged input may only produce errors. Pages and records
//! carry checksums that random bytes almost never match, so the harnesses
//! recompute them, and the fuzzer explores the structure behind them. Where
//! the input turns out to be sound, the harnesses also check that it stays
//! sound through writes and reopening.

use std::ops::Bound;
use std::sync::Arc;

use crate::storage::betree::BeTree;
use crate::storage::vfs::MemStorage;

/// Decodes a tree node from a page payload. A node that decodes must encode
/// back to the same node.
pub fn node_page(data: &[u8]) {
    crate::storage::betree::fuzz_node(data);
}

/// Decodes the payload of a log record.
pub fn log_payload(data: &[u8]) {
    crate::storage::log::fuzz_payload(data);
}

/// Builds a log from records and blobs described by `data`, opens it, and
/// checks what recovery replays (see `log::fuzz_log_file`).
pub fn log_file(data: &[u8]) {
    crate::storage::log::fuzz_log_file(data);
}

/// Opens `data` as a database file of 1 KiB pages, with its header fields
/// brought into range and every checksum recomputed. Reads it every way
/// the tree offers. If [`BeTree::check`] finds it sound, it must stay sound
/// through writes, a commit and a reopen.
pub fn db_file(data: &[u8]) {
    let mut file = data.to_vec();
    crate::storage::format::fuzz_fix_file(&mut file);
    let Ok(mut tree) = BeTree::open(MemStorage::from_vec(file)) else {
        return;
    };
    tree.set_cache_capacity(8);

    // Reads may fail on damaged pages, but never panic or loop.
    let mut keys: Vec<Vec<u8>> = vec![Vec::new(), b"k".to_vec(), vec![0xff; 8]];
    let all = Bound::Unbounded;
    for (n, entry) in tree.iter(all, all).enumerate() {
        match entry {
            Ok((k, _)) if n < 16 => keys.push(k),
            Ok(_) if n < 100_000 => {}
            _ => break,
        }
    }
    for entry in tree.iter_rev(all, all).take(100_000) {
        if entry.is_err() {
            break;
        }
    }
    let snapshot = Arc::new(tree.snapshot());
    for key in &keys {
        let _ = tree.get(key);
        let _ = tree.range(Bound::Excluded(key), all);
        let _ = tree.range_chunk_rev(all, Bound::Included(key));
        if let Ok(Some(mut cursor)) = snapshot.value(key) {
            let mut buf = vec![0u8; 700];
            let mut pos = 0;
            while let Ok(n) = cursor.read_at(pos, &mut buf) {
                if n == 0 {
                    break;
                }
                pos += n as u64;
            }
        }
    }
    drop(snapshot);

    if tree.check().is_err() {
        return;
    }
    // A sound tree stays sound through writes, small and large.
    for (i, key) in keys.iter().enumerate().take(8) {
        let result = if i % 3 == 2 {
            tree.delete(key)
        } else {
            let value = vec![i as u8; if i % 2 == 0 { 20 } else { 900 }];
            tree.put(&[key.as_slice(), b"/new"].concat(), &value)
        };
        if result.is_err() {
            return;
        }
    }
    if tree.commit().is_err() {
        return;
    }
    tree.check()
        .expect("a sound tree stays sound through a commit");
    let image = tree.pager().storage().to_vec();
    let reopened = BeTree::open(MemStorage::from_vec(image)).expect("a commit reopens");
    reopened
        .check()
        .expect("a sound tree stays sound through a reopen");
}
