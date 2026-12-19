//! Runs the fuzz harnesses (`ringdb::storage::fuzzing`) on stable Rust, so
//! `cargo test` exercises them: on random bytes, and on real database and
//! log images with random bytes changed. The real fuzzing runs the same
//! harnesses under cargo-fuzz (see `fuzz/README.md`), starting from the same
//! seeds: `cargo test --test fuzz_smoke -- --ignored` writes them to
//! `fuzz/corpus/`.

use proptest::prelude::*;
use ringdb::storage::betree::BeTree;
use ringdb::storage::format::MIN_PAGE_SIZE;
use ringdb::storage::fuzzing;
use ringdb::storage::vfs::MemStorage;

/// A real database file: several levels of nodes, buffered messages,
/// overflow chains, value tails in units, and a free list.
fn db_seed() -> Vec<u8> {
    let mut t = BeTree::create(MemStorage::new(), MIN_PAGE_SIZE).unwrap();
    for i in 0..150u32 {
        let len = match i % 10 {
            0 => 1500, // overflow page and tail
            1 => 400,  // tail only
            _ => 12,
        };
        t.put(format!("key/{i:04}").as_bytes(), &vec![i as u8; len])
            .unwrap();
        if i % 40 == 39 {
            t.commit().unwrap();
        }
    }
    for i in (0..150u32).step_by(7) {
        t.delete(format!("key/{i:04}").as_bytes()).unwrap();
    }
    t.commit().unwrap();
    t.check().unwrap();
    t.pager().storage().to_vec()
}

/// One operation of `fuzzing::log_file`'s input.
fn log_op(out: &mut Vec<u8>, op: u8, body: &[u8]) {
    out.push(op);
    out.extend((body.len() as u16).to_le_bytes());
    out.extend(body);
}

/// A record payload that puts `value` under `key`.
fn put_payload(key: &[u8], value: &[u8]) -> Vec<u8> {
    let mut p = Vec::new();
    p.extend(1u32.to_le_bytes());
    p.push(0);
    p.extend((key.len() as u32).to_le_bytes());
    p.extend(key);
    p.extend((value.len() as u32).to_le_bytes());
    p.extend(value);
    p
}

/// A log with transactions, blobs, a transaction that commits a blob, and
/// one that refers to a blob with the wrong checksum.
fn log_seed() -> Vec<u8> {
    let mut out = vec![0u8]; // flags: version 2, no checkpoint
    log_op(&mut out, 0, &put_payload(b"a", b"1"));
    log_op(&mut out, 1, &[7u8; 300]);
    log_op(&mut out, 2, &[]);
    log_op(&mut out, 0, &put_payload(b"b", b"2"));
    log_op(&mut out, 1, &[9u8; 50]);
    log_op(&mut out, 6, &[]); // the blob's checksum wrong
    log_op(&mut out, 0, &put_payload(b"c", b"3"));
    out
}

fn payload_seed() -> Vec<u8> {
    put_payload(b"key", b"value")
}

fn node_seed() -> Vec<u8> {
    // The root page of the database seed.
    let file = db_seed();
    let ps = MIN_PAGE_SIZE as usize;
    file[ps..2 * ps - 4].to_vec()
}

/// Changes bytes of `seed` at the given positions.
fn mutate(seed: &[u8], changes: &[(usize, u8)]) -> Vec<u8> {
    let mut out = seed.to_vec();
    if out.is_empty() {
        return out;
    }
    for &(at, byte) in changes {
        let n = out.len();
        out[at % n] ^= byte;
    }
    out
}

fn changes() -> impl Strategy<Value = Vec<(usize, u8)>> {
    prop::collection::vec((any::<usize>(), 1..=255u8), 1..8)
}

#[test]
fn seeds_pass_their_harness() {
    fuzzing::db_file(&db_seed());
    fuzzing::log_file(&log_seed());
    fuzzing::log_payload(&payload_seed());
    fuzzing::node_page(&node_seed());
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(300))]

    #[test]
    fn random_bytes_never_panic(data in prop::collection::vec(any::<u8>(), 0..3000)) {
        fuzzing::node_page(&data);
        fuzzing::log_payload(&data);
        fuzzing::log_file(&data);
        fuzzing::db_file(&data);
    }

    #[test]
    fn damaged_databases_never_panic(c in changes()) {
        fuzzing::db_file(&mutate(&db_seed(), &c));
    }

    #[test]
    fn damaged_logs_never_panic(c in changes()) {
        fuzzing::log_file(&mutate(&log_seed(), &c));
    }

    #[test]
    fn damaged_nodes_never_panic(c in changes()) {
        fuzzing::node_page(&mutate(&node_seed(), &c));
        fuzzing::log_payload(&mutate(&payload_seed(), &c));
    }
}

/// Writes the seeds to `fuzz/corpus/<target>/`, as the fuzzers' starting
/// corpus.
#[test]
#[ignore]
fn write_fuzz_seeds() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fuzz/corpus");
    for (target, seed) in [
        ("db_file", db_seed()),
        ("log_file", log_seed()),
        ("log_payload", payload_seed()),
        ("node_page", node_seed()),
    ] {
        let dir = root.join(target);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("seed"), seed).unwrap();
    }
}
