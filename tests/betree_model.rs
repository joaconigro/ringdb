//! Model-based property tests for the Bε-tree: random operations run against
//! the tree and a `BTreeMap`, which must always agree.

use std::collections::BTreeMap;
use std::ops::Bound;

use pathdb::storage::betree::{BeTree, DEFAULT_CACHE_PAGES};
use pathdb::storage::format::MIN_PAGE_SIZE;
use pathdb::storage::vfs::MemStorage;
use proptest::prelude::*;

#[derive(Debug, Clone)]
enum Op {
    Put(u16, usize),
    Delete(u16),
    /// Puts many consecutive keys at once, to force deep trees quickly.
    Bulk(u16, u16),
    Range(u16, u16),
    Commit,
    Rollback,
    Reopen,
}

fn key(k: u16) -> Vec<u8> {
    // Variable-length keys with shared prefixes, like encoded paths.
    format!("users/{k}/name").into_bytes()
}

fn value(k: u16, len: usize) -> Vec<u8> {
    (0..len).map(|i| (k as usize + i) as u8).collect()
}

fn op() -> impl Strategy<Value = Op> {
    let k = 0..600u16;
    prop_oneof![
        30 => (k.clone(), 0..200usize).prop_map(|(k, l)| Op::Put(k, l)),
        15 => k.clone().prop_map(Op::Delete),
        3 => (k.clone(), 1..300u16).prop_map(|(k, n)| Op::Bulk(k, n)),
        5 => (k.clone(), k).prop_map(|(a, b)| Op::Range(a, b)),
        4 => Just(Op::Commit),
        2 => Just(Op::Rollback),
        2 => Just(Op::Reopen),
    ]
}

fn assert_agrees(t: &BeTree<MemStorage>, model: &BTreeMap<Vec<u8>, Vec<u8>>) {
    let stats = t.check().expect("tree invariants");
    let all = t.range(Bound::Unbounded, Bound::Unbounded).unwrap();
    let expected: Vec<_> = model.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    assert_eq!(all, expected, "full scan disagrees with the model");
    let p = t.pager();
    assert_eq!(
        p.page_count() as usize,
        1 + stats.pages + p.free_page_count() + p.freelist_page_count(),
        "pages leaked: {stats:?}"
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// `cache` covers a disabled cache, constant eviction, and a cache large
    /// enough to hold the whole tree, so a stale entry would show up.
    #[test]
    fn agrees_with_a_btreemap(
        ops in prop::collection::vec(op(), 1..120),
        cache in prop_oneof![Just(0), Just(3), Just(16), Just(DEFAULT_CACHE_PAGES)],
    ) {
        let mut t = BeTree::create(MemStorage::new(), MIN_PAGE_SIZE).unwrap();
        t.set_cache_capacity(cache);
        let mut model = BTreeMap::new();
        let mut committed = BTreeMap::new();

        for op in ops {
            match op {
                Op::Put(k, len) => {
                    t.put(&key(k), &value(k, len)).unwrap();
                    model.insert(key(k), value(k, len));
                }
                Op::Delete(k) => {
                    t.delete(&key(k)).unwrap();
                    model.remove(&key(k));
                }
                Op::Bulk(start, n) => {
                    for k in start..start.saturating_add(n) {
                        t.put(&key(k), &value(k, 16)).unwrap();
                        model.insert(key(k), value(k, 16));
                    }
                }
                Op::Range(a, b) => {
                    let (a, b) = (key(a), key(b));
                    let got = t.range(Bound::Included(&a), Bound::Excluded(&b)).unwrap();
                    let want: Vec<_> = if a < b {
                        model.range(a.clone()..b.clone()).map(|(k, v)| (k.clone(), v.clone())).collect()
                    } else {
                        Vec::new()
                    };
                    prop_assert_eq!(got, want);
                    let got = t.range(Bound::Excluded(&a), Bound::Included(&b)).unwrap();
                    let want: Vec<_> = model
                        .iter()
                        .filter(|(k, _)| **k > a && **k <= b)
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect();
                    prop_assert_eq!(got, want);
                }
                Op::Commit => {
                    t.commit().unwrap();
                    committed = model.clone();
                }
                Op::Rollback => {
                    t.rollback();
                    model = committed.clone();
                }
                Op::Reopen => {
                    // Reopening drops uncommitted changes, like a clean crash.
                    let bytes = t.pager().storage().to_vec();
                    t = BeTree::open(MemStorage::from_vec(bytes)).unwrap();
                    t.set_cache_capacity(cache);
                    model = committed.clone();
                }
            }
            for k in [0u16, 1, 17, 299, 599] {
                prop_assert_eq!(t.get(&key(k)).unwrap(), model.get(&key(k)).cloned());
            }
        }
        assert_agrees(&t, &model);
        t.commit().unwrap();
        let t = BeTree::open(MemStorage::from_vec(t.pager().storage().to_vec())).unwrap();
        assert_agrees(&t, &model);
    }
}
