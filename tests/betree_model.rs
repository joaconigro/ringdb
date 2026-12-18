//! Model-based property tests for the Bε-tree: random operations run against
//! the tree and a `BTreeMap`, which must always agree.

use std::collections::BTreeMap;
use std::ops::Bound;

use ringdb::storage::betree::{BeTree, DEFAULT_CACHE_PAGES};
use ringdb::storage::format::MIN_PAGE_SIZE;
use ringdb::storage::vfs::MemStorage;
use proptest::prelude::*;

#[derive(Debug, Clone)]
enum Op {
    Put(u16, usize),
    Delete(u16),
    /// Puts many consecutive keys at once, to force deep trees quickly.
    Bulk(u16, u16),
    /// Deletes every `step`-th key of a stretch, to shrink the tree and make
    /// nodes merge.
    BulkDelete(u16, u16, u16),
    /// Puts (`Some(len)`) and deletes (`None`) in one `write_batch`, in
    /// random order and often repeating a key, so the latest must win.
    Batch(Vec<(u16, Option<usize>)>),
    Range(u16, u16),
    /// A reverse range with bound kinds picked by the two selectors
    /// (included, excluded, unbounded), stopped after `take` entries.
    RangeRev(u16, u8, u16, u8, usize),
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
        27 => (k.clone(), 0..200usize).prop_map(|(k, l)| Op::Put(k, l)),
        // Over the inline limit (about 250 bytes with 1 KiB pages), so the
        // value goes to overflow pages.
        3 => (k.clone(), 200..5000usize).prop_map(|(k, l)| Op::Put(k, l)),
        15 => k.clone().prop_map(Op::Delete),
        3 => (k.clone(), 1..300u16).prop_map(|(k, n)| Op::Bulk(k, n)),
        2 => (k.clone(), 1..400u16, 1..4u16).prop_map(|(k, n, step)| Op::BulkDelete(k, n, step)),
        4 => prop::collection::vec(
            (
                k.clone(),
                prop_oneof![
                    8 => (0..200usize).prop_map(Some),
                    1 => (200..3000usize).prop_map(Some),
                    3 => Just(None),
                ],
            ),
            0..400,
        )
        .prop_map(Op::Batch),
        5 => (k.clone(), k.clone()).prop_map(|(a, b)| Op::Range(a, b)),
        4 => (k.clone(), 0..3u8, k, 0..3u8, prop_oneof![Just(usize::MAX), 0..40usize])
            .prop_map(|(a, sa, b, sb, take)| Op::RangeRev(a, sa, b, sb, take)),
        4 => Just(Op::Commit),
        2 => Just(Op::Rollback),
        2 => Just(Op::Reopen),
    ]
}

fn assert_agrees(t: &BeTree<MemStorage>, model: &BTreeMap<Vec<u8>, Vec<u8>>) {
    let stats = t.check().expect("tree invariants");
    // Every flush that shrinks a node merges it, and splits never leave an
    // underfull half, so none should remain.
    assert_eq!(stats.underfull_nodes, 0, "underfull nodes: {stats:?}");
    let all = t.range(Bound::Unbounded, Bound::Unbounded).unwrap();
    let expected: Vec<_> = model.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    assert_eq!(all, expected, "full scan disagrees with the model");
    let mut all_rev: Vec<_> = t
        .iter_rev(Bound::Unbounded, Bound::Unbounded)
        .collect::<Result<_, _>>()
        .unwrap();
    all_rev.reverse();
    assert_eq!(all_rev, expected, "reverse scan disagrees with the model");
    let p = t.pager();
    assert_eq!(
        p.page_count() as usize,
        1 + stats.pages + p.free_page_count() + p.meta_page_count(),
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
                Op::BulkDelete(start, n, step) => {
                    for k in (start..start.saturating_add(n)).step_by(step as usize) {
                        t.delete(&key(k)).unwrap();
                        model.remove(&key(k));
                    }
                }
                Op::Batch(changes) => {
                    let batch = changes
                        .iter()
                        .map(|&(k, len)| (key(k), len.map(|len| value(k, len))))
                        .collect();
                    t.write_batch(batch).unwrap();
                    for (k, len) in changes {
                        match len {
                            Some(len) => model.insert(key(k), value(k, len)),
                            None => model.remove(&key(k)),
                        };
                    }
                }
                Op::RangeRev(a, sa, b, sb, take) => {
                    let (a, b) = (key(a), key(b));
                    let bound = |k: &Vec<u8>, sel: u8| match sel {
                        0 => Bound::Included(k.clone()),
                        1 => Bound::Excluded(k.clone()),
                        _ => Bound::Unbounded,
                    };
                    let (s, e) = (bound(&a, sa), bound(&b, sb));
                    let after = |k: &Vec<u8>| match &s {
                        Bound::Included(s) => k >= s,
                        Bound::Excluded(s) => k > s,
                        Bound::Unbounded => true,
                    };
                    let before = |k: &Vec<u8>| match &e {
                        Bound::Included(e) => k <= e,
                        Bound::Excluded(e) => k < e,
                        Bound::Unbounded => true,
                    };
                    let want: Vec<_> = model
                        .iter()
                        .rev()
                        .filter(|(k, _)| after(k) && before(k))
                        .take(take)
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect();
                    let got: Vec<_> = t
                        .iter_rev(as_ref(&s), as_ref(&e))
                        .take(take)
                        .collect::<Result<_, _>>()
                        .unwrap();
                    prop_assert_eq!(got, want);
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

fn as_ref(b: &Bound<Vec<u8>>) -> Bound<&[u8]> {
    b.as_ref().map(|v| v.as_slice())
}
