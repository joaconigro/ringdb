//! Property tests for the order-preserving key encoding (roadmap M0).

use pathdb::{Path, Value};
use proptest::prelude::*;

/// Segments drawn mostly from a tiny alphabet, so shared prefixes, embedded
/// NULs and near-collisions are common, plus some arbitrary Unicode.
fn segment() -> impl Strategy<Value = String> {
    prop_oneof![
        3 => "[ab\\x00\\x01\\xFF]{1,3}",
        1 => "[^/]{1,5}",
    ]
    .prop_filter("`*` is reserved for patterns", |s| s != "*")
}

fn path() -> impl Strategy<Value = Path> {
    prop::collection::vec(segment(), 1..5)
        .prop_map(|segs| Path::parse(&segs.join("/")).expect("generated paths are valid"))
}

fn in_range(key: &[u8], (start, end): &(Vec<u8>, Vec<u8>)) -> bool {
    key >= start.as_slice() && key < end.as_slice()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2000))]

    #[test]
    fn encoding_round_trips(p in path()) {
        prop_assert_eq!(Path::decode(&p.encode()).unwrap(), p);
    }

    #[test]
    fn byte_order_matches_path_order(a in path(), b in path()) {
        prop_assert_eq!(a.encode().cmp(&b.encode()), a.cmp(&b));
    }

    #[test]
    fn subtree_range_is_exact(a in path(), b in path()) {
        prop_assert_eq!(in_range(&b.encode(), &a.subtree_range()), a.is_prefix_of(&b));
    }

    #[test]
    fn descendants_range_is_exact(a in path(), b in path()) {
        let strict = a.is_prefix_of(&b) && a != b;
        prop_assert_eq!(in_range(&b.encode(), &a.descendants_range()), strict);
    }

    #[test]
    fn child_extends_subtree(a in path(), seg in segment()) {
        let c = a.child(&seg).unwrap();
        prop_assert!(in_range(&c.encode(), &a.descendants_range()));
        prop_assert_eq!(c.parent(), Some(a));
    }

    /// Every byte string either fails to decode or is the canonical encoding
    /// of exactly one path, so two different keys never mean the same path.
    #[test]
    fn decoding_is_canonical(bytes in prop::collection::vec(any::<u8>(), 0..24)) {
        if let Ok(p) = Path::decode(&bytes) {
            prop_assert_eq!(p.encode(), bytes);
        }
    }

    #[test]
    fn value_decoding_is_canonical(bytes in prop::collection::vec(any::<u8>(), 0..16)) {
        if let Ok(v) = Value::decode(&bytes) {
            prop_assert_eq!(v.encode(), bytes);
        }
    }
}
