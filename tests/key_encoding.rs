//! Property tests for the order-preserving key encoding (roadmap M0).

use ringdb::{Path, Segment, Value};
use proptest::prelude::*;

/// Typed segments. Strings come mostly from a tiny alphabet, so shared
/// prefixes, embedded NULs and near-collisions are common, and include
/// characters that need escaping in text (`/`, `%`, `*`, digits).
fn segment() -> impl Strategy<Value = Segment> {
    prop_oneof![
        3 => "[ab\\x00\\x01\\xFF/%*0-9]{1,3}".prop_map(Segment::Str),
        1 => ".{1,5}".prop_map(Segment::Str),
        2 => (0u64..300).prop_map(Segment::Index),
        1 => any::<u64>().prop_map(Segment::Index),
    ]
}

fn path() -> impl Strategy<Value = Path> {
    prop::collection::vec(segment(), 1..5)
        .prop_map(|segs| Path::from_segments(segs).expect("generated paths are valid"))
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
    fn text_form_round_trips(p in path()) {
        prop_assert_eq!(Path::parse(&p.to_string()).unwrap(), p);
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
        let c = a.child_segment(seg.clone()).unwrap();
        prop_assert_eq!(a.child(&seg.to_string()).unwrap(), c.clone());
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
    fn value_decoding_is_canonical(
        tag in 0u8..13,
        payload in prop::collection::vec(any::<u8>(), 0..20),
    ) {
        // A real tag (or just past the last one) and a payload long enough
        // to cover every fixed-size type, up to Decimal's 17 bytes.
        let bytes = [&[tag][..], &payload].concat();
        if let Ok(v) = Value::decode(&bytes) {
            prop_assert_eq!(v.encode(), bytes);
        }
    }
}
