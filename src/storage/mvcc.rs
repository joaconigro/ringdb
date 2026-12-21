//! Multi-version concurrency control: the in-memory version overlay and the
//! registry of open snapshots. [`crate::storage::store`] does the locking.
//!
//! # Model
//!
//! Every committed transaction has a number. A **snapshot** at number `S`
//! sees exactly the transactions numbered `≤ S`.
//!
//! The tree holds the state as of some fold point `F`. Every transaction
//! after it lives in the overlay ([`Versions`]) as versions tagged with their
//! number. A read at snapshot `S` takes the newest overlay version `≤ S` and
//! falls back to the tree when there is none.
//!
//! That fallback is correct as long as `F ≤ S` for every open snapshot: the
//! tree then holds no change a reader must not see, and every change between
//! `F` and `S` is still in the overlay. So versions are **folded** into the
//! tree only up to the oldest open snapshot ([`Snapshots::oldest`]).
//!
//! # Conflicts
//!
//! A writer works on a snapshot `S`, and its fold point is `≤ S`, so every
//! transaction committed after `S` is still in the overlay. At commit, a key
//! it wrote with an overlay version newer than `S` means a concurrent
//! transaction wrote it first: a write-write conflict. The first committer
//! wins. This is snapshot isolation.

use std::collections::{BTreeMap, VecDeque};
use std::ops::Bound;

use crate::storage::blob::Data;
use crate::storage::log::Change;

type Key = Vec<u8>;
/// Large values are blobs in the log, so the overlay holds only a handle.
type Val = Data;

/// One key's versions, oldest first: `(txn, value or None for delete)`.
/// Most keys have one, which needs no allocation of its own.
#[derive(Debug)]
enum Chain {
    One(u64, Option<Val>),
    Many(VecDeque<(u64, Option<Val>)>),
}

impl Chain {
    fn push(&mut self, txn: u64, value: Option<Val>) {
        match self {
            Chain::One(..) => {
                let Chain::One(t, v) = std::mem::replace(self, Chain::Many(VecDeque::new())) else {
                    unreachable!("matched above")
                };
                *self = Chain::Many(VecDeque::from([(t, v), (txn, value)]));
            }
            Chain::Many(versions) => versions.push_back((txn, value)),
        }
    }

    fn newest_txn(&self) -> u64 {
        match self {
            Chain::One(t, _) => *t,
            Chain::Many(versions) => versions.back().expect("never empty").0,
        }
    }

    /// The newest version at or before `snapshot`.
    fn at(&self, snapshot: u64) -> Option<&Option<Val>> {
        match self {
            Chain::One(t, v) => (*t <= snapshot).then_some(v),
            Chain::Many(versions) => versions
                .iter()
                .rev()
                .find(|(t, _)| *t <= snapshot)
                .map(|(_, v)| v),
        }
    }

    /// Removes the versions at or before `through`, moving their values to
    /// `out`. Returns true if none is left.
    fn drop_through(&mut self, through: u64, out: &mut Vec<Option<Val>>) -> bool {
        match self {
            Chain::One(t, v) => {
                if *t <= through {
                    out.push(v.take());
                    true
                } else {
                    false
                }
            }
            Chain::Many(versions) => {
                while versions.front().is_some_and(|(t, _)| *t <= through) {
                    out.push(versions.pop_front().expect("checked").1);
                }
                versions.is_empty()
            }
        }
    }
}

/// Committed versions not yet folded into the tree.
#[derive(Debug, Default)]
pub struct Versions {
    by_key: BTreeMap<Key, Chain>,
    /// Each transaction in the overlay, oldest first, with how many keys it
    /// wrote.
    by_txn: VecDeque<(u64, usize)>,
    /// Versions in the overlay: the sum of the counts in `by_txn`.
    changes: usize,
}

/// What [`Versions::drain_through`] removed, to be freed once the lock is
/// released.
pub struct Drained {
    _map: BTreeMap<Key, Chain>,
    _values: Vec<Option<Val>>,
}

impl Versions {
    /// Adds the changes of transaction `txn`, which must be newer than every
    /// transaction already added. The changes must be sorted by key, with
    /// no key twice, as a transaction's write set is. Their keys and values
    /// move into the overlay.
    pub fn insert(&mut self, txn: u64, changes: Vec<Change>) {
        debug_assert!(self.by_txn.back().is_none_or(|(t, _)| *t < txn));
        debug_assert!(changes.windows(2).all(|w| w[0].0 < w[1].0));
        let n = changes.len();
        if self.by_key.is_empty() {
            // Sorted input: the map is built in one pass.
            self.by_key = changes
                .into_iter()
                .map(|(k, v)| (k, Chain::One(txn, v)))
                .collect();
        } else if n >= self.by_key.len() / 8 {
            // Large next to the overlay: merge the two sorted sequences and
            // build the map again, rather than insert key by key.
            let old = std::mem::take(&mut self.by_key);
            let mut merged = Vec::with_capacity(old.len() + n);
            let mut new = changes.into_iter().peekable();
            for (key, mut chain) in old {
                while let Some((k, v)) = new.next_if(|(k, _)| k < &key) {
                    merged.push((k, Chain::One(txn, v)));
                }
                if let Some((_, v)) = new.next_if(|(k, _)| k == &key) {
                    chain.push(txn, v);
                }
                merged.push((key, chain));
            }
            merged.extend(new.map(|(k, v)| (k, Chain::One(txn, v))));
            self.by_key = merged.into_iter().collect();
        } else {
            for (key, value) in changes {
                match self.by_key.get_mut(&key) {
                    Some(chain) => chain.push(txn, value),
                    None => {
                        self.by_key.insert(key, Chain::One(txn, value));
                    }
                }
            }
        }
        self.by_txn.push_back((txn, n));
        self.changes += n;
    }

    /// The number of the newest transaction that wrote `key`, if it is in
    /// the overlay.
    pub fn newest_txn(&self, key: &[u8]) -> Option<u64> {
        self.by_key.get(key).map(Chain::newest_txn)
    }

    /// The value of `key` at `snapshot`: `Some(Some(v))` or `Some(None)` (a
    /// delete) if the overlay decides it, `None` if the tree does.
    pub fn read(&self, key: &[u8], snapshot: u64) -> Option<Option<Val>> {
        self.by_key.get(key)?.at(snapshot).cloned()
    }

    /// The newest version visible at `snapshot` of up to `limit` keys within
    /// the bounds, in key order (`None` for a delete). The flag is true if
    /// the limit cut the result short, so more keys may follow the last.
    pub fn range(
        &self,
        start: Bound<&[u8]>,
        end: Bound<&[u8]>,
        snapshot: u64,
        limit: usize,
    ) -> (Vec<(Key, Option<Val>)>, bool) {
        self.range_dir(start, end, snapshot, limit, false)
    }

    /// Like [`Versions::range`], but in descending key order: a cut-short
    /// result only covers keys from its last (smallest) one up.
    pub fn range_rev(
        &self,
        start: Bound<&[u8]>,
        end: Bound<&[u8]>,
        snapshot: u64,
        limit: usize,
    ) -> (Vec<(Key, Option<Val>)>, bool) {
        self.range_dir(start, end, snapshot, limit, true)
    }

    fn range_dir(
        &self,
        start: Bound<&[u8]>,
        end: Bound<&[u8]>,
        snapshot: u64,
        limit: usize,
        rev: bool,
    ) -> (Vec<(Key, Option<Val>)>, bool) {
        if crate::storage::is_empty_range(start, end) {
            return (Vec::new(), false);
        }
        let keys = self.by_key.range::<[u8], _>((start, end));
        let keys: Box<dyn Iterator<Item = _>> = if rev {
            Box::new(keys.rev())
        } else {
            Box::new(keys)
        };
        let out: Vec<_> = keys
            .filter_map(|(k, chain)| Some((k.clone(), chain.at(snapshot)?.clone())))
            .take(limit)
            .collect();
        let truncated = out.len() == limit;
        (out, truncated)
    }

    /// The state of every key the transactions `≤ through` wrote, as of
    /// `through`, sorted by key: what applying them to the tree in order
    /// would leave. Leaves them in place: [`Versions::drain_through`]
    /// removes them once the tree that holds them is published.
    pub fn collect_through(&self, through: u64) -> Vec<Change> {
        if self.by_txn.front().is_none_or(|(t, _)| *t > through) {
            return Vec::new();
        }
        self.by_key
            .iter()
            .filter_map(|(k, chain)| Some((k.clone(), chain.at(through)?.clone())))
            .collect()
    }

    /// Removes every version from transactions `≤ through`. Returns them, to
    /// be dropped once the lock is released.
    pub fn drain_through(&mut self, through: u64) -> Drained {
        let mut drained = Drained {
            _map: BTreeMap::new(),
            _values: Vec::new(),
        };
        while let Some(&(txn, n)) = self.by_txn.front() {
            if txn > through {
                break;
            }
            self.by_txn.pop_front();
            self.changes -= n;
        }
        if self.by_txn.is_empty() {
            // Every version goes: take the map whole.
            drained._map = std::mem::take(&mut self.by_key);
        } else {
            let values = &mut drained._values;
            self.by_key
                .retain(|_, chain| !chain.drop_through(through, values));
        }
        drained
    }

    /// Transactions in the overlay.
    pub fn txn_count(&self) -> usize {
        self.by_txn.len()
    }

    /// Versions in the overlay, over all its transactions.
    pub fn change_count(&self) -> usize {
        self.changes
    }

    pub fn is_empty(&self) -> bool {
        self.by_txn.is_empty()
    }
}

/// The numbers of the open snapshots, with how many are open at each.
#[derive(Debug, Default)]
pub struct Snapshots {
    open: BTreeMap<u64, usize>,
}

impl Snapshots {
    pub fn register(&mut self, txn: u64) {
        *self.open.entry(txn).or_default() += 1;
    }

    pub fn unregister(&mut self, txn: u64) {
        let count = self.open.get_mut(&txn).expect("snapshot was registered");
        *count -= 1;
        if *count == 0 {
            self.open.remove(&txn);
        }
    }

    /// The oldest open snapshot, if any.
    pub fn oldest(&self) -> Option<u64> {
        self.open.keys().next().copied()
    }

    /// How many snapshots are open.
    pub fn count(&self) -> usize {
        self.open.values().sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put(k: &str, v: &str) -> Change {
        (k.as_bytes().to_vec(), Some(d(v)))
    }

    fn d(v: &str) -> Data {
        Data::Inline(v.as_bytes().to_vec())
    }

    fn del(k: &str) -> Change {
        (k.as_bytes().to_vec(), None)
    }

    #[test]
    fn reads_the_newest_version_at_or_before_the_snapshot() {
        let mut v = Versions::default();
        v.insert(5, vec![put("a", "5")]);
        v.insert(7, vec![del("a"), put("b", "7")]);
        v.insert(9, vec![put("a", "9")]);
        assert_eq!(
            v.read(b"a", 4),
            None,
            "older than the overlay: the tree decides"
        );
        assert_eq!(v.read(b"a", 5), Some(Some(d("5"))));
        assert_eq!(v.read(b"a", 8), Some(None), "deleted at 7");
        assert_eq!(v.read(b"a", 100), Some(Some(d("9"))));
        assert_eq!(v.read(b"zz", 100), None);
        assert_eq!(v.newest_txn(b"a"), Some(9));
        assert_eq!(v.newest_txn(b"b"), Some(7));

        let at = |s| v.range(Bound::Unbounded, Bound::Unbounded, s, usize::MAX).0;
        assert_eq!(at(4), vec![]);
        assert_eq!(
            at(7),
            vec![(b"a".to_vec(), None), (b"b".to_vec(), Some(d("7")))]
        );
        // The limit counts visible keys only, and reports truncation.
        let (first, more) = v.range(Bound::Unbounded, Bound::Unbounded, 7, 1);
        assert_eq!((first, more), (vec![(b"a".to_vec(), None)], true));
        let (rest, more) = v.range(Bound::Excluded(b"a"), Bound::Unbounded, 7, 1);
        assert_eq!(rest, vec![(b"b".to_vec(), Some(d("7")))]);
        assert!(more, "may be a false positive, never a false negative");
        assert_eq!(
            v.range(Bound::Excluded(b"b"), Bound::Unbounded, 7, 1),
            (vec![], false)
        );
        // Bounds that BTreeMap::range would panic on.
        for (a, b) in [
            (Bound::Included(&b"b"[..]), Bound::Excluded(&b"a"[..])),
            (Bound::Excluded(&b"a"[..]), Bound::Excluded(&b"a"[..])),
        ] {
            assert_eq!(v.range(a, b, 100, usize::MAX), (vec![], false));
        }
    }

    #[test]
    fn collects_each_key_as_of_the_fold_point() {
        let mut v = Versions::default();
        v.insert(1, vec![put("a", "1"), put("b", "1")]);
        v.insert(2, vec![put("a", "2")]);
        v.insert(3, vec![del("b"), put("c", "3")]);
        // The state as of 2, sorted by key, one change per key.
        assert_eq!(v.collect_through(2), vec![put("a", "2"), put("b", "1")]);
        assert_eq!(v.txn_count(), 3, "collecting removes nothing");
        assert_eq!(v.collect_through(0), vec![]);
        assert_eq!(
            v.collect_through(9),
            vec![put("a", "2"), del("b"), put("c", "3")]
        );
    }

    #[test]
    fn drains_through_the_fold_point() {
        let mut v = Versions::default();
        v.insert(1, vec![put("a", "1")]);
        v.insert(2, vec![put("a", "2"), put("b", "2")]);
        v.insert(3, vec![del("a")]);
        assert_eq!(v.change_count(), 4);
        drop(v.drain_through(2));
        assert_eq!((v.txn_count(), v.change_count()), (1, 1));
        assert_eq!(v.read(b"a", 2), None, "folded: the tree decides now");
        assert_eq!(v.read(b"a", 3), Some(None));
        assert_eq!(v.read(b"b", 3), None);
        drop(v.drain_through(10));
        assert!(v.is_empty());
        assert_eq!(v.change_count(), 0);
        assert_eq!(v.read(b"a", 10), None);
    }

    #[test]
    fn large_and_small_inserts_agree() {
        // An insert into an empty overlay, a large one merged in, and a
        // small one key by key must all land the same way.
        let keys = |r: std::ops::Range<u32>| -> Vec<Change> {
            r.map(|i| put(&format!("k{i:04}"), &i.to_string()))
                .collect()
        };
        let mut v = Versions::default();
        v.insert(1, keys(0..100)); // empty: built in one pass
        v.insert(2, keys(50..150)); // large: merged
        v.insert(3, keys(10..12)); // small: key by key
        v.insert(4, vec![del("k0005"), del("zz")]);
        for (k, want) in [
            ("k0000", Some(Some(d("0")))),
            ("k0005", Some(None)),
            ("k0010", Some(Some(d("10")))),
            ("k0060", Some(Some(d("60")))),
            ("k0120", Some(Some(d("120")))),
            ("zz", Some(None)),
            ("k0200", None),
        ] {
            assert_eq!(v.read(k.as_bytes(), 4), want, "{k}");
        }
        assert_eq!(v.newest_txn(b"k0060"), Some(2));
        assert_eq!(v.newest_txn(b"k0011"), Some(3));
        assert_eq!(v.read(b"k0060", 1), Some(Some(d("60"))));
        assert_eq!(v.read(b"k0120", 1), None);
        assert_eq!(v.change_count(), 100 + 100 + 2 + 2);
        let all = v.range(Bound::Unbounded, Bound::Unbounded, 4, usize::MAX).0;
        assert_eq!(all.len(), 151);
        assert!(all.windows(2).all(|w| w[0].0 < w[1].0));
        // A partial drain keeps the newer versions.
        drop(v.drain_through(2));
        assert_eq!(v.read(b"k0010", 4), Some(Some(d("10"))));
        assert_eq!(v.read(b"k0060", 4), None);
        assert_eq!(v.change_count(), 4);
    }

    #[test]
    fn tracks_the_oldest_open_snapshot() {
        let mut s = Snapshots::default();
        assert_eq!(s.oldest(), None);
        s.register(4);
        s.register(4);
        s.register(9);
        assert_eq!((s.oldest(), s.count()), (Some(4), 3));
        s.unregister(4);
        assert_eq!(s.oldest(), Some(4), "one snapshot at 4 is still open");
        s.unregister(4);
        assert_eq!(s.oldest(), Some(9));
    }
}
