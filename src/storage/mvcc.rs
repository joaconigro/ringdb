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

/// Committed versions not yet folded into the tree.
#[derive(Debug, Default)]
pub struct Versions {
    /// Each key's versions, oldest first: `(txn, value or None for delete)`.
    by_key: BTreeMap<Key, VecDeque<(u64, Option<Val>)>>,
    /// The keys each transaction wrote, oldest first, for folding in order.
    by_txn: VecDeque<(u64, Vec<Key>)>,
}

impl Versions {
    /// Adds the changes of transaction `txn`, which must be newer than every
    /// transaction already added.
    pub fn insert(&mut self, txn: u64, changes: &[Change]) {
        debug_assert!(self.by_txn.back().is_none_or(|(t, _)| *t < txn));
        let mut keys = Vec::with_capacity(changes.len());
        for (key, value) in changes {
            self.by_key
                .entry(key.clone())
                .or_default()
                .push_back((txn, value.clone()));
            keys.push(key.clone());
        }
        self.by_txn.push_back((txn, keys));
    }

    /// The number of the newest transaction that wrote `key`, if it is in
    /// the overlay.
    pub fn newest_txn(&self, key: &[u8]) -> Option<u64> {
        self.by_key.get(key).and_then(|v| v.back()).map(|(t, _)| *t)
    }

    /// The value of `key` at `snapshot`: `Some(Some(v))` or `Some(None)` (a
    /// delete) if the overlay decides it, `None` if the tree does.
    pub fn read(&self, key: &[u8], snapshot: u64) -> Option<Option<Val>> {
        self.by_key
            .get(key)?
            .iter()
            .rev()
            .find(|(t, _)| *t <= snapshot)
            .map(|(_, v)| v.clone())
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
            .filter_map(|(k, versions)| {
                let (_, v) = versions.iter().rev().find(|(t, _)| *t <= snapshot)?;
                Some((k.clone(), v.clone()))
            })
            .take(limit)
            .collect();
        let truncated = out.len() == limit;
        (out, truncated)
    }

    /// Every version from transactions `≤ through`, in commit order, for
    /// applying to the tree. Leaves them in place: [`Versions::drain_through`]
    /// removes them once the tree that holds them is published.
    pub fn collect_through(&self, through: u64) -> Vec<Change> {
        let mut out = Vec::new();
        for (txn, keys) in self.by_txn.iter().take_while(|(t, _)| *t <= through) {
            for key in keys {
                let (_, value) = self.by_key[key]
                    .iter()
                    .find(|(t, _)| t == txn)
                    .expect("indexed");
                out.push((key.clone(), value.clone()));
            }
        }
        out
    }

    /// Removes every version from transactions `≤ through`, and returns them
    /// in commit order, for applying to the tree.
    pub fn drain_through(&mut self, through: u64) -> Vec<Change> {
        let mut out = Vec::new();
        while let Some((txn, _)) = self.by_txn.front() {
            if *txn > through {
                break;
            }
            let (txn, keys) = self.by_txn.pop_front().expect("checked");
            for key in keys {
                let versions = self.by_key.get_mut(&key).expect("indexed");
                // Transactions fold in order, so this one's version is the
                // oldest left for the key.
                let (t, value) = versions.pop_front().expect("indexed");
                debug_assert_eq!(t, txn);
                if versions.is_empty() {
                    self.by_key.remove(&key);
                }
                out.push((key, value));
            }
        }
        out
    }

    /// Transactions in the overlay.
    pub fn txn_count(&self) -> usize {
        self.by_txn.len()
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
        v.insert(5, &[put("a", "5")]);
        v.insert(7, &[del("a"), put("b", "7")]);
        v.insert(9, &[put("a", "9")]);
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
    fn collecting_matches_draining() {
        let mut v = Versions::default();
        v.insert(1, &[put("a", "1"), put("b", "1")]);
        v.insert(2, &[put("a", "2")]);
        v.insert(3, &[del("b")]);
        let collected = v.collect_through(2);
        assert_eq!(v.txn_count(), 3, "collecting removes nothing");
        assert_eq!(collected, v.drain_through(2));
        assert_eq!(v.collect_through(9), vec![del("b")]);
    }

    #[test]
    fn drains_in_commit_order() {
        let mut v = Versions::default();
        v.insert(1, &[put("a", "1")]);
        v.insert(2, &[put("a", "2"), put("b", "2")]);
        v.insert(3, &[del("a")]);
        assert_eq!(
            v.drain_through(2),
            vec![put("a", "1"), put("a", "2"), put("b", "2")]
        );
        assert_eq!(v.read(b"a", 2), None, "folded: the tree decides now");
        assert_eq!(v.read(b"a", 3), Some(None));
        assert_eq!(v.read(b"b", 3), None);
        assert_eq!(v.txn_count(), 1);
        assert_eq!(v.drain_through(10), vec![del("a")]);
        assert!(v.is_empty());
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
