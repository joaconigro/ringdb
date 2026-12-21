//! Multi-version concurrency control: the in-memory version overlay and the
//! registry of open write snapshots. [`crate::storage::store`] publishes
//! them.
//!
//! # Model
//!
//! Every committed transaction has a number. A **snapshot** at number `S`
//! sees exactly the transactions numbered `≤ S`.
//!
//! The tree holds the state as of some fold point `F`. Every transaction
//! after it lives in the overlay ([`Overlay`]) as versions tagged with
//! their number. A read at snapshot `S` takes the newest overlay version
//! `≤ S` and falls back to the tree when there is none.
//!
//! # Immutable overlay
//!
//! The overlay never changes once built: a commit makes a new one that
//! shares everything it did not change ([`crate::storage::pmap`]). The
//! store publishes the tree and the overlay together, and a reader takes
//! the pair once and reads it with no lock, however long it stays open: a
//! fold publishes a new pair and leaves the reader's alone. So readers
//! never hold back folds.
//!
//! The overlay is a few **layers**, newest first. Commits go to the first,
//! the active layer. A fold freezes it (an empty layer takes its place) and
//! moves the frozen layers' versions into the tree, while commits go on in
//! the new active layer; it then trims the frozen layers of what it moved.
//! Layers hold disjoint ranges of transactions, so the first layer with a
//! version of a key at or before a snapshot decides it.
//!
//! # Conflicts
//!
//! A writer works on a snapshot `S`, and folds stop at the oldest writer's
//! snapshot ([`Snapshots::oldest`]), so every transaction committed after
//! `S` is still in the overlay. At commit, a key it wrote with an overlay
//! version newer than `S` means a concurrent transaction wrote it first: a
//! write-write conflict. The first committer wins. This is snapshot
//! isolation.

use std::collections::BTreeMap;
use std::ops::Bound;
use std::sync::Arc;

use crate::error::Result;
use crate::storage::blob::Data;
use crate::storage::bytes::{Bytes, Entry, Holder, Owner, Part, Slot};
use crate::storage::log::Change;
use crate::storage::pmap::{Cursor, Keyed, PMap};

type Key = Vec<u8>;

/// Frozen layers beyond which a fold merges them into one.
const MAX_FROZEN: usize = 4;

/// One committed version of a key: its value at transaction `txn` (`None`
/// for a delete), and the key's older versions in the same layer, newest
/// first.
pub struct Version {
    key: Key,
    txn: u64,
    value: Option<Data>,
    older: Option<Arc<Version>>,
}

impl Version {
    pub fn key(&self) -> &[u8] {
        &self.key
    }

    pub fn txn(&self) -> u64 {
        self.txn
    }

    pub fn value(&self) -> Option<&Data> {
        self.value.as_ref()
    }

    /// The newest version at or before `snapshot`, this one or an older.
    pub fn at(self: &Arc<Self>, snapshot: u64) -> Option<&Arc<Version>> {
        let mut v = self;
        while v.txn > snapshot {
            v = v.older.as_ref()?;
        }
        Some(v)
    }

    /// The value's bytes, borrowed from this version if it holds them,
    /// read from the log if it is a blob, or `None` for a delete.
    pub fn bytes(self: &Arc<Self>) -> Result<Option<Bytes>> {
        Ok(match &self.value {
            None => None,
            Some(Data::Inline(_)) => Some(Bytes {
                owner: Owner::Shared(self.clone()),
                slot: Slot::Item {
                    item: 0,
                    part: Part::Value,
                },
            }),
            Some(Data::Blob(b)) => Some(Bytes::from(b.to_vec()?)),
        })
    }

    /// The key, borrowed from this version.
    pub fn key_bytes(self: &Arc<Self>) -> Bytes {
        Bytes {
            owner: Owner::Shared(self.clone()),
            slot: Slot::Item {
                item: 0,
                part: Part::Key,
            },
        }
    }

    /// The key and the value as an [`Entry`], or `None` for a delete. An
    /// inline value is borrowed, with the key, from this version.
    pub fn entry(self: &Arc<Self>) -> Result<Option<Entry>> {
        Ok(match &self.value {
            None => None,
            Some(Data::Inline(_)) => Some(Entry {
                owner: Owner::Shared(self.clone()),
                key: Slot::Item {
                    item: 0,
                    part: Part::Key,
                },
                value: Slot::Item {
                    item: 0,
                    part: Part::Value,
                },
            }),
            Some(Data::Blob(b)) => Some(Entry::new(self.key_bytes(), Bytes::from(b.to_vec()?))),
        })
    }

    /// How many versions the chain from this one holds.
    fn chain_len(&self) -> usize {
        let mut n = 1;
        let mut v = self;
        while let Some(older) = &v.older {
            n += 1;
            v = older;
        }
        n
    }
}

impl Keyed for Version {
    fn key(&self) -> &[u8] {
        &self.key
    }
}

impl Holder for Version {
    fn bytes(&self, slot: &Slot) -> &[u8] {
        match (slot, &self.value) {
            (
                Slot::Item {
                    part: Part::Key, ..
                },
                _,
            ) => &self.key,
            (
                Slot::Item {
                    part: Part::Value, ..
                },
                Some(Data::Inline(v)),
            ) => v,
            _ => unreachable!("a version lends its key and its inline value"),
        }
    }
}

impl Drop for Version {
    /// Drops a long chain without recursing once per version.
    fn drop(&mut self) {
        let mut older = self.older.take();
        while let Some(v) = older {
            match Arc::try_unwrap(v) {
                Ok(mut v) => older = v.older.take(),
                Err(_) => break, // shared: someone else drops the rest
            }
        }
    }
}

type Layer = PMap<Version>;

/// Committed versions not yet folded into the tree: see the module
/// documentation. Cloning it is cheap, and a clone never changes.
#[derive(Clone, Default)]
pub struct Overlay {
    /// Newest first. The first is the active layer; it may be empty.
    layers: Vec<Layer>,
    /// Versions in the active layer, and in the frozen ones.
    active_changes: usize,
    frozen_changes: usize,
}

impl std::fmt::Debug for Overlay {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Overlay")
            .field("layers", &self.layers.len())
            .field("changes", &self.change_count())
            .finish()
    }
}

impl Overlay {
    fn active(&self) -> Option<&Layer> {
        self.layers.first()
    }

    /// The overlay with the changes of transaction `txn` added. `txn` must
    /// be newer than every transaction already added, and the changes
    /// sorted by key with no key twice, as a transaction's write set is.
    /// Their keys and values move into the overlay.
    pub fn insert(&self, txn: u64, changes: Vec<Change>) -> Overlay {
        debug_assert!(changes.windows(2).all(|w| w[0].0 < w[1].0));
        let n = changes.len();
        let make = |older: Option<&Arc<Version>>, (key, value): Change| {
            debug_assert!(older.is_none_or(|o| o.txn < txn));
            Arc::new(Version {
                key,
                txn,
                value,
                older: older.cloned(),
            })
        };
        let active = self.active().cloned().unwrap_or_default();
        let active = if n >= active.len() / 8 && !active.is_empty() {
            // Large next to the layer: merge the two sorted sequences and
            // build the layer again, rather than copy a path per key.
            let mut merged = Vec::with_capacity(active.len() + n);
            let mut old = active.items().peekable();
            for change in changes {
                while let Some(v) = old.next_if(|v| v.key < change.0) {
                    merged.push(v);
                }
                let existing = old.next_if(|v| v.key == change.0);
                merged.push(make(existing.as_ref(), change));
            }
            merged.extend(old);
            Layer::from_sorted(merged)
        } else {
            active.upsert(changes, |(k, _)| k, make)
        };
        let mut layers = self.layers.clone();
        match layers.first_mut() {
            Some(first) => *first = active,
            None => layers.push(active),
        }
        Overlay {
            layers,
            active_changes: self.active_changes + n,
            frozen_changes: self.frozen_changes,
        }
    }

    /// The version that decides `key` at `snapshot` (possibly a delete),
    /// or `None` if the tree does.
    pub fn read(&self, key: &[u8], snapshot: u64) -> Option<&Arc<Version>> {
        self.layers
            .iter()
            .find_map(|layer| layer.get(key)?.at(snapshot))
    }

    /// The number of the newest transaction that wrote `key`, if it is in
    /// the overlay.
    pub fn newest_txn(&self, key: &[u8]) -> Option<u64> {
        self.layers
            .iter()
            .find_map(|layer| layer.get(key))
            .map(|v| v.txn)
    }

    /// The versions that decide the keys within the bounds at `snapshot`,
    /// in key order (descending if `rev`).
    pub fn cursor(
        &self,
        start: Bound<&[u8]>,
        end: Bound<&[u8]>,
        snapshot: u64,
        rev: bool,
    ) -> OverlayCursor {
        OverlayCursor::new(&self.layers, start, end, snapshot, rev)
    }

    /// The overlay with its active layer frozen, and an empty one in front.
    pub fn freeze(&self) -> Overlay {
        if self.active().is_none_or(PMap::is_empty) {
            return self.clone();
        }
        let mut layers = Vec::with_capacity(self.layers.len() + 1);
        layers.push(Layer::default());
        layers.extend(self.layers.iter().cloned());
        Overlay {
            layers,
            active_changes: 0,
            frozen_changes: self.frozen_changes + self.active_changes,
        }
    }

    /// The state, as of `through`, of every key the frozen layers' versions
    /// after `after` wrote, sorted by key: what applying them to the tree
    /// in order would leave.
    pub fn collect_frozen(&self, after: u64, through: u64) -> Vec<Change> {
        let frozen = self.layers.get(1..).unwrap_or_default();
        let mut cursor =
            OverlayCursor::new(frozen, Bound::Unbounded, Bound::Unbounded, through, false);
        let mut out = Vec::new();
        while let Some(v) = cursor.next_version() {
            if v.txn > after {
                out.push((v.key.clone(), v.value.clone()));
            }
        }
        out
    }

    /// The frozen layers without the versions `≤ through`, merged into one
    /// if there are many. Builds new layers, so the overlay is unchanged.
    pub fn trim_frozen(&self, through: u64) -> Frozen {
        let mut layers = Vec::new();
        let mut changes = 0;
        for layer in self.layers.get(1..).unwrap_or_default() {
            let mut trimmed = Vec::with_capacity(layer.len());
            let mut changed = false;
            for head in layer.items() {
                match trim_chain(&head, through) {
                    Some(kept) => {
                        changed |= !Arc::ptr_eq(&kept, &head);
                        changes += kept.chain_len();
                        trimmed.push(kept);
                    }
                    None => changed = true,
                }
            }
            if trimmed.is_empty() {
                continue;
            }
            layers.push(if changed {
                Layer::from_sorted(trimmed)
            } else {
                layer.clone()
            });
        }
        if layers.len() > MAX_FROZEN {
            layers = vec![merge_layers(&layers)];
        }
        Frozen { layers, changes }
    }

    /// The overlay with its frozen layers replaced by `frozen`, which must
    /// come from [`Overlay::trim_frozen`] of an overlay whose frozen layers
    /// are this one's: only the active layer changes between the two.
    pub fn with_frozen(&self, frozen: Frozen) -> Overlay {
        let mut layers = Vec::with_capacity(frozen.layers.len() + 1);
        layers.push(self.active().cloned().unwrap_or_default());
        layers.extend(frozen.layers);
        Overlay {
            layers,
            active_changes: self.active_changes,
            frozen_changes: frozen.changes,
        }
    }

    /// Versions in the overlay.
    pub fn change_count(&self) -> usize {
        self.active_changes + self.frozen_changes
    }

    /// Layers, counting the active one.
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.change_count() == 0
    }
}

/// Frozen layers trimmed by a fold: see [`Overlay::trim_frozen`].
pub struct Frozen {
    layers: Vec<Layer>,
    changes: usize,
}

/// The chain from `head` without its versions `≤ through`: `head` itself
/// if it has none, `None` if every version is.
fn trim_chain(head: &Arc<Version>, through: u64) -> Option<Arc<Version>> {
    if head.txn <= through {
        return None;
    }
    let mut kept = Vec::new();
    let mut v = Some(head);
    while let Some(version) = v.filter(|v| v.txn > through) {
        kept.push(version);
        v = version.older.as_ref();
    }
    if v.is_none() {
        return Some(head.clone()); // nothing to drop
    }
    // Rebuild the newer part, oldest first.
    let mut older = None;
    for version in kept.into_iter().rev() {
        older = Some(Arc::new(Version {
            key: version.key.clone(),
            txn: version.txn,
            value: version.value.clone(),
            older,
        }));
    }
    older
}

/// One layer holding the versions of `layers` (newest first), whose
/// transactions are disjoint ranges.
fn merge_layers(layers: &[Layer]) -> Layer {
    let mut by_key: BTreeMap<Key, Vec<Arc<Version>>> = BTreeMap::new();
    for layer in layers {
        for head in layer.items() {
            by_key.entry(head.key.clone()).or_default().push(head);
        }
    }
    let heads = by_key
        .into_values()
        .map(|heads| {
            // Newest layer first: append each older chain under the newer.
            let mut heads = heads.into_iter().rev();
            let mut chain = heads.next().expect("at least one");
            for newer in heads {
                let mut versions = Vec::new();
                let mut v = Some(&newer);
                while let Some(version) = v {
                    versions.push(version);
                    v = version.older.as_ref();
                }
                for version in versions.into_iter().rev() {
                    chain = Arc::new(Version {
                        key: version.key.clone(),
                        txn: version.txn,
                        value: version.value.clone(),
                        older: Some(chain),
                    });
                }
            }
            chain
        })
        .collect();
    Layer::from_sorted(heads)
}

/// The versions that decide keys at a snapshot, across layers, in key
/// order: see [`Overlay::cursor`]. Keys whose versions are all newer than
/// the snapshot are skipped: the tree decides them. It holds the layers'
/// nodes it is on, so it needs no lock.
pub struct OverlayCursor {
    cursors: Vec<Cursor<Version>>,
    snapshot: u64,
    rev: bool,
    /// The next deciding version, found ahead of time.
    ready: Option<Arc<Version>>,
}

impl OverlayCursor {
    fn new(
        layers: &[Layer],
        start: Bound<&[u8]>,
        end: Bound<&[u8]>,
        snapshot: u64,
        rev: bool,
    ) -> Self {
        let cursors = if crate::storage::is_empty_range(start, end) {
            Vec::new()
        } else {
            layers
                .iter()
                .filter(|l| !l.is_empty())
                .map(|l| Cursor::new(l, start, end, rev))
                .collect()
        };
        let mut cursor = OverlayCursor {
            cursors,
            snapshot,
            rev,
            ready: None,
        };
        cursor.fill();
        cursor
    }

    /// An empty cursor.
    pub fn empty() -> Self {
        OverlayCursor {
            cursors: Vec::new(),
            snapshot: 0,
            rev: false,
            ready: None,
        }
    }

    /// Finds the next key some layer decides at the snapshot.
    fn fill(&mut self) {
        if let [cursor] = self.cursors.as_mut_slice() {
            // One layer, the usual case: its chains decide alone.
            while self.ready.is_none() {
                let Some(v) = cursor.peek() else { return };
                self.ready = v.at(self.snapshot).cloned();
                cursor.advance();
            }
            return;
        }
        while self.ready.is_none() {
            // The next key over all layers.
            let rev = self.rev;
            let Some(next) = self
                .cursors
                .iter()
                .filter_map(Cursor::peek)
                .reduce(|a, b| if (b.key < a.key) != rev { b } else { a })
                .cloned()
            else {
                return;
            };
            // Layers are newest first: the first with a version at or before
            // the snapshot decides.
            for cursor in &mut self.cursors {
                if let Some(v) = cursor.peek().filter(|v| v.key == next.key) {
                    if self.ready.is_none() {
                        self.ready = v.at(self.snapshot).cloned();
                    }
                    cursor.advance();
                }
            }
        }
    }

    /// The key of the next deciding version.
    pub fn peek_key(&self) -> Option<&[u8]> {
        self.ready.as_ref().map(|v| v.key.as_slice())
    }

    /// Takes the next deciding version, which may be a delete.
    pub fn next_version(&mut self) -> Option<Arc<Version>> {
        let v = self.ready.take()?;
        self.fill();
        Some(v)
    }
}

/// The numbers of the open write snapshots, with how many are open at
/// each.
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

    fn read(o: &Overlay, key: &str, snapshot: u64) -> Option<Option<Data>> {
        o.read(key.as_bytes(), snapshot).map(|v| v.value.clone())
    }

    fn scan(o: &Overlay, snapshot: u64, rev: bool) -> Vec<(Key, Option<Data>)> {
        let mut c = o.cursor(Bound::Unbounded, Bound::Unbounded, snapshot, rev);
        std::iter::from_fn(|| c.next_version())
            .map(|v| (v.key.clone(), v.value.clone()))
            .collect()
    }

    #[test]
    fn reads_the_newest_version_at_or_before_the_snapshot() {
        let o = Overlay::default()
            .insert(5, vec![put("a", "5")])
            .insert(7, vec![del("a"), put("b", "7")])
            .insert(9, vec![put("a", "9")]);
        assert_eq!(read(&o, "a", 4), None, "older than the overlay");
        assert_eq!(read(&o, "a", 5), Some(Some(d("5"))));
        assert_eq!(read(&o, "a", 8), Some(None), "deleted at 7");
        assert_eq!(read(&o, "a", 100), Some(Some(d("9"))));
        assert_eq!(read(&o, "zz", 100), None);
        assert_eq!(o.newest_txn(b"a"), Some(9));
        assert_eq!(o.newest_txn(b"b"), Some(7));
        assert_eq!(o.change_count(), 4);

        assert_eq!(scan(&o, 4, false), vec![]);
        let at7 = vec![(b"a".to_vec(), None), (b"b".to_vec(), Some(d("7")))];
        assert_eq!(scan(&o, 7, false), at7);
        let mut rev = at7;
        rev.reverse();
        assert_eq!(scan(&o, 7, true), rev);
        // Bounds that BTreeMap::range would panic on.
        for (a, b) in [
            (Bound::Included(&b"b"[..]), Bound::Excluded(&b"a"[..])),
            (Bound::Excluded(&b"a"[..]), Bound::Excluded(&b"a"[..])),
        ] {
            assert!(o.cursor(a, b, 100, false).next_version().is_none());
        }
    }

    #[test]
    fn an_overlay_never_changes_once_built() {
        let a = Overlay::default().insert(1, vec![put("k", "1")]);
        let b = a.insert(2, vec![put("k", "2"), put("x", "2")]);
        let c = b.freeze().insert(3, vec![del("k")]);
        assert_eq!(read(&a, "k", 9), Some(Some(d("1"))));
        assert_eq!(read(&a, "x", 9), None);
        assert_eq!(read(&b, "k", 9), Some(Some(d("2"))));
        assert_eq!(read(&c, "k", 9), Some(None));
        assert_eq!(
            read(&c, "k", 2),
            Some(Some(d("2"))),
            "from the frozen layer"
        );
    }

    #[test]
    fn layers_decide_newest_first() {
        let o = Overlay::default()
            .insert(1, vec![put("a", "1"), put("b", "1")])
            .freeze()
            .insert(2, vec![put("a", "2")])
            .freeze()
            .insert(3, vec![del("b"), put("c", "3")]);
        assert_eq!(o.layer_count(), 3);
        assert_eq!(
            scan(&o, 2, false),
            vec![(b"a".to_vec(), Some(d("2"))), (b"b".to_vec(), Some(d("1")))]
        );
        assert_eq!(
            scan(&o, 3, false),
            vec![
                (b"a".to_vec(), Some(d("2"))),
                (b"b".to_vec(), None),
                (b"c".to_vec(), Some(d("3")))
            ]
        );
        assert_eq!(o.newest_txn(b"b"), Some(3));
    }

    #[test]
    fn folds_collect_and_trim_the_frozen_layers() {
        let o = Overlay::default()
            .insert(1, vec![put("a", "1"), put("b", "1")])
            .insert(2, vec![put("a", "2")])
            .insert(3, vec![del("b"), put("c", "3")])
            .freeze()
            .insert(4, vec![put("a", "4")]);
        // The state as of 2, sorted by key, one change per key; the active
        // layer is not collected.
        assert_eq!(o.collect_frozen(0, 2), vec![put("a", "2"), put("b", "1")]);
        assert_eq!(o.collect_frozen(1, 2), vec![put("a", "2")]);
        assert_eq!(o.collect_frozen(0, 9).len(), 3);

        let trimmed = o.with_frozen(o.trim_frozen(2));
        // `b` keeps its delete at 3, `c` its put; `a` moved to the tree,
        // apart from the active layer's version.
        assert_eq!(read(&trimmed, "a", 3), None, "the tree decides");
        assert_eq!(read(&trimmed, "a", 4), Some(Some(d("4"))));
        assert_eq!(read(&trimmed, "b", 3), Some(None));
        assert_eq!(read(&trimmed, "b", 2), None, "trimmed");
        assert_eq!(trimmed.change_count(), 3);
        // The original is unchanged.
        assert_eq!(read(&o, "a", 2), Some(Some(d("2"))));

        let empty = o.with_frozen(o.trim_frozen(3));
        assert_eq!(empty.layer_count(), 1, "only the active layer is left");
        assert_eq!(empty.change_count(), 1);
    }

    #[test]
    fn many_frozen_layers_merge_into_one() {
        let mut o = Overlay::default();
        for txn in 1..=10 {
            o = o.insert(txn, vec![put("k", &txn.to_string())]).freeze();
        }
        o = o.with_frozen(o.trim_frozen(3));
        assert_eq!(o.layer_count(), 2, "the active layer and one merged layer");
        for s in 4..=10 {
            assert_eq!(read(&o, "k", s), Some(Some(d(&s.to_string()))));
        }
        assert_eq!(read(&o, "k", 3), None);
        assert_eq!(o.change_count(), 7);
    }

    #[test]
    fn large_inserts_merge_with_the_active_layer() {
        let keys = |r: std::ops::Range<u32>, txn: u32| -> Vec<Change> {
            r.map(|i| (format!("k{i:05}").into_bytes(), Some(d(&txn.to_string()))))
                .collect()
        };
        let o = Overlay::default()
            .insert(1, keys(0..100, 1))
            .insert(2, keys(50..60, 2)) // merged: 10 >= 100 / 8
            .insert(3, keys(55..56, 3)); // path copy
        assert_eq!(read(&o, "k00055", 9), Some(Some(d("3"))));
        assert_eq!(read(&o, "k00055", 2), Some(Some(d("2"))));
        assert_eq!(read(&o, "k00055", 1), Some(Some(d("1"))));
        assert_eq!(read(&o, "k00099", 9), Some(Some(d("1"))));
        assert_eq!(o.change_count(), 111);
    }

    #[test]
    fn a_long_chain_drops_without_recursing() {
        let mut o = Overlay::default();
        for txn in 1..=200_000 {
            o = o.insert(txn, vec![put("k", "v")]);
        }
        drop(o);
    }
}
