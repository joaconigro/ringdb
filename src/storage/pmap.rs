//! A persistent (copy-on-write) B+tree of items sorted by key, for the
//! version overlay (see [`crate::storage::mvcc`]).
//!
//! Nodes never change once built. An update copies the nodes on the paths
//! it changes and returns a new map that shares every other node with the
//! old one, so a reader that holds a map reads it with no lock however the
//! map is updated meanwhile, and a copy of a map costs one reference count.
//!
//! Items are `Arc`s, which nodes share, so copying a node copies pointers,
//! never keys or values. An internal node's separators are items too: the
//! first item of each child but the first, as it was when the separator was
//! made. A separator only routes keys, so it may outlive its item's place in
//! the leaf.

use std::ops::Bound;
use std::sync::Arc;

/// Items or children per node.
const MAX: usize = 32;

/// An item with a key.
pub trait Keyed {
    fn key(&self) -> &[u8];
}

/// A persistent map of items by key: see the module documentation.
pub struct PMap<T> {
    root: Option<Arc<PNode<T>>>,
    len: usize,
}

impl<T> Clone for PMap<T> {
    fn clone(&self) -> Self {
        PMap {
            root: self.root.clone(),
            len: self.len,
        }
    }
}

impl<T> Default for PMap<T> {
    fn default() -> Self {
        PMap { root: None, len: 0 }
    }
}

impl<T> std::fmt::Debug for PMap<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PMap").field("len", &self.len).finish()
    }
}

enum PNode<T> {
    Leaf(Vec<Arc<T>>),
    /// `seps[i]` routes keys at or after its key to `children[i + 1]`.
    Internal {
        seps: Vec<Arc<T>>,
        children: Vec<Arc<PNode<T>>>,
    },
}

impl<T: Keyed> PNode<T> {
    /// The child of an internal node that holds `key`.
    fn child_for(seps: &[Arc<T>], key: &[u8]) -> usize {
        seps.partition_point(|s| s.key() <= key)
    }

    fn first(&self) -> &Arc<T> {
        match self {
            PNode::Leaf(items) => &items[0],
            PNode::Internal { children, .. } => children[0].first(),
        }
    }
}

impl<T: Keyed> PMap<T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// A map of `items`, which must be sorted by key with no key twice.
    pub fn from_sorted(items: Vec<Arc<T>>) -> Self {
        debug_assert!(items.windows(2).all(|w| w[0].key() < w[1].key()));
        let len = items.len();
        if items.is_empty() {
            return PMap::default();
        }
        let mut level: Vec<Arc<PNode<T>>> = split_even(items)
            .into_iter()
            .map(|items| Arc::new(PNode::Leaf(items)))
            .collect();
        while level.len() > 1 {
            level = group(level);
        }
        PMap {
            root: level.pop(),
            len,
        }
    }

    /// The item with key `key`.
    pub fn get(&self, key: &[u8]) -> Option<&Arc<T>> {
        let mut node = self.root.as_deref()?;
        loop {
            match node {
                PNode::Leaf(items) => {
                    return items
                        .binary_search_by(|it| it.key().cmp(key))
                        .ok()
                        .map(|i| &items[i]);
                }
                PNode::Internal { seps, children } => {
                    node = &children[PNode::child_for(seps, key)];
                }
            }
        }
    }

    /// A new map with `inputs` added. `inputs` must be sorted by
    /// `key_of`, with no key twice. `make` builds the item for an input,
    /// given the item it replaces, if any.
    pub fn upsert<I>(
        &self,
        inputs: Vec<I>,
        key_of: impl Fn(&I) -> &[u8],
        mut make: impl FnMut(Option<&Arc<T>>, I) -> Arc<T>,
    ) -> Self {
        debug_assert!(inputs.windows(2).all(|w| key_of(&w[0]) < key_of(&w[1])));
        if inputs.is_empty() {
            return self.clone();
        }
        let Some(root) = &self.root else {
            let items = inputs.into_iter().map(|i| make(None, i)).collect();
            return PMap::from_sorted(items);
        };
        let mut added = 0;
        let mut pieces = upsert_node(root, inputs, &key_of, &mut make, &mut added);
        while pieces.len() > 1 {
            pieces = group(pieces);
        }
        PMap {
            root: pieces.pop(),
            len: self.len + added,
        }
    }

    /// Every item, in key order.
    pub fn items(&self) -> Cursor<T> {
        Cursor::new(self, Bound::Unbounded, Bound::Unbounded, false)
    }
}

/// Splits `items` into nodes of at most `MAX`, as even as can be.
fn split_even<X>(items: Vec<X>) -> Vec<Vec<X>> {
    let n = items.len().div_ceil(MAX).max(1);
    let (base, extra) = (items.len() / n, items.len() % n);
    let mut out = Vec::with_capacity(n);
    let mut items = items.into_iter();
    for i in 0..n {
        let take = base + usize::from(i < extra);
        out.push(items.by_ref().take(take).collect());
    }
    out
}

/// Groups nodes of one level under parents.
fn group<T: Keyed>(nodes: Vec<Arc<PNode<T>>>) -> Vec<Arc<PNode<T>>> {
    split_even(nodes)
        .into_iter()
        .map(|children| {
            let seps = children[1..].iter().map(|c| c.first().clone()).collect();
            Arc::new(PNode::Internal { seps, children })
        })
        .collect()
}

/// Adds sorted `inputs` under `node`, returning the node's replacement: one
/// node, or several if it split.
fn upsert_node<T: Keyed, I>(
    node: &PNode<T>,
    inputs: Vec<I>,
    key_of: &impl Fn(&I) -> &[u8],
    make: &mut impl FnMut(Option<&Arc<T>>, I) -> Arc<T>,
    added: &mut usize,
) -> Vec<Arc<PNode<T>>> {
    match node {
        PNode::Leaf(items) => {
            let mut out = Vec::with_capacity(items.len() + inputs.len());
            let mut old = items.iter().peekable();
            for input in inputs {
                while let Some(it) = old.next_if(|it| it.key() < key_of(&input)) {
                    out.push(it.clone());
                }
                let existing = old.next_if(|it| it.key() == key_of(&input));
                if existing.is_none() {
                    *added += 1;
                }
                out.push(make(existing, input));
            }
            out.extend(old.cloned());
            if out.len() <= MAX {
                return vec![Arc::new(PNode::Leaf(out))];
            }
            split_even(out)
                .into_iter()
                .map(|items| Arc::new(PNode::Leaf(items)))
                .collect()
        }
        PNode::Internal { seps, children } => {
            let mut new_seps = Vec::with_capacity(seps.len() + 1);
            let mut new_children = Vec::with_capacity(children.len() + 1);
            let mut inputs = inputs.into_iter().peekable();
            for (i, child) in children.iter().enumerate() {
                if i > 0 {
                    new_seps.push(seps[i - 1].clone());
                }
                let mut group = Vec::new();
                while let Some(input) =
                    inputs.next_if(|input| PNode::child_for(seps, key_of(input)) == i)
                {
                    group.push(input);
                }
                if group.is_empty() {
                    new_children.push(child.clone());
                    continue;
                }
                let pieces = upsert_node(child, group, key_of, make, added);
                for (j, piece) in pieces.into_iter().enumerate() {
                    if j > 0 {
                        new_seps.push(piece.first().clone());
                    }
                    new_children.push(piece);
                }
            }
            debug_assert!(inputs.next().is_none());
            if new_children.len() <= MAX {
                return vec![Arc::new(PNode::Internal {
                    seps: new_seps,
                    children: new_children,
                })];
            }
            // Split the children evenly; the separators between parts move
            // up to the caller as the parts' first items.
            split_even(new_children)
                .into_iter()
                .map(|children| {
                    let seps = children[1..].iter().map(|c| c.first().clone()).collect();
                    Arc::new(PNode::Internal { seps, children })
                })
                .collect()
        }
    }
}

/// A position in a map, moving forward or backward within bounds. It holds
/// the nodes on its path, so it does not borrow the map.
pub struct Cursor<T> {
    /// Root first: each node and the index taken in it.
    stack: Vec<(Arc<PNode<T>>, usize)>,
    /// The bound the cursor moves toward: the end going forward, the start
    /// in reverse.
    limit: Bound<Vec<u8>>,
    rev: bool,
}

impl<T: Keyed> Cursor<T> {
    /// A cursor at the first item within the bounds (the last, if `rev`).
    pub fn new(map: &PMap<T>, start: Bound<&[u8]>, end: Bound<&[u8]>, rev: bool) -> Self {
        let limit = if rev { start } else { end }.map(<[u8]>::to_vec);
        let mut cursor = Cursor {
            stack: Vec::new(),
            limit,
            rev,
        };
        if let Some(root) = &map.root {
            if rev {
                cursor.seek_back(root.clone(), end);
            } else {
                cursor.seek(root.clone(), start);
            }
        }
        cursor
    }

    fn seek(&mut self, mut node: Arc<PNode<T>>, start: Bound<&[u8]>) {
        loop {
            match &*node {
                PNode::Internal { seps, .. } => {
                    let i = match start {
                        Bound::Unbounded => 0,
                        Bound::Included(k) | Bound::Excluded(k) => PNode::child_for(seps, k),
                    };
                    let child = child_at(&node, i);
                    self.stack.push((node, i));
                    node = child;
                }
                PNode::Leaf(items) => {
                    let i = items.partition_point(|it| match start {
                        Bound::Unbounded => false,
                        Bound::Included(k) => it.key() < k,
                        Bound::Excluded(k) => it.key() <= k,
                    });
                    let past_end = i == items.len();
                    self.stack.push((node, i));
                    if past_end {
                        self.step_leaf();
                    }
                    return;
                }
            }
        }
    }

    fn seek_back(&mut self, mut node: Arc<PNode<T>>, end: Bound<&[u8]>) {
        loop {
            match &*node {
                PNode::Internal { seps, children } => {
                    let i = match end {
                        Bound::Unbounded => children.len() - 1,
                        Bound::Included(k) => seps.partition_point(|s| s.key() <= k),
                        Bound::Excluded(k) => seps.partition_point(|s| s.key() < k),
                    };
                    let child = child_at(&node, i);
                    self.stack.push((node, i));
                    node = child;
                }
                PNode::Leaf(items) => {
                    // One past the last item within the end bound.
                    let n = items.partition_point(|it| match end {
                        Bound::Unbounded => true,
                        Bound::Included(k) => it.key() <= k,
                        Bound::Excluded(k) => it.key() < k,
                    });
                    self.stack.push((node, n));
                    if n == 0 {
                        self.step_leaf();
                    } else {
                        self.stack.last_mut().expect("pushed").1 = n - 1;
                    }
                    return;
                }
            }
        }
    }

    /// Moves from a used-up leaf to the next one in the cursor's direction,
    /// or empties the stack at the end of the map.
    fn step_leaf(&mut self) {
        self.stack.pop();
        while let Some((node, i)) = self.stack.last_mut() {
            let PNode::Internal { children, .. } = &**node else {
                unreachable!("leaves are only on top")
            };
            let next = if self.rev {
                i.checked_sub(1)
            } else {
                Some(*i + 1).filter(|n| *n < children.len())
            };
            let Some(next) = next else {
                self.stack.pop();
                continue;
            };
            *i = next;
            let mut child = children[next].clone();
            // Descend to the edge of the new subtree.
            loop {
                match &*child {
                    PNode::Internal { children, .. } => {
                        let j = if self.rev { children.len() - 1 } else { 0 };
                        let grandchild = children[j].clone();
                        self.stack.push((child, j));
                        child = grandchild;
                    }
                    PNode::Leaf(items) => {
                        let j = if self.rev { items.len() - 1 } else { 0 };
                        self.stack.push((child, j));
                        return;
                    }
                }
            }
        }
    }

    /// The item at the cursor, if it is within the bounds.
    pub fn peek(&self) -> Option<&Arc<T>> {
        let (node, i) = self.stack.last()?;
        let PNode::Leaf(items) = &**node else {
            unreachable!("a cursor rests on a leaf")
        };
        let item = &items[*i];
        let within = match (&self.limit, self.rev) {
            (Bound::Unbounded, _) => true,
            (Bound::Included(k), false) => item.key() <= k.as_slice(),
            (Bound::Excluded(k), false) => item.key() < k.as_slice(),
            (Bound::Included(k), true) => item.key() >= k.as_slice(),
            (Bound::Excluded(k), true) => item.key() > k.as_slice(),
        };
        within.then_some(item)
    }

    /// Moves to the next item in the cursor's direction.
    pub fn advance(&mut self) {
        let Some((node, i)) = self.stack.last_mut() else {
            return;
        };
        let PNode::Leaf(items) = &**node else {
            unreachable!("a cursor rests on a leaf")
        };
        let next = if self.rev {
            i.checked_sub(1)
        } else {
            Some(*i + 1).filter(|n| *n < items.len())
        };
        match next {
            Some(n) => *i = n,
            None => self.step_leaf(),
        }
    }
}

impl<T: Keyed> Iterator for Cursor<T> {
    type Item = Arc<T>;

    fn next(&mut self) -> Option<Arc<T>> {
        let item = self.peek()?.clone();
        self.advance();
        Some(item)
    }
}

fn child_at<T>(node: &Arc<PNode<T>>, i: usize) -> Arc<PNode<T>> {
    match &**node {
        PNode::Internal { children, .. } => children[i].clone(),
        PNode::Leaf(_) => unreachable!("only internal nodes have children"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use std::collections::BTreeMap;

    #[derive(Debug)]
    struct Item {
        key: Vec<u8>,
        value: u32,
    }

    impl Keyed for Item {
        fn key(&self) -> &[u8] {
            &self.key
        }
    }

    fn insert(map: &PMap<Item>, batch: &BTreeMap<Vec<u8>, u32>) -> PMap<Item> {
        map.upsert(
            batch.iter().map(|(k, v)| (k.clone(), *v)).collect(),
            |(k, _)| k,
            |_, (key, value)| Arc::new(Item { key, value }),
        )
    }

    fn contents(c: Cursor<Item>) -> Vec<(Vec<u8>, u32)> {
        c.map(|it| (it.key.clone(), it.value)).collect()
    }

    fn bound(b: Option<(bool, u16)>) -> Bound<Vec<u8>> {
        match b {
            None => Bound::Unbounded,
            Some((true, k)) => Bound::Included(k.to_be_bytes().to_vec()),
            Some((false, k)) => Bound::Excluded(k.to_be_bytes().to_vec()),
        }
    }

    fn as_ref(b: &Bound<Vec<u8>>) -> Bound<&[u8]> {
        b.as_ref().map(Vec::as_slice)
    }

    proptest! {
        #[test]
        fn matches_a_btreemap(
            batches in prop::collection::vec(
                prop::collection::btree_map(0u16..3000, any::<u32>(), 0..200), 1..12),
            ranges in prop::collection::vec(
                (prop::option::of((any::<bool>(), 0u16..3000)),
                 prop::option::of((any::<bool>(), 0u16..3000))), 1..10),
        ) {
            let mut map = PMap::default();
            let mut model = BTreeMap::new();
            let mut versions = Vec::new();
            for batch in &batches {
                let batch: BTreeMap<Vec<u8>, u32> =
                    batch.iter().map(|(k, v)| (k.to_be_bytes().to_vec(), *v)).collect();
                versions.push((map.clone(), model.clone()));
                map = insert(&map, &batch);
                model.extend(batch.clone());
                prop_assert_eq!(map.len(), model.len());
            }
            versions.push((map.clone(), model.clone()));
            // Every version, including the old ones, reads as it was.
            for (map, model) in &versions {
                let all: Vec<_> = model.iter().map(|(k, v)| (k.clone(), *v)).collect();
                prop_assert_eq!(contents(map.items()), all.clone());
                let rebuilt = PMap::from_sorted(map.items().collect());
                prop_assert_eq!(contents(rebuilt.items()), all);
                for (k, v) in model {
                    prop_assert_eq!(map.get(k).map(|it| it.value), Some(*v));
                }
                prop_assert!(map.get(&[0xff, 0xff, 0xff]).is_none());
                for (start, end) in &ranges {
                    let (start, end) = (bound(*start), bound(*end));
                    let empty = crate::storage::is_empty_range(as_ref(&start), as_ref(&end));
                    let want: Vec<_> = if empty {
                        Vec::new()
                    } else {
                        model
                            .range::<Vec<u8>, _>((start.clone(), end.clone()))
                            .map(|(k, v)| (k.clone(), *v))
                            .collect()
                    };
                    let fwd = Cursor::new(map, as_ref(&start), as_ref(&end), false);
                    prop_assert_eq!(contents(fwd), want.clone());
                    let rev = Cursor::new(map, as_ref(&start), as_ref(&end), true);
                    let mut want_rev = want;
                    want_rev.reverse();
                    prop_assert_eq!(contents(rev), want_rev);
                }
            }
        }
    }

    #[test]
    fn upsert_passes_the_replaced_item() {
        let keys = |r: std::ops::Range<u32>| -> BTreeMap<Vec<u8>, u32> {
            r.map(|i| (i.to_be_bytes().to_vec(), i)).collect()
        };
        let map = insert(&PMap::default(), &keys(0..1000));
        let mut seen = Vec::new();
        let map = map.upsert(
            keys(990..1010).into_iter().collect(),
            |(k, _)| k,
            |old, (key, value)| {
                seen.push(old.map(|o| o.value));
                Arc::new(Item {
                    key,
                    value: value + 1,
                })
            },
        );
        assert_eq!(map.len(), 1010);
        let expected: Vec<_> = (990..1010).map(|i| (i < 1000).then_some(i)).collect();
        assert_eq!(seen, expected);
    }
}
