//! The Bε-tree: a B-tree whose internal nodes buffer pending writes.
//!
//! # Shape
//!
//! - A **leaf** holds sorted `(key, value)` pairs.
//! - An **internal node** holds pivot keys, child page ids, and a **buffer**
//!   of messages (`Put` or `Delete`), sorted by key with at most one message
//!   per key. Child `i` covers keys in `[pivots[i-1], pivots[i])`.
//!
//! # Writes
//!
//! A write is a message added to the root's buffer. Only when a node outgrows
//! its page does it **flush**: it moves every message bound for its busiest
//! child one level down, in one batch. That batching is what brings writes
//! close to LSM-tree speed while the tree keeps a B-tree's shape for reads.
//! A message that reaches a leaf is applied to it. Leaves and internal nodes
//! split when they outgrow a page, and an internal node also splits when its
//! pivots take more than half a page, so its buffer always has room.
//!
//! **Invariant:** the newest message for a key is the highest one in the
//! tree. A new message replaces any message for its key in the root, and a
//! flushed message replaces any message for its key in the child.
//!
//! # Reads
//!
//! A point read walks from the root to a leaf and returns the first message
//! (or leaf entry) it meets for the key. A range read merges each node's
//! buffered messages over the results from its children.
//!
//! # Copy-on-write
//!
//! A node changed in a transaction is kept in memory (`dirty`) under a page id
//! from [`Pager::allocate`], and the page it replaces is released with
//! [`Pager::free`]. The pager keeps that page untouched until the next commit,
//! so a crash before then leaves the last commit intact. A node changed twice
//! in one transaction is not copied twice. [`BeTree::commit`] writes the dirty
//! nodes, then the header.
//!
//! # Page cache
//!
//! Committed nodes are cached decoded (see [`ClockCache`]), so a hot path
//! through the tree costs no I/O and no decoding. Copy-on-write makes the
//! cache simple to keep correct: a committed page never changes while it is
//! live. Its id only gets new contents after the page is freed and reused,
//! and then:
//!
//! - until the next commit, the new node is in the dirty set, which reads
//!   check before the cache;
//! - the commit writes the node and puts it in the cache under its id,
//!   replacing whatever was there.
//!
//! On top of that, every free goes through `take`, which evicts the page, so
//! the cache holds only live, committed nodes and no memory goes to dead ones.
//! [`BeTree::check`] verifies this: every cached page must be reachable and
//! match the disk.
//!
//! # Limits (for now)
//!
//! - Keys are at most 1/8 of a page, and a key plus its value at most 1/4 of a
//!   page (about 1 KiB with 4 KiB pages). Larger values need overflow pages.
//! - Deletes remove empty nodes but never merge underfull ones, so a tree that
//!   shrinks a lot keeps sparse leaves.
//! - Range reads collect their results instead of streaming them.

use std::collections::{HashMap, HashSet};
use std::ops::{Bound, Deref};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::error::{Error, Result};
use crate::storage::cache::{CacheStats, ClockCache};
use crate::storage::format::{PageId, Pager};
use crate::storage::vfs::Storage;

type Key = Vec<u8>;
type Val = Vec<u8>;

#[derive(Debug, Clone, PartialEq, Eq)]
enum Msg {
    Put(Val),
    Delete,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Node {
    Leaf {
        entries: Vec<(Key, Val)>,
    },
    Internal {
        pivots: Vec<Key>,
        children: Vec<PageId>,
        buffer: Vec<(Key, Msg)>,
    },
}

// Page encoding. Every node starts with a 5-byte header:
//   leaf:     [1][count: u16][0: u16], then count × [klen: u16][vlen: u16][key][value]
//   internal: [2][children: u16][messages: u16], then children × [id: u64],
//             (children - 1) × [klen: u16][key],
//             messages × [tag: u8][klen: u16][key] and, for a put, [vlen: u16][value]
const LEAF: u8 = 1;
const INTERNAL: u8 = 2;
const TAG_PUT: u8 = 0;
const TAG_DELETE: u8 = 1;
const NODE_HEADER: usize = 5;

fn leaf_entry_size(k: &[u8], v: &[u8]) -> usize {
    4 + k.len() + v.len()
}

fn msg_size(k: &[u8], m: &Msg) -> usize {
    3 + k.len()
        + match m {
            Msg::Put(v) => 2 + v.len(),
            Msg::Delete => 0,
        }
}

impl Node {
    /// Bytes used by the header, child ids and pivots: everything but the buffer.
    fn pivot_bytes(&self) -> usize {
        match self {
            Node::Leaf { .. } => NODE_HEADER,
            Node::Internal {
                pivots, children, ..
            } => {
                NODE_HEADER + 8 * children.len() + pivots.iter().map(|p| 2 + p.len()).sum::<usize>()
            }
        }
    }

    fn size(&self) -> usize {
        match self {
            Node::Leaf { entries } => {
                NODE_HEADER
                    + entries
                        .iter()
                        .map(|(k, v)| leaf_entry_size(k, v))
                        .sum::<usize>()
            }
            Node::Internal { buffer, .. } => {
                self.pivot_bytes() + buffer.iter().map(|(k, m)| msg_size(k, m)).sum::<usize>()
            }
        }
    }

    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.size());
        let u16_of = |n: usize| {
            u16::try_from(n)
                .expect("bounded by the page size")
                .to_le_bytes()
        };
        match self {
            Node::Leaf { entries } => {
                out.push(LEAF);
                out.extend(u16_of(entries.len()));
                out.extend([0, 0]);
                for (k, v) in entries {
                    out.extend(u16_of(k.len()));
                    out.extend(u16_of(v.len()));
                    out.extend(k);
                    out.extend(v);
                }
            }
            Node::Internal {
                pivots,
                children,
                buffer,
            } => {
                out.push(INTERNAL);
                out.extend(u16_of(children.len()));
                out.extend(u16_of(buffer.len()));
                for c in children {
                    out.extend(c.to_le_bytes());
                }
                for p in pivots {
                    out.extend(u16_of(p.len()));
                    out.extend(p);
                }
                for (k, m) in buffer {
                    match m {
                        Msg::Put(v) => {
                            out.push(TAG_PUT);
                            out.extend(u16_of(k.len()));
                            out.extend(k);
                            out.extend(u16_of(v.len()));
                            out.extend(v);
                        }
                        Msg::Delete => {
                            out.push(TAG_DELETE);
                            out.extend(u16_of(k.len()));
                            out.extend(k);
                        }
                    }
                }
            }
        }
        debug_assert_eq!(out.len(), self.size());
        out
    }

    fn decode(id: PageId, page: &[u8]) -> Result<Node> {
        let bad = |what: &str| Error::Corrupt(format!("page {id}: {what}"));
        let mut r = Reader { buf: page, pos: 0 };
        let kind = r.u8()?;
        let a = r.u16()? as usize;
        let b = r.u16()? as usize;
        let node = match kind {
            LEAF => {
                let mut entries = Vec::with_capacity(a);
                for _ in 0..a {
                    let (kl, vl) = (r.u16()? as usize, r.u16()? as usize);
                    entries.push((r.bytes(kl)?.to_vec(), r.bytes(vl)?.to_vec()));
                }
                if !strictly_sorted(entries.iter().map(|(k, _)| k)) {
                    return Err(bad("leaf keys are not sorted"));
                }
                Node::Leaf { entries }
            }
            INTERNAL => {
                if a == 0 {
                    return Err(bad("internal node has no children"));
                }
                let children = (0..a).map(|_| r.u64()).collect::<Result<Vec<_>>>()?;
                let mut pivots = Vec::with_capacity(a - 1);
                for _ in 1..a {
                    let kl = r.u16()? as usize;
                    pivots.push(r.bytes(kl)?.to_vec());
                }
                let mut buffer = Vec::with_capacity(b);
                for _ in 0..b {
                    let tag = r.u8()?;
                    let kl = r.u16()? as usize;
                    let k = r.bytes(kl)?.to_vec();
                    let m = match tag {
                        TAG_PUT => {
                            let vl = r.u16()? as usize;
                            Msg::Put(r.bytes(vl)?.to_vec())
                        }
                        TAG_DELETE => Msg::Delete,
                        _ => return Err(bad("unknown message tag")),
                    };
                    buffer.push((k, m));
                }
                if !strictly_sorted(pivots.iter()) {
                    return Err(bad("pivots are not sorted"));
                }
                if !strictly_sorted(buffer.iter().map(|(k, _)| k)) {
                    return Err(bad("buffer is not sorted"));
                }
                Node::Internal {
                    pivots,
                    children,
                    buffer,
                }
            }
            _ => return Err(bad("unknown node type")),
        };
        Ok(node)
    }
}

fn strictly_sorted<'a>(keys: impl Iterator<Item = &'a Key>) -> bool {
    let mut prev: Option<&Key> = None;
    keys.into_iter()
        .all(|k| prev.replace(k).is_none_or(|p| p < k))
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let out = self
            .buf
            .get(self.pos..self.pos + n)
            .ok_or_else(|| Error::Corrupt("node runs past the end of its page".into()))?;
        self.pos += n;
        Ok(out)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.bytes(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.bytes(2)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
    }
}

/// Applies sorted messages to sorted leaf entries. Messages win over entries.
fn merge_into_entries(entries: Vec<(Key, Val)>, msgs: Vec<(Key, Msg)>) -> Vec<(Key, Val)> {
    let mut out = Vec::with_capacity(entries.len() + msgs.len());
    let mut entries = entries.into_iter().peekable();
    for (k, m) in msgs {
        while let Some(e) = entries.next_if(|(ek, _)| *ek < k) {
            out.push(e);
        }
        entries.next_if(|(ek, _)| *ek == k);
        if let Msg::Put(v) = m {
            out.push((k, v));
        }
    }
    out.extend(entries);
    out
}

/// Merges newer messages into a sorted buffer. Newer messages win.
fn merge_into_buffer(buffer: Vec<(Key, Msg)>, newer: Vec<(Key, Msg)>) -> Vec<(Key, Msg)> {
    let mut out = Vec::with_capacity(buffer.len() + newer.len());
    let mut old = buffer.into_iter().peekable();
    for (k, m) in newer {
        while let Some(e) = old.next_if(|(ok, _)| *ok < k) {
            out.push(e);
        }
        old.next_if(|(ok, _)| *ok == k);
        out.push((k, m));
    }
    out.extend(old);
    out
}

/// The range of `buffer` indexes holding messages for child `i`.
fn child_msgs(buffer: &[(Key, Msg)], pivots: &[Key], i: usize) -> std::ops::Range<usize> {
    let start = if i == 0 {
        0
    } else {
        buffer.partition_point(|(k, _)| *k < pivots[i - 1])
    };
    let end = match pivots.get(i) {
        Some(p) => buffer.partition_point(|(k, _)| k < p),
        None => buffer.len(),
    };
    start..end
}

fn after_start(k: &[u8], start: Bound<&[u8]>) -> bool {
    match start {
        Bound::Included(s) => k >= s,
        Bound::Excluded(s) => k > s,
        Bound::Unbounded => true,
    }
}

/// True if no key below `hi` (exclusive) can satisfy `start`.
fn ends_before(hi: &[u8], start: Bound<&[u8]>) -> bool {
    matches!(start, Bound::Included(s) | Bound::Excluded(s) if s >= hi)
}

fn before_end(k: &[u8], end: Bound<&[u8]>) -> bool {
    match end {
        Bound::Included(e) => k <= e,
        Bound::Excluded(e) => k < e,
        Bound::Unbounded => true,
    }
}

/// One node of the result of changing a subtree. `sep` is the node's lowest
/// key bound; it is ignored for the first piece, which keeps the old bound.
struct Piece {
    sep: Key,
    id: PageId,
}

/// A node borrowed from the dirty set or shared with the cache.
enum NodeRef<'a> {
    Dirty(&'a Node),
    Clean(Arc<Node>),
}

impl Deref for NodeRef<'_> {
    type Target = Node;
    fn deref(&self) -> &Node {
        match self {
            NodeRef::Dirty(node) => node,
            NodeRef::Clean(node) => node,
        }
    }
}

/// Pages the cache holds unless [`BeTree::set_cache_capacity`] says otherwise.
pub const DEFAULT_CACHE_PAGES: usize = 1024;

/// What [`BeTree::check`] found.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TreeStats {
    /// Pages reachable from the root.
    pub pages: usize,
    /// Levels from the root to the leaves (0 for an empty tree).
    pub depth: usize,
    /// Entries stored in leaves.
    pub leaf_entries: usize,
    /// Messages waiting in internal buffers.
    pub buffered_messages: usize,
}

/// An ordered map from byte keys to byte values, stored in one file.
///
/// Reads see the writes of the current, uncommitted transaction.
/// [`BeTree::commit`] makes them durable, and [`BeTree::rollback`] drops them.
/// If `put` or `delete` fails after it has started changing the tree, the
/// whole transaction is rolled back before the error is returned.
pub struct BeTree<S: Storage> {
    pager: Pager<S>,
    /// The current root, uncommitted changes included. 0 means empty.
    root: PageId,
    /// Nodes changed since the last commit, by their new page id.
    dirty: HashMap<PageId, Node>,
    /// Decoded committed nodes. A mutex so that reads through `&self` can
    /// fill it while the tree stays `Sync`.
    cache: Mutex<ClockCache<Arc<Node>>>,
}

impl<S: Storage> BeTree<S> {
    /// Creates an empty tree on empty `storage`.
    pub fn create(storage: S, page_size: u32) -> Result<Self> {
        Ok(Self::from_pager(Pager::create(storage, page_size)?))
    }

    /// Opens the tree stored in `storage`, recovering its last commit.
    pub fn open(storage: S) -> Result<Self> {
        Ok(Self::from_pager(Pager::open(storage)?))
    }

    fn from_pager(pager: Pager<S>) -> Self {
        BeTree {
            root: pager.header().root,
            pager,
            dirty: HashMap::new(),
            cache: Mutex::new(ClockCache::new(DEFAULT_CACHE_PAGES)),
        }
    }

    fn cache(&self) -> MutexGuard<'_, ClockCache<Arc<Node>>> {
        // The cache is consistent between calls, so a panic elsewhere while
        // it was locked leaves nothing broken.
        self.cache.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Empties the page cache and sets how many pages it may hold
    /// (0 disables it).
    pub fn set_cache_capacity(&mut self, pages: usize) {
        self.cache().reset(pages);
    }

    pub fn cache_stats(&self) -> CacheStats {
        self.cache().stats()
    }

    pub fn pager(&self) -> &Pager<S> {
        &self.pager
    }

    fn payload(&self) -> usize {
        self.pager.payload_size()
    }

    /// The longest key accepted.
    pub fn max_key_len(&self) -> usize {
        self.payload() / 8
    }

    /// The most bytes a key and its value may take together.
    pub fn max_entry_len(&self) -> usize {
        self.payload() / 4
    }

    // ---- reads ----

    fn load(&self, id: PageId) -> Result<NodeRef<'_>> {
        if let Some(node) = self.dirty.get(&id) {
            return Ok(NodeRef::Dirty(node));
        }
        if let Some(node) = self.cache().get(id) {
            return Ok(NodeRef::Clean(node.clone()));
        }
        // Read without holding the lock, so other readers are not blocked
        // on this page's I/O.
        let node = Arc::new(Node::decode(id, &self.pager.read_page(id)?)?);
        self.cache().insert(id, node.clone());
        Ok(NodeRef::Clean(node))
    }

    /// The value stored under `key`, if any.
    pub fn get(&self, key: &[u8]) -> Result<Option<Vec<u8>>> {
        let mut id = self.root;
        while id != 0 {
            let node = self.load(id)?;
            match &*node {
                Node::Leaf { entries } => {
                    return Ok(entries
                        .binary_search_by(|(k, _)| k.as_slice().cmp(key))
                        .ok()
                        .map(|i| entries[i].1.clone()));
                }
                Node::Internal {
                    pivots,
                    children,
                    buffer,
                } => {
                    if let Ok(i) = buffer.binary_search_by(|(k, _)| k.as_slice().cmp(key)) {
                        return Ok(match &buffer[i].1 {
                            Msg::Put(v) => Some(v.clone()),
                            Msg::Delete => None,
                        });
                    }
                    id = children[pivots.partition_point(|p| p.as_slice() <= key)];
                }
            }
        }
        Ok(None)
    }

    /// Every `(key, value)` pair with a key within the bounds, in key order.
    pub fn range(&self, start: Bound<&[u8]>, end: Bound<&[u8]>) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
        if self.root == 0 {
            return Ok(Vec::new());
        }
        self.collect(self.root, start, end)
    }

    fn collect(
        &self,
        id: PageId,
        start: Bound<&[u8]>,
        end: Bound<&[u8]>,
    ) -> Result<Vec<(Key, Val)>> {
        let in_range = |k: &[u8]| after_start(k, start) && before_end(k, end);
        let node = self.load(id)?;
        match &*node {
            Node::Leaf { entries } => Ok(entries
                .iter()
                .filter(|(k, _)| in_range(k))
                .cloned()
                .collect()),
            Node::Internal {
                pivots,
                children,
                buffer,
            } => {
                let mut out = Vec::new();
                for (i, &child) in children.iter().enumerate() {
                    // Child i holds keys in [pivots[i-1], pivots[i]).
                    let below_start = pivots.get(i).is_some_and(|hi| ends_before(hi, start));
                    let above_end = i > 0 && !before_end(&pivots[i - 1], end);
                    if !below_start && !above_end {
                        out.extend(self.collect(child, start, end)?);
                    }
                }
                let msgs = buffer
                    .iter()
                    .filter(|(k, _)| in_range(k))
                    .cloned()
                    .collect();
                Ok(merge_into_entries(out, msgs))
            }
        }
    }

    // ---- writes ----

    /// Stores `value` under `key`, replacing any previous value.
    pub fn put(&mut self, key: &[u8], value: &[u8]) -> Result<()> {
        if key.len() > self.max_key_len() {
            return Err(Error::InvalidArgument("key too long"));
        }
        if key.len() + value.len() > self.max_entry_len() {
            return Err(Error::InvalidArgument(
                "key and value too large for one page",
            ));
        }
        self.write(vec![(key.to_vec(), Msg::Put(value.to_vec()))])
    }

    /// Removes `key` if it is present.
    pub fn delete(&mut self, key: &[u8]) -> Result<()> {
        if key.len() > self.max_key_len() {
            return Ok(()); // such a key cannot be stored
        }
        self.write(vec![(key.to_vec(), Msg::Delete)])
    }

    fn write(&mut self, msgs: Vec<(Key, Msg)>) -> Result<()> {
        let result = self.try_write(msgs);
        if result.is_err() {
            self.rollback();
        }
        result
    }

    fn try_write(&mut self, msgs: Vec<(Key, Msg)>) -> Result<()> {
        let pieces = if self.root == 0 {
            self.store_leaves(merge_into_entries(Vec::new(), msgs))
        } else {
            self.apply(self.root, msgs)?
        };
        self.root = self.build_root(pieces)?;
        Ok(())
    }

    /// Takes a node out of the tree to change it, releasing its page.
    fn take(&mut self, id: PageId) -> Result<Node> {
        // Evict before freeing: once free, the id may be reused for a
        // different node.
        let cached = self
            .cache
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(id);
        let node = match (self.dirty.remove(&id), cached) {
            (Some(node), _) => node,
            (None, Some(node)) => Arc::unwrap_or_clone(node),
            (None, None) => Node::decode(id, &self.pager.read_page(id)?)?,
        };
        self.pager.free(id)?;
        Ok(node)
    }

    /// Puts a changed node back under a fresh page id.
    fn store(&mut self, node: Node) -> PageId {
        debug_assert!(node.size() <= self.payload(), "node overflows its page");
        let id = self.pager.allocate();
        self.dirty.insert(id, node);
        id
    }

    /// Applies sorted messages to the subtree rooted at `id`. Returns the
    /// nodes that replace it: none if it became empty, several if it split.
    fn apply(&mut self, id: PageId, msgs: Vec<(Key, Msg)>) -> Result<Vec<Piece>> {
        match self.take(id)? {
            Node::Leaf { entries } => Ok(self.store_leaves(merge_into_entries(entries, msgs))),
            Node::Internal {
                pivots,
                children,
                buffer,
            } => {
                let buffer = merge_into_buffer(buffer, msgs);
                self.fix_internal(pivots, children, buffer)
            }
        }
    }

    /// Stores entries as as many leaves as they need (none if empty).
    fn store_leaves(&mut self, entries: Vec<(Key, Val)>) -> Vec<Piece> {
        let capacity = self.payload() - NODE_HEADER;
        let total: usize = entries.iter().map(|(k, v)| leaf_entry_size(k, v)).sum();
        // Aim for evenly filled leaves rather than full ones followed by a
        // nearly empty one. Every entry fits in a leaf on its own.
        let target = total.div_ceil(total.div_ceil(capacity).max(1));
        let mut pieces = Vec::new();
        let mut current: Vec<(Key, Val)> = Vec::new();
        let mut used = 0;
        for (k, v) in entries {
            let size = leaf_entry_size(&k, &v);
            if !current.is_empty() && used + size > target {
                pieces.push(std::mem::take(&mut current));
                used = 0;
            }
            used += size;
            current.push((k, v));
        }
        if !current.is_empty() {
            pieces.push(current);
        }
        pieces
            .into_iter()
            .map(|entries| Piece {
                sep: entries[0].0.clone(),
                id: self.store(Node::Leaf { entries }),
            })
            .collect()
    }

    /// Brings an internal node back within its page: flushes its buffer
    /// while it is too big, and splits it while its pivots take more than
    /// half a page. Returns the stored pieces.
    fn fix_internal(
        &mut self,
        mut pivots: Vec<Key>,
        mut children: Vec<PageId>,
        mut buffer: Vec<(Key, Msg)>,
    ) -> Result<Vec<Piece>> {
        loop {
            if children.is_empty() {
                // Every child became empty. Messages are only flushed out of
                // a node together with all others bound for the same child,
                // so none can be left, but stay correct if one is.
                let entries = merge_into_entries(Vec::new(), buffer);
                return Ok(self.store_leaves(entries));
            }
            let node = Node::Internal {
                pivots,
                children,
                buffer,
            };
            if node.size() <= self.payload() {
                return Ok(vec![Piece {
                    sep: Vec::new(),
                    id: self.store(node),
                }]);
            }
            let pivot_bytes = node.pivot_bytes();
            let Node::Internal {
                pivots: p,
                children: c,
                buffer: b,
            } = node
            else {
                unreachable!()
            };
            (pivots, children, buffer) = (p, c, b);

            if pivot_bytes > self.payload() / 2 {
                return self.split_internal(pivots, children, buffer);
            }

            // The buffer holds over half a page, so it is not empty. Flush
            // the child with the most bytes waiting for it.
            let i = (0..children.len())
                .max_by_key(|&i| {
                    buffer[child_msgs(&buffer, &pivots, i)]
                        .iter()
                        .map(|(k, m)| msg_size(k, m))
                        .sum::<usize>()
                })
                .expect("children is not empty");
            let msgs: Vec<_> = buffer.drain(child_msgs(&buffer, &pivots, i)).collect();
            let pieces = self.apply(children[i], msgs)?;
            if pieces.is_empty() {
                children.remove(i);
                if !pivots.is_empty() {
                    pivots.remove(i.saturating_sub(1));
                }
            } else {
                children.splice(i..=i, pieces.iter().map(|p| p.id));
                pivots.splice(i..i, pieces.into_iter().skip(1).map(|p| p.sep));
            }
        }
    }

    /// Splits an internal node in two by pivot bytes, then fixes each half.
    fn split_internal(
        &mut self,
        mut pivots: Vec<Key>,
        mut children: Vec<PageId>,
        mut buffer: Vec<(Key, Msg)>,
    ) -> Result<Vec<Piece>> {
        debug_assert!(children.len() >= 2);
        let half = (8 * children.len() + pivots.iter().map(|p| 2 + p.len()).sum::<usize>()) / 2;
        // Left half: children[..k] and pivots[..k-1]; pivots[k-1] separates.
        let mut k = 1;
        let mut used = 8;
        while k < children.len() - 1 && used + 10 + pivots[k - 1].len() <= half {
            used += 10 + pivots[k - 1].len();
            k += 1;
        }
        let right_children = children.split_off(k);
        let right_pivots = pivots.split_off(k);
        let sep = pivots.pop().expect("k >= 1");
        let right_buffer = buffer.split_off(buffer.partition_point(|(key, _)| *key < sep));

        let mut out = self.fix_internal(pivots, children, buffer)?;
        let mut right = self.fix_internal(right_pivots, right_children, right_buffer)?;
        if let Some(first) = right.first_mut() {
            first.sep = sep;
        }
        out.append(&mut right);
        Ok(out)
    }

    /// Turns the pieces left after changing the root into a single root,
    /// adding levels while there are several pieces and removing levels that
    /// only pass through to one child.
    fn build_root(&mut self, mut pieces: Vec<Piece>) -> Result<PageId> {
        while pieces.len() > 1 {
            let children = pieces.iter().map(|p| p.id).collect();
            let pivots = pieces.into_iter().skip(1).map(|p| p.sep).collect();
            pieces = self.fix_internal(pivots, children, Vec::new())?;
        }
        let Some(piece) = pieces.pop() else {
            return Ok(0);
        };
        let mut root = piece.id;
        while let Some(Node::Internal {
            children, buffer, ..
        }) = self.dirty.get(&root)
        {
            if children.len() != 1 || !buffer.is_empty() {
                break;
            }
            let child = children[0];
            self.take(root)?;
            root = child;
        }
        Ok(root)
    }

    // ---- transactions ----

    /// Durably commits every change since the last commit.
    pub fn commit(&mut self) -> Result<()> {
        self.commit_checkpoint(self.pager.header().checkpoint_txn)
    }

    /// Like [`BeTree::commit`], and records in the header that the tree now
    /// includes every log transaction up to `txn`.
    pub fn commit_checkpoint(&mut self, txn: u64) -> Result<()> {
        let mut ids: Vec<_> = self.dirty.keys().copied().collect();
        ids.sort_unstable(); // write in file order
        for id in ids {
            self.pager.write_page(id, &self.dirty[&id].encode())?;
        }
        self.pager.commit_checkpoint(self.root, txn)?;
        // The new nodes are committed now, and are the most recently used.
        let cache = self.cache.get_mut().unwrap_or_else(PoisonError::into_inner);
        for (id, node) in self.dirty.drain() {
            cache.insert(id, Arc::new(node));
        }
        Ok(())
    }

    /// Drops every change since the last commit.
    pub fn rollback(&mut self) {
        self.dirty.clear();
        self.pager.rollback();
        self.root = self.pager.header().root;
    }

    // ---- integrity ----

    /// Walks the whole tree and verifies its invariants: keys sorted and
    /// within their pivots' bounds, nodes within their pages, all leaves at
    /// the same depth, no page reachable twice or listed as free.
    pub fn check(&self) -> Result<TreeStats> {
        let mut stats = TreeStats::default();
        if self.root == 0 {
            self.check_cache(&HashSet::new())?;
            return Ok(stats);
        }
        let mut seen = HashSet::new();
        let mut leaf_depth = None;
        self.check_node(
            self.root,
            None,
            None,
            1,
            &mut seen,
            &mut leaf_depth,
            &mut stats,
        )?;
        stats.pages = seen.len();
        stats.depth = leaf_depth.unwrap_or(0);
        self.check_cache(&seen)?;
        Ok(stats)
    }

    /// Every cached node must be reachable, committed, and equal to its page.
    fn check_cache(&self, reachable: &HashSet<PageId>) -> Result<()> {
        let cached: Vec<(PageId, Arc<Node>)> = self
            .cache()
            .iter()
            .map(|(id, node)| (id, node.clone()))
            .collect();
        for (id, node) in cached {
            let bad = |what: &str| Err(Error::Corrupt(format!("cached page {id}: {what}")));
            if !reachable.contains(&id) {
                return bad("not reachable from the root");
            }
            if self.dirty.contains_key(&id) {
                return bad("also in the dirty set");
            }
            if Node::decode(id, &self.pager.read_page(id)?)? != *node {
                return bad("differs from the page on disk");
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn check_node(
        &self,
        id: PageId,
        lo: Option<&[u8]>,
        hi: Option<&[u8]>,
        depth: usize,
        seen: &mut HashSet<PageId>,
        leaf_depth: &mut Option<usize>,
        stats: &mut TreeStats,
    ) -> Result<()> {
        let bad = |what: String| Err(Error::Corrupt(format!("page {id}: {what}")));
        if !seen.insert(id) {
            return bad("reachable twice".into());
        }
        if self.pager.is_free(id) {
            return bad("reachable but on the free list".into());
        }
        let node = self.load(id)?;
        if node.size() > self.payload() {
            return bad("node overflows its page".into());
        }
        let in_bounds = |k: &[u8]| lo.is_none_or(|lo| k >= lo) && hi.is_none_or(|hi| k < hi);
        match &*node {
            Node::Leaf { entries } => {
                if entries.is_empty() {
                    return bad("empty leaf".into());
                }
                if *leaf_depth.get_or_insert(depth) != depth {
                    return bad("leaves at different depths".into());
                }
                if let Some((k, _)) = entries.iter().find(|(k, _)| !in_bounds(k)) {
                    return bad(format!("key {k:?} outside its pivots"));
                }
                stats.leaf_entries += entries.len();
            }
            Node::Internal {
                pivots,
                children,
                buffer,
            } => {
                if pivots.len() + 1 != children.len() {
                    return bad("pivot and child counts disagree".into());
                }
                if let Some(p) = pivots
                    .iter()
                    .find(|p| !in_bounds(p) || Some(p.as_slice()) == lo)
                {
                    return bad(format!("pivot {p:?} outside its bounds"));
                }
                if let Some((k, _)) = buffer.iter().find(|(k, _)| !in_bounds(k)) {
                    return bad(format!("buffered key {k:?} outside its pivots"));
                }
                stats.buffered_messages += buffer.len();
                for (i, &child) in children.iter().enumerate() {
                    let clo = if i == 0 {
                        lo
                    } else {
                        Some(pivots[i - 1].as_slice())
                    };
                    let chi = pivots.get(i).map(|p| p.as_slice()).or(hi);
                    self.check_node(child, clo, chi, depth + 1, seen, leaf_depth, stats)?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::format::MIN_PAGE_SIZE;
    use crate::storage::vfs::MemStorage;

    fn tree() -> BeTree<MemStorage> {
        BeTree::create(MemStorage::new(), MIN_PAGE_SIZE).unwrap()
    }

    fn key(i: u32) -> Vec<u8> {
        format!("key{i:06}").into_bytes()
    }

    #[test]
    fn node_encoding_round_trips() {
        let nodes = [
            Node::Leaf { entries: vec![] },
            Node::Leaf {
                entries: vec![(b"a".to_vec(), b"1".to_vec()), (b"b".to_vec(), vec![])],
            },
            Node::Internal {
                pivots: vec![b"m".to_vec()],
                children: vec![3, 9],
                buffer: vec![
                    (b"a".to_vec(), Msg::Delete),
                    (b"z".to_vec(), Msg::Put(b"v".to_vec())),
                ],
            },
        ];
        for n in nodes {
            assert_eq!(Node::decode(1, &n.encode()).unwrap(), n);
            // Trailing zero padding, as stored in a page, is ignored.
            let mut padded = n.encode();
            padded.resize(64, 0);
            assert_eq!(Node::decode(1, &padded).unwrap(), n);
        }
        assert!(Node::decode(1, &[9, 0, 0, 0, 0]).is_err());
        assert!(Node::decode(1, &[LEAF, 1, 0, 0, 0, 5, 0]).is_err());
        assert!(Node::decode(1, &[INTERNAL, 0, 0, 0, 0]).is_err());
    }

    #[test]
    fn put_get_delete() {
        let mut t = tree();
        assert_eq!(t.get(b"a").unwrap(), None);
        t.put(b"a", b"1").unwrap();
        t.put(b"b", b"2").unwrap();
        t.put(b"a", b"3").unwrap();
        assert_eq!(t.get(b"a").unwrap(), Some(b"3".to_vec()));
        t.delete(b"a").unwrap();
        t.delete(b"missing").unwrap();
        assert_eq!(t.get(b"a").unwrap(), None);
        assert_eq!(t.get(b"b").unwrap(), Some(b"2".to_vec()));
        t.delete(b"b").unwrap();
        assert_eq!(t.check().unwrap(), TreeStats::default(), "empty again");
    }

    #[test]
    fn grows_flushes_and_survives_reopen() {
        let mut t = tree();
        for i in 0..3000 {
            t.put(&key(i * 7 % 3000), &i.to_le_bytes()).unwrap();
        }
        let stats = t.check().unwrap();
        assert!(stats.depth >= 3, "{stats:?}");
        assert!(
            stats.buffered_messages > 0,
            "writes wait in buffers: {stats:?}"
        );
        assert_eq!(stats.leaf_entries + stats.buffered_messages, 3000);
        t.commit().unwrap();

        let t = BeTree::open(MemStorage::from_vec(t.pager().storage().to_vec())).unwrap();
        t.check().unwrap();
        for i in 0..3000u32 {
            assert_eq!(
                t.get(&key(i * 7 % 3000)).unwrap(),
                Some(i.to_le_bytes().to_vec())
            );
        }
        let all = t.range(Bound::Unbounded, Bound::Unbounded).unwrap();
        assert_eq!(all.len(), 3000);
        assert!(all.windows(2).all(|w| w[0].0 < w[1].0));
    }

    #[test]
    fn range_bounds() {
        let mut t = tree();
        for i in 0..500 {
            t.put(&key(i), b"v").unwrap();
        }
        let keys = |s: Bound<&[u8]>, e: Bound<&[u8]>| -> Vec<Vec<u8>> {
            t.range(s, e).unwrap().into_iter().map(|(k, _)| k).collect()
        };
        let (k10, k20) = (key(10), key(20));
        assert_eq!(
            keys(Bound::Included(&k10), Bound::Excluded(&k20)),
            (10..20).map(key).collect::<Vec<_>>()
        );
        assert_eq!(
            keys(Bound::Excluded(&k10), Bound::Included(&k20)),
            (11..=20).map(key).collect::<Vec<_>>()
        );
        assert_eq!(
            keys(Bound::Unbounded, Bound::Excluded(&key(3))),
            (0..3).map(key).collect::<Vec<_>>()
        );
        assert_eq!(
            keys(Bound::Included(&key(497)), Bound::Unbounded),
            (497..500).map(key).collect::<Vec<_>>()
        );
        assert!(keys(Bound::Included(&k20), Bound::Excluded(&k10)).is_empty());
    }

    #[test]
    fn deleting_everything_empties_the_tree() {
        let mut t = tree();
        for i in 0..2000 {
            t.put(&key(i), &[1; 20]).unwrap();
        }
        t.commit().unwrap();
        for i in 0..2000 {
            t.delete(&key(i)).unwrap();
        }
        // Deletes may still wait in buffers; the data is gone either way.
        assert!(
            t.range(Bound::Unbounded, Bound::Unbounded)
                .unwrap()
                .is_empty()
        );
        t.check().unwrap();
        t.commit().unwrap();
    }

    #[test]
    fn rollback_restores_the_last_commit() {
        let mut t = tree();
        t.put(b"kept", b"1").unwrap();
        t.commit().unwrap();
        for i in 0..1000 {
            t.put(&key(i), b"tmp").unwrap();
        }
        t.delete(b"kept").unwrap();
        t.rollback();
        assert_eq!(t.get(b"kept").unwrap(), Some(b"1".to_vec()));
        assert_eq!(t.get(&key(5)).unwrap(), None);
        let stats = t.check().unwrap();
        let p = t.pager();
        assert_eq!(
            p.page_count() as usize,
            1 + stats.pages + p.free_page_count() + p.freelist_page_count()
        );
    }

    #[test]
    fn reads_are_served_from_the_cache() {
        let mut t = tree();
        for i in 0..2000 {
            t.put(&key(i), b"v").unwrap();
        }
        t.commit().unwrap();
        let reopened = |capacity| {
            let mut t = BeTree::open(MemStorage::from_vec(t.pager().storage().to_vec())).unwrap();
            t.set_cache_capacity(capacity);
            t
        };

        let cached = reopened(DEFAULT_CACHE_PAGES);
        for _ in 0..3 {
            for i in 0..2000 {
                assert!(cached.get(&key(i)).unwrap().is_some());
            }
        }
        let s = cached.cache_stats();
        let pages = cached.check().unwrap().pages as u64;
        assert!(s.misses <= pages, "each page is read from disk once: {s:?}");
        assert!(s.hits > 10 * s.misses, "{s:?}");

        let uncached = reopened(0);
        for i in 0..2000 {
            assert!(uncached.get(&key(i)).unwrap().is_some());
        }
        assert_eq!(uncached.cache_stats().hits, 0);
        uncached.check().unwrap();
    }

    #[test]
    fn rejects_oversized_entries() {
        let mut t = tree();
        let long_key = vec![b'k'; t.max_key_len() + 1];
        assert!(t.put(&long_key, b"").is_err());
        assert!(t.put(b"k", &vec![0; t.max_entry_len()]).is_err());
        t.put(b"k", &vec![0; t.max_entry_len() - 1]).unwrap();
        t.put(&vec![b'k'; t.max_key_len()], b"").unwrap();
        t.check().unwrap();
    }

    #[test]
    fn handles_maximum_size_entries() {
        let mut t = tree();
        let v = vec![7u8; t.max_entry_len() - 10];
        for i in 0..300u32 {
            t.put(&format!("{i:010}").into_bytes(), &v).unwrap();
        }
        t.check().unwrap();
        for i in (0..300u32).step_by(2) {
            t.delete(&format!("{i:010}").into_bytes()).unwrap();
        }
        t.commit().unwrap();
        let stats = t.check().unwrap();
        assert_eq!(
            t.range(Bound::Unbounded, Bound::Unbounded).unwrap().len(),
            150,
            "{stats:?}"
        );
    }
}
