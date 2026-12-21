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
//! When a flush leaves a child **underfull** (a leaf under 1/4 page, or an
//! internal node whose pivots take under 1/8 page), it is merged with an
//! adjacent sibling and the result re-split if it is too big. A split never
//! leaves an underfull half (leaves split into halves of about 1/2 page,
//! internal nodes into halves of about 1/4 page of pivots), so merges and
//! splits do not chase each other. Deletes that still wait in buffers keep
//! their leaves full until they are flushed down.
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
//! A range is streamed ([`BeTree::iter`]) in **chunks** of one leaf's key
//! range each ([`BeTree::range_chunk`]): the chunk ends at the leaf's upper
//! pivot, and the next chunk seeks from there. A chunk only visits one
//! root-to-leaf path and holds no lock, so a caller can release its locks
//! in between. It keeps that path's nodes (immutable, shared) and a list of
//! the items it yields, merged across levels without copying them, and
//! copies an entry out only when it is taken. Reverse ranges ([`BeTree::iter_rev`],
//! [`BeTree::range_chunk_rev`]) mirror this: a chunk starts at the lower
//! pivot of the leaf that holds the end of the range, and the next one ends
//! just before it.
//!
//! # Copy-on-write, in memory and on disk
//!
//! The tree is **persistent**: a change never alters a node that a reader
//! might see. A child link is either a committed page (`Page`) or a node
//! changed since the last commit, held in memory (`Mem`, an `Arc`). Changing
//! the tree copies the nodes on the changed paths (taking a `Mem` node
//! without copying when nothing else holds it), and leaves the old root
//! intact. [`BeTree::snapshot`] hands out such a root: a [`TreeSnapshot`]
//! reads it without any lock on the tree, while the tree keeps changing.
//!
//! Page ids are assigned only at commit: [`BeTree::commit`] writes the `Mem`
//! nodes bottom-up to newly allocated pages, then the header. A page the new
//! tree no longer uses is freed into the pager's **limbo**, tagged with the
//! current snapshot epoch. It becomes reusable only when no snapshot older
//! than that epoch is alive, and, as before, not before the next commit (the
//! last commit may still use it). So neither a crash nor a reader ever sees
//! a page change under it.
//!
//! # Page cache
//!
//! Committed nodes are cached as their pages, read in place (see
//! [`ClockCache`] and `PageNode`): reading a page only records where its
//! entries start, and readers binary-search the page and copy out just what
//! they return. A cache miss so costs one read and one pass over the page,
//! with no allocation per entry. Only a writer that changes a node decodes
//! it into a [`Node`]. A committed page never
//! changes while anyone can read it, so cached nodes never need
//! invalidating. A page is evicted when it leaves limbo (its id may then be
//! reused), and a commit caches the nodes it wrote. [`BeTree::check`]
//! verifies this: every cached page must be reachable or in limbo, and match
//! the disk.
//!
//! # Large values
//!
//! A value whose entry (key plus value) would take more than 1/4 of a page
//! is stored outside the tree, and its leaf entry or buffered message holds
//! only a 36-byte reference. Messages that carry large values therefore stay
//! small as they are flushed down the tree. The value is split in two parts:
//!
//! - as many whole **overflow pages** as it fills, chained: each holds the
//!   next page's id, then data;
//! - the rest, its **tail**, in 512-byte units of shared unit pages (see
//!   [`crate::storage::format`]), in one run of units or two. A value under a
//!   page is only a tail, so a 1.1 KB value takes 3 units, not a 4 KB page,
//!   and leftover units in partly used pages are filled first. Units have no
//!   page checksum, so the reference keeps a checksum of the tail.
//!
//! A value's pages and units belong to exactly one entry or message, and are freed
//! when that one is superseded: replaced or deleted by a newer message when
//! the two meet in a buffer or a leaf. Until then a hidden, older message
//! keeps its chain allocated. A large value written since the last commit is
//! held in memory, like changed nodes, and written to overflow pages by the
//! commit.
//!
//! Freeing a chain reads it, to find its pages, so overwriting or deleting
//! a large value costs a read of its overflow pages (not of its tail).
//!
//! # Limits (for now)
//!
//! - Keys are at most 1/8 of a page, and values at most [`MAX_VALUE_LEN`].
//!   Overflow pages hold one value each, so a value just over the inline
//!   limit takes a whole page.

use std::collections::{BTreeMap, HashSet};
use std::ops::Bound;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::error::{Error, Result};
use crate::storage::blob::{Blob, Data};
use crate::storage::cache::{CacheStats, ClockCache};
use crate::storage::format::{CommitSyncs, PageId, PageIo, Pager, UNIT_SIZE, UnitRun};
use crate::storage::vfs::Storage;

type Key = Vec<u8>;
type Val = Vec<u8>;

/// The largest value accepted (256 MiB).
pub const MAX_VALUE_LEN: usize = 256 << 20;

/// A value as a node holds it.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Stored {
    Inline(Val),
    /// A value stored outside the node.
    Overflow(OutRef),
    /// A large value written since the last commit, which will copy it to
    /// overflow pages. Until then it is read from where it is: memory, or a
    /// blob record in the store's log.
    Big(Blob),
}

/// Where a value stored outside its node is: `len / C` overflow pages chained
/// from `first` (`C` being an overflow page's capacity), then the other
/// `len % C` bytes, if any, in units of unit pages. A value under a page is
/// only a tail, so it takes the units it needs, not a whole page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OutRef {
    len: u32,
    /// First overflow page, or 0 for none.
    first: PageId,
    tail: Option<Tail>,
}

/// A value's last bytes, in one run of units or two: the first run holds as
/// many bytes as it can, the second the rest. Units have no page checksum,
/// so the reference keeps one, over the runs and the bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Tail {
    first: UnitRun,
    second: Option<UnitRun>,
    crc: u32,
}

impl Tail {
    fn runs(&self) -> impl Iterator<Item = UnitRun> {
        std::iter::once(self.first).chain(self.second)
    }
}

fn tail_crc(runs: impl Iterator<Item = UnitRun>, bytes: &[u8]) -> u32 {
    let mut h = crc32fast::Hasher::new();
    for run in runs {
        h.update(&run.page.to_le_bytes());
        h.update(&[run.unit as u8, run.units as u8]);
    }
    h.update(bytes);
    h.finalize()
}

/// A run's units, as a mask.
fn run_mask(run: UnitRun) -> u128 {
    let ones = if run.units >= 128 {
        u128::MAX
    } else {
        (1u128 << run.units) - 1
    };
    ones << run.unit
}

impl Stored {
    /// Bytes after the 2-byte length field in the node encoding.
    fn encoded_len(&self) -> usize {
        match self {
            Stored::Inline(v) => v.len(),
            Stored::Overflow(_) | Stored::Big(_) => OVERFLOW_REF,
        }
    }
}

/// A link to a child node.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Child {
    /// A committed node, in this page.
    Page(PageId),
    /// A node changed since the last commit.
    Mem(Arc<Node>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Msg {
    Put(Stored),
    Delete,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Node {
    Leaf {
        entries: Vec<(Key, Stored)>,
    },
    Internal {
        pivots: Vec<Key>,
        children: Vec<Child>,
        buffer: Vec<(Key, Msg)>,
    },
}

// Page encoding. Every node starts with a 5-byte header:
//   leaf:     [1][count: u16][0: u16], then count × [klen: u16][vlen: u16][key][value]
//   internal: [2][children: u16][messages: u16], then children × [id: u64],
//             (children - 1) × [klen: u16][key],
//             messages × [tag: u8][klen: u16][key] and, for a put, [vlen: u16][value]
// A vlen of OVERFLOW_MARK means the value is stored outside the node, and is
// followed by [len: u32][first overflow page: u64], two tail runs of
// [page: u64][first unit: u8][units: u8], and [tail crc: u32] instead of the
// value (see `OutRef`; 0 pages mean none). Inline values are at most a quarter page (16 KiB), so the mark
// is never a real length.
//
// Overflow page: [next page: u64, 0 on the last page][data].
const LEAF: u8 = 1;
const INTERNAL: u8 = 2;
const TAG_PUT: u8 = 0;
const TAG_DELETE: u8 = 1;
const NODE_HEADER: usize = 5;
const OVERFLOW_MARK: u16 = u16::MAX;
const OVERFLOW_REF: usize = 36;
const OVERFLOW_HEADER: usize = 8;

fn leaf_entry_size(k: &[u8], v: &Stored) -> usize {
    4 + k.len() + v.encoded_len()
}

fn msg_size(k: &[u8], m: &Msg) -> usize {
    3 + k.len()
        + match m {
            Msg::Put(v) => 2 + v.encoded_len(),
            Msg::Delete => 0,
        }
}

fn encode_value(out: &mut Vec<u8>, v: &Stored) {
    match v {
        Stored::Inline(v) => out.extend(v),
        Stored::Overflow(r) => {
            out.extend(r.len.to_le_bytes());
            out.extend(r.first.to_le_bytes());
            let none = UnitRun {
                page: 0,
                unit: 0,
                units: 0,
            };
            let runs = [
                r.tail.map_or(none, |t| t.first),
                r.tail.and_then(|t| t.second).unwrap_or(none),
            ];
            for run in runs {
                out.extend(run.page.to_le_bytes());
                // At most 128 units per page.
                out.extend([run.unit as u8, run.units as u8]);
            }
            out.extend(r.tail.map_or(0, |t| t.crc).to_le_bytes());
        }
        Stored::Big(_) => unreachable!("a commit writes large values before their node"),
    }
}

fn value_len_field(v: &Stored) -> [u8; 2] {
    match v {
        Stored::Inline(v) => u16::try_from(v.len())
            .ok()
            .filter(|&n| n != OVERFLOW_MARK)
            .expect("inline values are at most a quarter page")
            .to_le_bytes(),
        Stored::Overflow(_) | Stored::Big(_) => OVERFLOW_MARK.to_le_bytes(),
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
                    out.extend(value_len_field(v));
                    out.extend(k);
                    encode_value(&mut out, v);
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
                    let Child::Page(id) = c else {
                        unreachable!("a commit writes children before their parent");
                    };
                    out.extend(id.to_le_bytes());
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
                            out.extend(value_len_field(v));
                            encode_value(&mut out, v);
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

    /// Decodes a page. The same validation as reading it in place: see
    /// [`PageNode::parse`].
    fn decode(id: PageId, page: &[u8]) -> Result<Node> {
        Ok(PageNode::parse(id, page.to_vec())?.to_node())
    }
}

/// A committed node read in place: its page as it is on disk, and where
/// each part starts. Readers search it and copy what they need straight
/// from the page, so reading a page costs no allocation per entry. Only a
/// writer that changes the node decodes it into a [`Node`].
#[derive(Debug)]
struct PageNode {
    page: Vec<u8>,
    leaf: bool,
    /// Where each leaf entry starts, or each buffered message.
    items: Vec<u32>,
    /// Where each pivot starts (internal nodes).
    pivots: Vec<u32>,
    children: Vec<PageId>,
}

impl PageNode {
    /// Reads a page's layout and validates it: everything within the page,
    /// keys sorted, known tags, valid value references. Accessors rely on
    /// that, so they never fail.
    fn parse(id: PageId, page: Vec<u8>) -> Result<PageNode> {
        let bad = |what: &str| Error::Corrupt(format!("page {id}: {what}"));
        let mut r = Reader { buf: &page, pos: 0 };
        let kind = r.u8()?;
        let a = r.u16()? as usize;
        let b = r.u16()? as usize;
        let mut items = Vec::new();
        let mut pivots = Vec::new();
        let mut children = Vec::new();
        let leaf = match kind {
            LEAF => {
                items.reserve(a);
                let mut prev: Option<&[u8]> = None;
                for _ in 0..a {
                    items.push(r.pos as u32);
                    let (kl, vl) = (r.u16()? as usize, r.u16()?);
                    let k = r.bytes(kl)?;
                    r.value_ref(vl)?;
                    if prev.replace(k).is_some_and(|p| p >= k) {
                        return Err(bad("leaf keys are not sorted"));
                    }
                }
                true
            }
            INTERNAL => {
                if a == 0 {
                    return Err(bad("internal node has no children"));
                }
                children.reserve(a);
                for _ in 0..a {
                    match r.u64()? {
                        0 => return Err(bad("child page 0")),
                        id => children.push(id),
                    }
                }
                pivots.reserve(a - 1);
                let mut prev: Option<&[u8]> = None;
                for _ in 1..a {
                    pivots.push(r.pos as u32);
                    let kl = r.u16()? as usize;
                    let k = r.bytes(kl)?;
                    if prev.replace(k).is_some_and(|p| p >= k) {
                        return Err(bad("pivots are not sorted"));
                    }
                }
                items.reserve(b);
                let mut prev: Option<&[u8]> = None;
                for _ in 0..b {
                    items.push(r.pos as u32);
                    let tag = r.u8()?;
                    let kl = r.u16()? as usize;
                    let k = r.bytes(kl)?;
                    match tag {
                        TAG_PUT => {
                            let vl = r.u16()?;
                            r.value_ref(vl)?;
                        }
                        TAG_DELETE => {}
                        _ => return Err(bad("unknown message tag")),
                    }
                    if prev.replace(k).is_some_and(|p| p >= k) {
                        return Err(bad("buffer is not sorted"));
                    }
                }
                false
            }
            _ => return Err(bad("unknown node type")),
        };
        Ok(PageNode {
            page,
            leaf,
            items,
            pivots,
            children,
        })
    }

    fn u16_at(&self, at: usize) -> usize {
        u16::from_le_bytes([self.page[at], self.page[at + 1]]) as usize
    }

    /// The key of leaf entry or message `i`.
    fn item_key(&self, i: usize) -> &[u8] {
        let at = self.items[i] as usize;
        // Leaf entry: [klen][vlen][key]; message: [tag][klen][key].
        let (len_at, key_at) = if self.leaf {
            (at, at + 4)
        } else {
            (at + 1, at + 3)
        };
        &self.page[key_at..key_at + self.u16_at(len_at)]
    }

    fn pivot(&self, i: usize) -> &[u8] {
        let at = self.pivots[i] as usize;
        &self.page[at + 2..at + 2 + self.u16_at(at)]
    }

    /// The value of leaf entry `i`.
    fn entry_value(&self, i: usize) -> Stored {
        let at = self.items[i] as usize;
        let (kl, vl) = (self.u16_at(at), self.u16_at(at + 2) as u16);
        let mut r = Reader {
            buf: &self.page,
            pos: at + 4 + kl,
        };
        r.value(vl).expect("validated when the page was read")
    }

    /// The value of leaf entry or put message `i`, as the page holds it, or
    /// `None` for a delete message.
    fn item_value_ref(&self, i: usize) -> Option<ValueRef<'_>> {
        let at = self.items[i] as usize;
        let mut r = if self.leaf {
            let kl = self.u16_at(at);
            Reader {
                buf: &self.page,
                pos: at + 4 + kl,
            }
        } else {
            if self.page[at] == TAG_DELETE {
                return None;
            }
            Reader {
                buf: &self.page,
                pos: at + 3 + self.u16_at(at + 1),
            }
        };
        let vl = if self.leaf {
            self.u16_at(at + 2) as u16
        } else {
            r.u16().expect("validated when the page was read")
        };
        Some(r.value_ref(vl).expect("validated when the page was read"))
    }

    /// Where `part`, a slice of this page, is in it.
    fn slot(&self, part: &[u8]) -> Slot {
        let start = part.as_ptr() as usize - self.page.as_ptr() as usize;
        debug_assert!(start + part.len() <= self.page.len());
        Slot::Range {
            start: start as u32,
            len: part.len() as u32,
        }
    }

    /// Buffered message `i`.
    fn msg(&self, i: usize) -> Msg {
        let at = self.items[i] as usize;
        if self.page[at] == TAG_DELETE {
            return Msg::Delete;
        }
        let kl = self.u16_at(at + 1);
        let mut r = Reader {
            buf: &self.page,
            pos: at + 3 + kl,
        };
        let vl = r.u16().expect("validated when the page was read");
        Msg::Put(r.value(vl).expect("validated when the page was read"))
    }

    /// Whether buffered message `i` is a put.
    fn msg_is_put(&self, i: usize) -> bool {
        self.page[self.items[i] as usize] == TAG_PUT
    }

    /// Whether the value of leaf entry or put `i` is held in the page.
    fn value_in_page(&self, i: usize) -> bool {
        let at = self.items[i] as usize;
        let vl_at = if self.leaf {
            at + 2
        } else {
            at + 3 + self.u16_at(at + 1)
        };
        self.u16_at(vl_at) as u16 != OVERFLOW_MARK
    }

    /// The node, decoded, for a writer to change.
    fn to_node(&self) -> Node {
        let n = self.items.len();
        if self.leaf {
            Node::Leaf {
                entries: (0..n)
                    .map(|i| (self.item_key(i).to_vec(), self.entry_value(i)))
                    .collect(),
            }
        } else {
            Node::Internal {
                pivots: (0..self.pivots.len())
                    .map(|i| self.pivot(i).to_vec())
                    .collect(),
                children: self.children.iter().map(|&id| Child::Page(id)).collect(),
                buffer: (0..n)
                    .map(|i| (self.item_key(i).to_vec(), self.msg(i)))
                    .collect(),
            }
        }
    }
}

/// A node as readers see it: committed and read in place, or changed since
/// the last commit and held decoded in memory. Both answer the same
/// questions, so reads need not decode pages.
#[derive(Clone)]
enum NodeRef {
    Mem(Arc<Node>),
    Page(Arc<PageNode>),
}

impl NodeRef {
    fn is_leaf(&self) -> bool {
        match self {
            NodeRef::Mem(n) => matches!(**n, Node::Leaf { .. }),
            NodeRef::Page(p) => p.leaf,
        }
    }

    /// Leaf entries, or buffered messages.
    fn item_count(&self) -> usize {
        match self {
            NodeRef::Mem(n) => match &**n {
                Node::Leaf { entries } => entries.len(),
                Node::Internal { buffer, .. } => buffer.len(),
            },
            NodeRef::Page(p) => p.items.len(),
        }
    }

    fn item_key(&self, i: usize) -> &[u8] {
        match self {
            NodeRef::Mem(n) => match &**n {
                Node::Leaf { entries } => &entries[i].0,
                Node::Internal { buffer, .. } => &buffer[i].0,
            },
            NodeRef::Page(p) => p.item_key(i),
        }
    }

    /// The node, as the owner of bytes borrowed from it.
    fn owner(&self) -> Owner {
        match self {
            NodeRef::Mem(n) => Owner::Mem(n.clone()),
            NodeRef::Page(p) => Owner::Page(p.clone()),
        }
    }

    /// Where the key of leaf entry or message `i` is in the node.
    fn key_slot(&self, i: usize) -> Slot {
        match self {
            NodeRef::Mem(_) => Slot::Item {
                item: i as u32,
                part: Part::Key,
            },
            NodeRef::Page(p) => p.slot(p.item_key(i)),
        }
    }

    /// Where the value of leaf entry or put message `i` is: in the node if
    /// the node holds its bytes, or else as stored. `None` for a delete
    /// message.
    fn value_slot(&self, i: usize) -> Option<std::result::Result<Slot, Stored>> {
        match self {
            NodeRef::Mem(n) => {
                let stored = match &**n {
                    Node::Leaf { entries } => &entries[i].1,
                    Node::Internal { buffer, .. } => match &buffer[i].1 {
                        Msg::Put(v) => v,
                        Msg::Delete => return None,
                    },
                };
                Some(match stored {
                    Stored::Inline(_) => Ok(Slot::Item {
                        item: i as u32,
                        part: Part::Value,
                    }),
                    other => Err(other.clone()),
                })
            }
            NodeRef::Page(p) => Some(match p.item_value_ref(i)? {
                ValueRef::Inline(v) => Ok(p.slot(v)),
                ValueRef::Overflow(r) => Err(Stored::Overflow(r)),
            }),
        }
    }

    fn entry_value(&self, i: usize) -> Stored {
        match self {
            NodeRef::Mem(n) => match &**n {
                Node::Leaf { entries } => entries[i].1.clone(),
                Node::Internal { .. } => unreachable!("only leaves have entries"),
            },
            NodeRef::Page(p) => p.entry_value(i),
        }
    }

    fn msg(&self, i: usize) -> Msg {
        match self {
            NodeRef::Mem(n) => match &**n {
                Node::Internal { buffer, .. } => buffer[i].1.clone(),
                Node::Leaf { .. } => unreachable!("only internal nodes have messages"),
            },
            NodeRef::Page(p) => p.msg(i),
        }
    }

    fn msg_is_put(&self, i: usize) -> bool {
        match self {
            NodeRef::Mem(n) => match &**n {
                Node::Internal { buffer, .. } => matches!(buffer[i].1, Msg::Put(_)),
                Node::Leaf { .. } => unreachable!("only internal nodes have messages"),
            },
            NodeRef::Page(p) => p.msg_is_put(i),
        }
    }

    /// Whether the value of leaf entry or put `i` is held in the node, so
    /// reading it later needs no pages but the node's own.
    fn value_in_node(&self, i: usize) -> bool {
        match self {
            NodeRef::Mem(n) => match &**n {
                Node::Leaf { entries } => matches!(entries[i].1, Stored::Inline(_)),
                Node::Internal { buffer, .. } => {
                    matches!(buffer[i].1, Msg::Put(Stored::Inline(_)) | Msg::Delete)
                }
            },
            NodeRef::Page(p) => p.value_in_page(i),
        }
    }

    fn pivot_count(&self) -> usize {
        match self {
            NodeRef::Mem(n) => match &**n {
                Node::Internal { pivots, .. } => pivots.len(),
                Node::Leaf { .. } => 0,
            },
            NodeRef::Page(p) => p.pivots.len(),
        }
    }

    fn pivot(&self, i: usize) -> &[u8] {
        match self {
            NodeRef::Mem(n) => match &**n {
                Node::Internal { pivots, .. } => &pivots[i],
                Node::Leaf { .. } => unreachable!("leaves have no pivots"),
            },
            NodeRef::Page(p) => p.pivot(i),
        }
    }

    fn child(&self, i: usize) -> Child {
        match self {
            NodeRef::Mem(n) => match &**n {
                Node::Internal { children, .. } => children[i].clone(),
                Node::Leaf { .. } => unreachable!("leaves have no children"),
            },
            NodeRef::Page(p) => Child::Page(p.children[i]),
        }
    }

    /// The first index whose item key fails `pred`, which must hold for a
    /// prefix of the (sorted) keys.
    fn item_partition(&self, pred: impl Fn(&[u8]) -> bool) -> usize {
        partition(self.item_count(), |i| pred(self.item_key(i)))
    }

    /// The same over the pivots.
    fn pivot_partition(&self, pred: impl Fn(&[u8]) -> bool) -> usize {
        partition(self.pivot_count(), |i| pred(self.pivot(i)))
    }

    /// The index of the item with key `key`, if any.
    fn find_item(&self, key: &[u8]) -> Option<usize> {
        let i = self.item_partition(|k| k < key);
        (i < self.item_count() && self.item_key(i) == key).then_some(i)
    }

    /// The node decoded: for checks, which need all of it.
    fn decoded(&self) -> std::borrow::Cow<'_, Node> {
        match self {
            NodeRef::Mem(n) => std::borrow::Cow::Borrowed(&**n),
            NodeRef::Page(p) => std::borrow::Cow::Owned(p.to_node()),
        }
    }
}

/// The first index in `0..len` for which `pred` fails, given that it holds
/// for a prefix and fails for the rest.
fn partition(len: usize, pred: impl Fn(usize) -> bool) -> usize {
    let (mut lo, mut hi) = (0, len);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if pred(mid) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Decodes a node page, for fuzzing: never panics, and a node that decodes
/// encodes back to a page that decodes to the same node.
pub(crate) fn fuzz_node(page: &[u8]) {
    if let Ok(node) = Node::decode(1, page) {
        let again = Node::decode(1, &node.encode()).expect("an encoded node decodes");
        assert_eq!(again, node, "a node survives encoding");
    }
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
    /// A value whose length field was `vl`.
    fn value(&mut self, vl: u16) -> Result<Stored> {
        Ok(match self.value_ref(vl)? {
            ValueRef::Inline(v) => Stored::Inline(v.to_vec()),
            ValueRef::Overflow(r) => Stored::Overflow(r),
        })
    }

    /// Like [`Reader::value`], without copying inline bytes.
    fn value_ref(&mut self, vl: u16) -> Result<ValueRef<'a>> {
        if vl != OVERFLOW_MARK {
            return Ok(ValueRef::Inline(self.bytes(vl as usize)?));
        }
        let len = u32::from_le_bytes(self.bytes(4)?.try_into().unwrap());
        if len as usize > MAX_VALUE_LEN {
            return Err(Error::Corrupt(format!("overflow value of {len} bytes")));
        }
        let first = self.u64()?;
        let mut run = || -> Result<Option<UnitRun>> {
            let page = self.u64()?;
            let unit = self.u8()? as u32;
            let units = self.u8()? as u32;
            Ok((page != 0).then_some(UnitRun { page, unit, units }))
        };
        let (a, b) = (run()?, run()?);
        let crc = u32::from_le_bytes(self.bytes(4)?.try_into().unwrap());
        if len == 0 || (first == 0 && a.is_none()) || (a.is_none() && b.is_some()) {
            return Err(Error::Corrupt("invalid overflow reference".into()));
        }
        let tail = a.map(|first| Tail {
            first,
            second: b,
            crc,
        });
        Ok(ValueRef::Overflow(OutRef { len, first, tail }))
    }
}

/// A value in a page, before it is copied out.
enum ValueRef<'a> {
    Inline(&'a [u8]),
    Overflow(OutRef),
}

/// Applies sorted messages to sorted leaf entries. Messages win over
/// entries. Overflow values of the entries they replace go to `dead`.
fn merge_into_entries(
    entries: Vec<(Key, Stored)>,
    msgs: Vec<(Key, Msg)>,
    dead: &mut Vec<Stored>,
) -> Vec<(Key, Stored)> {
    let mut out = Vec::with_capacity(entries.len() + msgs.len());
    let mut entries = entries.into_iter().peekable();
    for (k, m) in msgs {
        while let Some(e) = entries.next_if(|(ek, _)| *ek < k) {
            out.push(e);
        }
        if let Some((_, old)) = entries.next_if(|(ek, _)| *ek == k) {
            bury(old, dead);
        }
        if let Msg::Put(v) = m {
            out.push((k, v));
        }
    }
    out.extend(entries);
    out
}

/// Merges newer messages into a sorted buffer. Newer messages win.
/// Overflow values of the messages they replace go to `dead`.
fn merge_into_buffer(
    buffer: Vec<(Key, Msg)>,
    newer: Vec<(Key, Msg)>,
    dead: &mut Vec<Stored>,
) -> Vec<(Key, Msg)> {
    let mut out = Vec::with_capacity(buffer.len() + newer.len());
    let mut old = buffer.into_iter().peekable();
    for (k, m) in newer {
        while let Some(e) = old.next_if(|(ok, _)| *ok < k) {
            out.push(e);
        }
        if let Some((_, Msg::Put(v))) = old.next_if(|(ok, _)| *ok == k) {
            bury(v, dead);
        }
        out.push((k, m));
    }
    out.extend(old);
    out
}

fn bury(v: Stored, dead: &mut Vec<Stored>) {
    // A `Big` value has no pages yet; dropping it is enough.
    if matches!(v, Stored::Overflow(_)) {
        dead.push(v);
    }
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
    child: Child,
}

/// Part of a range: see [`BeTree::range_chunk`]. It holds the nodes on one
/// root-to-leaf path and which of their items it yields, and copies an
/// entry out of its node only when the entry is taken: a caller that takes
/// a few entries of a chunk pays for those few. Values stored outside their
/// nodes are read when taken too, so a chunk that has any pins the tree's
/// pages (as a [`TreeSnapshot`] does) until it is dropped.
pub struct Chunk<S: Storage> {
    shared: Option<Arc<Shared<S>>>,
    /// The path, root first. Only nodes with picked items are read from.
    nodes: Vec<NodeRef>,
    /// The leaf entries and buffered puts the chunk yields, in its order.
    picks: Vec<Pick>,
    /// The next pick to yield.
    pos: usize,
    /// The epoch pinned while the chunk lives, if it has values outside
    /// their nodes.
    pin: Option<u64>,
    /// Where the rest of the range starts (inclusive), if it may hold more.
    /// For a reverse chunk, where the rest ends (exclusive).
    pub rest: Option<Vec<u8>>,
}

/// A key or value read from the store. It derefs to `&[u8]`.
///
/// Reads hand out bytes without copying them where they can: a key or a
/// value held in a node of the tree (on a cached page, or in memory before
/// a checkpoint) comes back as a reference to that node, and reading it
/// costs a reference count instead of an allocation and a copy. Bytes from
/// anywhere else (recent commits, large values) are bytes of their own.
///
/// A `Bytes` keeps its node in memory while it lives, so a handful kept
/// for long can hold a few pages each: copy the bytes out
/// ([`Bytes::into_vec`]) to keep them. Nodes never change once built, so
/// the bytes stay the same whatever is committed meanwhile.
#[derive(Clone)]
pub struct Bytes {
    owner: Owner,
    slot: Slot,
}

/// What borrowed bytes are borrowed from.
#[derive(Clone)]
enum Owner {
    None,
    Page(Arc<PageNode>),
    Mem(Arc<Node>),
}

/// Where bytes are: in their owner, or in a vector of their own.
#[derive(Clone)]
enum Slot {
    Owned(Vec<u8>),
    /// A range of the owner's page.
    Range {
        start: u32,
        len: u32,
    },
    /// The key or inline value of an item of the owner's node.
    Item {
        item: u32,
        part: Part,
    },
}

#[derive(Debug, Clone, Copy)]
enum Part {
    Key,
    Value,
}

/// The bytes `slot` names in `owner`.
fn slice<'a>(owner: &'a Owner, slot: &'a Slot) -> &'a [u8] {
    match (slot, owner) {
        (Slot::Owned(v), _) => v,
        (Slot::Range { start, len }, Owner::Page(page)) => {
            &page.page[*start as usize..*start as usize + *len as usize]
        }
        (Slot::Item { item, part }, Owner::Mem(node)) => {
            let i = *item as usize;
            let (key, value) = match &**node {
                Node::Leaf { entries } => (&entries[i].0, &entries[i].1),
                Node::Internal { buffer, .. } => match &buffer[i] {
                    (k, Msg::Put(v)) => (k, v),
                    (_, Msg::Delete) => unreachable!("deletes are never borrowed"),
                },
            };
            match (part, value) {
                (Part::Key, _) => key,
                (Part::Value, Stored::Inline(v)) => v,
                (Part::Value, _) => unreachable!("only inline values are borrowed"),
            }
        }
        _ => unreachable!("bytes in a node come with their node"),
    }
}

impl Bytes {
    /// The bytes.
    pub fn as_slice(&self) -> &[u8] {
        slice(&self.owner, &self.slot)
    }

    /// True if the bytes are a node's, not a copy.
    #[cfg(test)]
    pub(crate) fn is_borrowed(&self) -> bool {
        !matches!(self.slot, Slot::Owned(_))
    }

    /// The bytes, as a vector of their own. Moves them if they are owned
    /// already, and copies them from their node otherwise.
    pub fn into_vec(self) -> Vec<u8> {
        match self.slot {
            Slot::Owned(v) => v,
            _ => self.as_slice().to_vec(),
        }
    }
}

/// A `(key, value)` pair from an iterator. Like [`Bytes`], it borrows from
/// the tree's nodes where it can, so iterating copies nothing: the key and
/// the value share one reference to their node.
#[derive(Clone)]
pub struct Entry {
    owner: Owner,
    key: Slot,
    value: Slot,
}

impl Entry {
    /// A pair from two handles. They share one owner where they can; a
    /// value borrowed from another node than the key is copied.
    pub(crate) fn new(key: Bytes, value: Bytes) -> Entry {
        match (key.owner, value.owner) {
            (owner, Owner::None) | (Owner::None, owner) => Entry {
                owner,
                key: key.slot,
                value: value.slot,
            },
            (owner, value_owner) => {
                let value = Slot::Owned(slice(&value_owner, &value.slot).to_vec());
                Entry {
                    owner,
                    key: key.slot,
                    value,
                }
            }
        }
    }

    pub fn key(&self) -> &[u8] {
        slice(&self.owner, &self.key)
    }

    pub fn value(&self) -> &[u8] {
        slice(&self.owner, &self.value)
    }

    /// The key and the value, as handles.
    pub fn into_parts(self) -> (Bytes, Bytes) {
        let key = Bytes {
            owner: self.owner.clone(),
            slot: self.key,
        };
        let value = Bytes {
            owner: self.owner,
            slot: self.value,
        };
        (key, value)
    }

    /// The key and the value, as vectors of their own: see
    /// [`Bytes::into_vec`].
    pub fn into_pair(self) -> (Vec<u8>, Vec<u8>) {
        let (key, value) = self.into_parts();
        (key.into_vec(), value.into_vec())
    }

    /// True if the key and value are a node's, not copies.
    #[cfg(test)]
    pub(crate) fn is_borrowed(&self) -> bool {
        !matches!(self.key, Slot::Owned(_)) && !matches!(self.value, Slot::Owned(_))
    }
}

impl std::fmt::Debug for Entry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Entry")
            .field(&self.key())
            .field(&self.value())
            .finish()
    }
}

impl PartialEq for Entry {
    fn eq(&self, other: &Self) -> bool {
        self.key() == other.key() && self.value() == other.value()
    }
}

impl Eq for Entry {}

impl From<Vec<u8>> for Bytes {
    fn from(v: Vec<u8>) -> Self {
        Bytes {
            owner: Owner::None,
            slot: Slot::Owned(v),
        }
    }
}

impl From<&[u8]> for Bytes {
    fn from(v: &[u8]) -> Self {
        Bytes::from(v.to_vec())
    }
}

impl From<Bytes> for Vec<u8> {
    fn from(b: Bytes) -> Self {
        b.into_vec()
    }
}

impl std::ops::Deref for Bytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl AsRef<[u8]> for Bytes {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl std::borrow::Borrow<[u8]> for Bytes {
    fn borrow(&self) -> &[u8] {
        self.as_slice()
    }
}

impl std::fmt::Debug for Bytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(self.as_slice(), f)
    }
}

impl PartialEq for Bytes {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for Bytes {}

impl PartialOrd for Bytes {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Bytes {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.as_slice().cmp(other.as_slice())
    }
}

impl std::hash::Hash for Bytes {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.as_slice().hash(state)
    }
}

impl PartialEq<[u8]> for Bytes {
    fn eq(&self, other: &[u8]) -> bool {
        self.as_slice() == other
    }
}

impl PartialEq<&[u8]> for Bytes {
    fn eq(&self, other: &&[u8]) -> bool {
        self.as_slice() == *other
    }
}

impl<const N: usize> PartialEq<[u8; N]> for Bytes {
    fn eq(&self, other: &[u8; N]) -> bool {
        self.as_slice() == other
    }
}

impl<const N: usize> PartialEq<&[u8; N]> for Bytes {
    fn eq(&self, other: &&[u8; N]) -> bool {
        self.as_slice() == *other
    }
}

impl PartialEq<Vec<u8>> for Bytes {
    fn eq(&self, other: &Vec<u8>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl PartialEq<Bytes> for Vec<u8> {
    fn eq(&self, other: &Bytes) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl PartialEq<Bytes> for [u8] {
    fn eq(&self, other: &Bytes) -> bool {
        self == other.as_slice()
    }
}

impl PartialEq<Bytes> for &[u8] {
    fn eq(&self, other: &Bytes) -> bool {
        *self == other.as_slice()
    }
}

/// A leaf entry or buffered message: `node` indexes the chunk's path.
#[derive(Debug, Clone, Copy)]
struct Pick {
    node: u32,
    item: u32,
}

impl<S: Storage> Chunk<S> {
    pub(crate) fn empty() -> Self {
        Chunk {
            shared: None,
            nodes: Vec::new(),
            picks: Vec::new(),
            pos: 0,
            pin: None,
            rest: None,
        }
    }

    /// Entries not yet taken.
    pub fn len(&self) -> usize {
        self.picks.len() - self.pos
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The key of the next entry, without copying it.
    pub fn peek_key(&self) -> Option<&[u8]> {
        let p = self.picks.get(self.pos)?;
        Some(self.nodes[p.node as usize].item_key(p.item as usize))
    }

    /// Skips the next entry without copying it.
    pub fn skip_entry(&mut self) {
        self.pos = (self.pos + 1).min(self.picks.len());
    }

    /// Takes the next entry, borrowed from its node: see [`Entry`]. If
    /// reading the value fails, the key comes back with the error, so a
    /// caller can look the value up again.
    pub fn next_entry(&mut self) -> Option<std::result::Result<Entry, (Bytes, Error)>> {
        let p = *self.picks.get(self.pos)?;
        self.pos += 1;
        let (node, i) = (&self.nodes[p.node as usize], p.item as usize);
        let (owner, key) = (node.owner(), node.key_slot(i));
        let value = match node.value_slot(i).expect("deletes are never picked") {
            Ok(slot) => slot,
            Err(stored) => {
                let shared = self.shared.as_ref().expect("a chunk with picks has a tree");
                match shared.resolve(stored) {
                    Ok(v) => Slot::Owned(v),
                    Err(e) => return Some(Err((Bytes { owner, slot: key }, e))),
                }
            }
        };
        Some(Ok(Entry { owner, key, value }))
    }
}

impl<S: Storage> Iterator for Chunk<S> {
    type Item = Result<(Vec<u8>, Vec<u8>)>;

    fn next(&mut self) -> Option<Self::Item> {
        Some(self.next_entry()?.map(Entry::into_pair).map_err(|(_, e)| e))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.len(), Some(self.len()))
    }
}

impl<S: Storage> Drop for Chunk<S> {
    fn drop(&mut self) {
        if let (Some(shared), Some(epoch)) = (&self.shared, self.pin) {
            shared.unpin(epoch);
        }
    }
}

impl<S: Storage> std::fmt::Debug for Chunk<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Chunk")
            .field("len", &self.len())
            .field("rest", &self.rest)
            .finish()
    }
}

/// A streaming range read over a tree or a snapshot: see [`BeTree::iter`].
pub struct Iter<'a, S: Storage> {
    shared: &'a Arc<Shared<S>>,
    root: &'a Option<Child>,
    /// The epoch of the snapshot read, or `None` for the tree itself.
    epoch: Option<u64>,
    buf: Chunk<S>,
    /// The bound the next chunk moves from: the start going forward, the end
    /// in reverse. `None` once the range is exhausted.
    next: Option<Bound<Vec<u8>>>,
    /// The other bound, which stays put.
    fixed: Bound<Vec<u8>>,
    rev: bool,
}

impl<S: Storage> Iterator for Iter<'_, S> {
    type Item = Result<(Vec<u8>, Vec<u8>)>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(entry) = self.buf.next() {
                if entry.is_err() {
                    self.next = None;
                    self.buf = Chunk::empty();
                }
                return Some(entry);
            }
            let from = self.next.take()?;
            let (moving, fixed) = (as_slice(&from), as_slice(&self.fixed));
            let chunk = if self.rev {
                self.shared
                    .range_chunk_rev(self.root, fixed, moving, self.epoch)
            } else {
                self.shared
                    .range_chunk(self.root, moving, fixed, self.epoch)
            };
            match chunk {
                Ok(mut chunk) => {
                    let edge = if self.rev {
                        Bound::Excluded
                    } else {
                        Bound::Included
                    };
                    self.next = chunk.rest.take().map(edge);
                    self.buf = chunk;
                    if let Err(e) = no_stall(&self.next, &from) {
                        self.buf = Chunk::empty();
                        self.next = None;
                        return Some(Err(e));
                    }
                }
                Err(e) => return Some(Err(e)),
            }
        }
    }
}

/// Fails if a range iterator would resume from the bound it just read from,
/// which would repeat the same chunk forever.
pub(crate) fn no_stall(next: &Option<Bound<Vec<u8>>>, from: &Bound<Vec<u8>>) -> Result<()> {
    if next.as_ref() == Some(from) {
        return Err(Error::Corrupt(format!(
            "range iteration made no progress past {from:?}"
        )));
    }
    Ok(())
}

/// Borrows an owned bound as a slice bound.
pub(crate) fn as_slice(b: &Bound<Vec<u8>>) -> Bound<&[u8]> {
    b.as_ref().map(|v| v.as_slice())
}

/// The deepest a tree may be. A tree whose nodes each have two children at
/// least reaches 64 levels only past 2^63 entries, so a deeper one has a
/// cycle.
pub const MAX_DEPTH: usize = 64;

/// Pages the cache holds unless [`BeTree::set_cache_capacity`] says otherwise.
pub const DEFAULT_CACHE_PAGES: usize = 1024;

/// What [`BeTree::check`] found.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TreeStats {
    /// Pages reachable from the root, overflow and unit pages included.
    pub pages: usize,
    /// Pages holding value tails in units.
    pub unit_pages: usize,
    /// Overflow pages, and the values stored in them (hidden, superseded
    /// messages included).
    pub overflow_pages: usize,
    pub overflow_values: usize,
    /// Levels from the root to the leaves (0 for an empty tree).
    pub depth: usize,
    /// Entries stored in leaves.
    pub leaf_entries: usize,
    /// Messages waiting in internal buffers.
    pub buffered_messages: usize,
    /// Nodes other than the root below the merge threshold. Merges keep
    /// this low, but it is not always zero: a node is only merged when a
    /// flush reaches it.
    pub underfull_nodes: usize,
    /// Nodes changed since the last commit, held in memory, not in pages.
    pub memory_nodes: usize,
}

/// What [`BeTree::check`] has reached so far.
#[derive(Default)]
struct Reached {
    /// Node and overflow pages.
    pages: HashSet<PageId>,
    /// Units referenced by values, by page.
    units: BTreeMap<PageId, u128>,
}

/// What readers share with the tree: page I/O, the page cache, and the
/// registry of open snapshots. Every read goes through it.
struct Shared<S: Storage> {
    io: Arc<PageIo<S>>,
    /// Decoded committed nodes.
    cache: Mutex<ClockCache<Arc<PageNode>>>,
    epochs: Mutex<Epochs>,
}

/// Snapshot epochs. A snapshot pins the epoch it was taken in; a page freed
/// later is tagged with the next epoch, so it may be in use exactly while a
/// snapshot with a smaller epoch is alive.
#[derive(Default)]
struct Epochs {
    next: u64,
    live: BTreeMap<u64, usize>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    // Every structure behind these locks is consistent between calls, so a
    // panic elsewhere while one was held leaves nothing broken.
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl<S: Storage> Shared<S> {
    fn payload(&self) -> usize {
        self.io.payload_size()
    }

    fn overflow_capacity(&self) -> usize {
        self.payload() - OVERFLOW_HEADER
    }

    /// The oldest epoch an open snapshot pins, or `u64::MAX` if none is open.
    fn oldest_reader(&self) -> u64 {
        lock(&self.epochs)
            .live
            .keys()
            .next()
            .copied()
            .unwrap_or(u64::MAX)
    }

    fn load(&self, child: &Child) -> Result<NodeRef> {
        let id = match child {
            Child::Mem(node) => return Ok(NodeRef::Mem(node.clone())),
            Child::Page(id) => *id,
        };
        if let Some(node) = lock(&self.cache).get(id) {
            return Ok(NodeRef::Page(node.clone()));
        }
        // Read without holding the lock, so other readers are not blocked
        // on this page's I/O. The page is read in place, not decoded.
        let node = Arc::new(PageNode::parse(id, self.io.read_page(id)?)?);
        lock(&self.cache).insert(id, node.clone());
        Ok(NodeRef::Page(node))
    }

    /// How a value of `len` bytes is split: full overflow pages, and the
    /// bytes left for its tail.
    fn split(&self, len: usize) -> (usize, usize) {
        let cap = self.overflow_capacity();
        (len / cap, len % cap)
    }

    /// Reads a value stored outside its node. Returns its data (with
    /// `data`, else nothing) and its overflow pages. The tail is read, and
    /// its checksum verified, only with `data`.
    fn read_chain(&self, r: &OutRef, data: bool) -> Result<(Val, Vec<PageId>)> {
        let len = r.len as usize;
        let cap = self.overflow_capacity();
        let (count, _) = self.check_parts(r)?;
        let mut out = Vec::with_capacity(if data { len } else { 0 });
        let mut pages = Vec::with_capacity(count);
        let mut id = r.first;
        for i in 0..count {
            let page = self.io.read_page(id)?;
            let next = u64::from_le_bytes(page[..8].try_into().unwrap());
            if data {
                out.extend_from_slice(&page[OVERFLOW_HEADER..OVERFLOW_HEADER + cap]);
            }
            pages.push(id);
            let last = i + 1 == count;
            if last != (next == 0) {
                return Err(Error::Corrupt(format!(
                    "overflow page {id}: chain length disagrees with value length"
                )));
            }
            id = next;
        }
        if data && let Some(t) = r.tail {
            out.extend(self.read_tail(r, &t)?);
        }
        Ok((out, pages))
    }

    /// Checks that a reference has the parts its length calls for, and
    /// returns its overflow page count and tail length.
    fn check_parts(&self, r: &OutRef) -> Result<(usize, usize)> {
        let len = r.len as usize;
        let (count, tail_len) = self.split(len);
        if (count > 0) != (r.first != 0) || (tail_len > 0) != r.tail.is_some() {
            return Err(Error::Corrupt(format!(
                "reference to a {len}-byte value has the wrong parts"
            )));
        }
        if let Some(t) = r.tail {
            let units: u32 = t.runs().map(|run| run.units).sum();
            if units as usize != tail_len.div_ceil(UNIT_SIZE)
                || t.runs().any(|run| run.units == 0)
                || t.second.is_some() && t.first.units as usize * UNIT_SIZE >= tail_len
            {
                return Err(Error::Corrupt(format!(
                    "tail of a {len}-byte value has the wrong units"
                )));
            }
        }
        Ok((count, tail_len))
    }

    /// Reads a value's tail and verifies its checksum.
    fn read_tail(&self, r: &OutRef, t: &Tail) -> Result<Vec<u8>> {
        let (_, tail_len) = self.split(r.len as usize);
        let mut out = Vec::with_capacity(tail_len);
        for run in t.runs() {
            let want = (run.units as usize * UNIT_SIZE).min(tail_len - out.len());
            out.extend(self.io.read_units(run.page, run.unit, want)?);
        }
        if tail_crc(t.runs(), &out) != t.crc {
            return Err(Error::Corrupt(format!(
                "checksum mismatch in the units of page {}",
                t.first.page
            )));
        }
        Ok(out)
    }

    /// The bytes of a value. Takes it by value, so inline bytes are moved,
    /// not copied again.
    fn resolve(&self, v: Stored) -> Result<Val> {
        match v {
            Stored::Inline(v) => Ok(v),
            Stored::Big(v) => v.to_vec(),
            Stored::Overflow(r) => Ok(self.read_chain(&r, true)?.0),
        }
    }

    fn get(&self, root: &Option<Child>, key: &[u8]) -> Result<Option<Vec<u8>>> {
        self.locate(root, key)?.map(|v| self.resolve(v)).transpose()
    }

    /// The value of `key`, borrowed from its node where the node holds it.
    fn get_bytes(&self, root: &Option<Child>, key: &[u8]) -> Result<Option<Bytes>> {
        let Some((node, i)) = self.find(root, key)? else {
            return Ok(None);
        };
        match node.value_slot(i) {
            None => Ok(None),
            Some(Ok(slot)) => Ok(Some(Bytes {
                owner: node.owner(),
                slot,
            })),
            Some(Err(stored)) => self.resolve(stored).map(|v| Some(Bytes::from(v))),
        }
    }

    /// The value stored under `key`, as its node holds it.
    fn locate(&self, root: &Option<Child>, key: &[u8]) -> Result<Option<Stored>> {
        let Some((node, i)) = self.find(root, key)? else {
            return Ok(None);
        };
        Ok(if node.is_leaf() {
            Some(node.entry_value(i))
        } else {
            match node.msg(i) {
                Msg::Put(v) => Some(v),
                Msg::Delete => None,
            }
        })
    }

    /// The node that decides `key`, and its item there: a leaf entry, or a
    /// buffered message, which may be a delete.
    fn find(&self, root: &Option<Child>, key: &[u8]) -> Result<Option<(NodeRef, usize)>> {
        let Some(root) = root else {
            return Ok(None);
        };
        let mut node = self.load(root)?;
        let mut depth = 1;
        loop {
            let found = node.find_item(key);
            if node.is_leaf() {
                return Ok(found.map(|i| (node, i)));
            }
            if let Some(i) = found {
                return Ok(Some((node, i)));
            }
            let i = node.pivot_partition(|p| p <= key);
            node = self.descend(&node.child(i), &mut depth)?;
        }
    }

    /// The first non-empty part of a range: see [`BeTree::range_chunk`].
    /// A chunk that holds values outside their nodes pins `epoch` (the
    /// epoch of the snapshot read), or a new epoch for the tree itself.
    fn range_chunk(
        self: &Arc<Self>,
        root: &Option<Child>,
        start: Bound<&[u8]>,
        end: Bound<&[u8]>,
        epoch: Option<u64>,
    ) -> Result<Chunk<S>> {
        let Some(root) = root else {
            return Ok(Chunk::empty());
        };
        let mut start = start.map(<[u8]>::to_vec);
        loop {
            if crate::storage::is_empty_range(as_slice(&start), end) {
                return Ok(Chunk::empty());
            }
            let (path, hi) = self.path_from(root, as_slice(&start))?;
            // Stop at the leaf's upper pivot, if the range goes past it.
            let hi = hi.filter(|hi| before_end(hi, end));
            // The next chunk must start past this one, or a damaged tree
            // could make an iterator loop forever.
            if let (Some(hi), Bound::Included(s) | Bound::Excluded(s)) = (&hi, &start)
                && hi <= s
            {
                return Err(Error::Corrupt(format!(
                    "leaf bound {hi:?} does not advance past {s:?}"
                )));
            }
            let chunk_end = match &hi {
                Some(hi) => Bound::Excluded(hi.as_slice()),
                None => end,
            };
            let picks = pick(&path, as_slice(&start), chunk_end);
            match hi {
                Some(hi) if picks.is_empty() => start = Bound::Included(hi),
                rest => return Ok(self.chunk(path, picks, rest, epoch)),
            }
        }
    }

    /// The path from `root` to the leaf that holds the first keys after
    /// `start`, and that leaf's upper bound (exclusive), or `None` for the
    /// last leaf.
    fn path_from(&self, root: &Child, start: Bound<&[u8]>) -> Result<(Vec<NodeRef>, Option<Key>)> {
        let mut hi = None;
        let mut node = self.load(root)?;
        let mut depth = 1;
        let mut path = Vec::new();
        while !node.is_leaf() {
            let i = match start {
                // Keys after an excluded `s` start in the same child as `s`.
                Bound::Included(s) | Bound::Excluded(s) => node.pivot_partition(|p| p <= s),
                Bound::Unbounded => 0,
            };
            // Inner pivots lie within the outer bounds, so the deepest one
            // is the tightest.
            if i < node.pivot_count() {
                hi = Some(node.pivot(i).to_vec());
            }
            let child = self.descend(&node.child(i), &mut depth)?;
            path.push(std::mem::replace(&mut node, child));
        }
        path.push(node);
        Ok((path, hi))
    }

    /// The mirror of [`Shared::range_chunk`]: the last non-empty part of the
    /// range, in descending key order. `rest` is where the rest of the range
    /// ends (exclusive).
    fn range_chunk_rev(
        self: &Arc<Self>,
        root: &Option<Child>,
        start: Bound<&[u8]>,
        end: Bound<&[u8]>,
        epoch: Option<u64>,
    ) -> Result<Chunk<S>> {
        let Some(root) = root else {
            return Ok(Chunk::empty());
        };
        let mut end = end.map(<[u8]>::to_vec);
        loop {
            if crate::storage::is_empty_range(start, as_slice(&end)) {
                return Ok(Chunk::empty());
            }
            let (path, lo) = self.path_to(root, as_slice(&end))?;
            // Stop at the leaf's lower pivot, if the range goes below it.
            let lo = lo.filter(|lo| !ends_before(lo, start));
            // The next chunk must end below this one, or a damaged tree
            // could make an iterator loop forever.
            if let Some(lo) = &lo {
                let stuck = match &end {
                    Bound::Included(e) => lo > e,
                    Bound::Excluded(e) => lo >= e,
                    Bound::Unbounded => false,
                };
                if stuck {
                    return Err(Error::Corrupt(format!(
                        "leaf bound {lo:?} does not fall below {end:?}"
                    )));
                }
            }
            let chunk_start = match &lo {
                Some(lo) => Bound::Included(lo.as_slice()),
                None => start,
            };
            let mut picks = pick(&path, chunk_start, as_slice(&end));
            picks.reverse();
            match lo {
                Some(lo) if picks.is_empty() => end = Bound::Excluded(lo),
                rest => return Ok(self.chunk(path, picks, rest, epoch)),
            }
        }
    }

    /// The path from `root` to the leaf that holds the last keys before
    /// `end`, and that leaf's lower bound (inclusive), or `None` for the
    /// first leaf.
    fn path_to(&self, root: &Child, end: Bound<&[u8]>) -> Result<(Vec<NodeRef>, Option<Key>)> {
        let mut lo = None;
        let mut node = self.load(root)?;
        let mut depth = 1;
        let mut path = Vec::new();
        while !node.is_leaf() {
            // Child i holds keys in [pivots[i-1], pivots[i]).
            let i = match end {
                Bound::Included(e) => node.pivot_partition(|p| p <= e),
                // Keys below an excluded pivot end in the child before it.
                Bound::Excluded(e) => node.pivot_partition(|p| p < e),
                Bound::Unbounded => node.pivot_count(),
            };
            if i > 0 {
                lo = Some(node.pivot(i - 1).to_vec());
            }
            let child = self.descend(&node.child(i), &mut depth)?;
            path.push(std::mem::replace(&mut node, child));
        }
        path.push(node);
        Ok((path, lo))
    }

    /// A chunk of `picks` from `path`. It pins an epoch if it holds values
    /// outside their nodes, so their pages stay as they are until it has
    /// read them: the epoch of the snapshot read, or a new one for the
    /// tree itself.
    fn chunk(
        self: &Arc<Self>,
        path: Vec<NodeRef>,
        picks: Vec<Pick>,
        rest: Option<Key>,
        epoch: Option<u64>,
    ) -> Chunk<S> {
        let outside = picks
            .iter()
            .any(|p| !path[p.node as usize].value_in_node(p.item as usize));
        Chunk {
            shared: Some(self.clone()),
            nodes: path,
            picks,
            pos: 0,
            pin: outside.then(|| self.pin(epoch)),
            rest,
        }
    }

    /// Pins `epoch`, or a new epoch, as a snapshot does. Pages freed from
    /// then on are not reused until [`Shared::unpin`].
    fn pin(&self, epoch: Option<u64>) -> u64 {
        let mut epochs = lock(&self.epochs);
        let epoch = epoch.unwrap_or_else(|| {
            epochs.next += 1;
            epochs.next - 1
        });
        *epochs.live.entry(epoch).or_default() += 1;
        epoch
    }

    fn unpin(&self, epoch: u64) {
        let mut epochs = lock(&self.epochs);
        if let Some(n) = epochs.live.get_mut(&epoch) {
            *n -= 1;
            if *n == 0 {
                epochs.live.remove(&epoch);
            }
        }
    }

    /// Loads the child one level below `depth`, and counts the level. A
    /// damaged tree could link a node back to an ancestor, so descents stop
    /// at [`MAX_DEPTH`].
    fn descend(&self, child: &Child, depth: &mut usize) -> Result<NodeRef> {
        *depth += 1;
        if *depth > MAX_DEPTH {
            return Err(Error::Corrupt(format!(
                "tree is deeper than {MAX_DEPTH} levels: a cycle?"
            )));
        }
        self.load(child)
    }
}

/// The items of `path` (root first, a leaf last) that a range read from
/// `start` to `end` returns, in key order, without copying any. The bounds
/// must lie within the leaf's key range. Each node's messages are newer
/// than everything below it, so they are merged in from the leaf up: a put
/// replaces the item below it, a delete hides it.
fn pick(path: &[NodeRef], start: Bound<&[u8]>, end: Bound<&[u8]>) -> Vec<Pick> {
    let within = |n: &NodeRef| {
        let lo = n.item_partition(|k| !after_start(k, start));
        let hi = n.item_partition(|k| before_end(k, end)).max(lo);
        lo..hi
    };
    let key = |p: &Pick| path[p.node as usize].item_key(p.item as usize);
    let leaf = path.len() - 1;
    let mut picks: Vec<Pick> = within(&path[leaf])
        .map(|i| Pick {
            node: leaf as u32,
            item: i as u32,
        })
        .collect();
    for (level, node) in path[..leaf].iter().enumerate().rev() {
        let msgs = within(node);
        if msgs.is_empty() {
            continue;
        }
        let mut out = Vec::with_capacity(picks.len() + msgs.len());
        let mut below = picks.into_iter().peekable();
        for i in msgs {
            let k = node.item_key(i);
            while let Some(p) = below.next_if(|p| key(p) < k) {
                out.push(p);
            }
            below.next_if(|p| key(p) == k);
            if node.msg_is_put(i) {
                out.push(Pick {
                    node: level as u32,
                    item: i as u32,
                });
            }
        }
        out.extend(below);
        picks = out;
    }
    picks
}

/// A read-only view of a tree as it was when [`BeTree::snapshot`] took it.
/// It reads without any lock on the tree, which may keep changing and
/// committing: the pages it uses are not reused while it is alive. Keep it
/// short-lived, since it holds those pages back.
pub struct TreeSnapshot<S: Storage> {
    shared: Arc<Shared<S>>,
    root: Option<Child>,
    epoch: u64,
}

impl<S: Storage> TreeSnapshot<S> {
    /// The value stored under `key`, if any.
    pub fn get(&self, key: &[u8]) -> Result<Option<Vec<u8>>> {
        self.shared.get(&self.root, key)
    }

    /// Like [`TreeSnapshot::get`], borrowing the value from its node where
    /// the node holds it: see [`Bytes`].
    pub fn get_bytes(&self, key: &[u8]) -> Result<Option<Bytes>> {
        self.shared.get_bytes(&self.root, key)
    }

    /// A cursor that reads the value stored under `key` a piece at a time,
    /// so a large value is never read into memory whole. It keeps the
    /// snapshot, and with it the value's pages, alive.
    pub fn value(self: &Arc<Self>, key: &[u8]) -> Result<Option<ValueCursor<S>>> {
        let Some(value) = self.shared.locate(&self.root, key)? else {
            return Ok(None);
        };
        if let Stored::Overflow(r) = &value {
            self.shared.check_parts(r)?;
        }
        Ok(Some(ValueCursor {
            snapshot: self.clone(),
            value,
            piece_start: 0,
            piece: Vec::new(),
            next_page: 0,
            next_index: 0,
        }))
    }

    /// Every `(key, value)` pair with a key within the bounds, in key order.
    pub fn range(&self, start: Bound<&[u8]>, end: Bound<&[u8]>) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
        self.iter(start, end).collect()
    }

    /// Streams the `(key, value)` pairs within the bounds, in key order.
    pub fn iter(&self, start: Bound<&[u8]>, end: Bound<&[u8]>) -> Iter<'_, S> {
        Iter::new(
            &self.shared,
            &self.root,
            Some(self.epoch),
            start,
            end,
            false,
        )
    }

    /// Streams the `(key, value)` pairs within the bounds, last key first.
    pub fn iter_rev(&self, start: Bound<&[u8]>, end: Bound<&[u8]>) -> Iter<'_, S> {
        Iter::new(&self.shared, &self.root, Some(self.epoch), start, end, true)
    }

    /// See [`BeTree::range_chunk`]. The chunk may outlive the snapshot: if
    /// it holds values outside their nodes, it pins the snapshot's pages
    /// itself.
    pub fn range_chunk(&self, start: Bound<&[u8]>, end: Bound<&[u8]>) -> Result<Chunk<S>> {
        self.shared
            .range_chunk(&self.root, start, end, Some(self.epoch))
    }

    /// See [`BeTree::range_chunk_rev`].
    pub fn range_chunk_rev(&self, start: Bound<&[u8]>, end: Bound<&[u8]>) -> Result<Chunk<S>> {
        self.shared
            .range_chunk_rev(&self.root, start, end, Some(self.epoch))
    }
}

/// Reads one value of a snapshot a piece at a time: see
/// [`TreeSnapshot::value`]. A value in overflow pages is read a page at a
/// time, best in order: reading backwards walks the chain from its start.
pub struct ValueCursor<S: Storage> {
    snapshot: Arc<TreeSnapshot<S>>,
    value: Stored,
    /// For a value in overflow pages, the loaded piece (a page's data or
    /// the tail) and where it starts in the value.
    piece_start: usize,
    piece: Vec<u8>,
    /// The overflow page the chain continues with, and its index.
    next_page: PageId,
    next_index: usize,
}

impl<S: Storage> ValueCursor<S> {
    pub fn len(&self) -> u64 {
        match &self.value {
            Stored::Inline(v) => v.len() as u64,
            Stored::Big(b) => b.len(),
            Stored::Overflow(r) => r.len as u64,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Fills the start of `buf` with the value's bytes from `pos`, and
    /// returns how many. Returns 0 only at the end of the value, or for an
    /// empty `buf`.
    pub fn read_at(&mut self, pos: u64, buf: &mut [u8]) -> Result<usize> {
        let len = self.len();
        if pos >= len || buf.is_empty() {
            return Ok(0);
        }
        let pos = pos as usize; // below the length, so it fits
        match &self.value {
            Stored::Inline(v) => {
                let n = buf.len().min(v.len() - pos);
                buf[..n].copy_from_slice(&v[pos..pos + n]);
                Ok(n)
            }
            Stored::Big(b) => {
                let n = buf
                    .len()
                    .min(len as usize - pos)
                    .min(crate::storage::blob::READ_CHUNK);
                b.read_at(pos as u64, &mut buf[..n])?;
                Ok(n)
            }
            Stored::Overflow(_) => {
                if !(self.piece_start..self.piece_start + self.piece.len()).contains(&pos) {
                    self.load_piece(pos)?;
                }
                let at = pos - self.piece_start;
                let n = buf.len().min(self.piece.len() - at);
                buf[..n].copy_from_slice(&self.piece[at..at + n]);
                Ok(n)
            }
        }
    }

    /// Loads the overflow page or tail that holds byte `pos`.
    fn load_piece(&mut self, pos: usize) -> Result<()> {
        let Stored::Overflow(r) = &self.value else {
            unreachable!("only values in overflow pages have pieces");
        };
        let shared = &self.snapshot.shared;
        let cap = shared.overflow_capacity();
        let (count, _) = shared.split(r.len as usize);
        let index = pos / cap;
        if index >= count {
            let t = r.tail.expect("checked when the cursor was made");
            self.piece = shared.read_tail(r, &t)?;
            self.piece_start = count * cap;
            return Ok(());
        }
        if index < self.next_index || self.next_index == 0 {
            self.next_page = r.first;
            self.next_index = 0;
        }
        loop {
            let id = self.next_page;
            let page = shared.io.read_page(id)?;
            let next = u64::from_le_bytes(page[..8].try_into().unwrap());
            if (self.next_index + 1 == count) != (next == 0) {
                return Err(Error::Corrupt(format!(
                    "overflow page {id}: chain length disagrees with value length"
                )));
            }
            self.next_page = next;
            self.next_index += 1;
            if self.next_index == index + 1 {
                self.piece = page[OVERFLOW_HEADER..OVERFLOW_HEADER + cap].to_vec();
                self.piece_start = index * cap;
                return Ok(());
            }
        }
    }
}

impl<S: Storage> Drop for TreeSnapshot<S> {
    fn drop(&mut self) {
        self.shared.unpin(self.epoch);
    }
}

impl<'a, S: Storage> Iter<'a, S> {
    fn new(
        shared: &'a Arc<Shared<S>>,
        root: &'a Option<Child>,
        epoch: Option<u64>,
        start: Bound<&[u8]>,
        end: Bound<&[u8]>,
        rev: bool,
    ) -> Self {
        let (moving, fixed) = if rev { (end, start) } else { (start, end) };
        Iter {
            shared,
            root,
            epoch,
            buf: Chunk::empty(),
            next: Some(moving.map(<[u8]>::to_vec)),
            fixed: fixed.map(<[u8]>::to_vec),
            rev,
        }
    }
}

/// An ordered map from byte keys to byte values, stored in one file.
///
/// Reads see the writes of the current, uncommitted transaction.
/// [`BeTree::commit`] makes them durable, and [`BeTree::rollback`] drops them.
/// If `put` or `delete` fails after it has started changing the tree, the
/// whole transaction is rolled back before the error is returned.
pub struct BeTree<S: Storage> {
    pager: Pager<S>,
    shared: Arc<Shared<S>>,
    /// The current root, uncommitted changes included. `None` when empty.
    root: Option<Child>,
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
            root: committed_root(&pager),
            shared: Arc::new(Shared {
                io: pager.io().clone(),
                cache: Mutex::new(ClockCache::new(DEFAULT_CACHE_PAGES)),
                epochs: Mutex::default(),
            }),
            pager,
        }
    }

    /// Empties the page cache and sets how many pages it may hold
    /// (0 disables it).
    pub fn set_cache_capacity(&mut self, pages: usize) {
        lock(&self.shared.cache).reset(pages);
    }

    pub fn cache_stats(&self) -> CacheStats {
        lock(&self.shared.cache).stats()
    }

    pub fn pager(&self) -> &Pager<S> {
        &self.pager
    }

    /// Sets how commits make themselves durable (see [`CommitSyncs`]).
    pub fn set_commit_syncs(&mut self, syncs: CommitSyncs) {
        self.pager.set_commit_syncs(syncs);
    }

    fn payload(&self) -> usize {
        self.pager.payload_size()
    }

    /// The longest key accepted.
    pub fn max_key_len(&self) -> usize {
        self.payload() / 8
    }

    /// The largest value accepted.
    pub fn max_value_len(&self) -> usize {
        MAX_VALUE_LEN
    }

    /// The most bytes a key and its value may take together and still be
    /// stored inline, in the node.
    pub fn max_inline_len(&self) -> usize {
        self.payload() / 4
    }

    fn overflow_capacity(&self) -> usize {
        self.shared.overflow_capacity()
    }

    /// A read-only view of the tree as it is now, uncommitted changes
    /// included, for reading while the tree changes (from other threads too).
    pub fn snapshot(&self) -> TreeSnapshot<S> {
        TreeSnapshot {
            shared: self.shared.clone(),
            root: self.root.clone(),
            epoch: self.shared.pin(None),
        }
    }

    /// Snapshots still open.
    pub fn open_snapshots(&self) -> usize {
        lock(&self.shared.epochs).live.values().sum()
    }

    /// Frees a page the tree no longer uses. Open snapshots may still read
    /// it, so it waits in limbo until they are gone.
    fn free_page(&mut self, id: PageId) -> Result<()> {
        let epoch = lock(&self.shared.epochs).next;
        self.pager.free_deferred(id, epoch)
    }

    /// Writes a large value outside the tree: whole overflow pages, then
    /// the rest in units. Reads it a page at a time, so a value read from
    /// the log is never held in memory whole, and checks it against its
    /// checksum, if it has one.
    fn write_chain(&mut self, value: &Blob) -> Result<Stored> {
        let len = usize::try_from(value.len())
            .ok()
            .filter(|&n| n <= MAX_VALUE_LEN)
            .ok_or(Error::InvalidArgument("value too large"))?;
        let (count, tail_len) = self.shared.split(len);
        let cap = self.overflow_capacity();
        let mut crc = crc32fast::Hasher::new();
        let ids: Vec<PageId> = (0..count).map(|_| self.pager.allocate()).collect();
        // Read whole pages' worth in chunks of about 1 MiB: one read per
        // page would cost a system call each for a value in the log.
        let per_read = (crate::storage::blob::READ_CHUNK / cap).max(1);
        // One buffer of whole pages per chunk. The chunk's data is read
        // into its end, then each page's part moves forward to its place
        // behind the page's link: every page adds a link and a checksum, so
        // a part never moves past the start of the next one.
        let page_size = self.pager.page_size();
        let mut pages = Vec::new();
        for first in (0..count).step_by(per_read) {
            let n = per_read.min(count - first);
            pages.resize(n * page_size, 0);
            let data_at = n * (page_size - cap);
            value.read_at((first * cap) as u64, &mut pages[data_at..])?;
            crc.update(&pages[data_at..]);
            for j in 0..n {
                let page = j * page_size;
                pages.copy_within(
                    data_at + j * cap..data_at + (j + 1) * cap,
                    page + OVERFLOW_HEADER,
                );
                let next = ids.get(first + j + 1).copied().unwrap_or(0);
                pages[page..page + OVERFLOW_HEADER].copy_from_slice(&next.to_le_bytes());
            }
            self.pager
                .write_laid_out(&ids[first..first + n], &mut pages)?;
        }
        let tail = if tail_len > 0 {
            let mut rest = vec![0u8; tail_len];
            value.read_at((count * cap) as u64, &mut rest)?;
            crc.update(&rest);
            let runs = self
                .pager
                .allocate_units(tail_len.div_ceil(UNIT_SIZE) as u32);
            let mut written = 0;
            for &run in &runs {
                let part = &rest[written..(written + run.units as usize * UNIT_SIZE).min(tail_len)];
                self.pager.write_units(run, part)?;
                written += part.len();
            }
            Some(Tail {
                first: runs[0],
                second: runs.get(1).copied(),
                crc: tail_crc(runs.iter().copied(), &rest),
            })
        } else {
            None
        };
        if value.checksum().is_some_and(|want| want != crc.finalize()) {
            return Err(Error::Corrupt("checksum mismatch in a large value".into()));
        }
        Ok(Stored::Overflow(OutRef {
            len: len as u32,
            first: ids.first().copied().unwrap_or(0),
            tail,
        }))
    }

    /// Frees the pages of superseded values.
    fn free_values(&mut self, dead: Vec<Stored>) -> Result<()> {
        for v in dead {
            if let Stored::Overflow(r) = v {
                for id in self.shared.read_chain(&r, false)?.1 {
                    self.free_page(id)?;
                }
                if let Some(t) = r.tail {
                    let epoch = lock(&self.shared.epochs).next;
                    for run in t.runs() {
                        self.pager.free_units_deferred(run, epoch)?;
                    }
                }
            }
        }
        Ok(())
    }

    // ---- reads ----

    /// The value stored under `key`, if any.
    pub fn get(&self, key: &[u8]) -> Result<Option<Vec<u8>>> {
        self.shared.get(&self.root, key)
    }

    /// Every `(key, value)` pair with a key within the bounds, in key order.
    pub fn range(&self, start: Bound<&[u8]>, end: Bound<&[u8]>) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
        self.iter(start, end).collect()
    }

    /// Streams the `(key, value)` pairs with a key within the bounds, in key
    /// order, one leaf's worth at a time.
    pub fn iter(&self, start: Bound<&[u8]>, end: Bound<&[u8]>) -> Iter<'_, S> {
        Iter::new(&self.shared, &self.root, None, start, end, false)
    }

    /// Streams the same pairs as [`BeTree::iter`], last key first, one
    /// leaf's worth at a time. Reading the last few keys of a range costs
    /// about one path from the root.
    pub fn iter_rev(&self, start: Bound<&[u8]>, end: Bound<&[u8]>) -> Iter<'_, S> {
        Iter::new(&self.shared, &self.root, None, start, end, true)
    }

    /// The first non-empty part of a range: the entries from `start` up to
    /// the upper bound of the leaf that holds `start`, or a later leaf if
    /// that part is empty. `rest` says where to continue.
    ///
    /// The chunk copies an entry out only when it is taken. It may outlive
    /// this borrow of the tree: if it holds values outside their nodes, it
    /// pins their pages, as a snapshot would.
    pub fn range_chunk(&self, start: Bound<&[u8]>, end: Bound<&[u8]>) -> Result<Chunk<S>> {
        self.shared.range_chunk(&self.root, start, end, None)
    }

    /// The last non-empty part of a range, in descending order: the entries
    /// from the lower bound of the leaf that holds the end of the range up
    /// to `end`, or an earlier leaf if that part is empty. The rest of the
    /// range ends just before `rest` (exclusive).
    pub fn range_chunk_rev(&self, start: Bound<&[u8]>, end: Bound<&[u8]>) -> Result<Chunk<S>> {
        self.shared.range_chunk_rev(&self.root, start, end, None)
    }

    // ---- writes ----

    /// Stores `value` under `key`, replacing any previous value.
    pub fn put(&mut self, key: &[u8], value: &[u8]) -> Result<()> {
        if key.len() > self.max_key_len() {
            return Err(Error::InvalidArgument("key too long"));
        }
        if value.len() > MAX_VALUE_LEN {
            return Err(Error::InvalidArgument("value too large"));
        }
        let stored = if key.len() + value.len() <= self.max_inline_len() {
            Stored::Inline(value.to_vec())
        } else {
            Stored::Big(Blob::from_vec(value.to_vec()))
        };
        self.write(vec![(key.to_vec(), Msg::Put(stored))])
    }

    /// Removes `key` if it is present.
    pub fn delete(&mut self, key: &[u8]) -> Result<()> {
        if key.len() > self.max_key_len() {
            return Ok(()); // such a key cannot be stored
        }
        self.write(vec![(key.to_vec(), Msg::Delete)])
    }

    /// Applies many puts (`Some`) and deletes (`None`) in one pass down the
    /// tree, which is much cheaper than a call for each: every node on the
    /// way is rebuilt once per batch, not once per change. A later change to
    /// a key wins over an earlier one. Nothing changes if any is invalid.
    ///
    /// Values may be bytes or [`Data`]. A blob is not read here: it is read,
    /// a page at a time, by the commit that writes it to overflow pages.
    pub fn write_batch<V: Into<Data>>(&mut self, changes: Vec<(Key, Option<V>)>) -> Result<()> {
        let mut msgs = Vec::with_capacity(changes.len());
        for (key, value) in changes {
            let value = value.map(Into::into);
            let msg = match value {
                // Such a key cannot be stored, so there is nothing to delete.
                None if key.len() > self.max_key_len() => continue,
                None => Msg::Delete,
                Some(_) if key.len() > self.max_key_len() => {
                    return Err(Error::InvalidArgument("key too long"));
                }
                Some(v) if v.len() > MAX_VALUE_LEN as u64 => {
                    return Err(Error::InvalidArgument("value too large"));
                }
                Some(v) if key.len() as u64 + v.len() <= self.max_inline_len() as u64 => {
                    Msg::Put(Stored::Inline(v.into_vec()?))
                }
                Some(Data::Inline(v)) => Msg::Put(Stored::Big(Blob::from_vec(v))),
                Some(Data::Blob(b)) => Msg::Put(Stored::Big(b)),
            };
            msgs.push((key, msg));
        }
        // Sorted, one message per key, the latest: reversed, a stable sort
        // puts each key's latest change first, and dedup keeps the first.
        msgs.reverse();
        msgs.sort_by(|a, b| a.0.cmp(&b.0));
        msgs.dedup_by(|later_in_list, kept| later_in_list.0 == kept.0);
        if msgs.is_empty() {
            return Ok(());
        }
        self.write(msgs)
    }

    fn write(&mut self, msgs: Vec<(Key, Msg)>) -> Result<()> {
        let result = self.try_write(msgs);
        if result.is_err() {
            self.rollback();
        }
        result
    }

    fn try_write(&mut self, msgs: Vec<(Key, Msg)>) -> Result<()> {
        let pieces = match self.root.take() {
            None => self.store_leaves(merge_into_entries(Vec::new(), msgs, &mut Vec::new())),
            Some(root) => self.apply(root, msgs)?,
        };
        self.root = self.build_root(pieces)?;
        Ok(())
    }

    /// Takes a node out of the tree to change it. A committed node's page is
    /// freed; a node in memory is moved out, or copied if a snapshot shares
    /// it.
    fn take(&mut self, child: Child) -> Result<Node> {
        match child {
            Child::Mem(node) => Ok(Arc::unwrap_or_clone(node)),
            Child::Page(id) => {
                // Take the node out of the cache rather than share it: then
                // it is usually moved, not copied. Snapshots that still read
                // the page reread it; it stays intact in limbo until no
                // snapshot can reach it.
                let cached = lock(&self.shared.cache).remove(id);
                // A writer needs the node decoded, to change it.
                let node = match cached {
                    Some(page) => page.to_node(),
                    None => Node::decode(id, &self.shared.io.read_page(id)?)?,
                };
                self.free_page(id)?;
                Ok(node)
            }
        }
    }

    /// Puts a changed node back, in memory until the next commit.
    fn store(&mut self, node: Node) -> Child {
        debug_assert!(node.size() <= self.payload(), "node overflows its page");
        Child::Mem(Arc::new(node))
    }

    /// True if `child` is a node in memory below the merge threshold.
    fn underfull_piece(&self, child: &Child) -> bool {
        matches!(child, Child::Mem(node) if self.is_underfull(node))
    }

    /// Applies sorted messages to the subtree at `child`. Returns the nodes
    /// that replace it: none if it became empty, several if it split.
    fn apply(&mut self, child: Child, msgs: Vec<(Key, Msg)>) -> Result<Vec<Piece>> {
        let mut dead = Vec::new();
        let pieces = match self.take(child)? {
            Node::Leaf { entries } => {
                self.store_leaves(merge_into_entries(entries, msgs, &mut dead))
            }
            Node::Internal {
                pivots,
                children,
                buffer,
            } => {
                let buffer = merge_into_buffer(buffer, msgs, &mut dead);
                self.fix_internal(pivots, children, buffer)?
            }
        };
        self.free_values(dead)?;
        Ok(pieces)
    }

    /// Stores entries as as many leaves as they need (none if empty).
    fn store_leaves(&mut self, entries: Vec<(Key, Stored)>) -> Vec<Piece> {
        let capacity = self.payload() - NODE_HEADER;
        let total: usize = entries.iter().map(|(k, v)| leaf_entry_size(k, v)).sum();
        // Aim for evenly filled leaves rather than full ones followed by a
        // nearly empty one. Every entry fits in a leaf on its own.
        let target = total.div_ceil(total.div_ceil(capacity).max(1));
        let mut pieces = Vec::new();
        let mut current: Vec<(Key, Stored)> = Vec::new();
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
        // Every piece but the last stops just under the target, so the last
        // gets the remainder, which can be tiny. Then share the last two
        // pieces' entries: one leaf if they fit, else two halves.
        let bytes =
            |es: &[(Key, Stored)]| es.iter().map(|(k, v)| leaf_entry_size(k, v)).sum::<usize>();
        if pieces.len() >= 2 && NODE_HEADER + bytes(pieces.last().unwrap()) < self.payload() / 4 {
            let mut tail = pieces.pop().unwrap();
            let mut both = pieces.pop().unwrap();
            both.append(&mut tail);
            let total = bytes(&both);
            if total <= capacity {
                pieces.push(both);
            } else {
                // Cut where the first half reaches half the bytes. Each half
                // is then under half the total plus one entry, which fits.
                let mut used = 0;
                let cut = both
                    .iter()
                    .position(|(k, v)| {
                        used += leaf_entry_size(k, v);
                        used * 2 >= total
                    })
                    .map_or(both.len() - 1, |i| (i + 1).min(both.len() - 1));
                let second = both.split_off(cut.max(1));
                pieces.push(both);
                pieces.push(second);
            }
        }
        pieces
            .into_iter()
            .map(|entries| Piece {
                sep: entries[0].0.clone(),
                child: self.store(Node::Leaf { entries }),
            })
            .collect()
    }

    /// Brings an internal node back within its page: flushes its buffer
    /// while it is too big, and splits it while its pivots take more than
    /// half a page. Returns the stored pieces.
    fn fix_internal(
        &mut self,
        mut pivots: Vec<Key>,
        mut children: Vec<Child>,
        mut buffer: Vec<(Key, Msg)>,
    ) -> Result<Vec<Piece>> {
        loop {
            if children.is_empty() {
                // Every child became empty. Messages are only flushed out of
                // a node together with all others bound for the same child,
                // so none can be left, but stay correct if one is.
                // An empty entry list has nothing to supersede.
                let entries = merge_into_entries(Vec::new(), buffer, &mut Vec::new());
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
                    child: self.store(node),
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
            let pieces = self.apply(placeholder(&mut children[i]), msgs)?;
            let shrank = pieces.len() == 1 && self.underfull_piece(&pieces[0].child);
            if pieces.is_empty() {
                children.remove(i);
                if !pivots.is_empty() {
                    pivots.remove(i.saturating_sub(1));
                }
            } else {
                splice_pieces(&mut pivots, &mut children, i..=i, pieces);
            }
            let mut at = i;
            let mut underfull = shrank;
            while underfull && children.len() > 1 {
                // Merge with the next sibling, or the previous one for the
                // last. Two underfull siblings can make another underfull
                // node, so repeat.
                let left = at.min(children.len() - 2);
                underfull = self.merge_children(&mut pivots, &mut children, left)?;
                at = left;
            }
        }
    }

    /// Below the merge threshold. Says nothing about the root, which has no
    /// siblings.
    fn is_underfull(&self, node: &Node) -> bool {
        match node {
            Node::Leaf { .. } => node.size() < self.payload() / 4,
            Node::Internal { .. } => node.pivot_bytes() < self.payload() / 8,
        }
    }

    /// Merges `children[left]` and `children[left + 1]` and re-splits the
    /// result if it is too big. Returns true if the result is a single
    /// underfull node, now at `children[left]`. Siblings are at the same depth, so they are
    /// both leaves or both internal. The parent's buffered messages stay
    /// valid: the merged node covers both key ranges.
    fn merge_children(
        &mut self,
        pivots: &mut Vec<Key>,
        children: &mut Vec<Child>,
        left: usize,
    ) -> Result<bool> {
        let sep = pivots.remove(left);
        let a = self.take(placeholder(&mut children[left]))?;
        let b = self.take(placeholder(&mut children[left + 1]))?;
        let pieces = match (a, b) {
            (Node::Leaf { entries: mut ea }, Node::Leaf { entries: eb }) => {
                ea.extend(eb);
                self.store_leaves(ea)
            }
            (
                Node::Internal {
                    pivots: mut pa,
                    children: mut ca,
                    buffer: mut ba,
                },
                Node::Internal {
                    pivots: pb,
                    children: cb,
                    buffer: bb,
                },
            ) => {
                // `sep` separates the last child of `a` from the first of `b`.
                pa.push(sep);
                pa.extend(pb);
                ca.extend(cb);
                ba.extend(bb);
                self.fix_internal(pa, ca, ba)?
            }
            _ => return Err(Error::Corrupt("sibling nodes at different depths".into())),
        };
        debug_assert!(!pieces.is_empty(), "siblings are never empty");
        let underfull = pieces.len() == 1 && self.underfull_piece(&pieces[0].child);
        splice_pieces(pivots, children, left..=left + 1, pieces);
        Ok(underfull)
    }

    /// Splits an internal node in two by pivot bytes, then fixes each half.
    fn split_internal(
        &mut self,
        mut pivots: Vec<Key>,
        mut children: Vec<Child>,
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
    /// only pass through to one child (pushing down any messages they hold).
    fn build_root(&mut self, mut pieces: Vec<Piece>) -> Result<Option<Child>> {
        while pieces.len() > 1 {
            let (pivots, children) = unzip_pieces(pieces);
            pieces = self.fix_internal(pivots, children, Vec::new())?;
        }
        let Some(piece) = pieces.pop() else {
            return Ok(None);
        };
        let mut root = piece.child;
        while let Child::Mem(node) = &root
            && let Node::Internal { children, .. } = &**node
            && children.len() == 1
        {
            let Node::Internal {
                mut children,
                buffer,
                ..
            } = self.take(root)?
            else {
                unreachable!("checked above");
            };
            let child = children.pop().expect("one child");
            if buffer.is_empty() {
                root = child;
            } else {
                // Push the messages into the only child and build again, so
                // the tree loses this level and the child gets siblings or
                // becomes the root.
                let pieces = self.apply(child, buffer)?;
                return self.build_root(pieces);
            }
        }
        Ok(Some(root))
    }

    // ---- transactions ----

    /// Durably commits every change since the last commit.
    pub fn commit(&mut self) -> Result<()> {
        self.commit_checkpoint(self.pager.header().checkpoint_txn)
    }

    /// Like [`BeTree::commit`], and records in the header that the tree now
    /// includes every log transaction up to `txn`.
    pub fn commit_checkpoint(&mut self, txn: u64) -> Result<()> {
        // Pages no open snapshot can still read may be reused from now on.
        let reclaimed = self.pager.reclaim(self.shared.oldest_reader());
        {
            let mut cache = lock(&self.shared.cache);
            for id in reclaimed {
                cache.remove(id);
            }
        }
        let mut written = Vec::new();
        // On an error the root may be partly written, but every node keeps
        // its contents either way.
        let mut root = self.root.take();
        let result = match &mut root {
            Some(child) => self.write_child(child, &mut written),
            None => Ok(()),
        };
        self.root = root;
        // The nodes are written last, in runs of consecutive pages, even
        // after an error: the tree refers to them as pages now.
        written.sort_unstable_by_key(|(id, _)| *id);
        let flushed = self
            .pager
            .write_pages(written.iter().map(|(id, node)| (*id, &node.page[..])));
        result?;
        flushed?;
        let root_id = match &self.root {
            Some(Child::Page(id)) => *id,
            Some(Child::Mem(_)) => unreachable!("write_child returns pages"),
            None => 0,
        };
        self.pager.commit_checkpoint(root_id, txn)?;
        // The new nodes are committed now, and are the most recently used.
        let mut cache = lock(&self.shared.cache);
        for (id, node) in written {
            cache.insert(id, node);
        }
        Ok(())
    }

    /// Encodes a node held in memory, its children first, for a new page,
    /// and turns `child` into a reference to it. The page goes to `written`,
    /// for the caller to write. Committed nodes are left as they are.
    ///
    /// Only a node whose contents change is copied, and only if a snapshot
    /// shares it: an internal node (its children become page ids) or one that
    /// holds large values not yet written. Most nodes are leaves of small
    /// values, which are written and kept as they are.
    fn write_child(
        &mut self,
        child: &mut Child,
        written: &mut Vec<(PageId, Arc<PageNode>)>,
    ) -> Result<()> {
        let Child::Mem(node) = child else {
            return Ok(());
        };
        if changes_when_written(node) {
            match Arc::make_mut(node) {
                Node::Leaf { entries } => {
                    for (_, v) in entries {
                        self.write_value(v)?;
                    }
                }
                Node::Internal {
                    children, buffer, ..
                } => {
                    for c in children {
                        self.write_child(c, written)?;
                    }
                    for (_, m) in buffer {
                        if let Msg::Put(v) = m {
                            self.write_value(v)?;
                        }
                    }
                }
            }
        }
        let id = self.pager.allocate();
        let page = node.encode();
        *child = Child::Page(id);
        // Cached as readers read it: in place.
        written.push((id, Arc::new(PageNode::parse(id, page)?)));
        Ok(())
    }

    /// Writes a large value held in memory to overflow pages.
    fn write_value(&mut self, v: &mut Stored) -> Result<()> {
        if let Stored::Big(value) = v {
            *v = self.write_chain(value)?;
        }
        Ok(())
    }

    /// Drops every change since the last commit.
    pub fn rollback(&mut self) {
        self.pager.rollback();
        self.root = committed_root(&self.pager);
    }

    // ---- integrity ----

    /// Walks the whole tree and verifies its invariants: keys sorted and
    /// within their pivots' bounds, nodes within their pages, all leaves at
    /// the same depth, no page reachable twice or listed as free, and every
    /// live unit referenced by exactly one value.
    pub fn check(&self) -> Result<TreeStats> {
        let mut stats = TreeStats::default();
        let mut seen = Reached::default();
        if let Some(root) = &self.root {
            let mut leaf_depth = None;
            self.check_node(root, None, None, 1, &mut seen, &mut leaf_depth, &mut stats)?;
            stats.depth = leaf_depth.unwrap_or(0);
        }
        let live: BTreeMap<PageId, u128> = self.pager.unit_pages().collect();
        if live != seen.units {
            let page = live
                .keys()
                .chain(seen.units.keys())
                .find(|id| live.get(id) != seen.units.get(id))
                .expect("the maps differ");
            return Err(Error::Corrupt(format!(
                "unit page {page}: live units {:#b}, referenced {:#b}",
                live.get(page).unwrap_or(&0),
                seen.units.get(page).unwrap_or(&0)
            )));
        }
        if let Some(id) = seen.units.keys().find(|id| seen.pages.contains(id)) {
            return Err(Error::Corrupt(format!(
                "unit page {id} is also a node or overflow page"
            )));
        }
        stats.unit_pages = seen.units.len();
        stats.pages = seen.pages.len() + seen.units.len();
        self.check_cache(&seen.pages)?;
        Ok(stats)
    }

    /// Every cached node must be reachable (or in limbo, where snapshots
    /// may still read it), and equal to its page.
    fn check_cache(&self, reachable: &HashSet<PageId>) -> Result<()> {
        let cached: Vec<(PageId, Arc<PageNode>)> = lock(&self.shared.cache)
            .iter()
            .map(|(id, node)| (id, node.clone()))
            .collect();
        for (id, node) in cached {
            let bad = |what: &str| Err(Error::Corrupt(format!("cached page {id}: {what}")));
            if !reachable.contains(&id) && !self.pager.in_limbo(id) {
                return bad("neither reachable from the root nor in limbo");
            }
            if Node::decode(id, &self.pager.read_page(id)?)? != node.to_node() {
                return bad("differs from the page on disk");
            }
        }
        Ok(())
    }

    /// A value is inline exactly when its entry fits the inline limit, and
    /// an overflow chain has the right length and pages of its own.
    fn check_value(
        &self,
        node: &str,
        k: &[u8],
        v: &Stored,
        seen: &mut Reached,
        stats: &mut TreeStats,
    ) -> Result<()> {
        let bad = |what: String| Err(Error::Corrupt(format!("{node}, key {k:?}: {what}")));
        match v {
            Stored::Inline(v) => {
                if k.len() + v.len() > self.max_inline_len() {
                    return bad("inline value over the inline limit".into());
                }
            }
            Stored::Big(v) => {
                if (k.len() as u64 + v.len()) <= self.max_inline_len() as u64
                    || v.len() > MAX_VALUE_LEN as u64
                {
                    return bad(format!("large value of {} bytes", v.len()));
                }
                stats.overflow_values += 1;
            }
            Stored::Overflow(r) => {
                let len = r.len as usize;
                if k.len() + len <= self.max_inline_len() || len > MAX_VALUE_LEN {
                    return bad(format!("overflow value of {len} bytes"));
                }
                // Reading it checks its parts and the tail's checksum.
                let pages = self.shared.read_chain(r, true)?.1;
                for run in r.tail.iter().flat_map(Tail::runs) {
                    let used = seen.units.entry(run.page).or_default();
                    if *used & run_mask(run) != 0 {
                        return bad(format!("units of page {} referenced twice", run.page));
                    }
                    *used |= run_mask(run);
                }
                for id in pages {
                    if !seen.pages.insert(id) {
                        return bad(format!("overflow page {id} reachable twice"));
                    }
                    if self.pager.is_free(id) {
                        return bad(format!("overflow page {id} is on the free list"));
                    }
                    stats.overflow_pages += 1;
                }
                stats.overflow_values += 1;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn check_node(
        &self,
        child: &Child,
        lo: Option<&[u8]>,
        hi: Option<&[u8]>,
        depth: usize,
        seen: &mut Reached,
        leaf_depth: &mut Option<usize>,
        stats: &mut TreeStats,
    ) -> Result<()> {
        let id = match child {
            Child::Page(id) => format!("page {id}"),
            Child::Mem(_) => format!("node in memory at depth {depth}"),
        };
        let bad = |what: String| Err(Error::Corrupt(format!("{id}: {what}")));
        match child {
            Child::Page(page) => {
                if !seen.pages.insert(*page) {
                    return bad("reachable twice".into());
                }
                if self.pager.is_free(*page) {
                    return bad("reachable but on the free list".into());
                }
            }
            Child::Mem(_) => stats.memory_nodes += 1,
        }
        let node = self.shared.load(child)?;
        let node = node.decoded();
        if node.size() > self.payload() {
            return bad("node overflows its page".into());
        }
        if depth > 1 && self.is_underfull(&node) {
            stats.underfull_nodes += 1;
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
                for (k, v) in entries {
                    self.check_value(&id, k, v, seen, stats)?;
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
                for (k, m) in buffer {
                    if let Msg::Put(v) = m {
                        self.check_value(&id, k, v, seen, stats)?;
                    }
                }
                stats.buffered_messages += buffer.len();
                for (i, child) in children.iter().enumerate() {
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

/// The root of the last commit.
fn committed_root<S: Storage>(pager: &Pager<S>) -> Option<Child> {
    match pager.header().root {
        0 => None,
        id => Some(Child::Page(id)),
    }
}

/// Moves a child out of its slot, leaving a placeholder that the caller
/// replaces. Moving rather than cloning lets `take` reuse a node in memory
/// that nothing else shares.
fn placeholder(slot: &mut Child) -> Child {
    std::mem::replace(slot, Child::Page(0))
}

/// Replaces `children[range]` with the pieces, and the pivots between them.
fn splice_pieces(
    pivots: &mut Vec<Key>,
    children: &mut Vec<Child>,
    range: std::ops::RangeInclusive<usize>,
    pieces: Vec<Piece>,
) {
    let at = *range.start();
    let (seps, kids) = unzip_pieces(pieces);
    children.splice(range, kids);
    pivots.splice(at..at, seps);
}

/// The pivots between pieces (every piece's `sep` but the first) and their
/// children.
fn unzip_pieces(pieces: Vec<Piece>) -> (Vec<Key>, Vec<Child>) {
    let mut seps = Vec::with_capacity(pieces.len());
    let mut children = Vec::with_capacity(pieces.len());
    for (i, piece) in pieces.into_iter().enumerate() {
        if i > 0 {
            seps.push(piece.sep);
        }
        children.push(piece.child);
    }
    (seps, children)
}

/// True if writing `node` changes it: it references nodes or large values
/// that are still in memory.
fn changes_when_written(node: &Node) -> bool {
    match node {
        Node::Leaf { entries } => entries.iter().any(|(_, v)| matches!(v, Stored::Big(_))),
        Node::Internal {
            children, buffer, ..
        } => {
            children.iter().any(|c| matches!(c, Child::Mem(_)))
                || buffer
                    .iter()
                    .any(|(_, m)| matches!(m, Msg::Put(Stored::Big(_))))
        }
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
                entries: vec![
                    (b"a".to_vec(), Stored::Inline(b"1".to_vec())),
                    (b"b".to_vec(), Stored::Inline(vec![])),
                    (
                        b"c".to_vec(),
                        Stored::Overflow(OutRef {
                            len: 5000,
                            first: 7,
                            tail: Some(Tail {
                                first: UnitRun {
                                    page: 12,
                                    unit: 3,
                                    units: 1,
                                },
                                second: Some(UnitRun {
                                    page: 14,
                                    unit: 0,
                                    units: 2,
                                }),
                                crc: 0xdead_beef,
                            }),
                        }),
                    ),
                ],
            },
            Node::Internal {
                pivots: vec![b"m".to_vec()],
                children: vec![Child::Page(3), Child::Page(9)],
                buffer: vec![
                    (b"a".to_vec(), Msg::Delete),
                    (
                        b"o".to_vec(),
                        Msg::Put(Stored::Overflow(OutRef {
                            len: 1,
                            first: 0,
                            tail: Some(Tail {
                                first: UnitRun {
                                    page: 2,
                                    unit: 0,
                                    units: 1,
                                },
                                second: None,
                                crc: 1,
                            }),
                        })),
                    ),
                    (b"z".to_vec(), Msg::Put(Stored::Inline(b"v".to_vec()))),
                ],
            },
        ];
        for n in nodes {
            assert_eq!(Node::decode(1, &n.encode()).unwrap(), n);
            // Trailing zero padding, as stored in a page, is ignored.
            let mut padded = n.encode();
            padded.resize(padded.len() + 64, 0);
            assert_eq!(Node::decode(1, &padded).unwrap(), n);
        }
        assert!(Node::decode(1, &[9, 0, 0, 0, 0]).is_err());
        assert!(Node::decode(1, &[LEAF, 1, 0, 0, 0, 5, 0]).is_err());
        assert!(Node::decode(1, &[INTERNAL, 0, 0, 0, 0]).is_err());
        // References of length 0, or with neither pages nor a tail, are
        // invalid.
        let leaf = |len: u32, first: u64, tail: u64| {
            let mut page = vec![LEAF, 1, 0, 0, 0, 1, 0, 0xFF, 0xFF, b'k'];
            page.extend(len.to_le_bytes());
            page.extend(first.to_le_bytes());
            page.extend(tail.to_le_bytes());
            page.extend([0, 1]);
            page.extend([0u8; 10]);
            page.extend(0u32.to_le_bytes());
            page
        };
        assert!(Node::decode(1, &leaf(10, 3, 0)).is_ok());
        assert!(Node::decode(1, &leaf(10, 0, 4)).is_ok());
        assert!(Node::decode(1, &leaf(0, 3, 0)).is_err());
        assert!(Node::decode(1, &leaf(10, 0, 0)).is_err());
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
            1 + stats.pages + p.free_page_count() + p.meta_page_count()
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
    fn batches_apply_the_latest_change_to_each_key() {
        let mut t = tree();
        t.put(&key(1), b"old").unwrap();
        t.put(&key(2), b"kept").unwrap();
        let big = vec![7; t.max_inline_len()];
        t.write_batch(vec![
            (key(3), Some(b"a".to_vec())),
            (key(1), None),
            (key(3), Some(b"b".to_vec())),
            (key(4), Some(big.clone())),
            (key(1), Some(b"new".to_vec())),
            (key(5), Some(b"gone".to_vec())),
            (key(5), None),
        ])
        .unwrap();
        assert_eq!(t.get(&key(1)).unwrap(), Some(b"new".to_vec()));
        assert_eq!(t.get(&key(2)).unwrap(), Some(b"kept".to_vec()));
        assert_eq!(t.get(&key(3)).unwrap(), Some(b"b".to_vec()));
        assert_eq!(t.get(&key(4)).unwrap(), Some(big));
        assert_eq!(t.get(&key(5)).unwrap(), None);
        t.write_batch(Vec::<(Vec<u8>, Option<Vec<u8>>)>::new())
            .unwrap();
        t.commit().unwrap();
        t.check().unwrap();
        assert_no_leaks(&t);
    }

    #[test]
    fn an_invalid_batch_changes_nothing() {
        let mut t = tree();
        t.put(&key(1), b"uncommitted").unwrap();
        let long_key = vec![b'k'; t.max_key_len() + 1];
        let err = t.write_batch(vec![
            (key(2), Some(b"v".to_vec())),
            (long_key.clone(), Some(b"v".to_vec())),
        ]);
        assert!(matches!(err, Err(Error::InvalidArgument(_))));
        let err = t.write_batch(vec![
            (key(2), Some(b"v".to_vec())),
            (key(3), Some(vec![0; MAX_VALUE_LEN + 1])),
        ]);
        assert!(matches!(err, Err(Error::InvalidArgument(_))));
        // Earlier changes survive: a rejected batch is not a failed write.
        assert_eq!(t.get(&key(1)).unwrap(), Some(b"uncommitted".to_vec()));
        assert_eq!(t.get(&key(2)).unwrap(), None);
        // A key too long to store cannot be present, so deleting it is a
        // no-op, as with `delete`.
        t.write_batch(vec![(long_key, None), (key(2), Some(b"v".to_vec()))])
            .unwrap();
        assert_eq!(t.get(&key(2)).unwrap(), Some(b"v".to_vec()));
    }

    #[test]
    fn rejects_oversized_entries() {
        let mut t = tree();
        let long_key = vec![b'k'; t.max_key_len() + 1];
        assert!(t.put(&long_key, b"").is_err());
        assert!(t.put(b"k", &vec![0; MAX_VALUE_LEN + 1]).is_err());
        t.put(&vec![b'k'; t.max_key_len()], b"").unwrap();
        t.check().unwrap();
    }

    #[test]
    fn handles_maximum_size_entries() {
        let mut t = tree();
        let v = vec![7u8; t.max_inline_len() - 10];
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

    /// Every page is the header, live, free, or part of the free list.
    fn assert_no_leaks(t: &BeTree<MemStorage>) -> TreeStats {
        let stats = t.check().unwrap();
        let p = t.pager();
        assert_eq!(
            p.page_count() as usize,
            1 + stats.pages + p.free_page_count() + p.meta_page_count(),
            "pages leaked: {stats:?}"
        );
        stats
    }

    fn big(seed: u8, len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| (i as u8).wrapping_mul(31) ^ seed)
            .collect()
    }

    #[test]
    fn values_over_the_inline_limit_go_to_overflow_pages() {
        let mut t = tree();
        let inline = t.max_inline_len();
        t.put(b"k1", &big(1, inline - 2)).unwrap(); // exactly at the limit
        t.put(b"k2", &big(2, inline - 1)).unwrap(); // one byte over
        let cap = t.overflow_capacity();
        for (i, len) in [cap, cap + 1, 3 * cap, 100_000].into_iter().enumerate() {
            t.put(format!("v{i}").as_bytes(), &big(i as u8, len))
                .unwrap();
        }
        let stats = assert_no_leaks(&t);
        assert_eq!(stats.overflow_values, 5);
        assert_eq!(stats.overflow_pages, 0, "held in memory until the commit");
        let check = |t: &BeTree<MemStorage>| {
            assert_eq!(t.get(b"k1").unwrap(), Some(big(1, inline - 2)));
            assert_eq!(t.get(b"k2").unwrap(), Some(big(2, inline - 1)));
            assert_eq!(t.get(b"v3").unwrap(), Some(big(3, 100_000)));
            let all = t.range(Bound::Unbounded, Bound::Unbounded).unwrap();
            assert_eq!(all.len(), 6);
            assert_eq!(all[2], (b"v0".to_vec(), big(0, cap)));
        };
        check(&t);
        t.commit().unwrap();
        check(&t);
        let stats = assert_no_leaks(&t);
        assert_eq!(stats.overflow_values, 5);
        // Whole pages for whole multiples of a page's capacity; the rest,
        // and values under a page, in units.
        assert_eq!(
            stats.overflow_pages,
            1 + 1 + 3 + 100_000 / cap,
            "chains use the fewest pages"
        );
        // Tails: k2 (one unit), v1 (1 byte: one unit), v3 (two units).
        assert!(stats.unit_pages <= 3, "{stats:?}");
        assert_eq!(
            t.pager()
                .unit_pages()
                .map(|(_, m)| m.count_ones())
                .sum::<u32>(),
            4
        );
        let t = BeTree::open(MemStorage::from_vec(t.pager().storage().to_vec())).unwrap();
        check(&t);
        assert_no_leaks(&t);
    }

    #[test]
    fn superseded_large_values_free_their_pages() {
        let mut t = tree();
        // Overwrite and delete across commits, with enough small entries
        // that messages are buffered and flushed, not applied at once.
        for round in 0..20u8 {
            for i in 0..40u32 {
                t.put(&key(i), &big(round, 3000 + i as usize)).unwrap();
            }
            for i in 0..200u32 {
                t.put(&key(1000 + i), &[round; 30]).unwrap();
            }
            if round % 3 == 0 {
                for i in (0..40u32).step_by(3) {
                    t.delete(&key(i)).unwrap();
                }
            }
            t.commit().unwrap();
            assert_no_leaks(&t);
        }
        let stats = assert_no_leaks(&t);
        assert!(
            stats.overflow_values >= 40,
            "hidden messages may keep theirs"
        );
        // Steady churn reaches a fixed size instead of growing every round.
        let size = t.pager().page_count();
        for round in 20..30u8 {
            for i in 0..40u32 {
                t.put(&key(i), &big(round, 3000 + i as usize)).unwrap();
            }
            t.commit().unwrap();
        }
        assert!(
            t.pager().page_count() <= size + size / 4,
            "file keeps growing"
        );

        for i in 0..40u32 {
            t.delete(&key(i)).unwrap();
            assert_eq!(t.get(&key(i)).unwrap(), None);
        }
        for i in 0..200u32 {
            t.delete(&key(1000 + i)).unwrap();
        }
        t.commit().unwrap();
        // Deletes may still wait in buffers above the values they hide,
        // which keep their pages until the deletes reach them; nothing leaks.
        assert_no_leaks(&t);
    }

    #[test]
    fn values_overwritten_before_the_commit_never_reach_the_file() {
        let mut t = tree();
        for round in 1..10 {
            t.put(b"k", &big(round, 50_000)).unwrap();
        }
        assert_eq!(
            t.pager().page_count(),
            1,
            "nothing is allocated before the commit"
        );
        assert_eq!(t.get(b"k").unwrap(), Some(big(9, 50_000)));
        t.commit().unwrap();
        let stats = assert_no_leaks(&t);
        assert_eq!(stats.overflow_values, 1, "only the last value is written");
        assert_eq!(t.get(b"k").unwrap(), Some(big(9, 50_000)));
    }

    #[test]
    fn rollback_forgets_overflow_pages() {
        let mut t = tree();
        t.put(b"a", &big(1, 20_000)).unwrap();
        t.commit().unwrap();
        t.put(b"a", &big(2, 20_000)).unwrap();
        t.put(b"b", &big(3, 20_000)).unwrap();
        t.rollback();
        assert_eq!(t.get(b"a").unwrap(), Some(big(1, 20_000)));
        assert_eq!(t.get(b"b").unwrap(), None);
        assert_no_leaks(&t);
        t.put(b"c", &big(4, 20_000)).unwrap();
        t.commit().unwrap();
        assert_no_leaks(&t);
    }

    #[test]
    fn a_damaged_overflow_chain_is_reported() {
        let mut t = tree();
        t.put(b"k", &big(1, 10_000)).unwrap();
        t.commit().unwrap();
        // Opening checks the newest commit's pages and falls back if one
        // is damaged. Damage an older commit's, as bit rot would.
        t.commit().unwrap();
        let root = t.root.clone().unwrap();
        let Some(Node::Leaf { entries }) =
            t.shared.load(&root).ok().map(|n| n.decoded().into_owned())
        else {
            panic!("root is a leaf");
        };
        let Stored::Overflow(OutRef { first, .. }) = entries[0].1 else {
            panic!("stored in overflow pages");
        };
        // Cut the chain short: the first page claims to be the last.
        let mut page = t.pager().read_page(first).unwrap();
        page[..8].fill(0);
        t.pager().write_page(first, &page).unwrap();
        assert!(matches!(t.get(b"k"), Err(Error::Corrupt(_))));
        assert!(t.check().is_err());
        // A flipped byte fails the page checksum.
        let mut image = t.pager().storage().to_vec();
        image[(first as usize) * MIN_PAGE_SIZE as usize + 100] ^= 1;
        let t = BeTree::open(MemStorage::from_vec(image)).unwrap();
        assert!(matches!(t.get(b"k"), Err(Error::Corrupt(_))));
    }

    #[test]
    fn a_damaged_tail_is_reported() {
        let mut t = tree();
        t.put(b"k", &big(1, 700)).unwrap(); // under a page: only a tail
        t.commit().unwrap();
        t.commit().unwrap(); // see `a_damaged_overflow_chain_is_reported`
        let (page, mask) = t.pager().unit_pages().next().unwrap();
        assert_eq!(mask, 0b11);
        let mut image = t.pager().storage().to_vec();
        image[page as usize * MIN_PAGE_SIZE as usize + 600] ^= 1;
        let t = BeTree::open(MemStorage::from_vec(image)).unwrap();
        assert!(matches!(t.get(b"k"), Err(Error::Corrupt(_))));
        assert!(t.check().is_err());
    }

    #[test]
    fn snapshots_keep_tails_whose_units_were_freed() {
        // 4 KiB pages hold 8 units: several tails share each page, and the
        // pages stay in use, so only the freed units wait for the snapshot.
        let mut t = BeTree::create(MemStorage::new(), 4096).unwrap();
        for i in 0..60u32 {
            t.put(&key(i), &big(1, 1100)).unwrap();
        }
        t.commit().unwrap();
        let snap = t.snapshot();
        let expected = snap.range(Bound::Unbounded, Bound::Unbounded).unwrap();
        for round in 2..6u8 {
            // Every other key: its neighbor in the unit page stays live.
            for i in (0..60u32).step_by(2) {
                t.put(&key(i), &big(round, 1100)).unwrap();
            }
            t.commit().unwrap();
            assert_eq!(
                snap.range(Bound::Unbounded, Bound::Unbounded).unwrap(),
                expected
            );
        }
        drop(snap);
        t.commit().unwrap();
        assert_no_leaks(&t);
    }

    #[test]
    fn chunks_copy_entries_as_they_are_taken_and_pin_values_outside_nodes() {
        let mut t = BeTree::create(MemStorage::new(), 4096).unwrap();
        for i in 0..40u32 {
            t.put(&key(i), &big(1, 1100 + i as usize * 300)).unwrap();
        }
        for i in 100..400u32 {
            t.put(&key(i), &[7; 20]).unwrap();
        }
        t.commit().unwrap();

        // Inline values need no pin, and a chunk yields what it was built
        // with, however the tree changes after.
        let (i, mut small) = (100..110u32)
            .map(|i| {
                (
                    i,
                    t.range_chunk(Bound::Included(&key(i)), Bound::Unbounded)
                        .unwrap(),
                )
            })
            .find(|(_, c)| c.len() >= 2)
            .expect("a leaf with two entries left");
        assert_eq!(t.open_snapshots(), 0, "inline values pin nothing");
        assert_eq!(small.peek_key(), Some(&key(i)[..]));
        small.skip_entry();
        assert_eq!(small.next().unwrap().unwrap(), (key(i + 1), vec![7; 20]));

        // Values outside their nodes pin the tree's pages until the chunk
        // is dropped: freeing and reusing them leaves the chunk's intact.
        let mut chunk = t.range_chunk(Bound::Unbounded, Bound::Unbounded).unwrap();
        assert_eq!(t.open_snapshots(), 1);
        let want: Vec<_> = t
            .iter(Bound::Unbounded, Bound::Unbounded)
            .take(chunk.len())
            .collect::<Result<_>>()
            .unwrap();
        assert!(want.len() >= 2 && want[1].1.len() > 1000, "big values");
        assert_eq!(chunk.next().unwrap().unwrap(), want[0]);
        // Deletes free the values' pages once they are flushed to the
        // leaves, which writes to the same keys' neighborhood force.
        for i in 0..40u32 {
            t.delete(&key(i)).unwrap();
        }
        for n in 0..4000u32 {
            let mut k = key(n % 40);
            k.extend_from_slice(format!("-{n}").as_bytes());
            t.put(&k, &[9; 40]).unwrap();
        }
        t.commit().unwrap();
        for round in 2..6u8 {
            for i in 0..40u32 {
                let k = 1000 + round as u32 * 100 + i;
                t.put(&key(k), &big(round, 1100 + i as usize * 300))
                    .unwrap();
            }
            t.commit().unwrap();
        }
        let rest: Vec<_> = chunk.by_ref().collect::<Result<_>>().unwrap();
        assert_eq!(rest, want[1..]);
        drop((chunk, small));
        assert_eq!(t.open_snapshots(), 0);
        t.commit().unwrap();
        assert_no_leaks(&t);
    }

    #[test]
    fn values_under_a_page_share_pages() {
        let mut t = BeTree::create(MemStorage::new(), 4096).unwrap();
        let mut data = 0;
        for i in 0..400u32 {
            // 1.1 KB to 3.9 KB: each used to take a whole 4 KB page.
            let len = 1100 + (i as usize * 997) % 2800;
            t.put(&key(i), &big(i as u8, len)).unwrap();
            data += len;
        }
        t.commit().unwrap();
        let stats = assert_no_leaks(&t);
        let file = t.pager().page_count() as usize * 4096;
        assert!(file * 10 < data * 13, "{file} bytes for {data}: {stats:?}");
        assert_eq!(stats.overflow_pages, 0);
        for i in 0..400u32 {
            let len = 1100 + (i as usize * 997) % 2800;
            assert_eq!(t.get(&key(i)).unwrap(), Some(big(i as u8, len)));
        }
    }

    #[test]
    fn ranges_stream_in_chunks_of_one_leaf() {
        let mut t = tree();
        for i in 0..3000u32 {
            t.put(&key(i), &[1; 20]).unwrap();
        }
        // A deleted stretch, partly still as buffered deletes.
        for i in 1000..2200u32 {
            t.delete(&key(i)).unwrap();
        }
        t.commit().unwrap();
        let stats = t.check().unwrap();
        assert!(stats.depth >= 3, "{stats:?}");

        // Chunks cover the range exactly once, in order.
        let mut start = Bound::Unbounded;
        let mut keys = Vec::new();
        let mut chunks = 0;
        loop {
            let mut chunk = t.range_chunk(as_slice(&start), Bound::Unbounded).unwrap();
            assert!(
                !chunk.is_empty() || chunk.rest.is_none(),
                "empty chunks are skipped"
            );
            assert!(
                chunk.len() * 24 < 2 * MIN_PAGE_SIZE as usize,
                "about one leaf"
            );
            let rest = chunk.rest.take();
            keys.extend(chunk.map(|e| e.unwrap().0));
            chunks += 1;
            match rest {
                Some(rest) => start = Bound::Included(rest),
                None => break,
            }
        }
        let expected: Vec<_> = (0..1000).chain(2200..3000).map(key).collect();
        assert_eq!(keys, expected);
        assert!(chunks > 20, "{chunks} chunks");

        // Streaming is lazy: the first few entries read only a path or two.
        let t = BeTree::open(MemStorage::from_vec(t.pager().storage().to_vec())).unwrap();
        let first: Vec<_> = t
            .iter(Bound::Excluded(&key(500)), Bound::Unbounded)
            .take(3)
            .collect::<Result<_>>()
            .unwrap();
        assert_eq!(first[0].0, key(501));
        assert!(
            t.cache_stats().misses <= 2 * stats.depth as u64,
            "{:?}",
            t.cache_stats()
        );

        // Bounds that end inside a chunk, or before it starts.
        let got: Vec<_> = t
            .iter(Bound::Included(&key(990)), Bound::Excluded(&key(2205)))
            .map(|e| e.unwrap().0)
            .collect();
        let want: Vec<_> = (990..1000).chain(2200..2205).map(key).collect();
        assert_eq!(got, want);
        assert_eq!(
            t.iter(Bound::Excluded(&key(7)), Bound::Excluded(&key(7)))
                .count(),
            0
        );
        assert_eq!(
            t.iter(Bound::Included(&key(9)), Bound::Included(&key(8)))
                .count(),
            0
        );
    }

    #[test]
    fn ranges_stream_backwards_in_chunks_of_one_leaf() {
        let mut t = tree();
        for i in 0..3000u32 {
            t.put(&key(i), &[1; 20]).unwrap();
        }
        // A deleted stretch, partly still as buffered deletes.
        for i in 1000..2200u32 {
            t.delete(&key(i)).unwrap();
        }
        t.commit().unwrap();
        let stats = t.check().unwrap();
        assert!(stats.depth >= 3, "{stats:?}");

        // Chunks cover the range exactly once, last key first.
        let mut end = Bound::Unbounded;
        let mut keys = Vec::new();
        let mut chunks = 0;
        loop {
            let mut chunk = t.range_chunk_rev(Bound::Unbounded, as_slice(&end)).unwrap();
            assert!(
                !chunk.is_empty() || chunk.rest.is_none(),
                "empty chunks are skipped"
            );
            assert!(
                chunk.len() * 24 < 2 * MIN_PAGE_SIZE as usize,
                "about one leaf"
            );
            let rest = chunk.rest.take();
            keys.extend(chunk.map(|e| e.unwrap().0));
            chunks += 1;
            match rest {
                Some(rest) => end = Bound::Excluded(rest),
                None => break,
            }
        }
        let expected: Vec<_> = (0..1000).chain(2200..3000).rev().map(key).collect();
        assert_eq!(keys, expected);
        assert!(chunks > 20, "{chunks} chunks");

        // Streaming is lazy: the last few entries read only a path or two.
        let t = BeTree::open(MemStorage::from_vec(t.pager().storage().to_vec())).unwrap();
        let last: Vec<_> = t
            .iter_rev(Bound::Unbounded, Bound::Excluded(&key(2500)))
            .take(3)
            .collect::<Result<_>>()
            .unwrap();
        assert_eq!(last[0].0, key(2499));
        assert!(
            t.cache_stats().misses <= 2 * stats.depth as u64,
            "{:?}",
            t.cache_stats()
        );

        // Bounds that end inside a chunk, or past the deleted stretch.
        let got: Vec<_> = t
            .iter_rev(Bound::Included(&key(990)), Bound::Excluded(&key(2205)))
            .map(|e| e.unwrap().0)
            .collect();
        let want: Vec<_> = (990..1000).chain(2200..2205).rev().map(key).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn reverse_iteration_mirrors_forward_for_every_bound() {
        let mut t = tree();
        for i in (0..1200u32).step_by(2) {
            t.put(&key(i), &[3; 20]).unwrap();
        }
        t.commit().unwrap();
        // Uncommitted puts and deletes, some still buffered.
        for i in (300..700u32).step_by(3) {
            t.delete(&key(i)).unwrap();
        }
        for i in (901..1000u32).step_by(2) {
            t.put(&key(i), &[4; 20]).unwrap();
        }
        assert!(t.check().unwrap().depth >= 2);
        let snap = t.snapshot();
        // Pivots, present keys, absent keys, and the ends of the key space.
        let mut edges: Vec<Vec<u8>> = vec![vec![], vec![0xff; 8]];
        edges.extend((0..1210u32).step_by(101).map(key));
        edges.extend([0, 1, 299, 300, 301, 700, 901, 1198, 1199].map(key));
        let bounds = |k: &Vec<u8>| {
            [
                Bound::Included(k.clone()),
                Bound::Excluded(k.clone()),
                Bound::Unbounded,
            ]
        };
        let mut checked = 0;
        for a in &edges {
            for b in &edges {
                for s in bounds(a) {
                    for e in bounds(b) {
                        let (s, e) = (as_slice(&s), as_slice(&e));
                        let mut fwd: Vec<_> = t.iter(s, e).collect::<Result<_>>().unwrap();
                        fwd.reverse();
                        let rev: Vec<_> = t.iter_rev(s, e).collect::<Result<_>>().unwrap();
                        assert_eq!(rev, fwd, "{s:?}..{e:?}");
                        let rev: Vec<_> = snap.iter_rev(s, e).collect::<Result<_>>().unwrap();
                        assert_eq!(rev, fwd, "snapshot {s:?}..{e:?}");
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 4000, "{checked}");
    }

    #[test]
    fn deletes_merge_underfull_nodes() {
        let mut t = tree();
        for i in 0..20_000u32 {
            // Every 50th value is large, so merges move overflow references.
            let v = if i % 50 == 0 {
                big(i as u8, 2000)
            } else {
                vec![7; 30]
            };
            t.put(&key(i), &v).unwrap();
        }
        t.commit().unwrap();
        let full = assert_no_leaks(&t);
        for i in 0..20_000u32 {
            if i % 20 != 0 {
                t.delete(&key(i)).unwrap();
            }
        }
        t.commit().unwrap();
        let after = assert_no_leaks(&t);
        assert_eq!(after.underfull_nodes, 0, "{after:?}");
        let nodes = |s: &TreeStats| s.pages - s.overflow_pages - s.unit_pages;
        assert!(nodes(&after) * 3 < nodes(&full), "{full:?} -> {after:?}");
        // 200 large values are kept; deleted ones whose deletes still wait
        // in buffers keep theirs until the deletes reach them.
        assert!(after.overflow_values >= 200, "{after:?}");
        let t = BeTree::open(MemStorage::from_vec(t.pager().storage().to_vec())).unwrap();
        let all = t.range(Bound::Unbounded, Bound::Unbounded).unwrap();
        assert_eq!(all.len(), 1000);
        for (i, (k, v)) in (0..20_000u32).step_by(20).zip(&all) {
            assert_eq!(*k, key(i));
            let want = if i % 50 == 0 {
                big(i as u8, 2000)
            } else {
                vec![7; 30]
            };
            assert_eq!(*v, want, "key {i}");
        }
    }

    #[test]
    fn shrinking_from_either_end_frees_the_emptied_leaves() {
        for from_the_right in [false, true] {
            let mut t = tree();
            for i in 0..5000u32 {
                t.put(&key(i), &[1; 40]).unwrap();
            }
            t.commit().unwrap();
            let full = t.check().unwrap();
            // The last child merges with its previous sibling, the others
            // with the next one.
            let order: Vec<u32> = if from_the_right {
                (10..5000).rev().collect()
            } else {
                (0..4990).collect()
            };
            for i in order {
                t.delete(&key(i)).unwrap();
                // Enough writes elsewhere to keep flushing deletes down.
                t.put(b"zz/churn", &[i as u8; 40]).unwrap();
            }
            t.commit().unwrap();
            let stats = assert_no_leaks(&t);
            assert_eq!(stats.underfull_nodes, 0, "{stats:?}");
            // Deletes still waiting in buffers take some room, but the
            // emptied leaves are gone.
            assert!(stats.pages * 5 < full.pages, "{full:?} -> {stats:?}");
            assert_eq!(
                t.range(Bound::Unbounded, Bound::Unbounded).unwrap().len(),
                11
            );
        }
    }

    #[test]
    fn snapshots_keep_their_view_through_changes_and_commits() {
        let mut t = tree();
        for i in 0..3000u32 {
            let v = if i % 100 == 0 {
                big(1, 5000)
            } else {
                vec![1; 30]
            };
            t.put(&key(i), &v).unwrap();
        }
        t.commit().unwrap();
        for i in 0..100u32 {
            t.put(&key(i), &[9; 30]).unwrap(); // uncommitted, in memory
        }
        let snap = t.snapshot();
        let expected = t.range(Bound::Unbounded, Bound::Unbounded).unwrap();
        assert_eq!(t.open_snapshots(), 1);

        // Rewrite and delete everything, committing several times, so every
        // page the snapshot uses is freed and the file churns.
        for round in 0..4u8 {
            for i in 0..3000u32 {
                if (i + round as u32).is_multiple_of(3) {
                    t.delete(&key(i)).unwrap();
                } else {
                    t.put(&key(i), &big(round, 40 + (i % 7) as usize * 1000))
                        .unwrap();
                }
            }
            t.commit().unwrap();
            assert_no_leaks(&t);
            assert!(t.pager().free_page_count() > 0);
        }
        assert_eq!(
            snap.range(Bound::Unbounded, Bound::Unbounded).unwrap(),
            expected
        );
        assert_eq!(snap.get(&key(0)).unwrap(), Some(vec![9; 30]));
        assert_eq!(snap.get(&key(200)).unwrap(), Some(big(1, 5000)));

        // Once the snapshot is gone, the next commit reclaims its pages.
        let limbo = |t: &BeTree<MemStorage>| {
            (1..t.pager().page_count())
                .filter(|&id| t.pager().in_limbo(id))
                .count()
        };
        assert!(limbo(&t) > 0);
        drop(snap);
        assert_eq!(t.open_snapshots(), 0);
        t.put(b"x", b"y").unwrap();
        t.commit().unwrap();
        assert_eq!(limbo(&t), 0);
        let stats = assert_no_leaks(&t);
        let reopened = BeTree::open(MemStorage::from_vec(t.pager().storage().to_vec())).unwrap();
        assert_eq!(reopened.check().unwrap().pages, stats.pages);
    }

    #[test]
    fn snapshots_read_from_other_threads_while_the_tree_commits() {
        let mut t = tree();
        for i in 0..2000u32 {
            t.put(&key(i), &0u32.to_le_bytes()).unwrap();
        }
        t.commit().unwrap();
        std::thread::scope(|scope| {
            let (tx, rx) = std::sync::mpsc::channel::<(TreeSnapshot<MemStorage>, u32)>();
            let reader = scope.spawn(move || {
                let mut checked = 0;
                for (snap, round) in rx {
                    // Every value in a snapshot is from the same round.
                    for entry in snap.iter(Bound::Unbounded, Bound::Unbounded) {
                        let (_, v) = entry.unwrap();
                        assert_eq!(u32::from_le_bytes(v[..4].try_into().unwrap()), round);
                    }
                    assert_eq!(
                        snap.get(&key(1999)).unwrap().unwrap()[..4],
                        round.to_le_bytes()
                    );
                    checked += 1;
                }
                checked
            });
            for round in 1..=40u32 {
                for i in 0..2000u32 {
                    let mut v = round.to_le_bytes().to_vec();
                    v.resize(if i % 97 == 0 { 3000 } else { 20 }, 0);
                    t.put(&key(i), &v).unwrap();
                }
                tx.send((t.snapshot(), round)).unwrap();
                if round % 3 == 0 {
                    t.commit().unwrap();
                }
            }
            drop(tx);
            assert_eq!(reader.join().unwrap(), 40);
        });
        t.commit().unwrap();
        assert_no_leaks(&t);
    }
}
