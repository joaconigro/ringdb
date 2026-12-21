//! Bytes handed out by reads: [`Bytes`] and [`Entry`], which borrow from
//! the node they come from (a node of the tree, or a version in the
//! overlay) where they can, instead of copying.

use std::sync::Arc;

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
    pub(crate) owner: Owner,
    pub(crate) slot: Slot,
}

/// What borrowed bytes are borrowed from.
#[derive(Clone)]
pub(crate) enum Owner {
    None,
    Shared(Arc<dyn Holder>),
}

/// Something bytes can be borrowed from: a node of the tree, or a version
/// in the overlay. It never changes once shared.
pub(crate) trait Holder: Send + Sync {
    /// The bytes `slot` names in it. `slot` is never `Owned`.
    fn bytes(&self, slot: &Slot) -> &[u8];
}

/// Where bytes are: in their owner, or in a vector of their own.
#[derive(Clone)]
pub(crate) enum Slot {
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
pub(crate) enum Part {
    Key,
    Value,
}

/// The bytes `slot` names in `owner`.
pub(crate) fn slice<'a>(owner: &'a Owner, slot: &'a Slot) -> &'a [u8] {
    match (slot, owner) {
        (Slot::Owned(v), _) => v,
        (slot, Owner::Shared(holder)) => holder.bytes(slot),
        (_, Owner::None) => unreachable!("bytes in a holder come with it"),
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
    pub(crate) owner: Owner,
    pub(crate) key: Slot,
    pub(crate) value: Slot,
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
