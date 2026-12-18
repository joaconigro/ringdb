//! A fixed-capacity page cache with CLOCK (second-chance) eviction.
//!
//! Each slot has a "referenced" bit that a hit sets. To make room, a hand
//! sweeps the slots: it clears set bits and evicts the first slot whose bit
//! is already clear. Pages read again since the hand last passed survive, so
//! hot pages such as the tree's upper levels stay cached, at O(1) amortized
//! cost and without the bookkeeping of a true LRU list.

use std::collections::HashMap;

use crate::storage::format::PageId;

/// Counters for observing the cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    /// Pages currently cached.
    pub len: usize,
    /// Most pages the cache holds.
    pub capacity: usize,
}

struct Slot<V> {
    id: PageId,
    value: V,
    referenced: bool,
}

/// Maps page ids to values, holding at most `capacity` of them.
pub struct ClockCache<V> {
    index: HashMap<PageId, usize>,
    slots: Vec<Option<Slot<V>>>,
    /// Slots emptied by `remove`, reused before the hand evicts anything.
    holes: Vec<usize>,
    hand: usize,
    capacity: usize,
    stats: CacheStats,
}

impl<V> ClockCache<V> {
    /// A cache for up to `capacity` pages. Capacity 0 disables caching.
    pub fn new(capacity: usize) -> Self {
        ClockCache {
            index: HashMap::with_capacity(capacity),
            slots: Vec::with_capacity(capacity),
            holes: Vec::new(),
            hand: 0,
            capacity,
            stats: CacheStats {
                capacity,
                ..CacheStats::default()
            },
        }
    }

    pub fn stats(&self) -> CacheStats {
        CacheStats {
            len: self.index.len(),
            ..self.stats
        }
    }

    /// Looks up `id`, marking it recently used.
    pub fn get(&mut self, id: PageId) -> Option<&V> {
        match self.index.get(&id) {
            Some(&i) => {
                self.stats.hits += 1;
                let slot = self.slots[i].as_mut().expect("indexed slots are full");
                slot.referenced = true;
                Some(&slot.value)
            }
            None => {
                self.stats.misses += 1;
                None
            }
        }
    }

    /// Caches `value` under `id`, replacing any value already there and
    /// evicting another page if the cache is full.
    pub fn insert(&mut self, id: PageId, value: V) {
        if self.capacity == 0 {
            return;
        }
        if let Some(&i) = self.index.get(&id) {
            let slot = self.slots[i].as_mut().expect("indexed slots are full");
            slot.value = value;
            slot.referenced = true;
            return;
        }
        let i = if let Some(i) = self.holes.pop() {
            i
        } else if self.slots.len() < self.capacity {
            self.slots.push(None);
            self.slots.len() - 1
        } else {
            self.evict()
        };
        // New pages start unreferenced: one hit is needed to earn a second
        // chance, so a single large scan cannot flush out the hot pages.
        self.slots[i] = Some(Slot {
            id,
            value,
            referenced: false,
        });
        self.index.insert(id, i);
    }

    /// Frees one slot and returns its index. Only called when every slot is
    /// full, so the sweep ends within two turns of the hand.
    fn evict(&mut self) -> usize {
        loop {
            let i = self.hand;
            self.hand = (self.hand + 1) % self.slots.len();
            let slot = self.slots[i].as_mut().expect("no holes when full");
            if slot.referenced {
                slot.referenced = false;
            } else {
                self.index.remove(&slot.id);
                self.slots[i] = None;
                self.stats.evictions += 1;
                return i;
            }
        }
    }

    /// Every cached `(id, value)`, in no particular order. Does not count as
    /// use.
    pub fn iter(&self) -> impl Iterator<Item = (PageId, &V)> {
        self.slots
            .iter()
            .flatten()
            .map(|slot| (slot.id, &slot.value))
    }

    /// Removes and returns the value cached under `id`.
    pub fn remove(&mut self, id: PageId) -> Option<V> {
        let i = self.index.remove(&id)?;
        self.holes.push(i);
        self.slots[i].take().map(|slot| slot.value)
    }

    /// Empties the cache and sets a new capacity.
    pub fn reset(&mut self, capacity: usize) {
        *self = ClockCache {
            stats: CacheStats {
                capacity,
                ..self.stats
            },
            ..ClockCache::new(capacity)
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn get_insert_remove() {
        let mut c = ClockCache::new(4);
        assert_eq!(c.get(1), None);
        c.insert(1, "a");
        c.insert(1, "b");
        assert_eq!(c.get(1), Some(&"b"));
        assert_eq!(c.remove(1), Some("b"));
        assert_eq!(c.get(1), None);
        assert_eq!(c.remove(1), None);
        let s = c.stats();
        assert_eq!((s.hits, s.misses, s.len), (1, 2, 0));
    }

    #[test]
    fn referenced_pages_get_a_second_chance() {
        let mut c = ClockCache::new(3);
        for id in 1..=3 {
            c.insert(id, id);
        }
        c.get(1); // hot
        c.insert(4, 4); // must evict 2, not 1
        assert!(c.get(1).is_some());
        assert!(c.get(2).is_none());
        assert_eq!(c.stats().evictions, 1);
    }

    #[test]
    fn a_scan_does_not_flush_hot_pages() {
        let mut c = ClockCache::new(8);
        for id in 0..4 {
            c.insert(id, ());
            c.get(id);
        }
        for id in 100..200 {
            c.insert(id, ()); // a long scan, each page read once
            for hot in 0..4 {
                c.get(hot); // the hot pages keep being used
            }
        }
        assert!((0..4).all(|id| c.get(id).is_some()));
    }

    #[test]
    fn zero_capacity_caches_nothing() {
        let mut c = ClockCache::new(0);
        c.insert(1, ());
        assert!(c.get(1).is_none());
        assert_eq!(c.stats().len, 0);
    }

    proptest! {
        /// Against a model: the cache never exceeds its capacity, and a hit
        /// always returns the value most recently inserted for that id.
        #[test]
        fn never_stale_never_over_capacity(
            capacity in 0usize..6,
            ops in prop::collection::vec((0u8..3, 0u64..10), 0..200),
        ) {
            let mut c = ClockCache::new(capacity);
            let mut latest: HashMap<PageId, u32> = HashMap::new();
            for (n, (op, id)) in ops.into_iter().enumerate() {
                match op {
                    0 => {
                        c.insert(id, n as u32);
                        latest.insert(id, n as u32);
                    }
                    1 => {
                        if let Some(&v) = c.get(id) {
                            prop_assert_eq!(Some(&v), latest.get(&id));
                        }
                    }
                    _ => {
                        c.remove(id);
                        latest.remove(&id);
                    }
                }
                prop_assert!(c.stats().len <= capacity);
            }
        }
    }
}
