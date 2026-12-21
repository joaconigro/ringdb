//! Large values stream: a 64 MiB value goes from a reader to the log, from
//! the log to overflow pages at a checkpoint, and back out to a reader,
//! without ever being held in memory whole. A counting allocator measures
//! the peak heap use over each step.
//!
//! This file holds one test, so no other test's allocations are counted.

use std::alloc::{GlobalAlloc, Layout, System};
use std::io::Read;
use std::sync::atomic::{AtomicUsize, Ordering};

use ringdb::storage::store::{Durability, Options, Store};

struct Counting;

static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let now = CURRENT.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        p
    }

    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) };
        CURRENT.fetch_sub(layout.size(), Ordering::Relaxed);
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

/// Runs `f` and returns its result and the most heap it used above what
/// was in use when it started.
fn peak_during<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let base = CURRENT.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    let out = f();
    (out, PEAK.load(Ordering::Relaxed) - base)
}

const LEN: u64 = 64 << 20;
const MIB: usize = 1 << 20;

fn byte_at(i: u64) -> u8 {
    (i ^ (i >> 11) ^ (i >> 23)) as u8
}

/// Produces the value's bytes without holding them.
struct Generated {
    pos: u64,
}

impl Read for Generated {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = buf.len().min((LEN - self.pos) as usize);
        for (i, b) in buf[..n].iter_mut().enumerate() {
            *b = byte_at(self.pos + i as u64);
        }
        self.pos += n as u64;
        Ok(n)
    }
}

/// Reads a value through a small buffer, checking every byte.
fn check_streamed(mut reader: impl Read) -> u64 {
    let mut buf = vec![0u8; 256 << 10];
    let mut pos = 0u64;
    loop {
        let n = reader.read(&mut buf).unwrap();
        if n == 0 {
            return pos;
        }
        for (i, b) in buf[..n].iter().enumerate() {
            assert_eq!(*b, byte_at(pos + i as u64), "byte {}", pos + i as u64);
        }
        pos += n as u64;
    }
}

#[test]
fn a_64_mib_value_is_never_held_in_memory_whole() {
    let dir = std::env::temp_dir().join(format!("ringdb-large-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("big.pdb");
    let options = Options {
        durability: Durability::Full,
        // Only explicit checkpoints (and recovery's), so the value stays in
        // the log until the test moves it.
        checkpoint_bytes: u64::MAX,
        ..Options::default()
    };
    // The budget for each step: buffers of a few MiB, nothing near 64.
    let budget = 8 * MIB;

    let store = Store::open_path(&path, options.clone()).unwrap();
    let ((), used) = peak_during(|| {
        let mut tx = store.write().unwrap();
        tx.put_from(b"big", LEN, Generated { pos: 0 }).unwrap();
        tx.put(b"small", b"value").unwrap();
        tx.commit().unwrap();
    });
    eprintln!("writing: {:.2} MiB", used as f64 / MIB as f64);
    assert!(used < budget, "writing used {} MiB", used / MIB);
    assert!(store.log().records_len() > LEN, "the value is in the log");

    let ((), used) = peak_during(|| {
        let r = store.read().unwrap();
        assert_eq!(check_streamed(r.get_reader(b"big").unwrap().unwrap()), LEN);
    });
    eprintln!(
        "streaming from the log: {:.2} MiB",
        used as f64 / MIB as f64
    );
    assert!(
        used < budget,
        "streaming from the log used {} MiB",
        used / MIB
    );

    // A crash before any checkpoint: recovery replays the value by
    // reference, and its checkpoint copies it to pages a page at a time.
    drop(store);
    let (store, used) = peak_during(|| Store::open_path(&path, options.clone()).unwrap());
    eprintln!("recovery: {:.2} MiB", used as f64 / MIB as f64);
    assert!(used < budget, "recovery used {} MiB", used / MIB);
    assert_eq!(store.log().records_len(), 0, "recovery checkpointed");

    let ((), used) = peak_during(|| {
        let r = store.read().unwrap();
        let reader = r.get_reader(b"big").unwrap().unwrap();
        assert_eq!(reader.len(), LEN);
        assert_eq!(check_streamed(reader), LEN);
        assert_eq!(
            r.get(b"small").unwrap().map(Vec::from),
            Some(b"value".to_vec())
        );
    });
    eprintln!("streaming from pages: {:.2} MiB", used as f64 / MIB as f64);
    assert!(
        used < budget,
        "streaming from pages used {} MiB",
        used / MIB
    );

    // The same with a clean checkpoint instead of recovery.
    let ((), used) = peak_during(|| {
        let mut tx = store.write().unwrap();
        tx.put_from(b"big2", LEN, Generated { pos: 0 }).unwrap();
        tx.commit().unwrap();
        assert!(store.checkpoint().unwrap());
    });
    eprintln!(
        "writing and checkpointing: {:.2} MiB",
        used as f64 / MIB as f64
    );
    assert!(
        used < budget,
        "writing and checkpointing used {} MiB",
        used / MIB
    );
    let r = store.read().unwrap();
    assert_eq!(check_streamed(r.get_reader(b"big2").unwrap().unwrap()), LEN);
    drop(r);
    store.tree().check().unwrap();

    drop(store);
    std::fs::remove_dir_all(&dir).unwrap();
}
