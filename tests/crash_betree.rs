//! Crash tests for the Bε-tree: a workload of mixed puts and deletes is
//! crashed at every write and sync, and each recovery must match the model
//! state of a commit no older than the last acknowledged one.

use std::collections::BTreeMap;
use std::ops::Bound;

use ringdb::storage::betree::BeTree;
use ringdb::storage::faulty::{CrashMode, FaultyStorage};
use ringdb::storage::format::MIN_PAGE_SIZE;

type Model = BTreeMap<Vec<u8>, Vec<u8>>;

const COMMITS: usize = 5;
const OPS_PER_COMMIT: u64 = 120;

/// Deterministic pseudo-random numbers (SplitMix64), so every run of the
/// workload makes the same changes.
fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Applies the changes of commit `c` to the tree and the model.
fn changes(c: usize, t: &mut BeTree<&FaultyStorage>, model: &mut Model) -> ringdb::Result<()> {
    if c == COMMITS {
        // The last commit deletes most keys, so nodes merge.
        let keys: Vec<_> = model.keys().cloned().collect();
        for (i, key) in keys.into_iter().enumerate() {
            if i % 6 != 0 {
                t.delete(&key)?;
                model.remove(&key);
            }
        }
        return Ok(());
    }
    for i in 0..OPS_PER_COMMIT {
        let r = mix((c as u64) << 32 | i);
        let key = format!("users/{}/field", r % 400).into_bytes();
        if r.is_multiple_of(4) && c > 0 {
            t.delete(&key)?;
            model.remove(&key);
        } else {
            // One value in eight is large enough for overflow pages.
            let len = if (r >> 8).is_multiple_of(8) {
                300 + (r >> 16) as usize % 3000
            } else {
                (r >> 16) as usize % 60
            };
            let value = vec![c as u8; len];
            t.put(&key, &value)?;
            model.insert(key, value);
        }
    }
    Ok(())
}

/// Runs the workload until it ends or fails. Returns the model state after
/// each commit (index 0 is the empty tree) and the last acknowledged commit.
fn workload(t: &mut BeTree<&FaultyStorage>) -> (Vec<Model>, usize) {
    let mut models = vec![Model::new()];
    let mut acked = 0;
    for c in 1..=COMMITS {
        let mut model = models[c - 1].clone();
        let ok = changes(c, t, &mut model).is_ok();
        models.push(model);
        if !ok || t.commit().is_err() {
            break;
        }
        acked = c;
    }
    (models, acked)
}

fn check_recovery(image: Vec<u8>, models: &[Model], acked: usize, what: &str) {
    let storage = FaultyStorage::from_vec(image);
    let mut t = BeTree::open(&storage).unwrap_or_else(|e| panic!("{what}: recovery failed: {e}"));
    let seq = t.pager().header().sequence as usize;
    assert!(
        seq == acked || (seq == acked + 1 && acked < COMMITS),
        "{what}: recovered commit {seq}, but commit {acked} was acknowledged"
    );
    let stats = t
        .check()
        .unwrap_or_else(|e| panic!("{what}: invariants broken: {e}"));
    let all = t
        .range(Bound::Unbounded, Bound::Unbounded)
        .unwrap_or_else(|e| panic!("{what}: scan failed: {e}"));
    let expected: Vec<_> = models[seq]
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    assert!(all == expected, "{what}: contents differ from commit {seq}");
    let p = t.pager();
    assert_eq!(
        p.page_count() as usize,
        1 + stats.pages + p.free_page_count() + p.meta_page_count(),
        "{what}: pages leaked"
    );

    // The recovered tree keeps working.
    let mut model = models[seq].clone();
    changes(COMMITS + 1, &mut t, &mut model).unwrap();
    t.commit()
        .unwrap_or_else(|e| panic!("{what}: commit after recovery failed: {e}"));
}

#[test]
fn recovers_from_a_crash_at_every_point() {
    let total_ops = {
        let storage = FaultyStorage::new();
        let mut t = BeTree::create(&storage, MIN_PAGE_SIZE).unwrap();
        let before = storage.ops();
        let (models, acked) = workload(&mut t);
        assert_eq!(acked, COMMITS);
        assert!(
            t.check().unwrap().depth >= 2,
            "the workload must build a real tree"
        );
        assert!(models[COMMITS - 1].len() > 100);
        assert!(
            models[COMMITS].len() * 4 < models[COMMITS - 1].len(),
            "the last commit shrinks the tree"
        );
        storage.ops() - before
    };

    for sector in [512, 64] {
        for k in 0..=total_ops {
            let storage = FaultyStorage::new().with_sector_size(sector);
            let mut t = BeTree::create(&storage, MIN_PAGE_SIZE).unwrap();
            storage.crash_after(k);
            let (models, acked) = workload(&mut t);
            let modes = [CrashMode::LoseUnsynced, CrashMode::KeepUnsynced]
                .into_iter()
                .chain((0..6).map(CrashMode::Random));
            for mode in modes {
                let what = format!("sector {sector}, crash after op {k}, {mode:?}");
                check_recovery(storage.crash_image(mode), &models, acked, &what);
            }
        }
    }
}
