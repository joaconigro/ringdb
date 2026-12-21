//! Crash and fault tests for the pager (`src/storage/format.rs`).
//!
//! The workload makes a series of commits. Commit `n` writes a new page,
//! filled with the byte `n`, and makes it the root. After any crash, recovery
//! must land on a commit that is complete and no older than the last one that
//! was acknowledged.
//!
//! Every sweep runs with both commit modes: one sync, where opening checks
//! the newest commit against its manifest and may fall back to the one
//! before, and two syncs.

use ringdb::Error;
use ringdb::storage::faulty::{CrashMode, FaultyStorage};
use ringdb::storage::format::{CommitSyncs, MIN_PAGE_SIZE, PageId, Pager};

const MODES: [CommitSyncs; 2] = [CommitSyncs::One, CommitSyncs::Two];

const COMMITS: u64 = 5;
const SEEDS: u64 = 24;

fn payload(p: &Pager<FaultyStorage>, n: u64) -> Vec<u8> {
    vec![n as u8; p.payload_size()]
}

fn fresh(sector: usize, syncs: CommitSyncs) -> Pager<FaultyStorage> {
    let mut p =
        Pager::create(FaultyStorage::new().with_sector_size(sector), MIN_PAGE_SIZE).unwrap();
    p.set_commit_syncs(syncs);
    p
}

/// Runs the workload until it finishes or fails. Returns the page each
/// commit wrote (index `n` for commit `n`; index 0 is unused) and the number
/// of the last commit that returned `Ok`.
fn workload(p: &mut Pager<FaultyStorage>) -> (Vec<PageId>, u64) {
    let mut ids = vec![0];
    let mut acked = 0;
    for n in 1..=COMMITS {
        let id = p.allocate();
        ids.push(id);
        if p.write_page(id, &payload(p, n)).is_err() || p.commit(id).is_err() {
            break;
        }
        acked = n;
    }
    (ids, acked)
}

/// Checks that `image` recovers to a complete commit in `acked..=acked + 1`.
fn check_recovery(image: Vec<u8>, ids: &[PageId], acked: u64, what: &str) {
    let p = Pager::open(FaultyStorage::from_vec(image))
        .unwrap_or_else(|e| panic!("{what}: recovery failed: {e}"));
    let seq = p.header().sequence;
    assert!(
        seq == acked || (seq == acked + 1 && acked < COMMITS),
        "{what}: recovered commit {seq}, but commit {acked} was acknowledged"
    );
    assert_eq!(p.header().root, ids[seq as usize], "{what}: wrong root");
    for n in 1..=seq {
        let page = p
            .read_page(ids[n as usize])
            .unwrap_or_else(|e| panic!("{what}: page of commit {n} is unreadable: {e}"));
        assert_eq!(
            page,
            payload(&p, n),
            "{what}: page {n} has the wrong contents"
        );
    }
}

#[test]
fn recovers_from_a_crash_at_every_point() {
    for syncs in MODES {
        let total_ops = {
            let mut p = fresh(512, syncs);
            let before = p.storage().ops();
            assert_eq!(workload(&mut p).1, COMMITS);
            p.storage().ops() - before
        };
        assert!(total_ops > 0);

        let mut images_checked = 0;
        for sector in [512, 64, 1] {
            for k in 0..=total_ops {
                let mut p = fresh(sector, syncs);
                p.storage().crash_after(k);
                let (ids, acked) = workload(&mut p);
                let modes = [CrashMode::LoseUnsynced, CrashMode::KeepUnsynced]
                    .into_iter()
                    .chain((0..SEEDS).map(CrashMode::Random));
                for mode in modes {
                    let what = format!("{syncs:?}, sector {sector}, crash after op {k}, {mode:?}");
                    check_recovery(p.storage().crash_image(mode), &ids, acked, &what);
                    images_checked += 1;
                }
            }
        }
        assert!(images_checked > 500);
    }
}

/// After a failed sync, the kernel may already have dropped the dirty pages
/// (see `FaultyStorage::fail_syncs`). If a retried commit then succeeded, its
/// header would point at pages that never reached the disk. The pager must
/// refuse to go on instead.
#[test]
fn a_failed_sync_poisons_the_pager() {
    for syncs in MODES {
        let mut p = fresh(512, syncs);
        let (ids, acked) = workload(&mut p);
        assert_eq!(acked, COMMITS);

        let id = p.allocate();
        p.write_page(id, &payload(&p, 9)).unwrap();
        p.storage().fail_syncs(1);
        assert!(p.commit(id).is_err());

        // Retrying must not succeed, and neither may anything else.
        assert!(matches!(p.commit(id), Err(Error::Poisoned)));
        assert!(matches!(p.write_page(id, b"x"), Err(Error::Poisoned)));
        assert!(matches!(p.read_page(ids[1]), Err(Error::Poisoned)));

        // Reopening recovers the last good commit.
        check_recovery(
            p.storage().crash_image(CrashMode::KeepUnsynced),
            &ids,
            COMMITS,
            &format!("{syncs:?}, after failed sync"),
        );
    }
}

/// A crash during `Pager::create` leaves no database. Opening such a file must
/// fail cleanly, or succeed with an empty database; it must never panic or
/// return garbage.
#[test]
fn a_crash_during_create_never_yields_garbage() {
    for k in 0..4 {
        for seed in 0..SEEDS {
            let storage = FaultyStorage::new().with_sector_size(64);
            storage.crash_after(k);
            let Err(err) = Pager::create(&storage, MIN_PAGE_SIZE) else {
                continue; // k was past the end of create
            };
            assert!(matches!(err, Error::Io(_)));
            let image = storage.crash_image(CrashMode::Random(seed));
            match Pager::open(FaultyStorage::from_vec(image)) {
                Ok(p) => assert_eq!(p.header().sequence, 0),
                Err(Error::NotADatabase | Error::Corrupt(_)) => {}
                Err(e) => panic!("crash after op {k}, seed {seed}: unexpected error {e}"),
            }
        }
    }
}

/// A workload that frees and reuses pages. Commit `n` writes a generation of
/// `WIDE` pages filled with `n`, frees the previous generation, and makes the
/// first page of the new one the root. `WIDE` exceeds one free-list page, so
/// chains of several pages are exercised too.
const WIDE: usize = 130;
// Three commits cover a fresh generation, a free that needs a multi-page
// list, and reuse of freed pages while the old list is retired.
const CHURN_COMMITS: u64 = 3;

/// Returns the generations allocated (index `n` for commit `n`; index 0 is
/// empty) and the number of the last acknowledged commit.
fn churn(p: &mut Pager<FaultyStorage>) -> (Vec<Vec<u64>>, u64) {
    let mut gens = vec![Vec::new()];
    let mut acked = 0;
    for n in 1..=CHURN_COMMITS {
        let generation: Vec<u64> = (0..WIDE).map(|_| p.allocate()).collect();
        gens.push(generation.clone());
        let step = || -> ringdb::Result<()> {
            for &id in &generation {
                p.write_page(id, &payload(p, n))?;
            }
            Ok(())
        };
        if step().is_err() {
            break;
        }
        if gens[n as usize - 1].iter().any(|&id| p.free(id).is_err())
            || p.commit(generation[0]).is_err()
        {
            break;
        }
        acked = n;
    }
    (gens, acked)
}

fn check_churn_recovery(image: Vec<u8>, gens: &[Vec<u64>], acked: u64, what: &str) {
    let mut p = Pager::open(FaultyStorage::from_vec(image))
        .unwrap_or_else(|e| panic!("{what}: recovery failed: {e}"));
    let seq = p.header().sequence;
    assert!(
        seq == acked || (seq == acked + 1 && acked < CHURN_COMMITS),
        "{what}: recovered commit {seq}, but commit {acked} was acknowledged"
    );
    let live: &[u64] = &gens[seq as usize];
    assert_eq!(
        p.header().root,
        live.first().copied().unwrap_or(0),
        "{what}: wrong root"
    );
    for &id in live {
        assert!(!p.is_free(id), "{what}: live page {id} is on the free list");
        let page = p
            .read_page(id)
            .unwrap_or_else(|e| panic!("{what}: live page {id} is unreadable: {e}"));
        assert_eq!(
            page,
            payload(&p, seq),
            "{what}: live page {id} has the wrong contents"
        );
    }
    // Every page is live, free, or holds metadata: nothing leaked.
    let accounted = 1 + live.len() + p.free_page_count() + p.meta_page_count();
    assert_eq!(p.page_count() as usize, accounted, "{what}: pages leaked");

    // The recovered database keeps working: replace the live generation.
    let next: Vec<u64> = (0..WIDE).map(|_| p.allocate()).collect();
    for &id in &next {
        p.write_page(id, b"after recovery").unwrap();
    }
    for &id in live {
        p.free(id).unwrap();
    }
    p.commit(next[0])
        .unwrap_or_else(|e| panic!("{what}: commit after recovery failed: {e}"));
}

#[test]
fn recovers_with_page_reuse_at_every_point() {
    for syncs in MODES {
        let total_ops = {
            let mut p = fresh(512, syncs);
            let before = p.storage().ops();
            assert_eq!(churn(&mut p).1, CHURN_COMMITS);
            p.storage().ops() - before
        };

        // Byte-level tearing is covered by the narrow sweep above; at this
        // size it would cost a coin flip per byte of every image.
        for sector in [512, 64] {
            for k in 0..=total_ops {
                let mut p = fresh(sector, syncs);
                p.storage().crash_after(k);
                let (gens, acked) = churn(&mut p);
                let modes = [CrashMode::LoseUnsynced, CrashMode::KeepUnsynced]
                    .into_iter()
                    .chain((0..4).map(CrashMode::Random));
                for mode in modes {
                    let what = format!("{syncs:?}, sector {sector}, crash after op {k}, {mode:?}");
                    check_churn_recovery(p.storage().crash_image(mode), &gens, acked, &what);
                }
            }
        }
    }
}
