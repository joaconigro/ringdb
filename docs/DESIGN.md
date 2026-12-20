# RingDB: design

An embedded, single-file database that combines NoSQL flexibility with
relational integrity. Written in Rust. Portable like SQLite, with no server
process, no SQL, and no tables or collections.

## Goals

- **Portable:** one database file (plus a log file while the database is open,
  like SQLite's WAL), linked into the app as a library. C ABI for other
  languages, and a WebAssembly build for browsers.
- **Fast reads and writes:** reads close to indexed B-tree speed, and writes
  close to LSM-tree speed.
- **Concurrent:** readers never wait for writers, and writers that touch
  different paths never block each other.
- **Safe:** atomic transactions, crash recovery, a checksum on every page, and
  optional encryption at rest.

## Non-goals (for now)

- SQL or any other text query language. The Rust API is the query language,
  so there is nothing to parse at runtime and no injection risk.
- A network server, replication or sharding.

## Data model: everything is a path

The database is one ordered tree of paths, like a filesystem crossed with JSON:

```
users/42/name          → "Ana"
users/42/email         → "ana@mail.com"
users/42/address/city  → "Salta"
users/42/tags/0        → "admin"          (array element 0)
orders/7/total         → 1520.00          (an exact Decimal, not a float)
orders/7/placed        → 2024-03-15T10:30:00Z
orders/7/customer      → @users/42        (a link, not a copy)
```

`users/` is a naming habit, not a table. Data can live anywhere and nest to
any depth.

| Strength | How paths provide it |
|---|---|
| NoSQL flexibility | Write any value at any path. No schema, no setup. Nested data is just deeper paths. |
| Relational integrity | Links are typed references between paths, so a join is just following a link. Constraints are declared on path patterns (for example `users/*/email` is unique and required). Transactions are atomic across any paths. |
| Fast lookups | Indexes are declared on path patterns: `index("users/*/address/city")` turns "everyone in Salta" into a direct seek. |
| Whole-object reads | Reading `users/42` is one range scan over the prefix `users/42/`. Keys are sorted, so an object's fields sit next to each other on disk. |

### Paths and patterns

- A path is a list of one or more **typed segments**: an index (`u64`) or a
  non-empty string. Indexes sort numerically and before strings, so
  `users/7` sorts before `users/42`, and array elements stay in order.
- In text, segments are joined by `/`. A segment is an index exactly when it
  is a canonical decimal number (`0`, or digits with no leading zero). So
  `007` and `-1` are strings.
- `%XX` escapes a byte inside a string segment: `%342` is the string `"42"`,
  `a%2Fb` is the single segment `"a/b"`, and `%2A` is a literal `*`. Paths
  print with exactly the escapes they need, so text round-trips.
- A bare `*` is reserved for patterns, where it matches exactly one segment
  of either type.
- Keys use an order-preserving encoding (see `src/path.rs`), so a path's
  descendants form one contiguous key range (`Path::subtree_range` includes
  the path itself, and `Path::descendants_range` excludes it).

### Values

| Type | Stored as | Notes |
|---|---|---|
| Null, Bool | tag only | |
| Int | i64 | |
| Float | f64 | |
| Decimal | i128 mantissa + scale (0 to 38) | exact, for money: `1520.00` is 152000 with scale 2. The scale is kept, as in SQL `NUMERIC`. |
| String | UTF-8 | |
| Bytes | raw | |
| Timestamp | i64 microseconds since 1970, UTC | an instant. Microseconds cover ±292,000 years. |
| Date | i32 days since 1970 | a calendar day with no time zone, so a birthday never shifts |
| Point | f64 latitude, f64 longitude (WGS 84) | geo indexes come in M2 |
| Link | an encoded path | a typed reference: following it is the join |

Objects are not a stored value type: `put("users/42", obj!{...})` explodes
into one key per leaf, and `get("users/42")` reassembles them. So `get`
returns a node (a leaf value or an object tree), not a `Value`.

Values are stored with a compact tagged encoding (`Value::encode`). That
encoding is not order-preserving. Indexes need a second, sortable encoding of
values, which comes in M2. It orders types as Null < Bool < numbers (Int,
Float and Decimal compared by magnitude) < Timestamp < Date < String < Bytes
< Link. Points have no meaningful order, so they get their own index kind.

### JSON

JSON maps onto paths with nothing extra stored, and it stays queryable,
indexable and partly updatable:

- Objects explode into string segments. Object keys are always strings,
  even `{"42": …}`, so they come back as objects.
- Arrays explode into index segments (`tags/0`, `tags/1`). On reassembly,
  index children become an array and string children become an object.
- Integers that fit in an i64 become Int, and other numbers become Float.
  Integers too large for an i64 are rejected, not rounded.
- Empty `{}` and `[]` have no leaves, so they are stored as marker values
  (M2).
- Strings stay strings. A constraint can declare a pattern's type (such as
  Timestamp), and then ISO 8601 text is parsed into it on write (M2).

Storing a whole document as one opaque value (CBOR) is possible later, for
documents that are never queried inside. Overflow pages already make room
for it.

### Geo

`Point` is a value type today. A geo index (M2) maps each point to a cell on
a space-filling curve (Hilbert or S2), so nearby points get nearby numbers.
The index is then an ordinary one in the same tree, and "within this box"
or "within 5 km" becomes a few range scans plus an exact distance filter. It
needs no separate spatial structure such as an R-tree. Lines and polygons
need several index entries each, one per covering cell, and come later.

## Target API

```rust
let db = Db::open("app.pdb")?;                          // one file, like SQLite
db.index("users/*/email", Unique)?;

let mut tx = db.write();
tx.put("users/42", obj! { name: "Ana", email: "ana@mail.com", address: { city: "Salta" } })?;
tx.put("orders/7", obj! { total: dec("1520.00"), placed: Timestamp::now(), customer: link("users/42") })?;
tx.commit()?;

let r = db.read();                                      // lock-free snapshot
let ana   = r.get("users/42")?;                         // Option<Node>: whole object
let owner = r.follow("orders/7/customer")?;             // "join" = one hop
let hit   = r.lookup("users/*/email", "ana@mail.com")?;
```

`follow` is a method on the reader, not on a value: a `Value::Link` on its
own has no snapshot to look its target up in.

## Storage: a Bε-tree in one file

- **Bε-tree (B-epsilon tree):** shaped like a B-tree, so reads stay close to
  indexed-read speed. Each internal node keeps a small buffer of pending writes
  that are pushed down in batches, which brings writes close to LSM-tree speed.
  Unlike an LSM-tree, it fits naturally in a single file.
  - Pivots may use at most half of an internal node's page, and the buffer
    gets the rest. A node flushes only when it outgrows its page, and it
    sends everything bound for its busiest child in one batch.
  - A flushed child left under 1/4 page (a leaf) or with pivots under 1/8
    page (an internal node) merges with a sibling. Splits never leave halves
    that small, so merges and splits do not chase each other. Deletes still
    waiting in buffers keep their leaves full until they are flushed down.
  - The newest message for a key is always the highest one in the tree, so a
    point read stops at the first message it meets.
  - **The tree is persistent** (immutable nodes): a change copies the path
    from the root to the node it changes and shares everything else. Changed
    nodes stay in memory, shared through `Arc`, and get page ids only when a
    commit writes them, bottom-up. A snapshot of the tree is just a root, so
    readers keep reading an old root while a writer builds the next one.
    Written pages are copy-on-write too, so the pending-page rule makes the
    tree crash safe.
  - A commit copies a node only if its contents change and a snapshot still
    shares it: internal nodes (their children become page ids) and nodes
    holding large values not yet written. Leaves of small values are written
    as they are.
  - **Large values** (an entry over 1/4 page) are stored outside the tree,
    and the node keeps a 36-byte reference, so messages stay small as they
    are flushed down. A value fills whole overflow pages, chained, and its
    **tail** (the rest, or all of a value under a page) goes into 512-byte
    units of shared unit pages, in one or two runs. They are freed when a
    newer message or a delete supersedes the entry. Values may be up to
    256 MiB.
  - **Units** (`src/storage/format.rs`) are written in place, but only into
    units the last commit does not use, and they are 512-byte aligned, so a
    write never shares a disk sector with live data. That is the assumption
    the two header slots already make. Freed units follow the pending and
    limbo rules of pages. Which units are live is kept in a copy-on-write
    table (a bitmask per page) that the header points to, and the tail's
    checksum is kept in its reference. With 4 KB pages, values of 1.1 KB
    take 1.46 times their size (3.75 before units), 2 KB values 1.06 times
    (2.06), and random sizes of 0.3 to 4 KB under overwrites hold steady at
    1.75 times (2.43).
- **Write path** (`src/storage/log.rs`, `src/storage/store.rs`):
  - A commit appends one record with its changes to the log (`app.pdb-log`),
    adds them to the in-memory version overlay (see MVCC), and syncs per the
    durability setting:
    `Full` (sync before `commit` returns), `Batched(interval)`, or `NoSync`.
    Concurrent commits share syncs (group commit).
  - Under `Batched`, commits never wait for a sync. A background thread per
    store syncs the log at most one interval after each commit, even if no
    further commit arrives, and dropping the store syncs what is due. A
    failed background sync poisons the store. The thread shares the log, so
    `Store::open` needs a `'static` log storage (owned, or in an `Arc`).
    Where threads are unavailable (WebAssembly in browsers), a commit syncs
    instead once the last sync is an interval old.
  - The tree's changed nodes stay in memory until a **checkpoint**, which
    writes them in one copy-on-write commit and records the last included
    transaction in the header. It runs when the log reaches a size threshold,
    on close, and after recovery. The log is then reset.
  - The log grows in zero-filled chunks, so most appends don't change the
    file size and a durable commit costs one cheap `fdatasync`. On ext4 and
    NVMe that is about 7,000 durable commits/s, against 3,200 for committing
    the tree directly. Without per-commit syncs it reaches about 300,000/s.
  - **Recovery** opens the tree at its checkpoint, replays later log records,
    checkpoints, and resets the log under a new salt. Record checksums cover
    the salt, and records must carry consecutive transaction numbers, so
    stale bytes from earlier generations or torn batches are never replayed.
  - The pager header stores a random database id, which the log also
    records, so a log from another database is refused.
- **Large values stream** (`src/storage/blob.rs`, `src/storage/log.rs`):
  a value over 64 KiB (`Options::blob_threshold`) is written to the log as
  soon as it is put, in a **blob record** of its own, straight from the
  caller's slice or reader (`WriteTx::put_from` takes any `io::Read`). From
  then on every layer holds a `Blob`, a shared handle that reads the bytes
  where they are: the transaction, the commit record (which stores only the
  blob's offset, length and CRC), the version overlay, the tree's changed
  nodes, and recovery's replay. A checkpoint copies each blob into overflow
  pages a page at a time. `ReadTx::get_reader` returns a `ValueReader`
  (an `io::Read`) that streams a value from memory, the log or overflow
  pages, and checks it against its CRC at the end. A 64 MiB value written,
  recovered, checkpointed and read back that way peaks at about 1 MiB of
  heap (`tests/large_values.rs`), where it used to be copied four times on
  the way in. Range iterators and `get` still return whole values.
  - A blob record is reserved under the log's lock, and its bytes are
    written without it, so a large value does not hold up other commits.
    Later appends skip the reserved space.
  - Recovery skips blob records and checks each blob when it replays the
    transaction that refers to it. A blob that fails its CRC ends the log
    there, like a torn record: a sync covers the blob written before its
    transaction, so that transaction was never synced.
  - A blob is **pinned** from `put` until its transaction commits or is
    dropped, and a log reset waits for no pins, since it would discard the
    blob: an open transaction holding a large value postpones checkpoints,
    as an open snapshot does. Blobs of dropped transactions stay in the log
    until the next reset.
  - A reset moves every committed blob, since the checkpoint before it
    copied them into pages. A blob read checks the log's generation under a
    lock held for one 1 MiB chunk at a time, and a stale one fails with an
    internal `Stale` error. The store then looks the value up again: the
    checkpoint published the tree that holds it in pages before it reset
    the log. An open `ValueReader` does the same and carries on from where
    it was.
  - The log format is version 2. Version 1 logs are still read, and the
    reset after recovery upgrades them.
- **Range reads stream** in chunks: one leaf's key range at a time from the
  tree, merged with at most 256 keys from the version overlay (fewer for
  the first chunks). A chunk
  takes the locks briefly and the next one seeks from where it ended, so an
  open iterator never blocks commits, folds or checkpoints, and still sees
  exactly its snapshot. Reverse iteration mirrors it: each chunk ends at
  the lower pivot of the leaf that holds the end of the range, and the next
  chunk ends just before it. Reading the last N keys of a range costs about
  one root-to-leaf path, which "latest N" queries and descending indexes
  rely on. An iterator that would resume from the bound it just read from
  fails with `Corrupt` instead of repeating a chunk forever.
  - **A chunk copies only what the iterator takes.** A tree chunk is the
    nodes on one root-to-leaf path (shared, immutable pages) and a list of
    which leaf entries and buffered puts it yields, computed by merging
    each level's items in range without copying them. An entry's key and
    value are copied out once, when it is taken. Values outside their
    nodes are read when taken too, so a chunk that holds any pins its
    tree's epoch, like a snapshot, until it is dropped. A blob that a
    checkpoint moves meanwhile is looked up again at the iterator's
    snapshot.
  - Overlay keys can't be read in place (they sit behind the overlay's
    lock), so a chunk copies its slice of them. The first chunk takes 16
    keys and each later one twice as many, up to 256: a short scan copies
    little, a long one takes few chunks.
- **Read path:** pages are read through a pluggable storage layer
  (`src/storage/vfs.rs`) into a cache with CLOCK eviction
  (`src/storage/cache.rs`). Cached nodes are their pages, read in place:
  reading a page validates it and records where each entry starts, and
  readers binary-search the page and copy out only what they return. This
  halved cold point reads and cut cold scans by 40% against decoding every
  page into keys and values (`docs/BENCHMARKS.md`). Prefix-compressed path keys are still planned.
  Copy-on-write keeps the cache simple: a committed page never changes while
  it is live, so cached nodes never need invalidating. A writer that changes
  a node takes it out of the cache and decodes it; a snapshot that still
  needs it rereads the page. Pages are evicted again
  when they are reclaimed (see free pages).
  The backend is a file on native targets, memory for tests and in-memory
  mode, and OPFS or memory in browsers. Memory-mapping is at most an optional
  optimization for unencrypted native files: it is not available in
  WebAssembly, it cannot serve encrypted pages, and it turns I/O errors into
  `SIGBUS`.
- **File format** (`src/storage/format.rs`): page 0 holds two copies of a
  versioned header, written in turn by sequence number, so a torn header
  write always leaves the previous commit readable. All other pages are
  fixed-size, with a CRC32 over the page id and the payload. Including the id
  catches pages written to the wrong place, not just bit rot. A commit syncs
  the data pages before it writes the header, and pages are copy-on-write, so
  the old header always points at intact data.
- **Free pages:** a page freed by a transaction is still referenced by the
  last commit, so it becomes reusable only once the next commit is durable.
  - Snapshots of the tree may still read it, so it first waits in **limbo**,
    tagged with an epoch. Each snapshot pins the epoch it was taken in, and
    a page leaves limbo once every snapshot older than its tag is gone. A
    commit records limbo pages as free on disk, since after a crash no
    snapshot survives, but hands them out only after they leave limbo.
  - The free list is itself a copy-on-write chain of pages, which the
    header points to. A chain page may list nothing, when the only free page
    became the chain's own page.
  - A header whose checksum matches but whose contents are impossible is
    reported as corruption, never skipped for an older commit: a torn write
    cannot produce one, so skipping it would silently lose a commit.
- **I/O failures are fatal to the handle.** After a failed `fsync`, the OS
  may already have dropped the dirty pages while reads still return them. So
  a failed write or sync poisons the handle, and the app must reopen the
  database, which recovers the last commit known to be on disk. Retrying in
  place could commit a header that points at data that was never written.

## Concurrency: MVCC

(`src/storage/mvcc.rs`, `src/storage/store.rs`)

- Every reader gets a consistent snapshot: it sees exactly the transactions
  up to the one it started on, however many commit while it is open.
- Writers use optimistic transactions, so two writers touching different
  paths both succeed. This is a real advantage over SQLite, which allows only
  one writer at a time. Commits are still ordered through the log, but the
  slow work (building the write set) runs in parallel, and concurrent durable
  commits share one sync: on ext4 and NVMe, 1 thread makes about 7,000
  durable commits/s, 4 threads about 13,000, and 16 threads about 53,000.
- **Snapshot isolation by default:** at commit time a transaction is checked
  only for write-write conflicts, meaning another transaction committed a
  write to one of its keys after its snapshot was taken. The first committer
  wins; the other gets `Error::Conflict` and retries on a new snapshot.
- **How it works:**
  - The tree holds the state as of a *fold point*. Newer transactions live
    in an in-memory **version overlay**: for each key, its versions tagged
    with their transaction number. A read checks the overlay for the newest
    version at or below its snapshot, and falls back to the tree.
  - Versions older than every open snapshot are **folded** into the tree in
    batches of 256 transactions, and fully at every checkpoint. A fold
    applies its batch to the tree in one pass, sorted and keeping each key's
    latest change, so each node on the way is rebuilt once per fold rather
    than once per change. Recovery replays the log the same way. The overlay
    therefore stays small unless a snapshot is held open.
  - The conflict check reads the newest version of each written key from the
    overlay. The transaction's own snapshot stays registered until the check
    is done, so the versions it must see cannot be folded away first.
  - Under `Full`, a commit becomes visible to new snapshots only once it is
    durable. A reader therefore never sees, and never builds on, a commit
    that a crash could undo. The other modes make it visible at once.
  - A checkpoint needs every transaction folded, so a snapshot held open
    postpones checkpoints and lets the log grow, as with SQLite's WAL.
    `Store::checkpoint` returns `false` when that happens.
- **Readers never wait for the tree.** Folds and checkpoints build the new
  tree beside the published one, under a lock only writers take, and then
  publish it by swapping one `Arc`. A reader takes the published tree and
  reads it with no lock held. Its only waits are short ones on in-memory
  maps: the overlay while folded versions are removed, and the page cache.
  - The published tree is swapped before the folded versions leave the
    overlay, and reads check the overlay first, so a version is always found
    in one place or the other.
  - Readers never free a tree. A replaced tree goes to a retired list that
    writers empty once no reader holds a tree. Otherwise a reader dropping
    the last reference would pay to free every node the new tree no longer
    shares (tens of milliseconds after a large fold), while its snapshot
    held the next fold back, making that fold larger still.
  - Measured with 2 reader threads and 1 writer (release build, in memory,
    no syncs): reads take 2 µs at p99 and at most about 0.2 ms, down from
    239 µs and 12.7 ms when readers locked the tree.
  - The cost moved to writers: a fold copies the root and every node its
    flushes touch, because the published tree shares them. Applying each
    fold as one batch pays for that: single-threaded commits without syncs
    run at about 240,000/s, as fast as when the tree changed in place.
- **Serializable as an opt-in:** read sets (keys and scanned ranges) are also
  validated. This is the part that tracks reads.
- **Integrity under snapshot isolation.** Snapshot isolation allows write
  skew, which would break relational guarantees that span different paths.
  For example, transaction A deletes `users/42` while transaction B writes a
  link to it at `orders/8/customer`. Both commit, and the link dangles. The
  rule: every integrity check must also *write* a key that a conflicting
  transaction writes too, so the conflict shows up as a write-write conflict.
  - A unique index entry is keyed by the indexed value, so two inserts of the
    same email write the same key.
  - A link writes a backlink entry under its target
    (`users/42 ← orders/8/customer`). Deleting the target scans its
    backlinks, so the delete and the new link conflict.
  - A required field is checked and written within its own object's paths.

## Security

- At-rest encryption per page (AES-GCM, with a key supplied by the app).
  The log must be encrypted too, or committed data leaks through it. Each
  page needs room for a nonce and a tag (28 bytes). The tag then replaces the
  CRC32, so encryption is a new format version, not a flag.
- Page checksums to detect corruption.
- File locking. Today, one exclusive lock per open database
  (`FileStorage::open`). Later, shared readers across processes.
- Rust's memory safety covers most of the remaining surface. Logic bugs are
  found with fuzzing, property tests and deterministic simulation.
- **Damaged files fail cleanly.** A file whose checksums match but whose
  contents are wrong (a bug, or tampering) must produce an error, never a
  panic, a hang or an unbounded allocation. The fuzz targets in `fuzz/`
  feed whole database files, logs, node pages and log records, recomputing
  the checksums so the fuzzer reaches the structure behind them. Tree
  descents stop at 64 levels, so a cycle of child links is an error.

## Prior art

Path-style keys appear in FoundationDB and Firebase. redb and sled are embedded
Rust key-value stores. As far as we know, this exact combination is new: a path
model with links, constraints and indexes on path patterns, Bε-tree storage,
multi-writer MVCC, and a single portable file.

## Risks

- SQLite is extremely well optimized. Beating it takes careful benchmarking,
  not just good architecture. `benches/compare.rs` runs the same workloads
  on RingDB, SQLite and redb; see `docs/BENCHMARKS.md`.
- Correctness is the long tail. Crash recovery and concurrent writes need
  simulation and fuzz testing from day one.

## Open questions

- Page size (4 KiB vs 16 KiB) and the size of the Bε-tree node buffers.
- How a link behaves when its target is deleted: reject the delete, cascade it,
  or leave a dangling link. Whichever is chosen needs backlinks (see MVCC).
- Can a path hold a value and also have children (`users/42 = 5` next to
  `users/42/name`)? Forbidding it keeps `get` unambiguous, but every `put`
  must then check its ancestors (point reads) and its subtree (one seek).
- Does `put` of an object at `users/42` replace the whole subtree or merge
  into it? Replace matches "the object is this value", and merge is cheaper.
- How values of different types sort in an index (for example `Int(2)`
  against `Float(1.5)`), and where NaN goes.
