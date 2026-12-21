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

### Vectors

Embeddings are stored at paths like any other value (`docs/7/embedding`),
and a vector index on a path pattern answers "the k nearest to this one"
(roadmap M2.5). The index's entries are ordinary keys in the same tree,
written in the transaction that writes the vector. So the index is atomic
with the data, matches each reader's snapshot exactly, survives crashes like
everything else, and stays in the one file, WebAssembly included. Filters
come from path patterns and other indexes. A separate vector store cannot
offer that. Like points, vectors have no meaningful order, so they get their
own index kind: a space-filling curve does not work in hundreds of
dimensions.

- **Type:** `Vector`, f32 first, then f16, int8 and bit vectors. A
  constraint fixes a pattern's dimensions (`docs/*/embedding: Vector(384)`).
- **Distances:** cosine, dot product and L2, plus Hamming for bit codes,
  with SIMD kernels for NEON, AVX2 and WebAssembly, and a portable
  fallback.
- **Phase 1, brute force over compact codes.** The index keeps one code per
  vector in one key range: 1 bit per dimension (48 bytes for 384
  dimensions) or 1 byte. A query scans the codes and re-ranks the best few
  hundred candidates with the full vectors, so recall depends only on how
  many are re-ranked. It needs no training; the estimate is a few
  milliseconds per query at about 1M vectors. A selective filter runs
  first, and exact distances are computed on its matches.
- **Phase 2, IVF (inverted file).** Centroids live in memory, and each
  cluster's codes in their own key range; a query scans the few clusters
  nearest to it. IVF is chosen over graph indexes (HNSW, DiskANN) because
  of how RingDB writes:
  - an insert writes one entry, while a graph insert rewrites dozens of
    neighbor records, which the log and the overlay would carry;
  - concurrent graph inserts update the same well-connected nodes, so
    optimistic transactions would conflict and retry; IVF inserts touch
    different keys;
  - a delete is one delete, where graphs need repair;
  - a cluster is a sequential range read, which the tree does well whether
    cached or not, while graph search is a chain of random point reads.

  The cost is training: centroids come from k-means over a sample, and the
  data drifts away from them. Retraining builds a new index in the
  background, and one transaction swaps it in.
- **Later, if needed:** a graph index for very high recall beyond about 10M
  vectors (libSQL keeps an LM-DiskANN graph in B-tree tables, each node
  storing its neighbors' compressed vectors), and a full-text index kind
  for hybrid search.
- **What it needs from storage (M1.5):** borrowed reads, so distances are
  computed on page bytes without copying, and larger pages or extents: a
  384-dimension f32 vector takes 1.5 KiB, over the 1 KiB inline limit of
  4 KiB pages.

## Target API

```rust
let db = Db::open("app.pdb")?;                          // one file, like SQLite
db.index("users/*/email", Unique)?;
db.index("docs/*/embedding", Vector(Cosine))?;          // vector search (M2.5)

let mut tx = db.write();
tx.put("users/42", obj! { name: "Ana", email: "ana@mail.com", address: { city: "Salta" } })?;
tx.put("orders/7", obj! { total: dec("1520.00"), placed: Timestamp::now(), customer: link("users/42") })?;
tx.commit()?;

let r = db.read();                                      // lock-free snapshot
let ana   = r.get("users/42")?;                         // Option<Node>: whole object
let owner = r.follow("orders/7/customer")?;             // "join" = one hop
let hit   = r.lookup("users/*/email", "ana@mail.com")?;
let near  = r.nearest("docs/*/embedding", &query, 10)?; // paths and distances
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
    256 MiB. M1.5 replaces the chain with one contiguous run of pages (see
    "Performance plan").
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
    on close, and after recovery. A checkpoint syncs the data file once (see
    "File format") and never the log. An unsynced reset never writes the
    log header slot known to be durable, so a torn header leaves the
    previous one.
  - The log is **two segments**, each a file of its own (`<db>-log` and
    `<db>-log2`; `src/storage/segments.rs`), so commits never wait for a
    checkpoint. A checkpoint **cuts** the log at the last commit: the other
    segment becomes the one commits append to. It then folds the
    transactions up to the cut, and no further, writes the tree, and resets
    the segment before the cut. By default it runs on a thread of the
    store's own; commits go on meanwhile, and their folds skip the tree
    while the checkpoint holds it. While it writes, a commit waits once the
    log has grown to twice the threshold since the cut (**backpressure**),
    so a slow disk cannot let the log, and the overlay, grow without bound.
    The thread holds the store's state, so `Store::open` needs `'static`
    storages. With `Options::background_checkpoints` off, or where threads
    are unavailable, the commit that fills the log cuts it and the next one
    does the rest.
  - Recovery replays the two segments as one chain of consecutive
    transactions from the tree's checkpoint. A sync of a commit after the
    cut first syncs the segment before it, so an acknowledged commit never
    depends on unsynced records before it.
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
  the way in. Iterators and `get` still return whole values. M1.5
  streams such values into contiguous runs of the database file instead,
  written once (see "Performance plan").
  - A blob record is reserved under the log's lock, and its bytes are
    written without it, so a large value does not hold up other commits.
    Later appends skip the reserved space.
  - Recovery skips blob records and checks each blob when it replays the
    transaction that refers to it. A blob that fails its CRC ends the log
    there, like a torn record: a sync covers the blob written before its
    transaction, so that transaction was never synced.
  - A blob is **pinned** from `put` until its transaction commits or is
    dropped, and a cut waits for no pins in the segment it would retire,
    since resetting it would discard the blob: an open transaction holding
    a large value postpones checkpoints, as an open snapshot does. A
    transaction's blobs and its commit record are therefore always in the
    same segment. Blobs of dropped transactions stay in the log
    until the next reset.
  - A reset moves every committed blob, since the checkpoint before it
    copied them into pages, but a transaction from before the checkpoint
    may still read them in the log. The views published between two
    checkpoints share an *era*, each era holding the next, so the era
    before a checkpoint is alive exactly while some view from before it
    is. A segment that may hold blobs is reset only once that era is gone:
    an open transaction postpones the reset, and the next cut, but not the
    checkpoint's write of the file, nor folds. The checkpoint thread looks
    again every 10 ms meanwhile, so closing a transaction signals nothing.
    A segment without blobs is reset at once. A blob read still checks the
    log's generation, one 1 MiB chunk at a time, and fails with `Stale` if
    it changed, which would now mean a bug.
  - The log format is version 2. Version 1 logs are still read, and the
    reset after recovery upgrades them.
- **Range reads stream** in chunks: one leaf's key range at a time from the
  tree, merged with a cursor over the version overlay. Both come from the
  view the transaction took when it began (see MVCC), so an iterator takes
  no lock, never blocks commits, folds or checkpoints, and sees exactly
  its snapshot. The next chunk seeks from where the last one ended. Reverse iteration mirrors it: each chunk ends at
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
    tree's epoch, like a snapshot, until it is dropped.
  - Overlay entries are read in place too: an entry borrows from its
    version. The cursor walks each overlay layer's persistent map and
    holds the nodes it is on.
- **Read path:** pages are read through a pluggable storage layer
  (`src/storage/vfs.rs`) into a cache with CLOCK eviction
  (`src/storage/cache.rs`). Cached nodes are their pages, read in place:
  reading a page validates it and records where each entry starts, and
  readers binary-search the page and copy out only what they return. This
  halved cold point reads and cut cold scans by 40% against decoding every
  page into keys and values (`docs/BENCHMARKS.md`). Prefix-compressed path
  keys, borrowed reads and a lock-free cache come in M1.5.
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
  catches pages written to the wrong place, not just bit rot. Pages are
  copy-on-write, so the old header always points at intact data.
  - A commit writes its pages, a **manifest** of what it wrote (page ids,
    offsets, lengths and XXH3-128 hashes), and the header, then syncs once.
    Opening checks the newest commit against its manifest and, if anything
    is missing, falls back to the commit before it, which was durable
    before this one began. The log, reset only after a checkpoint's commit
    returns, still holds the transactions since. A lost page write leaves
    older contents with a valid CRC, which is why the manifest hashes the
    new ones. Opening then syncs, so the next commit never builds on one
    that is only in the OS cache. This is redb's "1PC+C".
  - The manifest lists only what the commit keeps: pages or units freed
    again before it may be reused at once by the next commit, and a crash
    in that one must not make this one fail its check.
  - `Options::commit_syncs = CommitSyncs::Two` syncs the pages, then the
    header, with no manifest: for untrusted input, since a crash shaped by
    an attacker could in theory forge a non-cryptographic hash.
  - The file format is version 3 (the manifest). Version 2 files are
    refused: the format is not stable before the first release, and the
    other M1.5 format changes will join version 3.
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
  up to the one it started on, however many commit while it is open. It
  takes no lock to do so, and holds nothing back but memory.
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
  - The overlay is immutable, like the tree: a persistent B+tree of
    version chains (`src/storage/pmap.rs`) in a few **layers**, newest
    first. A commit builds a new overlay that shares everything it did not
    change, copying one path. The tree and the overlay are published
    together as one **view** (RocksDB's "super version"), which a
    transaction takes when it begins.
  - Versions older than every open *write* snapshot are **folded** into the
    tree in batches of 4,096 transactions (or 65,536 changes), and fully at
    every checkpoint. A fold freezes the active layer, so commits go on in
    a new one, applies the frozen layers to the tree in one pass, sorted
    and keeping each key's latest change, so each node on the way is
    rebuilt once per fold rather than once per change, and then publishes
    the new tree with the frozen layers trimmed. Recovery replays the log
    the same way. Read snapshots keep their own view, so they hold no fold
    back, and the overlay stays small unless a write transaction is held
    open.
  - The conflict check reads the newest version of each written key from the
    overlay. A write transaction's snapshot is registered until the check is
    done, so the versions it must see cannot be folded away first.
  - Under `Full`, a commit becomes visible to new snapshots only once it is
    durable. A reader therefore never sees, and never builds on, a commit
    that a crash could undo. The other modes make it visible at once.
  - A checkpoint needs every transaction up to its cut folded, so a write
    transaction held open postpones checkpoints and lets the log grow, as
    with SQLite's WAL. `Store::checkpoint` returns `false` when that
    happens. Closing it wakes the checkpoint thread. Read snapshots
    postpone only the log's reset, and only when it holds large values (see
    "Large values").
- **Readers never wait.** Commits, folds and checkpoints build the new tree
  and overlay beside the published ones, under locks only writers take, and
  then publish them by swapping one `Arc`. A transaction takes the view
  under a read lock held for a moment, and then reads it with no lock
  held. The one wait left is the page cache's lock (see "Performance
  plan").
  - A transaction reads its view at the latest visible transaction, or at
    the view's newest one if a later commit is visible but not in its view.
    Folds move only visible transactions into the tree, so the snapshot is
    never older than the view's tree.
  - Readers never free a view. A replaced view goes to a retired list that
    writers empty once no one else holds it. Otherwise a reader dropping
    the last reference would pay to free every node the new view no longer
    shares (tens of milliseconds after a large fold).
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

## Performance plan (M1.5)

A design review on 2026-12-20 measured where each benchmark spends its time
(`docs/BENCHMARKS.md`, "Where the time goes", which also has the expected
result per row under "Targets"). These changes address it. Each keeps every
guarantee above: checksums verified on every read, copy-on-write, crash
consistency, and no mmap. The changes to the file format ship together, as
one version bump.

- **Syncs dominate writes.** A checkpoint synced four times: the log before
  it started, the data pages, the header, and the log after its reset. Only
  the middle two order anything. Recovery skips log records the tree
  already holds, and records left from before a reset fail the new salt,
  so the first and last syncs protected nothing. Dropping them was the
  first step (done). Then:
  - **One sync, with a checksum-verified commit (done).** The pages, a manifest of
    their ids and 128-bit hashes, and the header are written and synced
    once. After an unclean shutdown, opening verifies the manifest's pages;
    if any fails, it uses the other header slot instead, whose pages
    copy-on-write never overwrote. The log is reset only after the sync, so
    the records since that older checkpoint are still there to replay. A page that missed its write still holds
    older contents with a valid CRC, so the manifest must carry each page's
    new hash. redb commits this way by default ("1PC+C"). The two-sync
    commit stays as an option for untrusted input, since a non-cryptographic
    hash could in theory be forged by an attacker who controls crashes.
  - Checkpoint pages are written one run of consecutive pages per call,
    not one page per call (done).
  - Checkpoints run in the background, on a second log segment, so
    commits never wait for one. Writers slow down if checkpoints fall
    behind (done).
- **Large values are written twice and read a page at a time.** Today a
  value goes to the log, then to overflow pages at the checkpoint, and
  overwriting it first reads its old chain to find its pages. The plan is
  **extents**: a large value takes a contiguous run of free pages in the
  database file and is streamed there when it is put. The log record and
  the tree keep the run, the length and a checksum.
  - The run's pages are free in the last checkpoint, so a crash before the
    commit is durable leaves only free space. Recovery claims the run when
    it replays the record, once the value's checksum matches; a run that
    fails ends the log there, as a torn blob does today.
  - A durable commit that carries a large value syncs the data file before
    the log: a plain `fsync`, then the log's full flush, which on macOS is
    still one drive flush.
  - Reads are one call into the caller's buffer, freeing needs no read, and
    values never move, so log resets no longer wait for readers of large
    values. Tails under a page can stay in units.
- **Commits copied each key about four times,** through three maps: the
  write set, the overlay, and the fold. Now (done) the write set moves into
  the overlay, sorted write sets build or merge it in one pass, folds walk
  it in key order, and a fold also runs once the overlay holds
  `FOLD_CHANGES` changes. The fold's copy into the tree remains: readers
  may still hold the versions it folds.
- **Reads copied and locked too much.** Allocating and freeing the returned
  keys and values took about half of a hot scan on macOS, a point read
  took about seven lock operations, and scans copied recent keys out of
  the overlay under its lock.
  - **Borrowed reads (done).** `get` returns `Bytes` and iterators yield
    `Entry` pairs, which deref to `&[u8]` and hold the `Arc` of the node
    they come from, a cached page or a node in memory: nothing is copied
    unless the caller copies it. An entry's key and value share one
    reference. Large values are still copies. On Linux the reference count
    costs about what glibc takes to allocate and copy a 16-byte key and a
    100-byte value, so scans of such small pairs got 16% slower (6.05 →
    7.01 µs per 100, pinned to performance cores), while with 1,000-byte
    values a scan is 37% faster than copying. M2's API builds on this, and
    vector search needs it.
  - **An immutable overlay (done).** A persistent B+tree of version chains
    in layers, frozen at each fold, which transactions read in the view
    they took (see MVCC). Overlay reads borrow from their version.
    Readers stop holding back folds and checkpoints: they keep their old
    view, whose pages wait in limbo. Write transactions still hold folds
    back, because their conflict checks need the versions newer than their
    snapshot. Folds now take 4,096 transactions at a time: readers no
    longer wait on them, and larger batches cost less per commit. Not done
    yet: iterators keeping their root-to-leaf path from leaf to leaf.
  - The page cache is sharded or lock-free. With the view, a point read
    takes one read lock for a moment, then the cache's lock once per level.
- **Memory has no bound under a long transaction.** A reader keeps its
  view: the overlay and tree nodes it shares, and pages in limbo. A writer
  also holds back folds. Limits slow writers down or return an error, and
  metrics report the overlay, the log, pinned blobs and checkpoint times.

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

The performance plan borrows proven techniques: redb's one-sync commit
verified by checksums ("1PC+C"), and the immutable memtables and "super
version" through which RocksDB readers see a consistent state without
locks. For vectors, libSQL shows that a graph index (LM-DiskANN) can live
in B-tree tables, and sqlite-vec that brute force over compact codes goes a
long way for embedded use.

## Risks

- SQLite is extremely well optimized. Beating it takes careful benchmarking,
  not just good architecture. `benches/compare.rs` runs the same workloads
  on RingDB, SQLite and redb; see `docs/BENCHMARKS.md`.
- Correctness is the long tail. Crash recovery and concurrent writes need
  simulation and fuzz testing from day one. Most of the performance plan
  changes recovery or concurrency, so each item ships with its crash sweep,
  and deterministic simulation moved up to M1.5.
- Comparisons must be at equal safety. SQLite with `synchronous=OFF` syncs
  nothing and can corrupt its file on power loss; RingDB without syncs
  cannot. The benchmark to beat for that mode is SQLite's `NORMAL`.

## Open questions

- Page size (4 KiB vs 16 KiB) and the size of the Bε-tree node buffers.
  M1.5 settles the page size by measurement, once keys are prefix-compressed.
- With extents, whether values between 1/4 page and `blob_threshold` are also
  streamed to their run at put time, or still go through memory.
- The vector index's parameters: how many clusters, how many a query scans,
  how many candidates it re-ranks, and when to retrain.
- How a link behaves when its target is deleted: reject the delete, cascade it,
  or leave a dangling link. Whichever is chosen needs backlinks (see MVCC).
- Can a path hold a value and also have children (`users/42 = 5` next to
  `users/42/name`)? Forbidding it keeps `get` unambiguous, but every `put`
  must then check its ancestors (point reads) and its subtree (one seek).
- Does `put` of an object at `users/42` replace the whole subtree or merge
  into it? Replace matches "the object is this value", and merge is cheaper.
- How values of different types sort in an index (for example `Int(2)`
  against `Float(1.5)`), and where NaN goes.
