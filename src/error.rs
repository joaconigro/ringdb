use std::{fmt, io};

/// Errors returned by RingDB.
///
/// Not `Clone`/`Eq`: it wraps [`io::Error`], which is neither.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// A path or pattern string is malformed.
    InvalidPath { input: String, reason: &'static str },
    /// An encoded key could not be decoded.
    InvalidKey,
    /// An encoded value could not be decoded.
    InvalidValue,
    /// An I/O error from the underlying storage.
    Io(io::Error),
    /// The database file is already open (locked) by another handle or process.
    Locked,
    /// The file is not a RingDB database (no valid header was found).
    NotADatabase,
    /// The file was written by a format version this build cannot read.
    UnsupportedVersion(u32),
    /// On-disk data failed validation, for example a checksum mismatch.
    Corrupt(String),
    /// An argument was out of range, such as an unsupported page size.
    InvalidArgument(&'static str),
    /// A transaction that committed after this one's snapshot wrote one of
    /// the same keys. Nothing was written; retry on a new snapshot.
    Conflict,
    /// An earlier write or sync failed, so the in-memory state can no longer
    /// be trusted to match the disk. Reopen the database to recover.
    Poisoned,
    /// A large value was read from where it was before a checkpoint moved
    /// it. The store catches this and reads the value again from its new
    /// place, so its public methods never return it.
    Stale,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidPath { input, reason } => write!(f, "invalid path {input:?}: {reason}"),
            Error::InvalidKey => write!(f, "invalid encoded key"),
            Error::InvalidValue => write!(f, "invalid encoded value"),
            Error::Io(e) => write!(f, "I/O error: {e}"),
            Error::Locked => write!(f, "database is locked by another handle"),
            Error::NotADatabase => write!(f, "file is not a RingDB database"),
            Error::UnsupportedVersion(v) => write!(f, "unsupported file format version {v}"),
            Error::Corrupt(what) => write!(f, "database is corrupt: {what}"),
            Error::InvalidArgument(what) => write!(f, "invalid argument: {what}"),
            Error::Conflict => write!(f, "write conflict with a concurrent transaction; retry"),
            Error::Poisoned => write!(f, "an earlier I/O failure poisoned this handle; reopen it"),
            Error::Stale => write!(f, "a large value moved while it was read; read it again"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Error::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;
