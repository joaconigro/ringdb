//! Large values passed around by reference instead of by copy.
//!
//! A value goes through several layers between a `put` and its overflow
//! pages: the write transaction, the log record, the version overlay, and
//! the tree's changed nodes until a checkpoint. Copying a 100 MB value into
//! each would hold it in memory several times. Instead, a large value is
//! written once, into the log, as soon as it is put (see
//! [`crate::storage::log`]), and every layer after that holds a [`Blob`]: a
//! shared handle that reads the bytes from wherever they are on demand.
//!
//! [`Data`] is what the layers pass around: small values inline, large ones
//! as blobs.

use std::fmt;
use std::sync::Arc;

use crate::error::Result;

/// Where a [`Blob`]'s bytes come from.
pub trait BlobSource: Send + Sync + 'static {
    /// The value's length in bytes.
    fn len(&self) -> u64;

    /// True for an empty value.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Fills `buf` with the bytes from `offset`. Reading past the end is an
    /// error. May fail with [`crate::Error::Stale`] if the bytes have moved
    /// (see [`crate::storage::log`]); the caller then finds the value again.
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()>;

    /// The CRC32 of the whole value, if the source knows it. A full read
    /// is checked against it.
    fn checksum(&self) -> Option<u32> {
        None
    }

    /// Where the value is in a log, for a blob the log wrote. The log
    /// records its own blobs by reference.
    fn log_ref(&self) -> Option<crate::storage::log::LogRef> {
        None
    }

    /// For downcasting.
    fn as_any(&self) -> &dyn std::any::Any;
}

impl BlobSource for Vec<u8> {
    fn len(&self) -> u64 {
        self.as_slice().len() as u64
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let start = usize::try_from(offset)
            .ok()
            .filter(|&s| s <= self.as_slice().len());
        match start.and_then(|s| self.get(s..s + buf.len())) {
            Some(bytes) => {
                buf.copy_from_slice(bytes);
                Ok(())
            }
            None => Err(crate::Error::InvalidArgument(
                "read past the end of a value",
            )),
        }
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// A shared handle to a value's bytes. Cloning it is cheap.
#[derive(Clone)]
pub struct Blob(Arc<dyn BlobSource>);

/// Bytes read per call when a blob is read whole, so a reader never holds
/// a lock for long (see [`crate::storage::log`]).
pub const READ_CHUNK: usize = 1 << 20;

impl Blob {
    pub fn new(source: impl BlobSource) -> Self {
        Blob(Arc::new(source))
    }

    /// A blob of bytes held in memory.
    pub fn from_vec(bytes: Vec<u8>) -> Self {
        Blob::new(bytes)
    }

    pub fn len(&self) -> u64 {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        self.0.read_at(offset, buf)
    }

    pub fn checksum(&self) -> Option<u32> {
        self.0.checksum()
    }

    pub fn source(&self) -> &dyn BlobSource {
        &*self.0
    }

    /// Reads the whole value, in chunks, and checks it against the source's
    /// checksum if it has one.
    pub fn to_vec(&self) -> Result<Vec<u8>> {
        if let Some(bytes) = self.0.as_any().downcast_ref::<Vec<u8>>() {
            return Ok(bytes.clone());
        }
        let len = usize::try_from(self.len())
            .map_err(|_| crate::Error::InvalidArgument("value too large for memory"))?;
        let mut out = vec![0u8; len];
        for (i, chunk) in out.chunks_mut(READ_CHUNK).enumerate() {
            self.read_at((i * READ_CHUNK) as u64, chunk)?;
        }
        if let Some(crc) = self.checksum()
            && crc32fast::hash(&out) != crc
        {
            return Err(crate::Error::Corrupt(
                "checksum mismatch in a large value".into(),
            ));
        }
        Ok(out)
    }
}

impl PartialEq for Blob {
    /// Two handles are equal if they share a source.
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for Blob {}

impl fmt::Debug for Blob {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Blob({} bytes)", self.len())
    }
}

/// A value as the storage layers pass it around.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Data {
    /// Bytes held in memory.
    Inline(Vec<u8>),
    /// A large value, read on demand.
    Blob(Blob),
}

impl Data {
    pub fn len(&self) -> u64 {
        match self {
            Data::Inline(v) => v.len() as u64,
            Data::Blob(b) => b.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The whole value, read into memory.
    pub fn to_vec(&self) -> Result<Vec<u8>> {
        match self {
            Data::Inline(v) => Ok(v.clone()),
            Data::Blob(b) => b.to_vec(),
        }
    }

    /// Like [`Data::to_vec`], without copying inline bytes.
    pub fn into_vec(self) -> Result<Vec<u8>> {
        match self {
            Data::Inline(v) => Ok(v),
            Data::Blob(b) => b.to_vec(),
        }
    }
}

impl From<Vec<u8>> for Data {
    fn from(v: Vec<u8>) -> Self {
        Data::Inline(v)
    }
}

impl From<&[u8]> for Data {
    fn from(v: &[u8]) -> Self {
        Data::Inline(v.to_vec())
    }
}

impl From<Blob> for Data {
    fn from(b: Blob) -> Self {
        Data::Blob(b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vec_blobs_read_and_compare_by_identity() {
        let b = Blob::from_vec(b"hello".to_vec());
        let mut buf = [0u8; 3];
        b.read_at(1, &mut buf).unwrap();
        assert_eq!(&buf, b"ell");
        assert!(b.read_at(3, &mut buf).is_err());
        assert!(b.read_at(u64::MAX, &mut buf).is_err());
        assert_eq!(b.to_vec().unwrap(), b"hello");
        assert_eq!(b, b.clone());
        assert_ne!(b, Blob::from_vec(b"hello".to_vec()));
    }

    struct Checked(Vec<u8>, u32);

    impl BlobSource for Checked {
        fn len(&self) -> u64 {
            self.0.len() as u64
        }
        fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
            self.0.read_at(offset, buf)
        }
        fn checksum(&self) -> Option<u32> {
            Some(self.1)
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[test]
    fn full_reads_check_the_checksum() {
        let bytes: Vec<u8> = (0..3 * READ_CHUNK + 5).map(|i| i as u8).collect();
        let crc = crc32fast::hash(&bytes);
        assert_eq!(
            Blob::new(Checked(bytes.clone(), crc)).to_vec().unwrap(),
            bytes
        );
        assert!(matches!(
            Blob::new(Checked(bytes, crc ^ 1)).to_vec(),
            Err(crate::Error::Corrupt(_))
        ));
    }
}
