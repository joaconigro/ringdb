//! Byte-level storage backends.
//!
//! Everything above this layer reads and writes through [`Storage`], so the
//! same code runs on a real file, in memory (tests, `in-memory` durability,
//! browsers), and later on fault-injecting backends for crash testing.

use std::fs::{File, OpenOptions, TryLockError};
use std::path::Path as FsPath;
use std::sync::Mutex;

use crate::error::{Error, Result};

/// A random-access byte store. Implementations must be safe to share between
/// threads: reads may run concurrently with each other.
pub trait Storage: Send + Sync {
    /// Fills `buf` from `offset`. Reading past the end is an error.
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()>;
    /// Writes all of `buf` at `offset`, growing the store if needed.
    fn write_at(&self, offset: u64, buf: &[u8]) -> Result<()>;
    /// The current size in bytes.
    fn size(&self) -> Result<u64>;
    /// Truncates or zero-extends the store to `len` bytes.
    fn set_size(&self, len: u64) -> Result<()>;
    /// Makes every completed write durable.
    fn sync(&self) -> Result<()>;
}

macro_rules! forward_storage {
    ($($ty:ty),*) => {$(
        impl<T: Storage + ?Sized> Storage for $ty {
            fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
                (**self).read_at(offset, buf)
            }
            fn write_at(&self, offset: u64, buf: &[u8]) -> Result<()> {
                (**self).write_at(offset, buf)
            }
            fn size(&self) -> Result<u64> {
                (**self).size()
            }
            fn set_size(&self, len: u64) -> Result<()> {
                (**self).set_size(len)
            }
            fn sync(&self) -> Result<()> {
                (**self).sync()
            }
        }
    )*};
}

// Shared handles are storage too, so a test can keep a reference to a store
// it gave away, and several components can share one store.
forward_storage!(&T, std::sync::Arc<T>, Box<T>);

/// A store held entirely in memory. Nothing survives the process.
#[derive(Debug, Default)]
pub struct MemStorage {
    data: Mutex<Vec<u8>>,
}

impl MemStorage {
    pub fn new() -> Self {
        Self::default()
    }

    /// A copy of the current contents, for tests and snapshots.
    pub fn to_vec(&self) -> Vec<u8> {
        self.data.lock().expect("poisoned").clone()
    }

    /// A store with the given initial contents.
    pub fn from_vec(data: Vec<u8>) -> Self {
        MemStorage {
            data: Mutex::new(data),
        }
    }
}

fn range(offset: u64, len: usize) -> Result<std::ops::Range<usize>> {
    let start = usize::try_from(offset).map_err(|_| Error::InvalidArgument("offset too large"))?;
    let end = start
        .checked_add(len)
        .ok_or(Error::InvalidArgument("offset too large"))?;
    Ok(start..end)
}

impl Storage for MemStorage {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let data = self.data.lock().expect("poisoned");
        let r = range(offset, buf.len())?;
        let src = data.get(r).ok_or_else(|| {
            Error::Io(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "read past end",
            ))
        })?;
        buf.copy_from_slice(src);
        Ok(())
    }

    fn write_at(&self, offset: u64, buf: &[u8]) -> Result<()> {
        let mut data = self.data.lock().expect("poisoned");
        let r = range(offset, buf.len())?;
        if data.len() < r.end {
            data.resize(r.end, 0);
        }
        data[r].copy_from_slice(buf);
        Ok(())
    }

    fn size(&self) -> Result<u64> {
        Ok(self.data.lock().expect("poisoned").len() as u64)
    }

    fn set_size(&self, len: u64) -> Result<()> {
        let len = usize::try_from(len).map_err(|_| Error::InvalidArgument("length too large"))?;
        self.data.lock().expect("poisoned").resize(len, 0);
        Ok(())
    }

    fn sync(&self) -> Result<()> {
        Ok(())
    }
}

/// A store backed by a file on disk, held under an exclusive advisory lock
/// for as long as it is open, so two handles cannot corrupt the same file.
/// (Shared multi-process access is roadmap M4.)
#[derive(Debug)]
pub struct FileStorage {
    file: File,
}

impl FileStorage {
    /// Opens or creates the file at `path` and locks it exclusively.
    /// Fails with [`Error::Locked`] if another handle holds the lock.
    pub fn open(path: impl AsRef<FsPath>) -> Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;
        match file.try_lock() {
            Ok(()) => Ok(FileStorage { file }),
            Err(TryLockError::WouldBlock) => Err(Error::Locked),
            Err(TryLockError::Error(e)) => Err(Error::Io(e)),
        }
    }
}

#[cfg(unix)]
impl Storage for FileStorage {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        use std::os::unix::fs::FileExt;
        Ok(self.file.read_exact_at(buf, offset)?)
    }

    fn write_at(&self, offset: u64, buf: &[u8]) -> Result<()> {
        use std::os::unix::fs::FileExt;
        Ok(self.file.write_all_at(buf, offset)?)
    }

    fn size(&self) -> Result<u64> {
        Ok(self.file.metadata()?.len())
    }

    fn set_size(&self, len: u64) -> Result<()> {
        Ok(self.file.set_len(len)?)
    }

    fn sync(&self) -> Result<()> {
        Ok(self.file.sync_data()?)
    }
}

#[cfg(windows)]
impl Storage for FileStorage {
    fn read_at(&self, mut offset: u64, mut buf: &mut [u8]) -> Result<()> {
        use std::os::windows::fs::FileExt;
        while !buf.is_empty() {
            match self.file.seek_read(buf, offset)? {
                0 => {
                    return Err(Error::Io(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "read past end",
                    )));
                }
                n => {
                    buf = &mut buf[n..];
                    offset += n as u64;
                }
            }
        }
        Ok(())
    }

    fn write_at(&self, mut offset: u64, mut buf: &[u8]) -> Result<()> {
        use std::os::windows::fs::FileExt;
        while !buf.is_empty() {
            let n = self.file.seek_write(buf, offset)?;
            buf = &buf[n..];
            offset += n as u64;
        }
        Ok(())
    }

    fn size(&self) -> Result<u64> {
        Ok(self.file.metadata()?.len())
    }

    fn set_size(&self, len: u64) -> Result<()> {
        Ok(self.file.set_len(len)?)
    }

    fn sync(&self) -> Result<()> {
        Ok(self.file.sync_data()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exercise(s: &dyn Storage) {
        assert_eq!(s.size().unwrap(), 0);
        s.write_at(4, b"abcd").unwrap();
        assert_eq!(s.size().unwrap(), 8);
        let mut buf = [0xAA; 8];
        s.read_at(0, &mut buf).unwrap();
        assert_eq!(&buf, b"\0\0\0\0abcd");
        assert!(
            s.read_at(6, &mut [0; 4]).is_err(),
            "reads past the end fail"
        );
        s.set_size(2).unwrap();
        assert_eq!(s.size().unwrap(), 2);
        s.sync().unwrap();
    }

    #[test]
    fn mem_storage() {
        exercise(&MemStorage::new());
    }

    #[test]
    fn file_storage_and_lock() {
        let dir = std::env::temp_dir().join(format!("pathdb-vfs-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.pdb");
        let _ = std::fs::remove_file(&path);

        let s = FileStorage::open(&path).unwrap();
        assert!(matches!(FileStorage::open(&path), Err(Error::Locked)));
        exercise(&s);
        drop(s);
        FileStorage::open(&path).expect("lock is released on drop");

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
