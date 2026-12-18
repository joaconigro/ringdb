//! pathdb: an embedded, single-file database where everything is a path.
//!
//! See `docs/DESIGN.md` for the architecture.

pub mod error;
pub mod path;
pub mod storage;
pub mod value;

pub use error::{Error, Result};
pub use path::{Path, Pattern};
pub use value::Value;
