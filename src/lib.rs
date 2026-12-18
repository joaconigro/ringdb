//! pathdb: an embedded, single-file database where everything is a path.
//!
//! See `docs/DESIGN.md` for the architecture.

pub mod decimal;
pub mod error;
pub mod geo;
pub mod path;
pub mod storage;
pub mod time;
pub mod value;

pub use decimal::Decimal;
pub use error::{Error, Result};
pub use geo::Point;
pub use path::{Path, Pattern, PatternSegment, Segment};
pub use time::{Date, Timestamp};
pub use value::Value;
