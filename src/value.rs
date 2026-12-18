use crate::error::{Error, Result};
use crate::path::Path;

/// A value stored at a leaf path.
///
/// Objects are not a stored type: writing an object stores one key per leaf,
/// and reading a path reassembles its descendants.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Bytes(Vec<u8>),
    /// A typed reference to another path. Following it is the "join".
    Link(Path),
}

impl From<bool> for Value {
    fn from(v: bool) -> Self {
        Value::Bool(v)
    }
}

impl From<i64> for Value {
    fn from(v: i64) -> Self {
        Value::Int(v)
    }
}

impl From<f64> for Value {
    fn from(v: f64) -> Self {
        Value::Float(v)
    }
}

impl From<&str> for Value {
    fn from(v: &str) -> Self {
        Value::String(v.to_owned())
    }
}

impl From<String> for Value {
    fn from(v: String) -> Self {
        Value::String(v)
    }
}

impl From<Vec<u8>> for Value {
    fn from(v: Vec<u8>) -> Self {
        Value::Bytes(v)
    }
}

impl From<Path> for Value {
    fn from(v: Path) -> Self {
        Value::Link(v)
    }
}

// Storage encoding: one tag byte, then the payload. This format is compact
// but NOT order-preserving; indexes need a separate sortable encoding (M2).
const TAG_NULL: u8 = 0;
const TAG_FALSE: u8 = 1;
const TAG_TRUE: u8 = 2;
const TAG_INT: u8 = 3;
const TAG_FLOAT: u8 = 4;
const TAG_STRING: u8 = 5;
const TAG_BYTES: u8 = 6;
const TAG_LINK: u8 = 7;

impl Value {
    /// Encodes the value as bytes for storage.
    pub fn encode(&self) -> Vec<u8> {
        let with_tag = |tag: u8, payload: &[u8]| {
            let mut out = Vec::with_capacity(1 + payload.len());
            out.push(tag);
            out.extend_from_slice(payload);
            out
        };
        match self {
            Value::Null => vec![TAG_NULL],
            Value::Bool(false) => vec![TAG_FALSE],
            Value::Bool(true) => vec![TAG_TRUE],
            Value::Int(i) => with_tag(TAG_INT, &i.to_le_bytes()),
            Value::Float(f) => with_tag(TAG_FLOAT, &f.to_bits().to_le_bytes()),
            Value::String(s) => with_tag(TAG_STRING, s.as_bytes()),
            Value::Bytes(b) => with_tag(TAG_BYTES, b),
            Value::Link(p) => with_tag(TAG_LINK, &p.encode()),
        }
    }

    /// Decodes bytes produced by [`Value::encode`].
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let (&tag, payload) = bytes.split_first().ok_or(Error::InvalidValue)?;
        let fixed8 = || -> Result<[u8; 8]> { payload.try_into().map_err(|_| Error::InvalidValue) };
        let empty = || {
            if payload.is_empty() {
                Ok(())
            } else {
                Err(Error::InvalidValue)
            }
        };
        Ok(match tag {
            TAG_NULL => empty().map(|_| Value::Null)?,
            TAG_FALSE => empty().map(|_| Value::Bool(false))?,
            TAG_TRUE => empty().map(|_| Value::Bool(true))?,
            TAG_INT => Value::Int(i64::from_le_bytes(fixed8()?)),
            TAG_FLOAT => Value::Float(f64::from_bits(u64::from_le_bytes(fixed8()?))),
            TAG_STRING => {
                Value::String(String::from_utf8(payload.to_vec()).map_err(|_| Error::InvalidValue)?)
            }
            TAG_BYTES => Value::Bytes(payload.to_vec()),
            TAG_LINK => Value::Link(Path::decode(payload).map_err(|_| Error::InvalidValue)?),
            _ => return Err(Error::InvalidValue),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoding_round_trips() {
        let values = [
            Value::Null,
            Value::Bool(false),
            Value::Bool(true),
            Value::Int(i64::MIN),
            Value::Int(-1),
            Value::Float(1520.0),
            Value::Float(-0.0),
            Value::String("Ana".into()),
            Value::String(String::new()),
            Value::Bytes(vec![0, 1, 255]),
            Value::Link(Path::parse("users/42").unwrap()),
        ];
        for v in values {
            assert_eq!(Value::decode(&v.encode()).unwrap(), v);
        }
        // NaN != NaN, so compare the bits.
        let nan = Value::decode(&Value::Float(f64::NAN).encode()).unwrap();
        assert!(matches!(nan, Value::Float(f) if f.is_nan()));
    }

    #[test]
    fn decode_rejects_garbage() {
        for bad in [
            &b""[..],
            &[TAG_NULL, 0],
            &[TAG_INT, 1, 2],
            &[TAG_STRING, 0xFF],
            &[TAG_LINK],
            &[99],
        ] {
            assert!(Value::decode(bad).is_err(), "{bad:?} should be rejected");
        }
    }
}
