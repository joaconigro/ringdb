use crate::decimal::Decimal;
use crate::error::{Error, Result};
use crate::geo::Point;
use crate::path::Path;
use crate::time::{Date, Timestamp};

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
    /// An instant, in microseconds since the Unix epoch (UTC).
    Timestamp(Timestamp),
    /// A calendar day with no time zone.
    Date(Date),
    /// An exact decimal number, for money and similar quantities.
    Decimal(Decimal),
    /// A latitude/longitude pair.
    Point(Point),
}

impl From<Timestamp> for Value {
    fn from(v: Timestamp) -> Self {
        Value::Timestamp(v)
    }
}

impl From<Date> for Value {
    fn from(v: Date) -> Self {
        Value::Date(v)
    }
}

impl From<Decimal> for Value {
    fn from(v: Decimal) -> Self {
        Value::Decimal(v)
    }
}

impl From<Point> for Value {
    fn from(v: Point) -> Self {
        Value::Point(v)
    }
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
const TAG_TIMESTAMP: u8 = 8; // i64
const TAG_DATE: u8 = 9; // i32
const TAG_DECIMAL: u8 = 10; // scale: u8, mantissa: i128
const TAG_POINT: u8 = 11; // lat: f64, lon: f64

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
            Value::Timestamp(t) => with_tag(TAG_TIMESTAMP, &t.as_micros().to_le_bytes()),
            Value::Date(d) => with_tag(TAG_DATE, &d.as_days().to_le_bytes()),
            Value::Decimal(d) => {
                let mut out = vec![TAG_DECIMAL, d.scale()];
                out.extend_from_slice(&d.mantissa().to_le_bytes());
                out
            }
            Value::Point(p) => {
                let mut out = vec![TAG_POINT];
                out.extend_from_slice(&p.lat().to_bits().to_le_bytes());
                out.extend_from_slice(&p.lon().to_bits().to_le_bytes());
                out
            }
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
            TAG_TIMESTAMP => {
                Value::Timestamp(Timestamp::from_micros(i64::from_le_bytes(fixed8()?)))
            }
            TAG_DATE => {
                let days: [u8; 4] = payload.try_into().map_err(|_| Error::InvalidValue)?;
                Value::Date(Date::from_days(i32::from_le_bytes(days)))
            }
            TAG_DECIMAL => {
                let (&scale, mantissa) = payload.split_first().ok_or(Error::InvalidValue)?;
                let mantissa: [u8; 16] = mantissa.try_into().map_err(|_| Error::InvalidValue)?;
                Value::Decimal(
                    Decimal::new(i128::from_le_bytes(mantissa), scale)
                        .map_err(|_| Error::InvalidValue)?,
                )
            }
            TAG_POINT => {
                let coords: [u8; 16] = payload.try_into().map_err(|_| Error::InvalidValue)?;
                let at = |i: usize| {
                    f64::from_bits(u64::from_le_bytes(coords[i..i + 8].try_into().unwrap()))
                };
                Value::Point(Point::new(at(0), at(8)).map_err(|_| Error::InvalidValue)?)
            }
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
            Value::Timestamp(Timestamp::from_micros(-1)),
            Value::Timestamp(Timestamp::from_micros(1_710_498_600_000_250)),
            Value::Date(Date::from_ymd(2024, 3, 15).unwrap()),
            Value::Decimal("-1520.00".parse().unwrap()),
            Value::Decimal(Decimal::new(i128::MIN, 38).unwrap()),
            Value::Point(Point::new(-24.7859, -65.4117).unwrap()),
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
            &[TAG_DATE, 1, 2, 3],
            &[TAG_TIMESTAMP, 1],
            &[TAG_DECIMAL, 2],
        ] {
            assert!(Value::decode(bad).is_err(), "{bad:?} should be rejected");
        }
        let decimal = |scale: u8| [&[TAG_DECIMAL, scale][..], &[0; 16]].concat();
        assert!(Value::decode(&decimal(38)).is_ok());
        assert!(Value::decode(&decimal(39)).is_err(), "scale above 38");
        let point = |lat: f64, lon: f64| {
            [
                &[TAG_POINT][..],
                &lat.to_bits().to_le_bytes(),
                &lon.to_bits().to_le_bytes(),
            ]
            .concat()
        };
        assert!(Value::decode(&point(0.0, 0.0)).is_ok());
        assert!(
            Value::decode(&point(91.0, 0.0)).is_err(),
            "latitude out of range"
        );
        assert!(Value::decode(&point(f64::NAN, 0.0)).is_err(), "NaN");
    }
}
