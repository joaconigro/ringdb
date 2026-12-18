//! Exact decimal numbers, for money and other quantities that binary floats
//! cannot represent (`0.1 + 0.2 != 0.3` in `f64`).

use std::fmt;
use std::str::FromStr;

use crate::error::{Error, Result};

/// A decimal number: `mantissa × 10^-scale`, so `1520.00` is mantissa
/// `152000` with scale 2.
///
/// The scale is kept as written, like SQL's `NUMERIC`: `1.50` and `1.5` are
/// different values with the same magnitude, and `==` tells them apart.
/// Comparing by magnitude, which index order needs, comes with the sortable
/// value encoding (roadmap M2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Decimal {
    mantissa: i128,
    scale: u8,
}

impl Decimal {
    /// The most digits after the decimal point: an `i128` holds 38 digits.
    pub const MAX_SCALE: u8 = 38;

    pub fn new(mantissa: i128, scale: u8) -> Result<Self> {
        if scale > Self::MAX_SCALE {
            return Err(Error::InvalidArgument("decimal scale above 38"));
        }
        Ok(Decimal { mantissa, scale })
    }

    pub const fn mantissa(self) -> i128 {
        self.mantissa
    }

    pub const fn scale(self) -> u8 {
        self.scale
    }
}

/// Parses `-1520.00`, `0.5`, `+3`: an optional sign, digits, and an optional
/// fraction. No exponents, no grouping separators.
impl FromStr for Decimal {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        let bad = || Error::InvalidArgument("not a decimal number");
        let (negative, digits) = match s.as_bytes().first() {
            Some(b'-') => (true, &s[1..]),
            Some(b'+') => (false, &s[1..]),
            _ => (false, s),
        };
        let (whole, fraction) = digits.split_once('.').unwrap_or((digits, ""));
        let all_digits = |part: &str| part.bytes().all(|b| b.is_ascii_digit());
        if whole.is_empty() || !all_digits(whole) || !all_digits(fraction) || digits.ends_with('.')
        {
            return Err(bad());
        }
        let scale = u8::try_from(fraction.len()).map_err(|_| bad())?;
        // Accumulate negatively: i128::MIN has no positive counterpart.
        let mut mantissa: i128 = 0;
        for b in whole.bytes().chain(fraction.bytes()) {
            mantissa = mantissa
                .checked_mul(10)
                .and_then(|m| m.checked_sub((b - b'0') as i128))
                .ok_or(Error::InvalidArgument("decimal out of range"))?;
        }
        if !negative {
            mantissa = mantissa
                .checked_neg()
                .ok_or(Error::InvalidArgument("decimal out of range"))?;
        }
        Decimal::new(mantissa, scale)
    }
}

impl fmt::Display for Decimal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let digits = self.mantissa.unsigned_abs().to_string();
        let scale = self.scale as usize;
        let digits = format!("{digits:0>width$}", width = scale + 1);
        let (whole, fraction) = digits.split_at(digits.len() - scale);
        if self.mantissa < 0 {
            f.write_str("-")?;
        }
        f.write_str(whole)?;
        if scale > 0 {
            write!(f, ".{fraction}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn d(s: &str) -> Decimal {
        s.parse().unwrap()
    }

    #[test]
    fn parse_and_display() {
        for (text, mantissa, scale) in [
            ("1520.00", 152_000, 2),
            ("-0.5", -5, 1),
            ("0.05", 5, 2),
            ("7", 7, 0),
            ("-0.00", 0, 2),
        ] {
            assert_eq!(d(text), Decimal::new(mantissa, scale).unwrap(), "{text}");
        }
        assert_eq!(d("+3").to_string(), "3");
        assert_eq!(d("0.05").to_string(), "0.05");
        assert_eq!(d("-1520.00").to_string(), "-1520.00");
        assert_ne!(d("1.50"), d("1.5"), "the scale is part of the value");
        let min = Decimal::new(i128::MIN, 38).unwrap();
        assert_eq!(d(&min.to_string()), min, "the extreme value round-trips");
        for bad in ["", "-", ".5", "5.", "1e3", "1,000", "1.2.3", "--1", " 1"] {
            assert!(bad.parse::<Decimal>().is_err(), "{bad:?}");
        }
        assert!(
            "170141183460469231731687303715884105728"
                .parse::<Decimal>()
                .is_err()
        );
        assert!(Decimal::new(1, 39).is_err());
    }

    proptest! {
        #[test]
        fn text_round_trips(mantissa in any::<i128>(), scale in 0u8..=38) {
            let x = Decimal::new(mantissa, scale).unwrap();
            prop_assert_eq!(x.to_string().parse::<Decimal>().unwrap(), x);
        }
    }
}
