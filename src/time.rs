//! Dates and timestamps.
//!
//! - [`Timestamp`]: an instant, as microseconds since 1970-01-01T00:00:00Z.
//!   An `i64` of microseconds covers about ±292,000 years. Nanoseconds would
//!   only reach 1678 to 2262.
//! - [`Date`]: a calendar day, as days since 1970-01-01. It has no time zone,
//!   so a birthday stored as a `Date` is the same day everywhere. As a
//!   timestamp, it would move a day in some time zones.
//!
//! Both use the proleptic Gregorian calendar and sort chronologically.

use std::fmt;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::error::{Error, Result};

const MICROS_PER_SEC: i64 = 1_000_000;
const MICROS_PER_DAY: i64 = 86_400 * MICROS_PER_SEC;

/// An instant in time: microseconds since the Unix epoch, in UTC.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Timestamp(i64);

impl Timestamp {
    pub const UNIX_EPOCH: Timestamp = Timestamp(0);

    pub const fn from_micros(micros: i64) -> Self {
        Timestamp(micros)
    }

    pub const fn as_micros(self) -> i64 {
        self.0
    }

    /// The current time, according to the system clock.
    pub fn now() -> Self {
        Timestamp::try_from(SystemTime::now()).expect("the system clock is within ±292,000 years")
    }

    /// Midnight UTC at the start of `date`.
    pub fn at_midnight(date: Date) -> Self {
        Timestamp(date.0 as i64 * MICROS_PER_DAY)
    }

    /// The UTC calendar day this instant falls on.
    pub fn date(self) -> Date {
        Date(self.0.div_euclid(MICROS_PER_DAY) as i32)
    }
}

impl TryFrom<SystemTime> for Timestamp {
    type Error = Error;
    fn try_from(t: SystemTime) -> Result<Self> {
        let out_of_range = || Error::InvalidArgument("time outside the Timestamp range");
        let micros = match t.duration_since(UNIX_EPOCH) {
            Ok(after) => i64::try_from(after.as_micros()).map_err(|_| out_of_range())?,
            Err(before) => {
                // Round down, so instants before the epoch stay ordered.
                let d = before.duration();
                let whole = i64::try_from(d.as_micros()).map_err(|_| out_of_range())?;
                let partial = (d.subsec_nanos() % 1000 != 0) as i64;
                -whole - partial
            }
        };
        Ok(Timestamp(micros))
    }
}

impl From<Timestamp> for SystemTime {
    fn from(t: Timestamp) -> Self {
        let magnitude = Duration::from_micros(t.0.unsigned_abs());
        if t.0 >= 0 {
            UNIX_EPOCH + magnitude
        } else {
            UNIX_EPOCH - magnitude
        }
    }
}

/// RFC 3339 in UTC, such as `2024-03-15T10:30:00Z` or, with a fraction,
/// `2024-03-15T10:30:00.000250Z`.
impl fmt::Display for Timestamp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let in_day = self.0.rem_euclid(MICROS_PER_DAY);
        let secs = in_day / MICROS_PER_SEC;
        let micros = in_day % MICROS_PER_SEC;
        write!(
            f,
            "{}T{:02}:{:02}:{:02}",
            self.date(),
            secs / 3600,
            secs / 60 % 60,
            secs % 60
        )?;
        if micros != 0 {
            write!(f, ".{micros:06}")?;
        }
        f.write_str("Z")
    }
}

/// A calendar day: days since 1970-01-01.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Date(i32);

impl Date {
    pub const fn from_days(days: i32) -> Self {
        Date(days)
    }

    pub const fn as_days(self) -> i32 {
        self.0
    }

    /// The date for `year`, `month` (1 to 12) and `day` (1 to 31).
    pub fn from_ymd(year: i32, month: u32, day: u32) -> Result<Self> {
        if !(1..=12).contains(&month) || day == 0 || day > days_in_month(year, month) {
            return Err(Error::InvalidArgument("no such calendar date"));
        }
        i32::try_from(days_from_civil(year as i64, month, day))
            .map(Date)
            .map_err(|_| Error::InvalidArgument("date outside the Date range"))
    }

    /// The `(year, month, day)` of this date.
    pub fn ymd(self) -> (i32, u32, u32) {
        let (y, m, d) = civil_from_days(self.0 as i64);
        (y as i32, m, d)
    }
}

/// ISO 8601: `2024-03-15`. Years outside 0 to 9999 get a sign and more digits.
impl fmt::Display for Date {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (y, m, d) = self.ymd();
        if (0..=9999).contains(&y) {
            write!(f, "{y:04}-{m:02}-{d:02}")
        } else {
            write!(f, "{y:+05}-{m:02}-{d:02}")
        }
    }
}

fn is_leap(year: i32) -> bool {
    year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)
}

fn days_in_month(year: i32, month: u32) -> u32 {
    match month {
        2 if is_leap(year) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

// Howard Hinnant's algorithms (http://howardhinnant.github.io/date_algorithms.html):
// exact for every day, using eras of 400 years (146,097 days) that start on
// March 1, so the leap day falls at the end of each year.

fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let mp = (month as i64 + 9) % 12; // March = 0
    let doy = (153 * mp + 2) / 5 + day as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = yoe + era * 400 + (month <= 2) as i64;
    (year, month, day)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn known_dates() {
        assert_eq!(Date::from_ymd(1970, 1, 1).unwrap().as_days(), 0);
        assert_eq!(Date::from_ymd(2000, 3, 1).unwrap().as_days(), 11_017);
        assert_eq!(Date::from_ymd(1969, 12, 31).unwrap().as_days(), -1);
        assert_eq!(
            Date::from_ymd(2024, 2, 29).unwrap().to_string(),
            "2024-02-29"
        );
        assert_eq!(Date::from_days(-719_528).to_string(), "0000-01-01");
        assert_eq!(
            Date::from_ymd(-44, 3, 15).unwrap().to_string(),
            "-0044-03-15"
        );
        for (y, m, d) in [
            (2023, 2, 29),
            (1900, 2, 29),
            (2024, 4, 31),
            (2024, 13, 1),
            (2024, 1, 0),
        ] {
            assert!(Date::from_ymd(y, m, d).is_err(), "{y}-{m}-{d}");
        }
        assert!(
            Date::from_ymd(2000, 2, 29).is_ok(),
            "divisible by 400 is leap"
        );
    }

    #[test]
    fn timestamps() {
        let t = Timestamp::from_micros(1_710_498_600_000_250);
        assert_eq!(t.to_string(), "2024-03-15T10:30:00.000250Z");
        assert_eq!(t.date(), Date::from_ymd(2024, 3, 15).unwrap());
        assert_eq!(Timestamp::UNIX_EPOCH.to_string(), "1970-01-01T00:00:00Z");
        // Before the epoch, the day and time still come out right.
        assert_eq!(
            Timestamp::from_micros(-1).to_string(),
            "1969-12-31T23:59:59.999999Z"
        );
        assert_eq!(Timestamp::from_micros(-1).date(), Date::from_days(-1));
        let day = Date::from_ymd(2024, 3, 15).unwrap();
        assert_eq!(
            Timestamp::at_midnight(day).to_string(),
            "2024-03-15T00:00:00Z"
        );
    }

    #[test]
    fn system_time_conversions() {
        for micros in [0, 1, -1, 1_710_498_600_000_250, -86_400_000_001] {
            let t = Timestamp::from_micros(micros);
            assert_eq!(Timestamp::try_from(SystemTime::from(t)).unwrap(), t);
        }
        // Sub-microsecond times before the epoch round down.
        let t = UNIX_EPOCH - Duration::from_nanos(1);
        assert_eq!(Timestamp::try_from(t).unwrap().as_micros(), -1);
        assert!(Timestamp::now() > Timestamp::from_micros(1_700_000_000_000_000));
    }

    proptest! {
        #[test]
        fn days_round_trip_through_the_calendar(days in -3_000_000i32..3_000_000) {
            let (y, m, d) = Date::from_days(days).ymd();
            prop_assert_eq!(Date::from_ymd(y, m, d).unwrap().as_days(), days);
            // Consecutive days are consecutive dates.
            let (y2, m2, d2) = Date::from_days(days + 1).ymd();
            let next_ok = (y2, m2, d2) == (y, m, d + 1)
                || (d2 == 1 && (m2 == m + 1 || (m == 12 && m2 == 1 && y2 == y + 1)));
            prop_assert!(next_ok, "{y}-{m}-{d} then {y2}-{m2}-{d2}");
        }
    }
}
