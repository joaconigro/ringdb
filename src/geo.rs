//! Geographic values.
//!
//! [`Point`] is a stored value type today. Geo indexes come in M2: each point
//! maps to a cell on a space-filling curve (Hilbert or S2), so nearby points
//! get nearby numbers. A geo index is then an ordinary index in the same
//! tree, and a "within this box" or "within 5 km" query becomes a few range
//! scans plus an exact distance filter.

use std::fmt;

use crate::error::{Error, Result};

/// A location on Earth as WGS 84 latitude and longitude in degrees, the
/// convention of GPS and GeoJSON (which writes them as `[lon, lat]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point {
    lat: f64,
    lon: f64,
}

impl Point {
    /// A point with latitude in `-90..=90` and longitude in `-180..=180`.
    pub fn new(lat: f64, lon: f64) -> Result<Self> {
        if !(-90.0..=90.0).contains(&lat) || !(-180.0..=180.0).contains(&lon) {
            return Err(Error::InvalidArgument(
                "latitude must be within ±90 and longitude within ±180 degrees",
            ));
        }
        Ok(Point { lat, lon })
    }

    pub const fn lat(self) -> f64 {
        self.lat
    }

    pub const fn lon(self) -> f64 {
        self.lon
    }
}

impl fmt::Display for Point {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({}, {})", self.lat, self.lon)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_ranges() {
        let salta = Point::new(-24.7859, -65.4117).unwrap();
        assert_eq!((salta.lat(), salta.lon()), (-24.7859, -65.4117));
        assert!(Point::new(90.0, 180.0).is_ok());
        for (lat, lon) in [
            (90.1, 0.0),
            (0.0, -180.1),
            (f64::NAN, 0.0),
            (0.0, f64::INFINITY),
        ] {
            assert!(Point::new(lat, lon).is_err(), "({lat}, {lon})");
        }
    }
}
