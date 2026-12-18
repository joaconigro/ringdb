//! Paths, path patterns and the order-preserving key encoding.
//!
//! # Key encoding
//!
//! Each segment is written as its bytes with every `0x00` escaped as
//! `0x00 0xFF`, then terminated by `0x00 0x01`. This gives two properties the
//! storage layer depends on:
//!
//! 1. **Order:** comparing encoded keys as raw bytes gives the same order as
//!    comparing paths segment by segment. Shorter segments sort first, so
//!    `a/b` < `a/b/c` < `a/bc`.
//! 2. **Prefixes:** the encoding of a path is a byte prefix of the encoding of
//!    every one of its descendants, and of nothing else. Reading a whole object
//!    is therefore one contiguous range scan (see [`Path::subtree_range`] and
//!    [`Path::descendants_range`]).

use std::fmt;
use std::str::FromStr;

use crate::error::{Error, Result};

const ESCAPE: u8 = 0x00;
const ESCAPED_NUL: u8 = 0xFF;
const TERMINATOR: u8 = 0x01;

/// The segment that matches any single segment in a [`Pattern`].
pub const WILDCARD: &str = "*";

fn split_segments(input: &str) -> Result<Vec<String>> {
    let bad = |reason| Error::InvalidPath {
        input: input.to_owned(),
        reason,
    };
    if input.is_empty() {
        return Err(bad("path is empty"));
    }
    input
        .split('/')
        .map(|s| {
            if s.is_empty() {
                Err(bad("empty segment"))
            } else {
                Ok(s.to_owned())
            }
        })
        .collect()
}

/// A concrete location in the database, such as `users/42/name`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Path {
    segments: Vec<String>,
}

impl Path {
    /// Parses a path. Segments must be non-empty and cannot be `*`.
    pub fn parse(input: &str) -> Result<Self> {
        let segments = split_segments(input)?;
        if segments.iter().any(|s| s == WILDCARD) {
            return Err(Error::InvalidPath {
                input: input.to_owned(),
                reason: "`*` is only allowed in patterns",
            });
        }
        Ok(Path { segments })
    }

    pub fn segments(&self) -> &[String] {
        &self.segments
    }

    /// Returns a new path with one `segment` appended. A segment containing
    /// `/` is rejected rather than silently appended as several segments.
    pub fn child(&self, segment: &str) -> Result<Self> {
        let bad = |reason| Error::InvalidPath {
            input: format!("{self}/{segment}"),
            reason,
        };
        if segment.is_empty() {
            return Err(bad("empty segment"));
        }
        if segment.contains('/') {
            return Err(bad("a child segment cannot contain `/`"));
        }
        if segment == WILDCARD {
            return Err(bad("`*` is only allowed in patterns"));
        }
        let mut segments = self.segments.clone();
        segments.push(segment.to_owned());
        Ok(Path { segments })
    }

    /// The parent path, or `None` for a single-segment path.
    pub fn parent(&self) -> Option<Self> {
        (self.segments.len() > 1).then(|| Path {
            segments: self.segments[..self.segments.len() - 1].to_vec(),
        })
    }

    /// True if `self` is `other` or one of its ancestors.
    pub fn is_prefix_of(&self, other: &Path) -> bool {
        other.segments.starts_with(&self.segments)
    }

    /// Encodes the path as an order-preserving storage key.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.segments.iter().map(|s| s.len() + 2).sum());
        for seg in &self.segments {
            for &b in seg.as_bytes() {
                out.push(b);
                if b == ESCAPE {
                    out.push(ESCAPED_NUL);
                }
            }
            out.extend_from_slice(&[ESCAPE, TERMINATOR]);
        }
        out
    }

    /// Decodes a key produced by [`Path::encode`].
    pub fn decode(key: &[u8]) -> Result<Self> {
        let mut segments = Vec::new();
        let mut current = Vec::new();
        let mut bytes = key.iter().copied();
        while let Some(b) = bytes.next() {
            if b != ESCAPE {
                current.push(b);
                continue;
            }
            match bytes.next() {
                Some(ESCAPED_NUL) => current.push(ESCAPE),
                Some(TERMINATOR) => {
                    let seg = String::from_utf8(std::mem::take(&mut current))
                        .map_err(|_| Error::InvalidKey)?;
                    if seg.is_empty() || seg == WILDCARD || seg.contains('/') {
                        return Err(Error::InvalidKey);
                    }
                    segments.push(seg);
                }
                _ => return Err(Error::InvalidKey),
            }
        }
        if segments.is_empty() || !current.is_empty() {
            return Err(Error::InvalidKey);
        }
        Ok(Path { segments })
    }

    /// The half-open key range `[start, end)` that holds this path and every
    /// one of its descendants, and nothing else.
    pub fn subtree_range(&self) -> (Vec<u8>, Vec<u8>) {
        let start = self.encode();
        let mut end = start.clone();
        // The encoding always ends in TERMINATOR (0x01). Bumping it to 0x02
        // gives the smallest key greater than every key with this prefix.
        *end.last_mut().expect("paths are never empty") += 1;
        (start, end)
    }

    /// The half-open key range `[start, end)` that holds every strict
    /// descendant of this path, and nothing else (the path itself is excluded).
    pub fn descendants_range(&self) -> (Vec<u8>, Vec<u8>) {
        let (mut start, end) = self.subtree_range();
        // Every descendant key is this key followed by at least one more byte,
        // so appending the smallest byte (0x00) skips exactly this path's key.
        start.push(0x00);
        (start, end)
    }
}

impl fmt::Display for Path {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.segments.join("/"))
    }
}

impl FromStr for Path {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        Path::parse(s)
    }
}

/// A path pattern such as `users/*/email`, where `*` matches exactly one
/// segment. Indexes and constraints are declared on patterns.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Pattern {
    segments: Vec<String>,
}

impl Pattern {
    pub fn parse(input: &str) -> Result<Self> {
        Ok(Pattern {
            segments: split_segments(input)?,
        })
    }

    pub fn segments(&self) -> &[String] {
        &self.segments
    }

    /// True if `path` has the same number of segments and every literal
    /// segment matches.
    pub fn matches(&self, path: &Path) -> bool {
        self.segments.len() == path.segments.len()
            && self
                .segments
                .iter()
                .zip(&path.segments)
                .all(|(p, s)| p == WILDCARD || p == s)
    }

    /// The literal segments before the first `*`, or `None` if the pattern
    /// starts with `*`. Every matching path lives under this prefix, which
    /// bounds the range a scan has to cover.
    pub fn literal_prefix(&self) -> Option<Path> {
        let n = self.segments.iter().take_while(|s| *s != WILDCARD).count();
        (n > 0).then(|| Path {
            segments: self.segments[..n].to_vec(),
        })
    }
}

impl fmt::Display for Pattern {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.segments.join("/"))
    }
}

impl FromStr for Pattern {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        Pattern::parse(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(s: &str) -> Path {
        Path::parse(s).unwrap()
    }

    #[test]
    fn parse_rejects_bad_paths() {
        for bad in ["", "/", "a/", "/a", "a//b", "a/*/b", "*"] {
            assert!(Path::parse(bad).is_err(), "{bad:?} should be rejected");
        }
        assert_eq!(p("users/42/name").to_string(), "users/42/name");
    }

    #[test]
    fn encoding_round_trips() {
        for s in [
            "a",
            "users/42/name",
            "with\0nul/x",
            "ünïcode/🙂",
            "\0\0/\u{ff}",
        ] {
            let path = p(s);
            assert_eq!(Path::decode(&path.encode()).unwrap(), path);
        }
    }

    #[test]
    fn encoding_preserves_order() {
        let mut paths: Vec<Path> = [
            "a/bc", "a", "a/b/c", "a/b", "a\0/x", "ab", "a/b\0", "b", "a/b/c/d",
        ]
        .into_iter()
        .map(p)
        .collect();
        let mut by_key = paths.clone();
        paths.sort();
        by_key.sort_by_key(Path::encode);
        assert_eq!(paths, by_key);
    }

    #[test]
    fn descendants_range_holds_exactly_the_descendants() {
        let (start, end) = p("users/42").descendants_range();
        let inside = |s: &str| {
            let k = p(s).encode();
            k >= start && k < end
        };
        assert!(inside("users/42/name"));
        assert!(inside("users/42/address/city"));
        assert!(inside("users/42/\0weird"));
        assert!(inside("users/42/\0"));
        assert!(!inside("users/42"));
        assert!(!inside("users/420/name"));
        assert!(!inside("users/42\0/name"));
        assert!(!inside("users/43"));
        assert!(!inside("users/4"));

        let (start, end) = p("users/42").subtree_range();
        let k = p("users/42").encode();
        assert!(
            k >= start && k < end,
            "subtree range includes the path itself"
        );
    }

    #[test]
    fn decode_rejects_garbage() {
        for bad in [&b""[..], b"abc", b"a\0", b"a\0\x07", b"\0\x01", b"*\0\x01"] {
            assert!(Path::decode(bad).is_err(), "{bad:?} should be rejected");
        }
    }

    #[test]
    fn pattern_matching() {
        let pat = Pattern::parse("users/*/email").unwrap();
        assert!(pat.matches(&p("users/42/email")));
        assert!(!pat.matches(&p("users/42/name")));
        assert!(!pat.matches(&p("users/42/email/x")));
        assert!(!pat.matches(&p("orders/42/email")));
        assert_eq!(pat.literal_prefix(), Some(p("users")));
        assert_eq!(Pattern::parse("*/email").unwrap().literal_prefix(), None);
    }

    #[test]
    fn path_helpers() {
        let path = p("users/42");
        assert_eq!(path.child("name").unwrap(), p("users/42/name"));
        assert!(path.child("*").is_err());
        assert!(path.child("").is_err());
        assert!(
            path.child("a/b").is_err(),
            "one call appends exactly one segment"
        );
        assert_eq!(path.parent(), Some(p("users")));
        assert_eq!(p("users").parent(), None);
        assert!(path.is_prefix_of(&p("users/42/name")));
        assert!(!path.is_prefix_of(&p("users/420")));
    }
}
