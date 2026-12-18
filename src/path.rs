//! Paths, path patterns and the order-preserving key encoding.
//!
//! # Segments
//!
//! A path is a list of typed [`Segment`]s: an **index** (`u64`) or a
//! **string**. Indexes sort numerically and before strings, so `users/7`
//! sorts before `users/42`, and array elements are stored in order. When an
//! object is reassembled, index segments become array elements and string
//! segments become object fields.
//!
//! # Text form
//!
//! Segments are joined with `/`. In text, a segment is an index exactly when
//! it is a canonical decimal `u64`: `0`, or digits with no leading zero,
//! written without escapes. Anything else is a string, so `007` and `-1` are
//! strings. A string can contain any character: `%XX` (two hex digits) stands
//! for the byte `XX`. Escapes write what would otherwise be read differently:
//!
//! | Text | Segment |
//! |---|---|
//! | `42` | index 42 |
//! | `%342` | string `"42"` |
//! | `a%2Fb` | string `"a/b"` (one segment) |
//! | `%2A` | string `"*"` (in patterns, a bare `*` is the wildcard) |
//! | `100%25` | string `"100%"` |
//!
//! [`fmt::Display`] escapes exactly what is needed, so `Path::parse` reads
//! back every path it prints.
//!
//! # Key encoding
//!
//! Each segment starts with a type byte:
//!
//! - index: `0x01`, then the byte length `n` (0 to 8), then the value in `n`
//!   big-endian bytes with no leading zero byte (0 has `n = 0`);
//! - string: `0x02`, then its bytes with every `0x00` escaped as `0x00 0xFF`,
//!   then the terminator `0x00 0x01`.
//!
//! This gives two properties the storage layer depends on:
//!
//! 1. **Order:** comparing encoded keys as raw bytes gives the same order as
//!    comparing paths segment by segment ([`Path`]'s `Ord`). Indexes compare
//!    by length and then by bytes, which is numeric order. Shorter strings
//!    sort first, so `a/b` < `a/b/c` < `a/bc`.
//! 2. **Prefixes:** the encoding of a path is a byte prefix of the encoding of
//!    every one of its descendants, and of nothing else. Reading a whole
//!    object is therefore one contiguous range scan (see
//!    [`Path::subtree_range`] and [`Path::descendants_range`]).

use std::fmt;
use std::str::FromStr;

use crate::error::{Error, Result};

const TYPE_INDEX: u8 = 0x01;
const TYPE_STR: u8 = 0x02;
/// One more than the largest type byte: no segment encoding starts with it.
const TYPE_END: u8 = 0x03;

const ESCAPE: u8 = 0x00;
const ESCAPED_NUL: u8 = 0xFF;
const TERMINATOR: u8 = 0x01;

/// The text of the segment that matches any single segment in a [`Pattern`].
pub const WILDCARD: &str = "*";

/// One step of a path. Indexes sort before strings, and numerically.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Segment {
    /// An array position or numeric id, such as the `42` in `users/42`.
    Index(u64),
    /// A field name. Must not be empty.
    Str(String),
}

impl Segment {
    /// Parses one segment in text form (see the module docs). A bare `*` is
    /// rejected; patterns handle it before calling this.
    pub fn parse(text: &str) -> Result<Self> {
        let bad = |reason| Error::InvalidPath {
            input: text.to_owned(),
            reason,
        };
        if text.is_empty() {
            return Err(bad("empty segment"));
        }
        if text == WILDCARD {
            return Err(bad("`*` is only allowed in patterns"));
        }
        if is_canonical_index(text) {
            return Ok(Segment::Index(text.parse().expect("checked")));
        }
        let mut bytes = Vec::with_capacity(text.len());
        let mut rest = text.as_bytes();
        while let Some((&b, tail)) = rest.split_first() {
            if b == b'/' {
                return Err(bad("`/` separates segments; write `%2F` inside one"));
            }
            if b == b'%' {
                let hex = tail
                    .get(..2)
                    .and_then(|h| std::str::from_utf8(h).ok())
                    .and_then(|h| u8::from_str_radix(h, 16).ok())
                    .ok_or(bad("`%` must be followed by two hex digits"))?;
                bytes.push(hex);
                rest = &tail[2..];
            } else {
                bytes.push(b);
                rest = tail;
            }
        }
        String::from_utf8(bytes)
            .map(Segment::Str)
            .map_err(|_| bad("escapes do not form valid UTF-8"))
    }

    fn validate(&self) -> Result<()> {
        match self {
            Segment::Str(s) if s.is_empty() => Err(Error::InvalidPath {
                input: String::new(),
                reason: "empty segment",
            }),
            _ => Ok(()),
        }
    }

    fn encode_into(&self, out: &mut Vec<u8>) {
        match self {
            Segment::Index(i) => {
                let bytes = i.to_be_bytes();
                let skip = (i.leading_zeros() / 8) as usize;
                out.push(TYPE_INDEX);
                out.push((8 - skip) as u8);
                out.extend_from_slice(&bytes[skip..]);
            }
            Segment::Str(s) => {
                out.push(TYPE_STR);
                for &b in s.as_bytes() {
                    out.push(b);
                    if b == ESCAPE {
                        out.push(ESCAPED_NUL);
                    }
                }
                out.extend_from_slice(&[ESCAPE, TERMINATOR]);
            }
        }
    }

    fn encoded_len(&self) -> usize {
        match self {
            Segment::Index(_) => 10,
            Segment::Str(s) => s.len() + 3,
        }
    }
}

/// True for `0` and for digit strings without a leading zero that fit a u64.
fn is_canonical_index(text: &str) -> bool {
    let digits = !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit());
    digits && (text == "0" || !text.starts_with('0')) && text.parse::<u64>().is_ok()
}

impl fmt::Display for Segment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Segment::Index(i) => write!(f, "{i}"),
            Segment::Str(s) => {
                // A string that reads as an index or as the wildcard needs its
                // first character escaped. Both start with an ASCII byte.
                let escape_first = s == WILDCARD || is_canonical_index(s);
                for (i, c) in s.chars().enumerate() {
                    match c {
                        '%' => f.write_str("%25")?,
                        '/' => f.write_str("%2F")?,
                        _ if i == 0 && escape_first => write!(f, "%{:02X}", c as u32)?,
                        _ => write!(f, "{c}")?,
                    }
                }
                Ok(())
            }
        }
    }
}

impl From<u64> for Segment {
    fn from(i: u64) -> Self {
        Segment::Index(i)
    }
}

fn split_text(input: &str) -> Result<std::str::Split<'_, char>> {
    if input.is_empty() {
        return Err(Error::InvalidPath {
            input: input.to_owned(),
            reason: "path is empty",
        });
    }
    Ok(input.split('/'))
}

/// Adds the whole input to an error from parsing one segment.
fn in_path(input: &str) -> impl Fn(Error) -> Error + '_ {
    move |e| match e {
        Error::InvalidPath { reason, .. } => Error::InvalidPath {
            input: input.to_owned(),
            reason,
        },
        other => other,
    }
}

/// A concrete location in the database, such as `users/42/name`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Path {
    segments: Vec<Segment>,
}

impl Path {
    /// Parses a path in text form (see the module docs).
    pub fn parse(input: &str) -> Result<Self> {
        let segments = split_text(input)?
            .map(Segment::parse)
            .collect::<Result<_>>()
            .map_err(in_path(input))?;
        Ok(Path { segments })
    }

    /// Builds a path from segments, for example from JSON object keys, which
    /// are always strings even when they look like numbers.
    pub fn from_segments(segments: Vec<Segment>) -> Result<Self> {
        if segments.is_empty() {
            return Err(Error::InvalidPath {
                input: String::new(),
                reason: "path is empty",
            });
        }
        segments.iter().try_for_each(Segment::validate)?;
        Ok(Path { segments })
    }

    pub fn segments(&self) -> &[Segment] {
        &self.segments
    }

    /// Returns a new path with one segment appended, given in text form.
    /// Text containing `/` is rejected rather than silently appended as
    /// several segments.
    pub fn child(&self, segment: &str) -> Result<Self> {
        let seg = Segment::parse(segment).map_err(in_path(&format!("{self}/{segment}")))?;
        self.child_segment(seg)
    }

    /// Returns a new path with `segment` appended.
    pub fn child_segment(&self, segment: Segment) -> Result<Self> {
        segment.validate()?;
        let mut segments = self.segments.clone();
        segments.push(segment);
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
        let mut out = Vec::with_capacity(self.segments.iter().map(Segment::encoded_len).sum());
        for seg in &self.segments {
            seg.encode_into(&mut out);
        }
        out
    }

    /// Decodes a key produced by [`Path::encode`]. Only canonical encodings
    /// are accepted, so two different keys never decode to the same path.
    pub fn decode(key: &[u8]) -> Result<Self> {
        let mut segments = Vec::new();
        let mut rest = key;
        while let Some((&ty, tail)) = rest.split_first() {
            let (seg, tail) = match ty {
                TYPE_INDEX => decode_index(tail)?,
                TYPE_STR => decode_str(tail)?,
                _ => return Err(Error::InvalidKey),
            };
            segments.push(seg);
            rest = tail;
        }
        if segments.is_empty() {
            return Err(Error::InvalidKey);
        }
        Ok(Path { segments })
    }

    /// The half-open key range `[start, end)` that holds this path and every
    /// one of its descendants, and nothing else.
    pub fn subtree_range(&self) -> (Vec<u8>, Vec<u8>) {
        let start = self.encode();
        let mut end = start.clone();
        // Every descendant continues with a type byte below TYPE_END.
        end.push(TYPE_END);
        (start, end)
    }

    /// The half-open key range `[start, end)` that holds every strict
    /// descendant of this path, and nothing else (the path itself is excluded).
    pub fn descendants_range(&self) -> (Vec<u8>, Vec<u8>) {
        let (mut start, end) = self.subtree_range();
        // The smallest continuation of a descendant is the lowest type byte.
        start.push(TYPE_INDEX);
        (start, end)
    }
}

fn decode_index(bytes: &[u8]) -> Result<(Segment, &[u8])> {
    let (&n, rest) = bytes.split_first().ok_or(Error::InvalidKey)?;
    let n = n as usize;
    if n > 8 || rest.len() < n {
        return Err(Error::InvalidKey);
    }
    let (digits, rest) = rest.split_at(n);
    if digits.first() == Some(&0) {
        return Err(Error::InvalidKey); // not minimal
    }
    let mut buf = [0u8; 8];
    buf[8 - n..].copy_from_slice(digits);
    Ok((Segment::Index(u64::from_be_bytes(buf)), rest))
}

fn decode_str(bytes: &[u8]) -> Result<(Segment, &[u8])> {
    let mut out = Vec::new();
    let mut rest = bytes;
    loop {
        let (&b, tail) = rest.split_first().ok_or(Error::InvalidKey)?;
        if b != ESCAPE {
            out.push(b);
            rest = tail;
            continue;
        }
        let (&next, tail) = tail.split_first().ok_or(Error::InvalidKey)?;
        rest = tail;
        match next {
            ESCAPED_NUL => out.push(ESCAPE),
            TERMINATOR => break,
            _ => return Err(Error::InvalidKey),
        }
    }
    let s = String::from_utf8(out).map_err(|_| Error::InvalidKey)?;
    if s.is_empty() {
        return Err(Error::InvalidKey);
    }
    Ok((Segment::Str(s), rest))
}

impl fmt::Display for Path {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, seg) in self.segments.iter().enumerate() {
            if i > 0 {
                f.write_str("/")?;
            }
            write!(f, "{seg}")?;
        }
        Ok(())
    }
}

impl FromStr for Path {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        Path::parse(s)
    }
}

/// One segment of a [`Pattern`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PatternSegment {
    /// `*`: matches exactly one segment of any type.
    Any,
    /// Matches this segment only.
    Is(Segment),
}

/// A path pattern such as `users/*/email`, where `*` matches exactly one
/// segment. Indexes and constraints are declared on patterns.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Pattern {
    segments: Vec<PatternSegment>,
}

impl Pattern {
    /// Parses a pattern: a path in text form where a bare `*` is a wildcard.
    pub fn parse(input: &str) -> Result<Self> {
        let segments = split_text(input)?
            .map(|text| match text {
                WILDCARD => Ok(PatternSegment::Any),
                _ => Segment::parse(text).map(PatternSegment::Is),
            })
            .collect::<Result<_>>()
            .map_err(in_path(input))?;
        Ok(Pattern { segments })
    }

    pub fn segments(&self) -> &[PatternSegment] {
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
                .all(|(p, s)| match p {
                    PatternSegment::Any => true,
                    PatternSegment::Is(lit) => lit == s,
                })
    }

    /// The literal segments before the first `*`, or `None` if the pattern
    /// starts with `*`. Every matching path lives under this prefix, which
    /// bounds the range a scan has to cover.
    pub fn literal_prefix(&self) -> Option<Path> {
        let segments: Vec<Segment> = self
            .segments
            .iter()
            .map_while(|s| match s {
                PatternSegment::Is(seg) => Some(seg.clone()),
                PatternSegment::Any => None,
            })
            .collect();
        (!segments.is_empty()).then_some(Path { segments })
    }
}

impl fmt::Display for Pattern {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, seg) in self.segments.iter().enumerate() {
            if i > 0 {
                f.write_str("/")?;
            }
            match seg {
                PatternSegment::Any => f.write_str(WILDCARD)?,
                PatternSegment::Is(s) => write!(f, "{s}")?,
            }
        }
        Ok(())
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

    fn s(text: &str) -> Segment {
        Segment::Str(text.to_owned())
    }

    #[test]
    fn parse_rejects_bad_paths() {
        for bad in [
            "", "/", "a/", "/a", "a//b", "a/*/b", "*", "a%", "a%2", "a%zz", "%FF",
        ] {
            assert!(Path::parse(bad).is_err(), "{bad:?} should be rejected");
        }
        assert_eq!(p("users/42/name").to_string(), "users/42/name");
    }

    #[test]
    fn segments_are_typed() {
        assert_eq!(
            p("users/42/tags/0").segments(),
            &[s("users"), Segment::Index(42), s("tags"), Segment::Index(0)]
        );
        // Not canonical, so strings.
        for text in ["007", "-1", "1.5", "+3", "18446744073709551616"] {
            assert_eq!(p(text).segments(), &[s(text)], "{text}");
        }
        assert_eq!(
            p("18446744073709551615").segments(),
            &[Segment::Index(u64::MAX)]
        );
    }

    #[test]
    fn escapes_round_trip() {
        let cases = [
            (s("42"), "%342"),
            (s("0"), "%30"),
            (s("*"), "%2A"),
            (s("a/b"), "a%2Fb"),
            (s("100%"), "100%25"),
            (s("007"), "007"),
            (s("*a"), "*a"),
            (s("ünï/🙂"), "ünï%2F🙂"),
            (Segment::Index(42), "42"),
        ];
        for (seg, text) in cases {
            assert_eq!(seg.to_string(), text);
            assert_eq!(Segment::parse(text).unwrap(), seg, "{text}");
        }
        assert_eq!(
            Segment::parse("%C3%BC").unwrap(),
            s("ü"),
            "multi-byte escapes"
        );
        assert_eq!(Segment::parse("%2a").unwrap(), s("*"), "lowercase hex");
    }

    #[test]
    fn encoding_round_trips() {
        for text in [
            "a",
            "users/42/name",
            "with\0nul/x",
            "ünïcode/🙂",
            "\0\0/\u{ff}",
            "0/255/256/18446744073709551615",
            "%342/a%2Fb/%2A",
        ] {
            let path = p(text);
            assert_eq!(Path::decode(&path.encode()).unwrap(), path, "{text}");
        }
    }

    #[test]
    fn encoding_preserves_order() {
        let mut paths: Vec<Path> = [
            "a/bc",
            "a",
            "a/b/c",
            "a/b",
            "a\0/x",
            "ab",
            "a/b\0",
            "b",
            "a/b/c/d",
            "users/7",
            "users/42",
            "users/420",
            "users/%342",
            "users/0",
            "users/255",
            "users/256",
        ]
        .into_iter()
        .map(p)
        .collect();
        let mut by_key = paths.clone();
        paths.sort();
        by_key.sort_by_key(Path::encode);
        assert_eq!(paths, by_key);
        // Numeric order, and indexes before strings.
        assert!(p("users/7").encode() < p("users/42").encode());
        assert!(p("users/420").encode() < p("users/%342").encode());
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
        assert!(inside("users/42/0"));
        assert!(inside("users/42/18446744073709551615"));
        assert!(!inside("users/42"));
        assert!(!inside("users/420/name"));
        assert!(!inside("users/42\0/name"));
        assert!(!inside("users/43"));
        assert!(!inside("users/4"));
        assert!(
            !inside("users/%342/name"),
            "the string \"42\" is another key"
        );

        let (start, end) = p("users/42").subtree_range();
        let k = p("users/42").encode();
        assert!(
            k >= start && k < end,
            "subtree range includes the path itself"
        );
    }

    #[test]
    fn decode_rejects_garbage() {
        for bad in [
            &b""[..],
            b"abc",
            b"\x02a\0",
            b"\x02a\0\x07",
            b"\x02\0\x01",                   // empty string
            b"\x01",                         // index without length
            b"\x01\x09\0\0\0\0\0\0\0\0\x01", // length > 8
            b"\x01\x02\0\x05",               // leading zero byte
            b"\x01\x02\x05",                 // truncated
            b"\x03",                         // unknown type
            b"\x02\xff\0\x01",               // invalid UTF-8
        ] {
            assert!(Path::decode(bad).is_err(), "{bad:?} should be rejected");
        }
    }

    #[test]
    fn pattern_matching() {
        let pat = Pattern::parse("users/*/email").unwrap();
        assert!(pat.matches(&p("users/42/email")));
        assert!(pat.matches(&p("users/ana/email")), "`*` matches any type");
        assert!(!pat.matches(&p("users/42/name")));
        assert!(!pat.matches(&p("users/42/email/x")));
        assert!(!pat.matches(&p("orders/42/email")));
        assert_eq!(pat.literal_prefix(), Some(p("users")));
        assert_eq!(Pattern::parse("*/email").unwrap().literal_prefix(), None);
        assert_eq!(pat.to_string(), "users/*/email");

        let literal_star = Pattern::parse("a/%2A").unwrap();
        assert!(literal_star.matches(&p("a/%2A")));
        assert!(!literal_star.matches(&p("a/b")));
        assert!(!Pattern::parse("a/42").unwrap().matches(&p("a/%342")));
    }

    #[test]
    fn path_helpers() {
        let path = p("users/42");
        assert_eq!(path.child("name").unwrap(), p("users/42/name"));
        assert_eq!(path.child("3").unwrap(), p("users/42/3"));
        assert!(path.child("*").is_err());
        assert!(path.child("").is_err());
        assert!(
            path.child("a/b").is_err(),
            "one call appends exactly one segment"
        );
        assert_eq!(
            path.child_segment(s("a/b")).unwrap().to_string(),
            "users/42/a%2Fb"
        );
        assert!(path.child_segment(s("")).is_err());
        assert_eq!(path.parent(), Some(p("users")));
        assert_eq!(p("users").parent(), None);
        assert!(path.is_prefix_of(&p("users/42/name")));
        assert!(!path.is_prefix_of(&p("users/420")));
        assert!(Path::from_segments(vec![]).is_err());
        assert_eq!(
            Path::from_segments(vec![s("tags"), Segment::Index(1)]).unwrap(),
            p("tags/1")
        );
    }
}
