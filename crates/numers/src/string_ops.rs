//! `numpy.strings` and the extras of `numpy.char` on [`DType::Str`] and [`DType::Bytes`] arrays.
//!
//! The operands broadcast together; results are new arrays of the broadcast shape. `str_` follows
//! Python's `str` methods (Unicode 15.1, as Python 3.13), `bytes_` Python's `bytes` methods, which
//! know only ASCII. Results have the width NumPy gives them: the input's for case changes,
//! stripping, `slice` and `translate`, the longest result for the others.
//!
//! ```
//! use numers::string_ops::{self, Case};
//! use numers::Array;
//!
//! let a = Array::from_strs(&["straße", "ab"], &[2])?;
//! assert_eq!(string_ops::recase(&a, Case::Upper)?.to_strings()?, ["STRASS", "AB"]);
//! # Ok::<(), numers::Error>(())
//! ```

#![forbid(unsafe_code)]

use std::collections::HashMap;

use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::kernels::element::RawBool;
use crate::layout::broadcast_many;
use crate::{Array, Scalar};

#[rustfmt::skip]
#[path = "strings_ucd.rs"]
mod ucd;

/// The characters of one string: code points of a `str_`, bytes of a `bytes_`.
type Text = Vec<u32>;

/// Whether strings are `str_` or `bytes_`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Str,
    Bytes,
}

impl Kind {
    fn of(op: &str, a: &Array) -> Result<Kind> {
        match a.dtype() {
            DType::Str(_) => Ok(Kind::Str),
            DType::Bytes(_) => Ok(Kind::Bytes),
            d => Err(Error::Type(format!(
                "string operation '{op}' on non-string array of dtype {d}"
            ))),
        }
    }

    /// The one kind of all `arrays`.
    fn all(op: &str, arrays: &[&Array]) -> Result<Kind> {
        let k = Kind::of(op, arrays[0])?;
        for a in &arrays[1..] {
            if Kind::of(op, a)? != k {
                return Err(Error::Type(format!(
                    "string operation '{op}' does not take {} and {} together",
                    arrays[0].dtype(),
                    a.dtype()
                )));
            }
        }
        Ok(k)
    }

    /// `n` if strings of this kind can be that long: NumPy's element size must fit an `int`.
    fn room(self, n: i128) -> Result<usize> {
        let unit = if self == Kind::Str { 4 } else { 1 };
        match usize::try_from(n) {
            Ok(m) if n * unit <= i128::from(i32::MAX) => Ok(m),
            _ => Err(Error::Overflow),
        }
    }

    /// The dtype of this kind `n` characters wide (at least 1, like NumPy).
    fn dtype(self, n: usize) -> Result<DType> {
        let n = u32::try_from(self.room(n as i128)?.max(1)).map_err(|_| Error::Overflow)?;
        Ok(match self {
            Kind::Str => DType::Str(n),
            Kind::Bytes => DType::Bytes(n),
        })
    }
}

/// `x` cast to the kind of `a`, as NumPy does with the fill of `center`, the strings of `replace`
/// and the separator of `partition`.
fn like(a: &Array, x: &Array) -> Result<Array> {
    match (a.dtype(), x.dtype()) {
        (DType::Str(_), DType::Str(_)) | (DType::Bytes(_), DType::Bytes(_)) => Ok(x.clone()),
        (DType::Str(_), _) => x.astype(DType::Str(0)),
        (DType::Bytes(_), _) => x.astype(DType::Bytes(0)),
        _ => Ok(x.clone()),
    }
}

fn shape_of(arrays: &[&Array]) -> Result<Vec<usize>> {
    let shapes: Vec<&[usize]> = arrays.iter().map(|a| a.shape()).collect();
    Ok(broadcast_many(&shapes)?.to_vec())
}

/// The strings of `a`, broadcast to `shape`, without their padding.
fn texts(a: &Array, shape: &[usize]) -> Result<Vec<Text>> {
    let a = a.broadcast_to(shape)?;
    let str = matches!(a.dtype(), DType::Str(_));
    Ok(a.element_bytes()
        .into_iter()
        .map(|b| units(str, b))
        .collect())
}

fn units(str: bool, b: &[u8]) -> Text {
    if !str {
        return crate::strings::trimmed(b)
            .iter()
            .map(|&b| u32::from(b))
            .collect();
    }
    let (chunks, _) = b.as_chunks::<4>();
    let mut v: Text = chunks.iter().map(|&u| u32::from_ne_bytes(u)).collect();
    while v.last() == Some(&0) {
        v.pop();
    }
    v
}

/// The integers of `a` broadcast to `shape`; `what` names the operand in the error for others.
fn ints(a: &Array, shape: &[usize], what: &str) -> Result<Vec<i64>> {
    let d = a.dtype();
    if !(d.is_integer() || d == DType::Bool) {
        return Err(Error::Type(format!(
            "unsupported type {d} for operand '{what}'"
        )));
    }
    let a = a.broadcast_to(shape)?.astype(DType::I64)?;
    a.to_vec().ok_or(Error::InvalidValue)
}

/// The width of the string dtype `d`.
fn width_of(d: DType) -> usize {
    crate::strings::width(d).unwrap_or(0) as usize
}

/// An array of `kind` holding `items`, `width` characters wide or as wide as the longest.
fn strings(kind: Kind, items: &[Text], shape: &[usize], width: Option<usize>) -> Result<Array> {
    let n = width.unwrap_or_else(|| items.iter().map(Vec::len).max().unwrap_or(0));
    let to = kind.dtype(n)?;
    let n = width_of(to);
    let mut bytes = Vec::with_capacity(items.len() * to.size());
    for t in items {
        let end = bytes.len() + to.size();
        let t = &t[..t.len().min(n)];
        match kind {
            Kind::Str => t.iter().for_each(|c| bytes.extend(c.to_ne_bytes())),
            Kind::Bytes => bytes.extend(t.iter().map(|&c| c as u8)),
        }
        bytes.resize(end, 0);
    }
    Array::from_bytes(to, shape, &bytes)
}

fn bools(v: impl Iterator<Item = bool>, shape: &[usize]) -> Result<Array> {
    Array::from_vec(v.map(RawBool::from).collect(), shape)
}

// Characters.

/// Python's character classes, the subject of `isalpha` and the like.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Class {
    Alpha,
    Digit,
    Decimal,
    Numeric,
    Space,
    Alnum,
    Lower,
    Upper,
    /// Title case letters like `ǅ`; for strings, `istitle`.
    Title,
}

fn in_table(t: &[u32], c: u32) -> bool {
    let (pairs, _) = t.as_chunks::<2>();
    let i = pairs.partition_point(|p| p[1] < c);
    pairs.get(i).is_some_and(|p| p[0] <= c)
}

/// Whether the character `c` is in `class`.
fn has(kind: Kind, class: Class, c: u32) -> bool {
    if kind == Kind::Bytes {
        let b = u8::try_from(c).unwrap_or(0x80);
        return match class {
            Class::Alpha => b.is_ascii_alphabetic(),
            Class::Digit | Class::Decimal | Class::Numeric => b.is_ascii_digit(),
            Class::Space => matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c),
            Class::Alnum => b.is_ascii_alphanumeric(),
            Class::Lower => b.is_ascii_lowercase(),
            Class::Upper => b.is_ascii_uppercase(),
            Class::Title => false,
        };
    }
    let table = match class {
        Class::Alpha => ucd::ALPHA,
        Class::Digit => ucd::DIGIT,
        Class::Decimal => ucd::DECIMAL,
        Class::Numeric => ucd::NUMERIC,
        Class::Space => ucd::SPACE,
        Class::Lower => ucd::LOWER,
        Class::Upper => ucd::UPPER,
        Class::Title => ucd::TITLE,
        Class::Alnum => {
            return [Class::Alpha, Class::Decimal, Class::Digit, Class::Numeric]
                .into_iter()
                .any(|k| has(kind, k, c));
        }
    };
    in_table(table, c)
}

fn is_cased(kind: Kind, c: u32) -> bool {
    has(kind, Class::Lower, c) || has(kind, Class::Upper, c) || has(kind, Class::Title, c)
}

/// Python's `isalpha()` and the like of one string.
fn test(kind: Kind, class: Class, t: &[u32]) -> bool {
    match class {
        Class::Lower | Class::Upper => {
            let other = if class == Class::Lower {
                Class::Upper
            } else {
                Class::Lower
            };
            let mut cased = false;
            for &c in t {
                if has(kind, other, c) || has(kind, Class::Title, c) {
                    return false;
                }
                cased |= has(kind, class, c);
            }
            cased
        }
        Class::Title => {
            let (mut cased, mut previous) = (false, false);
            for &c in t {
                if has(kind, Class::Upper, c) || has(kind, Class::Title, c) {
                    if previous {
                        return false;
                    }
                    (previous, cased) = (true, true);
                } else if has(kind, Class::Lower, c) {
                    if !previous {
                        return false;
                    }
                    (previous, cased) = (true, true);
                } else {
                    previous = false;
                }
            }
            cased
        }
        _ => !t.is_empty() && t.iter().all(|&c| has(kind, class, c)),
    }
}

/// `numpy.strings.isalpha` and the like: whether each string is all of `class` (not empty).
/// `bytes_` have no `Decimal` and `Numeric`.
pub fn is(a: &Array, class: Class) -> Result<Array> {
    let kind = Kind::of("isalpha", a)?;
    if kind == Kind::Bytes && matches!(class, Class::Decimal | Class::Numeric) {
        return Err(Error::Type(format!(
            "isdecimal and isnumeric take only str arrays, not {}",
            a.dtype()
        )));
    }
    let shape = a.shape().to_vec();
    let t = texts(a, &shape)?;
    bools(t.iter().map(|t| test(kind, class, t)), &shape)
}

/// The case changes of `numpy.strings`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Case {
    Upper,
    Lower,
    SwapCase,
    Capitalize,
    Title,
}

fn push_upper(kind: Kind, c: u32, out: &mut Text) {
    match (kind, char::from_u32(c)) {
        (Kind::Str, Some(ch)) => push_known(c, ch.to_uppercase(), out),
        (Kind::Bytes, _) => out.push(u32::from((c as u8).to_ascii_uppercase())),
        _ => out.push(c),
    }
}

/// Rust's case `mapping` of `c` where Python 3.13 has it too: later Unicode gives some
/// characters new partners, cased letters that Python's tables do not know.
fn push_known(c: u32, mapping: impl Iterator<Item = char> + Clone, out: &mut Text) {
    let new = |m: char| (m.is_lowercase() || m.is_uppercase()) && !is_cased(Kind::Str, m.into());
    if is_cased(Kind::Str, c) && !mapping.clone().any(new) {
        out.extend(mapping.map(u32::from));
    } else {
        out.push(c);
    }
}

fn push_title(kind: Kind, c: u32, out: &mut Text) {
    match ucd::TITLE_CASE.binary_search_by_key(&c, |p| p.0) {
        Ok(i) if kind == Kind::Str => out.extend(ucd::TITLE_CASE[i].1.chars().map(u32::from)),
        _ => push_upper(kind, c, out),
    }
}

/// The lower case of `t[i]`; a capital sigma at the end of a word is a final sigma.
fn push_lower(kind: Kind, t: &[u32], i: usize, out: &mut Text) {
    let c = t[i];
    match (kind, char::from_u32(c)) {
        (Kind::Str, _) if c == 0x3a3 => out.push(if final_sigma(t, i) { 0x3c2 } else { 0x3c3 }),
        (Kind::Str, Some(ch)) => push_known(c, ch.to_lowercase(), out),
        (Kind::Bytes, _) => out.push(u32::from((c as u8).to_ascii_lowercase())),
        _ => out.push(c),
    }
}

/// Whether the sigma at `t[i]` follows a cased letter and no cased letter follows it, case
/// ignorable characters between not counting.
fn final_sigma(t: &[u32], i: usize) -> bool {
    let ignorable = |c: &&u32| in_table(ucd::CASE_IGNORABLE, **c);
    let before = t[..i].iter().rev().find(|c| !ignorable(c));
    let after = t[i + 1..].iter().find(|c| !ignorable(c));
    before.is_some_and(|&c| is_cased(Kind::Str, c))
        && !after.is_some_and(|&c| is_cased(Kind::Str, c))
}

fn recased(kind: Kind, how: Case, t: &[u32]) -> Text {
    let mut out = Vec::with_capacity(t.len());
    let mut previous = false;
    for (i, &c) in t.iter().enumerate() {
        match how {
            Case::Upper => push_upper(kind, c, &mut out),
            Case::Lower => push_lower(kind, t, i, &mut out),
            Case::SwapCase if has(kind, Class::Upper, c) => push_lower(kind, t, i, &mut out),
            Case::SwapCase if has(kind, Class::Lower, c) => push_upper(kind, c, &mut out),
            Case::SwapCase => out.push(c),
            Case::Capitalize if i == 0 => push_title(kind, c, &mut out),
            Case::Capitalize => push_lower(kind, t, i, &mut out),
            Case::Title => {
                if previous {
                    push_lower(kind, t, i, &mut out);
                } else {
                    push_title(kind, c, &mut out);
                }
                previous = is_cased(kind, c);
            }
        }
    }
    out
}

/// `numpy.strings.upper`, `lower`, `swapcase`, `capitalize` and `title`, in the width of `a`.
pub fn recase(a: &Array, how: Case) -> Result<Array> {
    let kind = Kind::of("upper", a)?;
    let shape = a.shape().to_vec();
    let t: Vec<Text> = texts(a, &shape)?
        .iter()
        .map(|t| recased(kind, how, t))
        .collect();
    strings(kind, &t, &shape, Some(width_of(a.dtype())))
}

/// `numpy.strings.str_len`: the number of characters of each string.
pub fn str_len(a: &Array) -> Result<Array> {
    Kind::of("str_len", a)?;
    let shape = a.shape().to_vec();
    let n = texts(a, &shape)?.iter().map(|t| t.len() as i64).collect();
    Array::from_vec::<i64>(n, &shape)
}

// Searching.

/// The searches of `numpy.strings`, which all take `start` and `end`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Find {
    Find,
    RFind,
    /// `Find` that fails where there is none.
    Index,
    RIndex,
    Count,
    StartsWith,
    EndsWith,
}

/// `start` and `end` as Python's slices read them, for a string of `len` characters.
fn bounds(len: usize, start: i64, end: i64) -> (i64, i64) {
    let len = len as i64;
    let end = match end {
        e if e > len => len,
        e if e < 0 => (e + len).max(0),
        e => e,
    };
    let start = if start < 0 {
        (start + len).max(0)
    } else {
        start
    };
    (start, end)
}

/// Where `sub` is in `t`, the first or last time.
fn position(t: &[u32], sub: &[u32], last: bool) -> Option<usize> {
    if sub.is_empty() {
        return Some(if last { t.len() } else { 0 });
    }
    // ponytail: a plain scan, O(len * sub); a two-way search if long patterns get common.
    let mut hits = t.windows(sub.len()).enumerate().filter(|(_, w)| *w == sub);
    if last { hits.next_back() } else { hits.next() }.map(|(i, _)| i)
}

fn count(t: &[u32], sub: &[u32]) -> usize {
    if sub.is_empty() {
        return t.len() + 1;
    }
    let (mut n, mut i) = (0, 0);
    while let Some(at) = position(&t[i..], sub, false) {
        n += 1;
        i += at + sub.len();
    }
    n
}

/// `numpy.strings.find` and the others of [`Find`]: integers, or booleans for `StartsWith`
/// and `EndsWith`.
pub fn find(a: &Array, sub: &Array, start: &Array, end: &Array, how: Find) -> Result<Array> {
    Kind::all("find", &[a, sub])?;
    let shape = shape_of(&[a, sub, start, end])?;
    let (t, s) = (texts(a, &shape)?, texts(sub, &shape)?);
    let (start, end) = (ints(start, &shape, "start")?, ints(end, &shape, "end")?);
    let window = |i: usize| -> Option<&[u32]> {
        let (from, to) = bounds(t[i].len(), start[i], end[i]);
        (to - from >= s[i].len() as i64).then(|| &t[i][from as usize..to as usize])
    };
    if matches!(how, Find::StartsWith | Find::EndsWith) {
        let found = (0..t.len()).map(|i| {
            window(i).is_some_and(|w| match how {
                Find::StartsWith => w.starts_with(&s[i]),
                _ => w.ends_with(&s[i]),
            })
        });
        return bools(found, &shape);
    }
    let mut found = Vec::with_capacity(t.len());
    for i in 0..t.len() {
        let from = bounds(t[i].len(), start[i], end[i]).0;
        let at = |last| window(i).and_then(|w| position(w, &s[i], last));
        let n = match how {
            Find::Count => window(i).map_or(0, |w| count(w, &s[i]) as i64),
            Find::Find | Find::Index => at(false).map_or(-1, |p| p as i64 + from),
            _ => at(true).map_or(-1, |p| p as i64 + from),
        };
        if n < 0 && matches!(how, Find::Index | Find::RIndex) {
            return Err(Error::value("substring not found"));
        }
        found.push(n);
    }
    Array::from_vec(found, &shape)
}

// Building strings.

/// The ends that `strip` works on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Side {
    Left,
    Right,
    Both,
}

/// `numpy.strings.strip`, `lstrip` and `rstrip`: without the characters in `chars` at the ends, or
/// without whitespace if there is no `chars`. In the width of `a`.
pub fn strip(a: &Array, chars: Option<&Array>, side: Side) -> Result<Array> {
    let kind = Kind::all("strip", &[a, chars.unwrap_or(a)])?;
    let shape = shape_of(&[a, chars.unwrap_or(a)])?;
    let t = texts(a, &shape)?;
    let chars = chars.map(|c| texts(c, &shape)).transpose()?;
    let mut out = Vec::with_capacity(t.len());
    for (i, t) in t.iter().enumerate() {
        let gone = |c: &u32| match &chars {
            Some(set) => set[i].contains(c),
            None => has(kind, Class::Space, *c),
        };
        let from = match side {
            Side::Right => 0,
            _ => t.iter().position(|c| !gone(c)).unwrap_or(t.len()),
        };
        let to = match side {
            Side::Left => t.len(),
            _ => t.iter().rposition(|c| !gone(c)).map_or(from, |p| p + 1),
        };
        out.push(t[from..to.max(from)].to_vec());
    }
    strings(kind, &out, &shape, Some(width_of(a.dtype())))
}

/// `numpy.strings.replace`: `old` replaced by `new` at most `count` times, every time if `count`
/// is negative.
pub fn replace(a: &Array, old: &Array, new: &Array, count: &Array) -> Result<Array> {
    let (old, new) = (&like(a, old)?, &like(a, new)?);
    let kind = Kind::all("replace", &[a, old, new])?;
    let shape = shape_of(&[a, old, new, count])?;
    let (t, old, new) = (texts(a, &shape)?, texts(old, &shape)?, texts(new, &shape)?);
    let count = ints(count, &shape, "count")?;
    let mut out = Vec::with_capacity(t.len());
    for i in 0..t.len() {
        let (t, old, new) = (&t[i], &old[i], &new[i]);
        let mut left = if count[i] < 0 {
            usize::MAX
        } else {
            count[i] as usize
        };
        let mut r = Vec::with_capacity(t.len());
        let mut at = 0;
        if old.is_empty() {
            for (j, &c) in t.iter().enumerate() {
                if left > 0 {
                    r.extend_from_slice(new);
                    left -= 1;
                }
                r.push(c);
                at = j + 1;
            }
            if left > 0 {
                r.extend_from_slice(new);
            }
        }
        while !old.is_empty() && left > 0 {
            let Some(p) = position(&t[at..], old, false) else {
                break;
            };
            r.extend_from_slice(&t[at..at + p]);
            r.extend_from_slice(new);
            at += p + old.len();
            left -= 1;
        }
        r.extend_from_slice(&t[at..]);
        out.push(r);
    }
    strings(kind, &out, &shape, None)
}

/// Where `justify` puts the string.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Justify {
    Center,
    Left,
    Right,
}

/// `numpy.strings.center`, `ljust` and `rjust`: each string filled with `fill`, one character,
/// to `width` characters.
pub fn justify(a: &Array, width: &Array, fill: &Array, how: Justify) -> Result<Array> {
    let fill = &like(a, fill)?;
    let kind = Kind::all("center", &[a, fill])?;
    let shape = shape_of(&[a, width, fill])?;
    let (t, fill) = (texts(a, &shape)?, texts(fill, &shape)?);
    let width = ints(width, &shape, "width")?;
    let mut out = Vec::with_capacity(t.len());
    for i in 0..t.len() {
        let [f] = fill[i][..] else {
            return Err(Error::Type(
                "The fill character must be exactly one character long".into(),
            ));
        };
        let len = t[i].len() as i64;
        let marg = (kind.room(i128::from(width[i].max(0)))? as i64 - len).max(0);
        let left = match how {
            Justify::Left => 0,
            Justify::Right => marg,
            Justify::Center => marg / 2 + (marg & width[i] & 1),
        };
        let mut r = vec![f; left as usize];
        r.extend_from_slice(&t[i]);
        r.resize((len + marg) as usize, f);
        out.push(r);
    }
    strings(kind, &out, &shape, None)
}

/// `numpy.strings.zfill`: zeros on the left to `width` characters, after a leading sign.
pub fn zfill(a: &Array, width: &Array) -> Result<Array> {
    let kind = Kind::of("zfill", a)?;
    let shape = shape_of(&[a, width])?;
    let t = texts(a, &shape)?;
    let width = ints(width, &shape, "width")?;
    let zero = u32::from(b'0');
    let mut out = Vec::with_capacity(t.len());
    for (t, &w) in t.iter().zip(&width) {
        let fill = (kind.room(i128::from(w.max(0)))? as i64 - t.len() as i64).max(0) as usize;
        let mut r = vec![zero; fill];
        r.extend_from_slice(t);
        if fill > 0
            && matches!(
                r.get(fill).and_then(|&c| char::from_u32(c)),
                Some('+' | '-')
            )
        {
            r.swap(0, fill);
        }
        out.push(r);
    }
    strings(kind, &out, &shape, None)
}

/// `numpy.strings.partition`, or `rpartition` if `last`: the part before the first (last) `sep`,
/// `sep`, and the part after it.
pub fn partition(a: &Array, sep: &Array, last: bool) -> Result<[Array; 3]> {
    let sep = &like(a, sep)?;
    let kind = Kind::all("partition", &[a, sep])?;
    let shape = shape_of(&[a, sep])?;
    let (t, sep) = (texts(a, &shape)?, texts(sep, &shape)?);
    let mut parts: [Vec<Text>; 3] = Default::default();
    for (t, sep) in t.iter().zip(&sep) {
        if sep.is_empty() {
            return Err(Error::value("empty separator"));
        }
        let three = match position(t, sep, last) {
            Some(p) => [&t[..p], &sep[..], &t[p + sep.len()..]],
            None if last => [&[][..], &[], &t[..]],
            None => [&t[..], &[], &[]],
        };
        for (part, s) in parts.iter_mut().zip(three) {
            part.push(s.to_vec());
        }
    }
    let [x, y, z] = parts;
    Ok([
        strings(kind, &x, &shape, None)?,
        strings(kind, &y, &shape, None)?,
        strings(kind, &z, &shape, None)?,
    ])
}

/// `numpy.strings.multiply`: each string `n` times, none if `n` is negative.
pub fn multiply(a: &Array, n: &Array) -> Result<Array> {
    let kind = Kind::of("multiply", a)?;
    let shape = shape_of(&[a, n])?;
    let t = texts(a, &shape)?;
    let n = ints(n, &shape, "i")?;
    let mut out = Vec::with_capacity(t.len());
    for (t, &n) in t.iter().zip(&n) {
        let n = n.max(0) as usize;
        kind.room(t.len() as i128 * n as i128)?;
        out.push(t.repeat(n));
    }
    strings(kind, &out, &shape, None)
}

/// `numpy.strings.expandtabs`: tabs as spaces to the next multiple of `tabsize` columns.
pub fn expandtabs(a: &Array, tabsize: &Array) -> Result<Array> {
    let kind = Kind::of("expandtabs", a)?;
    let shape = shape_of(&[a, tabsize])?;
    let t = texts(a, &shape)?;
    let size = ints(tabsize, &shape, "tabsize")?;
    let mut out = Vec::with_capacity(t.len());
    for (t, &size) in t.iter().zip(&size) {
        kind.room(t.len() as i128 * i128::from(size.max(1)))?;
        let mut r = Vec::with_capacity(t.len());
        let mut column = 0;
        for &c in t {
            match char::from_u32(c) {
                Some('\t') if size > 0 => {
                    let n = size as usize - column % size as usize;
                    r.resize(r.len() + n, u32::from(b' '));
                    column += n;
                }
                Some('\t') => {}
                Some('\n' | '\r') => {
                    r.push(c);
                    column = 0;
                }
                _ => {
                    r.push(c);
                    column += 1;
                }
            }
        }
        out.push(r);
    }
    strings(kind, &out, &shape, None)
}

/// `numpy.strings.slice`: `s[start:stop:step]` of each string; `None` as in Python. In the width
/// of `a`.
pub fn slice(
    a: &Array,
    start: Option<&Array>,
    stop: Option<&Array>,
    step: Option<&Array>,
) -> Result<Array> {
    let kind = Kind::of("slice", a)?;
    let given: Vec<&Array> = [start, stop, step].into_iter().flatten().collect();
    let shape = shape_of(&[&[a][..], &given].concat())?;
    let t = texts(a, &shape)?;
    let read = |x: Option<&Array>, what| -> Result<Option<Vec<i64>>> {
        x.map(|x| ints(x, &shape, what)).transpose()
    };
    let (start, stop, step) = (
        read(start, "start")?,
        read(stop, "stop")?,
        read(step, "step")?,
    );
    let mut out = Vec::with_capacity(t.len());
    for (i, t) in t.iter().enumerate() {
        let step = step.as_ref().map_or(1, |s| s[i]);
        if step == 0 {
            return Err(Error::value("slice step cannot be zero"));
        }
        let len = t.len() as i64;
        let clamp = |x: i64| match x {
            x if x < 0 => (x + len).max(if step < 0 { -1 } else { 0 }),
            x if x >= len => {
                if step < 0 {
                    len - 1
                } else {
                    len
                }
            }
            x => x,
        };
        let (from, to) = match step > 0 {
            true => (0, len),
            false => (len - 1, -1),
        };
        let mut at = start.as_ref().map_or(from, |s| clamp(s[i]));
        let end = stop.as_ref().map_or(to, |s| clamp(s[i]));
        let mut r = Vec::new();
        while (step > 0 && at < end) || (step < 0 && at > end) {
            r.push(t[at as usize]);
            at += step;
        }
        out.push(r);
    }
    strings(kind, &out, &shape, Some(width_of(a.dtype())))
}

/// `numpy.char.join`: the characters of each string of `a` with `sep` between them.
pub fn join(sep: &Array, a: &Array) -> Result<Array> {
    let kind = Kind::all("join", &[sep, a])?;
    let shape = shape_of(&[sep, a])?;
    let (sep, t) = (texts(sep, &shape)?, texts(a, &shape)?);
    let out: Vec<Text> = t
        .iter()
        .zip(&sep)
        .map(|(t, sep)| {
            t.iter()
                .map(|&c| vec![c])
                .collect::<Vec<_>>()
                .join(&sep[..])
        })
        .collect();
    strings(kind, &out, &shape, None)
}

/// What `translate` makes of characters: their text, or `None` to leave them out.
pub type Table = HashMap<u32, Option<Vec<u32>>>;

/// `numpy.strings.translate`: each character that `table` holds replaced by its text there, or
/// left out if that is `None`; the characters of `delete` left out first. In the width of `a`.
pub fn translate(a: &Array, table: &Table, delete: &[u32]) -> Result<Array> {
    let kind = Kind::of("translate", a)?;
    let shape = a.shape().to_vec();
    let mut out = Vec::with_capacity(a.len());
    for t in texts(a, &shape)? {
        let mut r = Vec::with_capacity(t.len());
        for c in t.into_iter().filter(|c| !delete.contains(c)) {
            match table.get(&c) {
                Some(Some(to)) => r.extend_from_slice(to),
                Some(None) => {}
                None => r.push(c),
            }
        }
        out.push(r);
    }
    strings(kind, &out, &shape, Some(width_of(a.dtype())))
}

// Encodings.

#[derive(Clone, Copy, PartialEq, Eq)]
enum Codec {
    Utf8,
    Ascii,
    Latin1,
}

impl Codec {
    fn of(name: &str) -> Result<Codec> {
        let name = name.to_ascii_lowercase().replace('_', "-");
        Ok(match name.as_str() {
            "utf-8" | "utf8" | "u8" | "utf" | "cp65001" => Codec::Utf8,
            "ascii" | "us-ascii" | "646" => Codec::Ascii,
            "latin-1" | "latin1" | "latin" | "l1" | "iso-8859-1" | "iso8859-1" | "8859"
            | "cp819" => Codec::Latin1,
            _ => {
                return Err(Error::NotImplemented(
                    "encodings other than utf-8, ascii and latin-1",
                ));
            }
        })
    }

    fn name(self) -> &'static str {
        match self {
            Codec::Utf8 => "utf-8",
            Codec::Ascii => "ascii",
            Codec::Latin1 => "latin-1",
        }
    }
}

/// What to do with characters a codec cannot take: Python's `errors=`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Errors {
    Strict,
    Ignore,
    Replace,
}

impl Errors {
    fn of(name: &str) -> Result<Errors> {
        match name {
            "strict" => Ok(Errors::Strict),
            "ignore" => Ok(Errors::Ignore),
            "replace" => Ok(Errors::Replace),
            _ => Err(Error::NotImplemented(
                "errors= other than 'strict', 'ignore' and 'replace'",
            )),
        }
    }
}

/// Python's `'\xe9'` for a code point in an encoding error.
fn escaped(c: u32) -> String {
    match c {
        0..0x100 => format!("'\\x{c:02x}'"),
        0x100..0x10000 => format!("'\\u{c:04x}'"),
        _ => format!("'\\U{c:08x}'"),
    }
}

/// `numpy.strings.encode`: `str_` to `bytes_` in `encoding`.
pub fn encode(a: &Array, encoding: &str, errors: &str) -> Result<Array> {
    if Kind::of("encode", a)? != Kind::Str {
        return Err(Error::Type("encode takes only str arrays".into()));
    }
    let (codec, errors) = (Codec::of(encoding)?, Errors::of(errors)?);
    let limit = match codec {
        Codec::Utf8 => 0x11_0000,
        Codec::Ascii => 0x80,
        Codec::Latin1 => 0x100,
    };
    let shape = a.shape().to_vec();
    let mut out = Vec::with_capacity(a.len());
    for t in texts(a, &shape)? {
        let mut r = Text::new();
        for (at, &c) in t.iter().enumerate() {
            let ch = char::from_u32(c).filter(|_| c < limit);
            match (ch, errors) {
                (Some(ch), _) if codec == Codec::Utf8 => {
                    let mut buf = [0; 4];
                    r.extend(ch.encode_utf8(&mut buf).bytes().map(u32::from));
                }
                (Some(_), _) => r.push(c),
                (None, Errors::Ignore) => {}
                (None, Errors::Replace) => r.push(u32::from(b'?')),
                (None, Errors::Strict) => {
                    let why = match codec {
                        Codec::Utf8 => "surrogates not allowed".to_string(),
                        _ => format!("ordinal not in range({limit})"),
                    };
                    return Err(Error::Value(format!(
                        "'{}' codec can't encode character {} in position {at}: {why}",
                        codec.name(),
                        escaped(c)
                    )));
                }
            }
        }
        out.push(r);
    }
    strings(Kind::Bytes, &out, &shape, None)
}

/// `numpy.strings.decode`: `bytes_` to `str_` from `encoding`.
pub fn decode(a: &Array, encoding: &str, errors: &str) -> Result<Array> {
    if Kind::of("decode", a)? != Kind::Bytes {
        return Err(Error::Type("decode takes only bytes arrays".into()));
    }
    let (codec, errors) = (Codec::of(encoding)?, Errors::of(errors)?);
    let shape = a.shape().to_vec();
    let mut out = Vec::with_capacity(a.len());
    for t in texts(a, &shape)? {
        let bytes: Vec<u8> = t.iter().map(|&c| c as u8).collect();
        let mut r = Text::new();
        let bad = |at: usize, why: &str| {
            Error::Value(format!(
                "'{}' codec can't decode byte 0x{:02x} in position {at}: {why}",
                codec.name(),
                bytes[at]
            ))
        };
        match codec {
            Codec::Latin1 => r = t,
            Codec::Ascii => {
                for (at, &b) in bytes.iter().enumerate() {
                    match (b.is_ascii(), errors) {
                        (true, _) => r.push(u32::from(b)),
                        (false, Errors::Ignore) => {}
                        (false, Errors::Replace) => r.push(0xfffd),
                        (false, Errors::Strict) => {
                            return Err(bad(at, "ordinal not in range(128)"));
                        }
                    }
                }
            }
            Codec::Utf8 => {
                let mut at = 0;
                for chunk in bytes.utf8_chunks() {
                    r.extend(chunk.valid().chars().map(u32::from));
                    at += chunk.valid().len();
                    if chunk.invalid().is_empty() {
                        continue;
                    }
                    match errors {
                        Errors::Ignore => {}
                        Errors::Replace => r.push(0xfffd),
                        Errors::Strict => {
                            let lead = bytes[at];
                            let why = if at + chunk.invalid().len() == bytes.len()
                                && matches!(lead, 0xc2..=0xf4)
                            {
                                "unexpected end of data"
                            } else if matches!(lead, 0x80..=0xc1 | 0xf5..) {
                                "invalid start byte"
                            } else {
                                "invalid continuation byte"
                            };
                            return Err(bad(at, why));
                        }
                    }
                    at += chunk.invalid().len();
                }
            }
        }
        out.push(r);
    }
    strings(Kind::Str, &out, &shape, None)
}

// Formatting.

/// One value of the right operand of `mod`.
enum Value {
    Number(Scalar),
    Text(Kind, Text),
}

impl Value {
    fn type_name(&self) -> String {
        match self {
            Value::Number(s) => format!("numpy.{}", s.dtype().name()),
            Value::Text(Kind::Str, _) => "numpy.str_".into(),
            Value::Text(Kind::Bytes, _) => "numpy.bytes_".into(),
        }
    }

    /// The value as an integer for `%d` (`index` for `%x`, `%o` and `%c`, which refuse floats).
    fn integer(&self, conv: char, index: bool) -> Result<i128> {
        let refuse = |what: &str| {
            Error::Type(format!(
                "%{conv} format: {what} is required, not {}",
                self.type_name()
            ))
        };
        let what = if index { "an integer" } else { "a real number" };
        let Value::Number(s) = self else {
            return Err(refuse(what));
        };
        Ok(match *s {
            Scalar::Bool(b) => i128::from(b),
            s if s.dtype().is_integer() => match s.cast_unsafe(DType::I64)? {
                Scalar::I64(v) if s.dtype() != DType::U64 => i128::from(v),
                _ => match s.cast_unsafe(DType::U64)? {
                    Scalar::U64(v) => i128::from(v),
                    _ => return Err(Error::InvalidValue),
                },
            },
            s if s.dtype().is_float() && !index => {
                let Scalar::F64(v) = s.cast_unsafe(DType::F64)? else {
                    return Err(Error::InvalidValue);
                };
                if v.is_nan() {
                    return Err(Error::value("cannot convert float NaN to integer"));
                }
                if v.is_infinite() || v.abs() >= 1e38 {
                    return Err(Error::Overflow);
                }
                v.trunc() as i128
            }
            _ => return Err(refuse(what)),
        })
    }

    fn float(&self, conv: char) -> Result<f64> {
        match self {
            Value::Number(s) if !s.dtype().is_complex() => match s.cast_unsafe(DType::F64)? {
                Scalar::F64(v) => Ok(v),
                _ => Err(Error::InvalidValue),
            },
            _ => Err(Error::Type(format!(
                "%{conv} format: a real number is required, not {}",
                self.type_name()
            ))),
        }
    }
}

/// One conversion of a format: `%-08.3f`.
#[derive(Default)]
struct Spec {
    left: bool,
    plus: bool,
    space: bool,
    alt: bool,
    zero: bool,
    width: usize,
    precision: Option<usize>,
}

impl Spec {
    /// `digits` with its `sign` (and prefix), padded to the width.
    fn pad(&self, sign: &str, digits: &str, numeric: bool) -> String {
        let n = sign.chars().count() + digits.chars().count();
        let fill = self.width.saturating_sub(n);
        if self.left {
            format!("{sign}{digits}{}", " ".repeat(fill))
        } else if self.zero && numeric {
            format!("{sign}{}{digits}", "0".repeat(fill))
        } else {
            format!("{}{sign}{digits}", " ".repeat(fill))
        }
    }

    fn sign(&self, negative: bool) -> &'static str {
        match (negative, self.plus, self.space) {
            (true, _, _) => "-",
            (false, true, _) => "+",
            (false, false, true) => " ",
            _ => "",
        }
    }

    fn integer(&self, v: i128, conv: char) -> String {
        let m = v.unsigned_abs();
        let (mut digits, prefix) = match conv {
            'x' => (format!("{m:x}"), "0x"),
            'X' => (format!("{m:X}"), "0X"),
            'o' => (format!("{m:o}"), "0o"),
            _ => (m.to_string(), ""),
        };
        if let Some(p) = self.precision
            && digits.len() < p
        {
            digits = format!("{}{digits}", "0".repeat(p - digits.len()));
        }
        let prefix = if self.alt { prefix } else { "" };
        self.pad(&format!("{}{prefix}", self.sign(v < 0)), &digits, true)
    }

    fn float(&self, v: f64, conv: char) -> String {
        let sign = self.sign(v.is_sign_negative());
        let upper = conv.is_ascii_uppercase();
        if !v.is_finite() {
            let word = if v.is_nan() { "nan" } else { "inf" };
            let word = if upper {
                word.to_uppercase()
            } else {
                word.into()
            };
            return self.pad(sign, &word, false);
        }
        let p = self.precision.unwrap_or(6);
        let digits = match conv.to_ascii_lowercase() {
            'e' => exp_form(v.abs(), p, self.alt),
            'f' => {
                let s = format!("{:.p$}", v.abs());
                if self.alt && p == 0 { s + "." } else { s }
            }
            _ => {
                let p = p.max(1);
                let x = exp_of(v.abs(), p - 1);
                let s = if (-4..p as i32).contains(&x) {
                    format!("{:.*}", (p as i32 - 1 - x) as usize, v.abs())
                } else {
                    exp_form(v.abs(), p - 1, self.alt)
                };
                if self.alt {
                    if s.contains('.') { s } else { s + "." }
                } else {
                    trim_zeros(&s)
                }
            }
        };
        let digits = if upper { digits.to_uppercase() } else { digits };
        self.pad(sign, &digits, true)
    }
}

/// The decimal exponent of `v` written with `p` digits after the point.
fn exp_of(v: f64, p: usize) -> i32 {
    let s = format!("{v:.p$e}");
    s.rsplit('e')
        .next()
        .and_then(|x| x.parse().ok())
        .unwrap_or(0)
}

/// `v` as `%.{p}e` writes it: `1.500000e+00`.
fn exp_form(v: f64, p: usize, alt: bool) -> String {
    let s = format!("{v:.p$e}");
    let (m, x) = s.split_once('e').unwrap_or((&s, "0"));
    let x: i32 = x.parse().unwrap_or(0);
    let dot = if alt && p == 0 { "." } else { "" };
    format!("{m}{dot}e{}{:02}", if x < 0 { '-' } else { '+' }, x.abs())
}

/// `%g` without the trailing zeros of its mantissa.
fn trim_zeros(s: &str) -> String {
    let (m, x) = match s.find('e') {
        Some(i) => s.split_at(i),
        None => (s, ""),
    };
    let m = if m.contains('.') {
        m.trim_end_matches('0').trim_end_matches('.')
    } else {
        m
    };
    format!("{m}{x}")
}

/// `format % value` as Python writes it, for the conversions `%s %d %i %u %x %X %o %e %E %f %F %g
/// %G %c %%`.
fn format_one(kind: Kind, format: &[u32], value: &Value) -> Result<Text> {
    let mut out = Text::new();
    let mut used = false;
    let mut i = 0;
    let at = |i: usize| format.get(i).and_then(|&c| char::from_u32(c));
    while i < format.len() {
        if at(i) != Some('%') {
            out.push(format[i]);
            i += 1;
            continue;
        }
        i += 1;
        let mut spec = Spec::default();
        while let Some(c @ ('-' | '+' | ' ' | '#' | '0')) = at(i) {
            match c {
                '-' => spec.left = true,
                '+' => spec.plus = true,
                ' ' => spec.space = true,
                '#' => spec.alt = true,
                _ => spec.zero = true,
            }
            i += 1;
        }
        let number = |i: &mut usize| {
            let mut n = 0usize;
            while let Some(d) = at(*i).and_then(|c| c.to_digit(10)) {
                n = n.saturating_mul(10).saturating_add(d as usize);
                *i += 1;
            }
            n
        };
        spec.width = kind.room(number(&mut i) as i128)?;
        if at(i) == Some('.') {
            i += 1;
            spec.precision = Some(number(&mut i));
        }
        while matches!(at(i), Some('h' | 'l' | 'L')) {
            i += 1;
        }
        let Some(conv) = at(i) else {
            return Err(Error::value("incomplete format"));
        };
        i += 1;
        if conv == '%' {
            out.push(u32::from(b'%'));
            continue;
        }
        if matches!(conv, '(' | '*') {
            return Err(Error::NotImplemented(
                "mod with mapping keys or '*' in the format",
            ));
        }
        if used {
            return Err(Error::Type("not enough arguments for format string".into()));
        }
        used = true;
        let text: Text = match conv {
            's' => {
                let t = match (value, kind) {
                    (Value::Text(k, t), _) if *k == kind => t.clone(),
                    (Value::Text(Kind::Bytes, t), Kind::Str) => {
                        let b: Vec<u8> = t.iter().map(|&c| c as u8).collect();
                        crate::strings::quote_bytes(&b)
                            .chars()
                            .map(u32::from)
                            .collect()
                    }
                    (Value::Number(s), Kind::Str) => crate::strings::scalar_text(*s)
                        .chars()
                        .map(u32::from)
                        .collect(),
                    _ => {
                        return Err(Error::Type(format!(
                            "%b requires a bytes-like object, not '{}'",
                            value.type_name()
                        )));
                    }
                };
                let t = &t[..t.len().min(spec.precision.unwrap_or(usize::MAX))];
                let fill = vec![u32::from(b' '); spec.width.saturating_sub(t.len())];
                if spec.left {
                    [t, &fill].concat()
                } else {
                    [&fill, t].concat()
                }
            }
            'c' => {
                let c = match value {
                    Value::Text(_, t) if t.len() == 1 => t[0],
                    Value::Text(..) => {
                        return Err(Error::Type(
                            "%c requires an int or a unicode character".into(),
                        ));
                    }
                    v => {
                        let c = v.integer('c', true)?;
                        let limit = if kind == Kind::Str { 0x11_0000 } else { 0x100 };
                        u32::try_from(c)
                            .ok()
                            .filter(|&c| c < limit)
                            .ok_or(Error::Overflow)?
                    }
                };
                let fill = vec![u32::from(b' '); spec.width.saturating_sub(1)];
                if spec.left {
                    [&[c][..], &fill].concat()
                } else {
                    [&fill, &[c][..]].concat()
                }
            }
            'd' | 'i' | 'u' => spec
                .integer(value.integer(conv, false)?, 'd')
                .chars()
                .map(u32::from)
                .collect(),
            'x' | 'X' | 'o' => spec
                .integer(value.integer(conv, true)?, conv)
                .chars()
                .map(u32::from)
                .collect(),
            'e' | 'E' | 'f' | 'F' | 'g' | 'G' => spec
                .float(value.float(conv)?, conv)
                .chars()
                .map(u32::from)
                .collect(),
            'r' | 'a' => return Err(Error::NotImplemented("mod with %r and %a")),
            c => {
                return Err(Error::Value(format!(
                    "unsupported format character '{c}' (0x{:x}) at index {}",
                    u32::from(c),
                    i - 1
                )));
            }
        };
        out.extend(text);
    }
    // Python reads a numpy number as a mapping (it has `__getitem__`), which a format without
    // conversions does not use.
    if !used && !matches!(value, Value::Number(_)) {
        return Err(Error::Type(
            "not all arguments converted during string formatting".into(),
        ));
    }
    Ok(out)
}

/// `numpy.strings.mod`: each string of `a` as a `%` format of the matching value of `values`,
/// which may be strings or numbers.
pub fn mod_(a: &Array, values: &Array) -> Result<Array> {
    let kind = Kind::of("mod", a)?;
    let shape = shape_of(&[a, values])?;
    let t = texts(a, &shape)?;
    let values: Vec<Value> = match values.dtype() {
        DType::Str(_) => texts(values, &shape)?
            .into_iter()
            .map(|t| Value::Text(Kind::Str, t))
            .collect(),
        DType::Bytes(_) => texts(values, &shape)?
            .into_iter()
            .map(|t| Value::Text(Kind::Bytes, t))
            .collect(),
        d if d.is_numeric() => {
            let mut v = Vec::with_capacity(t.len());
            values
                .broadcast_to(&shape)?
                .for_each_scalar(|_, s| v.push(Value::Number(s)))?;
            v
        }
        d => {
            return Err(Error::NotYet {
                op: "mod with values of this dtype",
                dtype: d,
            });
        }
    };
    let out = t
        .iter()
        .zip(&values)
        .map(|(t, v)| format_one(kind, t, v))
        .collect::<Result<Vec<_>>>()?;
    strings(kind, &out, &shape, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Array {
        Array::from_strs(v, &[v.len()]).unwrap()
    }

    fn i(v: i64) -> Array {
        Array::from_vec(vec![v], &[]).unwrap()
    }

    #[test]
    fn cases_as_python() {
        let a = s(&["ΌΣΟΣ σ", "ǆa ßx", "hello wORLD"]);
        let up = |h| recase(&a, h).unwrap().to_strings().unwrap();
        assert_eq!(up(Case::Lower), ["όσος σ", "ǆa ßx", "hello world"]);
        assert_eq!(up(Case::Title), ["Όσος Σ", "ǅa Ssx", "Hello World"]);
        assert_eq!(up(Case::Capitalize), ["Όσος σ", "ǅa ßx", "Hello world"]);
        assert_eq!(up(Case::SwapCase), ["όσος Σ", "ǄA SSX", "HELLO World"]);
        let t = is(&s(&["Ab Cd", "ab", "", "AB1", "x\u{2163}"]), Class::Title).unwrap();
        assert_eq!(
            t.to_vec::<RawBool>()
                .unwrap()
                .iter()
                .map(|b| bool::from(*b))
                .collect::<Vec<_>>(),
            [true, false, false, false, false]
        );
    }

    #[test]
    fn searches_as_python() {
        let a = s(&["abcabc"]);
        let f = |sub, st, en, h| find(&a, &s(&[sub]), &i(st), &i(en), h).unwrap();
        assert_eq!(
            f("c", 0, i64::MAX, Find::RFind).to_vec::<i64>().unwrap(),
            [5]
        );
        assert_eq!(f("c", 0, -1, Find::RFind).to_vec::<i64>().unwrap(), [2]);
        assert_eq!(
            f("", 7, i64::MAX, Find::Find).to_vec::<i64>().unwrap(),
            [-1]
        );
        assert_eq!(
            f("", 1, i64::MAX, Find::Count).to_vec::<i64>().unwrap(),
            [6]
        );
        assert!(find(&a, &s(&["x"]), &i(0), &i(9), Find::Index).is_err());
    }

    #[test]
    fn building_as_python() {
        let r = replace(&s(&["aaa", "ab"]), &s(&[""]), &s(&["-"]), &i(2)).unwrap();
        assert_eq!(r.to_strings().unwrap(), ["-a-aa", "-a-b"]);
        let z = zfill(&s(&["-1", "+", "abc"]), &i(4)).unwrap();
        assert_eq!(z.to_strings().unwrap(), ["-001", "+000", "0abc"]);
        let c = justify(&s(&["ab", "c"]), &i(5), &s(&["*"]), Justify::Center).unwrap();
        assert_eq!(c.to_strings().unwrap(), ["**ab*", "**c**"]);
        let sl = slice(&s(&["abcdef"]), None, None, Some(&i(-2))).unwrap();
        assert_eq!(sl.to_strings().unwrap(), ["fdb"]);
        let m = mod_(
            &s(&["%5.2f|%-4d|", "%x %s"]),
            &Array::from_vec(vec![2.5, 255.0], &[2]).unwrap(),
        );
        assert!(m.is_err());
        let m = mod_(
            &s(&["%+.3e", "%g", "%#o"]),
            &Array::from_vec(vec![12345i64, 100000000, 8], &[3]).unwrap(),
        )
        .unwrap();
        assert_eq!(m.to_strings().unwrap(), ["+1.234e+04", "1e+08", "0o10"]);
    }
}
