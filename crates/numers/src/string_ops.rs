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
use crate::print::{exact_fixed, exact_sci};
use crate::vstring::{self, VString};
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
            DType::Str(_) | DType::VString(_) => Ok(Kind::Str),
            DType::Bytes(_) => Ok(Kind::Bytes),
            d => Err(Error::Type(format!(
                "string operation '{op}' on non-string array of dtype {d}: ufunc '{op}' did not contain a \
                 loop for it"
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
        (DType::Str(_), DType::Str(_) | DType::VString(_)) | (DType::Bytes(_), DType::Bytes(_)) => {
            Ok(x.clone())
        }
        (DType::Str(_), _) => x.astype(DType::Str(0)),
        (DType::Bytes(_), _) => x.astype(DType::Bytes(0)),
        _ => Ok(x.clone()),
    }
}

fn shape_of(arrays: &[&Array]) -> Result<Vec<usize>> {
    let shapes: Vec<&[usize]> = arrays.iter().map(|a| a.shape()).collect();
    let shape = broadcast_many(&shapes)?.to_vec();
    // Every function keeps at least this much for each string.
    crate::memory::elements::<[usize; 2]>(&shape)?;
    Ok(shape)
}

/// The dtype of the first `StringDType` of `arrays`, merged with that of the others.
fn var(arrays: &[&Array]) -> Result<Option<VString>> {
    let mut found: Option<VString> = None;
    for a in arrays {
        if let DType::VString(spec) = a.dtype() {
            found = Some(found.map_or(Ok(spec), |f| f.merge(spec))?);
        }
    }
    Ok(found)
}

/// Which strings of the broadcast `shape` have a missing value among those of `arrays`; `None`
/// if none does.
fn missing(arrays: &[&Array], shape: &[usize]) -> Result<Option<Vec<bool>>> {
    let mut found: Option<Vec<bool>> = None;
    for a in arrays.iter().filter(|a| a.dtype().is_vstring()) {
        let values = vstring::values(&a.broadcast_to(shape)?)?;
        if values.iter().any(Option::is_none) {
            let found = found.get_or_insert_with(|| vec![false; values.len()]);
            values
                .iter()
                .zip(found)
                .for_each(|(v, f)| *f |= v.is_none());
        }
    }
    Ok(found)
}

/// [`missing`], or `error` if there are missing values that the function cannot take: any, or
/// with `nan_passes` those that are not like NaN.
fn gaps(
    arrays: &[&Array],
    shape: &[usize],
    nan_passes: bool,
    error: impl FnOnce() -> Error,
) -> Result<Option<Vec<bool>>> {
    let found = missing(arrays, shape)?;
    if found.is_some() && !(nan_passes && var(arrays)?.is_some_and(VString::nan_like)) {
        return Err(error());
    }
    Ok(found)
}

fn no_nulls(op: &str) -> Error {
    Error::Value(format!("Null values are not supported arguments for {op}"))
}

/// The strings of an array without their padding, all in one buffer: `t[i]` is the `i`th.
struct Texts {
    chars: Vec<u32>,
    /// Where each string of the array ends in `chars`.
    ends: Vec<usize>,
    /// Which string of the array is each of the broadcast shape, if that differs; empty if
    /// one string stands for all.
    index: Option<Vec<usize>>,
    /// The number of strings of the broadcast shape.
    len: usize,
}

impl Texts {
    /// None yet, room for `n`.
    fn with_capacity(n: usize) -> Texts {
        Texts {
            chars: Vec::new(),
            ends: Vec::with_capacity(n),
            index: None,
            len: 0,
        }
    }

    /// Room for `more` characters, or NumPy's `MemoryError`.
    fn reserve(&mut self, more: usize) -> Result<()> {
        self.chars
            .try_reserve(more)
            .map_err(|_| crate::memory::out_of_memory(more.saturating_mul(4)))
    }

    /// Adds `t` as the next string.
    fn push(&mut self, t: &[u32]) {
        self.chars.extend_from_slice(t);
        self.ends.push(self.chars.len());
    }

    fn len(&self) -> usize {
        match self.index {
            Some(_) => self.len,
            None => self.ends.len(),
        }
    }

    fn iter(&self) -> impl Iterator<Item = &[u32]> {
        (0..self.len()).map(|i| &self[i])
    }
}

impl std::ops::Index<usize> for Texts {
    type Output = [u32];

    fn index(&self, i: usize) -> &[u32] {
        let i = match &self.index {
            Some(x) if x.is_empty() => 0,
            Some(x) => x[i],
            None => i,
        };
        let start = if i == 0 { 0 } else { self.ends[i - 1] };
        &self.chars[start..self.ends[i]]
    }
}

impl<T: AsRef<[u32]>> FromIterator<T> for Texts {
    fn from_iter<I: IntoIterator<Item = T>>(items: I) -> Texts {
        let mut out = Texts::with_capacity(0);
        items.into_iter().for_each(|t| out.push(t.as_ref()));
        out
    }
}

impl<'a> IntoIterator for &'a Texts {
    type Item = &'a [u32];
    type IntoIter = Box<dyn Iterator<Item = &'a [u32]> + 'a>;

    fn into_iter(self) -> Self::IntoIter {
        Box::new(self.iter())
    }
}

/// The strings of `a`, broadcast to `shape`, without their padding. Each string of `a` is read
/// once, however often broadcasting repeats it.
fn texts(a: &Array, shape: &[usize]) -> Result<Texts> {
    crate::memory::elements::<[usize; 2]>(shape)?;
    let index = match a.shape() == shape {
        true => None,
        // One string for all needs no index, see `Texts::index`.
        false if a.len() == 1 => Some(Vec::new()),
        false => {
            let n = a.len() as i64;
            let at = Array::from_vec((0..n).collect::<Vec<i64>>(), a.shape())?;
            let at = at.broadcast_to(shape)?.to_vec::<i64>();
            Some(
                at.ok_or(Error::InvalidValue)?
                    .into_iter()
                    .map(|i| i as usize)
                    .collect(),
            )
        }
    };
    let mut t = Texts::with_capacity(a.len());
    if a.dtype().is_vstring() {
        // A missing value reads as empty: the callers have said what becomes of it.
        for v in vstring::values(a)? {
            let v = v.as_deref().unwrap_or("");
            t.reserve(v.len())?;
            t.chars.extend(v.chars().map(u32::from));
            t.ends.push(t.chars.len());
        }
    } else if let Some(rows) = Rows::of(a)? {
        t.reserve(a.len())?;
        rows.iter().for_each(|x| t.push(x));
    } else {
        let str = matches!(a.dtype(), DType::Str(_));
        for b in a.try_element_bytes()? {
            decode_into(str, b, &mut t.chars);
            t.ends.push(t.chars.len());
        }
    }
    t.index = index;
    t.len = shape.iter().product();
    Ok(t)
}

/// The strings of a `str_` array where they lie, for the usual array: contiguous, in native byte
/// order, and not of width 0.
pub(crate) struct Rows {
    units: Array,
    width: usize,
}

impl Rows {
    pub(crate) fn of(a: &Array) -> Result<Option<Rows>> {
        let DType::Str(width @ 1..) = a.dtype() else {
            return Ok(None);
        };
        if a.ndim() == 0 || a.is_empty() || !a.dtype().is_native() || !a.is_c_contiguous() {
            return Ok(None);
        }
        Ok(Some(Rows {
            units: a.view_as(DType::U32)?,
            width: width as usize,
        }))
    }

    /// Each string without its padding.
    pub(crate) fn iter(&self) -> impl Iterator<Item = &[u32]> + Clone {
        let units: &[u32] = self.units.as_slice().expect("contiguous code units");
        units.chunks_exact(self.width).map(unpadded)
    }
}

/// `t` without the zeros at its end.
#[inline]
fn unpadded(t: &[u32]) -> &[u32] {
    let mut n = t.len();
    while n > 0 && t[n - 1] == 0 {
        n -= 1;
    }
    &t[..n]
}

/// A `str_` array of `shape` of `n` strings `width` wide, which `write` puts into zeros.
pub(crate) fn written(
    shape: &[usize],
    n: usize,
    width: usize,
    write: impl FnOnce(std::slice::ChunksExactMut<'_, u32>),
) -> Result<Array> {
    let to = Kind::Str.dtype(width)?;
    let width = width_of(to);
    crate::memory::check(n, width.saturating_mul(4))?;
    let mut v = vec![0u32; n * width];
    write(v.chunks_exact_mut(width));
    let flat = Array::from_vec(v, &[n * width])?;
    flat.view_as(to)?.reshape(shape).ok_or(Error::InvalidValue)
}

/// Copies the few characters of `from` to the start of `to`: sooner than a call would.
#[inline]
pub(crate) fn put(to: &mut [u32], from: &[u32]) {
    if from.len() > 32 {
        return to[..from.len()].copy_from_slice(from);
    }
    for (o, &c) in to.iter_mut().zip(from) {
        *o = c;
    }
}

/// Appends the characters of the element `b` of a `str_` array (`str`) or a `bytes_` one.
fn decode_into(str: bool, b: &[u8], out: &mut Vec<u32>) {
    if str {
        let (units, _) = b.as_chunks::<4>();
        let n = units
            .iter()
            .rposition(|u| *u != [0; 4])
            .map_or(0, |i| i + 1);
        out.extend(units[..n].iter().map(|&u| u32::from_ne_bytes(u)));
    } else {
        out.extend(crate::strings::trimmed(b).iter().map(|&b| u32::from(b)));
    }
}

/// Calls `f` with the index and the text of each string of `a` broadcast to `shape`. Strings of
/// `a` are read one at a time, not all into memory first.
fn each_text(
    a: &Array,
    shape: &[usize],
    mut f: impl FnMut(usize, &[u32]) -> Result<()>,
) -> Result<()> {
    crate::memory::elements::<[usize; 2]>(shape)?;
    if a.shape() != shape || a.dtype().is_vstring() {
        let t = texts(a, shape)?;
        return t.iter().enumerate().try_for_each(|(i, t)| f(i, t));
    }
    if let Some(rows) = Rows::of(a)? {
        return rows.iter().enumerate().try_for_each(|(i, t)| f(i, t));
    }
    let str = matches!(a.dtype(), DType::Str(_));
    let mut buf = Vec::new();
    for (i, b) in a.try_element_bytes()?.into_iter().enumerate() {
        buf.clear();
        decode_into(str, b, &mut buf);
        f(i, &buf)?;
    }
    Ok(())
}

/// The integers of `a` broadcast to `shape`; `what` names the operand in the error for others.
fn ints(a: &Array, shape: &[usize], what: &str) -> Result<Ints> {
    let d = a.dtype();
    if !(d.is_integer() || d == DType::Bool) {
        return Err(Error::Type(format!(
            "unsupported type {d} for operand '{what}'"
        )));
    }
    let len = shape.iter().product();
    // One integer for all is not copied out for each string.
    let a = match a.len() {
        1 => a.clone(),
        _ => a.broadcast_to(shape)?,
    };
    let v = a.astype(DType::I64)?.to_vec().ok_or(Error::InvalidValue)?;
    Ok(Ints { v, len })
}

/// Integers broadcast to a shape: all of them, or the one that stands for all.
struct Ints {
    v: Vec<i64>,
    len: usize,
}

impl Ints {
    fn len(&self) -> usize {
        self.len
    }

    /// The sum of the integers that are positive.
    fn total(&self) -> usize {
        (0..self.len).fold(0, |n, i| {
            n.saturating_add(usize::try_from(self[i]).unwrap_or(0))
        })
    }
}

impl std::ops::Index<usize> for Ints {
    type Output = i64;

    fn index(&self, i: usize) -> &i64 {
        match self.v.len() {
            1 => &self.v[0],
            _ => &self.v[i],
        }
    }
}

/// The width of the string dtype `d`.
fn width_of(d: DType) -> usize {
    crate::strings::width(d).unwrap_or(0) as usize
}

/// An array of `kind` holding `items`, `width` characters wide or as wide as the longest. If one
/// of the operands `like` is a `StringDType`, so is the result, without a width and with the
/// missing values of the operands.
fn strings(
    kind: Kind,
    like: &[&Array],
    items: &Texts,
    shape: &[usize],
    width: Option<usize>,
) -> Result<Array> {
    if let Some(spec) = var(like)?.filter(|_| kind == Kind::Str) {
        let gone = missing(like, shape)?;
        let values: Vec<vstring::Value> = items
            .iter()
            .enumerate()
            .map(|(i, t)| {
                (!gone.as_ref().is_some_and(|g| g[i])).then(|| {
                    let text = t.iter().filter_map(|&c| char::from_u32(c));
                    text.collect::<String>().into()
                })
            })
            .collect();
        return vstring::from_values(spec, shape, &values);
    }
    let n = width.unwrap_or_else(|| items.iter().map(<[u32]>::len).max().unwrap_or(0));
    let to = kind.dtype(n)?;
    let n = width_of(to);
    crate::memory::check(items.len(), n.saturating_mul(4))?;
    // Made as code units and seen as strings, so that the buffer is not copied again.
    let flat = match kind {
        Kind::Str => {
            let mut v = vec![0u32; items.len() * n];
            for (t, o) in items.iter().zip(v.chunks_exact_mut(n)) {
                let t = &t[..t.len().min(n)];
                o[..t.len()].copy_from_slice(t);
            }
            Array::from_vec(v, &[items.len() * n])?
        }
        Kind::Bytes => {
            let mut v = vec![0u8; items.len() * n];
            for (t, o) in items.iter().zip(v.chunks_exact_mut(n)) {
                t.iter().zip(o).for_each(|(&c, o)| *o = c as u8);
            }
            Array::from_vec(v, &[items.len() * n])?
        }
    };
    flat.view_as(to)?.reshape(shape).ok_or(Error::InvalidValue)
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

/// The value of `c` if it is a decimal digit of any script.
pub(crate) fn decimal(c: char) -> Option<u8> {
    let c = u32::from(c);
    let (pairs, _) = ucd::DECIMAL.as_chunks::<2>();
    let i = pairs.partition_point(|p| p[1] < c);
    // Each range is whole runs of 0 to 9.
    let p = pairs.get(i).filter(|p| p[0] <= c)?;
    Some(((c - p[0]) % 10) as u8)
}

/// Whether the character `c` is in `class`.
fn has(kind: Kind, class: Class, c: u32) -> bool {
    // ASCII is the same for both kinds but for the separators 0x1c to 0x1f, space to `str`.
    if kind == Kind::Bytes || c < 0x80 {
        let b = u8::try_from(c).unwrap_or(0x80);
        return match class {
            Class::Alpha => b.is_ascii_alphabetic(),
            Class::Digit | Class::Decimal | Class::Numeric => b.is_ascii_digit(),
            Class::Space if kind == Kind::Str && (0x1c..=0x1f).contains(&b) => true,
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
    let shape = shape_of(&[a])?;
    let gone = gaps(&[a], &shape, true, || {
        Error::value("Cannot use this function with a null that is not a nan-like value")
    })?;
    let mut v = Vec::with_capacity(a.len());
    each_text(a, &shape, |_, t| {
        v.push(test(kind, class, t));
        Ok(())
    })?;
    if let Some(gone) = gone {
        v.iter_mut().zip(gone).for_each(|(v, gone)| *v &= !gone);
    }
    bools(v.into_iter(), &shape)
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

/// Appends `t` in the case `how` to `out`.
fn recased(kind: Kind, how: Case, t: &[u32], out: &mut Text) {
    let mut previous = false;
    for (i, &c) in t.iter().enumerate() {
        match how {
            Case::Upper => push_upper(kind, c, out),
            Case::Lower => push_lower(kind, t, i, out),
            Case::SwapCase if has(kind, Class::Upper, c) => push_lower(kind, t, i, out),
            Case::SwapCase if has(kind, Class::Lower, c) => push_upper(kind, c, out),
            Case::SwapCase => out.push(c),
            Case::Capitalize if i == 0 => push_title(kind, c, out),
            Case::Capitalize => push_lower(kind, t, i, out),
            Case::Title => {
                if previous {
                    push_lower(kind, t, i, out);
                } else {
                    push_title(kind, c, out);
                }
                previous = is_cased(kind, c);
            }
        }
    }
}

/// `numpy.strings.upper`, `lower`, `swapcase`, `capitalize` and `title`, in the width of `a`.
pub fn recase(a: &Array, how: Case) -> Result<Array> {
    let kind = Kind::of("upper", a)?;
    let shape = shape_of(&[a])?;
    gaps(&[a], &shape, false, || {
        Error::dtype("str methods do not apply to a null value")
    })?;
    let mut out = Texts::with_capacity(a.len());
    each_text(a, &shape, |_, t| {
        recased(kind, how, t, &mut out.chars);
        out.ends.push(out.chars.len());
        Ok(())
    })?;
    strings(kind, &[a], &out, &shape, Some(width_of(a.dtype())))
}

/// `numpy.strings.str_len`: the number of characters of each string.
pub fn str_len(a: &Array) -> Result<Array> {
    Kind::of("str_len", a)?;
    let shape = shape_of(&[a])?;
    gaps(&[a], &shape, false, || {
        Error::value("The length of a null string is undefined")
    })?;
    let mut n = Vec::with_capacity(a.len());
    each_text(a, &shape, |_, t| {
        n.push(t.len() as i64);
        Ok(())
    })?;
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
    let n = (t.len() + 1).checked_sub(sub.len())?;
    let (first, rest) = (sub[0], &sub[1..]);
    let hit = |&i: &usize| t[i] == first && t[i + 1..i + sub.len()] == *rest;
    if last {
        (0..n).rev().find(hit)
    } else {
        (0..n).find(hit)
    }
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
    let affix = matches!(how, Find::StartsWith | Find::EndsWith);
    let gone = gaps(&[a, sub], &shape, affix, || {
        Error::Value(match how {
            Find::Index | Find::RIndex => "substring not found".into(),
            Find::StartsWith => "'startswith' not supported for null values that are not nan-like \
                                 or strings."
                .into(),
            Find::EndsWith => "'endswith' not supported for null values that are not nan-like \
                               or strings."
                .into(),
            _ => "'find' not supported for null values that are not strings.".into(),
        })
    })?;
    let s = texts(sub, &shape)?;
    let (start, end) = (ints(start, &shape, "start")?, ints(end, &shape, "end")?);
    if affix
        && gone.is_none()
        && sub.len() == 1
        && let ([from], [to]) = (&start.v[..], &end.v[..])
        && *from == 0
        && *to >= i64::from(i32::MAX)
        && a.shape() == shape
        && let Some(rows) = Rows::of(a)?
    {
        // One affix for all, and nothing cut off.
        let (starts, first) = (how == Find::StartsWith, &s[0]);
        return bools(
            rows.iter().map(|t| match starts {
                true => t.starts_with(first),
                false => t.ends_with(first),
            }),
            &shape,
        );
    }
    let mut found = Vec::with_capacity(s.len());
    each_text(a, &shape, |i, t| {
        let (from, to) = bounds(t.len(), start[i], end[i]);
        let window = (to - from >= s[i].len() as i64).then(|| &t[from as usize..to as usize]);
        let at = |last| window.and_then(|w| position(w, &s[i], last));
        let n = match how {
            Find::StartsWith => i64::from(window.is_some_and(|w| w.starts_with(&s[i]))),
            Find::EndsWith => i64::from(window.is_some_and(|w| w.ends_with(&s[i]))),
            Find::Count => window.map_or(0, |w| count(w, &s[i]) as i64),
            Find::Find | Find::Index => at(false).map_or(-1, |p| p as i64 + from),
            _ => at(true).map_or(-1, |p| p as i64 + from),
        };
        if n < 0 && matches!(how, Find::Index | Find::RIndex) {
            return Err(Error::value("substring not found"));
        }
        found.push(n);
        Ok(())
    })?;
    if let Some(gone) = gone {
        found.iter_mut().zip(gone).for_each(|(n, gone)| {
            if gone {
                *n = 0;
            }
        });
    }
    if matches!(how, Find::StartsWith | Find::EndsWith) {
        return bools(found.into_iter().map(|n| n != 0), &shape);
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
    let chars_in = chars.unwrap_or(a);
    gaps(&[a, chars_in], &shape, true, || {
        Error::value("Can only strip null values that are strings or NaN-like values")
    })?;
    let chars = chars.map(|c| texts(c, &shape)).transpose()?;
    let stripped = |i: usize, t: &[u32]| {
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
        from..to.max(from)
    };
    if a.shape() == shape
        && !chars_in.dtype().is_vstring()
        && let Some(rows) = Rows::of(a)?
    {
        return written(&shape, a.len(), rows.width, |out| {
            for (i, (t, o)) in rows.iter().zip(out).enumerate() {
                put(o, &t[stripped(i, t)]);
            }
        });
    }
    let mut out = Texts::with_capacity(shape.iter().product());
    each_text(a, &shape, |i, t| {
        out.push(&t[stripped(i, t)]);
        Ok(())
    })?;
    strings(
        kind,
        &[a, chars_in],
        &out,
        &shape,
        Some(width_of(a.dtype())),
    )
}

/// `numpy.strings.replace`: `old` replaced by `new` at most `count` times, every time if `count`
/// is negative.
pub fn replace(a: &Array, old: &Array, new: &Array, count: &Array) -> Result<Array> {
    let (old, new) = (&like(a, old)?, &like(a, new)?);
    let kind = Kind::all("replace", &[a, old, new])?;
    let shape = shape_of(&[a, old, new, count])?;
    let (old_in, new_in) = (old, new);
    // A missing NaN string stays missing; there is nothing to search for or put in its place.
    let refused = || {
        Error::value(
            "Null values are not supported as search patterns or replacement strings for replace",
        )
    };
    gaps(&[old, new], &shape, false, refused)?;
    gaps(&[a], &shape, true, refused)?;
    let (old, new) = (texts(old, &shape)?, texts(new, &shape)?);
    let count = ints(count, &shape, "count")?;
    let mut out = Texts::with_capacity(count.len());
    let mut r = Text::new();
    each_text(a, &shape, |i, t| {
        let (old, new) = (&old[i], &new[i]);
        let mut left = if count[i] < 0 {
            usize::MAX
        } else {
            count[i] as usize
        };
        r.clear();
        let mut at = 0;
        if old.is_empty() {
            for (j, &c) in t.iter().enumerate() {
                if left > 0 {
                    r.extend_from_slice(new);
                    kind.room(r.len() as i128)?;
                    left -= 1;
                }
                r.push(c);
                at = j + 1;
            }
            if left > 0 {
                r.extend_from_slice(new);
                kind.room(r.len() as i128)?;
            }
        }
        while !old.is_empty() && left > 0 {
            let Some(p) = position(&t[at..], old, false) else {
                break;
            };
            r.extend_from_slice(&t[at..at + p]);
            r.extend_from_slice(new);
            kind.room(r.len() as i128)?;
            at += p + old.len();
            left -= 1;
        }
        r.extend_from_slice(&t[at..]);
        out.reserve(r.len())?;
        out.push(&r);
        Ok(())
    })?;
    strings(kind, &[a, old_in, new_in], &out, &shape, None)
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
    let fill_in = fill;
    gaps(&[a, fill], &shape, true, || {
        Error::value("Cannot justify null that is not a nan-like value")
    })?;
    let fill = texts(fill, &shape)?;
    let width = ints(width, &shape, "width")?;
    crate::memory::check(width.total(), 4)?;
    let mut out = Texts::with_capacity(width.len());
    each_text(a, &shape, |i, t| {
        let [f] = fill[i][..] else {
            return Err(Error::Type(
                "The fill character must be exactly one character long".into(),
            ));
        };
        let len = t.len() as i64;
        let marg = (kind.room(i128::from(width[i].max(0)))? as i64 - len).max(0);
        let left = match how {
            Justify::Left => 0,
            Justify::Right => marg,
            Justify::Center => marg / 2 + (marg & width[i] & 1),
        };
        out.reserve((len + marg) as usize)?;
        let o = &mut out.chars;
        let end = o.len() + (len + marg) as usize;
        o.resize(o.len() + left as usize, f);
        o.extend_from_slice(t);
        o.resize(end, f);
        out.ends.push(end);
        Ok(())
    })?;
    strings(kind, &[a, fill_in], &out, &shape, None)
}

/// `numpy.strings.zfill`: zeros on the left to `width` characters, after a leading sign.
pub fn zfill(a: &Array, width: &Array) -> Result<Array> {
    let kind = Kind::of("zfill", a)?;
    let shape = shape_of(&[a, width])?;
    gaps(&[a], &shape, true, || {
        Error::dtype("Cannot zfill null string that is not a nan-like value")
    })?;
    let width = ints(width, &shape, "width")?;
    let zero = u32::from(b'0');
    crate::memory::check(width.total(), 4)?;
    if width.v.len() == 1
        && a.shape() == shape
        && let Some(rows) = Rows::of(a)?
    {
        let to = kind.room(i128::from(width[0].max(0)))?;
        let longest = rows.iter().map(<[u32]>::len).max().unwrap_or(0);
        return written(&shape, a.len(), longest.max(to), |out| {
            for (t, o) in rows.iter().zip(out) {
                let fill = to.saturating_sub(t.len());
                o[..fill].fill(zero);
                put(&mut o[fill..], t);
                let sign = |c| c == u32::from(b'+') || c == u32::from(b'-');
                if fill > 0 && t.first().is_some_and(|&c| sign(c)) {
                    o.swap(0, fill);
                }
            }
        });
    }
    let mut out = Texts::with_capacity(width.len());
    let mut r = Text::new();
    each_text(a, &shape, |i, t| {
        let w = width[i];
        let fill = (kind.room(i128::from(w.max(0)))? as i64 - t.len() as i64).max(0) as usize;
        r.clear();
        out.reserve(fill + t.len())?;
        r.try_reserve(fill + t.len())
            .map_err(|_| crate::memory::out_of_memory(fill.saturating_mul(4)))?;
        r.resize(fill, zero);
        r.extend_from_slice(t);
        if fill > 0
            && matches!(
                r.get(fill).and_then(|&c| char::from_u32(c)),
                Some('+' | '-')
            )
        {
            r.swap(0, fill);
        }
        out.push(&r);
        Ok(())
    })?;
    strings(kind, &[a], &out, &shape, None)
}

/// `numpy.strings.partition`, or `rpartition` if `last`: the part before the first (last) `sep`,
/// `sep`, and the part after it.
pub fn partition(a: &Array, sep: &Array, last: bool) -> Result<[Array; 3]> {
    let sep = &like(a, sep)?;
    let kind = Kind::all("partition", &[a, sep])?;
    let shape = shape_of(&[a, sep])?;
    let sep_in = sep;
    gaps(&[a, sep], &shape, false, || no_nulls("partition"))?;
    let sep = texts(sep, &shape)?;
    let n = sep.len();
    let mut parts = [0; 3].map(|_| Texts::with_capacity(n));
    each_text(a, &shape, |i, t| {
        let sep = &sep[i];
        if sep.is_empty() {
            return Err(Error::value("empty separator"));
        }
        let three = match position(t, sep, last) {
            Some(p) => [&t[..p], sep, &t[p + sep.len()..]],
            None if last => [&[][..], &[], t],
            None => [t, &[], &[]],
        };
        for (part, s) in parts.iter_mut().zip(three) {
            part.push(s);
        }
        Ok(())
    })?;
    let [x, y, z] = parts;
    Ok([
        strings(kind, &[a, sep_in], &x, &shape, None)?,
        strings(kind, &[a, sep_in], &y, &shape, None)?,
        strings(kind, &[a, sep_in], &z, &shape, None)?,
    ])
}

/// `numpy.strings.multiply`: each string `n` times, none if `n` is negative.
pub fn multiply(a: &Array, n: &Array) -> Result<Array> {
    multiply_capped(a, n, None)
}

/// [`multiply`] with each result cut to `cap` characters, as NumPy writes into an `out`.
pub(crate) fn multiply_capped(a: &Array, n: &Array, cap: Option<usize>) -> Result<Array> {
    let kind = Kind::of("multiply", a)?;
    let shape = shape_of(&[a, n])?;
    gaps(&[a], &shape, true, || {
        Error::dtype("Cannot multiply null that is not a nan-like value")
    })?;
    let n = ints(n, &shape, "i")?;
    let t = texts(a, &shape)?;
    let total = t.iter().enumerate().fold(0usize, |sum, (i, t)| {
        let len = t.len().saturating_mul(n[i].max(0) as usize);
        sum.saturating_add(cap.map_or(len, |cap| cap.min(len)))
    });
    // Longer than any string can be, whatever memory there is.
    if total.saturating_mul(4) > isize::MAX as usize {
        return Err(Error::Bounds(
            "Overflow encountered in string multiply".into(),
        ));
    }
    crate::memory::check(total, 4)?;
    let mut out = Texts::with_capacity(n.len());
    for (i, t) in t.iter().enumerate() {
        let n = n[i].max(0) as usize;
        let len = match cap {
            Some(_) if t.len() as i128 * n as i128 > i128::from(i64::MAX) => {
                return Err(Error::Overflow);
            }
            Some(cap) => cap.min(t.len() * n),
            None => kind.room(t.len() as i128 * n as i128)?,
        };
        out.reserve(len)?;
        out.chars.extend(t.iter().cycle().take(len));
        out.ends.push(out.chars.len());
    }
    strings(kind, &[a], &out, &shape, None)
}

/// `numpy.strings.expandtabs`: tabs as spaces to the next multiple of `tabsize` columns.
pub fn expandtabs(a: &Array, tabsize: &Array) -> Result<Array> {
    let kind = Kind::of("expandtabs", a)?;
    let shape = shape_of(&[a, tabsize])?;
    gaps(&[a], &shape, false, || no_nulls("expandtabs"))?;
    let t = texts(a, &shape)?;
    let size = ints(tabsize, &shape, "tabsize")?;
    let mut out = Texts::with_capacity(t.len());
    for (i, t) in t.iter().enumerate() {
        let size = size[i];
        kind.room(t.len() as i128 * i128::from(size.max(1)))?;
        let mut r = Vec::with_capacity(t.len());
        let mut column = 0;
        for &c in t {
            match char::from_u32(c) {
                Some('\t') if size > 0 => {
                    let n = size as usize - column % size as usize;
                    r.try_reserve(n)
                        .map_err(|_| crate::memory::out_of_memory(n.saturating_mul(4)))?;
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
        out.push(&r);
    }
    strings(kind, &[a], &out, &shape, None)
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
    gaps(&[a], &shape, false, || no_nulls("slice"))?;
    let t = texts(a, &shape)?;
    let read = |x: Option<&Array>, what| -> Result<Option<Ints>> {
        x.map(|x| ints(x, &shape, what)).transpose()
    };
    let (start, stop, step) = (
        read(start, "start")?,
        read(stop, "stop")?,
        read(step, "step")?,
    );
    let mut out = Texts::with_capacity(t.len());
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
            // A step near `i64::MAX` leaves the string at once.
            at = at.saturating_add(step);
        }
        out.push(&r);
    }
    strings(kind, &[a], &out, &shape, Some(width_of(a.dtype())))
}

/// `numpy.char.join`: the characters of each string of `a` with `sep` between them.
pub fn join(sep: &Array, a: &Array) -> Result<Array> {
    let kind = Kind::all("join", &[sep, a])?;
    let shape = shape_of(&[sep, a])?;
    let sep_in = sep;
    gaps(&[sep, a], &shape, false, || no_nulls("join"))?;
    let (sep, t) = (texts(sep, &shape)?, texts(a, &shape)?);
    let out: Texts = t
        .iter()
        .zip(&sep)
        .map(|(t, sep)| t.iter().map(|&c| vec![c]).collect::<Vec<_>>().join(sep))
        .collect();
    strings(kind, &[sep_in, a], &out, &shape, None)
}

/// What `translate` makes of characters: their text, or `None` to leave them out.
pub type Table = HashMap<u32, Option<Vec<u32>>>;

/// `numpy.strings.translate`: each character that `table` holds replaced by its text there, or
/// left out if that is `None`; the characters of `delete` left out first. In the width of `a`.
pub fn translate(a: &Array, table: &Table, delete: &[u32]) -> Result<Array> {
    let kind = Kind::of("translate", a)?;
    let shape = shape_of(&[a])?;
    gaps(&[a], &shape, false, || no_nulls("translate"))?;
    let mut out = Texts::with_capacity(a.len());
    for t in &texts(a, &shape)? {
        let mut r = Vec::with_capacity(t.len());
        for &c in t.iter().filter(|c| !delete.contains(c)) {
            match table.get(&c) {
                Some(Some(to)) => r.extend_from_slice(to),
                Some(None) => {}
                None => r.push(c),
            }
        }
        out.push(&r);
    }
    strings(kind, &[a], &out, &shape, Some(width_of(a.dtype())))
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
    let shape = shape_of(&[a])?;
    gaps(&[a], &shape, false, || no_nulls("encode"))?;
    let mut out = Texts::with_capacity(a.len());
    for t in &texts(a, &shape)? {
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
                    return Err(Error::Codec {
                        encode: true,
                        encoding: codec.name(),
                        input: t.to_vec(),
                        start: at,
                        end: at + 1,
                        reason: why,
                    });
                }
            }
        }
        out.push(&r);
    }
    strings(Kind::Bytes, &[], &out, &shape, None)
}

/// `numpy.strings.decode`: `bytes_` to `str_` from `encoding`.
pub fn decode(a: &Array, encoding: &str, errors: &str) -> Result<Array> {
    if Kind::of("decode", a)? != Kind::Bytes {
        return Err(Error::Type("decode takes only bytes arrays".into()));
    }
    let (codec, errors) = (Codec::of(encoding)?, Errors::of(errors)?);
    let shape = shape_of(&[a])?;
    let mut out = Texts::with_capacity(a.len());
    for t in &texts(a, &shape)? {
        let bytes: Vec<u8> = t.iter().map(|&c| c as u8).collect();
        let mut r = Text::new();
        let bad = |at: usize, len: usize, why: &str| Error::Codec {
            encode: false,
            encoding: codec.name(),
            input: t.to_vec(),
            start: at,
            end: at + len,
            reason: why.into(),
        };
        match codec {
            Codec::Latin1 => r = t.to_vec(),
            Codec::Ascii => {
                for (at, &b) in bytes.iter().enumerate() {
                    match (b.is_ascii(), errors) {
                        (true, _) => r.push(u32::from(b)),
                        (false, Errors::Ignore) => {}
                        (false, Errors::Replace) => r.push(0xfffd),
                        (false, Errors::Strict) => {
                            return Err(bad(at, 1, "ordinal not in range(128)"));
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
                            return Err(bad(at, chunk.invalid().len(), why));
                        }
                    }
                    at += chunk.invalid().len();
                }
            }
        }
        out.push(&r);
    }
    strings(Kind::Str, &[], &out, &shape, None)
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
                let s = exact_fixed(v.abs(), p);
                if self.alt && p == 0 { s + "." } else { s }
            }
            _ => {
                let p = p.max(1);
                let x = exp_of(v.abs(), p - 1);
                let s = if (-4..p as i64).contains(&i64::from(x)) {
                    exact_fixed(v.abs(), (p as i64 - 1 - i64::from(x)) as usize)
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
    let s = exact_sci(v, p);
    s.rsplit('e')
        .next()
        .and_then(|x| x.parse().ok())
        .unwrap_or(0)
}

/// `v` as `%.{p}e` writes it: `1.500000e+00`.
fn exp_form(v: f64, p: usize, alt: bool) -> String {
    let s = exact_sci(v, p);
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
            spec.precision = Some(kind.room(number(&mut i) as i128)?);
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
    let values_in = values;
    gaps(&[a, values], &shape, false, || no_nulls("mod"))?;
    let t = texts(a, &shape)?;
    let values: Vec<Value> = match values.dtype() {
        DType::Str(_) | DType::VString(_) => texts(values, &shape)?
            .into_iter()
            .map(|t| Value::Text(Kind::Str, t.to_vec()))
            .collect(),
        DType::Bytes(_) => texts(values, &shape)?
            .into_iter()
            .map(|t| Value::Text(Kind::Bytes, t.to_vec()))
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
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .collect();
    strings(kind, &[a, values_in], &out, &shape, None)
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

    #[test]
    fn multiply_into_out_makes_only_what_fits() {
        // A count this large would need gigabytes if the whole repeat were made first.
        let m = multiply_capped(&s(&["ab", "c"]), &i(1 << 40), Some(3)).unwrap();
        assert_eq!(m.to_strings().unwrap(), ["aba", "ccc"]);
        assert!(multiply_capped(&s(&["ab"]), &i(i64::MAX), Some(3)).is_err());
    }

    #[test]
    fn ascii_separators_are_space_to_str_only() {
        let r = strip(&s(&["\u{1c}a\u{1f} "]), None, Side::Both).unwrap();
        assert_eq!(r.to_strings().unwrap(), ["a"]);
        let b = Array::from_bytes(DType::Bytes(2), &[1], b"\x1ca").unwrap();
        let r = strip(&b, None, Side::Both).unwrap();
        assert_eq!(r.element_bytes(), [b"\x1ca"]);
    }
}
