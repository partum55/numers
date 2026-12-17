//! NumPy's fixed-width strings: `str_` ([`DType::Str`], UTF-32 code points) and `bytes_`
//! ([`DType::Bytes`]). Elements are padded with NULs, which reading strips, as NumPy does.
//!
//! Strings cast to and from numbers and between widths, compare (`==`, `<`, ...), concatenate
//! with `add`, sort and print; arithmetic ufuncs fail with [`Error::UnsupportedDType`] like
//! NumPy's `UFuncTypeError`.
//!
//! ```
//! use numers::ufunc::{Arg, Ufunc, call};
//! use numers::{Array, DType, RawBool};
//!
//! let a = Array::from_strs(&["apple", "fig"], &[2])?;
//! assert_eq!(a.dtype(), DType::Str(5));
//! let b = Array::from_strs(&["banana"], &[1])?;
//! let less = call(Ufunc::Less, &[Arg::Array(&a), Arg::Array(&b)], None)?.array;
//! let less: Vec<bool> = less.to_vec::<RawBool>().unwrap().into_iter().map(bool::from).collect();
//! assert_eq!(less, [true, false]);
//! let joined = call(Ufunc::Add, &[Arg::Array(&a), Arg::Array(&b)], None)?.array;
//! assert_eq!(joined.to_strings()?, ["applebanana", "figbanana"]);
//! let n = Array::from_strs(&["1.5", " 2 "], &[2])?.astype(DType::F64)?;
//! assert_eq!(n.to_vec::<f64>(), Some(vec![1.5, 2.0]));
//! # Ok::<(), numers::Error>(())
//! ```

#![forbid(unsafe_code)]

use std::cmp::Ordering;

use crate::Array;
use crate::dtype::{DType, INTP, str_width};
use crate::error::{Error, Result};
use crate::kernels::element::RawBool;
use crate::layout::{Order, broadcast_many};
use crate::print::{Trim, complex_str, float_str};
use crate::scalar::Scalar;
use crate::sort::UniqueResult;
use crate::ufunc::{Input, Ufunc};

/// One element as code units (code points of a `Str`, bytes of a `Bytes`), trailing NULs
/// stripped.
type Units = Vec<u32>;

fn decode(dtype: DType, b: &[u8]) -> Units {
    let mut u: Units = match dtype {
        DType::Str(_) => b
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        _ => b.iter().map(|&x| u32::from(x)).collect(),
    };
    while u.last() == Some(&0) {
        u.pop();
    }
    u
}

fn units(a: &Array) -> Vec<Units> {
    a.element_bytes()
        .iter()
        .map(|b| decode(a.dtype(), b))
        .collect()
}

/// A C-ordered `dtype` array of `items`, cut to its width.
fn encode(dtype: DType, items: &[Units], shape: &[usize]) -> Result<Array> {
    let n = str_width(dtype).ok_or(Error::InvalidValue)?;
    let mut bytes = Vec::with_capacity(items.len() * dtype.size());
    for u in items {
        let u = &u[..u.len().min(n)];
        match dtype {
            DType::Str(_) => {
                u.iter().for_each(|c| bytes.extend(c.to_ne_bytes()));
                bytes.resize(bytes.len() + 4 * (n - u.len()), 0);
            }
            _ => {
                for &c in u {
                    bytes.push(u8::try_from(c).map_err(|_| Error::InvalidValue)?);
                }
                bytes.resize(bytes.len() + n - u.len(), 0);
            }
        }
    }
    Array::from_bytes(dtype, shape, &bytes)
}

fn text(u: &[u32]) -> Result<String> {
    u.iter()
        .map(|&c| char::from_u32(c).ok_or(Error::InvalidValue))
        .collect()
}

impl Array {
    /// A [`DType::Str`] array as wide as the longest of `data` (at least 1, like NumPy).
    pub fn from_strs<S: AsRef<str>>(data: &[S], shape: &[usize]) -> Result<Array> {
        let items: Vec<Units> = data
            .iter()
            .map(|s| s.as_ref().chars().map(u32::from).collect())
            .collect();
        from_items(DType::Str, items, shape)
    }

    /// A [`DType::Bytes`] array as wide as the longest of `data` (at least 1, like NumPy).
    pub fn from_byte_strs<B: AsRef<[u8]>>(data: &[B], shape: &[usize]) -> Result<Array> {
        let items: Vec<Units> = data
            .iter()
            .map(|b| b.as_ref().iter().map(|&x| u32::from(x)).collect())
            .collect();
        from_items(DType::Bytes, items, shape)
    }

    /// The elements of a [`DType::Str`] array in row-major order, trailing NULs stripped.
    pub fn to_strings(&self) -> Result<Vec<String>> {
        let DType::Str(_) = self.dtype() else {
            return Err(Error::IncompatibleDType {
                expected: DType::Str(0),
                got: self.dtype(),
            });
        };
        units(self).iter().map(|u| text(u)).collect()
    }

    /// The elements of a [`DType::Bytes`] array in row-major order, trailing NULs stripped.
    pub fn to_byte_strings(&self) -> Result<Vec<Vec<u8>>> {
        let DType::Bytes(_) = self.dtype() else {
            return Err(Error::IncompatibleDType {
                expected: DType::Bytes(0),
                got: self.dtype(),
            });
        };
        Ok(units(self)
            .into_iter()
            .map(|u| u.into_iter().map(|c| c as u8).collect())
            .collect())
    }
}

fn from_items(kind: fn(usize) -> DType, items: Vec<Units>, shape: &[usize]) -> Result<Array> {
    let need = crate::layout::checked_count(shape).ok_or(Error::InvalidValue)?;
    if need != items.len() {
        return Err(Error::LengthMismatch {
            data: items.len(),
            shape: need,
        });
    }
    let n = items.iter().map(Vec::len).max().unwrap_or(0).max(1);
    encode(kind(n), &items, shape)
}

/// NumPy's width for `astype("U")`/`astype("S")` (`Str(0)`, `Bytes(0)`) from `from`.
pub(crate) fn sized(to: DType, from: DType) -> DType {
    match (to, str_width(from)) {
        (DType::Str(0), Some(n)) => DType::Str(n),
        (DType::Bytes(0), Some(n)) => DType::Bytes(n),
        _ => to,
    }
}

/// `str()` of a numeric scalar, as NumPy writes numbers into strings.
fn scalar_text(s: Scalar) -> String {
    match s {
        Scalar::Bool(v) => if v { "True" } else { "False" }.into(),
        Scalar::F16(v) => float_str(v, Trim::Zero, false),
        Scalar::F32(v) => float_str(v, Trim::Zero, false),
        Scalar::F64(v) => float_str(v, Trim::Zero, false),
        Scalar::C64(v) => complex_str(v),
        Scalar::C128(v) => complex_str(v),
        other => other.to_string(),
    }
}

/// Python's `int()` and `float()` take `_` between digits.
fn digits(t: &str) -> Option<String> {
    let t = t.trim();
    let b = t.as_bytes();
    let ok = b.iter().enumerate().all(|(i, &c)| {
        c != b'_'
            || (i > 0 && i + 1 < b.len() && b[i - 1].is_ascii_digit() && b[i + 1].is_ascii_digit())
    });
    ok.then(|| t.replace('_', ""))
}

/// A string as an element of numeric `to`, read as Python's `int`, `float` or `complex`.
fn parse(t: &str, to: DType) -> Result<Scalar> {
    let bad = || Error::InvalidValue;
    if to == DType::Bool {
        return Ok(Scalar::Bool(!t.is_empty()));
    }
    let t = digits(t).ok_or_else(bad)?;
    if to.is_integer() {
        let v: i128 = t.parse().map_err(|_| bad())?;
        let s = match (i64::try_from(v), u64::try_from(v)) {
            (Ok(v), _) => Scalar::I64(v),
            (_, Ok(v)) => Scalar::U64(v),
            _ => return Err(Error::Overflow),
        };
        return s.cast_checked(to);
    }
    if to.is_complex() {
        let z = crate::io_text::complex(&t).ok_or_else(bad)?;
        return Scalar::C128(z).cast_unsafe(to);
    }
    Scalar::F64(t.parse().map_err(|_| bad())?).cast_unsafe(to)
}

/// `src` cast to `to` as a new C-ordered array; one of the two is a string dtype.
pub(crate) fn cast(src: &Array, to: DType) -> Result<Array> {
    let from = src.dtype();
    let to = sized(to, from);
    if to.is_string() {
        let items: Vec<Units> = if from.is_string() {
            let u = units(src);
            // `U` -> `S` encodes and `S` -> `U` decodes ASCII, as NumPy does.
            if to.kind_char() != from.kind_char() && u.iter().flatten().any(|&c| c > 127) {
                return Err(Error::InvalidValue);
            }
            u
        } else {
            let mut v = Vec::with_capacity(src.len());
            src.for_each_scalar(|_, s| v.push(scalar_text(s).chars().map(u32::from).collect()))?;
            v
        };
        return encode(to, &items, src.shape());
    }
    if !from.is_string() || to.is_opaque() {
        return Err(Error::CastError { from, to });
    }
    let vals = units(src)
        .iter()
        .map(|u| {
            if from.kind_char() == 'S' && u.iter().any(|&c| c > 127) {
                return Err(Error::InvalidValue);
            }
            parse(&text(u)?, to)
        })
        .collect::<Result<Vec<_>>>()?;
    crate::create::vec_from_scalars(vals, to, src.shape())
}

/// The comparison ufuncs and `add` (concatenation) on two string arrays of the same kind.
pub(crate) fn ufunc(op: Ufunc, args: &[Input]) -> Result<Array> {
    let name = op.name().to_str().unwrap_or("ufunc");
    let first = args
        .iter()
        .find_map(|a| match a {
            Input::Array(x) if x.dtype().is_string() => Some(x.dtype()),
            _ => None,
        })
        .ok_or(Error::InvalidValue)?;
    let no_loop = Err(Error::UnsupportedDType {
        op: name,
        dtype: first,
    });
    let [Input::Array(a), Input::Array(b)] = *args else {
        return no_loop;
    };
    if a.dtype().kind_char() != b.dtype().kind_char() {
        return no_loop;
    }
    let shape = broadcast_many(&[a.shape(), b.shape()])?;
    let ua = units(&a.broadcast_to(&shape)?);
    let ub = units(&b.broadcast_to(&shape)?);
    let compare = |keep: fn(Ordering) -> bool| {
        let v = ua
            .iter()
            .zip(&ub)
            .map(|(x, y)| RawBool::from(keep(x.cmp(y))));
        Array::from_vec(v.collect(), &shape)
    };
    match op {
        Ufunc::Equal => compare(Ordering::is_eq),
        Ufunc::NotEqual => compare(Ordering::is_ne),
        Ufunc::Less => compare(Ordering::is_lt),
        Ufunc::LessEqual => compare(Ordering::is_le),
        Ufunc::Greater => compare(Ordering::is_gt),
        Ufunc::GreaterEqual => compare(Ordering::is_ge),
        Ufunc::Add => {
            let n = str_width(a.dtype()).unwrap_or(0) + str_width(b.dtype()).unwrap_or(0);
            let dtype = if first.kind_char() == 'U' {
                DType::Str(n)
            } else {
                DType::Bytes(n)
            };
            let items: Vec<Units> = ua
                .iter()
                .zip(&ub)
                .map(|(x, y)| [&x[..], y].concat())
                .collect();
            encode(dtype, &items, &shape)
        }
        _ => no_loop,
    }
}

/// `a` with `axis` moved last and copied to C order, with the permutation that undoes it.
fn axis_last(a: &Array, axis: usize) -> Result<(Array, Vec<usize>)> {
    let mut perm: Vec<usize> = (0..a.ndim()).filter(|&i| i != axis).collect();
    perm.push(axis);
    let mut back = vec![0; perm.len()];
    for (i, &p) in perm.iter().enumerate() {
        back[p] = i;
    }
    Ok((a.permute(&perm)?.copy(Order::C), back))
}

/// For each lane along `axis`, the positions that sort it (stable), with the moved array.
fn sorted_lanes(a: &Array, axis: usize) -> Result<(Array, Vec<usize>, Vec<usize>)> {
    let (moved, back) = axis_last(a, axis)?;
    let len = moved.shape().last().copied().unwrap_or(1).max(1);
    let keys = units(&moved);
    let mut order: Vec<usize> = (0..keys.len()).collect();
    for lane in order.chunks_mut(len) {
        lane.sort_by(|&i, &j| keys[i].cmp(&keys[j]));
    }
    Ok((moved, back, order))
}

/// `numpy.sort` of a string array along `axis` (a valid axis of a non-0-d `a`).
pub(crate) fn sort(a: &Array, axis: usize) -> Result<Array> {
    let (moved, back, order) = sorted_lanes(a, axis)?;
    let bytes = moved.element_bytes();
    let sorted: Vec<u8> = order.iter().flat_map(|&i| bytes[i]).copied().collect();
    Array::from_bytes(a.dtype(), moved.shape(), &sorted)?.permute(&back)
}

/// `numpy.argsort` of a string array along `axis`.
pub(crate) fn argsort(a: &Array, axis: usize) -> Result<Array> {
    let (moved, back, order) = sorted_lanes(a, axis)?;
    let len = moved.shape().last().copied().unwrap_or(1).max(1);
    let pos: Vec<i64> = order.iter().map(|&i| (i % len) as i64).collect();
    Array::from_vec(pos, moved.shape())?
        .permute(&back)?
        .copy(Order::C)
        .astype(INTP)
}

/// `numpy.unique` of a string array (flattened).
pub(crate) fn unique(
    a: &Array,
    return_index: bool,
    return_inverse: bool,
    return_counts: bool,
) -> Result<UniqueResult> {
    let flat = a.copy(Order::C);
    let bytes = flat.element_bytes();
    let keys = units(&flat);
    let mut order: Vec<usize> = (0..keys.len()).collect();
    order.sort_by(|&i, &j| keys[i].cmp(&keys[j]));
    let (mut firsts, mut counts, mut inverse) = (Vec::new(), Vec::new(), vec![0; keys.len()]);
    for &i in &order {
        if firsts.last().is_none_or(|&f: &usize| keys[f] != keys[i]) {
            firsts.push(i);
            counts.push(0);
        }
        *counts.last_mut().expect("pushed") += 1;
        inverse[i] = firsts.len() - 1;
    }
    let values: Vec<u8> = firsts.iter().flat_map(|&i| bytes[i]).copied().collect();
    let k = firsts.len();
    let intp = crate::sort::intp_array;
    Ok(UniqueResult {
        values: Array::from_bytes(a.dtype(), &[k], &values)?,
        indices: return_index.then(|| intp(firsts, &[k])).transpose()?,
        inverse: return_inverse
            .then(|| intp(inverse, a.shape()))
            .transpose()?,
        counts: return_counts.then(|| intp(counts, &[k])).transpose()?,
    })
}

/// Python's `repr` of an element: `'a'`, `"it's"`, `b'\\xff'`.
pub(crate) fn repr(dtype: DType, b: &[u8]) -> String {
    let u = decode(dtype, b);
    let bytes = dtype.kind_char() == 'S';
    let quote = if u.contains(&u32::from('\'')) && !u.contains(&u32::from('"')) {
        '"'
    } else {
        '\''
    };
    let mut out = String::from(if bytes { "b" } else { "" });
    out.push(quote);
    for &c in &u {
        let ch = char::from_u32(c).unwrap_or(char::REPLACEMENT_CHARACTER);
        match ch {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ if ch == quote => {
                out.push('\\');
                out.push(ch);
            }
            _ if c < 0x20
                || c == 0x7f
                || (bytes && c > 0x7f)
                || (!bytes && ((0x80..=0xa0).contains(&c) || c == 0xad)) =>
            {
                out.push_str(&format!("\\x{c:02x}"))
            }
            _ if !bytes && unprintable(c) => {
                if c <= 0xffff {
                    out.push_str(&format!("\\u{c:04x}"));
                } else {
                    out.push_str(&format!("\\U{c:08x}"));
                }
            }
            _ => out.push(ch),
        }
    }
    out.push(quote);
    out
}

/// Code points Python's `str.isprintable` rejects above Latin-1: format characters,
/// separators, private use and unpaired surrogates.
// ponytail: a fixed list, not the Unicode database; unassigned code points print as they are.
fn unprintable(c: u32) -> bool {
    matches!(c, 0xad | 0x600..=0x605 | 0x61c | 0x6dd | 0x70f | 0x180e | 0x1680
        | 0x2000..=0x200f | 0x2028..=0x202f | 0x205f..=0x2064 | 0x2066..=0x206f | 0x3000
        | 0xd800..=0xf8ff | 0xfeff | 0xfff9..=0xfffb | 0xe0001 | 0xe0020..=0xe007f
        | 0xf0000..)
}
