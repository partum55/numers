//! NumPy's fixed-width strings: `str_` ([`DType::Str`], UTF-32 code points) and `bytes_`
//! ([`DType::Bytes`]). Elements are padded with NULs, which reading strips, as NumPy does.
//!
//! ```
//! use numers::{Array, DType};
//!
//! let a = Array::from_strs(&["apple", "fig"], &[2])?;
//! assert_eq!(a.dtype(), DType::Str(5));
//! assert_eq!(a.to_strings()?, ["apple", "fig"]);
//! # Ok::<(), numers::Error>(())
//! ```

#![forbid(unsafe_code)]

use crate::dtype::{Casting, DType};
use crate::element::{Element, no_reduction, no_ufunc};
use crate::error::{Error, Result};
use crate::print::{PrintOptions, Trim, complex_str, float_str};
use crate::reduce::{ReduceOptions, Reduction};
use crate::ufunc::{Input, Ufunc};
use crate::{Array, Scalar};

/// Characters that hold any value of a number `d`: the width of the string dtype that NumPy
/// promotes it to (`promote_types('U1', 'i8')` is `<U21`). The width of string dtypes themselves.
pub fn width(d: DType) -> Option<u32> {
    Some(match d {
        DType::Bool => 5,
        DType::I8 => 4,
        DType::U8 => 3,
        DType::I16 => 6,
        DType::U16 => 5,
        DType::I32 => 11,
        DType::U32 => 10,
        DType::I64 => 21,
        DType::U64 => 20,
        DType::F16 | DType::F32 | DType::F64 => 32,
        DType::C64 | DType::C128 => 64,
        DType::Str(n) | DType::Bytes(n) => n,
        _ => return None,
    })
}

/// The text in the bytes of a `Str` element.
pub(crate) fn decode(bytes: &[u8]) -> Result<String> {
    let (units, _) = bytes.as_chunks::<4>();
    let len = units
        .iter()
        .rposition(|u| *u != [0; 4])
        .map_or(0, |i| i + 1);
    units[..len]
        .iter()
        .map(|&u| char::from_u32(u32::from_ne_bytes(u)))
        .collect::<Option<String>>()
        .ok_or_else(|| Error::value("a string element is not valid Unicode"))
}

/// The bytes of a `Bytes` element without its padding.
pub(crate) fn trimmed(bytes: &[u8]) -> &[u8] {
    &bytes[..bytes.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1)]
}

/// Appends `bytes`, cut or padded with zeros to `size`.
pub(crate) fn pad(bytes: &[u8], size: usize, out: &mut Vec<u8>) {
    let end = out.len() + size;
    out.extend_from_slice(&bytes[..bytes.len().min(size)]);
    out.resize(end, 0);
}

/// Appends `s`, cut or padded to `n` characters.
fn encode(s: &str, n: u32, out: &mut Vec<u8>) {
    let end = out.len() + 4 * n as usize;
    for c in s.chars().take(n as usize) {
        out.extend(u32::from(c).to_ne_bytes());
    }
    out.resize(end, 0);
}

impl Array {
    /// A [`DType::Str`] array as wide as the longest of `data` (at least 1, like NumPy).
    pub fn from_strs<S: AsRef<str>>(data: &[S], shape: &[usize]) -> Result<Array> {
        let widths = data.iter().map(|s| s.as_ref().chars().count());
        let n = u32::try_from(widths.max().unwrap_or(0).max(1)).map_err(|_| Error::Overflow)?;
        let mut bytes = Vec::with_capacity(data.len() * 4 * n as usize);
        data.iter().for_each(|s| encode(s.as_ref(), n, &mut bytes));
        Array::from_bytes(DType::Str(n), shape, &bytes)
    }

    /// The elements of a [`DType::Str`] array in row-major order, without their padding.
    pub fn to_strings(&self) -> Result<Vec<String>> {
        if !matches!(self.dtype(), DType::Str(_)) {
            return Err(Error::IncompatibleDType {
                expected: DType::Str(0),
                got: self.dtype(),
            });
        }
        self.element_bytes().iter().map(|b| decode(b)).collect()
    }
}

/// Python's `str()` of a number, as NumPy writes numbers into strings.
pub fn scalar_text(s: Scalar) -> String {
    match s {
        Scalar::F16(v) => float_str(v, Trim::Zero, false),
        Scalar::F32(v) => float_str(v, Trim::Zero, false),
        Scalar::F64(v) => float_str(v, Trim::Zero, false),
        Scalar::C64(v) => complex_str(v),
        Scalar::C128(v) => complex_str(v),
        Scalar::Datetime(v, u) => crate::datetime::format_iso(v, u),
        Scalar::Timedelta(v, u) => crate::datetime::timedelta_text(v, u),
        other => other.to_string(),
    }
}

/// Appends `e` as an element of the string dtype `to`, cut to its width.
pub(crate) fn write(e: &Element, to: DType, out: &mut Vec<u8>) -> Result<()> {
    let held;
    let text = match e {
        Element::Bytes(b) if matches!(to, DType::Bytes(_)) => {
            pad(b, to.size(), out);
            return Ok(());
        }
        Element::Str(s) => s,
        Element::Bytes(b) => {
            if let Some(at) = b.iter().position(|b| !b.is_ascii()) {
                return Err(Error::Value(format!(
                    "'ascii' codec can't decode byte 0x{:02x} in position {at}: ordinal not in range(128)",
                    b[at]
                )));
            }
            held = b.iter().map(|&b| char::from(b)).collect();
            &held
        }
        Element::Scalar(s) => {
            held = scalar_text(*s);
            &held
        }
        Element::Record(r) => {
            return Err(Error::NotYet {
                op: "strings made of records",
                dtype: r.dtype(),
            });
        }
    };
    if let DType::Str(n) = to {
        encode(text, n, out);
        return Ok(());
    }
    if let Some((at, c)) = text.chars().enumerate().find(|(_, c)| !c.is_ascii()) {
        return Err(Error::Value(format!(
            "'ascii' codec can't encode character {} in position {at}: ordinal not in range(128)",
            quote(&c.to_string())
        )));
    }
    pad(text.as_bytes(), to.size(), out);
    Ok(())
}

/// Python's `repr()` of a string: `'a'`, `"it's"`, `'\n'`.
pub(crate) fn quote(s: &str) -> String {
    quoted(s.chars(), false)
}

/// Python's `repr()` of bytes: `b'a\xff'`.
pub(crate) fn quote_bytes(b: &[u8]) -> String {
    format!("b{}", quoted(b.iter().map(|&b| char::from(b)), true))
}

fn quoted(chars: impl Iterator<Item = char> + Clone, bytes: bool) -> String {
    let has = |q| chars.clone().any(|c| c == q);
    let mark = if has('\'') && !has('"') { '"' } else { '\'' };
    let mut out = String::from(mark);
    for c in chars.clone() {
        let n = u32::from(c);
        let escape = match c {
            '\\' => "\\\\".to_string(),
            '\t' => "\\t".to_string(),
            '\n' => "\\n".to_string(),
            '\r' => "\\r".to_string(),
            _ if c == mark => format!("\\{c}"),
            _ if n < 0x20 || n == 0x7f => format!("\\x{n:02x}"),
            _ if n < 0x7f => c.to_string(),
            _ if bytes || n <= 0xa0 || n == 0xad => format!("\\x{n:02x}"),
            _ if n > 0xff && unprintable(n) => match n {
                ..=0xffff => format!("\\{}{n:04x}", 'u'),
                _ => format!("\\{}{n:08x}", 'U'),
            },
            _ => c.to_string(),
        };
        out.push_str(&escape);
    }
    out.push(mark);
    out
}

/// Code points above Latin-1 that Python's `str.isprintable` rejects: format characters,
/// separators and private use.
// ponytail: a fixed list, not the Unicode database; unassigned code points print as they are.
fn unprintable(c: u32) -> bool {
    matches!(c, 0x600..=0x605 | 0x61c | 0x6dd | 0x70f | 0x180e | 0x1680
        | 0x2000..=0x200f | 0x2028..=0x202f | 0x205f..=0x2064 | 0x2066..=0x206f | 0x3000
        | 0xe000..=0xf8ff | 0xfeff | 0xfff9..=0xfffb | 0xe0001 | 0xe0020..=0xe007f
        | 0xf0000..)
}

// What the rest of the library asks of this family; see `crate::element`.

/// Every cast to or from string dtypes except those with records.
/// Here: between widths, and between `str_` and `bytes_`. The work on strings adds numbers (read
/// as Python's `int`, `float` and `complex` do), `bool` (an empty string is false) and datetimes.
pub(crate) fn cast(src: &Array, to: DType) -> Result<Array> {
    let from = src.dtype();
    if !(from.is_text() && to.is_text()) {
        return Err(Error::NotYet {
            op: "casts between strings and other dtypes",
            dtype: if from.is_text() { from } else { to },
        });
    }
    let to = match (to, width(from)) {
        (DType::Str(0), Some(n)) => DType::Str(n.max(1)),
        (DType::Bytes(0), Some(n)) => DType::Bytes(n.max(1)),
        _ => to,
    };
    let mut bytes = Vec::with_capacity(src.len() * to.size());
    for b in src.element_bytes() {
        if from.kind_char() == to.kind_char() {
            pad(b, to.size(), &mut bytes);
            continue;
        }
        let e = match from {
            DType::Str(_) => Element::Str(decode(b)?),
            _ => Element::Bytes(trimmed(b).to_vec()),
        };
        write(&e, to, &mut bytes)?;
    }
    Array::from_bytes(to, src.shape(), &bytes)
}

/// The dtype that `a` and `b`, at least one of them of this family and none a record, promote to.
pub(crate) fn promote(a: DType, b: DType) -> Result<Option<DType>> {
    let (Some(x), Some(y)) = (width(a), width(b)) else {
        return Ok(None);
    };
    let n = x.max(y);
    Ok(Some(match (a, b) {
        (DType::Str(_), _) | (_, DType::Str(_)) => DType::Str(n),
        _ => DType::Bytes(n),
    }))
}

/// The least strict rule that allows the cast.
pub(crate) fn cast_safety(from: DType, to: DType) -> Casting {
    let (Some(n), Some(m)) = (width(from), width(to)) else {
        return Casting::Unsafe;
    };
    match (from, to) {
        (DType::Str(_), DType::Bytes(_)) => Casting::Unsafe,
        _ if !to.is_text() => Casting::Unsafe,
        _ if from.kind_char() == to.kind_char() && (n == m || m == 0) => Casting::No,
        _ if m == 0 || n <= m => Casting::Safe,
        _ => Casting::SameKind,
    }
}

/// `op` on operands of which at least one is of this family and none a record; `dtype` is the
/// `dtype=` of the call. Returns a new array of the broadcast shape.
pub(crate) fn ufunc(op: Ufunc, args: &[Input], _dtype: Option<DType>) -> Result<Array> {
    no_ufunc(op, args)
}

/// `what` over `axes` of an array of this family.
pub(crate) fn reduce(
    a: &Array,
    what: Reduction,
    _axes: Option<&[isize]>,
    _opts: ReduceOptions<'_>,
) -> Result<Array> {
    no_reduction(a, what)
}

/// The running sum of an array of this family; NumPy has none.
pub(crate) fn cumulate(a: &Array, _axis: Option<isize>, _opts: ReduceOptions<'_>) -> Result<Array> {
    Err(Error::UnsupportedDType {
        op: "add",
        dtype: a.dtype(),
    })
}

/// For each of `arrays`, which have one dtype, an array of numbers that compare as the elements
/// do: sorting, searching and `unique` work on these.
pub(crate) fn ranks(arrays: &[&Array]) -> Result<Vec<Array>> {
    Err(Error::NotYet {
        op: "sorting and searching",
        dtype: arrays[0].dtype(),
    })
}

/// The elements of the 1-d `a` as `numpy.array2string` writes them.
pub(crate) fn words(a: &Array, _o: &PrintOptions) -> Result<Vec<String>> {
    a.element_bytes()
        .iter()
        .map(|b| match a.dtype() {
            DType::Str(_) => decode(b).map(|s| quote(&s)),
            _ => Ok(quote_bytes(trimmed(b))),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quotes_as_python_does() {
        assert_eq!(quote("it's"), "\"it's\"");
        assert_eq!(quote("a'\"\n\\"), "'a\\'\"\\n\\\\'");
        assert_eq!(quote("\u{e9}\u{a0}"), "'\u{e9}\\xa0'");
        assert_eq!(quote("\u{200b}"), format!("'\\{}200b'", 'u'));
        assert_eq!(quote_bytes(b"a\xff\0"), "b'a\\xff\\x00'");
    }

    #[test]
    fn widths_and_casts() {
        let a = Array::from_strs(&["apple", "", "\u{1F600}"], &[3]).unwrap();
        let cut = a.astype(DType::Str(2)).unwrap();
        assert_eq!(cut.to_strings().unwrap(), ["ap", "", "\u{1F600}"]);
        assert_eq!(cut.astype(DType::Str(0)).unwrap().dtype(), DType::Str(2));
        assert!(a.astype(DType::Bytes(5)).is_err());
        let b = Array::from_strs(&["ab", "c"], &[2]).unwrap();
        let b = b.astype(DType::Bytes(3)).unwrap();
        assert_eq!(b.element_bytes(), [b"ab\0", b"c\0\0"]);
        let back = b.astype(DType::Str(0)).unwrap();
        assert_eq!(back.to_strings().unwrap(), ["ab", "c"]);
    }
}
