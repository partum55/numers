//! NumPy's fixed-width strings: `str_` ([`DType::Str`], UTF-32 code points) and `bytes_`
//! ([`DType::Bytes`]). Elements are padded with NULs, which reading strips, as NumPy does.
//!
//! Strings cast to and from numbers, compare, sort and join with `add`; other ufuncs do not take them.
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

use std::cmp::Ordering;

use crate::dtype::{Casting, DType};
use crate::element::{Element, no_reduction};
use crate::error::{Error, Result};
use crate::kernels::element::RawBool;
use crate::layout::{Order, broadcast_many};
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
        self.try_element_bytes()?
            .iter()
            .map(|b| decode(b))
            .collect()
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

/// The text of `bytes`, which must be ASCII.
pub(crate) fn ascii(bytes: &[u8]) -> Result<String> {
    if let Some(at) = bytes.iter().position(|b| !b.is_ascii()) {
        return Err(Error::Codec {
            encode: false,
            encoding: "ascii",
            input: bytes.iter().map(|&b| u32::from(b)).collect(),
            start: at,
            end: at + 1,
            reason: "ordinal not in range(128)".into(),
        });
    }
    Ok(bytes.iter().map(|&b| char::from(b)).collect())
}

/// `text` as an element of the numeric `to`, read as Python's `int()`, `float()` or `complex()`;
/// `bool` is whether there is any text.
pub(crate) fn number(text: &str, to: DType) -> Result<Scalar> {
    if to == DType::Bool {
        return Ok(Scalar::Bool(!text.is_empty()));
    }
    let bad = || {
        Error::Value(match to {
            _ if to.is_integer() => {
                format!("invalid literal for int() with base 10: {}", quote(text))
            }
            _ if to.is_complex() => "complex() arg is a malformed string".to_string(),
            _ => format!("could not convert string to float: {}", quote(text)),
        })
    };
    // Python reads decimal digits of any script, as `int('١٢')` is 12.
    let t: String = text
        .chars()
        .map(|c| match crate::string_ops::decimal(c) {
            Some(d) if !c.is_ascii() => char::from(b'0' + d),
            _ => c,
        })
        .collect();
    let t = t.trim();
    // Python takes `_` between two digits.
    let b = t.as_bytes();
    let digit = |i: usize| b.get(i).is_some_and(u8::is_ascii_digit);
    if (0..b.len()).any(|i| b[i] == b'_' && !(i > 0 && digit(i - 1) && digit(i + 1))) {
        return Err(bad());
    }
    let t = t.replace('_', "");
    if to.is_integer() {
        let v: i128 = t.parse().map_err(|e: std::num::ParseIntError| {
            use std::num::IntErrorKind::{NegOverflow, PosOverflow};
            match e.kind() {
                PosOverflow | NegOverflow => Error::Overflow,
                _ => bad(),
            }
        })?;
        let s = match (i64::try_from(v), u64::try_from(v)) {
            (Ok(v), _) => Scalar::I64(v),
            (_, Ok(v)) => Scalar::U64(v),
            _ => return Err(Error::Overflow),
        };
        return s
            .cast_checked(to)
            .map_err(|_| Error::Bounds(format!("Python integer {v} out of bounds for {to}")));
    }
    if to.is_complex() {
        let z = crate::io_text::complex(&t).ok_or_else(bad)?;
        return Scalar::C128(z).cast_unsafe(to);
    }
    Scalar::F64(t.parse().map_err(|_| bad())?).cast_unsafe(to)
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
            held = ascii(b)?;
            &held
        }
        Element::Scalar(s) => {
            held = scalar_text(*s);
            &held
        }
        Element::Float128(x) => {
            held = crate::float128::text(*x);
            &held
        }
        Element::Missing(spec) => {
            held = spec.na_text().to_string();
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
    if let Some(at) = text.chars().position(|c| !c.is_ascii()) {
        return Err(Error::Codec {
            encode: true,
            encoding: "ascii",
            input: text.chars().map(u32::from).collect(),
            start: at,
            end: at + 1,
            reason: "ordinal not in range(128)".into(),
        });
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
/// Numbers are read as Python's `int`, `float` and `complex` do; times by [`crate::datetime`].
pub(crate) fn cast(src: &Array, to: DType) -> Result<Array> {
    let from = src.dtype();
    if from.is_time() || to.is_time() {
        return crate::datetime::cast_text(src, to);
    }
    if to == DType::Bool {
        let full = src
            .try_element_bytes()?
            .into_iter()
            .map(|b| b.iter().any(|&x| x != 0));
        return Array::from_vec(full.map(RawBool::from).collect(), src.shape());
    }
    // Into a narrower float, read in double precision and let `astype` find what does not fit.
    let wide = match to {
        DType::F16 | DType::F32 => DType::F64,
        DType::C64 => DType::C128,
        t => t,
    };
    if wide != to && crate::signals::watched_cast(wide, to).is_some() {
        return cast(src, wide)?.astype(to);
    }
    if to.is_numeric() {
        let flat = Array::zeros(to, &[src.len()], Order::C)?;
        for (i, b) in src.try_element_bytes()?.into_iter().enumerate() {
            let text = match from {
                DType::Str(_) => decode(b)?,
                _ => ascii(trimmed(b))?,
            };
            flat.write_scalar(&[i], number(&text, to)?)?;
        }
        return flat.reshape(src.shape()).ok_or(Error::InvalidValue);
    }
    let to = match (to, width(from).or_else(|| time_width(from))) {
        (DType::Str(0), Some(n)) => DType::Str(n.max(1)),
        (DType::Bytes(0), Some(n)) => DType::Bytes(n.max(1)),
        _ => to,
    };
    if to.size() > i32::MAX as usize {
        return Err(Error::Type(format!(
            "string of {} characters is too large to store inside an array",
            width(to).unwrap_or(0)
        )));
    }
    crate::memory::check(src.len(), to.size())?;
    let mut bytes = Vec::with_capacity(src.len() * to.size());
    if from.is_numeric() || from.is_time() {
        let mut done = Ok(());
        src.for_each_scalar(|_, s| {
            if done.is_ok() {
                done = write(&Element::Scalar(s), to, &mut bytes);
            }
        })?;
        done?;
        return Array::from_bytes(to, src.shape(), &bytes);
    }
    for b in src.try_element_bytes()? {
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

/// Characters that hold any value of the datetime or timedelta `d`, as NumPy casts it to `U`.
fn time_width(d: DType) -> Option<u32> {
    use crate::datetime::TimeBase::*;
    Some(match d {
        DType::Timedelta(_) => 21,
        DType::Datetime(u) => match u.base() {
            Year => 22,
            Month => 25,
            Week | Day => 28,
            Hour => 32,
            Minute => 35,
            Second => 38,
            Milli => 42,
            Micro => 45,
            Nano => 48,
            Pico => 51,
            Femto => 54,
            Atto => 57,
            Generic => 4,
        },
        _ => return None,
    })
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
///
/// Two strings of one kind compare and are joined by `add`, as in NumPy.
pub(crate) fn ufunc(op: Ufunc, args: &[Input], dtype: Option<DType>) -> Result<Array> {
    // Text and times only ever compare unequal; the times decide.
    let dtypes = args.iter().map(|i| crate::element::dtype_of(Some(*i)));
    if dtypes.flatten().any(DType::is_time) {
        return crate::datetime::ufunc(op, args, dtype);
    }
    // NumPy has no other loops for strings: its `TypeError`.
    let text = args.iter().find_map(|a| match a {
        Input::Array(a) if a.dtype().is_text() => Some(a.dtype()),
        _ => None,
    });
    let refuse = || -> Result<Array> {
        let types: Vec<String> = args
            .iter()
            .map(|a| match a {
                Input::Array(a) => a.dtype().to_string(),
                Input::Scalar(s) => s.dtype().to_string(),
                Input::Int(_) => "int".into(),
                Input::Float(_) => "float".into(),
                Input::Complex(_) => "complex".into(),
            })
            .collect();
        let name = op.name().to_str().unwrap_or("this ufunc");
        let why = match (op, text) {
            (Ufunc::Multiply, Some(_)) => "The 'out' kwarg is necessary when using the string \
                multiply ufunc directly. Use numers.strings.multiply to multiply strings without \
                specifying 'out'."
                .to_string(),
            _ => format!(
                "ufunc '{name}' did not contain a loop with signature matching types ({}) -> None",
                types.join(", ")
            ),
        };
        Err(Error::Type(why))
    };
    let (None, [Input::Array(a), Input::Array(b)]) = (dtype, args) else {
        return refuse();
    };
    let kind = a.dtype();
    if !kind.is_text() || kind.kind_char() != b.dtype().kind_char() {
        return refuse();
    }
    let shape = broadcast_many(&[a.shape(), b.shape()])?;
    if op == Ufunc::Add
        && a.shape() == b.shape()
        && let (DType::Str(n), DType::Str(m)) = (kind, b.dtype())
        && n.checked_add(m).is_some_and(|n| n <= i32::MAX as u32 / 4)
    {
        use crate::string_ops::{Rows, put, written};
        if let (Some(p), Some(q)) = (Rows::of(a)?, Rows::of(b)?) {
            return written(&shape, a.len(), (n + m) as usize, |out| {
                for ((p, q), o) in p.iter().zip(q.iter()).zip(out) {
                    put(o, p);
                    put(&mut o[p.len()..], q);
                }
            });
        }
    }
    let (x, y) = (a.broadcast_to(&shape)?, b.broadcast_to(&shape)?);
    let pairs = x
        .try_element_bytes()?
        .into_iter()
        .zip(y.try_element_bytes()?);
    let keep: fn(Ordering) -> bool = match op {
        Ufunc::Equal => Ordering::is_eq,
        Ufunc::NotEqual => Ordering::is_ne,
        Ufunc::Less => Ordering::is_lt,
        Ufunc::LessEqual => Ordering::is_le,
        Ufunc::Greater => Ordering::is_gt,
        Ufunc::GreaterEqual => Ordering::is_ge,
        Ufunc::Add => {
            let n = width(kind).zip(width(b.dtype()));
            let n = n.and_then(|(n, m)| n.checked_add(m));
            let n = n.ok_or(Error::Overflow)?;
            let to = match kind {
                DType::Str(_) => DType::Str(n),
                _ => DType::Bytes(n),
            };
            if to.size() > i32::MAX as usize {
                return Err(Error::Type(format!(
                    "addition result string of length {} is too large to store inside an array.",
                    to.size()
                )));
            }
            crate::memory::check(x.len(), to.size())?;
            let mut bytes = Vec::with_capacity(x.len() * to.size());
            for (p, q) in pairs {
                pad(
                    &[content(kind, p), content(kind, q)].concat(),
                    to.size(),
                    &mut bytes,
                );
            }
            return Array::from_bytes(to, &shape, &bytes);
        }
        _ => return refuse(),
    };
    let found: Vec<RawBool> = match op {
        Ufunc::Equal => pairs
            .map(|(p, q)| RawBool::from(equal(kind, p, q)))
            .collect(),
        Ufunc::NotEqual => pairs
            .map(|(p, q)| RawBool::from(!equal(kind, p, q)))
            .collect(),
        _ => pairs
            .map(|(p, q)| RawBool::from(keep(compare(kind, p, q))))
            .collect(),
    };
    Array::from_vec(found, &shape)
}

/// NumPy's `multiply(a, n, out=...)` of strings `a`, no wider than `out`: only what fits is made.
pub(crate) fn multiply_into_out(a: &Array, n: &Input, out: &Array) -> Result<Array> {
    let n = match *n {
        Input::Array(n) => n.clone(),
        Input::Int(v) => Array::from_vec(vec![v], &[])?,
        Input::Scalar(s) => Array::from_scalar(s)?,
        _ => {
            return Err(Error::Type(
                "unsupported type float64 for operand 'i'".into(),
            ));
        }
    };
    let cap = out
        .dtype()
        .is_text()
        .then(|| width(out.dtype()).unwrap_or(0) as usize);
    crate::string_ops::multiply_capped(a, &n, cap)
}

/// The bytes of an element of the string dtype `kind` without its padding.
fn content(kind: DType, b: &[u8]) -> &[u8] {
    match kind {
        DType::Str(_) => &b[..trimmed(b).len().next_multiple_of(4)],
        _ => trimmed(b),
    }
}

/// The order of two elements of the string dtype `kind`, by code points or bytes. Their widths may
/// differ: what is missing counts as padding.
#[inline]
fn compare(kind: DType, a: &[u8], b: &[u8]) -> Ordering {
    if !matches!(kind, DType::Str(_)) {
        return trimmed(a).cmp(trimmed(b));
    }
    // Code point by code point, the shorter padded with 0: the same order as the code points
    // without their padding, and nothing to allocate.
    let (a, _) = a.as_chunks::<4>();
    let (b, _) = b.as_chunks::<4>();
    let n = a.len().min(b.len());
    // The first unit that differs, found on the bytes; only it is read as a number.
    if let Some(i) = (0..n).find(|&i| a[i] != b[i]) {
        return u32::from_ne_bytes(a[i]).cmp(&u32::from_ne_bytes(b[i]));
    }
    let zero = |rest: &[[u8; 4]]| rest.iter().all(|u| *u == [0; 4]);
    match (zero(&a[n..]), zero(&b[n..])) {
        (true, true) => Ordering::Equal,
        (false, _) => Ordering::Greater,
        (_, false) => Ordering::Less,
    }
}

/// Whether two elements of the string dtype `kind` are equal: their bytes, where both have the
/// same width.
#[inline]
fn equal(kind: DType, a: &[u8], b: &[u8]) -> bool {
    if a.len() == b.len() {
        a == b
    } else {
        compare(kind, a, b).is_eq()
    }
}

/// `what` over `axes` of an array of this family.
/// Only `argmax` and `argmin`: NumPy has no `maximum` and the like for strings.
pub(crate) fn reduce(
    a: &Array,
    what: Reduction,
    axes: Option<&[isize]>,
    opts: ReduceOptions<'_>,
) -> Result<Array> {
    if matches!(what, Reduction::Any | Reduction::All) {
        return crate::reduce::reduce_with(&a.astype(DType::Bool)?, what, axes, opts);
    }
    if matches!(what, Reduction::Argmax | Reduction::Argmin) {
        let rank = ranks(&[a])?.remove(0);
        return crate::reduce::reduce_with(&rank, what, axes, opts);
    }
    no_reduction(a, what).map_err(|e| match e {
        Error::NotYet { op, dtype } => Error::UnsupportedDType { op, dtype },
        e => e,
    })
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
///
/// The elements sort by a number made of their first 16 bytes after the prefix they all share
/// (four code points, or sixteen bytes), and only elements with the same number are compared in
/// full.
pub(crate) fn ranks(arrays: &[&Array]) -> Result<Vec<Array>> {
    let kind = arrays[0].dtype();
    let items = arrays.iter().map(|a| a.try_element_bytes());
    let items: Vec<Vec<&[u8]>> = items.collect::<Result<_>>()?;
    let all: Vec<&[u8]> = items.iter().flatten().copied().collect();
    let unit = if matches!(kind, DType::Str(_)) { 4 } else { 1 };
    let skip = shared_prefix(&all) / unit * unit;
    let key = |e: &[u8]| -> u128 {
        let rest = e.get(skip..).unwrap_or(&[]);
        let mut k = 0u128;
        for i in (0..16).step_by(unit) {
            let part: u128 = match unit {
                4 => rest
                    .get(i..i + 4)
                    .map_or(0, |u| u32::from_ne_bytes([u[0], u[1], u[2], u[3]]).into()),
                _ => rest.get(i).map_or(0, |&b| b.into()),
            };
            k = (k << (8 * unit)) | part;
        }
        k
    };
    let mut order: Vec<(u128, usize)> = all.iter().enumerate().map(|(i, e)| (key(e), i)).collect();
    order.sort_unstable();
    // Elements longer than the number are compared in full where their numbers are equal.
    let longer = all.iter().any(|e| e.len() > skip + 16);
    let mut from = 0;
    while from < order.len() {
        let key = order[from].0;
        let to = from + order[from..].iter().take_while(|o| o.0 == key).count();
        if longer && to - from > 1 {
            order[from..to].sort_unstable_by(|x, y| compare(kind, all[x.1], all[y.1]));
        }
        from = to;
    }
    let mut ranks = vec![0i64; all.len()];
    let mut rank = 0;
    for k in 1..order.len() {
        let (a, b) = (order[k - 1], order[k]);
        let differ = a.0 != b.0 || (longer && compare(kind, all[a.1], all[b.1]).is_ne());
        rank += i64::from(differ);
        ranks[b.1] = rank;
    }
    let mut at = 0;
    arrays
        .iter()
        .map(|a| {
            let part = ranks[at..at + a.len()].to_vec();
            at += a.len();
            Array::from_vec(part, a.shape())
        })
        .collect()
}

/// How many leading bytes all of `elements` share.
fn shared_prefix(elements: &[&[u8]]) -> usize {
    let Some((first, rest)) = elements.split_first() else {
        return 0;
    };
    let mut n = first.len();
    for e in rest {
        n = first[..n]
            .iter()
            .zip(*e)
            .take_while(|(x, y)| x == y)
            .count();
        if n == 0 {
            break;
        }
    }
    n
}

/// The elements of the 1-d `a` as `numpy.array2string` writes them.
pub(crate) fn words(a: &Array, _o: &PrintOptions) -> Result<Vec<String>> {
    a.try_element_bytes()?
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

    #[test]
    fn numbers_and_errors_as_python() {
        let n = |v: &[&str], to| Array::from_strs(v, &[v.len()]).unwrap().astype(to);
        let r = n(&["\u{661}\u{662}", " 7 "], DType::I64).unwrap();
        assert_eq!(r.to_vec::<i64>().unwrap(), [12, 7]);
        assert!(matches!(n(&["300"], DType::U8), Err(Error::Bounds(_))));
        assert!(matches!(n(&["-129"], DType::I8), Err(Error::Bounds(_))));
        let e = n(&["\u{e9}"], DType::Bytes(0)).unwrap_err();
        assert!(matches!(e, Error::Codec { encode: true, .. }));
        let b = Array::from_bytes(DType::Bytes(1), &[1], b"\xff").unwrap();
        let e = b.astype(DType::Str(0)).unwrap_err();
        assert!(matches!(e, Error::Codec { encode: false, .. }));
        assert_eq!(
            e.to_string(),
            "'ascii' codec can't decode byte 0xff in position 0: ordinal not in range(128)"
        );
    }

    #[test]
    fn strings_to_datetimes() {
        let a = Array::from_strs(&["2020-01-02", "2020-01-01T10"], &[2]).unwrap();
        let d = a.astype(DType::Datetime(crate::TimeUnit::GENERIC)).unwrap();
        assert_eq!(d.dtype().to_string(), "datetime64[h]");
    }
}
