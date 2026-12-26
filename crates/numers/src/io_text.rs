//! Arrays as text: `numpy.loadtxt`, `savetxt`, `genfromtxt` and `fromstring`, plus the
//! printf-style formatting that `savetxt` and `tofile` share.
#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::io::{Read, Write};

use crate::array::Array;
use crate::dtype::DType;
use crate::element::Element;
use crate::error::{Error, Result};
use crate::io_binary::io_err;
use crate::kernels::complex::Complex;
use crate::layout::Order;
use crate::print::{Trim, complex_str, exact_fixed, exact_sci, float_str};
use crate::scalar::Scalar;
use crate::structured::{Field, StructLayout};

// Parsing

/// A float, written as NumPy's text readers accept it: `1`, `-2.5e3`, `.5`, `inf`, `NaN`, and C's
/// `nan(chars)`.
fn real(t: &str) -> Option<f64> {
    t.parse().ok().or_else(|| {
        let (number, rest) = t.strip_suffix(')')?.split_once('(')?;
        let payload = rest.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
        number.parse::<f64>().ok().filter(|x| x.is_nan() && payload)
    })
}

/// `1`, `2j`, `1+2j`, `(1-2.5e3j)`, as Python's `complex()` reads them.
pub(crate) fn complex(t: &str) -> Option<Complex<f64>> {
    let t = t
        .strip_prefix('(')
        .and_then(|t| t.strip_suffix(')'))
        .map_or(t, str::trim);
    let Some(body) = t.strip_suffix(['j', 'J']) else {
        return real(t).map(|re| Complex::new(re, 0.0));
    };
    let b = body.as_bytes();
    // The sign that starts the imaginary part: not the first character, not in an exponent.
    let split = (1..b.len())
        .rev()
        .find(|&i| matches!(b[i], b'+' | b'-') && !matches!(b[i - 1], b'e' | b'E'));
    let (re, im) = match split {
        // NumPy also reads `7+-5j`.
        Some(i) => {
            let re = &body[..i];
            (real(re.strip_suffix('+').unwrap_or(re))?, &body[i..])
        }
        None => (0.0, body),
    };
    let im = match im {
        "" | "+" => 1.0,
        "-" => -1.0,
        _ => real(im)?,
    };
    Some(Complex::new(re, im))
}

/// An integer written as a float, like `3.0`, which NumPy still reads into integer dtypes.
fn integral(t: &str) -> Option<f64> {
    real(t).filter(|x| x.is_finite() && x.fract() == 0.0)
}

/// One token as an element of `dtype`, or `None` if it does not read as one or is out of
/// its range. Surrounding whitespace is ignored.
pub fn parse_token(token: &str, dtype: DType) -> Option<Scalar> {
    let t = token.trim();
    match dtype {
        DType::Bool => match t {
            "True" | "true" => Some(Scalar::Bool(true)),
            "False" | "false" => Some(Scalar::Bool(false)),
            _ => real(t).map(|x| Scalar::Bool(x != 0.0)),
        },
        DType::F16 => real(t).map(|x| Scalar::F16(crate::half::f16::from_f64(x))),
        DType::F32 => t.parse().ok().map(Scalar::F32),
        DType::F64 => real(t).map(Scalar::F64),
        DType::C64 => complex(t).map(|z| Scalar::C64(Complex::new(z.re as f32, z.im as f32))),
        DType::C128 => complex(t).map(Scalar::C128),
        DType::U8 | DType::U16 | DType::U32 | DType::U64 => t
            .parse()
            .ok()
            .or_else(|| {
                integral(t)
                    .filter(|&x| (0.0..18446744073709551616.0).contains(&x))
                    .map(|x| x as u64)
            })
            .and_then(|v| Scalar::U64(v).cast_checked(dtype).ok()),
        DType::I8 | DType::I16 | DType::I32 | DType::I64 => t
            .parse()
            .ok()
            .or_else(|| {
                integral(t)
                    .filter(|&x| (-9223372036854775808.0..9223372036854775808.0).contains(&x))
                    .map(|x| x as i64)
            })
            .and_then(|v| Scalar::I64(v).cast_checked(dtype).ok()),
        crate::dtype::not_numeric!() => None,
    }
}

/// An array of `shape` holding `values` (already of `dtype`) in C order.
fn from_scalars(values: &[Scalar], dtype: DType, shape: &[usize]) -> Result<Array> {
    let a = Array::zeros(dtype, &[values.len()], Order::C)?;
    for (i, &v) in values.iter().enumerate() {
        a.write_scalar(&[i], v)?;
    }
    a.reshape(shape).ok_or(Error::ShapeMismatch)
}

/// NumPy's `_ensure_ndmin_ndarray`: squeeze, then grow to at least `ndmin` axes, a 1-d array
/// becoming a column.
fn ensure_ndmin(a: Array, ndmin: usize) -> Result<Array> {
    if ndmin > 2 {
        return Err(Error::InvalidValue);
    }
    let mut shape = a.shape().to_vec();
    if shape.len() > ndmin {
        shape.retain(|&d| d != 1);
    }
    let shape = match (ndmin, shape.len()) {
        (1, 0) => vec![1],
        (2, 0) => vec![1, 1],
        (2, 1) => vec![shape[0], 1],
        _ => shape,
    };
    a.reshape(&shape).ok_or(Error::ShapeMismatch)
}

// Reading

/// NumPy's checks of `ndmin`, `skiprows` and `max_rows` of `loadtxt`, which it makes before it
/// opens the file.
pub fn check_loadtxt_counts(ndmin: i64, skiprows: i64, max_rows: Option<i64>) -> Result<()> {
    if !(0..=2).contains(&ndmin) {
        return Err(Error::Value(format!(
            "Illegal value of ndmin keyword: {ndmin}"
        )));
    }
    if skiprows < 0 || max_rows.is_some_and(|n| n < 0) {
        return Err(Error::value("argument must be nonnegative"));
    }
    Ok(())
}

/// How the bytes of a text file map to characters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Encoding {
    #[default]
    Utf8,
    /// Every byte is the character of the same number.
    Latin1,
}

fn read_text(mut r: impl Read, encoding: Encoding) -> Result<String> {
    let mut bytes = Vec::new();
    r.read_to_end(&mut bytes).map_err(io_err)?;
    let text = match encoding {
        Encoding::Utf8 => {
            String::from_utf8(bytes).map_err(|_| Error::Io("not UTF-8 text".into()))?
        }
        Encoding::Latin1 => bytes.iter().map(|&b| char::from(b)).collect(),
    };
    // Universal newlines, as NumPy opens its files.
    Ok(match text.contains('\r') {
        true => text.replace("\r\n", "\n").replace('\r', "\n"),
        false => text,
    })
}

/// `line` up to the first of the `comments` markers.
fn strip_comment<'a>(line: &'a str, comments: &[String]) -> &'a str {
    let cut = comments
        .iter()
        .filter(|c| !c.is_empty())
        .filter_map(|c| line.find(c.as_str()))
        .min();
    cut.map_or(line, |i| &line[..i])
}

/// The fields of a line: split on whitespace without a delimiter, else on it.
fn fields<'a>(line: &'a str, delimiter: Option<&str>) -> Vec<&'a str> {
    match delimiter {
        None => line.split_whitespace().collect(),
        Some(_) if line.trim().is_empty() => Vec::new(),
        Some(d) => line.split(d).collect(),
    }
}

/// The fields named by `usecols` (negative from the end), or all of them.
fn pick<S: Clone>(fields: Vec<S>, usecols: Option<&[isize]>, line: usize) -> Result<Vec<S>> {
    let Some(cols) = usecols else {
        return Ok(fields);
    };
    let n = fields.len() as isize;
    cols.iter()
        .map(|&c| {
            let i = if c < 0 { n + c } else { c };
            (0..n)
                .contains(&i)
                .then(|| fields[i as usize].clone())
                .ok_or_else(|| {
                    Error::Io(format!(
                        "invalid column index {c} at row {line} with {n} columns"
                    ))
                })
        })
        .collect()
}

/// The data rows of a text: (line number, fields), past comments and blank lines.
fn rows<'a>(
    text: &'a str,
    skip: usize,
    comments: &[String],
    delimiter: Option<&str>,
    usecols: Option<&[isize]>,
) -> Result<Vec<(usize, Vec<&'a str>)>> {
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate().skip(skip) {
        let f = fields(strip_comment(line, comments), delimiter);
        if !f.is_empty() {
            out.push((i + 1, pick(f, usecols, i + 1)?));
        }
    }
    Ok(out)
}

/// [`rows`] of a text in which `quote`s around a field keep delimiters, comments and line ends in it,
/// and a doubled quote inside them stands for one. A missing closing quote is no error.
fn quoted_rows(text: &str, o: &LoadTxt, quote: char) -> Result<Vec<(usize, Vec<String>)>> {
    let one_char = |s: &str| {
        let mut c = s.chars();
        c.next().filter(|_| c.next().is_none())
    };
    let comment = match &o.comments[..] {
        [] => None,
        [c] if one_char(c).is_some() => one_char(c),
        _ => {
            return Err(Error::value(
                "when multiple comments or a multi-character comment is given, quotes are not \
                 supported.  In this case quotechar must be set to None.",
            ));
        }
    };
    let delimiter = match &o.delimiter {
        None => None,
        Some(d) => Some(one_char(d).ok_or_else(|| {
            Error::dtype(format!(
                "Text reading control character must be a single unicode character or None; but \
                 got: '{d}'"
            ))
        })?),
    };
    if matches!(quote, '\n' | '\r') {
        return Err(Error::dtype(
            "control character 'quotechar' cannot be a newline (`\\r` or `\\n`).",
        ));
    }
    let clash = match delimiter {
        _ if comment == Some(quote) => Some("'comment' and 'quotechar'"),
        Some(d) if d == quote => Some("'quotechar' and 'delimiter'"),
        None if quote.is_whitespace() => Some("'delimiter' and 'quotechar'"),
        _ => None,
    };
    if let Some(names) = clash {
        return Err(Error::dtype(format!(
            "The values for control characters {names} are incompatible"
        )));
    }

    let skipped = text.split_inclusive('\n').take(o.skiprows);
    let mut chars = text[skipped.map(str::len).sum()..].chars().peekable();
    let mut line = o.skiprows + 1;
    let mut out = Vec::new();
    while chars.peek().is_some() && o.max_rows.is_none_or(|max| out.len() < max) {
        let (first_line, mut quoted) = (line, false);
        let mut row: Vec<String> = Vec::new();
        'row: loop {
            if delimiter.is_none() {
                while chars
                    .next_if(|c| c.is_whitespace() && !matches!(c, '\n' | '\r'))
                    .is_some()
                {}
            }
            let mut field = String::new();
            let mut inside = chars.next_if_eq(&quote).is_some();
            let started = inside;
            quoted |= inside;
            let ends_row = loop {
                let Some(c) = chars.next() else { break true };
                if inside {
                    if c != quote {
                        line += usize::from(c == '\n');
                        field.push(c);
                    } else if chars.next_if_eq(&quote).is_some() {
                        field.push(quote);
                    } else {
                        inside = false;
                    }
                } else if Some(c) == comment {
                    while chars.next_if(|c| !matches!(c, '\n' | '\r')).is_some() {}
                } else if matches!(c, '\n' | '\r') {
                    if c == '\r' {
                        chars.next_if_eq(&'\n');
                    }
                    line += 1;
                    break true;
                } else if delimiter.map_or(c.is_whitespace(), |d| c == d) {
                    break false;
                } else {
                    field.push(c);
                }
            };
            // The end of a line after whitespace starts no field.
            if delimiter.is_some() || started || !field.is_empty() {
                row.push(field);
            }
            if ends_row {
                break 'row;
            }
        }
        if quoted || row.len() > 1 || row.iter().any(|f| !f.trim().is_empty()) {
            out.push((first_line, pick(row, o.usecols.as_deref(), first_line)?));
        }
    }
    Ok(out)
}

/// What turns the fields of a column into elements in place of the usual parsing.
pub type Converter<'a> = Box<dyn FnMut(&str) -> Result<Scalar> + Send + 'a>;

/// [`Converter`] with a result of any dtype.
pub type ElementConverter<'a> = Box<dyn FnMut(&str) -> Result<Element> + Send + 'a>;

/// Which of `converters` reads each of the `width` columns. A converter is for every column
/// (`None`) or for one, named as in `usecols` if that is given and else counted from either end.
fn converter_of<F>(
    converters: &[(Option<isize>, F)],
    width: usize,
    usecols: Option<&[isize]>,
) -> Result<Vec<Option<usize>>> {
    let mut of = vec![None; width];
    for (i, (column, _)) in converters.iter().enumerate() {
        match (*column, usecols) {
            (None, _) => of.fill(Some(i)),
            (Some(c), Some(cols)) => {
                if let Some(j) = cols.iter().position(|&u| u == c) {
                    of[j] = Some(i);
                }
            }
            (Some(c), None) => {
                let j = if c < 0 { c + width as isize } else { c };
                match usize::try_from(j).ok().and_then(|j| of.get_mut(j)) {
                    Some(slot) => *slot = Some(i),
                    None => {
                        return Err(Error::Value(format!(
                            "converter specified for column {c}, which is invalid for the number \
                             of fields {width}."
                        )));
                    }
                }
            }
        }
    }
    Ok(of)
}

/// Checks that every row has as many fields as the first.
fn check_width<S>(rows: &[(usize, Vec<S>)]) -> Result<usize> {
    let width = rows.first().map_or(0, |r| r.1.len());
    match rows.iter().enumerate().find(|(_, r)| r.1.len() != width) {
        Some((i, (_, f))) => Err(Error::Io(format!(
            "the number of columns changed from {width} to {} at row {}; use `usecols` to \
             select a subset and avoid this error",
            f.len(),
            i + 1
        ))),
        None => Ok(width),
    }
}

/// The shape of `n` rows of `width` fields; NumPy reads no rows at all as a 1-d array.
fn table_shape(n: usize, width: usize, usecols: Option<&[isize]>) -> Vec<usize> {
    match (n, usecols) {
        (0, None) => vec![0],
        (0, Some(u)) => vec![0, u.len()],
        _ => vec![n, width],
    }
}

/// Options of [`loadtxt`], with NumPy's defaults.
#[derive(Clone, Debug)]
pub struct LoadTxt {
    pub dtype: DType,
    /// Markers that start a comment; the rest of the line is ignored.
    pub comments: Vec<String>,
    /// The field separator; `None` splits on runs of whitespace.
    pub delimiter: Option<String>,
    /// Lines skipped at the start, comments included.
    pub skiprows: usize,
    /// Columns to read, negative from the end.
    pub usecols: Option<Vec<isize>>,
    /// Return the transpose, so that columns unpack into variables.
    pub unpack: bool,
    /// At least this many axes: 0, 1 or 2.
    pub ndmin: usize,
    pub encoding: Encoding,
    /// At most this many rows of data, not counting comments and blank lines.
    pub max_rows: Option<usize>,
    /// The character that quotes a field; inside quotes delimiters, comments and line ends are
    /// text.
    pub quotechar: Option<char>,
}

impl Default for LoadTxt {
    fn default() -> Self {
        LoadTxt {
            dtype: DType::F64,
            comments: vec!["#".into()],
            delimiter: None,
            skiprows: 0,
            usecols: None,
            unpack: false,
            ndmin: 0,
            encoding: Encoding::Utf8,
            max_rows: None,
            quotechar: None,
        }
    }
}

/// `numpy.loadtxt`: a table of numbers, every row with the same number of fields.
pub fn loadtxt(r: impl Read, o: &LoadTxt) -> Result<Array> {
    loadtxt_with(r, o, &mut [])
}

/// [`loadtxt`] with `converters`: what reads the fields of one column, or of all for `None`.
///
/// ```
/// use numers::Scalar;
/// use numers::io_text::{Converter, LoadTxt, loadtxt_with};
///
/// let percent: Converter = Box::new(|s| Ok(Scalar::F64(s.trim_end_matches('%').len() as f64)));
/// let o = LoadTxt { delimiter: Some(",".into()), ..Default::default() };
/// let a = loadtxt_with("1,50%\n2,7%".as_bytes(), &o, &mut [(Some(-1), percent)])?;
/// assert_eq!(a.to_vec::<f64>(), Some(vec![1.0, 2.0, 2.0, 1.0]));
/// # Ok::<(), numers::Error>(())
/// ```
pub fn loadtxt_with(
    r: impl Read,
    o: &LoadTxt,
    converters: &mut [(Option<isize>, Converter<'_>)],
) -> Result<Array> {
    let mut elements: Vec<(Option<isize>, ElementConverter<'_>)> = converters
        .iter_mut()
        .map(|(column, f)| {
            let f: ElementConverter<'_> = Box::new(move |s| f(s).map(Element::Scalar));
            (*column, f)
        })
        .collect();
    loadtxt_elements(r, o, &mut elements)
}

/// [`loadtxt_with`] with converters that may also give text, for string and structured dtypes.
///
/// ```
/// use numers::{DType, Element};
/// use numers::io_text::{ElementConverter, LoadTxt, loadtxt_elements};
///
/// let upper: ElementConverter = Box::new(|s| Ok(Element::Str(s.to_uppercase())));
/// let o = LoadTxt { dtype: DType::Str(0), ..Default::default() };
/// let a = loadtxt_elements("ab c".as_bytes(), &o, &mut [(None, upper)])?;
/// assert_eq!(a.to_strings()?, ["AB", "C"]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn loadtxt_elements(
    r: impl Read,
    o: &LoadTxt,
    converters: &mut [(Option<isize>, ElementConverter<'_>)],
) -> Result<Array> {
    if let DType::Swapped(&dtype) = o.dtype {
        let native = LoadTxt { dtype, ..o.clone() };
        return loadtxt_elements(r, &native, converters)?.in_order_of(o.dtype);
    }
    if matches!(o.dtype, DType::Opaque { .. }) {
        o.dtype.numeric("reading text files")?;
    }
    check_controls(o)?;
    let text = read_text(r, o.encoding)?;
    if let Some(quote) = o.quotechar {
        return load_rows(&quoted_rows(&text, o, quote)?, o, converters);
    }
    let usecols = o.usecols.as_deref();
    let mut rows = rows(
        &text,
        o.skiprows,
        &o.comments,
        o.delimiter.as_deref(),
        usecols,
    )?;
    if let Some(max) = o.max_rows {
        rows.truncate(max);
    }
    load_rows(&rows, o, converters)
}

/// The `TypeError`s of NumPy for a delimiter and comment markers that cannot be told apart.
fn check_controls(o: &LoadTxt) -> Result<()> {
    let one = |s: &str| (s.chars().count() == 1).then(|| s.chars().next()).flatten();
    let delimiter = o.delimiter.as_deref();
    for (what, s) in delimiter
        .map(|d| ("delimiter", d))
        .into_iter()
        .chain(o.comments.iter().map(|c| ("comment", c.as_str())))
    {
        if matches!(s, "\n" | "\r") {
            return Err(Error::Type(format!(
                "control character '{what}' cannot be a newline (`\\r` or `\\n`)."
            )));
        }
    }
    if let Some(d) = delimiter.filter(|d| one(d).is_none()) {
        return Err(Error::Type(format!(
            "Text reading control character must be a single unicode character or None; but got: \
             '{d}'"
        )));
    }
    if o.comments.iter().any(String::is_empty) {
        return Err(Error::value(
            "comments cannot be an empty string. Use comments=None to disable comments.",
        ));
    }
    match (&o.comments[..], delimiter) {
        ([c], Some(d)) if c == d && one(c).is_some() => {}
        ([c], None) if one(c).is_some_and(char::is_whitespace) => {}
        ([c], _) if one(c).is_some() => return Ok(()),
        (all, Some(d)) if all.iter().any(|c| c.contains(d)) => {
            return Err(Error::Type(format!(
                "Comment characters '{all:?}' cannot include the delimiter '{d}'"
            )));
        }
        _ => return Ok(()),
    }
    Err(Error::Type(
        "The values for control characters 'comment' and 'delimiter' are incompatible".into(),
    ))
}

/// A column of a table of strings or times: an array of `shape` of `dtype`, a string width or a
/// time unit that `dtype` leaves open read off the elements. Byte strings take `latin1` text.
fn text_table(mut items: Vec<Element>, dtype: DType, shape: &[usize]) -> Result<Array> {
    if matches!(dtype, DType::Bytes(_)) {
        for e in &mut items {
            if let Element::Str(s) = e {
                let bytes = s
                    .chars()
                    .map(u8::try_from)
                    .collect::<std::result::Result<_, _>>();
                *e = Element::Bytes(bytes.map_err(|_| {
                    Error::Value(format!("'{s}' has characters that latin1 lacks"))
                })?);
            }
        }
    }
    if let DType::VString(spec) = dtype {
        let values = items
            .iter()
            // A converter of `encoding='bytes'` gives latin-1 bytes back.
            .map(|e| match e {
                Element::Bytes(b) => Ok(Some(b.iter().map(|&c| char::from(c)).collect())),
                e => e.text().map(Some),
            })
            .collect::<Result<Vec<_>>>()?;
        return Array::from_vstrings(spec, &values, shape);
    }
    let widest = |items: &[Element]| -> Result<u32> {
        let mut widest = 1;
        for e in items {
            let n = match e {
                Element::Str(s) => s.chars().count(),
                Element::Bytes(b) => b.len(),
                e => e.text()?.chars().count(),
            };
            widest = widest.max(u32::try_from(n).map_err(|_| Error::Overflow)?);
        }
        Ok(widest)
    };
    // A unit left open is the finest of the data, which the cast of an array of strings finds.
    let generic = matches!(dtype, DType::Datetime(u) if u.is_generic());
    let to = match dtype {
        DType::Str(0) => DType::Str(widest(&items)?),
        DType::Bytes(0) => DType::Bytes(widest(&items)?),
        _ if generic => DType::Str(widest(&items)?),
        d => d,
    };
    let count = items.len();
    let mut bytes = Vec::with_capacity(count.saturating_mul(to.size()));
    for e in &items {
        e.write(to, &mut bytes)?;
    }
    let a = Array::from_bytes(to, &[count], &bytes)?;
    let a = if generic {
        crate::element::cast(&a, dtype)?
    } else {
        a
    };
    a.reshape(shape).ok_or(Error::ShapeMismatch)
}

fn load_rows<S: AsRef<str>>(
    rows: &[(usize, Vec<S>)],
    o: &LoadTxt,
    converters: &mut [(Option<isize>, ElementConverter<'_>)],
) -> Result<Array> {
    let usecols = o.usecols.as_deref();
    // A record dtype says how many fields a row has; else every row has as many as the first.
    let width = match o.dtype.fields() {
        Some(_) => crate::structured::leaves(o.dtype).len(),
        None => check_width(rows)?,
    };
    let of = match rows.len() {
        0 => Vec::new(),
        _ => converter_of(converters, width, usecols)?,
    };
    if o.dtype.fields().is_some() {
        return ensure_ndmin(records(rows, o.dtype, None, &of, converters)?, o.ndmin);
    }
    let shape = table_shape(rows.len(), width, usecols);
    let finish = |a: Array| {
        let a = ensure_ndmin(a, o.ndmin)?;
        Ok(if o.unpack { a.t() } else { a })
    };
    if !o.dtype.is_numeric() {
        let mut items = Vec::with_capacity(rows.len() * width);
        for (_, fields) in rows {
            for (t, converter) in fields.iter().zip(&of) {
                items.push(match converter {
                    Some(c) => converters[*c].1(t.as_ref())?,
                    None => Element::Str(t.as_ref().to_string()),
                });
            }
        }
        return finish(text_table(items, o.dtype, &shape)?);
    }
    let mut values = Vec::with_capacity(rows.len() * width);
    for (i, (_, fields)) in rows.iter().enumerate() {
        for (j, t) in fields.iter().enumerate() {
            let t = t.as_ref();
            let value = match of[j] {
                Some(c) => match converters[c].1(t) {
                    Ok(Element::Scalar(s)) => Some(s),
                    _ => None,
                },
                None => parse_token(t, o.dtype),
            };
            values.push(value.ok_or_else(|| {
                Error::Value(format!(
                    "could not convert string '{t}' to {} at row {i}, column {}.",
                    o.dtype.name(),
                    j + 1
                ))
            })?);
        }
    }
    finish(from_scalars(&values, o.dtype, &shape)?)
}

/// What fills a text field of a record that is missing or does not read: `None` to fail.
type Fill<'a> = Option<&'a dyn Fn(DType, &str) -> Option<Element>>;

/// The rows as records of `dtype`: a text field for each of its
/// [`leaves`](crate::structured::leaves), nested records and fields with a shape flattened.
fn records<S: AsRef<str>>(
    rows: &[(usize, Vec<S>)],
    dtype: DType,
    fill: Fill<'_>,
    of: &[Option<usize>],
    converters: &mut [(Option<isize>, ElementConverter<'_>)],
) -> Result<Array> {
    let leaves = crate::structured::leaves(dtype);
    let mut out = Vec::with_capacity(rows.len());
    for (i, (line, fields)) in rows.iter().enumerate() {
        if fields.len() != leaves.len() {
            return Err(Error::Value(format!(
                "the dtype passed requires {} columns but {} were found at row {line}",
                leaves.len(),
                fields.len()
            )));
        }
        let mut row = Vec::with_capacity(leaves.len());
        for (j, (t, &(_, d))) in fields.iter().zip(&leaves).enumerate() {
            let t = t.as_ref();
            if let Some(c) = of.get(j).copied().flatten() {
                row.push(converters[c].1(t)?);
            } else if let Some(e) = fill.and_then(|f| f(d, t)) {
                row.push(e);
            } else if d.is_numeric() {
                row.push(Element::Scalar(parse_token(t, d).ok_or_else(|| {
                    Error::Value(format!(
                        "could not convert string '{t}' to {} at row {i}, column {}.",
                        d.name(),
                        j + 1
                    ))
                })?));
            } else {
                row.push(Element::Str(t.to_string()));
            }
        }
        out.push(row);
    }
    crate::structured::from_leaves(dtype, &out)
}

/// Field names as NumPy's `genfromtxt` cleans them: trimmed, spaces made `_`, the characters
/// ``~!@#$%^&*()-=+\|]}[{';: /?.>,<`` dropped, `_` after `return`, `file` and `print`, `f{i}`
/// for none left; `a_1`, `a_2` for the second and third `a`.
fn clean_names(names: Vec<String>) -> Vec<String> {
    let drop = "~!@#$%^&*()-=+\\|]}[{';: /?.>,<";
    let mut seen: HashMap<String, usize> = HashMap::new();
    let mut unique = |n: String| {
        let mut cnt = seen.get(&n).copied().unwrap_or(0);
        let mut name = n.clone();
        if cnt > 0 {
            name = format!("{n}_{cnt}");
            while seen.contains_key(&name) {
                cnt += 1;
                name = format!("{n}_{cnt}");
            }
        }
        seen.insert(n, cnt + 1);
        seen.entry(name.clone()).or_insert(1);
        name
    };
    names
        .into_iter()
        .enumerate()
        .map(|(i, n)| {
            let n: String = n
                .trim()
                .replace(' ', "_")
                .chars()
                .filter(|c| !drop.contains(*c))
                .collect();
            match n.as_str() {
                "" => format!("f{i}"),
                "return" | "file" | "print" => n + "_",
                _ => n,
            }
        })
        .map(&mut unique)
        .collect()
}

/// The names in the first line after `skip` that has fields, the text after a comment marker
/// included, and the number of lines up to it.
fn header_names(
    text: &str,
    skip: usize,
    comments: &str,
    delimiter: Option<&str>,
) -> (usize, Vec<String>) {
    for (i, line) in text.lines().enumerate().skip(skip) {
        let line = match line.find(comments) {
            Some(k) if !comments.is_empty() => line[k + comments.len()..].replace(comments, ""),
            _ => line.to_string(),
        };
        let names: Vec<String> = fields(&line, delimiter)
            .iter()
            .map(|s| s.trim().to_string())
            .collect();
        if !names.is_empty() {
            return (i + 1, names);
        }
    }
    (skip, Vec::new())
}

/// `dtype` with the fields `names`: its own renamed, or, for a dtype without fields, a field of
/// it for each name.
fn named_dtype(dtype: DType, names: &[String]) -> Result<DType> {
    let Some(layout) = dtype.fields() else {
        let fields = names.iter().map(|n| Field::new(n, dtype)).collect();
        return StructLayout::packed(fields, false);
    };
    let mut fields = layout.fields().to_vec();
    for (f, n) in fields.iter_mut().zip(names) {
        f.name.clone_from(n);
    }
    StructLayout::placed(fields, Some(layout.size()), layout.is_aligned())
}

/// Options of [`genfromtxt`], with NumPy's defaults.
#[derive(Clone, Debug)]
pub struct GenFromTxt {
    /// `None` is NumPy's `dtype=None`: the type is read off the data, see [`genfromtxt`].
    pub dtype: Option<DType>,
    pub comments: String,
    /// The field separator; `None` splits on runs of whitespace.
    pub delimiter: Option<String>,
    /// Lines skipped at the start.
    pub skip_header: usize,
    /// Data rows dropped at the end.
    pub skip_footer: usize,
    pub usecols: Option<Vec<isize>>,
    /// Fields that mean "missing", besides empty ones.
    pub missing_values: Vec<String>,
    /// What missing and unreadable fields become; `None` is NumPy's default: NaN for floats,
    /// `-1` for integers, `False` for booleans.
    pub filling_values: Option<Scalar>,
    /// At least this many axes: 0, 1 or 2.
    pub ndmin: usize,
    pub encoding: Encoding,
    /// The names of the fields of records, one per column (or per column of all, with
    /// `usecols`). With names the result is records, also of a `dtype` without fields.
    pub names: Option<Vec<String>>,
    /// Read the names from the first line with fields after `skip_header`, comment or not
    /// (NumPy's `names=True`).
    pub names_from_header: bool,
    /// Entries of `usecols` given by field name, by their place in it: the number there is
    /// replaced by the column of the field of that name.
    pub usecol_names: Vec<(usize, String)>,
    /// The result transposed; records stay as they are (their fields are the columns).
    pub unpack: bool,
    /// NumPy's `encoding="bytes"`: the text columns that `dtype: None` finds are byte strings,
    /// unless one of them has text beyond ASCII.
    pub text_as_bytes: bool,
}

impl Default for GenFromTxt {
    fn default() -> Self {
        GenFromTxt {
            dtype: Some(DType::F64),
            comments: "#".into(),
            delimiter: None,
            skip_header: 0,
            skip_footer: 0,
            usecols: None,
            missing_values: Vec::new(),
            filling_values: None,
            ndmin: 0,
            encoding: Encoding::Utf8,
            names: None,
            names_from_header: false,
            usecol_names: Vec::new(),
            unpack: false,
            text_as_bytes: false,
        }
    }
}

/// `numpy.genfromtxt` without field names: like [`loadtxt`], but empty, missing and unreadable
/// fields take the filling value instead of failing.
///
/// With `dtype: None` each column takes the first of bool, int64, float64 and complex128 that
/// reads all its fields, else the narrowest `U` that holds it, as NumPy's `dtype=None` does.
/// Columns of different types, or `names`, make records; a structured `dtype` reads a text field
/// for each single element of a record. A column of hexadecimal floats, which NumPy reads as
/// `longdouble`, is [`Error::NotImplemented`].
pub fn genfromtxt(r: impl Read, o: &GenFromTxt) -> Result<Array> {
    genfromtxt_with(r, o, &mut [])
}

/// [`genfromtxt`] with `converters`, as in [`loadtxt_with`]. They get missing fields too; where one
/// fails with [`Error::InvalidValue`] or [`Error::Value`] the element is the filling value.
pub fn genfromtxt_with(
    r: impl Read,
    o: &GenFromTxt,
    converters: &mut [(Option<isize>, Converter<'_>)],
) -> Result<Array> {
    if let Some(d @ DType::Swapped(&dtype)) = o.dtype {
        let native = GenFromTxt {
            dtype: Some(dtype),
            ..o.clone()
        };
        return genfromtxt_with(r, &native, converters)?.in_order_of(d);
    }
    let out = genfromtxt_table(r, o, converters)?;
    Ok(match o.unpack && out.dtype().fields().is_none() {
        true => out.t(),
        false => out,
    })
}

fn genfromtxt_table(
    r: impl Read,
    o: &GenFromTxt,
    converters: &mut [(Option<isize>, Converter<'_>)],
) -> Result<Array> {
    let text = read_text(r, o.encoding)?;
    let comments = [o.comments.clone()];
    let (skip, mut names) = match o.names_from_header {
        true => {
            let (skip, names) =
                header_names(&text, o.skip_header, &o.comments, o.delimiter.as_deref());
            (skip, Some(names))
        }
        false => (o.skip_header, o.names.clone()),
    };
    let mut cols = o.usecols.clone();
    if let (Some(cols), false) = (&mut cols, o.usecol_names.is_empty()) {
        let all = clean_names(names.clone().unwrap_or_default());
        for (at, name) in &o.usecol_names {
            let i = all
                .iter()
                .position(|n| n == name)
                .ok_or_else(|| Error::Value(format!("'{name}' is not in list")))?;
            cols[*at] = i as isize;
        }
    }
    let usecols = cols.as_deref();
    if let (Some(n), Some(cols)) = (&names, usecols)
        && n.len() > cols.len()
    {
        names = Some(pick(n.clone(), usecols, skip)?);
    }
    let names = names.map(clean_names);
    let mut rows = rows(&text, skip, &comments, o.delimiter.as_deref(), usecols)?;
    let Some(dtype) = o.dtype else {
        let width = check_width(&rows)?;
        return infer_table(rows, width, o, usecols, names, converters);
    };
    // The footer may have any number of columns.
    rows.truncate(rows.len().saturating_sub(o.skip_footer));
    let width = check_width(&rows)?;
    let dtype = match &names {
        Some(n) => named_dtype(dtype, n)?,
        None => dtype,
    };
    if dtype.fields().is_some() {
        if !converters.is_empty() {
            return Err(Error::NotImplemented(
                "genfromtxt with converters and a structured dtype",
            ));
        }
        let missing = |t: &str| t.is_empty() || o.missing_values.iter().any(|m| m.trim() == t);
        let fill = |d: DType, t: &str| {
            let t = t.trim();
            if !missing(t) && (!d.is_numeric() || parse_token(t, d).is_some()) {
                return None;
            }
            // As in NumPy, `filling_values` fills numbers only.
            Some(match o.filling_values {
                Some(v) if d.is_numeric() => Element::Scalar(v),
                _ if d.is_float() || d.is_complex() => Element::Scalar(Scalar::F64(f64::NAN)),
                _ if d == DType::Bool => Element::Scalar(Scalar::Bool(false)),
                _ if d.is_numeric() => Element::Scalar(Scalar::I64(-1)),
                _ if d.is_time() => Element::Str("NaT".into()),
                _ => Element::Str(String::new()),
            })
        };
        return ensure_ndmin(records(&rows, dtype, Some(&fill), &[], &mut [])?, o.ndmin);
    }
    let missing = |t: &str| t.is_empty() || o.missing_values.iter().any(|m| m.trim() == t);
    if matches!(
        dtype,
        DType::Str(_) | DType::Bytes(_) | DType::Datetime(_) | DType::Timedelta(_)
    ) && converters.is_empty()
    {
        let fill = if dtype.is_time() { "NaT" } else { "" };
        let items = rows
            .iter()
            .flat_map(|(_, fields)| fields)
            .map(|t| {
                let t = t.trim();
                Element::Str(if missing(t) { fill } else { t }.to_string())
            })
            .collect();
        let a = text_table(items, dtype, &table_shape(rows.len(), width, usecols))?;
        return ensure_ndmin(a, o.ndmin);
    }
    dtype.numeric("reading text files")?;
    let fill = match o.filling_values {
        Some(v) => v.cast_checked(dtype)?,
        None => match dtype {
            DType::F32 | DType::F64 | DType::C64 | DType::C128 => {
                Scalar::F64(f64::NAN).cast_unsafe(dtype)?
            }
            DType::Bool => Scalar::Bool(false),
            _ => Scalar::I64(-1).cast_unsafe(dtype)?,
        },
    };
    let of = match rows.len() {
        0 => Vec::new(),
        _ => converter_of(converters, width, usecols)?,
    };
    let mut values = Vec::with_capacity(rows.len() * width);
    for (_, fields) in &rows {
        for (t, converter) in fields.iter().zip(&of) {
            values.push(match converter {
                Some(i) => match converters[*i].1(t) {
                    Err(Error::InvalidValue | Error::Value(_)) => fill,
                    v => v?,
                },
                None if missing(t.trim()) => fill,
                None => parse_token(t, dtype).unwrap_or(fill),
            });
        }
    }
    let a = from_scalars(&values, dtype, &table_shape(rows.len(), width, usecols))?;
    ensure_ndmin(a, o.ndmin)
}

/// The kinds a `dtype=None` column of [`genfromtxt`] tries, in NumPy's order. `Other` is
/// `longdouble` or a string, which numers does not have.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Guess {
    Bool,
    Int,
    Float,
    Complex,
    Other,
}

impl Guess {
    fn dtype(self) -> Option<DType> {
        match self {
            Guess::Bool => Some(DType::Bool),
            Guess::Int => Some(DType::I64),
            Guess::Float => Some(DType::F64),
            Guess::Complex => Some(DType::C128),
            Guess::Other => None,
        }
    }

    /// NumPy's default for a missing field of this kind.
    fn missing(self) -> Scalar {
        match self {
            Guess::Int => Scalar::I64(-1),
            Guess::Float => Scalar::F64(f64::NAN),
            Guess::Complex => Scalar::C128(Complex::new(f64::NAN, 0.0)),
            Guess::Bool | Guess::Other => Scalar::Bool(false),
        }
    }

    /// `t` read as Python's `str2bool`, `int`, `float` or `complex` reads it.
    fn read(self, t: &str) -> Option<Scalar> {
        match self {
            Guess::Bool if t.eq_ignore_ascii_case("true") => Some(Scalar::Bool(true)),
            Guess::Bool if t.eq_ignore_ascii_case("false") => Some(Scalar::Bool(false)),
            Guess::Bool | Guess::Other => None,
            Guess::Int => {
                let t = python_digits(t.trim())?;
                let digits = t.strip_prefix(['+', '-']).unwrap_or(&t);
                if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                    return None;
                }
                t.parse().ok().map(Scalar::I64)
            }
            Guess::Float => real(&python_digits(t.trim())?).map(Scalar::F64),
            Guess::Complex => complex(&python_digits(t.trim())?).map(Scalar::C128),
        }
    }
}

/// Whether `t` is a float in hexadecimal, as `0x1.8p3`.
fn hex_float(t: &str) -> bool {
    let t = t.strip_prefix(['+', '-']).unwrap_or(t);
    let Some(body) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) else {
        return false;
    };
    let (mantissa, exp) = body.split_once(['p', 'P']).unwrap_or((body, "0"));
    let exp = exp.strip_prefix(['+', '-']).unwrap_or(exp);
    mantissa.bytes().any(|b| b.is_ascii_hexdigit())
        && mantissa.bytes().all(|b| b.is_ascii_hexdigit() || b == b'.')
        && mantissa.matches('.').count() <= 1
        && !exp.is_empty()
        && exp.bytes().all(|b| b.is_ascii_digit())
}

/// `t` without the underscores that Python allows between two digits of a number, or `None`
/// if one stands anywhere else.
fn python_digits(t: &str) -> Option<std::borrow::Cow<'_, str>> {
    if !t.contains('_') {
        return Some(t.into());
    }
    let b = t.as_bytes();
    let between_digits = |i: usize| {
        i > 0 && i + 1 < b.len() && b[i - 1].is_ascii_digit() && b[i + 1].is_ascii_digit()
    };
    (0..b.len())
        .all(|i| b[i] != b'_' || between_digits(i))
        .then(|| t.replace('_', "").into())
}

/// A value of a `dtype=None` table as an element of the table's dtype, as NumPy's `np.array`
/// stores the Python value: floats are truncated into integers, but NaN, infinity and complex
/// numbers are errors there.
fn store(v: Scalar, dtype: DType) -> Result<Scalar> {
    if (dtype.is_integer() || dtype.is_float()) && matches!(v, Scalar::C64(_) | Scalar::C128(_)) {
        let kind = if dtype.is_integer() { "int" } else { "float" };
        return Err(Error::Type(format!(
            "{kind}() argument must be a string, a bytes-like object or a real number, not \
             'complex'"
        )));
    }
    if dtype.is_integer() {
        match v.to_f64() {
            Some(x) if x.is_nan() => {
                return Err(Error::Value("cannot convert float NaN to integer".into()));
            }
            Some(x) if x.is_infinite() => return Err(Error::Overflow),
            _ => {}
        }
    }
    v.cast_unsafe(dtype)
}

/// [`genfromtxt_with`] for `dtype: None`, on all rows: NumPy reads the type off the rows that
/// `skip_footer` drops too. A column's kind is the first that reads each of its fields or finds
/// it missing; a converter's is that of what it gives for the first row, or of the filling value.
/// Only columns that NumPy marks as checked set the dtype: a bool column with a missing field
/// does not, nor does a converter's that failed on one.
fn infer_table(
    mut rows: Vec<(usize, Vec<&str>)>,
    width: usize,
    o: &GenFromTxt,
    usecols: Option<&[isize]>,
    names: Option<Vec<String>>,
    converters: &mut [(Option<isize>, Converter<'_>)],
) -> Result<Array> {
    const STRUCTURED: Error = Error::NotImplemented(
        "genfromtxt(dtype=None) with a converter that fails on the first row: NumPy returns a \
         structured array of text there, which numers does not make",
    );
    if rows.is_empty() {
        return Array::zeros(StructLayout::packed(Vec::new(), false)?, &[0], Order::C);
    }
    let missing = |t: &str| t.is_empty() || o.missing_values.iter().any(|m| m.trim() == t);
    let of = converter_of(converters, width, usecols)?;
    let mut columns = Vec::with_capacity(width);
    for (j, converter) in of.iter().enumerate() {
        let mut values = Vec::with_capacity(rows.len());
        let mut checked = true;
        match converter {
            Some(c) => {
                let f = &mut converters[*c].1;
                let first = match f(rows[0].1[j]) {
                    Err(Error::InvalidValue | Error::Value(_)) => return Err(STRUCTURED),
                    v => v?,
                };
                let kind = o.filling_values.unwrap_or(first).dtype();
                let fill = o.filling_values.unwrap_or(Scalar::Bool(false));
                for (k, (_, fields)) in rows.iter().enumerate() {
                    let t = fields[j];
                    values.push(match f(t) {
                        Err(Error::InvalidValue | Error::Value(_)) if missing(t.trim()) => {
                            checked = false;
                            fill
                        }
                        Err(Error::InvalidValue | Error::Value(_)) => {
                            return Err(Error::Value(format!(
                                "Converter #{j} is locked and cannot be upgraded: (occurred line \
                                 #{} for value '{t}')",
                                k + 1 + o.skip_header
                            )));
                        }
                        v => v?,
                    });
                }
                columns.push((Some(kind), checked, values));
            }
            None => {
                let column = || rows.iter().map(|r| r.1[j]);
                let guess = [Guess::Bool, Guess::Int, Guess::Float, Guess::Complex]
                    .into_iter()
                    .find(|g| column().all(|t| g.read(t).is_some() || missing(t.trim())))
                    .unwrap_or(Guess::Other);
                if guess == Guess::Other
                    && column().all(|t| hex_float(t.trim()) || missing(t.trim()))
                {
                    return Err(Error::NotImplemented(
                        "genfromtxt(dtype=None) of a column of hexadecimal floats, which NumPy reads \
                         as longdouble",
                    ));
                }
                let fill = match (o.filling_values, guess) {
                    (Some(v), _) => v,
                    (None, g) => g.missing(),
                };
                for t in column() {
                    values.push(guess.read(t).unwrap_or_else(|| {
                        checked &= guess != Guess::Bool;
                        fill
                    }));
                }
                columns.push((guess.dtype(), checked, values));
            }
        }
    }
    let mut kinds: Vec<_> = columns.iter().filter(|c| c.1).map(|c| c.0).collect();
    kinds.dedup();
    rows.truncate(rows.len().saturating_sub(o.skip_footer));
    let dtype = match kinds[..] {
        [Some(d)] if names.is_none() => d,
        _ => {
            // Records, a field for each column; text in the narrowest `U` or `S` that holds it.
            let bytes = o.text_as_bytes
                && columns
                    .iter()
                    .enumerate()
                    .all(|(j, c)| c.0.is_some() || rows.iter().all(|r| r.1[j].is_ascii()));
            let mut fields = Vec::with_capacity(width);
            for (j, c) in columns.iter().enumerate() {
                let d = match c.0 {
                    Some(d) => d,
                    None => {
                        let n = rows
                            .iter()
                            .map(|r| r.1[j].chars().count())
                            .max()
                            .unwrap_or(0);
                        let n = u32::try_from(n.max(1)).map_err(|_| Error::Overflow)?;
                        match bytes {
                            true => DType::Bytes(n),
                            false => DType::Str(n),
                        }
                    }
                };
                let name = names
                    .as_ref()
                    .and_then(|n| n.get(j))
                    .cloned()
                    .unwrap_or_default();
                fields.push(Field::new(&name, d));
            }
            let dtype = StructLayout::packed(fields, false)?;
            let mut out = Vec::with_capacity(rows.len());
            for (i, (_, texts)) in rows.iter().enumerate() {
                let row = columns.iter().zip(texts).map(|(c, t)| match c.0 {
                    Some(_) => Element::Scalar(c.2[i]),
                    None => {
                        let t = if missing(t.trim()) { "" } else { *t };
                        match bytes {
                            true => Element::Bytes(t.as_bytes().to_vec()),
                            false => Element::Str(t.to_string()),
                        }
                    }
                });
                out.push(row.collect());
            }
            let a = crate::structured::from_leaves(dtype, &out)?;
            return ensure_ndmin(a, o.ndmin);
        }
    };
    let mut values = Vec::with_capacity(rows.len() * width);
    for i in 0..rows.len() {
        for c in &columns {
            values.push(store(c.2[i], dtype)?);
        }
    }
    let a = from_scalars(&values, dtype, &table_shape(rows.len(), width, usecols))?;
    ensure_ndmin(a, o.ndmin)
}

/// `numpy.fromstring` in text mode: the elements of `text` between `sep`s, `count` of them
/// (all if `None`). Whitespace around `sep` is optional; a `sep` of only whitespace splits on
/// any run of it. An unreadable element is an error, not the end of the data as in NumPy, and
/// the binary mode (`sep == ""`) is [`crate::io_binary::frombuffer`].
pub fn fromstring(text: &str, dtype: DType, count: Option<usize>, sep: &str) -> Result<Array> {
    if sep.is_empty() {
        return Err(Error::InvalidValue);
    }
    if let DType::Swapped(&native) = dtype {
        return fromstring(text, native, count, sep)?.in_order_of(dtype);
    }
    if dtype != DType::F128 {
        dtype.numeric("reading text")?;
    }
    let sep = sep.trim();
    let mut tokens: Vec<&str> = if sep.is_empty() {
        text.split_whitespace().collect()
    } else {
        text.split(sep).map(str::trim).collect()
    };
    if tokens.last() == Some(&"") {
        tokens.pop();
    }
    if let Some(n) = count {
        if tokens.len() < n {
            return Err(Error::LengthMismatch {
                data: tokens.len(),
                shape: n,
            });
        }
        tokens.truncate(n);
    }
    if dtype == DType::F128 {
        let words = tokens.iter().map(|t| Element::Str(t.to_string())).collect();
        return text_table(words, dtype, &[tokens.len()]);
    }
    let values = tokens
        .iter()
        .enumerate()
        .map(|(i, t)| {
            parse_token(t, dtype).ok_or_else(|| {
                Error::Io(format!(
                    "element {i}: could not convert {t:?} to {}",
                    dtype.name()
                ))
            })
        })
        .collect::<Result<Vec<_>>>()?;
    from_scalars(&values, dtype, &[values.len()])
}

// Formatting

/// `str()` of a NumPy scalar: `True`, `3`, `1.0`, `1e-05`, `(1+2j)`.
pub fn scalar_str(x: Scalar) -> String {
    match x {
        Scalar::Bool(b) => if b { "True" } else { "False" }.into(),
        Scalar::F32(v) => float_str(v, Trim::Zero, false),
        Scalar::F64(v) => float_str(v, Trim::Zero, false),
        Scalar::C64(z) => complex_str(z),
        Scalar::C128(z) => complex_str(z),
        _ => x.to_string(),
    }
}

/// One `%` conversion: `%[flags][width][.precision]type`.
#[derive(Clone, Copy, Debug)]
struct Spec {
    left: bool,
    plus: bool,
    space: bool,
    zero: bool,
    alt: bool,
    width: usize,
    precision: Option<usize>,
    conv: char,
}

#[derive(Clone, Debug)]
enum Piece {
    Text(String),
    Spec(Spec),
}

fn bad_format(fmt: &str) -> Error {
    Error::Io(format!("unsupported format {fmt:?}"))
}

fn parse_format(fmt: &str) -> Result<Vec<Piece>> {
    let mut pieces = Vec::new();
    let mut text = String::new();
    let mut chars = fmt.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '%' {
            text.push(c);
            continue;
        }
        if chars.peek() == Some(&'%') {
            chars.next();
            text.push('%');
            continue;
        }
        let mut s = Spec {
            left: false,
            plus: false,
            space: false,
            zero: false,
            alt: false,
            width: 0,
            precision: None,
            conv: ' ',
        };
        while let Some(&f) = chars.peek() {
            match f {
                '-' => s.left = true,
                '+' => s.plus = true,
                ' ' => s.space = true,
                '0' => s.zero = true,
                '#' => s.alt = true,
                _ => break,
            }
            chars.next();
        }
        let number = |chars: &mut std::iter::Peekable<std::str::Chars>| {
            let mut n = 0usize;
            while let Some(d) = chars.peek().and_then(|c| c.to_digit(10)) {
                n = n.saturating_mul(10).saturating_add(d as usize);
                chars.next();
            }
            n
        };
        s.width = number(&mut chars);
        if chars.peek() == Some(&'.') {
            chars.next();
            s.precision = Some(number(&mut chars));
        }
        while matches!(chars.peek(), Some('h' | 'l' | 'L')) {
            chars.next();
        }
        crate::memory::fits::<[u8; 2]>(s.width.max(s.precision.unwrap_or(0)))?;
        s.conv = chars.next().ok_or_else(|| bad_format(fmt))?;
        if !"diufFeEgGxXos".contains(s.conv) {
            return Err(bad_format(fmt));
        }
        pieces.push(Piece::Text(std::mem::take(&mut text)));
        pieces.push(Piece::Spec(s));
    }
    pieces.push(Piece::Text(text));
    Ok(pieces)
}

/// The sign and decimal digits of the integer part of `x`, as Python's `int()`.
fn int_digits(x: Scalar, radix: u32) -> Result<(bool, String)> {
    let v: i128 = match x {
        Scalar::Bool(b) => i128::from(b),
        Scalar::U64(v) => i128::from(v),
        Scalar::F32(_) | Scalar::F64(_) if radix != 10 => return Err(Error::InvalidValue),
        Scalar::F32(_) | Scalar::F64(_) => {
            let f = x.to_f64().expect("real").trunc();
            if !f.is_finite() {
                return Err(Error::InvalidValue);
            }
            return Ok((f < 0.0, format!("{:.0}", f.abs())));
        }
        Scalar::C64(_) | Scalar::C128(_) => return Err(Error::InvalidValue),
        other => i128::from(other.to_i64().expect("integer")),
    };
    let m = v.unsigned_abs();
    let digits = match radix {
        16 => format!("{m:x}"),
        8 => format!("{m:o}"),
        _ => m.to_string(),
    };
    Ok((v < 0, digits))
}

/// `v` (finite, not negative) in `%e` form: `1.500000e+02`.
fn exp_form(v: f64, precision: usize, alt: bool) -> String {
    let s = exact_sci(v, precision);
    let (mant, exp) = s.split_once('e').expect("exponent");
    let exp: i32 = exp.parse().expect("integer exponent");
    let point = if alt && precision == 0 { "." } else { "" };
    format!(
        "{mant}{point}e{}{:02}",
        if exp < 0 { '-' } else { '+' },
        exp.unsigned_abs()
    )
}

/// `v` (finite, not negative) in the form of a `f`, `e` or `g` conversion.
fn float_body(v: f64, conv: char, precision: Option<usize>, alt: bool) -> String {
    let p = precision.unwrap_or(6);
    match conv.to_ascii_lowercase() {
        'f' => {
            let mut s = exact_fixed(v, p);
            if alt && p == 0 {
                s.push('.');
            }
            s
        }
        'e' => exp_form(v, p, alt),
        _ => {
            let p = p.max(1);
            let rounded = exact_sci(v, p - 1);
            let exp: i32 = rounded
                .split_once('e')
                .expect("exponent")
                .1
                .parse()
                .expect("int");
            let mut s = if (-4..p as i64).contains(&i64::from(exp)) {
                exact_fixed(v, (p as i64 - 1 - i64::from(exp)) as usize)
            } else {
                exp_form(v, p - 1, alt)
            };
            if !alt {
                let (mant, rest) = match s.find('e') {
                    Some(i) => s.split_at(i),
                    None => (s.as_str(), ""),
                };
                let mant = if mant.contains('.') {
                    mant.trim_end_matches('0').trim_end_matches('.')
                } else {
                    mant
                };
                s = format!("{mant}{rest}");
            } else if !s.contains('.') {
                let at = s.find('e').unwrap_or(s.len());
                s.insert(at, '.');
            }
            s
        }
    }
}

/// `x` as `s` writes it; `text`, for a string or bytes value, takes its place, only for `%s`.
fn render(s: &Spec, x: Scalar, text: Option<&str>) -> Result<String> {
    if text.is_some() && s.conv != 's' {
        return Err(Error::Type(format!(
            "%{} format: a real number is required, not str",
            s.conv
        )));
    }
    let (negative, prefix, body, numeric) = match s.conv {
        's' => {
            let mut t = text.map_or_else(|| scalar_str(x), str::to_string);
            if let Some(p) = s.precision {
                t = t.chars().take(p).collect();
            }
            (false, "", t, false)
        }
        'd' | 'i' | 'u' => {
            let (neg, digits) = int_digits(x, 10)?;
            (neg, "", digits, true)
        }
        'x' | 'X' | 'o' => {
            let radix = if s.conv == 'o' { 8 } else { 16 };
            let (neg, mut digits) = int_digits(x, radix)?;
            if s.conv == 'X' {
                digits.make_ascii_uppercase();
            }
            let prefix = match (s.alt, s.conv) {
                (false, _) => "",
                (true, 'x') => "0x",
                (true, 'X') => "0X",
                _ => "0o",
            };
            (neg, prefix, digits, true)
        }
        _ => {
            let v = match x {
                Scalar::C64(_) | Scalar::C128(_) => return Err(Error::InvalidValue),
                other => other.to_f64().expect("real"),
            };
            let upper = s.conv.is_ascii_uppercase();
            let neg = v.is_sign_negative() && !v.is_nan();
            let body = if v.is_finite() {
                float_body(v.abs(), s.conv, s.precision, s.alt)
            } else {
                let word = if v.is_nan() { "nan" } else { "inf" };
                if upper {
                    word.to_uppercase()
                } else {
                    word.into()
                }
            };
            let finite = v.is_finite();
            (
                neg,
                "",
                if upper && finite {
                    body.to_uppercase()
                } else {
                    body
                },
                true,
            )
        }
    };
    let sign = if !matches!(s.conv, 's') {
        if negative {
            "-"
        } else if s.plus {
            "+"
        } else if s.space {
            " "
        } else {
            ""
        }
    } else {
        ""
    };
    let len = sign.chars().count() + prefix.len() + body.chars().count();
    let pad = s.width.saturating_sub(len);
    Ok(if s.left {
        format!("{sign}{prefix}{body}{}", " ".repeat(pad))
    } else if s.zero && numeric {
        format!("{sign}{prefix}{}{body}", "0".repeat(pad))
    } else {
        format!("{}{sign}{prefix}{body}", " ".repeat(pad))
    })
}

fn apply(pieces: &[Piece], values: &[Scalar]) -> Result<String> {
    apply_texts(pieces, values, &[])
}

/// [`apply`] where `texts[i]`, if there is one, is the text of value `i`, a string.
fn apply_texts(pieces: &[Piece], values: &[Scalar], texts: &[Option<String>]) -> Result<String> {
    let mut out = String::new();
    let mut values = values.iter().enumerate();
    for p in pieces {
        match p {
            Piece::Text(t) => out.push_str(t),
            Piece::Spec(s) => {
                let (i, &x) = values.next().ok_or(Error::InvalidValue)?;
                let text = texts.get(i).and_then(Option::as_deref);
                out += &render(s, x, text)?;
            }
        }
    }
    match values.next() {
        Some(_) => Err(Error::InvalidValue),
        None => Ok(out),
    }
}

/// Python's `fmt % tuple(values)` for the conversions `d i u f F e E g G x X o s` with flags
/// `-+ 0#`, a width and a precision; `%%` is a percent sign.
pub fn format_printf(fmt: &str, values: &[Scalar]) -> Result<String> {
    apply(&parse_format(fmt)?, values)
}

/// The format of the rows of [`savetxt`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fmt {
    /// One conversion for every column, or one per column in a single string.
    Str(String),
    /// One format per column, joined by the delimiter.
    Columns(Vec<String>),
}

/// Options of [`savetxt`], with NumPy's defaults.
#[derive(Clone, Debug)]
pub struct SaveTxt {
    pub fmt: Fmt,
    pub delimiter: String,
    pub newline: String,
    /// Written first, each of its lines after `comments`.
    pub header: String,
    /// Written last, each of its lines after `comments`.
    pub footer: String,
    pub comments: String,
}

impl Default for SaveTxt {
    fn default() -> Self {
        SaveTxt {
            fmt: Fmt::Str("%.18e".into()),
            delimiter: " ".into(),
            newline: "\n".into(),
            header: String::new(),
            footer: String::new(),
            comments: "# ".into(),
        }
    }
}

/// `numpy.savetxt`: a 1-d array as one column, a 2-d array as rows. Complex elements are written as
/// ` (re+imj)` with the format applied to each part.
pub fn savetxt(mut w: impl Write, a: &Array, o: &SaveTxt) -> Result<()> {
    if a.dtype() == DType::F128 {
        // As in NumPy, `%` formats Python's float.
        return savetxt(w, &a.astype(DType::F64)?, o);
    }
    // All the text is made before it is written.
    crate::memory::fits::<[u8; 32]>(a.len())?;
    // Records are rows of their fields, each a number.
    let fields = match a.dtype().fields() {
        Some(layout) => {
            let a = a.reshape(&[a.len()]).unwrap_or_else(|| a.flatten(Order::C));
            let mut fields = Vec::with_capacity(layout.fields().len());
            for f in layout.fields() {
                let text = matches!(f.dtype, DType::Str(_) | DType::Bytes(_));
                if !f.shape.is_empty() || !(f.dtype.is_numeric() || text) {
                    return Err(Error::NotYet {
                        op: "savetxt of records with fields other than single numbers",
                        dtype: f.dtype,
                    });
                }
                fields.push(crate::structured::field(&a, &f.name)?);
            }
            Some(fields)
        }
        None => {
            if !a.dtype().is_text() && !a.dtype().is_time() {
                a.dtype().numeric("savetxt")?;
            }
            None
        }
    };
    let (rows, cols) = match (&fields, a.shape()) {
        (Some(f), _) => (a.len(), f.len()),
        (None, &[n]) => (n, 1),
        (None, &[n, m]) => (n, m),
        _ => return Err(Error::InvalidValue),
    };
    let complex = matches!(a.dtype(), DType::C64 | DType::C128);
    let format = match &o.fmt {
        Fmt::Columns(f) if f.len() != cols => return Err(Error::ShapeMismatch),
        Fmt::Columns(f) => f.join(&o.delimiter),
        Fmt::Str(f) => match f.matches('%').count() {
            1 => {
                let one = if complex {
                    format!(" ({f}+{f}j)")
                } else {
                    f.clone()
                };
                vec![one; cols].join(&o.delimiter)
            }
            n if n == cols * if complex { 2 } else { 1 } => f.clone(),
            _ => return Err(bad_format(f)),
        },
    };
    let pieces = parse_format(&format)?;
    let commented = |s: &str| {
        format!(
            "{}{}{}",
            o.comments,
            s.replace('\n', &format!("\n{}", o.comments)),
            o.newline
        )
    };
    let mut out = String::new();
    if !o.header.is_empty() {
        out += &commented(&o.header);
    }
    // Strings are written as Python's `str()` of NumPy's scalars writes them.
    let text_of = |f: &Array| match f.dtype() {
        DType::Str(_) => f.to_strings().map(Some),
        d if d.is_time() && fields.is_none() => crate::element::cast(f, DType::Str(0))?
            .to_strings()
            .map(Some),
        DType::Bytes(_) => Ok(Some(
            f.try_element_bytes()?
                .iter()
                .map(|b| crate::strings::quote_bytes(crate::strings::trimmed(b)))
                .collect::<Vec<_>>(),
        )),
        _ => Ok(None),
    };
    let strings = fields
        .iter()
        .flatten()
        .map(text_of)
        .collect::<Result<Vec<_>>>()?;
    // Of an array of strings, row by row.
    let flat = match &fields {
        None => text_of(a)?,
        Some(_) => None,
    };
    let mut row = Vec::with_capacity(cols * 2);
    let mut texts = Vec::with_capacity(cols);
    for i in 0..rows {
        row.clear();
        texts.clear();
        for j in 0..cols {
            let x = if let Some(f) = &fields {
                if let Some(t) = &strings[j] {
                    texts.resize(row.len(), None);
                    texts.push(Some(t[i].clone()));
                    row.push(Scalar::Bool(false));
                    continue;
                }
                f[j].get_scalar(&[i])?
            } else if let Some(t) = &flat {
                texts.resize(row.len(), None);
                texts.push(Some(t[i * cols + j].clone()));
                row.push(Scalar::Bool(false));
                continue;
            } else if a.ndim() == 1 {
                a.get_scalar(&[i])?
            } else {
                a.get_scalar(&[i, j])?
            };
            match x {
                Scalar::C64(z) => row.extend([Scalar::F32(z.re), Scalar::F32(z.im)]),
                Scalar::C128(z) => row.extend([Scalar::F64(z.re), Scalar::F64(z.im)]),
                _ => row.push(x),
            }
        }
        let line = apply_texts(&pieces, &row, &texts)?;
        out += &if complex {
            line.replace("+-", "-")
        } else {
            line
        };
        out += &o.newline;
    }
    if !o.footer.is_empty() {
        out += &commented(&o.footer);
    }
    w.write_all(out.as_bytes()).map_err(io_err)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(fmt: &str, x: f64) -> String {
        format_printf(fmt, &[Scalar::F64(x)]).unwrap()
    }

    #[test]
    fn duplicate_names_get_numbers() {
        let names = ["a", "a", "a_1", "b", "a"].map(String::from).to_vec();
        assert_eq!(clean_names(names), ["a", "a_1", "a_1_1", "b", "a_2"]);
    }

    #[test]
    fn savetxt_writes_string_fields() {
        let a = Array::zeros(DType::parse("i4,U3,S2").unwrap(), &[1], Order::C).unwrap();
        let o = SaveTxt {
            fmt: Fmt::Str("%s".into()),
            ..SaveTxt::default()
        };
        let mut out = Vec::new();
        savetxt(&mut out, &a, &o).unwrap();
        assert_eq!(String::from_utf8(out).unwrap(), "0  b''\n");
        let o = SaveTxt {
            fmt: Fmt::Str("%d".into()),
            ..SaveTxt::default()
        };
        assert!(savetxt(Vec::new(), &a, &o).is_err());
    }

    #[test]
    fn printf_matches_python() {
        assert_eq!(f("%.18e", 0.1), "1.000000000000000056e-01");
        assert_eq!(f("%d", -3.7), "-3");
        assert_eq!(f("%05.1f", -2.25), "-02.2");
        assert_eq!(f("%-8.2e|", 12345.0), "1.23e+04|");
        assert_eq!(f("%g", 1e-5), "1e-05");
        assert_eq!(f("%g", 123456789.0), "1.23457e+08");
        assert_eq!(f("%#g", 1.0), "1.00000");
        assert_eq!(f("%+.3G", f64::INFINITY), "+INF");
        assert_eq!(f("%06f", f64::NAN), "000nan");
        assert_eq!(f("%s%%", 1.0), "1.0%");
        assert_eq!(
            format_printf("%#x %o", &[Scalar::I32(255), Scalar::I8(-8)]).unwrap(),
            "0xff -10"
        );
        assert!(format_printf("%d %d", &[Scalar::I32(1)]).is_err());
    }

    #[test]
    fn tokens() {
        assert_eq!(parse_token(" 3.0 ", DType::I16), Some(Scalar::I16(3)));
        assert_eq!(parse_token("300", DType::I8), None);
        assert_eq!(parse_token("-1", DType::U8), None);
        assert_eq!(
            parse_token("1-2.5e3j", DType::C128),
            Some(Scalar::C128(Complex::new(1.0, -2500.0)))
        );
        assert_eq!(
            parse_token("(-j)", DType::C128),
            Some(Scalar::C128(Complex::new(0.0, -1.0)))
        );
        assert_eq!(
            parse_token("-inf", DType::F64),
            Some(Scalar::F64(f64::NEG_INFINITY))
        );
    }

    #[test]
    fn loadtxt_shapes() {
        let load = |s: &str, o: LoadTxt| loadtxt(s.as_bytes(), &o).unwrap();
        assert_eq!(load("", LoadTxt::default()).shape(), &[0]);
        assert_eq!(load("1 2 3", LoadTxt::default()).shape(), &[3]);
        assert_eq!(load("5", LoadTxt::default()).shape(), &[] as &[usize]);
        assert_eq!(
            load(
                "1\n2",
                LoadTxt {
                    ndmin: 2,
                    ..Default::default()
                }
            )
            .shape(),
            &[2, 1]
        );
        let a = load(
            "# h\n1, 2 ,3 # c\n\n4,5,6\n7,8,9",
            LoadTxt {
                delimiter: Some(",".into()),
                usecols: Some(vec![0, -1]),
                max_rows: Some(2),
                unpack: true,
                dtype: DType::I32,
                ..Default::default()
            },
        );
        assert_eq!(a.shape(), &[2, 2]);
        assert_eq!(a.copy(Order::C).to_vec::<i32>().unwrap(), vec![1, 4, 3, 6]);
        assert!(loadtxt("1 2\n3".as_bytes(), &LoadTxt::default()).is_err());
    }

    #[test]
    fn genfromtxt_fills() {
        let o = GenFromTxt {
            delimiter: Some(",".into()),
            missing_values: vec!["NA".into()],
            ..Default::default()
        };
        let a = genfromtxt("1,abc,,NA\n4,5,6,7".as_bytes(), &o).unwrap();
        let v = a.to_vec::<f64>().unwrap();
        assert_eq!(a.shape(), &[2, 4]);
        assert!(v[1].is_nan() && v[2].is_nan() && v[3].is_nan() && v[7] == 7.0);
        let i = genfromtxt(
            "1,,3".as_bytes(),
            &GenFromTxt {
                dtype: Some(DType::I64),
                ..o
            },
        )
        .unwrap();
        assert_eq!(i.to_vec::<i64>().unwrap(), vec![1, -1, 3]);
    }

    #[test]
    fn records_from_text() {
        let d = DType::parse("i4,(2,)f8,U2").unwrap();
        let o = LoadTxt {
            dtype: d,
            ..Default::default()
        };
        let a = loadtxt("1 2 3 ab\n4 5 6 c".as_bytes(), &o).unwrap();
        assert_eq!(a.shape(), &[2]);
        assert_eq!(
            a.element(&[1]).unwrap().text().unwrap(),
            "(4, [5.0, 6.0], 'c')"
        );
        // A field that does not read is an error for loadtxt, a filling value for genfromtxt.
        assert!(loadtxt("1 x 3 ab".as_bytes(), &o).is_err());
        let o = GenFromTxt {
            dtype: Some(d),
            delimiter: Some(",".into()),
            ..Default::default()
        };
        let a = genfromtxt("1,x,3,".as_bytes(), &o).unwrap();
        assert_eq!(
            a.element(&[]).unwrap().text().unwrap(),
            "(1, [nan, 3.0], '')"
        );
        // Names from the first line, comment or not, cleaned as NumPy cleans them.
        let o = GenFromTxt {
            dtype: None,
            names_from_header: true,
            ..Default::default()
        };
        let a = genfromtxt("# a b.c print\n1 2.5 x".as_bytes(), &o).unwrap();
        assert_eq!(
            a.dtype().to_string(),
            "[('a', '<i8'), ('bc', '<f8'), ('print_', '<U1')]"
        );
        let o = GenFromTxt {
            names: Some(vec!["p".into(), "q".into()]),
            ..Default::default()
        };
        let a = genfromtxt("1 2\n3 4".as_bytes(), &o).unwrap();
        assert_eq!(a.dtype().to_string(), "[('p', '<f8'), ('q', '<f8')]");
        let mut out = Vec::new();
        savetxt(
            &mut out,
            &a,
            &SaveTxt {
                fmt: Fmt::Str("%g".into()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(String::from_utf8(out).unwrap(), "1 2\n3 4\n");
    }

    #[test]
    fn genfromtxt_infers_dtype() {
        let infer = |text: &str, delimiter: Option<&str>| {
            let o = GenFromTxt {
                dtype: None,
                delimiter: delimiter.map(Into::into),
                ..Default::default()
            };
            genfromtxt(text.as_bytes(), &o)
        };
        let a = infer("1 2\n3 4", None).unwrap();
        assert_eq!((a.dtype(), a.shape()), (DType::I64, &[2, 2][..]));
        assert_eq!(a.to_vec::<i64>().unwrap(), vec![1, 2, 3, 4]);
        let a = infer("TRUE False\ntRuE false", None).unwrap();
        let v: Vec<_> = (0..4).map(|i| a.item_flat(i).unwrap()).collect();
        assert_eq!(v, [true, false, true, false].map(Scalar::Bool));
        // Columns of different types make records.
        let records = |a: Result<Array>| a.unwrap().dtype().fields().is_some();
        assert!(records(infer("1_000 +2\n-3 nan", None)));
        assert!(records(infer("1_000 2.5\n-3 nan", None)));
        let a = infer("1.5 inf\n-Infinity 2", None).unwrap();
        assert_eq!(a.dtype(), DType::F64);
        let a = infer("1j 2j\n(1-2j) 3", None).unwrap();
        assert_eq!(a.dtype(), DType::C128);
        // Missing fields: -1 in integer columns, and a bool column with one is not counted.
        let a = infer("1,,3\n4,5,6", Some(",")).unwrap();
        assert_eq!(a.to_vec::<i64>().unwrap(), vec![1, -1, 3, 4, 5, 6]);
        let a = infer("1.5,\n2.5,", Some(",")).unwrap();
        assert_eq!(a.to_vec::<f64>().unwrap(), vec![1.5, 0.0, 2.5, 0.0]);
        for text in [
            "",
            ",\n,",
            "true,\n,false",
            "a 1",
            "1__0 2",
            "99999999999999999999 1",
        ] {
            assert!(
                records(infer(text, text.contains(',').then_some(","))),
                "{text:?}"
            );
        }
        let a = infer("a 1\nbcd 2", None).unwrap();
        assert_eq!(a.dtype().to_string(), "[('f0', '<U3'), ('f1', '<i8')]");
        // NumPy reads hexadecimal floats as longdouble.
        assert!(matches!(
            infer("0x10 1", None),
            Err(Error::NotImplemented(_))
        ));
        let a = infer("5", None).unwrap();
        assert_eq!((a.dtype(), a.shape()), (DType::I64, &[][..]));
        // skip_footer drops rows, but NumPy reads the type off them too.
        let o = GenFromTxt {
            dtype: None,
            skip_footer: 1,
            ..Default::default()
        };
        let a = genfromtxt("1 2\n3.5 4".as_bytes(), &o).unwrap();
        assert_eq!(a.dtype().to_string(), "[('f0', '<f8'), ('f1', '<i8')]");
        let a = genfromtxt(
            "1 2\n3 4.5".as_bytes(),
            &GenFromTxt {
                skip_footer: 0,
                ..o.clone()
            },
        );
        assert!(records(a));
        let a = genfromtxt("1 2\n3 4".as_bytes(), &o).unwrap();
        assert_eq!(a.to_vec::<i64>().unwrap(), vec![1, 2]);
        let fill = GenFromTxt {
            dtype: None,
            delimiter: Some(",".into()),
            filling_values: Some(Scalar::F64(f64::NAN)),
            ..Default::default()
        };
        assert!(matches!(
            genfromtxt("1,\n2,3".as_bytes(), &fill),
            Err(Error::Value(_))
        ));
    }

    #[test]
    fn savetxt_complex_and_header() {
        let a =
            Array::from_vec(vec![Complex::new(1.0, -2.0), Complex::new(0.5, 0.0)], &[2]).unwrap();
        let mut out = Vec::new();
        let o = SaveTxt {
            fmt: Fmt::Str("%.1f".into()),
            header: "a\nb".into(),
            ..Default::default()
        };
        savetxt(&mut out, &a, &o).unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "# a\n# b\n (1.0-2.0j)\n (0.5+0.0j)\n"
        );
    }

    #[test]
    fn fromstring_text() {
        let a = fromstring("1, 2,3,", DType::I64, None, ",").unwrap();
        assert_eq!(a.to_vec::<i64>().unwrap(), vec![1, 2, 3]);
        assert!(fromstring("1 2", DType::I64, Some(3), " ").is_err());
        assert!(fromstring("1 x", DType::F64, None, " ").is_err());
    }
}
