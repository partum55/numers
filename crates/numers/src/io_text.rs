//! Arrays as text: `numpy.loadtxt`, `savetxt`, `genfromtxt` and `fromstring`, plus the
//! printf-style formatting that `savetxt` and `tofile` share.
#![forbid(unsafe_code)]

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

pub use crate::io_genfromtxt::{
    Column, GenFromTxt, GenTable, NameCase, Widths, genfromtxt, genfromtxt_table, genfromtxt_with,
};

// Parsing

/// A float, written as NumPy's text readers accept it: `1`, `-2.5e3`, `.5`, `inf`, `NaN`, and C's
/// `nan(chars)`.
pub(crate) fn real(t: &str) -> Option<f64> {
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
pub(crate) fn from_scalars(values: &[Scalar], dtype: DType, shape: &[usize]) -> Result<Array> {
    let a = Array::zeros(dtype, &[values.len()], Order::C)?;
    for (i, &v) in values.iter().enumerate() {
        a.write_scalar(&[i], v)?;
    }
    a.reshape(shape).ok_or(Error::ShapeMismatch)
}

/// NumPy's `_ensure_ndmin_ndarray`: squeeze, then grow to at least `ndmin` axes, a 1-d array
/// becoming a column.
pub(crate) fn ensure_ndmin(a: Array, ndmin: usize) -> Result<Array> {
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

pub(crate) fn read_text(mut r: impl Read, encoding: Encoding) -> Result<String> {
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
pub(crate) fn table_shape(n: usize, width: usize, usecols: Option<&[isize]>) -> Vec<usize> {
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

/// How many rows [`loadtxt`] finds in a text, so that a caller can stop reading a file after the
/// last row it wants.
pub fn count_rows(r: impl Read, o: &LoadTxt) -> Result<usize> {
    let text = read_text(r, o.encoding)?;
    match o.quotechar {
        Some(quote) => quoted_rows(&text, o, quote).map(|rows| rows.len()),
        None => rows(&text, o.skiprows, &o.comments, o.delimiter.as_deref(), None)
            .map(|rows| rows.len()),
    }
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
pub(crate) fn text_table(mut items: Vec<Element>, dtype: DType, shape: &[usize]) -> Result<Array> {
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
    if let (Some(_), Some(cols)) = (o.dtype.fields(), usecols) {
        let fields = crate::structured::leaves(o.dtype).len();
        if cols.len() != fields {
            return Err(Error::Type(format!(
                "If a structured dtype is used, the number of columns in `usecols` must match the \
                 effective number of fields. But {} usecols were given and the number of fields is \
                 {fields}.",
                cols.len()
            )));
        }
    }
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
                Error::Value(format!(
                    "string or file could not be read to its end due to unmatched data: element \
                     {i}, {t:?}, is no {}",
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
