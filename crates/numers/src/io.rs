//! NumPy's `.npy` files, as `numpy.save` writes them and `numpy.load` reads them.
//!
//! The format is NEP 1 (`numpy/lib/format.py`): a magic string and version, a header that is a
//! Python dict literal with `descr`, `fortran_order` and `shape`, padded so the data starts on
//! a multiple of 64 bytes, then the elements in C or Fortran order.

use std::fmt;
use std::io::{self, Read, Write};
use std::sync::Arc;

use crate::array::Array;
use crate::dtype::DType;
use crate::layout::{MAX_NDIM, Order, contiguous_strides};
use crate::storage::Storage;
use crate::strings::quote;

const MAGIC: &[u8; 6] = b"\x93NUMPY";
/// Where the data starts: a multiple of this, from the start of the file.
const ARRAY_ALIGN: usize = 64;
/// Room left after the header for the first axis to grow, as NumPy leaves it.
const GROWTH_AXIS_MAX_DIGITS: usize = 21;

/// Why a `.npy` file could not be read.
#[derive(Debug)]
pub enum NpyError {
    Io(io::Error),
    /// The file does not start with `\x93NUMPY`.
    BadMagic,
    /// A format version other than 1.0, 2.0 and 3.0.
    UnsupportedVersion(u8, u8),
    /// The header is not the dict NumPy writes.
    BadHeader(String),
    /// Elements numers does not have: half floats, strings, dates, records, objects.
    UnsupportedDtype(String),
    /// The shape does not make an array: too many dimensions, too many bytes.
    Array(crate::Error),
}

impl fmt::Display for NpyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NpyError::Io(e) => write!(f, "{e}"),
            NpyError::BadMagic => write!(f, "not a .npy file"),
            NpyError::UnsupportedVersion(major, minor) => {
                write!(f, ".npy format version {major}.{minor} is not supported")
            }
            NpyError::BadHeader(h) => write!(f, "bad .npy header: {h}"),
            NpyError::UnsupportedDtype(d) => write!(f, "dtype {d} is not supported"),
            NpyError::Array(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for NpyError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            NpyError::Io(e) => Some(e),
            NpyError::Array(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for NpyError {
    fn from(e: io::Error) -> Self {
        NpyError::Io(e)
    }
}

/// Whether [`write_npy`] can write elements of `dtype`: an error for records with overlapping
/// fields, which NumPy pickles.
pub fn check_npy(dtype: DType) -> crate::Result<()> {
    if dtype.is_vstring() {
        // NumPy pickles them, as it does objects.
        return Err(crate::Error::value(
            "Object arrays cannot be saved when allow_pickle=False",
        ));
    }
    match descr(dtype) {
        Some(_) => Ok(()),
        None => Err(crate::Error::NotYet {
            op: ".npy files",
            dtype,
        }),
    }
}

/// What a file holds, as `numpy.load` tells by its first bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileKind {
    Npy,
    /// A zip archive of `.npy` files.
    Npz,
    /// For NumPy, a pickle.
    Other,
}

/// The kind of the file that starts with `start`; 6 bytes are enough.
///
/// ```
/// use numers::io::{FileKind, file_kind};
///
/// assert_eq!(file_kind(b"PK\x03\x04"), FileKind::Npz);
/// ```
pub fn file_kind(start: &[u8]) -> FileKind {
    if start.starts_with(MAGIC) {
        FileKind::Npy
    } else if start.starts_with(b"PK\x03\x04") || start.starts_with(b"PK\x05\x06") {
        FileKind::Npz
    } else {
        FileKind::Other
    }
}

/// The start of a `.npy` file, up to the data, for elements of `dtype` in Fortran order or not. With
/// `version` in that version of the format, else in the oldest that can hold it.
///
/// ```
/// use numers::DType;
/// use numers::io::{npy_header, parse_npy_header};
///
/// let h = npy_header(DType::F64, false, &[2, 3], None)?;
/// assert_eq!((h.len(), &h[..8]), (128, &b"\x93NUMPY\x01\x00"[..]));
/// let read = parse_npy_header(std::str::from_utf8(&h[10..]).unwrap()).unwrap();
/// assert_eq!((read.dtype, read.fortran, read.shape), (DType::F64, false, vec![2, 3]));
/// # Ok::<(), std::io::Error>(())
/// ```
pub fn npy_header(
    dtype: DType,
    fortran: bool,
    shape: &[usize],
    version: Option<(u8, u8)>,
) -> io::Result<Vec<u8>> {
    header(
        &descr(dtype).ok_or_else(overlapping)?,
        fortran,
        shape,
        version,
    )
}

fn no_memory(e: crate::Error) -> io::Error {
    io::Error::new(io::ErrorKind::OutOfMemory, e.to_string())
}

fn overlapping() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        "numers cannot write records with overlapping fields to .npy files",
    )
}

fn header(
    descr: &str,
    fortran: bool,
    shape: &[usize],
    version: Option<(u8, u8)>,
) -> io::Result<Vec<u8>> {
    let dims = crate::structured::tuple_text(shape);
    let fortran_word = if fortran { "True" } else { "False" };
    let mut text =
        format!("{{'descr': {descr}, 'fortran_order': {fortran_word}, 'shape': {dims}, }}");
    if let Some(&grow) = if fortran { shape.last() } else { shape.first() } {
        let digits = grow.to_string().len();
        text.extend(std::iter::repeat_n(
            ' ',
            GROWTH_AXIS_MAX_DIGITS.saturating_sub(digits),
        ));
    }
    let bad = |m: String| io::Error::new(io::ErrorKind::InvalidInput, m);
    // Formats 1.0 and 2.0 are Latin-1, 3.0 is UTF-8.
    let latin1: Option<Vec<u8>> = text.chars().map(|c| u8::try_from(c).ok()).collect();
    let wrap = |version: (u8, u8)| -> io::Result<Vec<u8>> {
        let body = match (&latin1, version) {
            (_, (3, 0)) => text.as_bytes(),
            (Some(b), _) => b,
            (None, _) => return Err(bad("header needs format version 3.0".into())),
        };
        // Format 1.0 has a 2-byte header length, the others a 4-byte one.
        let len_bytes = if version == (1, 0) { 2 } else { 4 };
        let hlen = body.len() + 1;
        let pad = ARRAY_ALIGN - (MAGIC.len() + 2 + len_bytes + hlen) % ARRAY_ALIGN;
        let mut out = MAGIC.to_vec();
        out.extend([version.0, version.1]);
        let too_big = || {
            bad(format!(
                "Header length {hlen} too big for version={version:?}"
            ))
        };
        let total = u32::try_from(hlen + pad).map_err(|_| too_big())?;
        if len_bytes == 2 {
            out.extend(u16::try_from(total).map_err(|_| too_big())?.to_le_bytes());
        } else {
            out.extend(total.to_le_bytes());
        }
        out.extend(body);
        out.extend(std::iter::repeat_n(b' ', pad));
        out.push(b'\n');
        Ok(out)
    };
    match version {
        Some(v @ ((1..=3), 0)) => wrap(v),
        Some(v) => Err(bad(format!(
            "we only support format version (1,0), (2,0), and (3,0), not {v:?}"
        ))),
        None if latin1.is_none() => wrap((3, 0)),
        None => wrap((1, 0)).or_else(|_| wrap((2, 0))),
    }
}

/// Writes `a` as `numpy.save` does, byte for byte: format 1.0 if it can hold the header, in the byte order of its dtype. A C- or
/// F-contiguous array is written as it lies; any other is copied to C order first.
pub fn write_npy(w: &mut impl Write, a: &Array) -> io::Result<()> {
    if a.dtype().holds_float128() {
        let refused = crate::Error::NotImplemented(FLOAT128_NPY);
        return Err(io::Error::new(io::ErrorKind::Unsupported, refused));
    }
    check_npy(a.dtype()).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
    let descr = descr(a.dtype()).ok_or_else(overlapping)?;
    // Test C first: 0-d, 1-d and empty arrays are both, and NumPy writes them as C.
    let fortran = !a.is_c_contiguous() && a.is_f_contiguous();
    let copy;
    let data = if a.is_c_contiguous() || fortran {
        a
    } else {
        copy = a.try_copy(Order::C).map_err(no_memory)?;
        &copy
    };

    w.write_all(&header(&descr, fortran, a.shape(), None)?)?;

    let nbytes = data.len() * data.dtype().size();
    if nbytes > 0 {
        // SAFETY: `data` is contiguous, so its `nbytes` bytes lie in its storage from `as_ptr`.
        // Writes through a shared storage are `unsafe` and promise not to race with this read.
        w.write_all(unsafe { std::slice::from_raw_parts(data.as_ptr(), nbytes) })?;
    }
    Ok(())
}

/// How many bytes of elements follow the header `r` of a `.npy` file, magic string included.
pub fn npy_data_len(r: &mut impl Read) -> Result<usize, NpyError> {
    let h = read_header(r)?;
    let mut sizes = h.shape.iter().copied();
    let n = sizes.try_fold(h.dtype.size(), usize::checked_mul);
    n.ok_or_else(|| NpyError::BadHeader("too large a shape".into()))
}

/// Reads a `.npy` file up to the elements.
pub(crate) fn read_header(r: &mut impl Read) -> Result<NpyHeader, NpyError> {
    let mut magic = [0; 8];
    r.read_exact(&mut magic)?;
    if &magic[..6] != MAGIC {
        return Err(NpyError::BadMagic);
    }
    let hlen = match (magic[6], magic[7]) {
        (1, 0) => {
            let mut n = [0; 2];
            r.read_exact(&mut n)?;
            u16::from_le_bytes(n) as u64
        }
        (2 | 3, 0) => {
            let mut n = [0; 4];
            r.read_exact(&mut n)?;
            u32::from_le_bytes(n) as u64
        }
        (major, minor) => return Err(NpyError::UnsupportedVersion(major, minor)),
    };
    let mut header = Vec::new();
    r.take(hlen).read_to_end(&mut header)?;
    if header.len() as u64 != hlen {
        return Err(io::Error::from(io::ErrorKind::UnexpectedEof).into());
    }
    // Older numers wrote UTF-8 in every version.
    let header = match String::from_utf8(header) {
        Ok(h) => h,
        Err(e) if magic[6] < 3 => e.as_bytes().iter().map(|&b| char::from(b)).collect(),
        Err(_) => return Err(NpyError::BadHeader("not UTF-8".into())),
    };
    parse_npy_header(&header)
}

/// Reads a `.npy` file of format 1.0, 2.0 or 3.0. The elements keep their byte order, in the
/// dtype; a Fortran-ordered file gives an F-ordered array. Reads exactly the file's bytes, no further.
pub fn read_npy(r: &mut impl Read) -> Result<Array, NpyError> {
    let NpyHeader {
        dtype,
        fortran,
        shape,
    } = read_header(r)?;

    if shape.len() > MAX_NDIM {
        return Err(NpyError::Array(crate::Error::TooManyDims(shape.len())));
    }
    let size = dtype.size();
    let nbytes: usize = crate::layout::checked_count(&shape)
        .and_then(|n| n.checked_mul(size))
        .filter(|&b| b <= isize::MAX as usize)
        .ok_or(NpyError::Array(crate::Error::InvalidValue))?;
    // Read in pieces into `u64`s, aligned for every dtype, so a header that claims more data than
    // the file has fails at its end instead of allocating all of it first.
    let mut words: Vec<u64> = Vec::new();
    let mut done: usize = 0;
    while done < nbytes {
        let n = (nbytes - done).min(1 << 20);
        words.resize((done + n).div_ceil(8), 0);
        // SAFETY: `words` holds at least `done + n` initialized bytes.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), done + n) };
        r.read_exact(&mut bytes[done..])?;
        done += n;
    }
    let order = if fortran { Order::F } else { Order::C };
    let strides = contiguous_strides(&shape, size, order).map_err(NpyError::Array)?;
    Array::new(
        Arc::new(Storage::from_vec(words)),
        0,
        dtype,
        &shape,
        &strides,
        true,
    )
    .map_err(NpyError::Array)
}

/// NumPy writes its 80-bit `longdouble` as `<f16`, which is not binary128: a file either way
/// would be read as other numbers.
const FLOAT128_NPY: &str = "float128 in .npy files";

/// NumPy's `dtype.descr` as a Python literal: `'<f8'`, or a list of fields and padding for
/// records, `[('x', '<i4'), ('', '|V4'), ('y', '<f8', (2,))]`. `None` for records with
/// overlapping fields.
fn descr(dtype: DType) -> Option<String> {
    let Some(layout) = dtype.fields() else {
        return Some(format!("'{}'", dtype.typestr()));
    };
    let mut parts = Vec::new();
    for p in layout.pieces()? {
        parts.push(match p {
            Err(gap) => format!("('', '|V{gap}')"),
            Ok(f) => {
                let name = match &f.title {
                    Some(t) => format!("({}, {})", quote(t), quote(&f.name)),
                    None => quote(&f.name),
                };
                let shape = match f.shape[..] {
                    [] => String::new(),
                    _ => format!(", {}", crate::structured::tuple_text(&f.shape)),
                };
                format!("({name}, {}{shape})", descr(f.dtype)?)
            }
        });
    }
    Some(format!("[{}]", parts.join(", ")))
}

/// The fields of a `descr` list, the `[` already read; fields named `''` of raw bytes are padding.
fn parse_fields(p: &mut Parser<'_>, depth: u8) -> Option<DType> {
    let (mut fields, mut at) = (Vec::new(), 0usize);
    while !p.eat(b']') {
        p.expect(b'(')?;
        let (title, name) = if p.eat(b'(') {
            let title = p.string()?.to_string();
            p.expect(b',')?;
            let name = p.string()?.to_string();
            p.expect(b')')?;
            (Some(title), name)
        } else {
            (None, p.string()?.to_string())
        };
        p.expect(b',')?;
        let (dtype, part) = parse_field_descr(p, depth)?;
        let mut shape = if p.eat(b',') && p.peek() == Some(b'(') {
            p.tuple_any()?
        } else {
            Vec::new()
        };
        shape.extend(part);
        // A record has at most `i32::MAX` bytes, as NumPy's.
        crate::layout::checked_count(&shape)?
            .checked_mul(dtype.size())
            .filter(|&bytes| i32::try_from(bytes).is_ok())?;
        p.expect(b')')?;
        let f = crate::structured::Field {
            name,
            title,
            offset: at,
            shape,
            ..crate::structured::Field::new("", dtype)
        };
        at = at.checked_add(f.size())?;
        if !(f.name.is_empty()
            && f.title.is_none()
            && dtype.kind_char() == 'V'
            && dtype.fields().is_none())
        {
            fields.push(f);
        }
        if !p.eat(b',') && p.peek() != Some(b']') {
            return None;
        }
    }
    crate::structured::StructLayout::placed(fields, Some(at), false).ok()
}

/// The descr of a field: a dtype, or `(dtype, shape)` for several elements of it.
fn parse_field_descr(p: &mut Parser<'_>, depth: u8) -> Option<(DType, Vec<usize>)> {
    let depth = depth
        .checked_add(1)
        .filter(|&d| d <= crate::structured::MAX_DTYPE_DEPTH)?;
    if p.eat(b'[') {
        return parse_fields(p, depth).map(|d| (d, Vec::new()));
    }
    if p.eat(b'(') {
        let (dtype, inner) = parse_field_descr(p, depth)?;
        p.expect(b',')?;
        let mut shape = p.tuple_any()?;
        shape.extend(inner);
        p.expect(b')')?;
        return Some((dtype, shape));
    }
    let dtype = DType::parse(p.string()?).ok()?;
    // As in a plain dtype: a 16-byte float is the writer's `longdouble`.
    (dtype.native() != DType::F128).then_some((dtype, Vec::new()))
}

/// What the header of a `.npy` file says of the array.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NpyHeader {
    pub dtype: DType,
    pub fortran: bool,
    pub shape: Vec<usize>,
}

impl NpyHeader {
    /// Whether the data is in the byte order of this machine.
    pub fn is_native(&self) -> bool {
        self.dtype.is_native()
    }
}

/// The dtype of a `descr`, the Python literal that describes the elements in a header: `'<f8'` or a
/// list of fields, those named `''` of raw bytes being padding. `None` if it is none.
///
/// ```
/// use numers::{DType, io::parse_npy_descr};
/// let d = parse_npy_descr("[('a', '|i1'), ('', '|V3'), ('b', '<i4')]").unwrap();
/// assert_eq!((d.size(), d.fields().unwrap().fields().len()), (8, 2));
/// assert_eq!(parse_npy_descr("'<f8'"), Some(DType::F64));
/// assert_eq!(parse_npy_descr("[('x', ('<f8', (5,)), (2,))]").unwrap().size(), 80);
/// ```
pub fn parse_npy_descr(text: &str) -> Option<DType> {
    let mut p = Parser(text.as_bytes());
    let dtype = p.descr().ok()?;
    (p.peek().is_none() && !dtype.holds_float128()).then_some(dtype)
}

/// Reads the dict of a `.npy` header, the text after its length. Only the literals NumPy writes are
/// understood.
pub fn parse_npy_header(text: &str) -> Result<NpyHeader, NpyError> {
    let bad = || NpyError::BadHeader(text.trim_end().to_string());
    let mut p = Parser(text.as_bytes());
    let (mut descr, mut fortran, mut shape) = (None, None, None);
    p.expect(b'{').ok_or_else(bad)?;
    while !p.eat(b'}') {
        let key = p.string().ok_or_else(bad)?;
        p.expect(b':').ok_or_else(bad)?;
        let seen = match key {
            "descr" => {
                let d = p.descr()?;
                descr.replace(d).is_some()
            }
            "fortran_order" => fortran.replace(p.boolean().ok_or_else(bad)?).is_some(),
            "shape" => shape.replace(p.tuple().ok_or_else(bad)?).is_some(),
            _ => true,
        };
        if seen || !(p.eat(b',') || p.peek() == Some(b'}')) {
            return Err(bad());
        }
    }
    if p.peek().is_some() {
        return Err(bad());
    }
    match (descr, fortran, shape) {
        (Some(dtype), ..) if dtype.holds_float128() => {
            Err(NpyError::Array(crate::Error::NotImplemented(FLOAT128_NPY)))
        }
        (Some(dtype), Some(fortran), Some(shape)) => Ok(NpyHeader {
            dtype,
            fortran,
            shape,
        }),
        _ => Err(bad()),
    }
}

/// A cursor over the header that skips whitespace before each token.
struct Parser<'a>(&'a [u8]);

impl<'a> Parser<'a> {
    fn peek(&mut self) -> Option<u8> {
        let start = self
            .0
            .iter()
            .position(|b| !b.is_ascii_whitespace())
            .unwrap_or(self.0.len());
        self.0 = &self.0[start..];
        self.0.first().copied()
    }

    /// `'<f8'` or a list of fields.
    fn descr(&mut self) -> Result<DType, NpyError> {
        if self.eat(b'[') {
            return parse_fields(self, 0)
                .ok_or_else(|| NpyError::UnsupportedDtype("this list of fields".into()));
        }
        let s = self
            .string()
            .ok_or_else(|| NpyError::BadHeader("no dtype".into()))?;
        match DType::parse(s) {
            // A 16-byte float in a .npy file is its writer's `longdouble`: 80-bit extended on
            // x86, not the binary128 of `float128`.
            Ok(d) if d.native() == DType::F128 => Err(NpyError::UnsupportedDtype(s.into())),
            Ok(d) => Ok(d),
            Err(_) => Err(NpyError::UnsupportedDtype(s.into())),
        }
    }

    fn eat(&mut self, b: u8) -> bool {
        let found = self.peek() == Some(b);
        if found {
            self.0 = &self.0[1..];
        }
        found
    }

    fn expect(&mut self, b: u8) -> Option<()> {
        self.eat(b).then_some(())
    }

    fn word(&mut self, w: &str) -> bool {
        self.peek();
        let found = self.0.starts_with(w.as_bytes());
        if found {
            self.0 = &self.0[w.len()..];
        }
        found
    }

    /// A string in single or double quotes, without escapes.
    fn string(&mut self) -> Option<&'a str> {
        let quote = self.peek().filter(|q| matches!(q, b'\'' | b'"'))?;
        let len = self.0[1..].iter().position(|&b| b == quote)?;
        let s = std::str::from_utf8(&self.0[1..1 + len]).ok()?;
        self.0 = &self.0[len + 2..];
        Some(s)
    }

    fn boolean(&mut self) -> Option<bool> {
        if self.word("True") {
            Some(true)
        } else if self.word("False") {
            Some(false)
        } else {
            None
        }
    }

    /// A tuple of integers, `(n)` too, as a field's shape may be.
    fn tuple_any(&mut self) -> Option<Vec<usize>> {
        let start = self.0;
        self.tuple().or_else(|| {
            self.0 = start;
            self.expect(b'(')?;
            let digits = self.0.iter().take_while(|b| b.is_ascii_digit()).count();
            let n = std::str::from_utf8(&self.0[..digits]).ok()?.parse().ok()?;
            self.0 = &self.0[digits..];
            self.expect(b')')?;
            Some(vec![n])
        })
    }

    /// A tuple of integers: `()`, `(n,)` or `(a, b, ...)`, with an optional trailing comma.
    fn tuple(&mut self) -> Option<Vec<usize>> {
        self.expect(b'(')?;
        let mut items = Vec::new();
        loop {
            if self.eat(b')') {
                return Some(items);
            }
            let digits = self.0.iter().take_while(|b| b.is_ascii_digit()).count();
            let n = std::str::from_utf8(&self.0[..digits]).ok()?.parse().ok()?;
            self.0 = &self.0[digits..];
            self.eat(b'L'); // Python 2 long integers.
            items.push(n);
            if !self.eat(b',') {
                self.expect(b')')?;
                // A single item needs a comma to be a tuple.
                return (items.len() != 1).then_some(items);
            }
        }
    }
}
