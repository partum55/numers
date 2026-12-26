//! Records with named fields (NumPy's structured dtypes): their layouts, text and rules.
//!
//! A layout is made once and kept for the life of the process, so that [`DType`] stays `Copy`:
//! [`StructId`] names it and carries its size and alignment.
//!
//! ```
//! use numers::{DType, Field, StructLayout};
//!
//! let fields = vec![Field::new("x", DType::I32), Field::new("name", DType::Str(3))];
//! let record = StructLayout::packed(fields, false)?;
//! assert_eq!(record.size(), 16);
//! assert_eq!(record.fields().unwrap().fields()[1].offset, 4);
//! assert_eq!(record.to_string(), "[('x', '<i4'), ('name', '<U3')]");
//! # Ok::<(), numers::Error>(())
//! ```

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{LazyLock, RwLock};

use crate::array::ArrayMut;
use crate::datetime::NAT;
use crate::dtype::{Casting, DType, promote_types};
use crate::element::{self, Element};
use crate::error::{Error, Result};
use crate::index::broadcast_value;
use crate::kernels::element::RawBool;
use crate::kernels::shape::copy_into;
use crate::layout::{CopyOrder, Order, broadcast_many, checked_count, contiguous_strides};
use crate::math_fn::RankKey;
use crate::print::PrintOptions;
use crate::reduce::{ReduceOptions, Reduction};
use crate::storage::{Home, Storage};
use crate::strings::quote;
use crate::ufunc::{Input, Ufunc};
use crate::{Array, Scalar};

/// One field of a record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Field {
    pub name: String,
    /// NumPy's title, a second name.
    pub title: Option<String>,
    pub dtype: DType,
    /// Bytes from the start of the record.
    pub offset: usize,
    /// The shape of the field in each record; empty for a single element.
    pub shape: Vec<usize>,
}

impl Field {
    /// A single element, placed by whoever makes the layout.
    pub fn new(name: &str, dtype: DType) -> Self {
        Field {
            name: name.into(),
            title: None,
            dtype,
            offset: 0,
            shape: Vec::new(),
        }
    }

    /// Bytes of the field in a record.
    pub fn size(&self) -> usize {
        self.dtype.size() * self.shape.iter().product::<usize>()
    }

    /// The end of the field, if its size can be computed.
    fn end(&self) -> Result<usize> {
        checked_count(&self.shape)
            .and_then(|n| n.checked_mul(self.dtype.size()))
            .and_then(|n| n.checked_add(self.offset))
            .ok_or(Error::Overflow)
    }

    fn name_text(&self) -> String {
        match &self.title {
            Some(t) => format!("({}, {})", quote(t), quote(&self.name)),
            None => quote(&self.name),
        }
    }

    /// `'<f8'`, or `('<f8', (2,))` for several elements.
    fn format_text(&self) -> String {
        let one = self.dtype.field_text();
        if self.shape.is_empty() {
            one
        } else {
            format!("({one}, {})", tuple_text(&self.shape))
        }
    }
}

pub(crate) fn tuple_text(shape: &[usize]) -> String {
    let dims: Vec<String> = shape.iter().map(ToString::to_string).collect();
    let comma = if shape.len() == 1 { "," } else { "" };
    format!("({}{comma})", dims.join(", "))
}

/// The fields of a structured dtype and where they lie.
#[derive(Debug)]
pub struct StructLayout {
    fields: Vec<Field>,
    size: usize,
    align: usize,
    aligned: bool,
}

/// A layout by number, with its size and alignment. Two are equal if their fields, offsets and
/// sizes are, as in NumPy, whether or not they were made with `align=True`.
#[derive(Clone, Copy, Debug)]
pub struct StructId {
    id: u32,
    /// Records within records, this one included.
    depth: u8,
    /// The first layout that is equal to this one.
    same: u32,
    size: u32,
    align: u8,
}

impl PartialEq for StructId {
    fn eq(&self, other: &Self) -> bool {
        self.same == other.same
    }
}

impl Eq for StructId {}

impl Hash for StructId {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.same.hash(state);
    }
}

/// Every layout made so far. They are few (one per distinct structured dtype) and never freed.
// ponytail: a program that makes endless distinct dtypes leaks them.
#[derive(Default)]
struct Table {
    layouts: Vec<&'static StructLayout>,
    /// By everything that tells two layouts apart.
    exact: HashMap<String, StructId>,
    /// By what equality looks at.
    equal: HashMap<String, u32>,
}

static TABLE: LazyLock<RwLock<Table>> = LazyLock::new(Default::default);

impl StructId {
    /// The bytes of one record, padding included.
    pub const fn size(self) -> usize {
        self.size as usize
    }

    /// The alignment records have in memory.
    pub const fn align(self) -> usize {
        self.align as usize
    }

    /// The fields and where they are.
    pub fn layout(self) -> &'static StructLayout {
        let table = TABLE.read().unwrap_or_else(|e| e.into_inner());
        table.layouts[self.id as usize]
    }
}

/// How deeply records may lie within records, and specs of dtypes within one another. Printing,
/// casting and the like walk them by recursion, which would run out of stack far past this.
pub const MAX_DTYPE_DEPTH: u8 = 200;

fn deepest(fields: &[Field]) -> u8 {
    let depth = |f: &Field| match f.dtype {
        DType::Struct(s) => s.depth,
        _ => 0,
    };
    fields.iter().map(depth).max().unwrap_or(0)
}

fn align_up(n: usize, to: usize) -> usize {
    n.next_multiple_of(to.max(1))
}

impl StructLayout {
    /// A dtype with `fields` one after another, or with C's padding if `aligned`. The offsets
    /// given are ignored; an empty name becomes `f0`, `f1`, ...
    pub fn packed(mut fields: Vec<Field>, aligned: bool) -> Result<DType> {
        let mut at = 0usize;
        for f in &mut fields {
            f.offset = if aligned {
                align_up(at, f.dtype.align())
            } else {
                at
            };
            at = f.end()?;
        }
        Self::placed(fields, None, aligned)
    }

    /// A dtype with `fields` at their offsets, which may leave gaps or overlap, in records of
    /// `size` bytes (by default, up to the end of the last field).
    pub fn placed(mut fields: Vec<Field>, size: Option<usize>, aligned: bool) -> Result<DType> {
        // A record is moved and read as bytes, apart from the table its strings are in.
        if fields.iter().any(|f| f.dtype.is_vstring()) {
            return Err(Error::dtype(
                "StringDType is not currently supported for structured dtype fields.",
            ));
        }
        let (mut end, mut align) = (0usize, 1usize);
        for (i, f) in fields.iter_mut().enumerate() {
            if f.name.is_empty() {
                f.name = format!("f{i}");
            }
            if aligned {
                let need = f.dtype.align().max(1);
                align = align.max(need);
                if !f.offset.is_multiple_of(need) {
                    return Err(Error::Value(format!(
                        "offset {} for NumPy dtype with fields is not divisible by the field \
                         alignment {need} with align=True",
                        f.offset
                    )));
                }
            }
            end = end.max(f.end()?);
        }
        let mut seen = std::collections::HashSet::new();
        for f in &fields {
            for name in [Some(&f.name), f.title.as_ref()].into_iter().flatten() {
                if !seen.insert(name) {
                    return Err(Error::Value(format!(
                        "field {} occurs more than once",
                        quote(name)
                    )));
                }
            }
        }
        let size = match size {
            None if aligned => align_up(end, align),
            None => end,
            Some(n) if n < end => {
                return Err(Error::Value(format!(
                    "NumPy dtype descriptor requires {end} bytes, cannot override to smaller \
                     itemsize of {n}"
                )));
            }
            Some(n) if aligned && !n.is_multiple_of(align) => {
                return Err(Error::Value(format!(
                    "NumPy dtype descriptor requires alignment of {align} bytes, which is not \
                     divisible into the specified itemsize {n}"
                )));
            }
            Some(n) => n,
        };
        if deepest(&fields) >= MAX_DTYPE_DEPTH {
            return Err(Error::Recursion(
                "maximum recursion depth exceeded in a structured dtype".into(),
            ));
        }
        if size > i32::MAX as usize {
            return Err(Error::value(
                "the records of a structured dtype are too large",
            ));
        }
        Ok(DType::Struct(Self::intern(StructLayout {
            fields,
            size,
            align,
            aligned,
        })))
    }

    fn depth(&self) -> u8 {
        deepest(&self.fields) + 1
    }

    /// What equality looks at, as text: nested dtypes by the number of the first equal one.
    fn equal_key(&self) -> String {
        let mut key = self.size.to_string();
        for f in &self.fields {
            let dtype = match f.dtype {
                DType::Struct(s) => format!("#{}", s.same),
                d => format!("{d:?}"),
            };
            key += &format!(
                "|{:?}{:?}{dtype}@{}{:?}",
                f.name, f.title, f.offset, f.shape
            );
        }
        key
    }

    fn intern(layout: StructLayout) -> StructId {
        let exact = format!("{layout:?}");
        let mut table = TABLE.write().unwrap_or_else(|e| e.into_inner());
        if let Some(&known) = table.exact.get(&exact) {
            return known;
        }
        let id = u32::try_from(table.layouts.len()).expect("fewer than 2**32 dtypes");
        let same = *table.equal.entry(layout.equal_key()).or_insert(id);
        let made = StructId {
            id,
            depth: layout.depth(),
            same,
            size: layout.size as u32,
            align: layout.align as u8,
        };
        table.layouts.push(Box::leak(Box::new(layout)));
        table.exact.insert(exact, made);
        made
    }

    /// The fields in their order.
    pub fn fields(&self) -> &[Field] {
        &self.fields
    }

    /// The field of this name or title.
    pub fn field(&self, name: &str) -> Option<&Field> {
        self.fields
            .iter()
            .find(|f| f.name == name || f.title.as_deref() == Some(name))
    }

    /// Bytes of a record, with its padding.
    pub fn size(&self) -> usize {
        self.size
    }

    /// Whether it was made with C's padding (`align=True`).
    pub fn is_aligned(&self) -> bool {
        self.aligned
    }

    /// Whether the fields lie as `packed` puts them, so that a list of them says it all.
    fn is_packed(&self) -> bool {
        let mut at = 0;
        for f in &self.fields {
            if self.aligned {
                at = align_up(at, f.dtype.align());
            }
            if f.offset != at {
                return false;
            }
            at += f.size();
        }
        if self.aligned {
            at = align_up(at, self.align);
        }
        at == self.size
    }

    /// NumPy's `str()`: a list of fields, or a dict where a list would not say where they are.
    /// With `tell_aligned`, the dict form tells that the layout is aligned.
    pub(crate) fn text(&self, tell_aligned: bool) -> String {
        let join = |parts: Vec<String>| parts.join(", ");
        if self.is_packed() && !(tell_aligned && self.aligned) {
            let fields = self.fields.iter().map(|f| {
                let shape = match f.shape[..] {
                    [] => String::new(),
                    _ => format!(", {}", tuple_text(&f.shape)),
                };
                format!("({}, {}{shape})", f.name_text(), f.dtype.field_text())
            });
            return format!("[{}]", join(fields.collect()));
        }
        let names = join(self.fields.iter().map(|f| quote(&f.name)).collect());
        let formats = join(self.fields.iter().map(Field::format_text).collect());
        let offsets = join(self.fields.iter().map(|f| f.offset.to_string()).collect());
        let mut s = format!("{{'names': [{names}], 'formats': [{formats}], 'offsets': [{offsets}]");
        if self.fields.iter().any(|f| f.title.is_some()) {
            let titles = self.fields.iter().map(|f| match &f.title {
                Some(t) => quote(t),
                None => "None".into(),
            });
            s += &format!(", 'titles': [{}]", join(titles.collect()));
        }
        s += &format!(", 'itemsize': {}", self.size);
        if tell_aligned && self.aligned {
            s += ", 'aligned': True";
        }
        s + "}"
    }

    /// What `repr` writes between `dtype(` and `)`.
    pub(crate) fn repr_text(&self) -> String {
        let align = if self.aligned { ", align=True" } else { "" };
        self.text(false) + align
    }

    /// The fields in order with the gaps between and after them, as the array interface and
    /// buffers describe records: `Err(n)` is a gap of `n` bytes. `None` if fields overlap or are
    /// out of order.
    pub fn pieces(&self) -> Option<Vec<std::result::Result<&Field, usize>>> {
        let (mut at, mut out) = (0, Vec::new());
        for f in &self.fields {
            match f.offset.checked_sub(at)? {
                0 => {}
                gap => out.push(Err(gap)),
            }
            out.push(Ok(f));
            at = f.offset + f.size();
        }
        if self.size > at {
            out.push(Err(self.size - at));
        }
        Some(out)
    }

    pub(crate) fn pep3118(&self) -> Result<String> {
        let pieces = self.pieces().ok_or_else(|| {
            Error::value(
                "dtypes with overlapping or out-of-order fields are not representable as buffers. \
                 Consider reordering the fields.",
            )
        })?;
        let mut s = String::from("T{");
        for p in pieces {
            let f = match p {
                Ok(f) => f,
                Err(gap) => {
                    s += &format!("{gap}x");
                    continue;
                }
            };
            if f.name.contains(':') {
                return Err(Error::value(
                    "':' is not an allowed character in buffer field names",
                ));
            }
            if !f.shape.is_empty() {
                s += &tuple_text(&f.shape).replace(' ', "").replace(",)", ")");
            }
            // `=`: no alignment, and sizes that do not depend on the platform.
            s += &match f.dtype {
                DType::I64 => "=q".into(),
                DType::U64 => "=Q".into(),
                d if d.is_numeric() && d.size() > 1 => format!("={}", d.pep3118()?),
                d => d.pep3118()?,
            };
            s += &format!(":{}:", f.name);
        }
        Ok(s + "}")
    }
}

/// The dtype of PEP-3118 buffer items with fields, strings or raw bytes: `5w`, `5s`, `c`, `5x`,
/// `T{i:a:=d:b:}`. `None` for other formats (plain numbers too) and for other sizes than `size`.
pub fn from_pep3118(format: &str, size: usize) -> Option<DType> {
    let native = if cfg!(target_endian = "little") {
        '<'
    } else {
        '>'
    };
    let format = format.strip_prefix(['@', '=', native]).unwrap_or(format);
    // Strings in the other byte order: `>3w`.
    if let Some(n) = format.strip_prefix(if native == '<' { '>' } else { '<' })
        && let Some(n) = n.strip_suffix('w')
        && n.bytes().all(|b| b.is_ascii_digit())
    {
        let d = DType::Str(u32::try_from(size / 4).ok()?);
        return (d.size() == size).then(|| d.swapped());
    }
    let digits = format.bytes().take_while(u8::is_ascii_digit).count();
    let d = match &format[digits..] {
        "w" => DType::Str(u32::try_from(size / 4).ok()?),
        "s" => DType::Bytes(u32::try_from(size).ok()?),
        // One `char`, as `ctypes.c_char` exports it.
        "c" => DType::Bytes(1),
        "x" => DType::opaque(size, 1).ok()?,
        _ => {
            let mut open = 0usize;
            let too_deep = format.bytes().any(|b| {
                match b {
                    b'{' => open += 1,
                    b'}' => open = open.saturating_sub(1),
                    _ => {}
                }
                open > usize::from(MAX_DTYPE_DEPTH)
            });
            if too_deep {
                return None;
            }
            let body = format.strip_prefix("T{")?;
            let (fields, _, rest) = pep3118_fields(body, &mut '@')?;
            if !rest.is_empty() {
                return None;
            }
            StructLayout::placed(fields, Some(size), false).ok()?
        }
    };
    (d.size() == size).then_some(d)
}

/// The fields up to the closing brace, the size of the record and what follows it. `order` is the
/// byte order character in force: `@` aligns fields, all others do not.
fn pep3118_fields<'a>(mut s: &'a str, order: &mut char) -> Option<(Vec<Field>, usize, &'a str)> {
    let number = |s: &mut &'a str| -> Option<usize> {
        let n = s.bytes().take_while(u8::is_ascii_digit).count();
        let (digits, rest) = s.split_at(n);
        *s = rest;
        digits.parse().ok()
    };
    let (mut fields, mut at, mut align) = (Vec::new(), 0usize, 1usize);
    loop {
        s = s.trim_start();
        if let Some(rest) = s.strip_prefix('}') {
            // C's padding at the end.
            let end = if *order == '@' {
                align_up(at, align)
            } else {
                at
            };
            return Some((fields, end, rest));
        }
        let mut shape = Vec::new();
        if let Some(rest) = s.strip_prefix('(') {
            let (dims, rest) = rest.split_once(')')?;
            for d in dims.split(',').filter(|d| !d.is_empty()) {
                shape.push(d.trim().parse().ok()?);
            }
            s = rest;
        }
        while let Some(c) = s.chars().next().filter(|c| "@=<>!^".contains(*c)) {
            *order = c;
            s = &s[1..];
        }
        let count = number(&mut s);
        let code = s.chars().next()?;
        s = &s[code.len_utf8()..];
        let native = matches!(*order, '@' | '^');
        let n = count.unwrap_or(1);
        let plain = |code: &str| DType::parse(code).ok();
        let dtype = match code {
            // With a name these are the raw bytes of a void field, else padding.
            'x' if s.starts_with(':') => DType::opaque(n, 1).ok()?,
            'x' => {
                at = at.checked_add(n)?;
                continue;
            }
            's' => DType::Bytes(u32::try_from(n).ok()?),
            'w' => DType::Str(u32::try_from(n).ok()?),
            'T' => {
                let (inner, size, rest) = pep3118_fields(s.strip_prefix('{')?, order)?;
                s = rest;
                StructLayout::placed(inner, Some(size), false).ok()?
            }
            'Z' => {
                let part = s.chars().next()?;
                s = &s[part.len_utf8()..];
                match part {
                    'f' => DType::C64,
                    'd' => DType::C128,
                    _ => return None,
                }
            }
            '?' | 'b' | 'B' | 'h' | 'H' | 'i' | 'I' | 'q' | 'Q' | 'e' | 'f' | 'd' => {
                plain(code.encode_utf8(&mut [0; 4]))?
            }
            'l' if native => plain("l")?,
            'L' if native => plain("L")?,
            'l' => DType::I32,
            'L' => DType::U32,
            _ => return None,
        };
        let swapped = if cfg!(target_endian = "little") {
            ['>', '!']
        } else {
            ['<', '<']
        };
        // The fields of a nested record are read, each in its own order, already.
        let dtype = if code != 'T' && swapped.contains(order) {
            dtype.swapped()
        } else {
            dtype
        };
        if !matches!(code, 's' | 'w' | 'x')
            && let Some(n) = count
        {
            shape.push(n);
        }
        if *order == '@' {
            align = align.max(dtype.align());
            at = align_up(at, dtype.align());
        }
        let mut f = Field {
            offset: at,
            shape,
            ..Field::new("", dtype)
        };
        if let Some(rest) = s.strip_prefix(':') {
            let (name, rest) = rest.split_once(':')?;
            f.name = name.into();
            s = rest;
        }
        at = f.end().ok()?;
        fields.push(f);
    }
}

/// Whether NumPy reads `s` as a list of fields: it starts with a repeat count or shape, or has a
/// comma outside brackets.
pub(crate) fn is_field_list(s: &str) -> bool {
    let body = s.strip_prefix(['<', '>', '=', '|']).unwrap_or(s);
    let mut inside = false;
    s.starts_with('(')
        || body.starts_with(|c: char| c.is_ascii_digit())
        || s.chars().any(|c| {
            match c {
                '[' => inside = true,
                ']' => inside = false,
                _ => {}
            }
            c == ',' && !inside
        })
}

/// Whether the field list `s` has a repeat count in parentheses without a comma, as `(2)i4,`,
/// which NumPy still reads as a count but deprecates.
pub fn parenthesized_count(s: &str) -> bool {
    is_field_list(s)
        && s.split('(').skip(1).any(|part| {
            part.split_once(')')
                .is_some_and(|(dims, _)| dims.trim().parse::<usize>().is_ok())
        })
}

/// The comma-separated parts of a list of fields; commas in a shape or a unit stay.
fn parts_of(s: &str) -> Vec<String> {
    let mut parts: Vec<String> = vec![String::new()];
    let (mut round, mut square) = (0i32, false);
    for c in s.trim_end().chars() {
        match c {
            '(' => round += 1,
            ')' => round -= 1,
            '[' => square = true,
            ']' => square = false,
            ',' if round == 0 && !square => {
                parts.push(String::new());
                continue;
            }
            _ => {}
        }
        parts.last_mut().expect("never empty").push(c);
    }
    parts
}

fn unrecognized(s: &str, at: usize) -> Error {
    Error::Value(format!(
        "format number {} of \"{s}\" is not recognized",
        at + 1
    ))
}

/// The dtype and shape of `part`, the `i`th part of `s`: `(2,3)f8`, `3U5`, `>i4`.
fn parse_part(s: &str, i: usize, part: &str) -> Result<(DType, Vec<usize>)> {
    let bad = || unrecognized(s, i);
    let order = |c: char| matches!(c, '<' | '>' | '=' | '|');
    let part = part.trim();
    let (before, rest) = match part.strip_prefix(order) {
        Some(rest) => (&part[..1], rest.trim_start()),
        None => ("", part),
    };
    let digits = |s: &str| s.bytes().take_while(u8::is_ascii_digit).count();
    // A bare string code takes the number before it as its size: `3S` is `S3`.
    let sized = |s: &str| matches!(&s[digits(s)..], "S" | "U" | "V" | "a");
    let (shape, rest) = if let Some(inner) = rest.strip_prefix('(') {
        let (dims, rest) = inner.split_once(')').ok_or_else(bad)?;
        let dims = dims.trim();
        let dims = dims.strip_suffix(',').unwrap_or(dims);
        let shape: std::result::Result<Vec<usize>, _> = match dims {
            "" => Ok(Vec::new()),
            _ => dims.split(',').map(|d| d.trim().parse()).collect(),
        };
        (shape.map_err(|_| bad())?, rest)
    } else {
        let n = digits(rest);
        match n {
            n if n == 0 || sized(rest) => (Vec::new(), rest),
            _ => (vec![rest[..n].parse().map_err(|_| bad())?], &rest[n..]),
        }
    };
    let rest = rest.trim_start();
    let swapped;
    let rest = match sized(rest) {
        true => {
            let (n, code) = rest.split_at(digits(rest));
            swapped = format!("{code}{n}");
            &swapped
        }
        false => rest,
    };
    let two = !before.is_empty() && rest.starts_with(order);
    if rest.is_empty() || two && !rest.starts_with(before) || is_field_list(rest) {
        return Err(bad());
    }
    let code = if rest.starts_with(order) {
        rest.to_string()
    } else {
        format!("{before}{rest}")
    };
    Ok((DType::parse(&code)?, shape))
}

/// The dtype and shape of a subarray dtype written as text (`3i4`, `(2,3)f8`), which [`DType`]
/// alone cannot hold. `None` for any other text.
///
/// ```
/// use numers::{DType, structured::parse_subarray};
///
/// assert_eq!(parse_subarray("(2,3)f8").unwrap()?, (DType::F64, vec![2, 3]));
/// assert!(parse_subarray("i4,f8").is_none());
/// # Ok::<(), numers::Error>(())
/// ```
pub fn parse_subarray(s: &str) -> Option<Result<(DType, Vec<usize>)>> {
    if !is_field_list(s) || s.starts_with(' ') {
        return None;
    }
    let parts = parts_of(s);
    if parts.len() != 1 {
        return None;
    }
    // `(2)f4` is not one dtype: only `(2,)f4` is.
    let one_number = s
        .strip_prefix('(')
        .and_then(|r| r.split_once(')'))
        .is_some_and(|(dims, _)| !dims.trim().is_empty() && !dims.contains(','));
    if one_number {
        return Some(Err(Error::dtype(format!("data type '{s}' not understood"))));
    }
    Some(parse_part(s, 0, &parts[0]))
}

/// `a` as an array of the subarray dtype `(base, shape)`: each element, cast to `base`, fills a
/// whole subarray, whose axes come after the array's own.
///
/// ```
/// use numers::{Array, DType, Scalar, structured::into_subarray};
///
/// let a = Array::from_vec(vec![1i64, 2], &[2])?;
/// let b = into_subarray(&a, DType::I32, &[2])?;
/// assert_eq!(b.shape(), [2, 2]);
/// assert_eq!(b.get_scalar(&[1, 0])?, Scalar::I32(2));
/// # Ok::<(), numers::Error>(())
/// ```
pub fn into_subarray(a: &Array, base: DType, shape: &[usize]) -> Result<Array> {
    let full = [a.shape(), shape].concat();
    trailing_ones(&a.astype(base)?, shape.len())?
        .broadcast_to(&full)?
        .try_copy_with(CopyOrder::C)
}

/// `i4, (2,3)f8, 3U5`: fields `f0`, `f1`, ...
pub(crate) fn parse_fields(s: &str) -> Result<DType> {
    let mut parts = parts_of(s);
    if parts.len() == 1 {
        return Err(Error::NotImplemented(
            "subarray dtypes outside structured dtypes",
        ));
    }
    if parts.last().is_some_and(String::is_empty) {
        parts.pop();
    }
    if s.starts_with(' ') {
        return Err(unrecognized(s, 0));
    }
    let mut fields = Vec::with_capacity(parts.len());
    for (i, part) in parts.iter().enumerate() {
        let (dtype, shape) = parse_part(s, i, part)?;
        fields.push(Field {
            shape,
            ..Field::new("", dtype)
        });
    }
    StructLayout::packed(fields, false)
}

/// The values of the fields of `record`, a 0-d array of a structured dtype: new arrays, 0-d but
/// for fields with a shape.
///
/// ```
/// use numers::{Array, DType, Element, Order, Scalar, structured::field_values};
///
/// let seven = Element::Scalar(Scalar::I64(7));
/// let a = Array::filled(DType::parse("i4,U2")?, &[], &seven, Order::C)?;
/// let values = field_values(&a)?;
/// assert_eq!(values[0].get_scalar(&[])?, Scalar::I32(7));
/// assert_eq!(values[1].to_strings()?, ["7"]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn field_values(record: &Array) -> Result<Vec<Array>> {
    let Some(layout) = record.dtype().fields().filter(|_| record.ndim() == 0) else {
        return Err(Error::dtype("not a record"));
    };
    let bytes = record.element_bytes()[0];
    layout
        .fields
        .iter()
        .map(|f| Array::from_bytes(f.dtype, &f.shape, &bytes[f.offset..f.offset + f.size()]))
        .collect()
}

/// Appends a record of `layout` whose fields have these bytes (in order, of their full size).
pub fn write_record(layout: &StructLayout, fields: &[Vec<u8>], out: &mut Vec<u8>) -> Result<()> {
    if fields.len() != layout.fields.len() {
        return Err(Error::Value(format!(
            "could not assign tuple of length {} to structure with {} fields.",
            fields.len(),
            layout.fields.len()
        )));
    }
    let start = out.len();
    out.resize(start + layout.size, 0);
    for (f, bytes) in layout.fields.iter().zip(fields) {
        let at = start + f.offset;
        let part = out.get_mut(at..at + f.size()).ok_or(Error::InvalidValue)?;
        if part.len() != bytes.len() {
            return Err(Error::LengthMismatch {
                data: bytes.len(),
                shape: part.len(),
            });
        }
        part.copy_from_slice(bytes);
    }
    Ok(())
}

/// Appends `e` as an element of the void or structured dtype `to`.
pub(crate) fn write(e: &Element, to: DType, out: &mut Vec<u8>) -> Result<()> {
    if let Some(layout) = to.fields() {
        if let Element::Record(r) = e {
            if r.dtype().fields().is_none() {
                return Err(Error::NotYet {
                    op: "records made of raw bytes",
                    dtype: to,
                });
            }
            let cast = r.astype(to)?;
            out.extend_from_slice(cast.element_bytes()[0]);
            return Ok(());
        }
        // One value for every field.
        let mut parts = Vec::with_capacity(layout.fields.len());
        for f in &layout.fields {
            let mut one = Vec::new();
            e.write(f.dtype, &mut one)?;
            parts.push(one.repeat(f.shape.iter().product()));
        }
        return write_record(layout, &parts, out);
    }
    let held;
    let bytes = match e {
        Element::Bytes(b) => b,
        Element::Record(r) if r.dtype().fields().is_none() => {
            held = r.element_bytes()[0].to_vec();
            &held
        }
        _ => return Err(Error::dtype("a bytes-like object is required")),
    };
    crate::strings::pad(bytes, to.size(), out);
    Ok(())
}

// What the rest of the library asks of this family; see `crate::element`.

/// Every cast to or from void and structured dtypes: void to void, cut or padded with zeros;
/// records to records field by field, in order; numbers and strings to every field; a record of
/// one field to what the field casts to.
pub(crate) fn cast(src: &Array, to: DType) -> Result<Array> {
    let from = src.dtype();
    let refuse = || Error::CastError { from, to };
    match (from.fields(), to.fields()) {
        // NumPy casts void to text only where there is no element: the dtype takes its width.
        (None, None) if from.kind_char() == 'V' && src.is_empty() && to.is_text() => {
            let n = u32::try_from(from.size()).map_err(|_| refuse())?;
            let to = match to {
                DType::Bytes(0) => DType::Bytes(n),
                DType::Str(0) => DType::Str(n),
                sized => sized,
            };
            Array::zeros(to, src.shape(), Order::C)
        }
        // Anything becomes void with its bytes, cut or padded; a void without a size takes theirs.
        (None, None) if to.kind_char() == 'V' => {
            let to = match to {
                DType::Opaque { size: 0, .. } => DType::opaque(from.size(), 1)?,
                sized => sized,
            };
            let mut bytes = Vec::with_capacity(src.len() * to.size());
            for b in src.try_element_bytes()? {
                crate::strings::pad(b, to.size(), &mut bytes);
            }
            Array::from_bytes(to, src.shape(), &bytes)
        }
        // A void is true unless all its bytes are zero.
        (None, None) if from.kind_char() == 'V' && to == DType::Bool => {
            let set = src.try_element_bytes()?;
            let set = set.into_iter().map(|b| b.iter().any(|&x| x != 0));
            Array::from_vec(set.map(RawBool::from).collect(), src.shape())
        }
        (Some(a), Some(b)) if a.fields.len() == b.fields.len() => {
            let out = Array::zeros(to, src.shape(), Order::C)?;
            for (f, g) in a.fields.iter().zip(&b.fields) {
                let v = field_of(src, f)?;
                let v = match (&f.shape[..], &g.shape[..]) {
                    (x, y) if x == y => v,
                    ([], _) => trailing_ones(&v, g.shape.len())?,
                    _ => return Err(refuse()),
                };
                put(&out, g, &v)?;
            }
            Ok(out)
        }
        (None, Some(b)) if from.kind_char() != 'V' => {
            let out = Array::zeros(to, src.shape(), Order::C)?;
            for g in &b.fields {
                put(&out, g, &trailing_ones(src, g.shape.len())?)?;
            }
            Ok(out)
        }
        (Some(a), None) if a.fields.len() == 1 && a.fields[0].shape.is_empty() => {
            if to.kind_char() == 'V' {
                return Err(refuse());
            }
            field_of(src, &a.fields[0])?.astype(to)
        }
        _ => Err(refuse()),
    }
}

/// Whether each record of `a` has a field that is not zero, as `nonzero` asks.
pub(crate) fn truth(a: &Array) -> Result<Array> {
    let layout = layout_of(a)?;
    let mut set = vec![false; a.len()];
    for f in &layout.fields {
        let values = field_of(a, f)?;
        let values = if values.dtype().fields().is_some() {
            truth(&values)?
        } else {
            values.astype(DType::Bool)?
        };
        let values: Vec<RawBool> = (values.ravel(Order::C)?.to_vec()).ok_or(Error::InvalidValue)?;
        // Each record has as many values as the field has elements.
        let each = values.len() / a.len().max(1);
        for (i, v) in values.into_iter().enumerate() {
            set[i / each] |= bool::from(v);
        }
    }
    Array::from_vec(set.into_iter().map(RawBool::from).collect(), a.shape())
}

/// `a` with `n` axes of length one after its own, to broadcast over the shape of a field.
fn trailing_ones(a: &Array, n: usize) -> Result<Array> {
    let mut shape = a.shape().to_vec();
    let mut strides = a.strides().to_vec();
    shape.resize(shape.len() + n, 1);
    strides.resize(strides.len() + n, 0);
    a.view(0, &shape, &strides)
}

fn layout_of(a: &Array) -> Result<&'static StructLayout> {
    a.dtype()
        .fields()
        .ok_or_else(|| Error::Index("only integers, slices (`:`), ellipsis (`...`), numpy.newaxis (`None`) and integer or boolean arrays are valid indices".into()))
}

fn find<'a>(layout: &'a StructLayout, name: &str) -> Result<&'a Field> {
    layout
        .field(name)
        .ok_or_else(|| Error::Value(format!("no field of name {name}")))
}

/// The bytes of field `f` in every record of `a`, as raw bytes that need no alignment.
fn raw_field(a: &Array, f: &Field) -> Result<Array> {
    let raw = DType::opaque(f.size(), 1)?;
    if a.is_empty() {
        // No records, perhaps no storage for the offset of the field to point into.
        return Array::zeros(raw, a.shape(), Order::C);
    }
    a.view_with_dtype(raw, f.offset as isize, a.shape(), a.strides())
}

/// The field `name` of every record of `a` (`a['x']`): a view with the shape of the field after
/// that of `a`. A field the kernels cannot reach where it lies (a `<f8` 4 bytes into records of
/// 12) comes as a copy, which [`set_field`] writes back; check with [`Array::shares_storage`].
///
/// ```
/// use numers::{Array, DType, Element, Order, Scalar, structured};
///
/// let a = Array::zeros(DType::parse("i4,(2,)f4")?, &[3], Order::C)?;
/// let x = structured::field(&a, "f1")?;
/// assert_eq!(x.shape(), &[3, 2]);
/// // SAFETY: `x` shares `a`'s memory; nothing borrows from it while it is written.
/// unsafe { x.writer_shared() }.set_scalar(&[1, 0], Scalar::F32(2.5))?;
/// assert_eq!(a.element(&[1])?.text()?, "(0, [2.5, 0.0])");
/// # Ok::<(), numers::Error>(())
/// ```
pub fn field(a: &Array, name: &str) -> Result<Array> {
    field_of(a, find(layout_of(a)?, name)?)
}

/// [`field`], where a copy remembers its records: after writes to it, or to a view of it, on this
/// thread, [`settle`] puts it back into them.
///
/// ```
/// use numers::{Array, DType, Order, Scalar, structured};
///
/// let a = Array::zeros(DType::parse("i4,f8")?, &[2], Order::C)?;
/// let x = structured::linked_field(&a, "f1")?;
/// // SAFETY: nothing borrows from `x` while it is written.
/// unsafe { x.writer_shared() }.set_scalar(&[1], Scalar::F64(2.5))?;
/// structured::settle()?;
/// assert_eq!(a.element(&[1])?.text()?, "(0, 2.5)");
/// # Ok::<(), numers::Error>(())
/// ```
pub fn linked_field(a: &Array, name: &str) -> Result<Array> {
    let f = find(layout_of(a)?, name)?;
    let out = field_of(a, f)?;
    if !out.shares_storage(a) && a.is_writeable() {
        out.storage().set_home(Home {
            records: a.clone(),
            field: f.clone(),
        });
    }
    Ok(out)
}

/// Puts the copies that [`linked_field`] made, and this thread wrote to since the last call, back
/// into their records.
pub fn settle() -> Result<()> {
    while let Some(copy) = Storage::take_written() {
        let Some(Home { records, field }) = copy.home() else {
            continue;
        };
        let mut shape = records.shape().to_vec();
        shape.extend_from_slice(&field.shape);
        let strides = contiguous_strides(&shape, field.dtype.size(), Order::C)?;
        let whole = Array::new(copy.clone(), 0, field.dtype, &shape, &strides, true)?;
        records.storage().note_write(); // may be the copy of a field itself
        put(records, field, &whole)?;
    }
    Ok(())
}

fn field_of(a: &Array, f: &Field) -> Result<Array> {
    let mut shape = a.shape().to_vec();
    shape.extend_from_slice(&f.shape);
    let mut strides = a.strides().to_vec();
    strides.extend_from_slice(&contiguous_strides(&f.shape, f.dtype.size(), Order::C)?);
    if let Ok(v) = a.view_with_dtype(f.dtype, f.offset as isize, &shape, &strides) {
        return Ok(v);
    }
    let bytes = raw_field(a, f)?.try_element_bytes()?.concat();
    let mut out = Array::from_bytes(f.dtype, &shape, &bytes)?;
    if !a.is_writeable() {
        out.set_read_only();
    }
    Ok(out)
}

/// The `dtype` values `offset` bytes into every element of `a` (`a.getfield(dtype, offset)`): a
/// view with the shape of `a`. Values the kernels cannot reach where they lie (unaligned) come as
/// a read-only copy, so that no write is lost; [`setfield`] writes them.
///
/// ```
/// use numers::{Array, DType, Order, structured};
///
/// let a = Array::zeros(DType::parse("i4")?, &[3], Order::C)?;
/// assert_eq!(structured::getfield(&a, DType::I16, 2)?.strides(), &[4]);
/// assert!(structured::getfield(&a, DType::I16, 3).is_err());
/// # Ok::<(), numers::Error>(())
/// ```
pub fn getfield(a: &Array, dtype: DType, offset: isize) -> Result<Array> {
    let mut out = field_of(a, &field_at(a, dtype, offset)?)?;
    if !out.shares_storage(a) {
        out.set_read_only();
    }
    Ok(out)
}

/// Writes `values`, broadcast and cast to `dtype`, `offset` bytes into every element of `a`
/// (`a.setfield(values, dtype, offset)`).
pub fn setfield(a: ArrayMut<'_>, values: &Array, dtype: DType, offset: isize) -> Result<()> {
    let a = a.get();
    if !a.is_writeable() {
        return Err(Error::ReadOnly); // before the field is looked at, as NumPy does
    }
    put(a, &field_at(a, dtype, offset)?, values)
}

/// A `dtype` at `offset` of the elements of `a` as a field without a name.
fn field_at(a: &Array, dtype: DType, offset: isize) -> Result<Field> {
    let (new, old) = (dtype.size(), a.itemsize());
    if new > old {
        return Err(Error::value("new type is larger than original type"));
    }
    let offset = usize::try_from(offset).map_err(|_| Error::value("offset is negative"))?;
    if offset > old - new {
        return Err(Error::value(
            "new type plus offset is larger than original type",
        ));
    }
    let mut field = Field::new("", dtype);
    field.offset = offset;
    Ok(field)
}

/// Writes `value`, broadcast and cast, into the field `name` of every record of `a`
/// (`a['x'] = value`).
pub fn set_field(a: ArrayMut<'_>, name: &str, value: &Array) -> Result<()> {
    let a = a.get();
    put(a, find(layout_of(a)?, name)?, value)
}

fn put(a: &Array, f: &Field, value: &Array) -> Result<()> {
    if !a.is_writeable() {
        return Err(Error::ReadOnly);
    }
    let mut shape = a.shape().to_vec();
    shape.extend_from_slice(&f.shape);
    // Cast at the value's own shape, then broadcast.
    let v = broadcast_value(&value.astype(f.dtype)?, &shape)
        .map_err(|_| Error::no_broadcast(value.shape(), &shape))?;
    let raw = raw_field(a, f)?;
    let v = if f.shape.is_empty() {
        // A view: nothing as large as `a` is built for a value that is broadcast.
        v.view_with_dtype(raw.dtype(), 0, a.shape(), v.strides())?
    } else {
        Array::from_bytes(raw.dtype(), a.shape(), &v.try_element_bytes()?.concat())?
    };
    copy_into(&v, &raw)
}

/// Copies `src` into `dst` field by field where whole records would also write bytes that are in no
/// field of `dst` (a view of some fields, or padding), as NumPy leaves those alone. `None` if
/// whole records will do.
pub(crate) fn copy_fields(src: &Array, dst: &Array) -> Option<Result<()>> {
    let layout = dst.dtype().fields()?;
    if layout.pieces().is_some_and(|p| p.iter().all(|p| p.is_ok())) {
        return None;
    }
    let owned;
    let src = if dst.may_overlap(src) {
        owned = match src.try_copy(Order::C) {
            Ok(copy) => copy,
            Err(e) => return Some(Err(e)),
        };
        &owned
    } else {
        src
    };
    let each = || -> Result<()> {
        for f in &layout.fields {
            copy_into(&raw_field(src, f)?, &raw_field(dst, f)?)?;
        }
        Ok(())
    };
    Some(each())
}

/// The single elements of a record of `dtype` with their offsets, in order: each element of a
/// field with a shape, and the fields of nested records. What a row of a text file fills.
///
/// ```
/// use numers::{DType, structured::leaves};
///
/// let d = DType::parse("i2,(2,)f4")?;
/// assert_eq!(leaves(d), [(0, DType::I16), (2, DType::F32), (6, DType::F32)]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn leaves(dtype: DType) -> Vec<(usize, DType)> {
    fn walk(d: DType, at: usize, out: &mut Vec<(usize, DType)>) {
        let Some(layout) = d.fields() else {
            return out.push((at, d));
        };
        for f in &layout.fields {
            for k in 0..f.shape.iter().product() {
                walk(f.dtype, at + f.offset + k * f.dtype.size(), out);
            }
        }
    }
    let mut out = Vec::new();
    walk(dtype, 0, &mut out);
    out
}

/// The single elements of the records of `a` as a new last axis, where they lie: a view, if they
/// have one dtype and lie evenly spaced (`structured_to_unstructured` of NumPy). `None` if not.
///
/// ```
/// use numers::{Array, DType, Order, Scalar, structured::unstructured_view};
///
/// let a = Array::zeros(DType::parse("f8,(2,)f8")?, &[2], Order::C)?;
/// let v = unstructured_view(&a)?.unwrap();
/// assert_eq!(v.shape(), &[2, 3]);
/// // SAFETY: `v` shares `a`'s memory; nothing borrows from it while it is written.
/// unsafe { v.writer_shared() }.set_scalar(&[1, 2], Scalar::F64(4.0))?;
/// assert_eq!(a.element(&[1])?.text()?, "(0.0, [0.0, 4.0])");
/// # Ok::<(), numers::Error>(())
/// ```
pub fn unstructured_view(a: &Array) -> Result<Option<Array>> {
    let all = leaves(layout_of(a).map(|_| a.dtype())?);
    let Some(&(first, d)) = all.first() else {
        return Ok(None);
    };
    let step = match all.get(1) {
        None => d.size(),
        Some(&(at, _)) => match at.checked_sub(first) {
            Some(step) if step > 0 => step,
            _ => return Ok(None),
        },
    };
    let even = all
        .iter()
        .enumerate()
        .all(|(i, &(at, e))| e == d && at == first + i * step);
    if !even || a.is_empty() {
        return Ok(None);
    }
    let mut shape = a.shape().to_vec();
    shape.push(all.len());
    let mut strides = a.strides().to_vec();
    strides.push(step as isize);
    Ok(a.view_with_dtype(d, first as isize, &shape, &strides).ok())
}

/// Records of `dtype` whose [`leaves`] hold `values`, one row of them per record.
pub fn from_leaves(dtype: DType, rows: &[Vec<Element>]) -> Result<Array> {
    let leaves = leaves(dtype);
    let size = dtype.size();
    let mut bytes = vec![0u8; rows.len() * size];
    let mut one = Vec::new();
    for (r, row) in rows.iter().enumerate() {
        if row.len() != leaves.len() {
            return Err(Error::Value(format!(
                "a record of {dtype} needs {} values, not {}",
                leaves.len(),
                row.len()
            )));
        }
        for (&(at, d), e) in leaves.iter().zip(row) {
            one.clear();
            e.write(d, &mut one)?;
            let at = r * size + at;
            bytes[at..at + one.len()].copy_from_slice(&one);
        }
    }
    Array::from_bytes(dtype, &[rows.len()], &bytes)
}

/// The records of `a` with only the fields `names`, in that order, where they lie (`a[['x',
/// 'y']]`): a view, of records as large as those of `a`.
pub fn select_fields(a: &Array, names: &[&str]) -> Result<Array> {
    let layout = layout_of(a)?;
    let mut fields: Vec<Field> = Vec::with_capacity(names.len());
    for name in names {
        let f = find(layout, name)?;
        if fields.iter().any(|g| g.name == f.name) {
            return Err(Error::Value(format!(
                "duplicate field of name {}",
                quote(name)
            )));
        }
        fields.push(f.clone());
    }
    let d = StructLayout::placed(fields, Some(layout.size), false)?;
    a.view_with_dtype(d, 0, a.shape(), a.strides())
}

/// The records of `a` with the fields `first` moved to the front, the others after them in their
/// order: what `sort(order=...)` compares.
pub fn order_fields(a: &Array, first: &[&str]) -> Result<Array> {
    let layout = layout_of(a)?;
    let mut names: Vec<&str> = first.to_vec();
    for f in &layout.fields {
        if !first
            .iter()
            .any(|n| layout.field(n).is_some_and(|g| g.name == f.name))
        {
            names.push(&f.name);
        }
    }
    select_fields(a, &names)
}

/// The dtype that `a` and `b`, at least one of them of this family, promote to: field by field if
/// their names agree.
pub(crate) fn promote(a: DType, b: DType) -> Result<Option<DType>> {
    let (Some(x), Some(y)) = (a.fields(), b.fields()) else {
        return Ok((a == b).then_some(a));
    };
    let names = |l: &'static StructLayout| l.fields.iter().map(|f| (&f.name, &f.title, &f.shape));
    if !names(x).eq(names(y)) {
        return Err(Error::Promotion(format!(
            "The names, titles and shapes of the fields of {a} and {b} do not match."
        )));
    }
    let mut fields = x.fields.clone();
    for (f, g) in fields.iter_mut().zip(&y.fields) {
        f.dtype = promote_types(f.dtype, g.dtype)?;
    }
    StructLayout::packed(fields, x.aligned || y.aligned).map(Some)
}

/// The least strict rule that allows the cast; `None` if none does.
pub(crate) fn cast_safety(from: DType, to: DType) -> Option<Casting> {
    let (a, b) = match (from.fields(), to.fields()) {
        (Some(a), Some(b)) => (a, b),
        (Some(_), None) if matches!(to, DType::Opaque { size: 0, .. }) => return Some(Casting::No),
        // A record of one field casts like the field, but only where anything goes.
        (Some(a), None) => {
            let [field] = &a.fields[..] else {
                return None;
            };
            return crate::element::cast_safety(field.dtype, to).map(|_| Casting::Unsafe);
        }
        (None, Some(_)) => return Some(Casting::Unsafe),
        (None, None) => {
            let void = from.kind_char() == 'V';
            return Some(match to {
                DType::Opaque { size, .. } if void && (size == 0 || size == from.size()) => {
                    Casting::No
                }
                DType::Opaque { size, .. } if size == 0 || size >= from.size() => Casting::Safe,
                DType::Opaque { .. } if void => Casting::SameKind,
                _ => Casting::Unsafe,
            });
        }
    };
    if a.fields.len() != b.fields.len() {
        return None;
    }
    let mut needs = if a.size == b.size {
        Casting::No
    } else {
        Casting::Equiv
    };
    for (f, g) in a.fields.iter().zip(&b.fields) {
        if f.name != g.name {
            needs = needs.max(Casting::Safe);
        }
        if f.title != g.title || f.offset != g.offset {
            needs = needs.max(Casting::Equiv);
        }
        let shapes = match (&f.shape[..], &g.shape[..]) {
            (x, y) if x == y => Casting::No,
            ([], _) => Casting::Safe,
            _ => Casting::Unsafe,
        };
        needs = needs
            .max(shapes)
            .max(element::cast_safety(f.dtype, g.dtype)?);
    }
    Some(needs)
}

/// `op` on operands of which at least one is of this family; `dtype` is the `dtype=` of the
/// call. Returns a new array of the broadcast shape. NumPy has no ufunc loops for records: `==` and
/// `!=` on them are [`compare`].
pub(crate) fn ufunc(op: Ufunc, args: &[Input], dtype: Option<DType>) -> Result<Array> {
    // The logical ufuncs read a void as whether any of its bytes is set.
    let logical = matches!(op, Ufunc::LogicalAnd | Ufunc::LogicalOr | Ufunc::LogicalXor);
    let void = |d: DType| matches!(d, DType::Opaque { .. });
    if logical
        && dtype.is_none()
        && args
            .iter()
            .any(|a| matches!(a, Input::Array(a) if void(a.dtype())))
    {
        let bools = args
            .iter()
            .map(|a| match a {
                Input::Array(a) => a.astype(DType::Bool),
                _ => Err(element::no_loop(op.name().to_str().unwrap_or("logical"))),
            })
            .collect::<Result<Vec<_>>>()?;
        let bools: Vec<Input> = bools.iter().map(Input::Array).collect();
        return Ok(crate::ufunc::call_inputs(op, &bools, None, None, Casting::SameKind)?.array);
    }
    element::no_ufunc(op, args)
}

/// `x == y`, or `x != y` with `not`, on records or raw bytes (NumPy's operators, not its
/// ufuncs): records of a common dtype are equal where all their fields are, broadcast.
///
/// ```
/// use numers::{Array, DType, Order, Scalar, structured};
///
/// let a = Array::zeros(DType::parse("i4,f8")?, &[2], Order::C)?;
/// let b = Array::zeros(DType::parse("i8,f4")?, &[], Order::C)?;
/// let same = structured::compare(&a, &b, false)?;
/// assert_eq!(same.shape(), &[2]);
/// assert_eq!(same.get_scalar(&[1])?, Scalar::Bool(true));
/// # Ok::<(), numers::Error>(())
/// ```
pub fn compare(x: &Array, y: &Array, not: bool) -> Result<Array> {
    let same = equal(x, y)?;
    if not {
        return Ok(crate::ufunc::call_inputs(
            Ufunc::LogicalNot,
            &[Input::Array(&same)],
            None,
            None,
            Casting::SameKind,
        )?
        .array);
    }
    Ok(same)
}

/// Whether the records of `x` and `y` are equal, field by field, broadcast.
fn equal(x: &Array, y: &Array) -> Result<Array> {
    let (dx, dy) = (x.dtype(), y.dtype());
    if dx.kind_char() != 'V' || dy.kind_char() != 'V' {
        return Err(Error::Type(
            "Cannot compare structured or void to non-void arrays.".into(),
        ));
    }
    let shape = broadcast_many(&[x.shape(), y.shape()])?;
    let common = match (dx.fields(), dy.fields()) {
        (Some(_), Some(_)) => promote(dx, dy).ok().flatten(),
        (None, None) => (dx.size() == dy.size()).then_some(dx),
        _ => None,
    };
    let Some(common) = common else {
        return Err(Error::Type(
            "Cannot compare structured arrays unless they have a common dtype.  I.e. \
             `np.result_type(arr1, arr2)` must be defined."
                .into(),
        ));
    };
    let Some(layout) = common.fields() else {
        let (a, b) = (x.broadcast_to(&shape)?, y.broadcast_to(&shape)?);
        let same: Vec<bool> = a
            .try_element_bytes()?
            .iter()
            .zip(b.try_element_bytes()?)
            .map(|(p, q)| *p == q)
            .collect();
        let same: Vec<u8> = same.into_iter().map(u8::from).collect();
        return Array::from_vec(same, &shape)?.astype(DType::Bool);
    };
    let (x, y) = (x.astype(common)?, y.astype(common)?);
    let mut all = Array::full(DType::Bool, &shape, Scalar::Bool(true), Order::C)?;
    for f in &layout.fields {
        let (a, b) = (field_of(&x, f)?, field_of(&y, f)?);
        let mut same = if f.dtype.kind_char() == 'V' {
            equal(&a, &b)?
        } else {
            crate::ufunc::call_inputs(
                Ufunc::Equal,
                &[Input::Array(&a), Input::Array(&b)],
                None,
                None,
                Casting::SameKind,
            )?
            .array
        };
        if !f.shape.is_empty() {
            let n = same.ndim() as isize;
            let axes: Vec<isize> = (n - f.shape.len() as isize..n).collect();
            same = crate::reduce::reduce(&same, Reduction::All, Some(&axes), false, 0)?;
        }
        all = crate::ufunc::call_inputs(
            Ufunc::LogicalAnd,
            &[Input::Array(&all), Input::Array(&same)],
            None,
            None,
            Casting::SameKind,
        )?
        .array;
    }
    Ok(all)
}

/// `what` over `axes` of an array of this family.
pub(crate) fn reduce(
    a: &Array,
    what: Reduction,
    _axes: Option<&[isize]>,
    _opts: ReduceOptions<'_>,
) -> Result<Array> {
    element::no_reduction(a, what)
}

/// NumPy has no running sums of records either.
pub(crate) fn cumulate(a: &Array, _axis: Option<isize>, _opts: ReduceOptions<'_>) -> Result<Array> {
    Err(Error::UnsupportedDType {
        op: "add",
        dtype: a.dtype(),
    })
}

/// For each of `arrays`, which have one dtype, an array of numbers that compare as the elements
/// do: sorting, searching and `unique` work on these. Records compare field by field, in order;
/// raw bytes as bytes.
pub(crate) fn ranks(arrays: &[&Array]) -> Result<Vec<Array>> {
    let dtype = arrays[0].dtype();
    let flat: Vec<Array> = arrays
        .iter()
        .map(|a| match a.reshape(&[a.len()]) {
            Some(flat) => Ok(flat),
            None => Ok(a
                .try_copy(Order::C)?
                .reshape(&[a.len()])
                .expect("contiguous")),
        })
        .collect::<Result<_>>()?;
    let refs: Vec<&Array> = flat.iter().collect();
    let all = crate::shape::concatenate(&refs, Some(0))?;
    let n = all.len();
    // One row of keys per record.
    let mut keys: Vec<Vec<RankKey>> = vec![Vec::new(); n];
    match dtype.fields() {
        None => {
            for (k, b) in keys.iter_mut().zip(all.try_element_bytes()?) {
                k.extend(b.iter().map(|&v| RankKey::Unsigned(u64::from(v))));
            }
        }
        Some(layout) => {
            for f in &layout.fields {
                let per: usize = f.shape.iter().product();
                let column = field_of(&all, f)?.try_copy(Order::C)?;
                let column = column.reshape(&[n * per]).ok_or(Error::InvalidValue)?;
                let column = if f.dtype.is_numeric() || f.dtype.is_time() {
                    column
                } else {
                    element::ranks(&[&column])?.remove(0)
                };
                let mut i = 0;
                column.for_each_scalar(|_, s| {
                    let key = match s {
                        // NaT sorts last, after every time.
                        Scalar::Datetime(NAT, _) | Scalar::Timedelta(NAT, _) => {
                            RankKey::Unsigned(u64::MAX)
                        }
                        s => RankKey::from_scalar(s).0,
                    };
                    keys[i / per.max(1)].push(key);
                    i += 1;
                })?;
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| keys[a].cmp(&keys[b]));
    let mut rank = vec![0i64; n];
    for k in 1..n {
        rank[order[k]] = rank[order[k - 1]] + i64::from(keys[order[k]] != keys[order[k - 1]]);
    }
    let mut out = Vec::with_capacity(arrays.len());
    let mut at = 0;
    for a in arrays {
        out.push(Array::from_vec(rank[at..at + a.len()].to_vec(), a.shape())?);
        at += a.len();
    }
    Ok(out)
}

/// `b'\x00\xFF'`: raw bytes as NumPy prints them.
pub(crate) fn void_text(bytes: &[u8]) -> String {
    let hex: String = bytes.iter().map(|b| format!("\\x{b:02X}")).collect();
    format!("b'{hex}'")
}

/// The elements of the 1-d `a` as `numpy.array2string` writes them: each field is formatted over
/// all records, so that columns line up.
pub(crate) fn words(a: &Array, o: &PrintOptions) -> Result<Vec<String>> {
    let records = a.try_element_bytes()?;
    let Some(layout) = a.dtype().fields() else {
        return Ok(records.iter().map(|b| void_text(b)).collect());
    };
    let mut out = vec![String::from("("); records.len()];
    for (k, f) in layout.fields.iter().enumerate() {
        let mut bytes = Vec::with_capacity(records.len() * f.size());
        for r in &records {
            bytes.extend_from_slice(&r[f.offset..f.offset + f.size()]);
        }
        let per: usize = f.shape.iter().product();
        let column = Array::from_bytes(f.dtype, &[records.len() * per], &bytes)?;
        let words = element::words(&column, o)?;
        for (i, s) in out.iter_mut().enumerate() {
            if k > 0 {
                s.push_str(", ");
            }
            let cut = if per > o.threshold { o.edgeitems } else { per };
            nest(&words[i * per..(i + 1) * per], &f.shape, cut, s);
        }
    }
    let end = if layout.fields.len() == 1 { ",)" } else { ")" };
    Ok(out.into_iter().map(|s| s + end).collect())
}

/// `words` in the brackets of `shape`, without line breaks, and `...` for what is further than
/// `edge` items from the ends of an axis.
fn nest(words: &[String], shape: &[usize], edge: usize, out: &mut String) {
    let [n, rest @ ..] = shape else {
        return out.push_str(&words[0]);
    };
    out.push('[');
    let step = rest.iter().product::<usize>();
    let hidden = edge..n.saturating_sub(edge);
    for i in 0..*n {
        if hidden.contains(&i) && i > hidden.start {
            continue;
        }
        if i > 0 {
            out.push_str(", ");
        }
        if hidden.contains(&i) {
            out.push_str("...");
            continue;
        }
        nest(&words[i * step..(i + 1) * step], rest, edge, out);
    }
    out.push(']');
}

/// `str()` of one record: `(1, 2.5, 'ab')`.
pub(crate) fn text(record: &Array) -> Result<String> {
    if record.dtype().fields().is_none() {
        return Ok(void_text(record.element_bytes()[0]));
    }
    let mut parts = Vec::new();
    for v in field_values(record)? {
        let mut words = Vec::with_capacity(v.len());
        let flat = v.ravel(Order::C)?;
        for i in 0..flat.len() {
            words.push(match flat.element(&[i])? {
                Element::Str(s) => quote(&s),
                // Numbers stand alone here; a datetime has its quotes.
                Element::Scalar(s @ (Scalar::Datetime(..) | Scalar::Timedelta(..))) => {
                    crate::datetime::word(s)
                }
                e => e.text()?,
            });
        }
        let mut s = String::new();
        nest(&words, v.shape(), usize::MAX, &mut s);
        parts.push(s);
    }
    let comma = if parts.len() == 1 { "," } else { "" };
    Ok(format!("({}{comma})", parts.join(", ")))
}

/// The dtype of the mask of an array of `dtype` (`numpy.ma.make_mask_descr`): `bool`, and for
/// records a `bool` in place of every element of every field.
///
/// ```
/// use numers::{DType, structured::mask_dtype};
///
/// let d = mask_dtype(DType::parse("i4,(2,)f8")?)?;
/// assert_eq!(d.to_string(), "[('f0', '?'), ('f1', '?', (2,))]");
/// # Ok::<(), numers::Error>(())
/// ```
pub fn mask_dtype(dtype: DType) -> Result<DType> {
    let Some(layout) = dtype.fields() else {
        return Ok(DType::Bool);
    };
    let mut fields = layout.fields().to_vec();
    for f in &mut fields {
        f.dtype = mask_dtype(f.dtype)?;
    }
    StructLayout::packed(fields, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fields_views_and_copies() {
        let d = StructLayout::packed(
            vec![Field::new("x", DType::I32), Field::new("y", DType::F64)],
            false,
        )
        .unwrap();
        let a = Array::zeros(d, &[3], Order::C).unwrap();
        // `x` lies aligned and is a view; `y` lies 4 bytes in and is a copy, written back.
        let x = field(&a, "x").unwrap();
        assert!(x.shares_storage(&a));
        x.write_scalar(&[1], Scalar::I32(7)).unwrap();
        let y = field(&a, "y").unwrap();
        assert!(!y.shares_storage(&a));
        y.write_scalar(&[2], Scalar::F64(2.5)).unwrap();
        set_field(ArrayMut::alias(&a), "y", &y).unwrap();
        assert_eq!(a.element(&[1]).unwrap().text().unwrap(), "(7, 0.0)");
        assert_eq!(a.element(&[2]).unwrap().text().unwrap(), "(0, 2.5)");
        // A view of `y` alone leaves `x` alone when written whole.
        let only_y = select_fields(&a, &["y"]).unwrap();
        let ones = Array::full(DType::F64, &[3], Scalar::F64(1.0), Order::C).unwrap();
        let ones = ones.astype(only_y.dtype()).unwrap();
        crate::kernels::shape::copy_into(&ones, &only_y).unwrap();
        assert_eq!(a.element(&[1]).unwrap().text().unwrap(), "(7, 1.0)");
        assert!(matches!(field(&a, "z"), Err(Error::Value(_))));
        assert!(select_fields(&a, &["x", "x"]).is_err());
        // Records compare field by field; NumPy's ufuncs have no loops for them.
        let b = a.copy(Order::C);
        set_field(
            ArrayMut::alias(&b),
            "x",
            &Array::from_scalar(Scalar::I32(0)).unwrap(),
        )
        .unwrap();
        let ne = compare(&a, &b, true).unwrap();
        let ne: Vec<_> = (0..3).map(|i| ne.get_scalar(&[i]).unwrap()).collect();
        assert_eq!(ne, [false, true, false].map(Scalar::Bool));
    }

    #[test]
    fn empty_records_and_nat_order() {
        let d = DType::parse("i4,f8").unwrap();
        let e = Array::zeros(d, &[0], Order::C).unwrap();
        assert_eq!(compare(&e, &e, false).unwrap().shape(), &[0]);
        assert_eq!(field(&e, "f1").unwrap().shape(), &[0]);
        let d = DType::parse("M8[D],i4").unwrap();
        let mut a = Array::zeros(d, &[2], Order::C).unwrap();
        let mut days = field(&a, "f0").unwrap();
        let DType::Datetime(unit) = days.dtype() else {
            unreachable!()
        };
        days.set_scalar(&[0], Scalar::Datetime(NAT, unit)).unwrap();
        // Records of 12 bytes: the field is a copy, written back.
        set_field(a.writer().unwrap(), "f0", &days).unwrap();
        // NaT sorts after every time.
        let r = ranks(&[&a]).unwrap().remove(0);
        assert_eq!(r.to_vec::<i64>().unwrap(), [1, 0]);
        let s = crate::sort::argpartition(&a, &[0], Some(0)).unwrap();
        assert_eq!(s.to_vec::<i64>().unwrap(), [1, 0]);
    }

    #[test]
    fn leaves_fill_records() {
        let d = DType::parse("i2,(2,)u1").unwrap();
        let inner =
            StructLayout::packed(vec![Field::new("a", DType::I8), Field::new("b", d)], false);
        let inner = inner.unwrap();
        assert_eq!(
            leaves(inner),
            [
                (0, DType::I8),
                (1, DType::I16),
                (3, DType::U8),
                (4, DType::U8)
            ]
        );
        let row = |v: [i64; 4]| v.map(|x| Element::Scalar(Scalar::I64(x))).to_vec();
        let a = from_leaves(inner, &[row([1, 2, 3, 4]), row([5, 6, 7, 8])]).unwrap();
        assert_eq!(a.element(&[1]).unwrap().text().unwrap(), "(5, (6, [7, 8]))");
        assert!(from_leaves(inner, &[row([1, 2, 3, 4])[..3].to_vec()]).is_err());
    }

    #[test]
    fn equal_layouts_are_one_dtype() {
        let make =
            |aligned| StructLayout::packed(vec![Field::new("a", DType::I32)], aligned).unwrap();
        assert_eq!(make(false), make(false));
        assert_eq!(make(false), make(true)); // as NumPy compares them
        assert!(!make(false).fields().unwrap().is_aligned());
        assert!(make(true).fields().unwrap().is_aligned());
        let pair = |aligned| {
            let f = vec![Field::new("a", DType::I8), Field::new("b", DType::F64)];
            StructLayout::packed(f, aligned).unwrap()
        };
        assert_ne!(pair(false), pair(true));
        assert_eq!((pair(false).size(), pair(false).align()), (9, 1));
        assert_eq!((pair(true).size(), pair(true).align()), (16, 8));
    }

    #[test]
    fn layout_errors_and_text() {
        let twice = vec![Field::new("a", DType::I32), Field::new("a", DType::F64)];
        assert!(StructLayout::packed(twice, false).is_err());
        let far = Field {
            offset: 8,
            ..Field::new("a", DType::I32)
        };
        assert!(StructLayout::placed(vec![far.clone()], Some(10), false).is_err());
        let d = StructLayout::placed(vec![far], Some(20), false).unwrap();
        assert_eq!(
            d.repr_text(),
            "{'names': ['a'], 'formats': ['<i4'], 'offsets': [8], 'itemsize': 20}"
        );
        assert_eq!(d.pep3118().unwrap(), "T{8x=i:a:8x}");
    }

    #[test]
    fn buffer_formats_round_trip() {
        for s in ["i4,f8", "i8,(2,3)f4,S3", "U2,?,c16", "i4,V5,u8"] {
            let d = DType::parse(s).unwrap();
            assert_eq!(
                from_pep3118(&d.pep3118().unwrap(), d.size()),
                Some(d),
                "{s}"
            );
        }
        // As NumPy writes them: aligned at first, then not.
        let d = from_pep3118("T{i:a:=d:b:@2w:c:}", 20).unwrap();
        assert_eq!(d.to_string(), "[('a', '<i4'), ('b', '<f8'), ('c', '<U2')]");
        let d = from_pep3118("T{b:a:d:b:T{i:x:b:y:}:c:}", 24).unwrap();
        let offsets: Vec<_> = d
            .fields()
            .unwrap()
            .fields()
            .iter()
            .map(|f| f.offset)
            .collect();
        assert_eq!(offsets, [0, 8, 16]);
        assert_eq!(from_pep3118("5w", 20), Some(DType::Str(5)));
        for bad in ["T{i:a:", "T{i:a:}x", "T{g:a:}", "T{", "d"] {
            assert_eq!(from_pep3118(bad, 4), None, "{bad}");
        }
    }
}
