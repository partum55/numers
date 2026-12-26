//! `numpy.genfromtxt`: tables of text with missing fields, columns of different types and names.
//! [`crate::io_text`] exports it.

use std::collections::HashMap;
use std::io::Read;

use crate::array::Array;
use crate::dtype::DType;
use crate::element::Element;
use crate::error::{Error, Result};
use crate::io_text::{
    Converter, ElementConverter, Encoding, complex, ensure_ndmin, format_printf, from_scalars,
    parse_token, read_text, real, table_shape, text_table,
};
use crate::kernels::complex::Complex;
use crate::kernels::element::RawBool;
use crate::layout::Order;
use crate::scalar::Scalar;
use crate::structured::{Field, StructLayout, from_leaves, leaves};

/// Fields of fixed widths, in characters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Widths {
    /// Every field has this one, as many as the line holds.
    Every(usize),
    /// One for each field.
    Each(Vec<usize>),
}

/// What [`GenFromTxt`] does to the case of field names.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NameCase {
    #[default]
    Keep,
    Upper,
    Lower,
}

/// A column that an option of [`GenFromTxt`] is for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Column {
    All,
    /// By its number in the file; from the end if negative.
    At(isize),
    /// By its place among the columns read.
    Place(usize),
    /// By the name of its field.
    Name(String),
}

/// Options of [`genfromtxt`], with NumPy's defaults.
#[derive(Clone, Debug)]
pub struct GenFromTxt {
    /// `None` is NumPy's `dtype=None`: the type is read off the data, see [`genfromtxt`].
    pub dtype: Option<DType>,
    pub comments: String,
    /// The field separator; `None` splits on runs of whitespace.
    pub delimiter: Option<String>,
    /// Fields of fixed widths, in place of a `delimiter`.
    pub widths: Option<Widths>,
    /// Whitespace around fields is dropped.
    pub autostrip: bool,
    /// Lines skipped at the start.
    pub skip_header: usize,
    /// Data rows dropped at the end.
    pub skip_footer: usize,
    /// At most this many rows are read.
    pub max_rows: Option<usize>,
    pub usecols: Option<Vec<isize>>,
    /// Fields that mean "missing", besides empty ones.
    pub missing_values: Vec<String>,
    /// More of them for single columns.
    pub column_missing: Vec<(Column, String)>,
    /// What unreadable fields become; `None` is NumPy's default: NaN for floats, `-1` for
    /// integers, `False` for booleans. A missing field that does read keeps its value.
    pub filling_values: Option<Scalar>,
    /// The same for single columns.
    pub column_filling: Vec<(Column, Element)>,
    /// A field that neither reads nor is missing is an error (NumPy's `loose=False`).
    pub strict: bool,
    /// Rows with another number of fields than the first are left out and named in
    /// [`GenTable::invalid`], not an error (NumPy's `invalid_raise=False`).
    pub skip_invalid: bool,
    /// At least this many axes: 0, 1 or 2.
    pub ndmin: usize,
    pub encoding: Encoding,
    /// The names of the fields of records, one per column (or per column of all, with
    /// `usecols`). With names the result is records, also of a `dtype` without fields.
    pub names: Option<Vec<String>>,
    /// Read the names from the first line with fields after `skip_header`, comment or not
    /// (NumPy's `names=True`).
    pub names_from_header: bool,
    /// Names that get a `_` appended, besides `return`, `file` and `print`.
    pub exclude_names: Vec<String>,
    /// The characters dropped from names; `None` for ``~!@#$%^&*()-=+\|]}[{';: /?.>,<``.
    pub delete_chars: Option<String>,
    /// What spaces in names become.
    pub replace_space: String,
    pub name_case: NameCase,
    /// The names of fields without one, as a `%` format of their number.
    pub default_format: String,
    /// Entries of `usecols` given by field name, by their place in it: the number there is
    /// replaced by the column of the field of that name.
    pub usecol_names: Vec<(usize, String)>,
    /// Converters given by field name, by their place among the converters.
    pub converter_names: Vec<(usize, String)>,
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
            widths: None,
            autostrip: false,
            skip_header: 0,
            skip_footer: 0,
            max_rows: None,
            usecols: None,
            missing_values: Vec::new(),
            column_missing: Vec::new(),
            filling_values: None,
            column_filling: Vec::new(),
            strict: false,
            skip_invalid: false,
            ndmin: 0,
            encoding: Encoding::Utf8,
            names: None,
            names_from_header: false,
            exclude_names: Vec::new(),
            delete_chars: None,
            replace_space: "_".into(),
            name_case: NameCase::Keep,
            default_format: "f%i".into(),
            usecol_names: Vec::new(),
            converter_names: Vec::new(),
            unpack: false,
            text_as_bytes: false,
        }
    }
}

/// What [`genfromtxt_table`] reads.
#[derive(Clone, Debug)]
pub struct GenTable {
    pub array: Array,
    /// Which elements were missing in the text: bools, or records of them.
    pub mask: Array,
    /// The rows left out for their number of fields, as NumPy's message lists them.
    pub invalid: Option<String>,
    /// The number of lines read, less than the text has with `max_rows`.
    pub lines: usize,
}

/// `numpy.genfromtxt` without a mask: like [`loadtxt`](crate::io_text::loadtxt), but empty,
/// missing and unreadable fields take the filling value instead of failing.
///
/// With `dtype: None` each column takes the first of bool, int64, float64 and complex128 that
/// reads all its fields, else the narrowest `U` that holds it, as NumPy's `dtype=None` does.
/// Columns of different types, or `names`, make records; a structured `dtype` reads a text field
/// for each single element of a record. A column of hexadecimal floats, which NumPy reads as
/// `longdouble`, is [`Error::NotImplemented`].
pub fn genfromtxt(r: impl Read, o: &GenFromTxt) -> Result<Array> {
    genfromtxt_with(r, o, &mut [])
}

/// [`genfromtxt`] with `converters`, as in [`loadtxt_with`](crate::io_text::loadtxt_with). They
/// get missing fields too; where one fails with [`Error::InvalidValue`] or [`Error::Value`] the
/// element is the filling value.
pub fn genfromtxt_with(
    r: impl Read,
    o: &GenFromTxt,
    converters: &mut [(Option<isize>, Converter<'_>)],
) -> Result<Array> {
    let mut elements: Vec<(Option<isize>, ElementConverter<'_>)> = converters
        .iter_mut()
        .map(|(column, f)| {
            let f: ElementConverter<'_> = Box::new(move |s| f(s).map(Element::Scalar));
            (*column, f)
        })
        .collect();
    genfromtxt_table(r, o, &mut elements).map(|t| t.array)
}

/// [`genfromtxt_with`] with converters that may also give text, and with the mask of the missing
/// fields. Converters of another type than `dtype` make the result records.
///
/// ```
/// use numers::DType;
/// use numers::io_text::{GenFromTxt, genfromtxt_table};
///
/// let o = GenFromTxt {
///     delimiter: Some(",".into()),
///     missing_values: vec!["n/a".into()],
///     ..Default::default()
/// };
/// let t = genfromtxt_table("1,n/a\n,4".as_bytes(), &o, &mut [])?;
/// assert_eq!(t.mask.astype(DType::U8)?.to_vec::<u8>(), Some(vec![0, 1, 1, 0]));
/// # Ok::<(), numers::Error>(())
/// ```
pub fn genfromtxt_table(
    r: impl Read,
    o: &GenFromTxt,
    converters: &mut [(Option<isize>, ElementConverter<'_>)],
) -> Result<GenTable> {
    if let Some(d @ DType::Swapped(&dtype)) = o.dtype {
        let native = GenFromTxt {
            dtype: Some(dtype),
            ..o.clone()
        };
        let mut t = genfromtxt_table(r, &native, converters)?;
        t.array = t.array.in_order_of(d)?;
        return Ok(t);
    }
    let text = read_text(r, o.encoding)?;
    let table = Table::read(&text, o, converters)?;
    let (array, mask) = match table.dtype {
        Some(dtype) => table.typed(dtype, converters)?,
        None => table.inferred(converters)?,
    };
    let finish = |a: Array| {
        let a = ensure_ndmin(a, o.ndmin)?;
        Ok(match o.unpack && a.dtype().fields().is_none() {
            true => a.t(),
            false => a,
        })
    };
    Ok(GenTable {
        array: finish(array)?,
        mask: finish(mask)?,
        invalid: table.invalid,
        lines: table.lines,
    })
}

/// The fields of a line, as NumPy's `LineSplitter` finds them.
fn split<'a>(line: &'a str, o: &GenFromTxt) -> Vec<&'a str> {
    let mut fields: Vec<&str> = match &o.widths {
        None => match o.delimiter.as_deref().filter(|d| !d.is_empty()) {
            None => line.split_whitespace().collect(),
            Some(d) => {
                let line = line.trim_matches([' ', '\r', '\n']);
                match line.is_empty() {
                    true => Vec::new(),
                    false => line.split(d).collect(),
                }
            }
        },
        Some(_) if line.is_empty() => Vec::new(),
        Some(widths) => {
            // Where each character starts, and the end.
            let mut at: Vec<usize> = line.char_indices().map(|(i, _)| i).collect();
            at.push(line.len());
            let n = at.len() - 1;
            let part = |from: usize, to: usize| &line[at[from.min(n)]..at[to.min(n)]];
            match widths {
                Widths::Every(w) => (0..n)
                    .step_by((*w).max(1))
                    .map(|i| part(i, i.saturating_add(*w)))
                    .collect(),
                Widths::Each(all) => all
                    .iter()
                    .scan(0usize, |from, &w| {
                        let to = from.saturating_add(w);
                        Some(part(std::mem::replace(from, to), to))
                    })
                    .collect(),
            }
        }
    };
    if o.autostrip {
        for f in &mut fields {
            *f = f.trim();
        }
    }
    fields
}

/// Field names as NumPy's `NameValidator` cleans them; `a_1`, `a_2` for the second and third `a`.
fn clean_names(names: &[String], o: &GenFromTxt) -> Result<Vec<String>> {
    let drop = o
        .delete_chars
        .as_deref()
        .unwrap_or("~!@#$%^&*()-=+\\|]}[{';: /?.>,<");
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
    let mut empty = 0;
    names
        .iter()
        .map(|n| {
            let n = match o.name_case {
                NameCase::Keep => n.clone(),
                NameCase::Upper => n.to_uppercase(),
                NameCase::Lower => n.to_lowercase(),
            };
            let n = n.trim();
            let n = match o.replace_space.is_empty() {
                true => n.to_string(),
                false => n.replace(' ', &o.replace_space),
            };
            let mut n: String = n
                .chars()
                .filter(|c| *c != '"' && !drop.contains(*c))
                .collect();
            if n.is_empty() {
                loop {
                    n = format_printf(&o.default_format, &[Scalar::I64(empty)])?;
                    empty += 1;
                    if !names.contains(&n) {
                        break;
                    }
                }
            } else if matches!(n.as_str(), "return" | "file" | "print")
                || o.exclude_names.contains(&n)
            {
                n.push('_');
            }
            Ok(unique(n))
        })
        .collect()
}

/// `dtype` with the fields `names`: its own renamed, or, for a dtype without fields, a field of
/// it for each name.
fn named_dtype(dtype: DType, names: Option<&[String]>, o: &GenFromTxt) -> Result<DType> {
    let Some(layout) = dtype.fields() else {
        let Some(names) = names else {
            return Ok(dtype);
        };
        let fields = names.iter().map(|n| Field::new(n, dtype)).collect();
        return StructLayout::packed(fields, false);
    };
    let mut fields = layout.fields().to_vec();
    let numbered = fields
        .iter()
        .enumerate()
        .all(|(i, f)| f.name == format!("f{i}"));
    let mut own: Vec<String> = match names {
        Some(names) => names.to_vec(),
        None if numbered && o.default_format != "f%i" => Vec::new(),
        None => fields.iter().map(|f| f.name.clone()).collect(),
    };
    own.resize(fields.len(), String::new());
    for (f, n) in fields.iter_mut().zip(clean_names(&own, o)?) {
        f.name = n;
    }
    StructLayout::placed(fields, Some(layout.size()), layout.is_aligned())
}

/// The rows of a text and what the options say of each column.
struct Table<'a> {
    o: &'a GenFromTxt,
    /// The line number and the fields of each row, `skip_footer` still among them.
    rows: Vec<(usize, Vec<&'a str>)>,
    /// How many of `rows` count.
    count: usize,
    width: usize,
    names: Option<Vec<String>>,
    dtype: Option<DType>,
    missing: Vec<Vec<String>>,
    fills: Vec<Option<Element>>,
    /// The converter of each column.
    of: Vec<Option<usize>>,
    invalid: Option<String>,
    lines: usize,
}

impl<'a> Table<'a> {
    fn read(
        text: &'a str,
        o: &'a GenFromTxt,
        converters: &[(Option<isize>, ElementConverter<'_>)],
    ) -> Result<Self> {
        let code = |line: &'a str| match o.comments.is_empty() {
            true => line,
            false => line.split(o.comments.as_str()).next().unwrap_or(""),
        };
        let mut lines = text.lines().enumerate().skip(o.skip_header).peekable();
        // The first line with fields says how many columns there are, and maybe their names.
        let mut names = o.names.clone();
        let mut all = 0;
        if o.names_from_header {
            let mut found = Vec::new();
            for (_, line) in lines.by_ref() {
                let line: String = match line.split_once(o.comments.as_str()) {
                    Some((_, rest)) if !o.comments.is_empty() => rest.replace(&o.comments, ""),
                    _ => line.to_string(),
                };
                found = split(&line, o).iter().map(|s| s.trim().into()).collect();
                if !found.is_empty() {
                    break;
                }
            }
            if found
                .first()
                .is_some_and(|f: &String| o.comments.contains(f.as_str()))
            {
                found.remove(0);
            }
            all = found.len();
            names = Some(found);
        } else {
            while let Some((_, line)) = lines.peek() {
                all = split(code(line), o).len();
                if all > 0 {
                    break;
                }
                lines.next();
            }
        }
        let mut names = names.map(|n| clean_names(&n, o)).transpose()?;

        let mut usecols = o.usecols.clone();
        if let Some(cols) = &mut usecols {
            for (at, name) in &o.usecol_names {
                let i = names.iter().flatten().position(|n| n == name);
                let i = i.ok_or_else(|| Error::Value(format!("'{name}' is not in list")))?;
                cols[*at] = i as isize;
            }
            for c in cols.iter_mut().filter(|c| **c < 0) {
                *c += all as isize;
            }
        }
        // `usecols=[]` is none given, as in NumPy.
        let usecols = usecols.filter(|c| !c.is_empty());
        let width = usecols.as_ref().map_or(all, Vec::len);
        let chosen = |n: usize| -> Result<Vec<usize>> {
            let cols = usecols.iter().flatten();
            cols.map(|&c| {
                usize::try_from(c)
                    .ok()
                    .filter(|&c| c < n)
                    .ok_or_else(|| Error::Index("list index out of range".into()))
            })
            .collect()
        };
        let mut dtype = match o.dtype {
            Some(d) => Some(named_dtype(d, names.as_deref(), o)?),
            None => None,
        };
        let layout = dtype.and_then(|d| d.fields());
        if let Some(l) = layout.filter(|l| usecols.is_some() && l.fields().len() > width) {
            let fields = chosen(l.fields().len())?;
            let fields = fields.iter().map(|&i| l.fields()[i].clone()).collect();
            dtype = Some(StructLayout::packed(fields, false)?);
        } else if let Some(n) = names
            .as_ref()
            .filter(|n| usecols.is_some() && n.len() > width)
        {
            let kept: Vec<String> = chosen(n.len())?.iter().map(|&i| n[i].clone()).collect();
            // A dtype with one field for each column that is read takes their names.
            if let Some(l) = layout.filter(|l| l.fields().len() == width) {
                let mut fields = l.fields().to_vec();
                for (f, n) in fields.iter_mut().zip(&kept) {
                    f.name.clone_from(n);
                }
                dtype = Some(StructLayout::placed(
                    fields,
                    Some(l.size()),
                    l.is_aligned(),
                )?);
            }
            names = Some(kept);
        }
        if let Some(l) = dtype.and_then(|d| d.fields()) {
            names = Some(l.fields().iter().map(|f| f.name.clone()).collect());
        }

        let mut rows = Vec::new();
        let mut bad: Vec<(usize, usize)> = Vec::new();
        let mut read = text.lines().count();
        for (i, line) in lines {
            let fields = split(code(line), o);
            if fields.is_empty() {
                continue;
            }
            let n = fields.len();
            let fields = match &usecols {
                Some(cols) => cols
                    .iter()
                    .map(|&c| usize::try_from(c).ok().and_then(|c| fields.get(c).copied()))
                    .collect(),
                None => Some(fields).filter(|f| f.len() == width),
            };
            match fields {
                Some(f) => rows.push((i + 1, f)),
                None => bad.push((i + 1, n)),
            }
            if o.max_rows == Some(rows.len()) {
                read = i + 1;
                break;
            }
        }
        let mut footer = o.skip_footer;
        if footer > 0 {
            // Bad rows in the footer are no error, and count as part of it.
            let end = (rows.len() + bad.len()).saturating_sub(footer) + o.skip_header;
            let before = bad.len();
            bad.retain(|b| b.0 <= end);
            footer = footer.saturating_sub(before - bad.len());
        }
        let invalid = (!bad.is_empty()).then(|| {
            let mut said = "Some errors were detected !".to_string();
            for (line, n) in &bad {
                said += &format!("\n    Line #{line} (got {n} columns instead of {width})");
            }
            said
        });
        if let Some(said) = invalid.as_ref().filter(|_| !o.skip_invalid) {
            return Err(Error::Value(said.clone()));
        }

        let places = |c: &Column| -> Vec<usize> {
            // A number of the file as one of those read.
            let read = |c: isize| {
                let at = usecols.iter().flatten().position(|&u| u == c);
                at.map_or(c, |i| i as isize)
            };
            let at = match c {
                Column::All => return (0..width).collect(),
                Column::Place(i) => *i as isize,
                Column::At(c) => read(*c),
                Column::Name(name) => match names.iter().flatten().position(|n| n == name) {
                    Some(i) => read(i as isize),
                    None => return Vec::new(),
                },
            };
            let at = if at < 0 { at + width as isize } else { at };
            (0..width).filter(|&i| i as isize == at).collect()
        };
        let mut missing = vec![vec![String::new()]; width];
        for m in &mut missing {
            m.extend(o.missing_values.iter().cloned());
        }
        for (c, m) in &o.column_missing {
            for i in places(c) {
                missing[i].push(m.clone());
            }
        }
        let mut fills = vec![o.filling_values.map(Element::Scalar); width];
        for (c, e) in &o.column_filling {
            for i in places(c) {
                fills[i] = Some(e.clone());
            }
        }
        let mut of = vec![None; width];
        for (i, (column, _)) in converters.iter().enumerate() {
            let named = o.converter_names.iter().find(|n| n.0 == i);
            let at = match (named, column) {
                (Some((_, name)), _) => names.iter().flatten().position(|n| n == name),
                (None, None) => {
                    of.fill(Some(i));
                    continue;
                }
                (None, Some(c)) => match &usecols {
                    Some(cols) => cols.iter().position(|u| u == c),
                    None => {
                        let at = if *c < 0 { c + width as isize } else { *c };
                        let at = usize::try_from(at).ok().filter(|&at| at < width);
                        let gone = || Error::Index("list index out of range".into());
                        Some(at.ok_or_else(gone)?)
                    }
                },
            };
            if let Some(slot) = at.and_then(|at| of.get_mut(at)) {
                *slot = Some(i);
            }
        }
        Ok(Table {
            o,
            count: rows.len().saturating_sub(footer),
            rows,
            width,
            names,
            dtype,
            missing,
            fills,
            of,
            invalid,
            lines: read,
        })
    }

    fn is_missing(&self, column: usize, t: &str) -> bool {
        self.missing[column].iter().any(|m| m == t.trim())
    }

    fn unreadable(t: &str) -> Error {
        Error::Value(format!("Cannot convert string '{t}'"))
    }

    fn shape(&self) -> Vec<usize> {
        table_shape(self.count, self.width, self.o.usecols.as_deref())
    }

    /// The table and its mask for a dtype that is given.
    fn typed(
        &self,
        dtype: DType,
        converters: &mut [(Option<isize>, ElementConverter<'_>)],
    ) -> Result<(Array, Array)> {
        let rows = &self.rows[..self.count];
        let records = dtype.fields().is_some();
        let kinds: Vec<DType> = match records {
            true => leaves(dtype).iter().map(|l| l.1).collect(),
            false => vec![dtype; self.width],
        };
        if let Some((line, fields)) = rows.first().filter(|_| kinds.len() != self.width) {
            return Err(Error::Value(format!(
                "the dtype passed requires {} columns but {} were found at row {line}",
                kinds.len(),
                fields.len()
            )));
        }
        if !records && matches!(dtype, DType::Opaque { .. }) {
            dtype.numeric("reading text files")?;
        }
        if !records && dtype.is_numeric() && self.of.iter().all(Option::is_none) {
            // The usual table: straight to the numbers.
            let mut values = Vec::with_capacity(rows.len() * self.width);
            for (_, fields) in rows {
                for (j, t) in fields.iter().enumerate() {
                    values.push(match parse_token(t, dtype) {
                        Some(v) => v,
                        None => match self.field(j, dtype, t)? {
                            Element::Scalar(v) => store(v, dtype)?,
                            e => parse_token(&e.text()?, dtype).ok_or(Error::InvalidValue)?,
                        },
                    });
                }
            }
            let array = from_scalars(&values, dtype, &self.shape())?;
            return Ok((array, self.plain_mask()?));
        }
        // The dtype of what each converter gives.
        let mut given: Vec<Option<DType>> = vec![None; self.width];
        let mut out = Vec::with_capacity(rows.len());
        for (_, fields) in rows {
            let mut row = Vec::with_capacity(self.width);
            for (j, (t, &d)) in fields.iter().zip(&kinds).enumerate() {
                row.push(match self.of[j] {
                    Some(c) => match converters[c].1(t) {
                        Err(Error::InvalidValue | Error::Value(_)) => {
                            if self.o.strict && !self.is_missing(j, t) {
                                return Err(Self::unreadable(t));
                            }
                            self.fill(j, d)
                        }
                        e => {
                            let e = e?;
                            given[j].get_or_insert(e.dtype());
                            e
                        }
                    },
                    None => self.field(j, d, t)?,
                });
            }
            out.push(row);
        }
        let text = |d: DType| match d {
            DType::Str(_) => DType::Str(0),
            DType::Bytes(_) => DType::Bytes(0),
            d => d,
        };
        // Converters of other types make records, a field for each column.
        let other = |g: &Option<DType>| g.is_some_and(|g| text(g) != text(dtype));
        if !records && given.iter().any(other) {
            let fields = (0..self.width)
                .map(|j| {
                    let d = given[j].unwrap_or(dtype);
                    Ok(Field::new("", widened(d, out.iter().map(|r| &r[j]))?))
                })
                .collect::<Result<Vec<_>>>()?;
            if let [one] = &fields[..] {
                let array = plain(out.concat(), one.dtype, &self.shape())?;
                return Ok((array, self.plain_mask()?));
            }
            let dtype = StructLayout::packed(fields, false)?;
            let mask = self.record_mask(dtype, &out, converters)?;
            return Ok((from_leaves(dtype, &out)?, mask));
        }
        if !records {
            let array = plain(out.concat(), dtype, &self.shape())?;
            return Ok((array, self.plain_mask()?));
        }
        let mask = self.record_mask(dtype, &out, converters)?;
        Ok((from_leaves(dtype, &out)?, mask))
    }

    /// The field `t` of a column as an element of `d`.
    fn field(&self, column: usize, d: DType, t: &str) -> Result<Element> {
        if d.is_time() {
            let t = t.trim();
            let t = if self.is_missing(column, t) { "NaT" } else { t };
            return Ok(Element::Str(t.to_string()));
        }
        if !d.is_numeric() {
            return Ok(Element::Str(t.to_string()));
        }
        match parse_token(t, d) {
            Some(v) => Ok(Element::Scalar(v)),
            None if self.o.strict && !self.is_missing(column, t) => Err(Self::unreadable(t)),
            None => Ok(self.fill(column, d)),
        }
    }

    /// What a field of a column of `d` that does not read becomes.
    fn fill(&self, column: usize, d: DType) -> Element {
        if let Some(e) = &self.fills[column] {
            return e.clone();
        }
        match d {
            DType::Bool => Element::Scalar(Scalar::Bool(false)),
            _ if d.is_float() || d.is_complex() => Element::Scalar(Scalar::F64(f64::NAN)),
            _ if d.is_numeric() => Element::Scalar(Scalar::I64(-1)),
            _ if d.is_time() => Element::Str("NaT".into()),
            _ => Element::Str("???".into()),
        }
    }

    /// Which fields of the rows that count are missing.
    fn masks(&self) -> Vec<Vec<Element>> {
        let row = |(_, fields): &(usize, Vec<&str>)| {
            let of = |(j, t): (usize, &&str)| Element::Scalar(Scalar::Bool(self.is_missing(j, t)));
            fields.iter().enumerate().map(of).collect()
        };
        self.rows[..self.count].iter().map(row).collect()
    }

    fn plain_mask(&self) -> Result<Array> {
        let row = |(_, fields): &(usize, Vec<&str>)| -> Vec<RawBool> {
            let of = |(j, t): (usize, &&str)| self.is_missing(j, t).into();
            fields.iter().enumerate().map(of).collect()
        };
        let mask = self.rows[..self.count].iter().flat_map(row).collect();
        Array::from_vec(mask, &self.shape())
    }

    /// The mask of the records `out`: NumPy also masks what equals a value for "missing" as its
    /// column reads it.
    fn record_mask(
        &self,
        dtype: DType,
        out: &[Vec<Element>],
        converters: &mut [(Option<isize>, ElementConverter<'_>)],
    ) -> Result<Array> {
        let mut masks = self.masks();
        let columns = leaves(dtype);
        for (j, &(_, d)) in columns.iter().enumerate().filter(|_| !out.is_empty()) {
            for m in self.missing[j].iter().filter(|m| !m.is_empty()) {
                let value = match self.of[j] {
                    Some(c) => converters[c].1(m).unwrap_or_else(|_| self.fill(j, d)),
                    None => self.field(j, d, m)?,
                };
                for (mask, row) in masks.iter_mut().zip(out) {
                    if same(&row[j], &value) {
                        mask[j] = Element::Scalar(Scalar::Bool(true));
                    }
                }
            }
        }
        from_leaves(crate::structured::mask_dtype(dtype)?, &masks)
    }

    /// The table and its mask for `dtype: None`, on all rows: NumPy reads the type off the rows
    /// that `skip_footer` drops too. A column's kind is the first that reads each of its fields or
    /// finds it missing; a converter's is that of what it gives for the first row, or of the
    /// filling value. Only columns that NumPy marks as checked set the dtype: a bool column with a
    /// missing field does not, nor does a converter's that failed on one.
    fn inferred(
        &self,
        converters: &mut [(Option<isize>, ElementConverter<'_>)],
    ) -> Result<(Array, Array)> {
        if self.rows.is_empty() {
            let empty = || Array::zeros(StructLayout::packed(Vec::new(), false)?, &[0], Order::C);
            return Ok((empty()?, empty()?));
        }
        let mut columns: Vec<(DType, bool, Vec<Element>)> = Vec::with_capacity(self.width);
        for j in 0..self.width {
            columns.push(match self.of[j] {
                Some(c) => self.converted(j, &mut converters[c].1)?,
                None => self.guessed(j)?,
            });
        }
        // Byte strings, if all text can be: NumPy's `encoding="bytes"`.
        let is_text = |d: &DType| matches!(d, DType::Str(_));
        let latin1 = |c: &(DType, bool, Vec<Element>)| {
            !is_text(&c.0)
                || c.2.iter().all(
                    |e| matches!(e, Element::Str(s) if s.chars().all(|c| u8::try_from(c).is_ok())),
                )
        };
        if self.o.text_as_bytes && columns.iter().all(latin1) {
            for c in columns.iter_mut().filter(|c| is_text(&c.0)) {
                c.0 = DType::Bytes(0);
                for e in &mut c.2 {
                    if let Element::Str(s) = e {
                        *e = Element::Bytes(s.chars().map(|c| c as u8).collect());
                    }
                }
            }
        }
        for c in &mut columns {
            c.2.truncate(self.count);
        }
        let mut kinds: Vec<DType> = columns.iter().filter(|c| c.1).map(|c| c.0).collect();
        kinds.dedup();
        let row = |i: usize| columns.iter().map(move |c| c.2[i].clone());
        if let ([d], None) = (&kinds[..], &self.names) {
            let items = (0..self.count).flat_map(row).collect();
            return Ok((plain(items, *d, &self.shape())?, self.plain_mask()?));
        }
        let mut fields = Vec::with_capacity(self.width);
        for (j, c) in columns.iter().enumerate() {
            let name = match self.names.as_ref().map(|n| n.get(j)) {
                Some(name) => name.cloned().unwrap_or_default(),
                None => format_printf(&self.o.default_format, &[Scalar::I64(j as i64)])?,
            };
            fields.push(Field::new(&name, widened(c.0, c.2.iter())?));
        }
        let dtype = StructLayout::packed(fields, false)?;
        let out: Vec<Vec<Element>> = (0..self.count).map(|i| row(i).collect()).collect();
        let mask = self.record_mask(dtype, &out, converters)?;
        Ok((from_leaves(dtype, &out)?, mask))
    }

    /// The dtype, whether it counts, and the elements of a column with a converter.
    fn converted(
        &self,
        j: usize,
        f: &mut ElementConverter<'_>,
    ) -> Result<(DType, bool, Vec<Element>)> {
        let first = match f(self.rows[0].1[j]) {
            Err(Error::InvalidValue | Error::Value(_)) => {
                return Err(Error::NotImplemented(
                    "genfromtxt(dtype=None) with a converter that fails on the first row: NumPy \
                     returns a structured array of text there, which numers does not make",
                ));
            }
            v => v?,
        };
        let kind = match self.fills[j].as_ref().unwrap_or(&first).dtype() {
            DType::Str(_) => DType::Str(0),
            DType::Bytes(_) => DType::Bytes(0),
            d => d,
        };
        let fill = self.fills[j].clone();
        let fill = fill.unwrap_or(Element::Scalar(Scalar::Bool(false)));
        let (mut checked, mut values) = (true, Vec::with_capacity(self.rows.len()));
        for (k, (_, fields)) in self.rows.iter().enumerate() {
            let t = fields[j];
            values.push(match f(t) {
                Err(Error::InvalidValue | Error::Value(_)) if self.is_missing(j, t) => {
                    checked = false;
                    fill.clone()
                }
                Err(Error::InvalidValue | Error::Value(_)) => {
                    return Err(Error::Value(format!(
                        "Converter #{j} is locked and cannot be upgraded: (occurred line #{} for \
                         value '{t}')",
                        k + 1 + self.o.skip_header
                    )));
                }
                v => v?,
            });
        }
        Ok((kind, checked, values))
    }

    /// The dtype, whether it counts, and the elements of a column without a converter.
    fn guessed(&self, j: usize) -> Result<(DType, bool, Vec<Element>)> {
        let column = || self.rows.iter().map(|r| r.1[j]);
        let reads = |g: &Guess| column().all(|t| g.read(t).is_some() || self.is_missing(j, t));
        let guess = [Guess::Bool, Guess::Int, Guess::Float, Guess::Complex]
            .into_iter()
            .find(reads);
        let Some(guess) = guess else {
            if column().all(|t| hex_float(t.trim()) || self.is_missing(j, t)) {
                return Err(Error::NotImplemented(
                    "genfromtxt(dtype=None) of a column of hexadecimal floats, which NumPy reads \
                     as longdouble",
                ));
            }
            let values = column().map(|t| Element::Str(t.to_string())).collect();
            return Ok((DType::Str(0), true, values));
        };
        let fill = self.fills[j].clone();
        let fill = fill.unwrap_or(Element::Scalar(guess.missing()));
        let mut checked = true;
        let values = column()
            .map(|t| match guess.read(t) {
                Some(v) => Element::Scalar(v),
                None => {
                    checked &= guess != Guess::Bool;
                    fill.clone()
                }
            })
            .collect();
        Ok((guess.dtype(), checked, values))
    }
}

/// `d`, or the narrowest text dtype that holds the `values` if `d` is one.
fn widened<'e>(d: DType, values: impl Iterator<Item = &'e Element>) -> Result<DType> {
    let bytes = match d {
        DType::Str(_) => false,
        DType::Bytes(_) => true,
        d => return Ok(d),
    };
    let mut widest = 1;
    for e in values {
        widest = widest.max(match e {
            Element::Str(s) => s.chars().count(),
            Element::Bytes(b) => b.len(),
            e => e.text()?.chars().count(),
        });
    }
    let n = u32::try_from(widest).map_err(|_| Error::Overflow)?;
    Ok(if bytes {
        DType::Bytes(n)
    } else {
        DType::Str(n)
    })
}

/// Whether two elements of a column are equal, numbers by value.
fn same(a: &Element, b: &Element) -> bool {
    match (a, b) {
        (Element::Scalar(a), Element::Scalar(b)) => match (a.to_f64(), b.to_f64()) {
            (Some(a), Some(b)) => a == b,
            _ => a == b,
        },
        _ => a == b,
    }
}

/// An array of `shape` of a dtype without fields.
fn plain(items: Vec<Element>, dtype: DType, shape: &[usize]) -> Result<Array> {
    if !dtype.is_numeric() {
        return text_table(items, dtype, shape);
    }
    let values = items
        .iter()
        .map(|e| match e {
            Element::Scalar(v) => store(*v, dtype),
            e => parse_token(&e.text()?, dtype)
                .ok_or_else(|| Error::Value(format!("could not convert string to {dtype}: {e:?}"))),
        })
        .collect::<Result<Vec<_>>>()?;
    from_scalars(&values, dtype, shape)
}

/// The kinds of numbers a `dtype=None` column of [`genfromtxt`] tries, in NumPy's order.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Guess {
    Bool,
    Int,
    Float,
    Complex,
}

impl Guess {
    fn dtype(self) -> DType {
        match self {
            Guess::Bool => DType::Bool,
            Guess::Int => DType::I64,
            Guess::Float => DType::F64,
            Guess::Complex => DType::C128,
        }
    }

    /// NumPy's default for a missing field of this kind.
    fn missing(self) -> Scalar {
        match self {
            Guess::Int => Scalar::I64(-1),
            Guess::Float => Scalar::F64(f64::NAN),
            Guess::Complex => Scalar::C128(Complex::new(f64::NAN, 0.0)),
            Guess::Bool => Scalar::Bool(false),
        }
    }

    /// `t` read as Python's `str2bool`, `int`, `float` or `complex` reads it.
    fn read(self, t: &str) -> Option<Scalar> {
        match self {
            Guess::Bool if t.eq_ignore_ascii_case("true") => Some(Scalar::Bool(true)),
            Guess::Bool if t.eq_ignore_ascii_case("false") => Some(Scalar::Bool(false)),
            Guess::Bool => None,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_names_get_numbers() {
        let names = ["a", "a", "a_1", "b", "a"].map(String::from);
        assert_eq!(
            clean_names(&names, &GenFromTxt::default()).unwrap(),
            ["a", "a_1", "a_1_1", "b", "a_2"]
        );
    }
}
