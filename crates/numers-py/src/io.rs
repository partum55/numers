//! I/O: `.npy`/`.npz`, text (`loadtxt`, `genfromtxt`, `savetxt`, `fromstring`) and binary
//! (`frombuffer`, `fromfile`). Python opens the files and passes their bytes; the formats are core.
#![forbid(unsafe_code)]

use std::io::Cursor;

use std::sync::Mutex;

use pyo3::exceptions::{PyMemoryError, PyOSError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyString, PyTuple};

use numers::io::FileKind;
use numers::io_text::{
    self, Column, ElementConverter, Encoding, Fmt, GenFromTxt, LoadTxt, NameCase, SaveTxt, Widths,
};
use numers::{Array, DType, Element, Error, Order, io_binary, io_npz};

use crate::array::PyArray;
use crate::convert::{like_call, other_like, sized, to_array, to_array_kept};
use crate::dtype::{array_dtype, to_dtype};
use crate::error::{guard, guard_view};
use crate::scalar::{coerce, element_of, infer};

type Obj<'py> = Bound<'py, PyAny>;

fn new(py: Python<'_>, a: Array) -> PyResult<Py<PyAny>> {
    Ok(Py::new(py, PyArray::new(a))?.into_any())
}

fn dtype_or_f64(d: Option<&Obj<'_>>) -> PyResult<DType> {
    d.filter(|d| !d.is_none()).map_or(Ok(DType::F64), to_dtype)
}

/// [`dtype_or_f64`] with the shape of a subarray dtype, whose axes the array takes after its own,
/// and the number of elements that shape holds.
fn item_dtype(d: Option<&Obj<'_>>) -> PyResult<(DType, Vec<usize>, usize)> {
    let mut shape = Vec::new();
    let d = array_dtype(d.filter(|d| !d.is_none()), &mut shape)?;
    let count = shape.iter().product();
    Ok((d, shape, count))
}

/// The 1-d `a`, the elements of whole subarrays of `shape`, with the axes of those.
fn grouped(a: Array, count: usize, shape: &[usize]) -> PyResult<Array> {
    if shape.is_empty() {
        return Ok(a);
    }
    let full = [&[a.len() / count.max(1)], shape].concat();
    a.reshape(&full)
        .ok_or_else(|| PyValueError::new_err("cannot reshape into the subarray dtype"))
}

fn encoding(e: Option<&str>) -> PyResult<Encoding> {
    match e.map(str::to_ascii_lowercase).as_deref() {
        None | Some("utf-8" | "utf8" | "bytes") => Ok(Encoding::Utf8),
        Some("latin1" | "latin-1" | "iso-8859-1") => Ok(Encoding::Latin1),
        Some(o) => Err(PyValueError::new_err(format!(
            "numers: encoding {o:?} is not supported (utf-8, latin1)"
        ))),
    }
}

fn count(c: i64) -> Option<usize> {
    usize::try_from(c).ok()
}

/// `"npy"`, `"npz"` or `"pickle"`: what a file that starts with `start` holds.
#[pyfunction]
pub fn _file_kind(start: &[u8]) -> &'static str {
    match numers::io::file_kind(start) {
        FileKind::Npy => "npy",
        FileKind::Npz => "npz",
        FileKind::Other => "pickle",
    }
}

/// How many bytes of elements follow the header `head` of a `.npy` file.
#[pyfunction]
pub fn _npy_data_len(head: &[u8]) -> PyResult<usize> {
    numers::io::npy_data_len(&mut Cursor::new(head))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
pub fn _load_npy(py: Python<'_>, data: &[u8]) -> PyResult<Py<PyAny>> {
    let a = numers::read_npy(&mut Cursor::new(data))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    new(py, a)
}

#[pyfunction]
pub fn _save_npy<'py>(py: Python<'py>, arr: &Obj<'py>) -> PyResult<Bound<'py, PyBytes>> {
    let a = to_array_kept(arr, None)?.0;
    guard(py, "save", || numers::io::check_npy(a.dtype()))?;
    let mut out = Vec::new();
    numers::write_npy(&mut out, &a).map_err(|e| match e.kind() {
        std::io::ErrorKind::OutOfMemory => PyMemoryError::new_err(e.to_string()),
        _ => PyOSError::new_err(e.to_string()),
    })?;
    Ok(PyBytes::new(py, &out))
}

/// The arrays of a `.npz` archive, as `[(name, array), ...]` in archive order.
#[pyfunction]
pub fn _load_npz<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyList>> {
    // An entry that is no array stays bytes.
    let all = guard(py, "load", || {
        let mut z = io_npz::NpzReader::new(Cursor::new(data))?;
        z.entry_names()
            .into_iter()
            .map(|file| {
                let bytes = z.bytes(&file)?;
                let name = file.strip_suffix(".npy").map(str::to_string);
                if name.is_none() && !bytes.starts_with(b"\x93NUMPY") {
                    return Ok((file, Err(bytes)));
                }
                let a = z.get(&file)?;
                Ok((name.unwrap_or(file), Ok(a)))
            })
            .collect::<numers::Result<Vec<_>>>()
    })?;
    let items = all
        .into_iter()
        .map(|(n, a)| match a {
            Ok(a) => Ok((n, new(py, a)?)),
            Err(b) => Ok((n, PyBytes::new(py, &b).into_any().unbind())),
        })
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, items)
}

#[pyfunction]
pub fn _savez<'py>(
    py: Python<'py>,
    arrays: Vec<(String, Bound<'py, PyAny>)>,
    compressed: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let held = arrays
        .iter()
        .map(|(n, a)| Ok((n.as_str(), to_array_kept(a, None)?.0)))
        .collect::<PyResult<Vec<_>>>()?;
    let refs: Vec<(&str, &Array)> = held.iter().map(|(n, a)| (*n, a)).collect();
    let mut out = Vec::new();
    guard(py, "savez", || {
        for (_, a) in &refs {
            numers::io::check_npy(a.dtype())?;
        }
        if compressed {
            io_npz::savez_compressed(&mut out, &refs)
        } else {
            io_npz::savez(&mut out, &refs)
        }
    })?;
    Ok(PyBytes::new(py, &out))
}

/// The first exception that a Python converter raised, which the core does not see.
type Raised = Mutex<Option<PyErr>>;

/// `converters=`: a dict of callables by column, or one for every column. They get the field as `str`,
/// or as `bytes` with `encoding='bytes'`. With `any_type`, for `genfromtxt`, they may give any element,
/// and a `ValueError` of theirs is a field that does not read. For a dtype that is not numeric they
/// give any element too.
fn converters<'a>(
    obj: Option<&Obj<'_>>,
    dtype: Option<DType>,
    bytes: bool,
    any_type: bool,
    raised: &'a Raised,
) -> PyResult<Vec<(Option<isize>, ElementConverter<'a>)>> {
    let Some(obj) = obj.filter(|o| !o.is_none()) else {
        return Ok(Vec::new());
    };
    let converter = |f: Bound<'_, PyAny>| -> ElementConverter<'a> {
        let f = f.unbind();
        let call = move |py: Python<'_>, s: &str| -> PyResult<Element> {
            let r = if bytes {
                let latin1: Vec<u8> = s.chars().map(|c| c as u8).collect();
                f.bind(py).call1((PyBytes::new(py, &latin1),))?
            } else {
                f.bind(py).call1((s,))?
            };
            if any_type {
                if let (true, Some(d)) = (r.is_none(), dtype.filter(|d| d.is_numeric())) {
                    let nan = f64::NAN.into_pyobject(py)?.into_any();
                    return coerce(&nan, d).map(Element::Scalar);
                }
                return match infer(&r)? {
                    Some(v) => Ok(Element::Scalar(v)),
                    None => element_of(&r)?.ok_or_else(|| {
                        PyTypeError::new_err("a converter gave a value that no element can hold")
                    }),
                };
            }
            if dtype.is_some_and(|d| !d.is_numeric()) {
                return element_of(&r)?.ok_or_else(|| {
                    PyTypeError::new_err("a converter gave a value that no element can hold")
                });
            }
            let dtype = dtype.unwrap_or(DType::F64);
            if r.is_none() && (dtype.is_float() || dtype.is_complex()) {
                return coerce(&f64::NAN.into_pyobject(py)?.into_any(), dtype).map(Element::Scalar);
            }
            coerce(&r, dtype).map(Element::Scalar)
        };
        Box::new(move |s| {
            Python::attach(|py| call(py, s)).map_err(|e| {
                if Python::attach(|py| any_type && e.is_instance_of::<PyValueError>(py)) {
                    return Error::InvalidValue;
                }
                raised.lock().expect("no panic with it").get_or_insert(e);
                Error::Type("a converter failed".into())
            })
        })
    };
    let not_callable = |k: &Obj<'_>| {
        PyTypeError::new_err(format!(
            "values of the converters dictionary must be callable, but the value associated with key \
             {} is not",
            crate::error::repr(k)
        ))
    };
    if let Ok(d) = obj.cast::<PyDict>() {
        return d
            .iter()
            .map(|(k, f)| {
                // `genfromtxt` takes names too, which its caller looks up.
                let named = any_type && k.is_instance_of::<PyString>();
                let column = if named { Ok(0) } else { k.extract::<isize>() };
                let column = column.map_err(|_| {
                    PyTypeError::new_err(format!(
                        "keys of the converters dictionary must be integers; got {}",
                        crate::error::repr(&k)
                    ))
                })?;
                if !f.is_callable() {
                    return Err(not_callable(&k));
                }
                Ok((Some(column), converter(f)))
            })
            .collect();
    }
    if !obj.is_callable() {
        return Err(PyTypeError::new_err(
            "converters must be a dictionary mapping columns to converter functions or a single \
             callable.",
        ));
    }
    Ok(vec![(None, converter(obj.clone()))])
}

/// NumPy's checks of the counts of `loadtxt`, before the file is opened.
#[pyfunction]
pub fn _loadtxt_counts(
    py: Python<'_>,
    ndmin: &Obj<'_>,
    skiprows: &Obj<'_>,
    max_rows: Option<&Obj<'_>>,
) -> PyResult<()> {
    let count = |n: &Obj<'_>| {
        n.extract::<i64>()
            .map_err(|_| PyTypeError::new_err("argument must be an integer"))
    };
    // What is no number is as wrong for `ndmin` as a number out of range.
    let ndmin = ndmin
        .extract::<i64>()
        .map_err(|_| PyValueError::new_err(format!("Illegal value of ndmin keyword: {ndmin}")))?;
    let skiprows = count(skiprows)?;
    let max_rows = max_rows.filter(|n| !n.is_none()).map(count).transpose()?;
    guard(py, "loadtxt", || {
        io_text::check_loadtxt_counts(ndmin, skiprows, max_rows)
    })
}

#[pyfunction]
#[pyo3(signature = (data, dtype, comments, delimiter, skiprows, usecols, unpack, ndmin, encoding_name, max_rows, quotechar, convert))]
#[allow(clippy::too_many_arguments)]
pub fn _loadtxt(
    py: Python<'_>,
    data: &[u8],
    dtype: Option<&Obj<'_>>,
    #[pyo3(from_py_with = sized)] comments: Vec<String>,
    delimiter: Option<String>,
    skiprows: usize,
    #[pyo3(from_py_with = sized)] usecols: Option<Vec<isize>>,
    unpack: bool,
    ndmin: usize,
    encoding_name: Option<&str>,
    max_rows: Option<usize>,
    quotechar: Option<&Obj<'_>>,
    convert: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let quotechar = match quotechar.filter(|q| !q.is_none()) {
        None => None,
        Some(q) => Some(q.extract::<char>().map_err(|_| {
            PyTypeError::new_err(format!(
                "Text reading control character must be a single unicode character or None; but \
                 got: {}",
                crate::error::repr(q)
            ))
        })?),
    };
    let o = LoadTxt {
        dtype: dtype_or_f64(dtype)?,
        comments,
        delimiter,
        skiprows,
        usecols,
        unpack,
        ndmin,
        encoding: encoding(encoding_name)?,
        max_rows,
        quotechar,
    };
    let raised = Raised::default();
    let mut with = converters(
        convert,
        Some(o.dtype),
        encoding_name == Some("bytes"),
        false,
        &raised,
    )?;
    let r = guard(py, "loadtxt", || {
        io_text::loadtxt_elements(data, &o, &mut with)
    });
    drop(with);
    let r = r.map_err(|e| {
        let e = as_value_error(e);
        e.set_cause(py, raised.into_inner().expect("no panic with it"));
        e
    })?;
    new(py, r)
}

/// How many rows of a table `data` holds, for `loadtxt` to read no more of a file than it needs.
#[pyfunction]
pub fn _loadtxt_rows(
    py: Python<'_>,
    data: &[u8],
    #[pyo3(from_py_with = sized)] comments: Vec<String>,
    delimiter: Option<String>,
    skiprows: usize,
    encoding_name: Option<&str>,
) -> PyResult<usize> {
    let o = LoadTxt {
        comments,
        delimiter,
        skiprows,
        encoding: encoding(encoding_name)?,
        ..LoadTxt::default()
    };
    guard(py, "loadtxt", || io_text::count_rows(data, &o))
}

/// Text parse failures are `ValueError`s in NumPy, not `OSError`s.
fn as_value_error(e: PyErr) -> PyErr {
    Python::attach(|py| {
        if e.is_instance_of::<PyOSError>(py) {
            PyValueError::new_err(e.value(py).to_string())
        } else {
            e
        }
    })
}

/// A column of `genfromtxt` that Python names: by field, by number, or (`None`) all.
fn column_of(key: &Bound<'_, PyAny>) -> PyResult<Column> {
    Ok(match key.cast::<PyString>() {
        _ if key.is_none() => Column::All,
        Ok(name) => Column::Name(name.to_str()?.to_string()),
        Err(_) => Column::At(key.extract()?),
    })
}

/// The array, the mask of missing fields, the message about rows left out, and the number of lines read.
type Table = (Py<PyAny>, Py<PyAny>, Option<String>, usize);

/// `genfromtxt`, its options in a dict.
#[pyfunction]
pub fn _genfromtxt(
    py: Python<'_>,
    data: &[u8],
    dtype: Option<&Obj<'_>>,
    convert: Option<&Obj<'_>>,
    options: &Bound<'_, PyDict>,
) -> PyResult<Table> {
    let get = |key: &str| -> PyResult<Option<Bound<'_, PyAny>>> {
        Ok(options.get_item(key)?.filter(|v| !v.is_none()))
    };
    let count = |key: &str| get(key)?.map_or(Ok(0), |v| v.extract::<usize>());
    let flag = |key: &str| get(key)?.map_or(Ok(false), |v| v.is_truthy());
    let text = |key: &str| get(key)?.map(|v| v.extract::<String>()).transpose();
    // `True` reads them from the file; a string has them between commas.
    let names = get("names")?;
    let from_header = names.as_ref().is_some_and(|n| {
        n.is_instance_of::<pyo3::types::PyBool>() && n.is_truthy().unwrap_or(false)
    });
    let names = match names.filter(|n| !n.is_instance_of::<pyo3::types::PyBool>()) {
        None => None,
        Some(n) => Some(match n.cast::<PyString>() {
            Ok(s) => s.to_str()?.split(',').map(str::to_string).collect(),
            Err(_) => sized(&n)?,
        }),
    };
    let delimiter = get("delimiter")?;
    let (mut separator, mut widths) = (None, None);
    if let Some(d) = delimiter {
        if let Ok(s) = d.cast::<PyString>() {
            separator = Some(s.to_str()?.to_string());
        } else if let Ok(n) = d.extract::<usize>() {
            widths = (n > 0).then_some(Widths::Every(n));
        } else {
            widths = Some(Widths::Each(
                d.try_iter()?
                    .map(|w| w?.extract())
                    .collect::<PyResult<_>>()?,
            ));
        }
    }
    // Columns by number, or by the name of their field.
    let mut usecol_names = Vec::new();
    let usecols = match get("usecols")? {
        None => None,
        Some(cols) => Some(
            cols.try_iter()?
                .enumerate()
                .map(|(i, c)| {
                    let c = c?;
                    if let Ok(s) = c.cast::<PyString>() {
                        usecol_names.push((i, s.to_str()?.trim().to_string()));
                        return Ok(0);
                    }
                    c.extract::<isize>()
                })
                .collect::<PyResult<Vec<isize>>>()?,
        ),
    };
    // Pairs of a column and a value: those of a dict, or by place.
    let pairs = |key: &str| -> PyResult<Vec<(Column, Bound<'_, PyAny>)>> {
        let Some(v) = get(key)? else {
            return Ok(Vec::new());
        };
        if let Ok(d) = v.cast::<PyDict>() {
            return d.iter().map(|(k, v)| Ok((column_of(&k)?, v))).collect();
        }
        if v.is_instance_of::<PyList>() || v.is_instance_of::<PyTuple>() {
            let items = v.try_iter()?.enumerate();
            return items.map(|(i, v)| Ok((Column::Place(i), v?))).collect();
        }
        Ok(vec![(Column::All, v)])
    };
    let mut column_missing = Vec::new();
    for (column, v) in pairs("missing_values")? {
        if v.is_instance_of::<PyList>() || v.is_instance_of::<PyTuple>() {
            for m in v.try_iter()? {
                column_missing.push((column.clone(), m?.str()?.to_string()));
            }
        } else {
            column_missing.push((column, v.str()?.to_string()));
        }
    }
    let mut column_filling = Vec::new();
    for (column, v) in pairs("filling_values")?
        .into_iter()
        .filter(|p| !p.1.is_none())
    {
        let e = match infer(&v)? {
            Some(s) => Some(Element::Scalar(s)),
            None => element_of(&v)?,
        };
        let e = e.ok_or_else(|| PyTypeError::new_err("filling_values must be elements"))?;
        column_filling.push((column, e));
    }
    let mut converter_names = Vec::new();
    if let Some(d) = convert.and_then(|c| c.cast::<PyDict>().ok()) {
        for (i, k) in d.keys().iter().enumerate() {
            if let Ok(s) = k.cast::<PyString>() {
                converter_names.push((i, s.to_str()?.to_string()));
            }
        }
    }
    let name_case = match get("case_sensitive")? {
        None => NameCase::Keep,
        Some(c) => match c.cast::<PyString>() {
            Ok(s) if s.to_str()?.starts_with('u') => NameCase::Upper,
            Ok(s) if s.to_str()?.starts_with('l') => NameCase::Lower,
            Ok(_) => {
                return Err(PyValueError::new_err(format!(
                    "unrecognized case_sensitive value {c}."
                )));
            }
            Err(_) if c.is_truthy()? => NameCase::Keep,
            Err(_) => NameCase::Upper,
        },
    };
    let encoding_name = text("encoding")?;
    let o = GenFromTxt {
        dtype: dtype.filter(|d| !d.is_none()).map(to_dtype).transpose()?,
        comments: text("comments")?.unwrap_or_default(),
        delimiter: separator,
        widths,
        autostrip: flag("autostrip")?,
        skip_header: count("skip_header")?,
        skip_footer: count("skip_footer")?,
        max_rows: get("max_rows")?.map(|n| n.extract()).transpose()?,
        usecols,
        column_missing,
        column_filling,
        strict: !flag("loose")?,
        skip_invalid: !flag("invalid_raise")?,
        ndmin: count("ndmin")?,
        encoding: encoding(encoding_name.as_deref())?,
        names,
        names_from_header: from_header,
        exclude_names: get("excludelist")?.map_or(Ok(Vec::new()), |v| sized(&v))?,
        delete_chars: text("deletechars")?,
        replace_space: text("replace_space")?.unwrap_or_default(),
        name_case,
        default_format: text("defaultfmt")?.unwrap_or_else(|| "f%i".into()),
        usecol_names,
        converter_names,
        unpack: flag("unpack")?,
        text_as_bytes: encoding_name.as_deref() == Some("bytes"),
        ..GenFromTxt::default()
    };
    let raised = Raised::default();
    let bytes = o.text_as_bytes;
    let mut with = converters(convert, o.dtype, bytes, true, &raised)?;
    let r = guard(py, "genfromtxt", || {
        io_text::genfromtxt_table(data, &o, &mut with)
    });
    drop(with);
    if let Some(e) = raised.into_inner().expect("no panic with it") {
        return Err(e);
    }
    let t = r.map_err(as_value_error)?;
    let text = |d: DType| matches!(d, DType::Str(_) | DType::Bytes(_));
    let d = t.array.dtype();
    let any_text = match d.fields() {
        Some(l) => l.fields().iter().any(|f| text(f.dtype)),
        None => text(d),
    };
    if bytes && o.dtype.is_none() && any_text {
        let category = py
            .import("numers.exceptions")?
            .getattr("VisibleDeprecationWarning")?;
        let msg = c"Reading unicode strings without specifying the encoding argument is \
                    deprecated. Set the encoding, use None for the system default.";
        PyErr::warn(py, &category, msg, 2)?;
    }
    Ok((new(py, t.array)?, new(py, t.mask)?, t.invalid, t.lines))
}

#[pyfunction]
#[pyo3(signature = (x, fmt, delimiter, newline, header, footer, comments))]
#[allow(clippy::too_many_arguments)]
pub fn _savetxt<'py>(
    py: Python<'py>,
    x: &Obj<'py>,
    fmt: &Obj<'py>,
    delimiter: String,
    newline: String,
    header: String,
    footer: String,
    comments: String,
) -> PyResult<Bound<'py, PyBytes>> {
    let a = to_array(x, None)?.0;
    let fmt = match fmt.cast::<PyString>() {
        Ok(s) => Fmt::Str(s.to_string()),
        Err(_) => Fmt::Columns(sized(fmt)?),
    };
    let o = SaveTxt {
        fmt,
        delimiter,
        newline,
        header,
        footer,
        comments,
    };
    let mut out = Vec::new();
    guard(py, "savetxt", || io_text::savetxt(&mut out, &a, &o)).map_err(as_value_error)?;
    Ok(PyBytes::new(py, &out))
}

/// A 1-D array of the numbers in a string.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.fromstring.html
#[pyfunction]
#[pyo3(signature = (string, dtype=None, count=-1, sep=" ", *, like=None))]
pub fn fromstring(
    py: Python<'_>,
    string: &Obj<'_>,
    dtype: Option<&Obj<'_>>,
    count: i64,
    sep: &str,
    like: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    if let Some(like) = other_like(like) {
        let kw = PyDict::new(py);
        kw.set_item("dtype", dtype)?;
        kw.set_item("count", (count != -1).then_some(count))?;
        kw.set_item("sep", (sep != " ").then_some(sep))?;
        return like_call("fromstring", like, (string,), &kw);
    }
    let string = match string.cast::<PyBytes>() {
        Ok(b) => String::from_utf8_lossy(b.as_bytes()).into_owned(),
        Err(_) => string.extract::<String>()?,
    };
    if sep.is_empty() {
        return Err(PyValueError::new_err(
            "The binary mode of fromstring is removed, use frombuffer instead",
        ));
    }
    let (d, shape, _) = item_dtype(dtype)?;
    if !shape.is_empty() {
        return Err(PyValueError::new_err(
            "don't know how to read character strings with that array type",
        ));
    }
    new(
        py,
        guard(py, "fromstring", || {
            io_text::fromstring(&string, d, self::count(count), sep)
        })
        .map_err(as_value_error)?,
    )
}

#[pyfunction]
pub fn _fromfile(
    py: Python<'_>,
    data: &[u8],
    dtype: Option<&Obj<'_>>,
    count: i64,
    sep: &str,
    offset: usize,
) -> PyResult<Py<PyAny>> {
    let (d, shape, per) = item_dtype(dtype)?;
    if !sep.is_empty() && offset != 0 {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "'offset' argument only permitted for binary files",
        ));
    }
    let mut n = self::count(count);
    if !shape.is_empty() {
        if !sep.is_empty() {
            return Err(PyValueError::new_err(
                "Unable to read character files of that array type",
            ));
        }
        // Whole subarrays only.
        let size = d.size().saturating_mul(per).max(1);
        let held = data.len().saturating_sub(offset) / size;
        n = Some(n.map_or(held, |n| n.min(held)) * per);
    }
    let a = guard(py, "fromfile", || {
        io_binary::fromfile(data, d, n, sep, offset)
    })?;
    new(py, grouped(a, per, &shape)?)
}

/// `frombuffer`: a view of `buffer`'s memory (read-only if the buffer is), `base` set to it.
#[pyfunction]
#[pyo3(signature = (buffer, dtype=None, count=-1, offset=0, *, like=None))]
pub fn frombuffer(
    py: Python<'_>,
    buffer: &Obj<'_>,
    dtype: Option<&Obj<'_>>,
    count: i64,
    offset: usize,
    like: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    if let Some(like) = other_like(like) {
        let kw = PyDict::new(py);
        kw.set_item("dtype", dtype)?;
        kw.set_item("count", (count != -1).then_some(count))?;
        kw.set_item("offset", (offset != 0).then_some(offset))?;
        return like_call("frombuffer", like, (buffer,), &kw);
    }
    let (d, shape, per) = item_dtype(dtype)?;
    let raw = crate::ffi::from_buffer(buffer)?
        .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err("a bytes-like object is required"))?;
    if !raw.is_c_contiguous() {
        return Err(PyValueError::new_err("buffer is not contiguous"));
    }
    let nbytes = raw.nbytes();
    if offset > nbytes {
        return Err(PyValueError::new_err(
            "offset must be non-negative and no greater than buffer length",
        ));
    }
    let size = d.size().saturating_mul(per);
    // Records without fields take no bytes: a count says how many.
    if size == 0
        && d.fields().is_some()
        && let Some(n) = self::count(count)
    {
        return new(
            py,
            guard(py, "frombuffer", || Array::zeros(d, &[n], Order::C))?,
        );
    }
    if size == 0 {
        return Err(PyValueError::new_err("itemsize cannot be zero in type"));
    }
    let n = match self::count(count) {
        Some(n) => n,
        None if !(nbytes - offset).is_multiple_of(size) => {
            return Err(PyValueError::new_err(
                "buffer size must be a multiple of element size",
            ));
        }
        None => (nbytes - offset) / size,
    };
    if n.checked_mul(size).is_none_or(|end| end > nbytes - offset) {
        return Err(PyValueError::new_err(
            "buffer is smaller than requested size",
        ));
    }
    let inner = guard_view(py, "frombuffer", || {
        raw.view_with_dtype(DType::U8, 0, &[nbytes], &[1])?
            .view_with_dtype(d, offset as isize, &[n * per], &[d.size() as isize])
    })?;
    let inner = grouped(inner, per, &shape)?;
    Ok(Py::new(
        py,
        PyArray {
            inner,
            base: Some(buffer.clone().unbind()),
        },
    )?
    .into_any())
}
