//! `numers.strings` and `numers.char` on the core's `string_ops`.
#![forbid(unsafe_code)]

use pyo3::exceptions::{PyNotImplementedError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString, PyTuple};

use numers::string_ops::{self, Case, Class, Find, Justify, Side, Table};
use numers::{Array, DType};

use crate::array::result;
use crate::convert::{sized, to_array};
use crate::error::guard;

type Obj<'py> = Bound<'py, PyAny>;

/// The table of `translate` for the strings of `a`: a `str.maketrans` dict for `str_`, 256 bytes
/// (or `None`) for `bytes_`; and the bytes it deletes.
fn table(a: &Array, table: &Obj<'_>, delete: &Obj<'_>) -> PyResult<(Table, Vec<u32>)> {
    let mut map = Table::new();
    if matches!(a.dtype(), DType::Bytes(_)) {
        if !table.is_none() {
            let t: Vec<u8> = sized(table)?;
            if t.len() != 256 {
                return Err(PyValueError::new_err(
                    "translation table must be 256 characters long",
                ));
            }
            for (i, &b) in t.iter().enumerate() {
                if usize::from(b) != i {
                    map.insert(i as u32, Some(vec![u32::from(b)]));
                }
            }
        }
        let delete: Vec<u8> = if delete.is_none() {
            Vec::new()
        } else {
            sized(delete)?
        };
        return Ok((map, delete.into_iter().map(u32::from).collect()));
    }
    let Ok(dict) = table.cast::<PyDict>() else {
        return Err(PyNotImplementedError::new_err(
            "numers.strings.translate takes a dict table for str arrays, as str.maketrans makes",
        ));
    };
    for (k, v) in dict.iter() {
        let k: u32 = match k.cast::<PyString>() {
            Ok(s) => single(&s.to_cow()?)?,
            Err(_) => k.extract()?,
        };
        let v = if v.is_none() {
            None
        } else if let Ok(s) = v.cast::<PyString>() {
            Some(s.to_cow()?.chars().map(u32::from).collect())
        } else {
            Some(vec![v.extract::<u32>()?])
        };
        map.insert(k, v);
    }
    Ok((map, Vec::new()))
}

fn single(s: &str) -> PyResult<u32> {
    let mut c = s.chars();
    match (c.next(), c.next()) {
        (Some(c), None) => Ok(u32::from(c)),
        _ => Err(PyValueError::new_err(
            "string keys in translate table must be of length 1",
        )),
    }
}

/// `numers._strings("upper", a)`: the function of `numpy.strings` named `op` on its arguments,
/// in the order `numers/strings.py` passes them.
#[pyfunction]
#[pyo3(signature = (op, *args))]
pub fn _strings(py: Python<'_>, op: &str, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
    let arg = |i: usize| args.get_item(i);
    let arr = |i: usize| -> PyResult<Array> { Ok(to_array(&arg(i)?, None)?.0) };
    let opt = |i: usize| -> PyResult<Option<Array>> {
        let o = arg(i)?;
        if o.is_none() {
            Ok(None)
        } else {
            Ok(Some(to_array(&o, None)?.0))
        }
    };
    let text = |i: usize| -> PyResult<String> { arg(i)?.extract() };
    let class = |c| Ok::<_, PyErr>(Some(c));
    let what = match op {
        "isalpha" => class(Class::Alpha)?,
        "isdigit" => class(Class::Digit)?,
        "isdecimal" => class(Class::Decimal)?,
        "isnumeric" => class(Class::Numeric)?,
        "isspace" => class(Class::Space)?,
        "isalnum" => class(Class::Alnum)?,
        "islower" => class(Class::Lower)?,
        "isupper" => class(Class::Upper)?,
        "istitle" => class(Class::Title)?,
        _ => None,
    };
    let a = arr(0)?;
    if let Some(c) = what {
        let r = guard(py, op, || string_ops::is(&a, c))?;
        return result(py, r, None);
    }
    let r = match op {
        "upper" | "lower" | "swapcase" | "capitalize" | "title" => {
            let how = match op {
                "upper" => Case::Upper,
                "lower" => Case::Lower,
                "swapcase" => Case::SwapCase,
                "capitalize" => Case::Capitalize,
                _ => Case::Title,
            };
            guard(py, op, || string_ops::recase(&a, how))?
        }
        "str_len" => guard(py, op, || string_ops::str_len(&a))?,
        "find" | "rfind" | "index" | "rindex" | "count" | "startswith" | "endswith" => {
            let how = match op {
                "find" => Find::Find,
                "rfind" => Find::RFind,
                "index" => Find::Index,
                "rindex" => Find::RIndex,
                "count" => Find::Count,
                "startswith" => Find::StartsWith,
                _ => Find::EndsWith,
            };
            let (sub, start, end) = (arr(1)?, arr(2)?, arr(3)?);
            guard(py, op, || string_ops::find(&a, &sub, &start, &end, how))?
        }
        "strip" | "lstrip" | "rstrip" => {
            let side = match op {
                "strip" => Side::Both,
                "lstrip" => Side::Left,
                _ => Side::Right,
            };
            let chars = opt(1)?;
            guard(py, op, || string_ops::strip(&a, chars.as_ref(), side))?
        }
        "replace" => {
            let (old, new, count) = (arr(1)?, arr(2)?, arr(3)?);
            guard(py, op, || string_ops::replace(&a, &old, &new, &count))?
        }
        "center" | "ljust" | "rjust" => {
            let how = match op {
                "center" => Justify::Center,
                "ljust" => Justify::Left,
                _ => Justify::Right,
            };
            let (width, fill) = (arr(1)?, arr(2)?);
            guard(py, op, || string_ops::justify(&a, &width, &fill, how))?
        }
        "zfill" => {
            let width = arr(1)?;
            guard(py, op, || string_ops::zfill(&a, &width))?
        }
        "partition" | "rpartition" => {
            let sep = arr(1)?;
            numers::promote_types(a.dtype(), sep.dtype())
                .map_err(|e| crate::error::to_py(py, e, op))?;
            let parts = guard(py, op, || {
                string_ops::partition(&a, &sep, op == "rpartition")
            })?;
            let parts = parts
                .into_iter()
                .map(|p| result(py, p, None))
                .collect::<PyResult<Vec<_>>>()?;
            return Ok(PyTuple::new(py, parts)?.into_any().unbind());
        }
        "multiply" => {
            let n = arr(1)?;
            guard(py, op, || string_ops::multiply(&a, &n))?
        }
        "expandtabs" => {
            let size = arr(1)?;
            guard(py, op, || string_ops::expandtabs(&a, &size))?
        }
        "slice" => {
            let (start, stop, step) = (opt(1)?, opt(2)?, opt(3)?);
            guard(py, op, || {
                string_ops::slice(&a, start.as_ref(), stop.as_ref(), step.as_ref())
            })?
        }
        "join" => {
            let seq = arr(1)?;
            guard(py, op, || string_ops::join(&a, &seq))?
        }
        "translate" => {
            let (map, delete) = table(&a, &arg(1)?, &arg(2)?)?;
            guard(py, op, || string_ops::translate(&a, &map, &delete))?
        }
        "encode" | "decode" => {
            let (encoding, errors) = (text(1)?, text(2)?);
            guard(py, op, || match op {
                "encode" => string_ops::encode(&a, &encoding, &errors),
                _ => string_ops::decode(&a, &encoding, &errors),
            })?
        }
        "mod" => {
            let values = arr(1)?;
            guard(py, op, || string_ops::mod_(&a, &values))?
        }
        _ => return Err(PyTypeError::new_err(format!("no string function {op}"))),
    };
    result(py, r, None)
}
