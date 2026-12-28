//! `numers.fft` on the core.
#![forbid(unsafe_code)]

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use numers::Array;
use numers::fft::{self, Norm};

use crate::array::{PyArray, axes_of, result};
use crate::convert::{sized, to_array};
use crate::error::deprecated;
use crate::error::guard;
use crate::methods::write_out;

type Obj<'py> = Bound<'py, PyAny>;

fn norm_of(n: Option<&str>) -> PyResult<Norm> {
    Ok(match n {
        None | Some("backward") => Norm::Backward,
        Some("ortho") => Norm::Ortho,
        Some("forward") => Norm::Forward,
        Some(o) => {
            return Err(PyValueError::new_err(format!(
                "Invalid norm value {o}; should be \"backward\", \"ortho\" or \"forward\"."
            )));
        }
    })
}

/// The length of a transform.
fn points(n: i64) -> PyResult<usize> {
    usize::try_from(n).ok().filter(|&n| n > 0).ok_or_else(|| {
        PyValueError::new_err(format!(
            "Invalid number of FFT data points ({n}) specified."
        ))
    })
}

/// The spectrum `r`, in `out` if one is given.
fn finish(
    py: Python<'_>,
    r: Array,
    out: Option<Bound<'_, PyArray>>,
    kind: &str,
) -> PyResult<Py<PyAny>> {
    if let Some(o) = &out {
        if o.borrow().inner.shape() != r.shape() {
            return Err(PyValueError::new_err("output array has wrong shape."));
        }
        write_out(py, &r, o, kind, "")?;
    }
    result(py, r, out)
}

/// The 1-d transforms: `fft`, `ifft`, `rfft`, `irfft`, `hfft`, `ihfft`.
#[pyfunction]
#[pyo3(signature = (kind, a, n=None, axis=-1, norm=None, out=None))]
pub fn _fft1(
    py: Python<'_>,
    kind: &str,
    a: &Obj<'_>,
    n: Option<i64>,
    axis: isize,
    norm: Option<&str>,
    out: Option<Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let out = crate::ufunc::out_of(out)?;
    let x = to_array(a, None)?.0;
    let n = n.map(points).transpose()?;
    let norm = norm_of(norm)?;
    let r = guard(py, kind, || match kind {
        "fft" => fft::fft(&x, n, axis, norm),
        "ifft" => fft::ifft(&x, n, axis, norm),
        "rfft" => fft::rfft(&x, n, axis, norm),
        "irfft" => fft::irfft(&x, n, axis, norm),
        "hfft" => fft::hfft(&x, n, axis, norm),
        _ => fft::ihfft(&x, n, axis, norm),
    })?;
    finish(py, r, out, kind)
}

/// `s` of a transform over several axes, with NumPy's warnings for what it takes by default.
fn lengths(py: Python<'_>, s: Vec<Option<i64>>, axes: Option<&Obj<'_>>) -> PyResult<Vec<i64>> {
    if axes.is_none_or(|a| a.is_none()) {
        deprecated(
            py,
            "`axes` should not be `None` if `s` is not `None` (Deprecated in NumPy 2.0). In a \
             future version of NumPy, this will raise an error and `s[i]` will correspond to the \
             size along the transformed axis specified by `axes[i]`. To retain current behaviour, \
             pass a sequence [0, ..., k-1] to `axes` for an array of dimension k.",
        )?;
    }
    if s.contains(&None) {
        deprecated(
            py,
            "Passing an array containing `None` values to `s` is deprecated in NumPy 2.0 and will \
             raise an error in a future version of NumPy. To use the default behaviour of the \
             corresponding 1-D transform, pass the value matching the default for its `n` \
             parameter. To use the default behaviour for every axis, the `s` argument can be \
             omitted.",
        )?;
    }
    Ok(s.into_iter().map(|n| n.unwrap_or(-1)).collect())
}

/// The n-d transforms: `fft2`, `fftn` and their inverse and real forms.
#[pyfunction]
#[pyo3(signature = (kind, a, s=None, axes=None, norm=None, out=None))]
pub fn _fftn(
    py: Python<'_>,
    kind: &str,
    a: &Obj<'_>,
    #[pyo3(from_py_with = sized)] s: Option<Vec<Option<i64>>>,
    axes: Option<&Obj<'_>>,
    norm: Option<&str>,
    out: Option<Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let s = s.map(|s| lengths(py, s, axes)).transpose()?;
    let out = crate::ufunc::out_of(out)?;
    let x = to_array(a, None)?.0;
    let (axes, norm) = (axes_of(axes)?, norm_of(norm)?);
    let count = axes.as_ref().map(Vec::len).or(s.as_ref().map(Vec::len));
    if count.unwrap_or(x.ndim()) == 0 {
        if kind.starts_with("irfft") {
            return Err(PyValueError::new_err(
                "N-D transforms need at least one axis to transform.",
            ));
        }
        let msg = "N-D transforms with no axes to transform are deprecated and will raise a ValueError in a future \
                    version of NumPy. (Deprecated NumPy 2.6)";
        deprecated(py, msg)?;
        if kind.starts_with("rfft") {
            return finish(py, x, out, kind); // stays real
        }
    }
    // -1 keeps the length of the axis.
    let length = |(i, &n, count): (usize, &i64, usize)| match n {
        -1 => {
            let axis = axes.as_ref().map_or(i as isize - count as isize, |a| {
                a.get(i).copied().unwrap_or(isize::MAX)
            });
            Ok(x.shape()[crate::convert::axis_index(py, axis, x.ndim())?])
        }
        _ => points(n),
    };
    let s = s
        .map(|s| {
            let count = s.len();
            s.iter()
                .enumerate()
                .map(|(i, n)| length((i, n, count)))
                .collect::<PyResult<Vec<_>>>()
        })
        .transpose()?;
    let (s, ax) = (s.as_deref(), axes.as_deref());
    let r = guard(py, kind, || match kind {
        "fft2" => fft::fft2(&x, s, ax, norm),
        "ifft2" => fft::ifft2(&x, s, ax, norm),
        "rfft2" => fft::rfft2(&x, s, ax, norm),
        "irfft2" => fft::irfft2(&x, s, ax, norm),
        "fftn" => fft::fftn(&x, s, ax, norm),
        "ifftn" => fft::ifftn(&x, s, ax, norm),
        "rfftn" => fft::rfftn(&x, s, ax, norm),
        _ => fft::irfftn(&x, s, ax, norm),
    })?;
    finish(py, r, out, kind)
}

#[pyfunction]
#[pyo3(signature = (n, d=1.0, real=false))]
pub fn _fftfreq(py: Python<'_>, n: usize, d: f64, real: bool) -> PyResult<Py<PyAny>> {
    let r = guard(py, "fftfreq", || {
        if real {
            fft::rfftfreq(n, d)
        } else {
            fft::fftfreq(n, d)
        }
    })?;
    result(py, r, None)
}

#[pyfunction]
#[pyo3(signature = (x, axes=None, inverse=false))]
pub fn _fftshift(
    py: Python<'_>,
    x: &Obj<'_>,
    axes: Option<&Obj<'_>>,
    inverse: bool,
) -> PyResult<Py<PyAny>> {
    let (a, axes) = (to_array(x, None)?.0, axes_of(axes)?);
    let r = guard(py, "fftshift", || {
        if inverse {
            fft::ifftshift(&a, axes.as_deref())
        } else {
            fft::fftshift(&a, axes.as_deref())
        }
    })?;
    result(py, r, None)
}
