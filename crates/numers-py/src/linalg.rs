//! Products (`dot`, `einsum`, `tensordot`, ...) and `numers.linalg` on the core.
#![forbid(unsafe_code)]

use pyo3::exceptions::{PyNotImplementedError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyString, PyTuple};

use numers::linalg::{self as la, EinsumOptimize, MatrixNormOrd, NormOrd};
use numers::{Array, Casting};

use crate::array::{PyArray, axes_of, result};
use crate::convert::{parse_order, to_array};
use crate::error::guard;
use crate::methods::dtype_opt;

type Obj<'py> = Bound<'py, PyAny>;

fn arr(o: &Obj<'_>) -> PyResult<Array> {
    Ok(to_array(o, None)?.0)
}

fn new(py: Python<'_>, a: Array) -> PyResult<Py<PyAny>> {
    result(py, a, None)
}

fn tuple(py: Python<'_>, parts: Vec<Array>) -> PyResult<Py<PyAny>> {
    let items = parts
        .into_iter()
        .map(|p| Ok(Py::new(py, PyArray::new(p))?.into_any()))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(PyTuple::new(py, items)?.into_any().unbind())
}

/// `r` into `out` if given (core products have no `out`).
fn into_out(py: Python<'_>, r: Array, out: Option<Bound<'_, PyArray>>) -> PyResult<Py<PyAny>> {
    if let Some(o) = &out {
        let dst = o.borrow().inner.clone();
        guard(py, "out", || numers::ufunc::assign(&dst, &r))?;
    }
    result(py, r, out)
}

/// Two-operand products: `dot`, `vdot`, `inner`, `outer`, `kron`, `matvec`, `vecmat`, `solve`.
#[pyfunction]
#[pyo3(signature = (kind, a, b, out=None))]
pub fn _product(
    py: Python<'_>,
    kind: &str,
    a: &Obj<'_>,
    b: &Obj<'_>,
    out: Option<Bound<'_, PyArray>>,
) -> PyResult<Py<PyAny>> {
    let (x, y) = (arr(a)?, arr(b)?);
    let r = guard(py, kind, || match kind {
        "dot" => la::dot(&x, &y),
        "vdot" => la::vdot(&x, &y),
        "inner" => la::inner(&x, &y),
        "outer" => la::outer(&x, &y),
        "kron" => la::kron(&x, &y),
        "matvec" => la::matvec(&x, &y),
        "vecmat" => la::vecmat(&x, &y),
        "matmul" => la::matmul(&x, &y),
        _ => la::solve(&x, &y),
    })?;
    into_out(py, r, out)
}

#[pyfunction]
#[pyo3(signature = (x1, x2, axis=-1))]
pub fn _vecdot(py: Python<'_>, x1: &Obj<'_>, x2: &Obj<'_>, axis: isize) -> PyResult<Py<PyAny>> {
    let (x, y) = (arr(x1)?, arr(x2)?);
    new(py, guard(py, "vecdot", || la::vecdot(&x, &y, axis))?)
}

#[pyfunction]
#[pyo3(signature = (a, b, axis=-1))]
pub fn _cross(py: Python<'_>, a: &Obj<'_>, b: &Obj<'_>, axis: isize) -> PyResult<Py<PyAny>> {
    let (x, y) = (arr(a)?, arr(b)?);
    new(py, guard(py, "cross", || la::cross(&x, &y, axis))?)
}

fn axis_list(o: &Obj<'_>, nd: usize) -> PyResult<Vec<usize>> {
    let raw: Vec<isize> = o
        .extract::<isize>()
        .map(|i| vec![i])
        .or_else(|_| o.extract())?;
    raw.into_iter()
        .map(|i| {
            let j = if i < 0 { i + nd as isize } else { i };
            usize::try_from(j).map_err(|_| PyValueError::new_err("axis out of bounds"))
        })
        .collect()
}

#[pyfunction]
#[pyo3(signature = (a, b, axes=None))]
pub fn tensordot(
    py: Python<'_>,
    a: &Obj<'_>,
    b: &Obj<'_>,
    axes: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let (x, y) = (arr(a)?, arr(b)?);
    let (ax, bx) = match axes {
        None => (
            ((x.ndim().saturating_sub(2))..x.ndim()).collect(),
            (0..2.min(y.ndim())).collect(),
        ),
        Some(n) if n.extract::<usize>().is_ok() => {
            let n: usize = n.extract()?;
            if n > x.ndim() || n > y.ndim() {
                return Err(PyValueError::new_err("shape-mismatch for sum"));
            }
            ((x.ndim() - n..x.ndim()).collect(), (0..n).collect())
        }
        Some(pair) => (
            axis_list(&pair.get_item(0)?, x.ndim())?,
            axis_list(&pair.get_item(1)?, y.ndim())?,
        ),
    };
    let r = guard(py, "tensordot", || la::tensordot(&x, &y, &ax, &bx))?;
    Ok(Py::new(py, PyArray::new(r))?.into_any())
}

fn optimize_of(o: Option<&Obj<'_>>) -> PyResult<EinsumOptimize> {
    Ok(match o {
        None => EinsumOptimize::None,
        Some(o) if o.cast::<PyString>().is_ok() => match o.extract::<String>()?.as_str() {
            "greedy" => EinsumOptimize::Greedy,
            "optimal" => EinsumOptimize::Optimal,
            _ => {
                return Err(PyValueError::new_err(
                    "einsum: optimize must be 'greedy', 'optimal' or a bool",
                ));
            }
        },
        Some(o) if o.is_truthy()? => EinsumOptimize::Greedy,
        Some(_) => EinsumOptimize::None,
    })
}

#[pyfunction]
#[pyo3(signature = (subscripts, *operands, out=None, dtype=None, order="K", casting="safe", optimize=None))]
#[allow(clippy::too_many_arguments)]
pub fn einsum(
    py: Python<'_>,
    subscripts: &str,
    operands: &Bound<'_, PyTuple>,
    out: Option<Bound<'_, PyArray>>,
    dtype: Option<&Obj<'_>>,
    order: &str,
    casting: &str,
    optimize: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let ops = operands
        .iter()
        .map(|o| arr(&o))
        .collect::<PyResult<Vec<_>>>()?;
    let refs: Vec<&Array> = ops.iter().collect();
    let (dtype, order, opt) = (
        dtype_opt(dtype)?,
        parse_order(Some(order))?,
        optimize_of(optimize)?,
    );
    let rule = Casting::parse(casting).map_err(|_| {
        PyValueError::new_err(
            "casting must be one of 'no', 'equiv', 'safe', 'same_kind', or 'unsafe'",
        )
    })?;
    let r = guard(py, "einsum", || {
        la::einsum(subscripts, &refs, opt, order, dtype, rule)
    })?;
    into_out(py, r, out)
}

/// `einsum_path`: `(['einsum_path', (0, 1), ...], report)`.
#[pyfunction]
#[pyo3(signature = (subscripts, *operands, optimize=None))]
pub fn einsum_path(
    py: Python<'_>,
    subscripts: &str,
    operands: &Bound<'_, PyTuple>,
    optimize: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let ops = operands
        .iter()
        .map(|o| arr(&o))
        .collect::<PyResult<Vec<_>>>()?;
    let shapes: Vec<&[usize]> = ops.iter().map(Array::shape).collect();
    let opt = match optimize {
        None => EinsumOptimize::Greedy,
        o => optimize_of(o)?,
    };
    let p = guard(py, "einsum_path", || {
        la::einsum_path(subscripts, &shapes, opt)
    })?;
    let mut path: Vec<Py<PyAny>> = vec![PyString::new(py, "einsum_path").into_any().unbind()];
    for s in p.steps {
        path.push(PyTuple::new(py, s)?.into_any().unbind());
    }
    Ok((path, p.report).into_pyobject(py)?.into_any().unbind())
}

#[pyfunction]
pub fn multi_dot(py: Python<'_>, arrays: Vec<Bound<'_, PyAny>>) -> PyResult<Py<PyAny>> {
    let ops = arrays.iter().map(arr).collect::<PyResult<Vec<_>>>()?;
    let refs: Vec<&Array> = ops.iter().collect();
    new(py, guard(py, "multi_dot", || la::multi_dot(&refs))?)
}

fn matrix_ord(o: &Obj<'_>) -> PyResult<MatrixNormOrd> {
    if let Ok(s) = o.extract::<String>() {
        return match s.as_str() {
            "fro" => Ok(MatrixNormOrd::Fro),
            "nuc" => Ok(MatrixNormOrd::Nuc),
            _ => Err(PyValueError::new_err("Invalid norm order for matrices.")),
        };
    }
    let p: f64 = o.extract()?;
    Ok(match p {
        1.0 => MatrixNormOrd::P1,
        -1.0 => MatrixNormOrd::Neg1,
        2.0 => MatrixNormOrd::P2,
        -2.0 => MatrixNormOrd::Neg2,
        f64::INFINITY => MatrixNormOrd::Inf,
        f64::NEG_INFINITY => MatrixNormOrd::NegInf,
        _ => return Err(PyValueError::new_err("Invalid norm order for matrices.")),
    })
}

#[pyfunction]
#[pyo3(signature = (x, ord=None, axis=None, keepdims=false))]
pub fn norm(
    py: Python<'_>,
    x: &Obj<'_>,
    ord: Option<&Obj<'_>>,
    axis: Option<&Obj<'_>>,
    keepdims: bool,
) -> PyResult<Py<PyAny>> {
    let a = arr(x)?;
    let ord = match ord.filter(|o| !o.is_none()) {
        None => None,
        Some(o) => Some(match o.extract::<String>().as_deref() {
            Ok("fro") => NormOrd::Fro,
            Ok("nuc") => NormOrd::Nuc,
            Ok(_) => return Err(PyValueError::new_err("Invalid norm order for vectors.")),
            Err(_) => NormOrd::P(o.extract()?),
        }),
    };
    let axes = axes_of(axis)?;
    new(
        py,
        guard(py, "norm", || la::norm(&a, ord, axes.as_deref(), keepdims))?,
    )
}

#[pyfunction]
#[pyo3(signature = (x, axis=None, keepdims=false, ord=2.0))]
pub fn vector_norm(
    py: Python<'_>,
    x: &Obj<'_>,
    axis: Option<&Obj<'_>>,
    keepdims: bool,
    ord: f64,
) -> PyResult<Py<PyAny>> {
    let (a, axes) = (arr(x)?, axes_of(axis)?);
    new(
        py,
        guard(py, "vector_norm", || {
            la::vector_norm(&a, axes.as_deref(), keepdims, ord)
        })?,
    )
}

#[pyfunction]
#[pyo3(signature = (x, keepdims=false, ord=None))]
pub fn matrix_norm(
    py: Python<'_>,
    x: &Obj<'_>,
    keepdims: bool,
    ord: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let a = arr(x)?;
    let o = match ord.filter(|o| !o.is_none()) {
        Some(o) => matrix_ord(o)?,
        None => MatrixNormOrd::Fro,
    };
    new(
        py,
        guard(py, "matrix_norm", || la::matrix_norm(&a, o, keepdims))?,
    )
}

#[pyfunction]
#[pyo3(signature = (x, p=None))]
pub fn cond(py: Python<'_>, x: &Obj<'_>, p: Option<&Obj<'_>>) -> PyResult<Py<PyAny>> {
    let a = arr(x)?;
    let p = p.filter(|p| !p.is_none()).map(matrix_ord).transpose()?;
    new(py, guard(py, "cond", || la::cond(&a, p))?)
}

#[pyfunction]
pub fn matrix_power(py: Python<'_>, a: &Obj<'_>, n: i64) -> PyResult<Py<PyAny>> {
    let x = arr(a)?;
    new(py, guard(py, "matrix_power", || la::matrix_power(&x, n))?)
}

#[pyfunction]
#[pyo3(signature = (A, tol=None, hermitian=false, *, rtol=None))]
#[allow(non_snake_case)]
pub fn matrix_rank(
    py: Python<'_>,
    A: &Obj<'_>,
    tol: Option<f64>,
    hermitian: bool,
    rtol: Option<f64>,
) -> PyResult<Py<PyAny>> {
    if rtol.is_some() {
        return Err(PyNotImplementedError::new_err(
            "numers: matrix_rank takes no rtol=",
        ));
    }
    let x = arr(A)?;
    new(
        py,
        guard(py, "matrix_rank", || la::matrix_rank(&x, tol, hermitian))?,
    )
}

/// One-matrix decompositions and functions, by name; tuples for the multi-output ones.
#[pyfunction]
#[pyo3(signature = (kind, a, flag=false, rcond=None))]
pub fn _decomp(
    py: Python<'_>,
    kind: &str,
    a: &Obj<'_>,
    flag: bool,
    rcond: Option<f64>,
) -> PyResult<Py<PyAny>> {
    let x = arr(a)?;
    match kind {
        "inv" => new(py, guard(py, kind, || la::inv(&x))?),
        "det" => new(py, guard(py, kind, || la::det(&x))?),
        "cholesky" => new(py, guard(py, kind, || la::cholesky(&x, flag))?),
        "svdvals" => new(py, guard(py, kind, || la::svdvals(&x))?),
        "eigvalsh" => new(py, guard(py, kind, || la::eigvalsh(&x, flag))?),
        "eigvals" => new(py, guard(py, kind, || la::eigvals(&x))?),
        "pinv" => new(py, guard(py, kind, || la::pinv(&x, rcond, flag))?),
        "slogdet" => {
            let (s, l) = guard(py, kind, || la::slogdet(&x))?;
            Ok(PyTuple::new(py, [new(py, s)?, new(py, l)?])?
                .into_any()
                .unbind())
        }
        "qr" => {
            let (q, r) = guard(py, kind, || la::qr(&x, flag))?;
            tuple(py, vec![q, r])
        }
        "svd" => {
            let (u, s, vh) = guard(py, kind, || la::svd(&x, flag))?;
            tuple(py, vec![u, s, vh])
        }
        "eigh" => {
            let (w, v) = guard(py, kind, || la::eigh(&x, flag))?;
            tuple(py, vec![w, v])
        }
        "eig" => {
            let e = guard(py, kind, || la::eig(&x))?;
            tuple(py, vec![e.eigenvalues, e.eigenvectors])
        }
        _ => Err(PyTypeError::new_err(format!(
            "unknown decomposition {kind}"
        ))),
    }
}

/// `lstsq`: `(x, residuals, rank, s)`.
#[pyfunction]
#[pyo3(signature = (a, b, rcond=None))]
pub fn lstsq(py: Python<'_>, a: &Obj<'_>, b: &Obj<'_>, rcond: Option<f64>) -> PyResult<Py<PyAny>> {
    let (x, y) = (arr(a)?, arr(b)?);
    let r = guard(py, "lstsq", || la::lstsq(&x, &y, rcond))?;
    let items: [Py<PyAny>; 4] = [
        Py::new(py, PyArray::new(r.x))?.into_any(),
        Py::new(py, PyArray::new(r.residuals))?.into_any(),
        r.rank.into_pyobject(py)?.into_any().unbind(),
        Py::new(py, PyArray::new(r.s))?.into_any(),
    ];
    Ok(PyTuple::new(py, items)?.into_any().unbind())
}

#[pyfunction]
#[pyo3(signature = (a, b, axes=None))]
pub fn tensorsolve(
    py: Python<'_>,
    a: &Obj<'_>,
    b: &Obj<'_>,
    axes: Option<Vec<isize>>,
) -> PyResult<Py<PyAny>> {
    let (x, y) = (arr(a)?, arr(b)?);
    new(
        py,
        guard(py, "tensorsolve", || {
            la::tensorsolve(&x, &y, axes.as_deref())
        })?,
    )
}

#[pyfunction]
#[pyo3(signature = (a, ind=2))]
pub fn tensorinv(py: Python<'_>, a: &Obj<'_>, ind: usize) -> PyResult<Py<PyAny>> {
    let x = arr(a)?;
    new(py, guard(py, "tensorinv", || la::tensorinv(&x, ind))?)
}
