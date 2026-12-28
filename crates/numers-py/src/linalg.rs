//! Products (`dot`, `einsum`, `tensordot`, ...) and `numers.linalg` on the core.
#![forbid(unsafe_code)]

use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt, PyList, PyString, PyTuple};

use numers::linalg::{self as la, EinsumOptimize, EinsumPlan, MatrixNormOrd, NormOrd, Tolerance};
use numers::{Array, Casting};

use crate::array::{PyArray, axes_of, result};
use crate::convert::{check_len, parse_order, sized, to_array};
use crate::error::{guard, guard_sized};
use crate::methods::{dtype_opt, into_out};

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

/// NumPy's warning about a `dot` that puts the axes of `b` in the middle of the result.
pub fn warn_interleaved(py: Python<'_>, a: &Array, b: &Array) -> PyResult<()> {
    if a.ndim() < 2 || b.ndim() <= 2 {
        return Ok(());
    }
    let msg = "numpy.dot received arrays with a.ndim >= 2 and b.ndim > 2. This places the leading dimensions of b in \
                the middle of the result, which is deprecated and will eventually raise an error. Use \
                numpy.tensordot(a, b, axes=[-1, -2]) instead. (Deprecated NumPy 2.6)";
    crate::error::deprecated(py, msg)
}

/// Two-operand products: `dot`, `vdot`, `inner`, `outer`, `kron`, `matmul`, `solve`.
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
    if kind == "dot" {
        warn_interleaved(py, &x, &y)?;
    }
    // The ufunc or function that NumPy's own computes with, which its warnings name.
    let op = match kind {
        "inner" => "dot",
        "outer" | "kron" => "multiply",
        _ => kind,
    };
    let work = match kind {
        "vdot" => x.len(),
        "dot" | "inner" | "matmul" => {
            let columns = y.shape().get(1..).map_or(1, |s| s.iter().product());
            x.len().saturating_mul(columns)
        }
        _ => x.len().saturating_mul(y.len()),
    };
    let r = guard_sized(py, op, work, || match kind {
        "dot" => la::dot(&x, &y),
        "vdot" => la::vdot(&x, &y),
        "inner" => la::inner(&x, &y),
        "outer" => la::outer(&x, &y),
        "kron" => la::kron(&x, &y),
        "matmul" => la::matmul(&x, &y),
        _ => la::solve(&x, &y),
    })?;
    if let ("dot", Some(o)) = (kind, &out) {
        let o = &o.borrow().inner;
        if o.dtype() != r.dtype() || o.ndim() != r.ndim() || !o.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "output array is not acceptable (must have the right datatype, number of \
                 dimensions, and be a C-Array)",
            ));
        }
        if o.shape() != r.shape() {
            return Err(PyValueError::new_err("output array has wrong dimensions"));
        }
    }
    into_out(py, r, out)
}

#[pyfunction]
#[pyo3(signature = (x1, x2, axis=-1))]
pub fn _vecdot(py: Python<'_>, x1: &Obj<'_>, x2: &Obj<'_>, axis: isize) -> PyResult<Py<PyAny>> {
    let (x, y) = (arr(x1)?, arr(x2)?);
    let work = x.len().max(y.len());
    new(
        py,
        guard_sized(py, "vecdot", work, || la::vecdot(&x, &y, axis))?,
    )
}

#[pyfunction]
pub fn _cross(
    py: Python<'_>,
    a: &Obj<'_>,
    b: &Obj<'_>,
    axes: (isize, isize, isize),
) -> PyResult<Py<PyAny>> {
    let (x, y) = (arr(a)?, arr(b)?);
    let r = guard(py, "cross", || {
        la::cross_axes(&x, &y, axes.0, axes.1, axes.2)
    })?;
    new(py, r)
}

fn axis_list(o: &Obj<'_>, nd: usize) -> PyResult<Vec<usize>> {
    let raw: Vec<isize> = o
        .extract::<isize>()
        .map(|i| vec![i])
        .or_else(|_| sized(o))?;
    raw.into_iter()
        .map(|i| {
            let j = if i < 0 { i + nd as isize } else { i };
            usize::try_from(j).map_err(|_| PyValueError::new_err("axis out of bounds"))
        })
        .collect()
}

/// The tensor dot product along the given axes.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.tensordot.html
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
    let r = guard(py, "dot", || la::tensordot(&x, &y, &ax, &bx))?;
    Ok(Py::new(py, PyArray::new(r))?.into_any())
}

/// `optimize=`: a bool, the name of a method, `(name, limit)`, or `["einsum_path", (0, 1), ...]`.
fn optimize_of(o: Option<&Obj<'_>>, usual: EinsumOptimize) -> PyResult<EinsumPlan> {
    let method = |o: &Obj<'_>| match &*o.cast::<PyString>()?.to_cow()? {
        "greedy" => Ok(EinsumOptimize::Greedy),
        "optimal" => Ok(EinsumOptimize::Optimal),
        other => Err(PyKeyError::new_err((
            "Path name %s not found",
            other.to_string(),
        ))),
    };
    let Some(o) = o else {
        return Ok(usual.into());
    };
    if o.is_instance_of::<PyString>() {
        return Ok(method(o)?.into());
    }
    let parts: Vec<Obj<'_>> = match o.cast::<PyTuple>() {
        Ok(t) => t.iter().collect(),
        Err(_) => match o.cast::<PyList>() {
            Ok(l) => l.iter().collect(),
            Err(_) if o.is_truthy()? => return Ok(EinsumOptimize::Greedy.into()),
            Err(_) => return Ok(EinsumOptimize::None.into()),
        },
    };
    match parts.as_slice() {
        [first, steps @ ..] if first.eq("einsum_path")? => {
            let steps = steps.iter().map(sized::<Vec<usize>>);
            Ok(EinsumPlan::Steps(steps.collect::<PyResult<_>>()?))
        }
        [name, limit]
            if name.is_instance_of::<PyString>()
                && (limit.is_instance_of::<PyInt>() || limit.is_instance_of::<PyFloat>()) =>
        {
            // A limit below 0 keeps everything out, as 0 does.
            let limit = limit.extract::<f64>()?.max(0.0) as u128;
            Ok(EinsumPlan::Method(method(name)?, Some(limit)))
        }
        _ => Err(PyTypeError::new_err(format!(
            "Did not understand the path: {}",
            o.str()?
        ))),
    }
}

/// The subscripts and operands of `einsum`: a string and the operands, or operands that are each
/// followed by a list of labels (integers and `...`), with the labels of the output last.
fn einsum_args<'py>(args: &Bound<'py, PyTuple>) -> PyResult<(String, Vec<Array>)> {
    if args.is_empty() {
        return Err(PyValueError::new_err(
            "must specify the einstein sum subscripts string and at least one operand, or at least \
             one operand and its corresponding subscripts list",
        ));
    }
    let all = |items: Vec<Obj<'py>>| items.iter().map(arr).collect::<PyResult<Vec<_>>>();
    if let Ok(s) = args.get_item(0)?.cast::<PyString>() {
        return Ok((s.to_string(), all(args.iter().skip(1).collect())?));
    }
    let term = |labels: Obj<'py>| -> PyResult<String> {
        let mut s = String::new();
        check_len(&labels)?;
        for l in labels.try_iter()? {
            let l = l?;
            if l.is(args.py().Ellipsis()) {
                s.push_str("...");
                continue;
            }
            let i: isize = l.extract().map_err(|_| {
                PyTypeError::new_err("each subscript must be either an integer or an ellipsis")
            })?;
            let i = usize::try_from(i).unwrap_or(usize::MAX);
            let letters = (b'A'..=b'Z').chain(b'a'..=b'z');
            s.push(letters.map(char::from).nth(i).ok_or_else(|| {
                PyValueError::new_err("subscript is not within the valid range [0, 52)")
            })?);
        }
        Ok(s)
    };
    let (mut operands, mut terms) = (Vec::new(), Vec::new());
    for i in (0..args.len() - 1).step_by(2) {
        operands.push(args.get_item(i)?);
        terms.push(term(args.get_item(i + 1)?)?);
    }
    let mut subscripts = terms.join(",");
    if args.len() % 2 == 1 {
        subscripts = format!("{subscripts}->{}", term(args.get_item(args.len() - 1)?)?);
    }
    Ok((subscripts, all(operands)?))
}

/// The Einstein summation convention on the operands.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.einsum.html
#[pyfunction]
#[pyo3(signature = (*operands, out=None, dtype=None, order="K", casting="safe", optimize=None))]
#[allow(clippy::too_many_arguments)]
pub fn einsum(
    py: Python<'_>,
    operands: &Bound<'_, PyTuple>,
    out: Option<Bound<'_, PyArray>>,
    dtype: Option<&Obj<'_>>,
    order: &str,
    casting: &str,
    optimize: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let (subscripts, ops) = einsum_args(operands)?;
    let refs: Vec<&Array> = ops.iter().collect();
    let (dtype, order, opt) = (
        dtype_opt(dtype)?,
        parse_order(Some(order))?,
        optimize_of(optimize, EinsumOptimize::None)?,
    );
    let rule = Casting::parse(casting).map_err(|_| {
        PyValueError::new_err(
            "casting must be one of 'no', 'equiv', 'safe', 'same_kind', or 'unsafe'",
        )
    })?;
    let run = &|dtype| la::einsum(&subscripts, &refs, opt.clone(), order, dtype, rule);
    let r = match (&refs[..], dtype, &out) {
        // NumPy looks at `dtype` only when it computes, and a view of the operand needs nothing computed.
        ([a], Some(d), None) if !numers::can_cast(a.dtype(), d, rule) => {
            match guard(py, "einsum", || run(None))? {
                r if a.shares_storage(&r) => {
                    crate::error::deprecated(
                        py,
                        "einsum ignored `dtype` and returned a view of the operand because `casting` does not \
                         allow the cast. This will raise a TypeError in the future. (Deprecated NumPy 2.6)",
                    )?;
                    r
                }
                _ => guard(py, "einsum", || run(dtype))?,
            }
        }
        _ => guard(py, "einsum", || run(dtype))?,
    };
    // A view of the only operand has it for its base.
    if let ([a], None) = (&refs[..], &out)
        && a.shares_storage(&r)
    {
        let given = operands.iter().find_map(|o| o.cast_into::<PyArray>().ok());
        if let Some(given) = given {
            return Ok(PyArray::wrap_view(&given, r)?.into_any());
        }
    }
    into_out(py, r, out)
}

/// `einsum_path`: `(['einsum_path', (0, 1), ...], report)`.
#[pyfunction]
#[pyo3(signature = (*operands, optimize=None))]
pub fn einsum_path(
    py: Python<'_>,
    operands: &Bound<'_, PyTuple>,
    optimize: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let (subscripts, ops) = einsum_args(operands)?;
    let shapes: Vec<&[usize]> = ops.iter().map(Array::shape).collect();
    let opt = optimize_of(optimize, EinsumOptimize::Greedy)?;
    let p = guard(py, "einsum_path", || {
        la::einsum_path(&subscripts, &shapes, opt)
    })?;
    let mut path: Vec<Py<PyAny>> = vec![PyString::new(py, "einsum_path").into_any().unbind()];
    for s in p.steps {
        path.push(PyTuple::new(py, s)?.into_any().unbind());
    }
    Ok((path, p.report).into_pyobject(py)?.into_any().unbind())
}

/// The dot product of several arrays, in the cheapest order.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.linalg.multi_dot.html
#[pyfunction]
#[pyo3(signature = (arrays, *, out=None))]
pub fn multi_dot(
    py: Python<'_>,
    #[pyo3(from_py_with = sized)] arrays: Vec<Bound<'_, PyAny>>,
    out: Option<Bound<'_, PyArray>>,
) -> PyResult<Py<PyAny>> {
    let ops = arrays.iter().map(arr).collect::<PyResult<Vec<_>>>()?;
    let refs: Vec<&Array> = ops.iter().collect();
    let r = guard(py, "multi_dot", || la::multi_dot(&refs))?;
    into_out(py, r, out)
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

/// The norm of a matrix or a vector.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html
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
            Ok(s) => {
                return Err(PyValueError::new_err(match a.ndim() {
                    1 => format!("Invalid norm order '{s}' for vectors"),
                    _ => "Invalid norm order for matrices.".into(),
                }));
            }
            Err(_) => NormOrd::P(o.extract()?),
        }),
    };
    let axes = axes_of(axis)?;
    new(
        py,
        guard(py, "dot", || la::norm(&a, ord, axes.as_deref(), keepdims))?,
    )
}

/// The norm of a vector, or a stack of vectors.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.linalg.vector_norm.html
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

/// The norm of a matrix, or a stack of matrices.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_norm.html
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

/// The condition number of a matrix.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.linalg.cond.html
#[pyfunction]
#[pyo3(signature = (x, p=None))]
pub fn cond(py: Python<'_>, x: &Obj<'_>, p: Option<&Obj<'_>>) -> PyResult<Py<PyAny>> {
    let a = arr(x)?;
    let p = p.filter(|p| !p.is_none()).map(matrix_ord).transpose()?;
    new(py, guard(py, "cond", || la::cond(&a, p))?)
}

/// A square matrix raised to an integer power.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_power.html
#[pyfunction]
pub fn matrix_power(py: Python<'_>, a: &Obj<'_>, n: &Obj<'_>) -> PyResult<Py<PyAny>> {
    let x = arr(a)?;
    let n: i128 = n
        .extract()
        .map_err(|e: PyErr| match e.is_instance_of::<PyTypeError>(py) {
            true => PyTypeError::new_err("exponent must be an integer"),
            false => e,
        })?;
    new(py, guard(py, "matrix_power", || la::matrix_power(&x, n))?)
}

/// The rank of a matrix, by SVD.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_rank.html
#[pyfunction]
#[pyo3(signature = (A, tol=None, hermitian=false, *, rtol=None))]
#[allow(non_snake_case)]
pub fn matrix_rank(
    py: Python<'_>,
    A: &Obj<'_>,
    tol: Option<&Obj<'_>>,
    hermitian: bool,
    rtol: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    if tol.is_some() && rtol.is_some() {
        return Err(PyValueError::new_err("`tol` and `rtol` can't be both set."));
    }
    let x = arr(A)?;
    let (tol, rtol) = (tol.map(arr).transpose()?, rtol.map(arr).transpose()?);
    let limit = tol
        .as_ref()
        .map(Tolerance::Absolute)
        .or(rtol.as_ref().map(Tolerance::Relative));
    new(
        py,
        guard(py, "matrix_rank", || {
            la::matrix_rank_with(&x, limit, hermitian)
        })?,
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
    rcond: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let x = arr(a)?;
    let rcond = rcond.map(arr).transpose()?;
    match kind {
        "inv" => new(py, guard(py, kind, || la::inv(&x))?),
        "det" => new(py, guard(py, kind, || la::det(&x))?),
        "cholesky" => new(py, guard(py, kind, || la::cholesky(&x, flag))?),
        "svdvals" => new(py, guard(py, kind, || la::svdvals(&x))?),
        "eigvalsh" => new(py, guard(py, kind, || la::eigvalsh(&x, flag))?),
        "eigvals" => new(py, guard(py, kind, || la::eigvals(&x))?),
        "pinv" => new(
            py,
            guard(py, kind, || la::pinv_with(&x, rcond.as_ref(), flag))?,
        ),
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
        "qr_economic" => new(py, guard(py, kind, || la::qr_economic(&x))?),
        "qr_raw" => {
            let (h, tau) = guard(py, kind, || la::qr_raw(&x))?;
            tuple(py, vec![h, tau])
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

/// The solution x of the tensor equation tensordot(a, x).
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.linalg.tensorsolve.html
#[pyfunction]
#[pyo3(signature = (a, b, axes=None))]
pub fn tensorsolve(
    py: Python<'_>,
    a: &Obj<'_>,
    b: &Obj<'_>,
    #[pyo3(from_py_with = sized)] axes: Option<Vec<isize>>,
) -> PyResult<Py<PyAny>> {
    let (x, y) = (arr(a)?, arr(b)?);
    new(
        py,
        guard(py, "tensorsolve", || {
            la::tensorsolve(&x, &y, axes.as_deref())
        })?,
    )
}

/// The inverse of an n-D array for tensordot.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.linalg.tensorinv.html
#[pyfunction]
#[pyo3(signature = (a, ind=2))]
pub fn tensorinv(py: Python<'_>, a: &Obj<'_>, ind: isize) -> PyResult<Py<PyAny>> {
    let x = arr(a)?;
    let ind = usize::try_from(ind).unwrap_or(0); // 0 is refused

    new(py, guard(py, "tensorinv", || la::tensorinv(&x, ind))?)
}
