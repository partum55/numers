//! Linear algebra, tensor contractions, norms, and matrix decompositions on [`Array`]s.
//!
//! Supports all numeric [`DType`]s including `C64`/`C128` via `faer`, with arbitrary N-D
//! batching up to [`MAX_NDIM`] (64D).

#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::mem::size_of;

use faer::{Accum, Mat, MatMut, MatRef, Par, Side, c64};

use crate::complex::Complex;
use crate::half::{f16, narrow, widen};
use crate::kernels::blocked;
use crate::kernels::decomp::{self, Lu, Qr, Vectors};
use crate::kernels::element::{Cast, Element, Number, RawBool};
pub use crate::kernels::linalg_extra::{
    EinsumOptimize, EinsumPath, EinsumPlan, EinsumSpec, MatrixNormOrd, parse_subscripts,
};
use crate::kernels::linalg_extra::{einsum_path as kernel_einsum_path, einsum_steps};
use crate::kernels::manip::diagonal_layout;
use crate::kernels::par;
use crate::layout::shape_text;
use crate::quad::f128;
use crate::reduce::{ReduceOptions, Reduction, reduce_with};
use crate::signals::{reporting_arithmetic, silently};
use crate::ufunc::{Arg, Ufunc, call, narrow_report};
use crate::{
    Array, Casting, CopyOrder, DType, Dims, Error, INTP, Item, MAX_NDIM, Order, Result, Scalar,
    axis_order, broadcast_shapes, can_cast, normalize_axes, promote_types, resolve_axis,
};

/// Which matrix/vector product [`product`] computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Product {
    Matmul,
    Dot,
    Inner,
    Vdot,
}

/// Norm order accepted by [`norm`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NormOrd {
    Fro,
    Nuc,
    P(f64),
}

impl From<MatrixNormOrd> for NormOrd {
    fn from(ord: MatrixNormOrd) -> Self {
        match ord {
            MatrixNormOrd::Fro => NormOrd::Fro,
            MatrixNormOrd::Nuc => NormOrd::Nuc,
            MatrixNormOrd::P1 => NormOrd::P(1.0),
            MatrixNormOrd::Neg1 => NormOrd::P(-1.0),
            MatrixNormOrd::P2 => NormOrd::P(2.0),
            MatrixNormOrd::Neg2 => NormOrd::P(-2.0),
            MatrixNormOrd::Inf => NormOrd::P(f64::INFINITY),
            MatrixNormOrd::NegInf => NormOrd::P(f64::NEG_INFINITY),
        }
    }
}

impl NormOrd {
    fn not_for_vectors(self) -> Error {
        let name = if self == NormOrd::Nuc { "nuc" } else { "fro" };
        Error::Value(format!("Invalid norm order '{name}' for vectors"))
    }
}

impl From<f64> for NormOrd {
    fn from(p: f64) -> Self {
        NormOrd::P(p)
    }
}

/// Least-squares fit returned by [`lstsq`].
#[derive(Clone, Debug)]
pub struct Lstsq {
    pub x: Array,
    pub residuals: Array,
    pub rank: usize,
    pub s: Array,
}

/// Eigenvalues and right eigenvectors returned by [`eig`].
#[derive(Clone, Debug)]
pub struct Eig {
    pub eigenvalues: Array,
    pub eigenvectors: Array,
}

/// Eigenvalues returned by [`eigvals`].
pub type EigVals = Array;

// Type Promotion & Casting Helpers (zero `crate::ufunc` / `kernels::typed`)

/// The dtypes of products: those of [`ensure_numeric`] and `float128`.
fn ensure_product(d: DType) -> Result<()> {
    match d {
        DType::F128 => Ok(()),
        d => ensure_numeric(d),
    }
}

fn ensure_numeric(d: DType) -> Result<()> {
    d.number("linear algebra")
}

/// Common promoted dtype across numeric `dtypes` using `promote_types`.
fn common_product_dtype(dtypes: &[DType]) -> Result<DType> {
    let Some((&first, rest)) = dtypes.split_first() else {
        return Err(Error::Empty);
    };
    ensure_product(first)?;
    let mut cur = first;
    for &d in rest {
        ensure_product(d)?;
        cur = promote_types(cur, d)?;
    }
    Ok(cur)
}

/// Returns `(work_dtype, real_dtype)` for floating-point linear algebra.
/// Single precision (`F32`/`C64`) is preserved when all inputs are `F32`/`C64`.
fn linalg_float_dtype(inputs: &[&Array]) -> Result<(DType, DType)> {
    if inputs.is_empty() {
        return Err(Error::Empty);
    }
    for a in inputs {
        ensure_numeric(a.dtype())?;
        if a.dtype() == DType::F16 {
            return Err(Error::dtype("array type float16 is unsupported in linalg"));
        }
    }
    let is_complex = inputs.iter().any(|a| a.dtype().is_complex());
    let is_single = inputs
        .iter()
        .all(|a| matches!(a.dtype(), DType::F32 | DType::C64));
    Ok(match (is_complex, is_single) {
        (true, true) => (DType::C64, DType::F32),
        (true, false) => (DType::C128, DType::F64),
        (false, true) => (DType::F32, DType::F32),
        (false, false) => (DType::F64, DType::F64),
    })
}

fn check_stacked(a: &Array) -> Result<()> {
    if a.ndim() < 2 {
        return Err(Error::LinAlg(format!(
            "{}-dimensional array given. Array must be at least two-dimensional",
            a.ndim()
        )));
    }
    Ok(())
}

fn check_square(a: &Array) -> Result<()> {
    check_stacked(a)?;
    let nd = a.ndim();
    if a.shape()[nd - 2] != a.shape()[nd - 1] {
        return Err(Error::linalg(
            "Last 2 dimensions of the array must be square",
        ));
    }
    Ok(())
}

fn cast_array(a: &Array, target: DType) -> Result<Array> {
    let src = a.dtype();
    ensure_product(src)?;
    ensure_product(target)?;
    if src == target {
        return Ok(a.clone());
    }
    if src.is_complex() && !target.is_complex() {
        return Err(Error::CastError {
            from: src,
            to: target,
        });
    }
    if src == DType::F128 || target == DType::F128 {
        return a.astype(target);
    }
    macro_rules! map_from {
        ($src_ty:ty) => {
            match target {
                DType::Bool => a.map_unary(|x: $src_ty| Cast::<RawBool>::cast(x)),
                DType::I8 => a.map_unary(|x: $src_ty| Cast::<i8>::cast(x)),
                DType::U8 => a.map_unary(|x: $src_ty| Cast::<u8>::cast(x)),
                DType::I16 => a.map_unary(|x: $src_ty| Cast::<i16>::cast(x)),
                DType::U16 => a.map_unary(|x: $src_ty| Cast::<u16>::cast(x)),
                DType::I32 => a.map_unary(|x: $src_ty| Cast::<i32>::cast(x)),
                DType::U32 => a.map_unary(|x: $src_ty| Cast::<u32>::cast(x)),
                DType::I64 => a.map_unary(|x: $src_ty| Cast::<i64>::cast(x)),
                DType::U64 => a.map_unary(|x: $src_ty| Cast::<u64>::cast(x)),
                DType::F16 => a.map_unary(|x: $src_ty| Cast::<f16>::cast(x)),
                DType::F32 => a.map_unary(|x: $src_ty| Cast::<f32>::cast(x)),
                DType::F64 => a.map_unary(|x: $src_ty| Cast::<f64>::cast(x)),
                DType::C64 => a.map_unary(|x: $src_ty| Complex::new(Cast::<f32>::cast(x), 0.0)),
                DType::C128 => a.map_unary(|x: $src_ty| Complex::new(Cast::<f64>::cast(x), 0.0)),
                crate::dtype::not_numeric!() => unreachable!(),
            }
        };
    }
    match src {
        DType::Bool => map_from!(RawBool),
        DType::I8 => map_from!(i8),
        DType::U8 => map_from!(u8),
        DType::I16 => map_from!(i16),
        DType::U16 => map_from!(u16),
        DType::I32 => map_from!(i32),
        DType::U32 => map_from!(u32),
        DType::I64 => map_from!(i64),
        DType::U64 => map_from!(u64),
        DType::F16 => map_from!(f16),
        DType::F32 => map_from!(f32),
        DType::F64 => map_from!(f64),
        DType::C64 => match target {
            DType::C128 => a.map_unary(|z: Complex<f32>| Complex::new(z.re as f64, z.im as f64)),
            _ => unreachable!(),
        },
        DType::C128 => match target {
            DType::C64 => a.map_unary(|z: Complex<f64>| Complex::new(z.re as f32, z.im as f32)),
            _ => unreachable!(),
        },
        crate::dtype::not_numeric!() => unreachable!(),
    }
}

fn c_copy_if_needed(a: &Array) -> Result<Array> {
    if a.is_c_contiguous() {
        Ok(a.clone())
    } else {
        a.try_copy(Order::C)
    }
}

/// The elements of an array that is C-contiguous and of dtype `T`, as the copies above make it.
fn c_slice<T: Item>(a: &Array) -> Result<&[T]> {
    a.as_slice().ok_or(Error::InvalidValue)
}

/// Where label `l` is in `labels`.
fn pos<T: PartialEq>(labels: &[T], l: &T) -> Result<usize> {
    labels
        .iter()
        .position(|x| x == l)
        .ok_or(Error::InvalidValue)
}

fn reshape_c(a: &Array, shape: &[usize]) -> Result<Array> {
    let c = c_copy_if_needed(a)?;
    c.reshape(shape).ok_or(Error::ShapeMismatch)
}

fn make_intp_array(data: Vec<usize>, shape: &[usize]) -> Result<Array> {
    if size_of::<usize>() == 8 {
        let v: Vec<i64> = data.into_iter().map(|x| x as i64).collect();
        Array::from_vec(v, shape)
    } else {
        let v: Vec<i32> = data.into_iter().map(|x| x as i32).collect();
        Array::from_vec(v, shape)
    }
}

fn array_to_c_vec<T: Item>(a: &Array) -> Result<Vec<T>> {
    a.to_vec::<T>().ok_or(Error::IncompatibleDType {
        expected: T::DTYPE,
        got: a.dtype(),
    })
}

fn multiply_broadcast(a: &Array, b: &Array, run: DType) -> Result<Array> {
    let a = cast_array(a, run)?;
    let b = cast_array(b, run)?;
    macro_rules! mul_t {
        ($t:ty, $op:expr) => {
            a.map_binary::<$t, $t, $t>(&b, $op)
        };
    }
    match run {
        DType::Bool => mul_t!(RawBool, |x, y| x.multiply(y)),
        DType::I8 => mul_t!(i8, |x, y| x.multiply(y)),
        DType::U8 => mul_t!(u8, |x, y| x.multiply(y)),
        DType::I16 => mul_t!(i16, |x, y| x.multiply(y)),
        DType::U16 => mul_t!(u16, |x, y| x.multiply(y)),
        DType::I32 => mul_t!(i32, |x, y| x.multiply(y)),
        DType::U32 => mul_t!(u32, |x, y| x.multiply(y)),
        DType::I64 => mul_t!(i64, |x, y| x.multiply(y)),
        DType::U64 => mul_t!(u64, |x, y| x.multiply(y)),
        DType::F16 => mul_t!(f16, |x: f16, y: f16| f16::from_f32(x.to_f32() * y.to_f32())),
        DType::F32 => mul_t!(f32, |x, y| x * y),
        DType::F64 => mul_t!(f64, |x, y| x * y),
        DType::C64 => mul_t!(Complex<f32>, |x, y| x * y),
        DType::C128 => mul_t!(Complex<f64>, |x, y| x * y),
        DType::F128 => mul_t!(f128, |x, y| x * y),
        d => Err(Error::UnsupportedDType {
            op: "multiply",
            dtype: d,
        }),
    }
}

// Products & Contractions

/// Matrix / vector product (`matmul`, `dot`, `inner`, `vdot`).
pub fn product(what: Product, a: &Array, b: &Array) -> Result<Array> {
    match what {
        Product::Matmul => matmul(a, b),
        Product::Dot => dot(a, b),
        Product::Inner => inner(a, b),
        Product::Vdot => vdot(a, b),
    }
}

trait FaerComplexScalar: crate::kernels::complex::ComplexFloat + bytemuck::Pod {
    type Faer: faer::traits::ComplexField + bytemuck::Pod;
    fn to_faer(z: Complex<Self>) -> Self::Faer;
    fn from_faer(z: Self::Faer) -> Complex<Self>;
}

impl FaerComplexScalar for f32 {
    type Faer = faer::c32;
    fn to_faer(z: Complex<f32>) -> faer::c32 {
        faer::c32::new(z.re, z.im)
    }
    fn from_faer(z: faer::c32) -> Complex<f32> {
        Complex::new(z.re, z.im)
    }
}

impl FaerComplexScalar for f64 {
    type Faer = faer::c64;
    fn to_faer(z: Complex<f64>) -> faer::c64 {
        faer::c64::new(z.re, z.im)
    }
    fn from_faer(z: faer::c64) -> Complex<f64> {
        Complex::new(z.re, z.im)
    }
}

/// Start, in C-order elements, of each matrix (of `size` elements) of an operand whose own stack
/// `stack` broadcasts to `batch`, in the C order of `batch`.
fn batch_starts(batch: &[usize], stack: &[usize], size: usize) -> Vec<usize> {
    let lead = batch.len() - stack.len();
    let mut strides = vec![0usize; batch.len()];
    let mut step = size;
    for (d, &len) in stack.iter().enumerate().rev() {
        if len != 1 {
            strides[lead + d] = step;
        }
        step *= len;
    }
    (0..batch.iter().product())
        .map(|mut rem: usize| {
            let mut at = 0;
            for (&len, &stride) in batch.iter().zip(&strides).rev() {
                at += (rem % len) * stride;
                rem /= len;
            }
            at
        })
        .collect()
}

/// `[m, k] @ [k, n]` for the C-order matrices of `a` and `b` at each pair of `starts`, summing
/// over `k` in order. `m * n` must not be 0.
fn matmul_loop<T: Copy>(
    a: &[T],
    b: &[T],
    starts: &[(usize, usize)],
    [m, k, n]: [usize; 3],
    zero: T,
    mul_add: impl Fn(T, T, T) -> T,
) -> Vec<T> {
    let mut out = vec![zero; starts.len() * m * n];
    for (o, &(sa, sb)) in out.chunks_exact_mut(m * n).zip(starts) {
        for (i, row) in o.chunks_exact_mut(n).enumerate() {
            for l in 0..k {
                let x = a[sa + i * k + l];
                for (r, &y) in row.iter_mut().zip(&b[sb + l * n..sb + (l + 1) * n]) {
                    *r = mul_add(*r, x, y);
                }
            }
        }
    }
    out
}

/// A matrix times a vector, `[m, k, n]` with `n == 1` or `m == 1`, by the kernels for it rather
/// than a matrix product: these loops are bound by memory and want every thread. `x` and `y` hold their operands in C order, or their transposes where `t`.
fn matrix_vector<T: crate::kernels::element::Element + Send + Sync>(
    x: &[T],
    y: &[T],
    [m, k, n]: [usize; 3],
    [ta, tb]: [bool; 2],
) -> Vec<T> {
    use crate::kernels::reduce::{rows_dot, weighted_rows};
    if m == 1 && n == 1 {
        // Two vectors: `dot`, which shares one long row among threads too.
        vec![crate::kernels::reduce::dot(x, y)]
    } else if n == 1 {
        // x @ y: the rows of x (C order) against y, or y weighting the rows of x's transpose.
        if ta {
            weighted_rows(x, y, k, m)
        } else {
            rows_dot(x, y, m, k)
        }
    } else if tb {
        // x @ y with y the transpose of n rows of k: each row against x.
        rows_dot(y, x, n, k)
    } else {
        weighted_rows(y, x, k, n)
    }
}

/// `s` as a `rows` by `cols` matrix for faer; `t` if `s` holds its transpose in C order (`x.T` of a
/// C-contiguous `x`), which faer then reads through `.transpose()`, with no copy.
fn faer_view<E>(s: &[E], rows: usize, cols: usize, t: bool) -> MatRef<'_, E> {
    if t {
        MatRef::from_row_major_slice(s, cols, rows).transpose()
    } else {
        MatRef::from_row_major_slice(s, rows, cols)
    }
}

/// [`matmul_loop`] with faer's matrix product, for float and complex elements.
fn matmul_faer<E: faer::traits::ComplexField + Copy + Send + Sync>(
    a: &[E],
    b: &[E],
    starts: &[(usize, usize)],
    [m, k, n]: [usize; 3],
    [ta, tb]: [bool; 2],
    zero: E,
    one: E,
) -> Vec<E> {
    let mut out = vec![zero; starts.len() * m * n];
    let work = m.saturating_mul(k).saturating_mul(n);
    let threads =
        |units: usize| par::count_for(units, par::GEMM_GRAIN.div_ceil((work / units).max(1)));
    let product = |o: MatMut<'_, E>, a: MatRef<'_, E>, b: MatRef<'_, E>| {
        faer::linalg::matmul::matmul(o, Accum::Replace, a, b, one, Par::Seq);
    };
    // The elements are the same sums over `k`, rounded at the same places, however the result
    // is cut for the threads, so they do not change a bit.
    if starts.len() > 1 {
        // Whole matrices of a stack.
        let grain = par::GEMM_GRAIN.div_ceil(work.max(1));
        par::chunks(&mut out, m * n, grain, true, |first, part| {
            for (o, &(sa, sb)) in part.chunks_exact_mut(m * n).zip(&starts[first..]) {
                product(
                    MatMut::from_row_major_slice_mut(o, m, n),
                    faer_view(&a[sa..sa + m * k], m, k, ta),
                    faer_view(&b[sb..sb + k * n], k, n, tb),
                );
            }
        });
        return out;
    }
    // One product keeps the arithmetic units of a core busy; those of a stack are often small
    // and gain from the second thread.
    let _cores = par::OnCores::only();
    let (sa, sb) = starts[0];
    let a = faer_view(&a[sa..sa + m * k], m, k, ta);
    let b = faer_view(&b[sb..sb + k * n], k, n, tb);
    // Strips of columns, several for each thread: the part of `b` behind a narrow one stays in
    // the cache, and a thread that is late leaves its strips to the others. They begin at whole
    // registers of any processor's kernel. A result with few columns is cut into rows.
    const STRIP: usize = 48;
    let by_columns = n >= m || n >= 2 * STRIP * threads(n);
    let units = if by_columns { n } else { m };
    let count = match threads(units) {
        1 => 1,
        threads => 4 * threads,
    };
    let mut rest = MatMut::from_row_major_slice_mut(&mut out, m, n);
    let mut pieces = Vec::with_capacity(count);
    let mut from = 0;
    for i in 1..=count {
        let to = match i == count {
            true => units,
            false => (units * i / count).next_multiple_of(STRIP).min(units),
        };
        if to == from {
            continue;
        }
        let (part, tail) = match by_columns {
            true => rest.split_at_col_mut(to - from),
            false => rest.split_at_row_mut(to - from),
        };
        rest = tail;
        pieces.push(match by_columns {
            true => (part, a, b.subcols(from, to - from)),
            false => (part, a.subrows(from, to - from), b),
        });
        from = to;
    }
    par::each(pieces, |_, (o, a, b)| product(o, a, b));
    out
}

fn matmul_complex<F: FaerComplexScalar>(
    a: &[Complex<F>],
    b: &[Complex<F>],
    starts: &[(usize, usize)],
    dims: [usize; 3],
    big: bool,
) -> Vec<Complex<F>>
where
    F::Faer: Send + Sync,
{
    if let [1, k, 1] = dims {
        let dot = |&(i, j): &(usize, usize)| {
            crate::kernels::reduce::dot_complex(&a[i..i + k], &b[j..j + k], false)
        };
        return starts.iter().map(dot).collect();
    }
    if !big {
        return matmul_loop(a, b, starts, dims, Complex::zero(), |o, x, y| o + x * y);
    }
    let zero = F::to_faer(Complex::zero());
    let one = F::to_faer(Complex::new(F::ONE, F::ZERO));
    matmul_faer(
        bytemuck::cast_slice(a),
        bytemuck::cast_slice(b),
        starts,
        dims,
        [false; 2],
        zero,
        one,
    )
    .into_iter()
    .map(F::from_faer)
    .collect()
}

/// Multiplications from which faer's matrix product beats the plain loop.
const GEMM_FROM: usize = 6 * 6 * 6;

/// `numpy.matmul`: matrix product of two arrays with stacked broadcasting up to 64D.
pub fn matmul(a: &Array, b: &Array) -> Result<Array> {
    if a.ndim() == 0 || b.ndim() == 0 {
        return Err(Error::ShapeMismatch);
    }
    let run = common_product_dtype(&[a.dtype(), b.dtype()])?;
    if run == DType::F16 {
        // NumPy's float16 matmul accumulates in float32.
        return narrow_report(matmul(&widen(a)?, &widen(b)?)?, "matmul");
    }
    let a = cast_array(a, run)?;
    let b = cast_array(b, run)?;

    let a_1d = a.ndim() == 1;
    let b_1d = b.ndim() == 1;
    // A vector is a row on the left and a column on the right; its C order is that of the matrix.
    let a_shape = if a_1d {
        vec![1, a.shape()[0]]
    } else {
        a.shape().to_vec()
    };
    let b_shape = if b_1d {
        vec![b.shape()[0], 1]
    } else {
        b.shape().to_vec()
    };
    let (Some((stack_a, &[am, ak])), Some((stack_b, &[bk, bn]))) =
        (a_shape.split_last_chunk(), b_shape.split_last_chunk())
    else {
        return Err(Error::ShapeMismatch);
    };
    if ak != bk {
        return Err(Error::ShapeMismatch);
    }
    let batch = broadcast_shapes(stack_a, stack_b)?;

    let mut out_shape = batch.to_vec();
    if !a_1d {
        out_shape.push(am);
    }
    if !b_1d {
        out_shape.push(bn);
    }
    if out_shape.len() > MAX_NDIM {
        return Err(Error::TooManyDims(out_shape.len()));
    }
    if out_shape.contains(&0) || ak == 0 {
        return Array::zeros(run, &out_shape, Order::C);
    }

    let big = am.saturating_mul(ak).saturating_mul(bn) >= GEMM_FROM;
    // `x.T @ y` of a C-contiguous `x`: faer takes `x` itself and transposes it, instead of a copy of `x.T`.
    let faer_floats = big && batch.is_empty() && matches!(run, DType::F32 | DType::F64);
    let transposed = |x: &Array| -> Option<Array> {
        let t = x.t();
        (faer_floats && x.ndim() == 2 && !x.is_c_contiguous() && t.is_c_contiguous()).then_some(t)
    };
    let (a_t, b_t) = (transposed(&a), transposed(&b));
    let flags = [a_t.is_some(), b_t.is_some()];
    let a_c = match a_t {
        Some(t) => t,
        None => c_copy_if_needed(&a)?,
    };
    let b_c = match b_t {
        Some(t) => t,
        None => c_copy_if_needed(&b)?,
    };
    let starts: Vec<(usize, usize)> = batch_starts(&batch, stack_a, am * ak)
        .into_iter()
        .zip(batch_starts(&batch, stack_b, ak * bn))
        .collect();
    crate::memory::check(
        starts.len().saturating_mul(am).saturating_mul(bn),
        run.size(),
    )?;
    let dims = [am, ak, bn];

    macro_rules! exact {
        ($t:ty) => {{
            let (x, y) = (c_slice::<$t>(&a_c)?, c_slice::<$t>(&b_c)?);
            let mul_add = |o: $t, x: $t, y: $t| o.add(x.multiply(y));
            matmul_loop(x, y, &starts, dims, <$t>::default(), mul_add)
        }};
    }
    macro_rules! float {
        ($t:ty) => {{
            let (x, y) = (c_slice::<$t>(&a_c)?, c_slice::<$t>(&b_c)?);
            if big && batch.is_empty() && (bn == 1 || am == 1) {
                matrix_vector(x, y, dims, flags)
            } else if big {
                matmul_faer(x, y, &starts, dims, flags, 0.0, 1.0)
            } else {
                matmul_loop(x, y, &starts, dims, 0.0, |o: $t, x: $t, y: $t| o + x * y)
            }
        }};
    }
    macro_rules! complex {
        ($t:ty) => {{
            let (x, y) = (c_slice::<Complex<$t>>(&a_c)?, c_slice::<Complex<$t>>(&b_c)?);
            matmul_complex::<$t>(x, y, &starts, dims, big)
        }};
    }
    reporting_arithmetic("matmul", || match run {
        DType::Bool => Array::from_vec(exact!(RawBool), &out_shape),
        DType::I8 => Array::from_vec(exact!(i8), &out_shape),
        DType::U8 => Array::from_vec(exact!(u8), &out_shape),
        DType::I16 => Array::from_vec(exact!(i16), &out_shape),
        DType::U16 => Array::from_vec(exact!(u16), &out_shape),
        DType::I32 => Array::from_vec(exact!(i32), &out_shape),
        DType::U32 => Array::from_vec(exact!(u32), &out_shape),
        DType::I64 => Array::from_vec(exact!(i64), &out_shape),
        DType::U64 => Array::from_vec(exact!(u64), &out_shape),
        DType::F32 => Array::from_vec(float!(f32), &out_shape),
        DType::F64 => Array::from_vec(float!(f64), &out_shape),
        DType::C64 => Array::from_vec(complex!(f32), &out_shape),
        DType::C128 => Array::from_vec(complex!(f64), &out_shape),
        DType::F128 => {
            let (x, y) = (c_slice::<f128>(&a_c)?, c_slice::<f128>(&b_c)?);
            let mul_add = |o: f128, x: f128, y: f128| o + x * y;
            let v = matmul_loop(x, y, &starts, dims, f128::from_bits(0), mul_add);
            crate::float128::report_sums(&v, [x, y], "matmul")?;
            Array::from_vec(v, &out_shape)
        }
        d => Err(Error::UnsupportedDType {
            op: "matmul",
            dtype: d,
        }),
    })
}

fn flat_dot_sum(a: &Array, b: &Array, run: DType, conjugate_a: bool) -> Result<Array> {
    if run == DType::F16 {
        let wide = flat_dot_sum(&widen(a)?, &widen(b)?, DType::F32, conjugate_a)?;
        return narrow_report(wide, "dot");
    }
    if a.is_empty() {
        return Array::zeros(run, &[], Order::C);
    }
    let ready = |a: &Array| a.dtype() == run && a.is_c_contiguous();
    let (a_cast, b_cast);
    let (a_c, b_c) = if ready(a) && ready(b) {
        (a, b)
    } else {
        a_cast = c_copy_if_needed(&cast_array(a, run)?)?;
        b_cast = c_copy_if_needed(&cast_array(b, run)?)?;
        (&a_cast, &b_cast)
    };
    macro_rules! sum_t {
        ($t:ty) => {{
            let sa = c_slice::<$t>(a_c)?;
            let sb = c_slice::<$t>(b_c)?;
            let acc = crate::kernels::reduce::dot(sa, sb);
            Array::from_vec(vec![acc], &[])
        }};
    }
    reporting_arithmetic("dot", || match run {
        DType::Bool => sum_t!(RawBool),
        DType::I8 => sum_t!(i8),
        DType::U8 => sum_t!(u8),
        DType::I16 => sum_t!(i16),
        DType::U16 => sum_t!(u16),
        DType::I32 => sum_t!(i32),
        DType::U32 => sum_t!(u32),
        DType::I64 => sum_t!(i64),
        DType::U64 => sum_t!(u64),
        DType::F32 => sum_t!(f32),
        DType::F64 => sum_t!(f64),
        DType::C64 => {
            let sa = c_slice::<Complex<f32>>(a_c)?;
            let sb = c_slice::<Complex<f32>>(b_c)?;
            let acc = crate::kernels::reduce::dot_complex(sa, sb, conjugate_a);
            Array::from_vec(vec![acc], &[])
        }
        DType::C128 => {
            let sa = c_slice::<Complex<f64>>(a_c)?;
            let sb = c_slice::<Complex<f64>>(b_c)?;
            let acc = crate::kernels::reduce::dot_complex(sa, sb, conjugate_a);
            Array::from_vec(vec![acc], &[])
        }
        DType::F128 => {
            let (x, y) = (c_slice::<f128>(a_c)?, c_slice::<f128>(b_c)?);
            let pairs = x.iter().zip(y);
            let sum = pairs.fold(f128::from_bits(0), |s, (&x, &y)| s + x * y);
            crate::float128::report_sums(&[sum], [x, y], "dot")?;
            Array::from_vec(vec![sum], &[])
        }
        _ => unreachable!(),
    })
}

/// Checks that the last axis of `a` has the length of `axis` of `b`.
fn aligned(a: &Array, b: &Array, axis: usize) -> Result<()> {
    let (last, n) = (a.ndim() - 1, b.shape()[axis]);
    if a.shape()[last] != n {
        return Err(Error::Value(format!(
            "shapes {} and {} not aligned: {} (dim {last}) != {n} (dim {axis})",
            shape_text(a.shape()),
            shape_text(b.shape()),
            a.shape()[last],
        )));
    }
    Ok(())
}

/// `numpy.dot`: full N-D dot product matching NumPy semantics.
pub fn dot(a: &Array, b: &Array) -> Result<Array> {
    let run = common_product_dtype(&[a.dtype(), b.dtype()])?;
    if a.ndim() > 0 && b.ndim() > 0 {
        aligned(a, b, b.ndim().saturating_sub(2))?;
    }
    match (a.ndim(), b.ndim()) {
        (0, _) | (_, 0) => reporting_arithmetic("dot", || multiply_broadcast(a, b, run)),
        (1, 1) => flat_dot_sum(a, b, run, false),
        (2, 2) => matmul(a, b),
        (na, 1) => tensordot(a, b, &[na - 1], &[0]),
        (na, nb) => tensordot(a, b, &[na - 1], &[nb - 2]),
    }
}

/// `numpy.vdot`: flattened dot product conjugating the first argument when complex.
pub fn vdot(a: &Array, b: &Array) -> Result<Array> {
    let run = common_product_dtype(&[a.dtype(), b.dtype()])?;
    if a.len() != b.len() {
        return Err(Error::ShapeMismatch);
    }
    // NumPy's `vdot` never reports floating-point errors.
    silently(|| flat_dot_sum(a, b, run, true))
}

/// `numpy.inner`: inner product over the last axes of `a` and `b`.
pub fn inner(a: &Array, b: &Array) -> Result<Array> {
    let run = common_product_dtype(&[a.dtype(), b.dtype()])?;
    if a.ndim() == 0 || b.ndim() == 0 {
        return reporting_arithmetic("dot", || multiply_broadcast(a, b, run));
    }
    aligned(a, b, b.ndim() - 1)?;
    if a.ndim() == 1 && b.ndim() == 1 {
        return flat_dot_sum(a, b, run, false);
    }
    tensordot(a, b, &[a.ndim() - 1], &[b.ndim() - 1])
}

/// `numpy.outer`: outer product of two arrays (flattened in C-order if non-1D).
pub fn outer(a: &Array, b: &Array) -> Result<Array> {
    let run = common_product_dtype(&[a.dtype(), b.dtype()])?;
    // Before the operands are cast and flattened, which may copy them.
    crate::memory::check(a.len().saturating_mul(b.len()), run.size())?;
    let a = cast_array(a, run)?;
    let b = cast_array(b, run)?;
    let a_flat = reshape_c(&a, &[a.len(), 1])?;
    let b_flat = reshape_c(&b, &[1, b.len()])?;
    reporting_arithmetic("multiply", || multiply_broadcast(&a_flat, &b_flat, run))
}

/// `numpy.cross`: cross product of length-3 vectors along `axis`, broadcasting remaining axes.
pub fn cross(a: &Array, b: &Array, axis: isize) -> Result<Array> {
    cross_axes(a, b, axis, axis, axis)
}

/// [`cross`] of vectors on `axis_a` of `a` and `axis_b` of `b`, with the products on `axis_out`.
pub fn cross_axes(
    a: &Array,
    b: &Array,
    axis_a: isize,
    axis_b: isize,
    axis_out: isize,
) -> Result<Array> {
    if a.ndim() == 0 || b.ndim() == 0 {
        return Err(Error::Value(format!(
            "Input arrays must be at least 1-dimensional, but a.ndim = {} and b.ndim = {}",
            a.ndim(),
            b.ndim()
        )));
    }
    let ax_a = resolve_axis(axis_a, a.ndim())?;
    let ax_b = resolve_axis(axis_b, b.ndim())?;
    let (n_a, n_b) = (a.shape()[ax_a], b.shape()[ax_b]);
    if n_a != 3 || n_b != 3 {
        return Err(Error::Value(format!(
            "Both input arrays must be (arrays of) 3-dimensional vectors, but they are {n_a} and \
             {n_b} dimensional instead."
        )));
    }
    let run = common_product_dtype(&[a.dtype(), b.dtype()])?;
    if run == DType::Bool {
        return Err(Error::InvalidValue);
    }
    let a = cast_array(a, run)?;
    let b = cast_array(b, run)?;

    let move_last = |x: &Array, ax: usize| -> Result<Array> {
        let mut perm: Vec<usize> = (0..x.ndim()).filter(|&i| i != ax).collect();
        perm.push(ax);
        x.permute(&perm)
    };
    let a_m = move_last(&a, ax_a)?;
    let b_m = move_last(&b, ax_b)?;
    let moved_shape = broadcast_shapes(a_m.shape(), b_m.shape())?;
    let ndim = moved_shape.len();
    let a_b = a_m.broadcast_to(&moved_shape)?;
    let b_b = b_m.broadcast_to(&moved_shape)?;

    let out_ax = resolve_axis(axis_out, ndim)?;
    let mut final_shape = moved_shape[..ndim - 1].to_vec();
    final_shape.insert(out_ax, 3);
    if final_shape.contains(&0) {
        return Array::zeros(run, &final_shape, Order::C);
    }
    // Rows of 3, in the order of `moved_shape`; the vector axis then moves to `out_ax`.
    let (a_c, b_c) = (a_b.try_copy(Order::C)?, b_b.try_copy(Order::C)?);
    macro_rules! rows {
        ($t:ty, $f:expr) => {{
            let (x, y) = (c_slice::<$t>(&a_c)?, c_slice::<$t>(&b_c)?);
            let mut v = Vec::with_capacity(x.len());
            for (p, q) in x.chunks_exact(3).zip(y.chunks_exact(3)) {
                for (k, l) in [(1, 2), (2, 0), (0, 1)] {
                    v.push($f(p[k], q[l], p[l], q[k]));
                }
            }
            Array::from_vec(v, &moved_shape)?
        }};
    }
    macro_rules! real {
        ($t:ty) => {
            rows!($t, |ak: $t, bl: $t, al: $t, bk: $t| ak
                .multiply(bl)
                .subtract(al.multiply(bk)))
        };
    }
    macro_rules! complex {
        ($t:ty) => {
            rows!(Complex<$t>, |ak: Complex<$t>, bl, al, bk| ak * bl - al * bk)
        };
    }
    let moved = match run {
        DType::I8 => real!(i8),
        DType::U8 => real!(u8),
        DType::I16 => real!(i16),
        DType::U16 => real!(u16),
        DType::I32 => real!(i32),
        DType::U32 => real!(u32),
        DType::I64 => real!(i64),
        DType::U64 => real!(u64),
        DType::F32 => real!(f32),
        DType::F64 => real!(f64),
        DType::C64 => complex!(f32),
        DType::C128 => complex!(f64),
        DType::F128 => rows!(f128, |ak: f128, bl, al, bk| ak * bl - al * bk),
        _ => return Err(Error::InvalidValue),
    };
    let perm: Vec<usize> = (0..out_ax)
        .chain([ndim - 1])
        .chain(out_ax..ndim - 1)
        .collect();
    moved.permute(&perm)?.try_copy(Order::C)
}

/// `numpy.linalg.matvec`: matrix-vector product `(..., m, n) @ (..., n) -> (..., m)`.
pub fn matvec(a: &Array, b: &Array) -> Result<Array> {
    if a.ndim() < 2 || b.ndim() < 1 {
        return Err(Error::ShapeMismatch);
    }
    let mut b_shape = b.shape().to_vec();
    let mut b_strides = b.strides().to_vec();
    b_shape.push(1);
    b_strides.push(0);
    let b_mat = b.view(0, &b_shape, &b_strides)?;
    let res = matmul(a, &b_mat)?;
    let nd = res.ndim();
    let squeezed: Vec<usize> = res.shape()[..nd - 1].to_vec();
    reshape_c(&res, &squeezed)
}

/// `numpy.vecmat`: vector-matrix product `(..., n) @ (..., n, m) -> (..., m)`, conjugating `a`
/// when complex.
pub fn vecmat(a: &Array, b: &Array) -> Result<Array> {
    if a.ndim() < 1 || b.ndim() < 2 {
        return Err(Error::ShapeMismatch);
    }
    let mut a_shape = a.shape().to_vec();
    let mut a_strides = a.strides().to_vec();
    let pos = a.ndim() - 1;
    a_shape.insert(pos, 1);
    a_strides.insert(pos, 0);
    let a_mat = a.view(0, &a_shape, &a_strides)?;
    let a_mat = match a.dtype().is_complex() {
        true => call(Ufunc::Conjugate, &[Arg::Array(&a_mat)], None)?.array,
        false => a_mat,
    };
    let res = matmul(&a_mat, b)?;
    let nd = res.ndim();
    let mut squeezed = res.shape()[..nd - 2].to_vec();
    squeezed.push(res.shape()[nd - 1]);
    reshape_c(&res, &squeezed)
}

/// `numpy.linalg.vecdot`: vector dot product along `axis` (conjugating `a` when complex).
pub fn vecdot(a: &Array, b: &Array, axis: isize) -> Result<Array> {
    if a.ndim() == 0 || b.ndim() == 0 {
        return Err(Error::ShapeMismatch);
    }
    let ax_a = resolve_axis(axis, a.ndim())?;
    let ax_b = resolve_axis(axis, b.ndim())?;
    let k = a.shape()[ax_a];
    if k != b.shape()[ax_b] {
        return Err(Error::ShapeMismatch);
    }
    let run = common_product_dtype(&[a.dtype(), b.dtype()])?;
    if run == DType::F16 {
        return narrow_report(vecdot(&widen(a)?, &widen(b)?, axis)?, "vecdot");
    }
    let a = cast_array(a, run)?;
    let b = cast_array(b, run)?;

    let move_last = |x: &Array, ax: usize| -> Result<Array> {
        let mut perm: Vec<usize> = (0..x.ndim()).filter(|&i| i != ax).collect();
        perm.push(ax);
        x.permute(&perm)
    };
    let a_m = move_last(&a, ax_a)?;
    let b_m = move_last(&b, ax_b)?;
    let batch = broadcast_shapes(
        &a_m.shape()[..a_m.ndim() - 1],
        &b_m.shape()[..b_m.ndim() - 1],
    )?;
    let mut bcast_shape = batch.to_vec();
    bcast_shape.push(k);
    if batch.contains(&0) || k == 0 {
        return Array::zeros(run, &batch, Order::C);
    }
    let (a_c, b_c) = (c_copy_if_needed(&a_m)?, c_copy_if_needed(&b_m)?);
    let sa = batch_starts(&batch, &a_m.shape()[..a_m.ndim() - 1], k);
    let sb = batch_starts(&batch, &b_m.shape()[..b_m.ndim() - 1], k);

    macro_rules! sum_lanes {
        ($t:ty, $f:expr) => {{
            let (x, y) = (c_slice::<$t>(&a_c)?, c_slice::<$t>(&b_c)?);
            let sums = sa.iter().zip(&sb).map(|(&i, &j)| {
                let pairs = x[i..i + k].iter().zip(&y[j..j + k]);
                pairs.fold(<$t>::default(), |acc, (&p, &q)| $f(acc, p, q))
            });
            Array::from_vec(sums.collect(), &batch)
        }};
    }
    macro_rules! dot_lanes {
        (conj $t:ty) => {{
            let (x, y) = (c_slice::<Complex<$t>>(&a_c)?, c_slice(&b_c)?);
            let lanes = sa.iter().zip(&sb).map(|(&i, &j)| {
                crate::kernels::reduce::dot_complex(&x[i..i + k], &y[j..j + k], true)
            });
            Array::from_vec(lanes.collect(), &batch)
        }};
        ($t:ty) => {{
            let (x, y) = (c_slice::<$t>(&a_c)?, c_slice::<$t>(&b_c)?);
            let starts: Vec<(usize, usize)> = sa.iter().copied().zip(sb.iter().copied()).collect();
            Array::from_vec(crate::kernels::reduce::dots(x, y, &starts, k), &batch)
        }};
    }
    reporting_arithmetic("vecdot", || match run {
        DType::Bool => sum_lanes!(RawBool, |acc: RawBool, x: RawBool, y: RawBool| acc
            .add(x.multiply(y))),
        DType::I8 => sum_lanes!(i8, |acc: i8, x: i8, y: i8| acc.add(x.multiply(y))),
        DType::U8 => sum_lanes!(u8, |acc: u8, x: u8, y: u8| acc.add(x.multiply(y))),
        DType::I16 => sum_lanes!(i16, |acc: i16, x: i16, y: i16| acc.add(x.multiply(y))),
        DType::U16 => sum_lanes!(u16, |acc: u16, x: u16, y: u16| acc.add(x.multiply(y))),
        DType::I32 => sum_lanes!(i32, |acc: i32, x: i32, y: i32| acc.add(x.multiply(y))),
        DType::U32 => sum_lanes!(u32, |acc: u32, x: u32, y: u32| acc.add(x.multiply(y))),
        DType::I64 => sum_lanes!(i64, |acc: i64, x: i64, y: i64| acc.add(x.multiply(y))),
        DType::U64 => sum_lanes!(u64, |acc: u64, x: u64, y: u64| acc.add(x.multiply(y))),
        // Floats: the dot kernel, with partial sums in vector lanes (as BLAS, which NumPy uses).
        // Below 32 elements the dot kernel's order is the plain running sum anyway.
        DType::F32 if k < 32 => sum_lanes!(f32, |acc: f32, x: f32, y: f32| acc + x * y),
        DType::F64 if k < 32 => sum_lanes!(f64, |acc: f64, x: f64, y: f64| acc + x * y),
        DType::F128 => sum_lanes!(f128, |acc: f128, x: f128, y: f128| acc + x * y),
        DType::F32 => dot_lanes!(f32),
        DType::F64 => dot_lanes!(f64),
        DType::C64 => dot_lanes!(conj f32),
        DType::C128 => dot_lanes!(conj f64),
        d => Err(Error::UnsupportedDType {
            op: "vecdot",
            dtype: d,
        }),
    })
}

/// `numpy.kron`: Kronecker product of two arrays.
pub fn kron(a: &Array, b: &Array) -> Result<Array> {
    let run = common_product_dtype(&[a.dtype(), b.dtype()])?;
    let ndim = a.ndim().max(b.ndim());
    if ndim == 0 {
        return multiply_broadcast(a, b, run);
    }
    // Before the operands are cast and laid out, which may copy them.
    crate::memory::check(a.len().saturating_mul(b.len()), run.size())?;
    let a = cast_array(a, run)?;
    let b = cast_array(b, run)?;

    let mut pa = vec![1usize; ndim];
    let mut pb = vec![1usize; ndim];
    pa[ndim - a.ndim()..].copy_from_slice(a.shape());
    pb[ndim - b.ndim()..].copy_from_slice(b.shape());
    let mut out_shape = Vec::with_capacity(ndim);
    for i in 0..ndim {
        out_shape.push(pa[i].checked_mul(pb[i]).ok_or(Error::Overflow)?);
    }
    if ndim * 2 > MAX_NDIM {
        let out = Array::zeros(run, &out_shape, Order::C)?;
        if out.is_empty() {
            return Ok(out);
        }
        let ac = c_copy_if_needed(&a)?;
        let bc = c_copy_if_needed(&b)?;
        let total = out.len();
        for idx in 0..total {
            let mut rem = idx;
            let (mut ia, mut ib) = (0usize, 0usize);
            let (mut sa_acc, mut sb_acc) = (1usize, 1usize);
            for d in (0..ndim).rev() {
                let od = out_shape[d];
                let coord = rem % od;
                rem /= od;
                let ca = coord / pb[d];
                let cb = coord % pb[d];
                ia += ca * sa_acc;
                ib += cb * sb_acc;
                sa_acc *= pa[d];
                sb_acc *= pb[d];
            }
            let va = ac.item_flat(ia)?;
            let vb = bc.item_flat(ib)?;
            let val = match run {
                DType::C64 => {
                    Scalar::C64(va.complex("kron")?.into_c64() * vb.complex("kron")?.into_c64())
                }
                DType::C128 => Scalar::C128(va.complex("kron")? * vb.complex("kron")?),
                _ => {
                    let p = va.to_f64().unwrap_or(0.0) * vb.to_f64().unwrap_or(0.0);
                    Scalar::F64(p).cast_unsafe(run)?
                }
            };
            let mut coord = vec![0usize; ndim];
            let mut r2 = idx;
            for d in (0..ndim).rev() {
                coord[d] = r2 % out_shape[d];
                r2 /= out_shape[d];
            }
            out.write_scalar(&coord, val)?;
        }
        return Ok(out);
    }

    // Interleaved 2*ndim view: [pa[0], pb[0], ..., pa[n-1], pb[n-1]] -> multiply_broadcast -> reshape.
    let mut inter_a = Vec::with_capacity(2 * ndim);
    let mut inter_b = Vec::with_capacity(2 * ndim);
    for i in 0..ndim {
        inter_a.push(pa[i]);
        inter_a.push(1);
        inter_b.push(1);
        inter_b.push(pb[i]);
    }
    let aa = reshape_c(&a, &inter_a)?;
    let bb = reshape_c(&b, &inter_b)?;
    let prod = reporting_arithmetic("multiply", || multiply_broadcast(&aa, &bb, run))?;
    reshape_c(&prod, &out_shape)
}

trait C128Ext {
    fn into_c64(self) -> Complex<f32>;
}
impl C128Ext for Complex<f64> {
    fn into_c64(self) -> Complex<f32> {
        Complex::new(self.re as f32, self.im as f32)
    }
}

/// `numpy.tensordot`: tensor contraction along `axes_a` and `axes_b`.
pub fn tensordot(a: &Array, b: &Array, axes_a: &[usize], axes_b: &[usize]) -> Result<Array> {
    if axes_a.len() != axes_b.len() {
        return Err(Error::value("shape-mismatch for sum"));
    }
    let run = common_product_dtype(&[a.dtype(), b.dtype()])?;
    let mut seen_a = vec![false; a.ndim()];
    for &ax in axes_a {
        if ax >= a.ndim() {
            return Err(Error::AxisOutOfRange {
                axis: ax,
                ndim: a.ndim(),
            });
        }
        if std::mem::replace(&mut seen_a[ax], true) {
            return Err(Error::InvalidValue);
        }
    }
    let mut seen_b = vec![false; b.ndim()];
    for &ax in axes_b {
        if ax >= b.ndim() {
            return Err(Error::AxisOutOfRange {
                axis: ax,
                ndim: b.ndim(),
            });
        }
        if std::mem::replace(&mut seen_b[ax], true) {
            return Err(Error::InvalidValue);
        }
    }
    for (&aa, &ab) in axes_a.iter().zip(axes_b) {
        if a.shape()[aa] != b.shape()[ab] {
            return Err(Error::value("shape-mismatch for sum"));
        }
    }

    // The result has the free axes of both; check it before they are copied next to each other.
    let free = |a: &Array, seen: &[bool]| {
        let kept = a.shape().iter().zip(seen).filter(|(_, s)| !**s);
        kept.fold(1usize, |n, (&d, _)| n.saturating_mul(d))
    };
    let count = free(a, &seen_a).saturating_mul(free(b, &seen_b));
    crate::memory::check(count, run.size())?;

    let free_a: Vec<usize> = (0..a.ndim()).filter(|ax| !seen_a[*ax]).collect();
    let free_b: Vec<usize> = (0..b.ndim()).filter(|ax| !seen_b[*ax]).collect();
    if free_a.len() + free_b.len() > MAX_NDIM {
        return Err(Error::TooManyDims(free_a.len() + free_b.len()));
    }

    let mut out_shape = Vec::with_capacity(free_a.len() + free_b.len());
    let mut prod_fa = 1usize;
    for &ax in &free_a {
        out_shape.push(a.shape()[ax]);
        prod_fa *= a.shape()[ax];
    }
    let mut prod_fb = 1usize;
    for &ax in &free_b {
        out_shape.push(b.shape()[ax]);
        prod_fb *= b.shape()[ax];
    }
    let prod_k: usize = axes_a.iter().map(|&ax| a.shape()[ax]).product();

    let perm_a: Vec<usize> = free_a.iter().chain(axes_a).copied().collect();
    let perm_b: Vec<usize> = axes_b.iter().chain(&free_b).copied().collect();
    let a = cast_array(a, run)?.permute(&perm_a)?;
    let b = cast_array(b, run)?.permute(&perm_b)?;

    if out_shape.is_empty() {
        return flat_dot_sum(&a, &b, run, false);
    }
    let a2 = reshape_c(&a, &[prod_fa, prod_k])?;
    let b2 = reshape_c(&b, &[prod_k, prod_fb])?;
    let prod = matmul(&a2, &b2)?;
    reshape_c(&prod, &out_shape)
}

/// `numpy.linalg.multi_dot`: optimal-parenthesization matrix chain product of 2+ 1D/2D arrays.
pub fn multi_dot(arrays: &[&Array]) -> Result<Array> {
    if arrays.len() < 2 {
        return Err(Error::value("Expecting at least two arrays."));
    }
    let n = arrays.len();
    for (i, a) in arrays.iter().enumerate() {
        let nd = a.ndim();
        if nd == 0 || nd > 2 || (i > 0 && i + 1 < n && nd != 2) {
            return Err(Error::LinAlg(format!(
                "{nd}-dimensional array given. Array must be two-dimensional"
            )));
        }
    }
    let dtypes: Vec<DType> = arrays.iter().map(|a| a.dtype()).collect();
    let run = common_product_dtype(&dtypes)?;
    let casted: Vec<Array> = arrays
        .iter()
        .map(|a| cast_array(a, run))
        .collect::<Result<_>>()?;

    let mut dims = Vec::with_capacity(n + 1);
    let first = &casted[0];
    if first.ndim() == 1 {
        dims.push(1usize);
        dims.push(first.shape()[0]);
    } else {
        dims.push(first.shape()[0]);
        dims.push(first.shape()[1]);
    }
    for (i, a) in casted.iter().enumerate().skip(1) {
        let (rows, cols) = if a.ndim() == 1 {
            (a.shape()[0], 1usize)
        } else {
            (a.shape()[0], a.shape()[1])
        };
        if rows != dims[i] {
            return Err(Error::ShapeMismatch);
        }
        dims.push(cols);
    }

    if n == 2 {
        return matmul(&casted[0], &casted[1]);
    }

    let mut cost = vec![vec![0u128; n]; n];
    let mut split = vec![vec![0usize; n]; n];
    for len in 2..=n {
        for i in 0..=n - len {
            let j = i + len - 1;
            let mut best = u128::MAX;
            let mut best_k = i;
            for k in i..j {
                let c = cost[i][k].saturating_add(cost[k + 1][j]).saturating_add(
                    (dims[i] as u128) * (dims[k + 1] as u128) * (dims[j + 1] as u128),
                );
                if c < best {
                    best = c;
                    best_k = k;
                }
            }
            cost[i][j] = best;
            split[i][j] = best_k;
        }
    }

    fn eval_chain(arrays: &[Array], split: &[Vec<usize>], i: usize, j: usize) -> Result<Array> {
        if i == j {
            return Ok(arrays[i].clone());
        }
        if i + 1 == j {
            return matmul(&arrays[i], &arrays[j]);
        }
        let k = split[i][j];
        let lhs = eval_chain(arrays, split, i, k)?;
        let rhs = eval_chain(arrays, split, k + 1, j)?;
        matmul(&lhs, &rhs)
    }

    eval_chain(&casted, &split, 0, n - 1)
}

/// `numpy.einsum_path`: computes contraction order and cost report for an einsum subscript string.
pub fn einsum_path(
    subscripts: &str,
    shapes: &[&[usize]],
    optimize: impl Into<EinsumPlan>,
) -> Result<EinsumPath> {
    let spec = parse_subscripts(subscripts, shapes)?;
    kernel_einsum_path(&spec, &optimize.into())
}

fn einsum_keep_order(spec: &EinsumSpec, ops: &[&Array]) -> Vec<usize> {
    let n_out = spec.output.len();
    let mut labels = spec.output.clone();
    let summed: BTreeSet<usize> = spec.inputs.iter().flatten().copied().collect();
    labels.extend(summed.into_iter().filter(|l| !spec.output.contains(l)));
    if labels.len() > MAX_NDIM {
        return (0..n_out).collect();
    }
    let strides: Result<Vec<Vec<isize>>> = ops
        .iter()
        .zip(&spec.inputs)
        .map(|(op, input)| {
            let mut s = vec![0isize; labels.len()];
            for ((l, &n), &stride) in input.iter().zip(op.shape()).zip(op.strides()) {
                if n != 1 {
                    s[pos(&labels, l)?] += stride;
                }
            }
            Ok(s)
        })
        .collect();
    let Ok(strides) = strides else {
        return (0..n_out).collect();
    };
    let stride_refs: Vec<&[isize]> = strides.iter().map(Vec::as_slice).collect();
    let Ok(order) = axis_order(labels.len(), &stride_refs) else {
        return (0..n_out).collect();
    };
    order.iter().copied().filter(|&a| a < n_out).collect()
}

fn collapse_single_operand(
    a: &Array,
    labels: &[usize],
    dim_sizes: &[usize],
) -> Result<(Array, Vec<usize>)> {
    let mut unique_labels = Vec::new();
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (ax, &lbl) in labels.iter().enumerate() {
        if let Some(pos) = unique_labels.iter().position(|&l| l == lbl) {
            groups[pos].push(ax);
        } else {
            unique_labels.push(lbl);
            groups.push(vec![ax]);
        }
    }
    let has_repeats = groups.iter().any(|g| g.len() > 1);
    let mut bcast_target = Vec::with_capacity(unique_labels.len());
    let mut needs_bcast = false;
    for (pos, &lbl) in unique_labels.iter().enumerate() {
        let target_sz = dim_sizes[lbl];
        let src_sz = a.shape()[groups[pos][0]];
        if src_sz != target_sz {
            if src_sz == 1 {
                needs_bcast = true;
            } else {
                return Err(Error::ShapeMismatch);
            }
        }
        bcast_target.push(target_sz);
    }
    if !has_repeats {
        let arr = if needs_bcast {
            a.broadcast_to(&bcast_target)?.try_copy(Order::C)?
        } else {
            a.clone()
        };
        return Ok((arr, unique_labels));
    }
    let out_shape: Vec<usize> = unique_labels.iter().map(|&l| dim_sizes[l]).collect();
    if out_shape.contains(&0) {
        return Ok((
            Array::zeros(a.dtype(), &out_shape, Order::C)?,
            unique_labels,
        ));
    }
    let mut diag_strides = Vec::with_capacity(unique_labels.len());
    for (pos, g) in groups.iter().enumerate() {
        let lbl = unique_labels[pos];
        if a.shape()[g[0]] != dim_sizes[lbl] {
            diag_strides.push(0);
        } else {
            let s: isize = g.iter().map(|&ax| a.strides()[ax]).sum();
            diag_strides.push(s);
        }
    }
    let view = a.view(0, &out_shape, &diag_strides)?;
    Ok((view.try_copy(Order::C)?, unique_labels))
}

fn sum_axes(a: &Array, axes_to_sum: &[usize]) -> Result<Array> {
    if axes_to_sum.is_empty() {
        return Ok(a.clone());
    }
    if a.dtype().is_float() || a.dtype().is_complex() {
        // Pairwise, as `sum`: one running total would lose digits.
        let axes: Vec<isize> = axes_to_sum.iter().map(|&i| i as isize).collect();
        return Ufunc::Add.reduce(a, Some(&axes), ReduceOptions::default());
    }
    let nd = a.ndim();
    let mut is_sum = vec![false; nd];
    for &ax in axes_to_sum {
        is_sum[ax] = true;
    }
    let kept: Vec<usize> = (0..nd).filter(|&i| !is_sum[i]).collect();
    let out_shape: Vec<usize> = kept.iter().map(|&i| a.shape()[i]).collect();
    let red_count: usize = axes_to_sum.iter().map(|&i| a.shape()[i]).product();
    let dt = a.dtype();
    let out = Array::zeros(dt, &out_shape, Order::C)?;
    if out.is_empty() || red_count == 0 {
        return Ok(out);
    }

    let mut perm = kept;
    perm.extend_from_slice(axes_to_sum);
    let ordered = c_copy_if_needed(&a.permute(&perm)?)?;
    let out_count = out.len();

    macro_rules! sum_t {
        ($t:ty, $add:expr) => {{
            let src = c_slice::<$t>(&ordered)?;
            let mut accs = vec![<$t>::default(); out_count];
            for b in 0..out_count {
                let chunk = &src[b * red_count..(b + 1) * red_count];
                let mut acc = <$t>::default();
                for &x in chunk {
                    acc = ($add)(acc, x);
                }
                accs[b] = acc;
            }
            Array::from_vec(accs, &out_shape)
        }};
    }
    match dt {
        DType::Bool => sum_t!(RawBool, |a: RawBool, b: RawBool| a.add(b)),
        DType::I8 => sum_t!(i8, |a: i8, b: i8| a.add(b)),
        DType::U8 => sum_t!(u8, |a: u8, b: u8| a.add(b)),
        DType::I16 => sum_t!(i16, |a: i16, b: i16| a.add(b)),
        DType::U16 => sum_t!(u16, |a: u16, b: u16| a.add(b)),
        DType::I32 => sum_t!(i32, |a: i32, b: i32| a.add(b)),
        DType::U32 => sum_t!(u32, |a: u32, b: u32| a.add(b)),
        DType::I64 => sum_t!(i64, |a: i64, b: i64| a.add(b)),
        DType::U64 => sum_t!(u64, |a: u64, b: u64| a.add(b)),
        DType::F128 => sum_t!(f128, |a: f128, b: f128| a + b),
        d => Err(Error::UnsupportedDType {
            op: "sum",
            dtype: d,
        }),
    }
}

fn sum_unused_labels(
    arr: Array,
    labels: &[usize],
    keep: &BTreeSet<usize>,
) -> Result<(Array, Vec<usize>)> {
    let mut kept_lbls = Vec::new();
    let mut dropped = Vec::new();
    for (i, &lbl) in labels.iter().enumerate() {
        if keep.contains(&lbl) {
            kept_lbls.push(lbl);
        } else {
            dropped.push(i);
        }
    }
    if dropped.is_empty() {
        return Ok((arr, kept_lbls));
    }
    Ok((sum_axes(&arr, &dropped)?, kept_lbls))
}

fn contract_pair_arrays(
    (a, la): (Array, Vec<usize>),
    (b, lb): (Array, Vec<usize>),
    keep: &BTreeSet<usize>,
) -> Result<(Array, Vec<usize>)> {
    let mut keep_a = keep.clone();
    keep_a.extend(lb.iter().copied());
    let mut keep_b = keep.clone();
    keep_b.extend(la.iter().copied());
    let (a, la) = sum_unused_labels(a, &la, &keep_a)?;
    let (b, lb) = sum_unused_labels(b, &lb, &keep_b)?;

    let mut batch_lbls = Vec::new();
    let mut contract_lbls = Vec::new();
    let mut free_a_lbls = Vec::new();
    let mut free_b_lbls = Vec::new();

    for &lbl in &la {
        if lb.contains(&lbl) {
            if keep.contains(&lbl) {
                batch_lbls.push(lbl);
            } else {
                contract_lbls.push(lbl);
            }
        } else {
            free_a_lbls.push(lbl);
        }
    }
    for &lbl in &lb {
        if !la.contains(&lbl) {
            free_b_lbls.push(lbl);
        }
    }

    let ax_of = |lbls: &[usize], targets: &[usize]| -> Result<Vec<usize>> {
        targets.iter().map(|t| pos(lbls, t)).collect()
    };
    let perm_a = [
        ax_of(&la, &batch_lbls)?,
        ax_of(&la, &free_a_lbls)?,
        ax_of(&la, &contract_lbls)?,
    ]
    .concat();
    let perm_b = [
        ax_of(&lb, &batch_lbls)?,
        ax_of(&lb, &contract_lbls)?,
        ax_of(&lb, &free_b_lbls)?,
    ]
    .concat();

    let pa = a.permute(&perm_a)?;
    let pb = b.permute(&perm_b)?;
    let dim_of = |lbls: &[usize], arr: &Array, set: &[usize]| -> Result<usize> {
        set.iter().map(|t| Ok(arr.shape()[pos(lbls, t)?])).product()
    };
    let batch_sz = dim_of(&la, &a, &batch_lbls)?;
    let m = dim_of(&la, &a, &free_a_lbls)?;
    let k = dim_of(&la, &a, &contract_lbls)?;
    let n = dim_of(&lb, &b, &free_b_lbls)?;

    let mut out_lbls = Vec::with_capacity(batch_lbls.len() + free_a_lbls.len() + free_b_lbls.len());
    let mut out_shape = Vec::with_capacity(out_lbls.capacity());
    for &lbl in &batch_lbls {
        out_lbls.push(lbl);
        out_shape.push(a.shape()[pos(&la, &lbl)?]);
    }
    for &lbl in &free_a_lbls {
        out_lbls.push(lbl);
        out_shape.push(a.shape()[pos(&la, &lbl)?]);
    }
    for &lbl in &free_b_lbls {
        out_lbls.push(lbl);
        out_shape.push(b.shape()[pos(&lb, &lbl)?]);
    }
    if out_shape.len() > MAX_NDIM {
        return Err(Error::TooManyDims(out_shape.len()));
    }
    if batch_sz == 0 || m == 0 || n == 0 || k == 0 {
        return Ok((Array::zeros(a.dtype(), &out_shape, Order::C)?, out_lbls));
    }

    let fa = reshape_c(&pa, &[batch_sz, m, k])?;
    let fb = reshape_c(&pb, &[batch_sz, k, n])?;
    let flat_out = matmul(&fa, &fb)?;
    Ok((reshape_c(&flat_out, &out_shape)?, out_lbls))
}

/// Evaluates an Einstein summation given a pre-parsed [`EinsumSpec`].
pub fn einsum_with_spec(
    spec: &EinsumSpec,
    operands: &[&Array],
    optimize: &EinsumPlan,
    order: CopyOrder,
    dtype_override: Option<DType>,
    casting: Casting,
) -> Result<Array> {
    // NumPy's `einsum` never reports floating-point errors.
    silently(|| contract(spec, operands, optimize, order, dtype_override, casting))
}

fn contract(
    spec: &EinsumSpec,
    operands: &[&Array],
    optimize: &EinsumPlan,
    order: CopyOrder,
    dtype_override: Option<DType>,
    casting: Casting,
) -> Result<Array> {
    if operands.len() != spec.inputs.len() {
        return Err(Error::ShapeMismatch);
    }
    let n_out = spec.output.len();
    if n_out > MAX_NDIM {
        return Err(Error::TooManyDims(n_out));
    }

    let dtypes: Vec<DType> = operands.iter().map(|a| a.dtype()).collect();
    let invalid = || Error::Type("invalid data type for einsum".into());
    if let ([a], [labels]) = (operands, &spec.inputs[..])
        && ensure_product(a.dtype()).is_err()
    {
        // Elements that have no products can still be seen in another order.
        if labels.iter().any(|l| !spec.output.contains(l)) {
            return Err(invalid());
        }
        let (x, kept) = collapse_single_operand(a, labels, &spec.dim_sizes)?;
        let axes: Vec<usize> = (spec.output.iter())
            .map(|l| pos(&kept, l))
            .collect::<Result<_>>()?;
        let x = x.permute(&axes)?;
        return match dtype_override {
            Some(to) if to == x.dtype() => Ok(x),
            Some(to) if can_cast(x.dtype(), to, casting) => x.astype(to),
            Some(to) => Err(Error::CastError {
                from: x.dtype(),
                to,
            }),
            None => Ok(x),
        };
    }
    let common_dtype = common_product_dtype(&dtypes).map_err(|_| invalid())?;
    let target_dtype = match dtype_override {
        Some(dt) => {
            ensure_product(dt)?;
            if !can_cast(common_dtype, dt, casting) {
                return Err(Error::CastError {
                    from: common_dtype,
                    to: dt,
                });
            }
            dt
        }
        None => common_dtype,
    };

    let steps = einsum_steps(spec, optimize)?;
    let mut active: Vec<(Array, Vec<usize>)> = Vec::with_capacity(operands.len());
    for (&op, labels) in operands.iter().zip(&spec.inputs) {
        // `casting='unsafe'` may drop imaginary parts.
        let casted = if op.dtype().is_complex() && !target_dtype.is_complex() {
            cast_array(&crate::complex::real(op)?, target_dtype)?
        } else {
            cast_array(op, target_dtype)?
        };
        active.push(collapse_single_operand(&casted, labels, &spec.dim_sizes)?);
    }

    for step in &steps {
        let mut at = step.clone();
        at.sort_unstable_by(|a, b| b.cmp(a));
        let mut group: Vec<_> = at.iter().map(|&i| active.remove(i)).collect();
        group.reverse();
        while group.len() > 1 {
            let b = group.remove(1);
            let a = group.remove(0);
            let mut keep: BTreeSet<usize> = active
                .iter()
                .chain(&group)
                .flat_map(|x| x.1.iter().copied())
                .collect();
            keep.extend(&spec.output);
            group.insert(0, contract_pair_arrays(a, b, &keep)?);
        }
        active.extend(group);
    }

    let (arr, labels) = active.pop().ok_or(Error::Empty)?;
    let keep: BTreeSet<usize> = spec.output.iter().copied().collect();
    let (summed, kept_lbls) = sum_unused_labels(arr, &labels, &keep)?;
    let perm: Vec<usize> = spec
        .output
        .iter()
        .map(|l| pos(&kept_lbls, l))
        .collect::<Result<_>>()?;
    let permuted = summed.permute(&perm)?;

    let out = match order {
        CopyOrder::C => permuted.try_copy(Order::C)?,
        CopyOrder::F => permuted.try_copy(Order::F)?,
        CopyOrder::A => {
            if operands.iter().all(|o| o.is_f_contiguous())
                && !operands.iter().all(|o| o.is_c_contiguous())
            {
                permuted.try_copy(Order::F)?
            } else {
                permuted.try_copy(Order::C)?
            }
        }
        CopyOrder::K => {
            if n_out <= 1 {
                permuted.try_copy(Order::C)?
            } else {
                let axes = einsum_keep_order(spec, operands);
                if axes.len() == n_out && !axes.is_sorted() {
                    let laid = permuted.permute(&axes)?.try_copy(Order::C)?;
                    let mut back = vec![0usize; n_out];
                    for (i, &ax) in axes.iter().enumerate() {
                        back[ax] = i;
                    }
                    laid.permute(&back)?
                } else {
                    permuted.try_copy(Order::C)?
                }
            }
        }
    };
    Ok(out)
}

/// The view of `a` that the subscripts ask for if they sum nothing: its axes reordered, or diagonals.
fn einsum_view(spec: &EinsumSpec, a: &Array) -> Result<Option<Array>> {
    let [labels] = &spec.inputs[..] else {
        return Ok(None);
    };
    let mut strides = vec![0isize; spec.output.len()];
    let mut shape = vec![0usize; spec.output.len()];
    for (l, (&n, &stride)) in labels.iter().zip(a.shape().iter().zip(a.strides())) {
        let Some(at) = spec.output.iter().position(|o| o == l) else {
            return Ok(None);
        };
        if n != spec.dim_sizes[*l] {
            return Ok(None);
        }
        shape[at] = n;
        strides[at] += stride;
    }
    if spec.output.iter().any(|l| !labels.contains(l)) {
        return Ok(None);
    }
    a.view(0, &shape, &strides).map(Some)
}

/// `numpy.einsum`: evaluates Einstein summation from a subscript string over `operands`.
pub fn einsum(
    subscripts: &str,
    operands: &[&Array],
    optimize: impl Into<EinsumPlan>,
    order: CopyOrder,
    dtype_override: Option<DType>,
    casting: Casting,
) -> Result<Array> {
    if let [a] = operands
        && order == CopyOrder::K
        && a.dtype().is_numeric()
        && a.dtype().is_native()
        && dtype_override.is_none_or(|d| d == a.dtype())
        && let Some(view) = einsum_view(&parse_subscripts(subscripts, &[a.shape()])?, a)?
    {
        return Ok(view);
    }
    let common = operands
        .iter()
        .try_fold(DType::Bool, |d, a| promote_types(d, a.dtype()));
    if dtype_override.is_none() && common == Ok(DType::F16) {
        // NumPy's float16 einsum accumulates in float32.
        let wide = operands
            .iter()
            .map(|a| widen(a))
            .collect::<Result<Vec<_>>>()?;
        let refs: Vec<&Array> = wide.iter().collect();
        return narrow(einsum(subscripts, &refs, optimize, order, None, casting)?);
    }
    let shapes: Vec<&[usize]> = operands.iter().map(|a| a.shape()).collect();
    let spec = parse_subscripts(subscripts, &shapes)?;
    einsum_with_spec(
        &spec,
        operands,
        &optimize.into(),
        order,
        dtype_override,
        casting,
    )
}

// Norms, Rank, Powers, Diagonal, Trace

fn real_scalar_to_array(val: f64, dt: DType, shape: &[usize], data: Vec<f64>) -> Result<Array> {
    let _ = val;
    if dt == DType::F32 {
        let v: Vec<f32> = data.into_iter().map(|x| x as f32).collect();
        Array::from_vec(v, shape)
    } else {
        Array::from_vec(data, shape)
    }
}

fn keeping(keepdims: bool) -> ReduceOptions<'static> {
    ReduceOptions {
        keepdims,
        ..ReduceOptions::default()
    }
}

/// `numpy.linalg.vector_norm`: vector norm along `axes` (`None` => all axes).
pub fn vector_norm(x: &Array, axes: Option<&[isize]>, keepdims: bool, ord: f64) -> Result<Array> {
    if x.dtype() == DType::F128 {
        return crate::float128_fn::vector_norm(x, axes, keepdims, ord);
    }
    if axes.is_none()
        && ord == 2.0
        && let Some(out) = real_norm(x, keepdims, false)?
    {
        return Ok(out);
    }
    if x.dtype() == DType::F16 {
        return vector_norm(&x.astype(DType::F32)?, axes, keepdims, ord)?.astype(DType::F16);
    }
    let (work_dt, real_dt) = linalg_float_dtype(&[x])?;
    let nd = x.ndim();
    let axes_resolved: Dims = match axes {
        Some(ax) => normalize_axes(ax, nd)?,
        None => Dims::try_from_slice(&(0..nd).collect::<Vec<_>>())?,
    };
    let mut reduced = vec![false; nd];
    for &ax in axes_resolved.iter() {
        reduced[ax] = true;
    }
    let kept: Vec<usize> = (0..nd).filter(|&i| !reduced[i]).collect();
    let mut out_shape: Vec<usize> = kept.iter().map(|&i| x.shape()[i]).collect();
    let red_count: usize = axes_resolved.iter().map(|&i| x.shape()[i]).product();
    if red_count == 0 && ord == f64::NEG_INFINITY {
        return Err(Error::value(
            "zero-size array to reduction operation minimum which has no identity",
        ));
    }
    let final_shape = if keepdims {
        (0..nd)
            .map(|i| if reduced[i] { 1 } else { x.shape()[i] })
            .collect()
    } else {
        out_shape.clone()
    };
    if final_shape.contains(&0) {
        return Array::zeros(real_dt, &final_shape, Order::C);
    }

    if ord != 2.0 && red_count > 0 {
        let x = cast_array(x, work_dt)?;
        let reduce = |a: &Array, what| reduce_with(a, what, axes, keeping(keepdims));
        if ord == 0.0 {
            let nonzero = call(Ufunc::NotEqual, &[Arg::Array(&x), Arg::Float(0.0)], None)?.array;
            return reduce(&cast_array(&nonzero, real_dt)?, Reduction::Sum);
        }
        let mags = call(Ufunc::Absolute, &[Arg::Array(&x)], None)?.array;
        if ord.is_infinite() {
            return reduce(
                &mags,
                if ord > 0.0 {
                    Reduction::Max
                } else {
                    Reduction::Min
                },
            );
        }
        if ord == 1.0 {
            return reduce(&mags, Reduction::Sum);
        }
        let power =
            |a: &Array, e| Ok(call(Ufunc::Power, &[Arg::Array(a), Arg::Float(e)], None)?.array);
        // A zero has an infinite negative power, which is no error here: the norm is then 0.
        let state = crate::err_state::ErrState {
            divide: crate::err_state::ErrAction::Ignore,
            ..crate::err_state::get_err()
        };
        let powers = crate::err_state::with_errstate(state, || power(&mags, ord))?;
        return power(&reduce(&powers, Reduction::Sum)?, ord.recip());
    }

    let mut perm = kept;
    perm.extend_from_slice(&axes_resolved);
    let xc = cast_array(&x.permute(&perm)?, work_dt)?;
    let xc = c_copy_if_needed(&xc)?;
    let out_count: usize = out_shape.iter().product();
    let mut out_vals = Vec::with_capacity(out_count);

    // Two-pass scaled sum of squares avoids overflow/underflow.
    let two_norm = |mags: &[f64]| -> f64 {
        let scale = mags.iter().copied().fold(0.0, f64::max);
        if scale == 0.0 || !scale.is_finite() {
            // The maximum passes over NaN, the sum does not.
            return scale + mags.iter().sum::<f64>();
        }
        let ssq: f64 = mags.iter().map(|&m| (m / scale) * (m / scale)).sum();
        scale * ssq.sqrt()
    };

    let mut mags = vec![0.0f64; red_count];
    match work_dt {
        DType::F32 => {
            let s = c_slice::<f32>(&xc)?;
            for b in 0..out_count {
                if red_count > 0 {
                    for (dst, &v) in mags.iter_mut().zip(&s[b * red_count..(b + 1) * red_count]) {
                        *dst = (v as f64).abs();
                    }
                    out_vals.push(two_norm(&mags));
                } else {
                    out_vals.push(0.0);
                }
            }
        }
        DType::F64 => {
            let s = c_slice::<f64>(&xc)?;
            for b in 0..out_count {
                if red_count > 0 {
                    for (dst, &v) in mags.iter_mut().zip(&s[b * red_count..(b + 1) * red_count]) {
                        *dst = v.abs();
                    }
                    out_vals.push(two_norm(&mags));
                } else {
                    out_vals.push(0.0);
                }
            }
        }
        DType::C64 => {
            let s = c_slice::<Complex<f32>>(&xc)?;
            for b in 0..out_count {
                if red_count > 0 {
                    for (dst, &z) in mags.iter_mut().zip(&s[b * red_count..(b + 1) * red_count]) {
                        *dst = (z.re as f64).hypot(z.im as f64);
                    }
                    out_vals.push(two_norm(&mags));
                } else {
                    out_vals.push(0.0);
                }
            }
        }
        DType::C128 => {
            let s = c_slice::<Complex<f64>>(&xc)?;
            for b in 0..out_count {
                if red_count > 0 {
                    for (dst, &z) in mags.iter_mut().zip(&s[b * red_count..(b + 1) * red_count]) {
                        *dst = z.re.hypot(z.im);
                    }
                    out_vals.push(two_norm(&mags));
                } else {
                    out_vals.push(0.0);
                }
            }
        }
        _ => unreachable!(),
    }
    let _ = &mut out_shape;
    real_scalar_to_array(0.0, real_dt, &final_shape, out_vals)
}

/// `numpy.linalg.matrix_norm`: batched matrix norm over the last two axes.
pub fn matrix_norm(x: &Array, ord: MatrixNormOrd, keepdims: bool) -> Result<Array> {
    let nd = x.ndim();
    if nd < 2 {
        return Err(Error::ShapeMismatch);
    }
    if x.dtype() == DType::F128 {
        return crate::float128_fn::matrix_norm(x, ord, keepdims);
    }
    // The orders that need singular values reject float16 below, as NumPy does.
    let by_svd = matches!(
        ord,
        MatrixNormOrd::P2 | MatrixNormOrd::Neg2 | MatrixNormOrd::Nuc
    );
    if x.dtype() == DType::F16 && !by_svd {
        return matrix_norm(&x.astype(DType::F32)?, ord, keepdims)?.astype(DType::F16);
    }
    let (work_dt, real_dt) = linalg_float_dtype(&[x])?;
    let (m, n) = (x.shape()[nd - 2], x.shape()[nd - 1]);
    let batch = &x.shape()[..nd - 2];
    let mut out_shape = batch.to_vec();
    if keepdims {
        out_shape.extend([1, 1]);
    }
    let empty_min = matches!(
        (ord, m, n),
        (MatrixNormOrd::Neg1, _, 0)
            | (MatrixNormOrd::NegInf, 0, _)
            | (MatrixNormOrd::Neg2, 0, _)
            | (MatrixNormOrd::Neg2, _, 0)
    );
    if empty_min && !batch.contains(&0) {
        return Err(Error::Empty);
    }
    if batch.contains(&0) {
        return Array::zeros(real_dt, &out_shape, Order::C);
    }
    let batch_count = crate::memory::elements::<[f64; 4]>(batch)?;
    if m == 0 || n == 0 {
        return Array::zeros(real_dt, &out_shape, Order::C);
    }

    if matches!(
        ord,
        MatrixNormOrd::Nuc | MatrixNormOrd::P2 | MatrixNormOrd::Neg2
    ) {
        let sv = svdvals(x)?;
        let k = m.min(n);
        let sv64 = cast_array(&sv, DType::F64)?;
        let slice = c_slice::<f64>(&sv64)?;
        let mut vals = Vec::with_capacity(batch_count);
        for b in 0..batch_count {
            let s = &slice[b * k..(b + 1) * k];
            vals.push(match ord {
                MatrixNormOrd::Nuc => s.iter().sum(),
                MatrixNormOrd::P2 => s.first().copied().unwrap_or(0.0),
                MatrixNormOrd::Neg2 => s.last().copied().unwrap_or(0.0),
                _ => unreachable!(),
            });
        }
        return real_scalar_to_array(0.0, real_dt, &out_shape, vals);
    }

    let sums_and_pick = match ord {
        MatrixNormOrd::P1 => Some((-2, Reduction::Max)),
        MatrixNormOrd::Neg1 => Some((-2, Reduction::Min)),
        MatrixNormOrd::Inf => Some((-1, Reduction::Max)),
        MatrixNormOrd::NegInf => Some((-1, Reduction::Min)),
        _ => None,
    };
    if let Some((axis, pick)) = sums_and_pick {
        let x = cast_array(x, work_dt)?;
        let mags = call(Ufunc::Absolute, &[Arg::Array(&x)], None)?.array;
        let sums = reduce_with(&mags, Reduction::Sum, Some(&[axis]), keeping(true))?;
        return reduce_with(&sums, pick, Some(&[-2, -1]), keeping(keepdims));
    }

    let xc = c_copy_if_needed(&cast_array(x, work_dt)?)?;
    let mat_len = m * n;
    if ord == MatrixNormOrd::Fro {
        // NumPy: sqrt(add.reduce(x * x)) over both axes, which sums pairwise.
        macro_rules! fro {
            ($t:ty) => {{
                let s = c_slice::<$t>(&xc)?;
                let vals = s
                    .chunks_exact(mat_len)
                    .map(|mat| {
                        let sq =
                            crate::reduce::pairwise_slice(mat, true, 0.0, |v| v * v, |a, b| a + b);
                        f64::from(sq.sqrt())
                    })
                    .collect();
                return real_scalar_to_array(0.0, real_dt, &out_shape, vals);
            }};
        }
        match xc.dtype() {
            DType::F64 => fro!(f64),
            DType::F32 => fro!(f32),
            _ => {}
        }
    }
    let mut vals = Vec::with_capacity(batch_count);
    let mag_at = |slice_f32: Option<&[f32]>,
                  slice_f64: Option<&[f64]>,
                  slice_c64: Option<&[Complex<f32>]>,
                  slice_c128: Option<&[Complex<f64>]>,
                  idx: usize|
     -> f64 {
        if let Some(s) = slice_f32 {
            (s[idx] as f64).abs()
        } else if let Some(s) = slice_f64 {
            s[idx].abs()
        } else if let Some(s) = slice_c64 {
            (s[idx].re as f64).hypot(s[idx].im as f64)
        } else if let Some(s) = slice_c128 {
            s[idx].re.hypot(s[idx].im)
        } else {
            f64::NAN // `work_dt` is one of the four above
        }
    };
    let s32 = xc.as_slice::<f32>();
    let s64 = xc.as_slice::<f64>();
    let sc64 = xc.as_slice::<Complex<f32>>();
    let sc128 = xc.as_slice::<Complex<f64>>();

    for b in 0..batch_count {
        let base = b * mat_len;
        // Only complex matrices and the Frobenius norm are left.
        let val = {
            let mut scale = 0.0f64;
            for idx in base..base + mat_len {
                scale = scale.max(mag_at(s32, s64, sc64, sc128, idx));
            }
            if scale == 0.0 || !scale.is_finite() {
                // The maximum passes over NaN, the sum does not.
                scale
                    + (base..base + mat_len)
                        .map(|idx| mag_at(s32, s64, sc64, sc128, idx))
                        .sum::<f64>()
            } else {
                let ssq: f64 = (base..base + mat_len)
                    .map(|idx| {
                        let r = mag_at(s32, s64, sc64, sc128, idx) / scale;
                        r * r
                    })
                    .sum();
                scale * ssq.sqrt()
            }
        };
        vals.push(val);
    }
    real_scalar_to_array(0.0, real_dt, &out_shape, vals)
}

fn to_matrix_norm_ord(ord: NormOrd) -> Result<MatrixNormOrd> {
    match ord {
        NormOrd::Fro => Ok(MatrixNormOrd::Fro),
        NormOrd::Nuc => Ok(MatrixNormOrd::Nuc),
        NormOrd::P(1.0) => Ok(MatrixNormOrd::P1),
        NormOrd::P(-1.0) => Ok(MatrixNormOrd::Neg1),
        NormOrd::P(2.0) => Ok(MatrixNormOrd::P2),
        NormOrd::P(-2.0) => Ok(MatrixNormOrd::Neg2),
        NormOrd::P(p) if p == f64::INFINITY => Ok(MatrixNormOrd::Inf),
        NormOrd::P(p) if p == f64::NEG_INFINITY => Ok(MatrixNormOrd::NegInf),
        NormOrd::P(_) => Err(Error::value("Invalid norm order for matrices.")),
    }
}

/// `numpy.linalg.norm`: unified vector and matrix norm.
pub fn norm(
    x: &Array,
    ord: Option<NormOrd>,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<Array> {
    ensure_product(x.dtype())?;
    let two_norm = match ord {
        None => true,
        Some(NormOrd::Fro) => x.ndim() == 2,
        Some(NormOrd::P(p)) => p == 2.0 && x.ndim() == 1,
        Some(NormOrd::Nuc) => false,
    };
    if axis.is_none()
        && two_norm
        && let Some(out) = real_norm(x, keepdims, true)?
    {
        return Ok(out);
    }
    match axis {
        None => match ord {
            None => vector_norm(x, None, keepdims, 2.0),
            Some(o) => match x.ndim() {
                1 => match o {
                    NormOrd::P(p) => vector_norm(x, None, keepdims, p),
                    named => Err(named.not_for_vectors()),
                },
                2 => matrix_norm(x, to_matrix_norm_ord(o)?, keepdims),
                _ => Err(Error::value("Improper number of dimensions to norm.")),
            },
        },
        Some([ax]) => {
            let p = match ord {
                None => 2.0,
                Some(NormOrd::P(p)) => p,
                Some(named) => return Err(named.not_for_vectors()),
            };
            vector_norm(x, Some(&[*ax]), keepdims, p)
        }
        Some([ax1, ax2]) => {
            let axes = normalize_axes(&[*ax1, *ax2], x.ndim()).map_err(|e| match e {
                Error::InvalidValue => Error::value("Duplicate axes given."),
                e => e,
            })?;
            let (r1, r2) = (axes[0], axes[1]);
            let m_ord = match ord {
                None => MatrixNormOrd::Fro,
                Some(o) => to_matrix_norm_ord(o)?,
            };
            let mut perm: Vec<usize> = (0..x.ndim()).filter(|&i| i != r1 && i != r2).collect();
            perm.push(r1);
            perm.push(r2);
            let res = matrix_norm(&x.permute(&perm)?, m_ord, false)?;
            if !keepdims {
                return Ok(res);
            }
            let mut kshape = Vec::with_capacity(x.ndim());
            let mut j = 0usize;
            for i in 0..x.ndim() {
                if i == r1 || i == r2 {
                    kshape.push(1);
                } else {
                    kshape.push(res.shape()[j]);
                    j += 1;
                }
            }
            reshape_c(&res, &kshape)
        }
        Some(_) => Err(Error::value("Improper number of dimensions to norm.")),
    }
}

/// The 2-norm of all of `x` as NumPy computes it, for float32 and float64 (and integers and bools,
/// which it takes as float64): `sqrt(dot(x, x))` of `x` in memory order for `norm` (`by_dot`),
/// `sqrt(add.reduce(x * x))` of `x` flattened in C order, which sums pairwise, for `vector_norm`.
/// A complex number counts as two real ones. None for other dtypes and empty arrays, which the general code takes.
fn real_norm(x: &Array, keepdims: bool, by_dot: bool) -> Result<Option<Array>> {
    let x = match x.dtype() {
        DType::F32 | DType::F64 | DType::C64 | DType::C128 => x.clone(),
        d if d.is_integer() || d == DType::Bool => x.astype(DType::F64)?,
        _ => return Ok(None),
    };
    if x.is_empty() {
        return Ok(None);
    }
    let shape = if keepdims { vec![1; x.ndim()] } else { vec![] };
    let flat = if x.is_c_contiguous() {
        x
    } else if by_dot && x.is_f_contiguous() {
        x.transpose(None)?
    } else {
        x.try_copy(Order::C)?
    };
    macro_rules! go {
        ($t:ty, $s:expr) => {{
            let s: &[$t] = $s;
            let sq = if by_dot {
                crate::kernels::reduce::dot(s, s)
            } else {
                crate::reduce::pairwise_slice(s, true, 0.0, |v| v * v, |a, b| a + b)
            };
            Array::from_vec(vec![sq.sqrt()], &shape)?
        }};
    }
    reporting_arithmetic("dot", || {
        Ok(Some(match flat.dtype() {
            DType::F64 => go!(f64, c_slice(&flat)?),
            DType::F32 => go!(f32, c_slice(&flat)?),
            DType::C128 => go!(f64, bytemuck::cast_slice(c_slice::<Complex<f64>>(&flat)?)),
            _ => go!(f32, bytemuck::cast_slice(c_slice::<Complex<f32>>(&flat)?)),
        }))
    })
}

/// `numpy.linalg.cond`: condition number of a matrix (or stack of matrices).
pub fn cond(x: &Array, p: Option<MatrixNormOrd>) -> Result<Array> {
    let nd = x.ndim();
    if nd >= 2 && x.shape()[nd - 2..].contains(&0) {
        return Err(Error::linalg("cond is not defined on empty arrays"));
    }
    check_stacked(x)?;
    let (work_dt, real_dt) = linalg_float_dtype(&[x])?;
    let (m, n) = (x.shape()[nd - 2], x.shape()[nd - 1]);
    let ord = p.unwrap_or(MatrixNormOrd::P2);
    if !matches!(ord, MatrixNormOrd::P2 | MatrixNormOrd::Neg2) {
        check_square(x)?;
    }
    let batch = &x.shape()[..nd - 2];
    if batch.contains(&0) {
        return Array::zeros(real_dt, batch, Order::C);
    }
    let batch_count = crate::memory::elements::<[f64; 4]>(batch)?;
    if !crate::manip::all_finite(x) {
        // NumPy: NaN for a matrix with a NaN, and infinity where the result is NaN otherwise.
        let all = reshape_c(x, &[batch_count, m, n])?;
        let mut vals = Vec::with_capacity(batch_count);
        for b in 0..batch_count {
            let one = all.slice(0, b, 1, 1)?.squeeze(Some(&[0]))?;
            if crate::manip::all_finite(&one) {
                vals.push(cond(&one, p)?.get_scalar(&[])?.to_f64().unwrap_or(f64::NAN));
                continue;
            }
            let mut nan = false;
            one.for_each_scalar(|_, s| nan |= s.is_nan())?;
            vals.push(if nan { f64::NAN } else { f64::INFINITY });
        }
        return real_scalar_to_array(0.0, real_dt, batch, vals);
    }

    match ord {
        MatrixNormOrd::P2 | MatrixNormOrd::Neg2 => {
            let sv = svdvals(x)?;
            let sv64 = cast_array(&sv, DType::F64)?;
            let slice = c_slice::<f64>(&sv64)?;
            let k = m.min(n);
            let mut vals = Vec::with_capacity(batch_count);
            for b in 0..batch_count {
                let s = &slice[b * k..(b + 1) * k];
                let (s_max, s_min) = (s[0], s[k - 1]);
                let val = if ord == MatrixNormOrd::P2 {
                    if s_min == 0.0 {
                        f64::INFINITY
                    } else {
                        s_max / s_min
                    }
                } else if s_max == 0.0 {
                    f64::INFINITY
                } else {
                    s_min / s_max
                };
                vals.push(val);
            }
            real_scalar_to_array(0.0, real_dt, batch, vals)
        }
        other => {
            // Evaluate per-matrix so singular elements in a batch produce `inf` without aborting the batch.
            let n1 = matrix_norm(x, other, false)?;
            let n1_64 = cast_array(&n1, DType::F64)?;
            let n1_s = c_slice::<f64>(&n1_64)?;
            let xc = c_copy_if_needed(&cast_array(x, work_dt)?)?;
            let mat_len = m * n;
            let mut vals = Vec::with_capacity(batch_count);
            for b in 0..batch_count {
                let sub = if work_dt.is_complex() {
                    let s = xc.as_slice::<Complex<f64>>();
                    if let Some(s) = s {
                        Array::from_vec(s[b * mat_len..(b + 1) * mat_len].to_vec(), &[m, n])?
                    } else {
                        let s32 = c_slice::<Complex<f32>>(&xc)?;
                        Array::from_vec(s32[b * mat_len..(b + 1) * mat_len].to_vec(), &[m, n])?
                    }
                } else if work_dt == DType::F32 {
                    let s32 = c_slice::<f32>(&xc)?;
                    Array::from_vec(s32[b * mat_len..(b + 1) * mat_len].to_vec(), &[m, n])?
                } else {
                    let s64 = c_slice::<f64>(&xc)?;
                    Array::from_vec(s64[b * mat_len..(b + 1) * mat_len].to_vec(), &[m, n])?
                };
                let val = match inv(&sub) {
                    Ok(a_inv) => {
                        let n2 = cast_array(&matrix_norm(&a_inv, other, false)?, DType::F64)?;
                        n1_s[b] * c_slice::<f64>(&n2)?[0]
                    }
                    Err(Error::Singular) => f64::INFINITY,
                    Err(e) => return Err(e),
                };
                vals.push(val);
            }
            real_scalar_to_array(0.0, real_dt, batch, vals)
        }
    }
}

fn identity_stack(dtype: DType, batch: &[usize], m: usize) -> Result<Array> {
    let mut shape = batch.to_vec();
    shape.extend([m, m]);
    let out = Array::zeros(dtype, &shape, Order::C)?;
    if out.is_empty() {
        return Ok(out);
    }
    let batch_count = crate::memory::elements::<[f64; 4]>(batch)?;
    let one = Scalar::one(dtype)?;
    let mat_len = m * m;
    let total_elems = batch_count * mat_len;
    let mut coord = vec![0usize; shape.len()];
    for b in 0..batch_count {
        let mut rem = b;
        for d in (0..batch.len()).rev() {
            coord[d] = rem % batch[d];
            rem /= batch[d];
        }
        for i in 0..m {
            coord[batch.len()] = i;
            coord[batch.len() + 1] = i;
            out.write_scalar(&coord, one)?;
        }
    }
    let _ = total_elems;
    Ok(out)
}

/// `numpy.linalg.matrix_power`: raises a square matrix (or stack) to integer power `n`.
pub fn matrix_power(a: &Array, n: impl Into<i128>) -> Result<Array> {
    let n: i128 = n.into();
    let nd = a.ndim();
    check_square(a)?;
    ensure_product(a.dtype())?;
    let m = a.shape()[nd - 1];
    let batch = &a.shape()[..nd - 2];

    let (mut base, mut exp) = if n < 0 {
        (inv(a)?, n.unsigned_abs())
    } else {
        (a.clone(), n as u128)
    };
    if exp == 0 {
        return identity_stack(base.dtype(), batch, m);
    }
    if exp == 1 {
        return c_copy_if_needed(&base);
    }
    let mut acc: Option<Array> = None;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = Some(match acc {
                None => base.clone(),
                Some(prev) => matmul(&prev, &base)?,
            });
        }
        exp >>= 1;
        if exp > 0 {
            base = matmul(&base, &base)?;
        }
    }
    acc.ok_or(Error::InvalidValue)
}

/// `numpy.linalg.matrix_rank`: numerical rank using SVD (or EVD when `hermitian = true`).
pub fn matrix_rank(a: &Array, tol: Option<f64>, hermitian: bool) -> Result<Array> {
    let tol = tol
        .map(|t| Array::from_scalar(Scalar::F64(t)))
        .transpose()?;
    matrix_rank_with(a, tol.as_ref().map(Tolerance::Absolute), hermitian)
}

/// What [`matrix_rank_with`] takes for zero; the arrays broadcast with the stack of matrices.
#[derive(Clone, Copy, Debug)]
pub enum Tolerance<'a> {
    /// Singular values up to this (`tol=`).
    Absolute(&'a Array),
    /// Singular values up to this share of the largest one (`rtol=`).
    Relative(&'a Array),
}

/// [`matrix_rank`] with a tolerance for every matrix of a stack.
pub fn matrix_rank_with(a: &Array, tol: Option<Tolerance<'_>>, hermitian: bool) -> Result<Array> {
    let (work_dt, real_dt) = linalg_float_dtype(&[a])?;
    let _ = work_dt;
    let nd = a.ndim();
    if nd < 2 {
        let mut any_nz = false;
        let f = cast_array(
            a,
            if work_dt.is_complex() {
                DType::C128
            } else {
                DType::F64
            },
        )?;
        if f.dtype().is_complex() {
            f.for_each_strided::<Complex<f64>>(|z| {
                if z.re != 0.0 || z.im != 0.0 {
                    any_nz = true;
                }
            })?;
        } else {
            f.for_each_strided::<f64>(|x| {
                if x != 0.0 {
                    any_nz = true;
                }
            })?;
        }
        return make_intp_array(vec![usize::from(any_nz)], &[]);
    }

    let (m, n) = (a.shape()[nd - 2], a.shape()[nd - 1]);
    if hermitian {
        check_square(a)?;
    }
    let batch = &a.shape()[..nd - 2];
    if batch.contains(&0) {
        return Array::zeros(INTP, batch, Order::C);
    }
    let batch_count = crate::memory::elements::<[f64; 4]>(batch)?;
    let k = m.min(n);
    if k == 0 {
        return Array::zeros(INTP, batch, Order::C);
    }

    let vals = if hermitian {
        eigvalsh(a, false)?
    } else {
        svdvals(a)?
    };
    let vals64 = cast_array(&vals, DType::F64)?;
    let slice = c_slice::<f64>(&vals64)?;
    let side = m.max(n) as f64;
    let eps = if real_dt == DType::F32 {
        f32::EPSILON as f64
    } else {
        f64::EPSILON
    };

    let (shape, limits) = match tol {
        None => (batch.to_vec(), vec![side * eps; batch_count]),
        Some(Tolerance::Absolute(t) | Tolerance::Relative(t)) => {
            let shape = broadcast_shapes(batch, t.shape())?.to_vec();
            let t = cast_array(t, DType::F64)?.broadcast_to(&shape)?;
            (shape, array_to_c_vec::<f64>(&t)?)
        }
    };
    let at = Array::from_vec((0..batch_count as i64).collect(), batch)?.broadcast_to(&shape)?;
    let mut ranks = Vec::with_capacity(limits.len());
    for (b, limit) in array_to_c_vec::<i64>(&at)?.into_iter().zip(limits) {
        let s = &slice[b as usize * k..(b as usize + 1) * k];
        let max_s = s.iter().map(|x| x.abs()).fold(0.0, f64::max);
        let cutoff = match tol {
            Some(Tolerance::Absolute(_)) => limit,
            _ => max_s * limit,
        };
        ranks.push(s.iter().filter(|&&x| x.abs() > cutoff).count());
    }
    make_intp_array(ranks, &shape)
}

/// `numpy.diagonal`: read-only zero-copy view of the diagonal along `(ax1, ax2)` with `offset`.
pub fn diagonal(a: &Array, offset: isize, ax1: isize, ax2: isize) -> Result<Array> {
    let nd = a.ndim();
    let r1 = resolve_axis(ax1, nd)?;
    let r2 = resolve_axis(ax2, nd)?;
    let (nshape, nstrides, byte_off) =
        diagonal_layout(a.shape(), a.strides(), offset, r1, r2).ok_or(Error::ShapeMismatch)?;
    let mut view = a.view(byte_off, &nshape, &nstrides)?;
    view.set_read_only();
    Ok(view)
}

/// `numpy.trace`: sum along diagonals over `(ax1, ax2)` with `offset`.
pub fn trace(
    a: &Array,
    offset: isize,
    ax1: isize,
    ax2: isize,
    dtype: Option<DType>,
) -> Result<Array> {
    ensure_product(a.dtype())?;
    let diag = diagonal(a, offset, ax1, ax2)?;
    // As NumPy: the `sum` of the diagonals, pairwise and with its errors.
    let opts = ReduceOptions {
        dtype,
        ..ReduceOptions::default()
    };
    reduce_with(&diag, Reduction::Sum, Some(&[-1]), opts)
}

// Linear Solvers & Decompositions (`f64` and `faer::c64`, batched up to 64D)

fn times_pow2_f64(mut x: f64, mut e: i32) -> f64 {
    while e.abs() > 1000 {
        let step = 1000 * e.signum();
        x *= 2f64.powi(step);
        e -= step;
    }
    x * 2f64.powi(e)
}

trait SolverScalar:
    faer::traits::ComplexField
    + Copy
    + std::ops::MulAssign
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
    + 'static
{
    fn from_real(x: f64) -> Self;
    /// The elements of `a`, if they are of this type and in C order.
    fn elements(_a: &Array) -> Option<&[Self]> {
        None
    }
    /// The eigenvalues, smallest first, of the matrix with the lower triangle of `a`, and its
    /// eigenvectors when `vectors`.
    fn symmetric_eigen(a: Mat<Self>, vectors: bool) -> Result<(Vec<f64>, Option<Mat<Self>>)> {
        let n = a.nrows();
        let mut u = vectors.then(|| Mat::<Self>::zeros(n, n));
        let out = u.as_mut().map(Mat::as_mut);
        let values = par::faer(n * n >= 1 << 19, |par| {
            decomp::self_adjoint_eigen(a.as_ref(), out, par)
        })?;
        Ok((values.into_iter().map(Self::real_part).collect(), u))
    }
    fn abs_val(self) -> f64;
    fn scale_pow2(self, e: i32) -> Self;
    fn real_part(self) -> f64;
    fn imag_part(self) -> f64;
    fn from_re_im(re: f64, im: f64) -> Self;
    fn is_finite_val(self) -> bool;
    fn conj_val(self) -> Self;
    fn div_real(self, r: f64) -> Self;
    fn unit_phase(self) -> Self;
    /// `self + a * b`, fused for reals as BLAS kernels have it.
    fn add_product(self, a: Self, b: Self) -> Self;
    fn eigen(m: MatRef<'_, Self>, vectors: bool, par: Par) -> Result<(Vec<c64>, Option<Mat<c64>>)>;
}

impl SolverScalar for f64 {
    fn elements(a: &Array) -> Option<&[f64]> {
        a.as_slice()
    }
    fn symmetric_eigen(a: Mat<f64>, vectors: bool) -> Result<(Vec<f64>, Option<Mat<f64>>)> {
        if vectors && a.nrows() < blocked::FROM {
            let mut u = Mat::zeros(a.nrows(), a.nrows());
            let values = decomp::self_adjoint_eigen(a.as_ref(), Some(u.as_mut()), Par::Seq)?;
            return Ok((values, Some(u)));
        }
        blocked::symmetric_eigen(a, vectors).ok_or(Error::NoConvergence)
    }
    fn from_real(x: f64) -> Self {
        x
    }
    fn abs_val(self) -> f64 {
        self.abs()
    }
    fn scale_pow2(self, e: i32) -> Self {
        times_pow2_f64(self, e)
    }
    fn real_part(self) -> f64 {
        self
    }
    fn imag_part(self) -> f64 {
        0.0
    }
    fn from_re_im(re: f64, _im: f64) -> Self {
        re
    }
    fn is_finite_val(self) -> bool {
        self.is_finite()
    }
    fn conj_val(self) -> Self {
        self
    }
    fn div_real(self, r: f64) -> Self {
        self / r
    }
    fn unit_phase(self) -> Self {
        if self > 0.0 {
            1.0
        } else if self < 0.0 {
            -1.0
        } else {
            0.0
        }
    }
    fn add_product(self, a: Self, b: Self) -> Self {
        a.mul_add(b, self)
    }
    fn eigen(m: MatRef<'_, Self>, vectors: bool, par: Par) -> Result<(Vec<c64>, Option<Mat<c64>>)> {
        decomp::eigen_real(m, vectors, par)
    }
}

impl SolverScalar for c64 {
    fn from_real(x: f64) -> Self {
        c64::new(x, 0.0)
    }
    fn abs_val(self) -> f64 {
        self.re.hypot(self.im)
    }
    fn scale_pow2(self, e: i32) -> Self {
        c64::new(times_pow2_f64(self.re, e), times_pow2_f64(self.im, e))
    }
    fn real_part(self) -> f64 {
        self.re
    }
    fn imag_part(self) -> f64 {
        self.im
    }
    fn from_re_im(re: f64, im: f64) -> Self {
        c64::new(re, im)
    }
    fn is_finite_val(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
    fn conj_val(self) -> Self {
        self.conj()
    }
    fn div_real(self, r: f64) -> Self {
        c64::new(self.re / r, self.im / r)
    }
    fn unit_phase(self) -> Self {
        let mag = self.abs_val();
        if mag == 0.0 {
            c64::new(0.0, 0.0)
        } else {
            self.div_real(mag)
        }
    }
    fn add_product(self, a: Self, b: Self) -> Self {
        self + a * b
    }
    fn eigen(m: MatRef<'_, Self>, vectors: bool, par: Par) -> Result<(Vec<c64>, Option<Mat<c64>>)> {
        decomp::eigen_complex(m, vectors, par)
    }
}

fn balanced_mat<T: SolverScalar>(a: Mat<T>) -> (Mat<T>, i32) {
    let mut big = 0.0f64;
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            big = big.max(a[(i, j)].abs_val());
        }
    }
    if big == 0.0 || (2f64.powi(-400)..2f64.powi(400)).contains(&big) {
        return (a, 0);
    }
    let e = big.log2().round() as i32;
    (
        Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)].scale_pow2(-e)),
        e,
    )
}

/// The elements of `a` for a solver that takes finite numbers only: `refusal` if there are others.
fn load_solver_vec<T: SolverScalar>(
    a: &Array,
    target_work_dt: DType,
    refusal: impl FnOnce() -> Error,
) -> Result<Cow<'_, [T]>> {
    let out = load_any_vec::<T>(a, target_work_dt)?;
    if !all_finite(&out) {
        return Err(refusal());
    }
    Ok(out)
}

/// The elements of `a` in C order as `T`, borrowed where that is what `a` holds.
fn load_any_vec<T: SolverScalar>(a: &Array, target_work_dt: DType) -> Result<Cow<'_, [T]>> {
    if let Some(s) = T::elements(a) {
        return Ok(Cow::Borrowed(s));
    }
    let c = c_copy_if_needed(&cast_array(a, target_work_dt)?)?;
    Ok(Cow::Owned(if target_work_dt == DType::C128 {
        let s = array_to_c_vec::<Complex<f64>>(&c)?;
        s.into_iter().map(|z| T::from_re_im(z.re, z.im)).collect()
    } else {
        let s = array_to_c_vec::<f64>(&c)?;
        s.into_iter().map(T::from_real).collect()
    }))
}

fn all_finite<T: SolverScalar>(x: &[T]) -> bool {
    x.iter().all(|x| x.is_finite_val())
}

fn no_svd() -> Error {
    Error::linalg("SVD did not converge")
}

fn no_eigenvalues() -> Error {
    Error::linalg("Eigenvalues did not converge")
}

fn not_finite() -> Error {
    Error::linalg("Array must not contain infs or NaNs")
}

fn store_solver_vec<T: SolverScalar>(
    data: Vec<T>,
    shape: &[usize],
    out_dt: DType,
) -> Result<Array> {
    match out_dt {
        DType::F32 | DType::F64 => {
            // In place for reals: the collected `Vec` takes over the memory of `data`.
            store_real_vec(data.into_iter().map(T::real_part).collect(), shape, out_dt)
        }
        DType::C64 => Array::from_vec(
            data.iter()
                .map(|x| Complex::new(x.real_part() as f32, x.imag_part() as f32))
                .collect(),
            shape,
        ),
        DType::C128 => Array::from_vec(
            data.iter()
                .map(|x| Complex::new(x.real_part(), x.imag_part()))
                .collect(),
            shape,
        ),
        _ => Err(Error::InvalidValue),
    }
}

fn store_real_vec(data: Vec<f64>, shape: &[usize], real_dt: DType) -> Result<Array> {
    if real_dt == DType::F32 {
        Array::from_vec(data.into_iter().map(|x| x as f32).collect(), shape)
    } else {
        Array::from_vec(data, shape)
    }
}

/// LU with partial pivoting by plain arithmetic, for matrices with infinities and NaNs, which then
/// spread as in LAPACK: `L` and `U` in one row-major matrix, the rows in pivot order, and the sign
/// of that order.
fn lu_ieee<T: SolverScalar>(a: &[T], m: usize) -> (Vec<T>, Vec<usize>, f64) {
    let mut lu = a.to_vec();
    let mut rows: Vec<usize> = (0..m).collect();
    let mut sign = 1.0;
    for k in 0..m {
        let mut p = k;
        for i in k + 1..m {
            if lu[i * m + k].abs_val() > lu[p * m + k].abs_val() {
                p = i;
            }
        }
        if p != k {
            for j in 0..m {
                lu.swap(k * m + j, p * m + j);
            }
            rows.swap(k, p);
            sign = -sign;
        }
        let pivot = lu[k * m + k];
        if pivot.abs_val() == 0.0 {
            continue;
        }
        for i in k + 1..m {
            let l = lu[i * m + k] / pivot;
            lu[i * m + k] = l;
            for j in k + 1..m {
                lu[i * m + j] = lu[i * m + j] - l * lu[k * m + j];
            }
        }
    }
    (lu, rows, sign)
}

/// `a @ x = b` by [`lu_ieee`]; `b` has `nrhs` columns.
fn solve_ieee<T: SolverScalar>(a: &[T], b: &[T], m: usize, nrhs: usize) -> Result<Vec<T>> {
    let (lu, rows, _) = lu_ieee(a, m);
    if (0..m).any(|i| lu[i * m + i].abs_val() == 0.0) {
        return Err(Error::Singular);
    }
    let mut x = vec![T::from_real(0.0); m * nrhs];
    for c in 0..nrhs {
        for i in 0..m {
            let mut v = b[rows[i] * nrhs + c];
            for j in 0..i {
                v -= lu[i * m + j] * x[j * nrhs + c];
            }
            x[i * nrhs + c] = v;
        }
        for i in (0..m).rev() {
            let mut v = x[i * nrhs + c];
            for j in i + 1..m {
                v -= lu[i * m + j] * x[j * nrhs + c];
            }
            x[i * nrhs + c] = v / lu[i * m + i];
        }
    }
    Ok(x)
}

fn mat_from_row_major<T: SolverScalar>(slice: &[T], m: usize, n: usize) -> Mat<T> {
    blocked::from_rows(slice, m, n)
}

fn push_mat_row_major<T: SolverScalar>(out: &mut Vec<T>, m: faer::MatRef<'_, T>) {
    let at = out.len();
    out.resize(at + m.nrows() * m.ncols(), T::from_real(0.0));
    blocked::to_rows(&mut out[at..], m);
}

fn push_adjoint_row_major<T: SolverScalar>(out: &mut Vec<T>, m: faer::MatRef<'_, T>) {
    let at = out.len();
    push_mat_row_major(out, m.transpose());
    if T::from_re_im(0.0, 1.0).imag_part() != 0.0 {
        out[at..].iter_mut().for_each(|x| *x = x.conj_val());
    }
}

/// Whether `a`, with the factors `lu` of it, is singular by LAPACK's test: a pivot of exactly 0.
/// Bad scaling leaves small pivots, which are not 0. Rounding depends on the order of the sums, so
/// where faer's smallest pivot is within rounding of 0, LAPACK's order decides.
fn singular_lu<T: SolverScalar>(a: &[T], u: MatRef<'_, T>) -> bool {
    let m = u.nrows();
    let (low, high) = (0..m)
        .map(|i| u[(i, i)].abs_val())
        .fold((f64::INFINITY, 0.0f64), |(l, h), x| (l.min(x), h.max(x)));
    low == 0.0 || (low <= m as f64 * f64::EPSILON * high && lapack_zero_pivot(a, m))
}

/// Whether LU with partial pivoting meets a pivot of exactly 0 when each column is computed from
/// those before it, the order of LAPACK's `getrf` and, on most matrices, the rounding of OpenBLAS.
/// Which rank-deficient matrices leave an exact 0 depends on the BLAS, NumPy's too. `a` is `m` by `m` in row-major order.
fn lapack_zero_pivot<T: SolverScalar>(a: &[T], m: usize) -> bool {
    // LAPACK's `i?amax` compares complex numbers by this, not by their modulus.
    let size = |x: T| x.real_part().abs() + x.imag_part().abs();
    let mut lu = a.to_vec();
    for j in 0..m {
        for i in 1..m {
            let mut dot = T::from_real(0.0);
            for k in 0..i.min(j) {
                dot = dot.add_product(lu[i * m + k], lu[k * m + j]);
            }
            lu[i * m + j] -= dot;
        }
        let mut p = j;
        for i in j + 1..m {
            if size(lu[i * m + j]) > size(lu[p * m + j]) {
                p = i;
            }
        }
        if p != j {
            for k in 0..m {
                lu.swap(j * m + k, p * m + k);
            }
        }
        let pivot = lu[j * m + j];
        if pivot.abs_val() == 0.0 {
            return true;
        }
        let inverse = T::from_real(1.0) / pivot;
        for i in j + 1..m {
            lu[i * m + j] *= inverse;
        }
    }
    false
}

/// Whether a decomposition of `elements` in all should run on faer's threads: large, and not one
/// of those that [`blocked`] shares among threads by itself.
fn shares(elements: usize, columns: usize) -> bool {
    elements >= 1 << 19 && !blocked::pays_off(columns)
}

fn solver_work_dtype(work_dt: DType) -> DType {
    if work_dt.is_complex() {
        DType::C128
    } else {
        DType::F64
    }
}

/// `numpy.linalg.solve`: solves `a @ x == b` with stacked N-D broadcasting.
pub fn solve(a: &Array, b: &Array) -> Result<Array> {
    let (work_dt, _) = linalg_float_dtype(&[a, b])?;
    check_square(a)?;
    if b.ndim() < 1 {
        return Err(Error::ShapeMismatch);
    }
    let m = a.shape()[a.ndim() - 2];

    // Distinguish 1D RHS `(m,)` vs >=2D batched RHS `(..., m, nrhs)`.
    let b_is_1d = b.ndim() == 1;
    let (b_m, nrhs, b_batch_slice) = if b_is_1d {
        (b.shape()[0], 1usize, &[][..])
    } else {
        let nb = b.ndim();
        (b.shape()[nb - 2], b.shape()[nb - 1], &b.shape()[..nb - 2])
    };
    if b_m != m {
        let (name, b_dims) = if b_is_1d {
            ("solve1", "(m)")
        } else {
            ("solve", "(m,n)")
        };
        return Err(Error::Value(format!(
            "{name}: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature \
             (m,m),{b_dims}->{b_dims} (size {b_m} is different from {m})"
        )));
    }
    let a_batch_slice = &a.shape()[..a.ndim() - 2];
    let batch = broadcast_shapes(a_batch_slice, b_batch_slice)?;

    let mut out_shape = batch.to_vec();
    out_shape.push(m);
    if !b_is_1d {
        out_shape.push(nrhs);
    }
    if out_shape.len() > MAX_NDIM {
        return Err(Error::TooManyDims(out_shape.len()));
    }
    if out_shape.contains(&0) {
        return Array::zeros(work_dt, &out_shape, Order::C);
    }

    let mut a_bshape = batch.to_vec();
    a_bshape.extend([m, m]);
    let mut b_bshape = batch.to_vec();
    b_bshape.push(m);
    if !b_is_1d {
        b_bshape.push(nrhs);
    }

    let a_b = a.broadcast_to(&a_bshape)?;
    let b_b = b.broadcast_to(&b_bshape)?;
    let batch_count = crate::memory::elements::<[f64; 4]>(&batch)?;
    let solver_dt = solver_work_dtype(work_dt);
    let big = shares(batch_count * m * m, m);

    #[allow(clippy::too_many_arguments)]
    fn solve_impl<T: SolverScalar>(
        a_b: &Array,
        b_b: &Array,
        solver_dt: DType,
        batch_count: usize,
        m: usize,
        nrhs: usize,
        big: bool,
        out_shape: &[usize],
        work_dt: DType,
    ) -> Result<Array> {
        let va = load_any_vec::<T>(a_b, solver_dt)?;
        let vb = load_any_vec::<T>(b_b, solver_dt)?;
        let a_len = m * m;
        let b_len = m * nrhs;
        let out = par::faer(big, |par| -> Result<Vec<T>> {
            let mut res = Vec::with_capacity(batch_count * b_len);
            for idx in 0..batch_count {
                let (ai, bi) = (
                    &va[idx * a_len..(idx + 1) * a_len],
                    &vb[idx * b_len..(idx + 1) * b_len],
                );
                if !all_finite(ai) || !all_finite(bi) {
                    res.extend(solve_ieee(ai, bi, m, nrhs)?);
                    continue;
                }
                let lu = Lu::new(mat_from_row_major(ai, m, m), par);
                if singular_lu(ai, lu.factors.as_ref()) {
                    return Err(Error::Singular);
                }
                let mut xm = mat_from_row_major(bi, m, nrhs);
                lu.solve(xm.as_mut(), par);
                push_mat_row_major(&mut res, xm.as_ref());
            }
            Ok(res)
        })?;
        store_solver_vec(out, out_shape, work_dt)
    }

    if solver_dt == DType::C128 {
        solve_impl::<c64>(
            &a_b,
            &b_b,
            solver_dt,
            batch_count,
            m,
            nrhs,
            big,
            &out_shape,
            work_dt,
        )
    } else {
        solve_impl::<f64>(
            &a_b,
            &b_b,
            solver_dt,
            batch_count,
            m,
            nrhs,
            big,
            &out_shape,
            work_dt,
        )
    }
}

/// `numpy.linalg.inv`: matrix inverse of a square matrix (or stack).
pub fn inv(a: &Array) -> Result<Array> {
    let (work_dt, _) = linalg_float_dtype(&[a])?;
    let nd = a.ndim();
    check_square(a)?;
    let m = a.shape()[nd - 1];
    if a.is_empty() {
        return Array::zeros(work_dt, a.shape(), Order::C);
    }
    let batch_count = crate::memory::elements::<[f64; 4]>(&a.shape()[..nd - 2])?;
    let solver_dt = solver_work_dtype(work_dt);
    let big = shares(a.len(), m);

    fn inv_impl<T: SolverScalar>(
        a: &Array,
        solver_dt: DType,
        batch_count: usize,
        m: usize,
        big: bool,
        work_dt: DType,
    ) -> Result<Array> {
        let va = load_any_vec::<T>(a, solver_dt)?;
        let a_len = m * m;
        let out = par::faer(big, |par| -> Result<Vec<T>> {
            let mut res = Vec::with_capacity(batch_count * a_len);
            for idx in 0..batch_count {
                let ai = &va[idx * a_len..(idx + 1) * a_len];
                if !all_finite(ai) {
                    let one = |i| T::from_real(f64::from(u8::from(i % (m + 1) == 0)));
                    let eye: Vec<T> = (0..a_len).map(one).collect();
                    res.extend(solve_ieee(ai, &eye, m, m)?);
                    continue;
                }
                let lu = Lu::new(mat_from_row_major(ai, m, m), par);
                if singular_lu(ai, lu.factors.as_ref()) {
                    return Err(Error::Singular);
                }
                let inv_m = lu.inverse(par);
                push_mat_row_major(&mut res, inv_m.as_ref());
            }
            Ok(res)
        })?;
        store_solver_vec(out, a.shape(), work_dt)
    }

    if solver_dt == DType::C128 {
        inv_impl::<c64>(a, solver_dt, batch_count, m, big, work_dt)
    } else {
        inv_impl::<f64>(a, solver_dt, batch_count, m, big, work_dt)
    }
}

/// `numpy.linalg.slogdet`: returns `(sign, logabsdet)` of a square matrix (or stack).
///
/// Singular matrices yield `(0, -inf)` and `0x0` matrices yield `(1, 0)` without raising [`Error::Singular`].
pub fn slogdet(a: &Array) -> Result<(Array, Array)> {
    let (work_dt, real_dt) = linalg_float_dtype(&[a])?;
    let nd = a.ndim();
    check_square(a)?;
    let m = a.shape()[nd - 1];
    let batch = &a.shape()[..nd - 2];
    if batch.contains(&0) {
        return Ok((
            Array::zeros(work_dt, batch, Order::C)?,
            Array::zeros(real_dt, batch, Order::C)?,
        ));
    }
    let batch_count = crate::memory::elements::<[f64; 4]>(batch)?;
    if m == 0 {
        let ones = vec![1.0f64; batch_count];
        let zeros = vec![0.0f64; batch_count];
        let sign = if work_dt.is_complex() {
            let v: Vec<c64> = ones.into_iter().map(c64::from_real).collect();
            store_solver_vec(v, batch, work_dt)?
        } else {
            store_real_vec(ones, batch, real_dt)?
        };
        let logd = store_real_vec(zeros, batch, real_dt)?;
        return Ok((sign, logd));
    }

    let solver_dt = solver_work_dtype(work_dt);
    let big = shares(a.len(), m);

    #[allow(clippy::too_many_arguments)]
    fn slogdet_impl<T: SolverScalar>(
        a: &Array,
        solver_dt: DType,
        batch_count: usize,
        m: usize,
        big: bool,
        batch: &[usize],
        work_dt: DType,
        real_dt: DType,
    ) -> Result<(Array, Array)> {
        let va = load_any_vec::<T>(a, solver_dt)?;
        let a_len = m * m;
        let (signs, logs) = par::faer(big, |par| -> (Vec<T>, Vec<f64>) {
            let mut signs = Vec::with_capacity(batch_count);
            let mut logs = Vec::with_capacity(batch_count);
            for idx in 0..batch_count {
                let ai = &va[idx * a_len..(idx + 1) * a_len];
                let (diagonal, p_sign) = if all_finite(ai) {
                    let lu = Lu::new(mat_from_row_major(ai, m, m), par);
                    let forward = &lu.forward;
                    let mut seen = vec![false; forward.len()];
                    let mut p_sign = 1.0f64;
                    for start in 0..forward.len() {
                        let mut i = start;
                        while !seen[i] {
                            seen[i] = true;
                            i = forward[i];
                            if i != start && !seen[i] {
                                p_sign = -p_sign;
                            }
                        }
                    }
                    (
                        (0..m).map(|i| lu.factors[(i, i)]).collect::<Vec<T>>(),
                        p_sign,
                    )
                } else {
                    let (lu, _, p_sign) = lu_ieee(ai, m);
                    ((0..m).map(|i| lu[i * m + i]).collect(), p_sign)
                };
                let mut sign = T::from_real(p_sign);
                let mut log = 0.0f64;
                for x in diagonal {
                    let mag = x.abs_val();
                    if !mag.is_nan() {
                        sign *= x.unit_phase();
                    }
                    log += mag.ln();
                    if mag == 0.0 {
                        break;
                    }
                }
                if log == f64::NEG_INFINITY {
                    sign = T::from_real(0.0);
                }
                signs.push(sign);
                logs.push(log);
            }
            (signs, logs)
        });
        Ok((
            store_solver_vec(signs, batch, work_dt)?,
            store_real_vec(logs, batch, real_dt)?,
        ))
    }

    if solver_dt == DType::C128 {
        slogdet_impl::<c64>(a, solver_dt, batch_count, m, big, batch, work_dt, real_dt)
    } else {
        slogdet_impl::<f64>(a, solver_dt, batch_count, m, big, batch, work_dt, real_dt)
    }
}

/// `numpy.linalg.det`: determinant of a square matrix (or stack).
pub fn det(a: &Array) -> Result<Array> {
    let (sign, logd) = slogdet(a)?;
    if sign.is_empty() {
        return Ok(sign);
    }
    let work_dt = sign.dtype();
    let shape = sign.shape().to_vec();
    let log64 = cast_array(&logd, DType::F64)?;
    let logs = c_slice::<f64>(&log64)?;
    if work_dt.is_complex() {
        let sc = cast_array(&sign, DType::C128)?;
        let ss = c_slice::<Complex<f64>>(&sc)?;
        let vals: Vec<c64> = ss
            .iter()
            .zip(logs)
            .map(|(&s, &l)| {
                if (s.re == 0.0 && s.im == 0.0) || l == f64::NEG_INFINITY {
                    c64::new(0.0, 0.0)
                } else {
                    let mag = l.exp();
                    c64::new(s.re * mag, s.im * mag)
                }
            })
            .collect();
        store_solver_vec(vals, &shape, work_dt)
    } else {
        let sf = cast_array(&sign, DType::F64)?;
        let ss = c_slice::<f64>(&sf)?;
        let vals: Vec<f64> = ss
            .iter()
            .zip(logs)
            .map(|(&s, &l)| {
                if s == 0.0 || l == f64::NEG_INFINITY {
                    0.0
                } else {
                    s * l.exp()
                }
            })
            .collect();
        store_real_vec(vals, &shape, work_dt)
    }
}

/// `numpy.linalg.cholesky`: Cholesky factor (`L` if `!upper`, `U` if `upper`) of Hermitian/symmetric SPD matrix.
pub fn cholesky(a: &Array, upper: bool) -> Result<Array> {
    let (work_dt, _) = linalg_float_dtype(&[a])?;
    let nd = a.ndim();
    check_square(a)?;
    let m = a.shape()[nd - 1];
    if a.is_empty() {
        return Array::zeros(work_dt, a.shape(), Order::C);
    }
    let batch_count = crate::memory::elements::<[f64; 4]>(&a.shape()[..nd - 2])?;
    let solver_dt = solver_work_dtype(work_dt);
    let big = shares(a.len(), m);

    fn chol_impl<T: SolverScalar>(
        a: &Array,
        solver_dt: DType,
        batch_count: usize,
        m: usize,
        upper: bool,
        big: bool,
        work_dt: DType,
    ) -> Result<Array> {
        let va = load_solver_vec::<T>(a, solver_dt, || Error::NotPositiveDefinite)?;
        let a_len = m * m;
        let side = if upper { Side::Upper } else { Side::Lower };
        let out = par::faer(big, |par| -> Result<Vec<T>> {
            let mut res = Vec::with_capacity(batch_count * a_len);
            for idx in 0..batch_count {
                let am = mat_from_row_major(&va[idx * a_len..(idx + 1) * a_len], m, m);
                let chol = decomp::cholesky(am.as_ref(), side, par)?;
                let l = chol.as_ref();
                let start = res.len();
                if upper {
                    push_adjoint_row_major(&mut res, l);
                } else {
                    push_mat_row_major(&mut res, l);
                }
                // The diagonal is real, as LAPACK leaves it.
                for d in res[start..].iter_mut().step_by(m + 1) {
                    *d = T::from_real(d.real_part());
                }
            }
            Ok(res)
        })?;
        store_solver_vec(out, a.shape(), work_dt)
    }

    if solver_dt == DType::C128 {
        chol_impl::<c64>(a, solver_dt, batch_count, m, upper, big, work_dt)
    } else {
        chol_impl::<f64>(a, solver_dt, batch_count, m, upper, big, work_dt)
    }
}

/// `numpy.linalg.qr`: QR decomposition `(q, r)` of a matrix (or stack).
pub fn qr(a: &Array, complete: bool) -> Result<(Array, Array)> {
    let (work_dt, _) = linalg_float_dtype(&[a])?;
    let nd = a.ndim();
    check_stacked(a)?;
    let (m, n) = (a.shape()[nd - 2], a.shape()[nd - 1]);
    let batch = &a.shape()[..nd - 2];
    let k = if complete { m } else { m.min(n) };
    let mut q_shape = batch.to_vec();
    q_shape.extend([m, k]);
    let mut r_shape = batch.to_vec();
    r_shape.extend([k, n]);
    if a.is_empty() {
        let q = if complete {
            identity_stack(work_dt, batch, m)?
        } else {
            Array::zeros(work_dt, &q_shape, Order::C)?
        };
        return Ok((q, Array::zeros(work_dt, &r_shape, Order::C)?));
    }
    let batch_count = crate::memory::elements::<[f64; 4]>(batch)?;
    let solver_dt = solver_work_dtype(work_dt);
    let big = shares(a.len(), m.min(n));

    #[allow(clippy::too_many_arguments)]
    fn qr_impl<T: SolverScalar>(
        a: &Array,
        solver_dt: DType,
        batch_count: usize,
        m: usize,
        n: usize,
        k: usize,
        big: bool,
        q_shape: &[usize],
        r_shape: &[usize],
        work_dt: DType,
    ) -> Result<(Array, Array)> {
        let va = load_solver_vec::<T>(a, solver_dt, not_finite)?;
        let a_len = m * n;
        let (qs, rs) = par::faer(big, |par| -> (Vec<T>, Vec<T>) {
            let mut qs = Vec::with_capacity(batch_count * m * k);
            let mut rs = Vec::with_capacity(batch_count * k * n);
            for idx in 0..batch_count {
                let (am, e) = balanced_mat(mat_from_row_major(
                    &va[idx * a_len..(idx + 1) * a_len],
                    m,
                    n,
                ));
                let qr = Qr::new(am, par);
                let q = qr.q(k, par);
                push_mat_row_major(&mut qs, q.as_ref());
                let at = rs.len();
                push_mat_row_major(&mut rs, qr.r(k).as_ref());
                if e != 0 {
                    rs[at..].iter_mut().for_each(|x| *x = x.scale_pow2(e));
                }
            }
            (qs, rs)
        });
        Ok((
            store_solver_vec(qs, q_shape, work_dt)?,
            store_solver_vec(rs, r_shape, work_dt)?,
        ))
    }

    if solver_dt == DType::C128 {
        qr_impl::<c64>(
            a,
            solver_dt,
            batch_count,
            m,
            n,
            k,
            big,
            &q_shape,
            &r_shape,
            work_dt,
        )
    } else {
        qr_impl::<f64>(
            a,
            solver_dt,
            batch_count,
            m,
            n,
            k,
            big,
            &q_shape,
            &r_shape,
            work_dt,
        )
    }
}

/// `numpy.linalg.qr(mode='raw')`: the Householder vectors and factors `(h, tau)` as LAPACK's
/// `geqrf` leaves them, with `h` transposed: row `j` of `h` holds column `j` of `R` up to its
/// diagonal, and after that the tail of the vector `v` of `H(j) = I - tau[j] v v^H`.
///
/// ```
/// use numers::{Array, linalg::qr_raw};
///
/// let a = Array::from_vec(vec![3.0, 4.0], &[2, 1])?;
/// let (h, tau) = qr_raw(&a)?;
/// assert_eq!(h.to_vec::<f64>(), Some(vec![-5.0, 0.5]));
/// assert_eq!(tau.to_vec::<f64>(), Some(vec![1.6]));
/// # Ok::<(), numers::Error>(())
/// ```
pub fn qr_raw(a: &Array) -> Result<(Array, Array)> {
    let (work_dt, _) = linalg_float_dtype(&[a])?;
    check_stacked(a)?;
    if work_dt.is_complex() {
        qr_raw_impl::<c64>(a, work_dt)
    } else {
        qr_raw_impl::<f64>(a, work_dt)
    }
}

/// NumPy's deprecated `qr(a, mode='economic')`: the factored matrix of [`qr_raw`], with `R` in its
/// upper triangle.
pub fn qr_economic(a: &Array) -> Result<Array> {
    qr_raw(a)?.0.swapaxes(-1, -2)
}

fn qr_raw_impl<T: SolverScalar>(a: &Array, work_dt: DType) -> Result<(Array, Array)> {
    let nd = a.ndim();
    let (m, n) = (a.shape()[nd - 2], a.shape()[nd - 1]);
    let batch = &a.shape()[..nd - 2];
    // Columns are contiguous in the transposed matrix, which is also what comes out.
    let mut h = load_any_vec::<T>(&a.m_t()?, solver_work_dtype(work_dt))?.into_owned();
    let k = m.min(n);
    let mut tau = Vec::with_capacity(batch.iter().product::<usize>() * k);
    for mat in h.chunks_mut((m * n).max(1)) {
        for i in 0..k {
            let (done, rest) = mat.split_at_mut((i + 1) * m);
            let v = &mut done[i * m + i..];
            let alpha = v[0];
            let tail = v[1..].iter().fold(0.0f64, |s, x| s.hypot(x.abs_val()));
            if tail == 0.0 && alpha.imag_part() == 0.0 {
                tau.push(T::from_real(0.0));
                continue;
            }
            let beta = -alpha.abs_val().hypot(tail).copysign(alpha.real_part());
            let t = T::from_re_im((beta - alpha.real_part()) / beta, -alpha.imag_part() / beta);
            let scale = alpha - T::from_real(beta);
            for x in &mut v[1..] {
                *x /= scale;
            }
            v[0] = T::from_real(beta);
            for col in rest.chunks_mut(m) {
                let w = &mut col[i..];
                // w -= conj(tau) v (v^H w), where v[0] counts as 1.
                let zero = T::from_real(0.0);
                let dot = v[1..]
                    .iter()
                    .zip(&w[1..])
                    .fold(zero - w[0], |s, (x, y)| s - x.conj_val() * *y);
                let f = t.conj_val() * dot;
                w[0] -= zero - f;
                for (x, y) in v[1..].iter().zip(&mut w[1..]) {
                    *y -= zero - f * *x;
                }
            }
            tau.push(t);
        }
    }
    let shape = |tail: &[usize]| [batch, tail].concat();
    Ok((
        store_solver_vec(h, &shape(&[n, m]), work_dt)?,
        store_solver_vec(tau, &shape(&[k]), work_dt)?,
    ))
}

/// `numpy.linalg.svd`: singular value decomposition `(u, s, vh)` of a matrix (or stack).
pub fn svd(a: &Array, full_matrices: bool) -> Result<(Array, Array, Array)> {
    let (work_dt, real_dt) = linalg_float_dtype(&[a])?;
    let nd = a.ndim();
    check_stacked(a)?;
    let (m, n) = (a.shape()[nd - 2], a.shape()[nd - 1]);
    let batch = &a.shape()[..nd - 2];
    let k = m.min(n);
    let u_cols = if full_matrices { m } else { k };
    let vh_rows = if full_matrices { n } else { k };
    let mut u_shape = batch.to_vec();
    u_shape.extend([m, u_cols]);
    let mut s_shape = batch.to_vec();
    s_shape.push(k);
    let mut vh_shape = batch.to_vec();
    vh_shape.extend([vh_rows, n]);

    if a.is_empty() {
        // Without singular vectors the square factors are identities.
        let (u, vh) = if full_matrices {
            (
                identity_stack(work_dt, batch, m)?,
                identity_stack(work_dt, batch, n)?,
            )
        } else {
            (
                Array::zeros(work_dt, &u_shape, Order::C)?,
                Array::zeros(work_dt, &vh_shape, Order::C)?,
            )
        };
        return Ok((u, Array::zeros(real_dt, &s_shape, Order::C)?, vh));
    }

    let batch_count = crate::memory::elements::<[f64; 4]>(batch)?;
    let solver_dt = solver_work_dtype(work_dt);
    let big = a.len() >= 1 << 19;

    #[allow(clippy::too_many_arguments)]
    fn svd_impl<T: SolverScalar>(
        a: &Array,
        solver_dt: DType,
        batch_count: usize,
        m: usize,
        n: usize,
        k: usize,
        u_cols: usize,
        vh_rows: usize,
        full_matrices: bool,
        big: bool,
        u_shape: &[usize],
        s_shape: &[usize],
        vh_shape: &[usize],
        work_dt: DType,
        real_dt: DType,
    ) -> Result<(Array, Array, Array)> {
        let va = load_solver_vec::<T>(a, solver_dt, no_svd)?;
        let a_len = m * n;
        let (us, ss, vhs) = par::faer(big, |par| -> Result<(Vec<T>, Vec<f64>, Vec<T>)> {
            let mut us = Vec::with_capacity(batch_count * m * u_cols);
            let mut ss = Vec::with_capacity(batch_count * k);
            let mut vhs = Vec::with_capacity(batch_count * vh_rows * n);
            for idx in 0..batch_count {
                let (am, e) = balanced_mat(mat_from_row_major(
                    &va[idx * a_len..(idx + 1) * a_len],
                    m,
                    n,
                ));
                let vectors = if full_matrices {
                    Vectors::Full
                } else {
                    Vectors::Thin
                };
                let dec = decomp::svd(am.as_ref(), vectors, par)?;
                push_mat_row_major(&mut us, dec.u.as_ref());
                for &sv in &dec.s {
                    ss.push(times_pow2_f64(sv.real_part(), e));
                }
                push_adjoint_row_major(&mut vhs, dec.v.as_ref());
            }
            Ok((us, ss, vhs))
        })?;
        Ok((
            store_solver_vec(us, u_shape, work_dt)?,
            store_real_vec(ss, s_shape, real_dt)?,
            store_solver_vec(vhs, vh_shape, work_dt)?,
        ))
    }

    if solver_dt == DType::C128 {
        svd_impl::<c64>(
            a,
            solver_dt,
            batch_count,
            m,
            n,
            k,
            u_cols,
            vh_rows,
            full_matrices,
            big,
            &u_shape,
            &s_shape,
            &vh_shape,
            work_dt,
            real_dt,
        )
    } else {
        svd_impl::<f64>(
            a,
            solver_dt,
            batch_count,
            m,
            n,
            k,
            u_cols,
            vh_rows,
            full_matrices,
            big,
            &u_shape,
            &s_shape,
            &vh_shape,
            work_dt,
            real_dt,
        )
    }
}

/// `numpy.linalg.svdvals`: singular values in descending order.
pub fn svdvals(a: &Array) -> Result<Array> {
    let (work_dt, real_dt) = linalg_float_dtype(&[a])?;
    let nd = a.ndim();
    check_stacked(a)?;
    let (m, n) = (a.shape()[nd - 2], a.shape()[nd - 1]);
    let batch = &a.shape()[..nd - 2];
    let k = m.min(n);
    let mut s_shape = batch.to_vec();
    s_shape.push(k);
    if a.is_empty() {
        return Array::zeros(real_dt, &s_shape, Order::C);
    }

    let batch_count = crate::memory::elements::<[f64; 4]>(batch)?;
    let solver_dt = solver_work_dtype(work_dt);
    let big = a.len() >= 1 << 19;

    #[allow(clippy::too_many_arguments)]
    fn svdvals_impl<T: SolverScalar>(
        a: &Array,
        solver_dt: DType,
        batch_count: usize,
        m: usize,
        n: usize,
        k: usize,
        big: bool,
        s_shape: &[usize],
        real_dt: DType,
    ) -> Result<Array> {
        let va = load_solver_vec::<T>(a, solver_dt, no_svd)?;
        let a_len = m * n;
        let ss = par::faer(big, |par| -> Result<Vec<f64>> {
            let mut ss = Vec::with_capacity(batch_count * k);
            for idx in 0..batch_count {
                let (am, e) = balanced_mat(mat_from_row_major(
                    &va[idx * a_len..(idx + 1) * a_len],
                    m,
                    n,
                ));
                for sv in decomp::singular_values(am.as_ref(), par)? {
                    ss.push(times_pow2_f64(sv.real_part(), e));
                }
            }
            Ok(ss)
        })?;
        store_real_vec(ss, s_shape, real_dt)
    }

    if solver_dt == DType::C128 {
        svdvals_impl::<c64>(a, solver_dt, batch_count, m, n, k, big, &s_shape, real_dt)
    } else {
        svdvals_impl::<f64>(a, solver_dt, batch_count, m, n, k, big, &s_shape, real_dt)
    }
}

/// `numpy.linalg.eigh`: eigenvalues (ascending) and eigenvectors of a symmetric/Hermitian matrix (or stack).
pub fn eigh(a: &Array, upper: bool) -> Result<(Array, Array)> {
    let (work_dt, real_dt) = linalg_float_dtype(&[a])?;
    let nd = a.ndim();
    check_square(a)?;
    let m = a.shape()[nd - 1];
    let batch = &a.shape()[..nd - 2];
    let mut w_shape = batch.to_vec();
    w_shape.push(m);
    if a.is_empty() {
        return Ok((
            Array::zeros(real_dt, &w_shape, Order::C)?,
            Array::zeros(work_dt, a.shape(), Order::C)?,
        ));
    }

    let batch_count = crate::memory::elements::<[f64; 4]>(batch)?;
    let solver_dt = solver_work_dtype(work_dt);

    #[allow(clippy::too_many_arguments)]
    fn eigh_impl<T: SolverScalar>(
        a: &Array,
        solver_dt: DType,
        batch_count: usize,
        m: usize,
        upper: bool,
        w_shape: &[usize],
        work_dt: DType,
        real_dt: DType,
    ) -> Result<(Array, Array)> {
        let va = load_solver_vec::<T>(a, solver_dt, no_eigenvalues)?;
        let a_len = m * m;
        let side = if upper { Side::Upper } else { Side::Lower };
        let mut ws = Vec::with_capacity(batch_count * m);
        let mut vs = Vec::with_capacity(batch_count * a_len);
        for idx in 0..batch_count {
            let (am, e) = balanced_mat(mat_from_row_major(
                &va[idx * a_len..(idx + 1) * a_len],
                m,
                m,
            ));
            // The solver reads the lower triangle, which the adjoint fills from the upper.
            let am = if side == Side::Upper {
                am.adjoint().to_owned()
            } else {
                am
            };
            let (values, u) = T::symmetric_eigen(am, true)?;
            ws.extend(values.into_iter().map(|w| times_pow2_f64(w, e)));
            push_mat_row_major(&mut vs, u.expect("the vectors were asked for").as_ref());
        }
        Ok((
            store_real_vec(ws, w_shape, real_dt)?,
            store_solver_vec(vs, a.shape(), work_dt)?,
        ))
    }

    if solver_dt == DType::C128 {
        eigh_impl::<c64>(
            a,
            solver_dt,
            batch_count,
            m,
            upper,
            &w_shape,
            work_dt,
            real_dt,
        )
    } else {
        eigh_impl::<f64>(
            a,
            solver_dt,
            batch_count,
            m,
            upper,
            &w_shape,
            work_dt,
            real_dt,
        )
    }
}

/// `numpy.linalg.eigvalsh`: eigenvalues (ascending) of a symmetric/Hermitian matrix (or stack).
pub fn eigvalsh(a: &Array, upper: bool) -> Result<Array> {
    let (work_dt, real_dt) = linalg_float_dtype(&[a])?;
    let nd = a.ndim();
    check_square(a)?;
    let m = a.shape()[nd - 1];
    let batch = &a.shape()[..nd - 2];
    let mut w_shape = batch.to_vec();
    w_shape.push(m);
    if a.is_empty() {
        return Array::zeros(real_dt, &w_shape, Order::C);
    }

    let batch_count = crate::memory::elements::<[f64; 4]>(batch)?;
    let solver_dt = solver_work_dtype(work_dt);

    #[allow(clippy::too_many_arguments)]
    fn eigvalsh_impl<T: SolverScalar>(
        a: &Array,
        solver_dt: DType,
        batch_count: usize,
        m: usize,
        upper: bool,
        w_shape: &[usize],
        real_dt: DType,
    ) -> Result<Array> {
        let va = load_solver_vec::<T>(a, solver_dt, no_eigenvalues)?;
        let a_len = m * m;
        let mut ws = Vec::with_capacity(batch_count * m);
        for idx in 0..batch_count {
            let am = mat_from_row_major(&va[idx * a_len..(idx + 1) * a_len], m, m);
            // The solver reads the lower triangle, which the adjoint fills from the upper.
            let am = if upper { am.adjoint().to_owned() } else { am };
            let (am, e) = balanced_mat(am);
            let (values, _) = T::symmetric_eigen(am, false)?;
            ws.extend(values.into_iter().map(|w| times_pow2_f64(w, e)));
        }
        store_real_vec(ws, w_shape, real_dt)
    }

    if solver_dt == DType::C128 {
        eigvalsh_impl::<c64>(a, solver_dt, batch_count, m, upper, &w_shape, real_dt)
    } else {
        eigvalsh_impl::<f64>(a, solver_dt, batch_count, m, upper, &w_shape, real_dt)
    }
}

/// `numpy.linalg.eig`: eigenvalues and right eigenvectors of a square matrix (or stack).
///
/// Both are complex, also when every eigenvalue is real, as in NumPy since 2.5.
pub fn eig(a: &Array) -> Result<Eig> {
    let (work_dt, real_dt) = linalg_float_dtype(&[a])?;
    let nd = a.ndim();
    check_square(a)?;
    let m = a.shape()[nd - 1];
    let batch = &a.shape()[..nd - 2];
    let mut val_shape = batch.to_vec();
    val_shape.push(m);
    if a.is_empty() {
        return Ok(Eig {
            eigenvalues: Array::zeros(complex_of(real_dt), &val_shape, Order::C)?,
            eigenvectors: Array::zeros(complex_of(real_dt), a.shape(), Order::C)?,
        });
    }

    let batch_count = crate::memory::elements::<[f64; 4]>(batch)?;
    let solver_dt = solver_work_dtype(work_dt);
    let big = a.len() >= 1 << 19;

    #[allow(clippy::too_many_arguments)]
    fn eig_impl<T: SolverScalar>(
        a: &Array,
        solver_dt: DType,
        batch_count: usize,
        m: usize,
        big: bool,
        val_shape: &[usize],
        real_dt: DType,
    ) -> Result<Eig> {
        let va = load_solver_vec::<T>(a, solver_dt, not_finite)?;
        let a_len = m * m;
        let (vals, vecs) = par::faer(big, |par| -> Result<(Vec<c64>, Vec<c64>)> {
            let mut vals = Vec::with_capacity(batch_count * m);
            let mut vecs = Vec::with_capacity(batch_count * a_len);
            for idx in 0..batch_count {
                let (am, e) = balanced_mat(mat_from_row_major(
                    &va[idx * a_len..(idx + 1) * a_len],
                    m,
                    m,
                ));
                let (w, u) = T::eigen(am.as_ref(), true, par)?;
                let u = u.ok_or(Error::NoConvergence)?;
                for wi in w {
                    vals.push(wi.scale_pow2(e));
                }
                let mut col_norms = vec![1.0f64; m];
                for (j, cn) in col_norms.iter_mut().enumerate() {
                    let mut n2 = 0.0f64;
                    for i in 0..m {
                        let c = u[(i, j)];
                        n2 += c.re * c.re + c.im * c.im;
                    }
                    let nrm = n2.sqrt();
                    if nrm > 0.0 {
                        *cn = nrm;
                    }
                }
                for i in 0..m {
                    for (j, &cn) in col_norms.iter().enumerate() {
                        let c = u[(i, j)];
                        vecs.push(c64::new(c.re / cn, c.im / cn));
                    }
                }
            }
            Ok((vals, vecs))
        })?;
        let c_dt = complex_of(real_dt);
        Ok(Eig {
            eigenvalues: store_solver_vec(vals, val_shape, c_dt)?,
            eigenvectors: store_solver_vec(vecs, a.shape(), c_dt)?,
        })
    }

    if solver_dt == DType::C128 {
        eig_impl::<c64>(a, solver_dt, batch_count, m, big, &val_shape, real_dt)
    } else {
        eig_impl::<f64>(a, solver_dt, batch_count, m, big, &val_shape, real_dt)
    }
}

/// The complex dtype whose parts are `real`.
fn complex_of(real: DType) -> DType {
    if real == DType::F32 {
        DType::C64
    } else {
        DType::C128
    }
}

/// `numpy.linalg.eigvals`: eigenvalues of a square matrix (or stack), complex as those of [`eig`].
pub fn eigvals(a: &Array) -> Result<EigVals> {
    let w = real_or_complex_eigvals(a)?;
    let dtype = w.dtype();
    if dtype.is_complex() {
        return Ok(w);
    }
    w.astype(complex_of(dtype))
}

/// [`eigvals`], with a real dtype if `a` and all of them are real: the roots of polynomials.
pub(crate) fn real_or_complex_eigvals(a: &Array) -> Result<EigVals> {
    let (work_dt, real_dt) = linalg_float_dtype(&[a])?;
    let nd = a.ndim();
    check_square(a)?;
    let m = a.shape()[nd - 1];
    let batch = &a.shape()[..nd - 2];
    let mut val_shape = batch.to_vec();
    val_shape.push(m);
    if a.is_empty() {
        return Array::zeros(work_dt, &val_shape, Order::C);
    }

    let batch_count = crate::memory::elements::<[f64; 4]>(batch)?;
    let solver_dt = solver_work_dtype(work_dt);
    let big = a.len() >= 1 << 19;

    #[allow(clippy::too_many_arguments)]
    fn eigvals_impl<T: SolverScalar>(
        a: &Array,
        solver_dt: DType,
        batch_count: usize,
        m: usize,
        big: bool,
        val_shape: &[usize],
        work_dt: DType,
        real_dt: DType,
    ) -> Result<EigVals> {
        let va = load_solver_vec::<T>(a, solver_dt, not_finite)?;
        let a_len = m * m;
        let (vals, any_complex_eig) = par::faer(big, |par| -> Result<(Vec<c64>, bool)> {
            let mut vals = Vec::with_capacity(batch_count * m);
            let mut has_imag = false;
            for idx in 0..batch_count {
                let (am, e) = balanced_mat(mat_from_row_major(
                    &va[idx * a_len..(idx + 1) * a_len],
                    m,
                    m,
                ));
                let (w, _) = T::eigen(am.as_ref(), false, par)?;
                for wi in w {
                    let scaled = wi.scale_pow2(e);
                    if scaled.im != 0.0 {
                        has_imag = true;
                    }
                    vals.push(scaled);
                }
            }
            Ok((vals, has_imag))
        })?;
        if !work_dt.is_complex() && !any_complex_eig {
            let rvals: Vec<f64> = vals.into_iter().map(|z| z.re).collect();
            store_real_vec(rvals, val_shape, real_dt)
        } else {
            store_solver_vec(vals, val_shape, complex_of(real_dt))
        }
    }

    if solver_dt == DType::C128 {
        eigvals_impl::<c64>(
            a,
            solver_dt,
            batch_count,
            m,
            big,
            &val_shape,
            work_dt,
            real_dt,
        )
    } else {
        eigvals_impl::<f64>(
            a,
            solver_dt,
            batch_count,
            m,
            big,
            &val_shape,
            work_dt,
            real_dt,
        )
    }
}

/// `numpy.linalg.lstsq`: least-squares solution `(x, residuals, rank, s)` to `a @ x = b`.
pub fn lstsq(a: &Array, b: &Array, rcond: Option<f64>) -> Result<Lstsq> {
    let (work_dt, real_dt) = linalg_float_dtype(&[a, b])?;
    for (x, ok) in [(b, (1..=2).contains(&b.ndim())), (a, a.ndim() == 2)] {
        if !ok {
            return Err(Error::LinAlg(format!(
                "{}-dimensional array given. Array must be two-dimensional",
                x.ndim()
            )));
        }
    }
    let (m, n) = (a.shape()[0], a.shape()[1]);
    let b_is_1d = b.ndim() == 1;
    let nrhs = if b_is_1d { 1 } else { b.shape()[1] };
    if b.shape()[0] != m {
        return Err(Error::linalg("Incompatible dimensions"));
    }
    let eps = match real_dt {
        DType::F32 => f64::from(f32::EPSILON),
        _ => f64::EPSILON,
    };
    let rcond_val = match rcond {
        None => eps * m.max(n) as f64,
        Some(r) if r < 0.0 => eps, // LAPACK: the machine precision
        Some(r) => r,
    };

    let x_shape: &[usize] = if b_is_1d { &[n] } else { &[n, nrhs] };
    let k = m.min(n);
    if nrhs == 0 && !a.is_empty() {
        // The rank and the singular values do not depend on `b`.
        let one = lstsq(a, &Array::zeros(work_dt, &[m], Order::C)?, rcond)?;
        return Ok(Lstsq {
            x: Array::zeros(work_dt, x_shape, Order::C)?,
            residuals: Array::zeros(real_dt, &[0], Order::C)?,
            ..one
        });
    }
    if a.is_empty() {
        // Nothing is fitted: all of `b` is left over.
        let residuals = if n == 0 && m > 0 {
            let rows = reshape_c(b, &[m, nrhs])?;
            let left = vector_norm(&cast_array(&rows, work_dt)?, Some(&[0]), false, 2.0)?;
            multiply_broadcast(&left, &left, real_dt)?
        } else {
            Array::zeros(real_dt, &[0], Order::C)?
        };
        return Ok(Lstsq {
            x: Array::zeros(work_dt, x_shape, Order::C)?,
            residuals,
            rank: 0,
            s: Array::zeros(real_dt, &[k], Order::C)?,
        });
    }

    let solver_dt = solver_work_dtype(work_dt);
    let big = m * n >= 1 << 19;

    type LstsqRaw<T> = (Vec<T>, Vec<f64>, usize, Vec<f64>);

    #[allow(clippy::too_many_arguments)]
    fn lstsq_impl<T: SolverScalar>(
        a: &Array,
        b: &Array,
        solver_dt: DType,
        m: usize,
        n: usize,
        nrhs: usize,
        rcond_val: f64,
        big: bool,
        x_shape: &[usize],
        work_dt: DType,
        real_dt: DType,
    ) -> Result<Lstsq> {
        let va = load_solver_vec::<T>(a, solver_dt, || {
            Error::linalg("SVD did not converge in Linear Least Squares")
        })?;
        let vb = load_solver_vec::<T>(b, solver_dt, || {
            Error::linalg("SVD did not converge in Linear Least Squares")
        })?;
        let (x_vec, res_vec, rank, s_vec) = par::faer(big, |par| -> Result<LstsqRaw<T>> {
            let am = mat_from_row_major(&va, m, n);
            let bm = mat_from_row_major(&vb, m, nrhs);
            let (bal, e) = balanced_mat(am.clone());
            let dec = decomp::svd(bal.as_ref(), Vectors::Thin, par)?;
            let sv: Vec<f64> = dec
                .s
                .iter()
                .map(|s| times_pow2_f64(s.real_part(), e))
                .collect();
            let cutoff = rcond_val * sv.first().copied().unwrap_or(0.0);
            let rank = sv.iter().filter(|&&s| s > cutoff).count();
            let mut c = decomp::mul(dec.u.as_ref().adjoint(), bm.as_ref(), par);
            for (i, &s) in sv.iter().enumerate() {
                let scale = if s > cutoff { 1.0 / s } else { 0.0 };
                for j in 0..nrhs {
                    c[(i, j)] *= T::from_real(scale);
                }
            }
            let xm = decomp::mul(dec.v.as_ref(), c.as_ref(), par);
            let residuals = if rank == n && m > n {
                let r = &bm - decomp::mul(am.as_ref(), xm.as_ref(), par);
                (0..nrhs)
                    .map(|j| {
                        (0..m)
                            .map(|i| {
                                let mag = r[(i, j)].abs_val();
                                mag * mag
                            })
                            .sum()
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let mut xv = Vec::with_capacity(n * nrhs);
            push_mat_row_major(&mut xv, xm.as_ref());
            Ok((xv, residuals, rank, sv))
        })?;
        let res_len = res_vec.len();
        let s_len = s_vec.len();
        Ok(Lstsq {
            x: store_solver_vec(x_vec, x_shape, work_dt)?,
            residuals: store_real_vec(res_vec, &[res_len], real_dt)?,
            rank,
            s: store_real_vec(s_vec, &[s_len], real_dt)?,
        })
    }

    if solver_dt == DType::C128 {
        lstsq_impl::<c64>(
            a, b, solver_dt, m, n, nrhs, rcond_val, big, x_shape, work_dt, real_dt,
        )
    } else {
        lstsq_impl::<f64>(
            a, b, solver_dt, m, n, nrhs, rcond_val, big, x_shape, work_dt, real_dt,
        )
    }
}

/// `numpy.linalg.pinv`: Moore-Penrose pseudo-inverse of a matrix (or stack).
pub fn pinv(a: &Array, rcond: Option<f64>, hermitian: bool) -> Result<Array> {
    let rcond = rcond
        .map(|r| Array::from_scalar(Scalar::F64(r)))
        .transpose()?;
    pinv_with(a, rcond.as_ref(), hermitian)
}

/// [`pinv`] with a cutoff for every matrix of a stack: `rcond` broadcasts to the stack.
pub fn pinv_with(a: &Array, rcond: Option<&Array>, hermitian: bool) -> Result<Array> {
    let (work_dt, real_dt) = linalg_float_dtype(&[a])?;
    let nd = a.ndim();
    check_stacked(a)?;
    let (m, n) = (a.shape()[nd - 2], a.shape()[nd - 1]);
    if hermitian {
        check_square(a)?;
    }
    let eps = if real_dt == DType::F32 {
        f32::EPSILON as f64
    } else {
        f64::EPSILON
    };

    let batch = &a.shape()[..nd - 2];
    let mut out_shape = batch.to_vec();
    out_shape.extend([n, m]);
    if a.is_empty() {
        return Array::zeros(work_dt, &out_shape, Order::C);
    }
    let batch_count = crate::memory::elements::<[f64; 4]>(batch)?;
    let rconds = match rcond {
        None => vec![m.max(n) as f64 * eps; batch_count],
        Some(r) => array_to_c_vec::<f64>(&cast_array(r, DType::F64)?.broadcast_to(batch)?)?,
    };
    let solver_dt = solver_work_dtype(work_dt);
    let big = a.len() >= 1 << 19;

    #[allow(clippy::too_many_arguments)]
    fn pinv_impl<T: SolverScalar>(
        a: &Array,
        solver_dt: DType,
        batch_count: usize,
        m: usize,
        n: usize,
        rconds: &[f64],
        hermitian: bool,
        big: bool,
        out_shape: &[usize],
        work_dt: DType,
    ) -> Result<Array> {
        let va = load_solver_vec::<T>(a, solver_dt, no_svd)?;
        let a_len = m * n;
        let out = par::faer(big, |par| -> Result<Vec<T>> {
            let mut res = Vec::with_capacity(batch_count * n * m);
            for idx in 0..batch_count {
                let (am, e) = balanced_mat(mat_from_row_major(
                    &va[idx * a_len..(idx + 1) * a_len],
                    m,
                    n,
                ));
                if hermitian {
                    let mut u = Mat::<T>::zeros(m, m);
                    let w: Vec<f64> =
                        decomp::self_adjoint_eigen(am.as_ref(), Some(u.as_mut()), par)?
                            .iter()
                            .map(|x| times_pow2_f64(x.real_part(), e))
                            .collect();
                    let max_w = w.iter().map(|x| x.abs()).fold(0.0, f64::max);
                    let cutoff = rconds[idx] * max_w;
                    let mut v_scaled = u.to_owned();
                    for (j, &wj) in w.iter().enumerate() {
                        let scale = if wj.abs() > cutoff { 1.0 / wj } else { 0.0 };
                        for i in 0..m {
                            v_scaled[(i, j)] *= T::from_real(scale);
                        }
                    }
                    let pm = decomp::mul(v_scaled.as_ref(), u.as_ref().adjoint(), par);
                    push_mat_row_major(&mut res, pm.as_ref());
                } else {
                    let svd = decomp::svd(am.as_ref(), Vectors::Thin, par)?;
                    let s: Vec<f64> = svd
                        .s
                        .iter()
                        .map(|x| times_pow2_f64(x.real_part(), e))
                        .collect();
                    let cutoff = rconds[idx] * s.iter().copied().fold(0.0, f64::max);
                    let mut v = svd.v.to_owned();
                    for (j, &sj) in s.iter().enumerate() {
                        let scale = if sj > cutoff { 1.0 / sj } else { 0.0 };
                        for i in 0..n {
                            v[(i, j)] *= T::from_real(scale);
                        }
                    }
                    let pm = decomp::mul(v.as_ref(), svd.u.as_ref().adjoint(), par);
                    push_mat_row_major(&mut res, pm.as_ref());
                }
            }
            Ok(res)
        })?;
        store_solver_vec(out, out_shape, work_dt)
    }

    if solver_dt == DType::C128 {
        pinv_impl::<c64>(
            a,
            solver_dt,
            batch_count,
            m,
            n,
            &rconds,
            hermitian,
            big,
            &out_shape,
            work_dt,
        )
    } else {
        pinv_impl::<f64>(
            a,
            solver_dt,
            batch_count,
            m,
            n,
            &rconds,
            hermitian,
            big,
            &out_shape,
            work_dt,
        )
    }
}

/// `numpy.linalg.tensorsolve`: solves tensor equation `a x = b` for `x`.
pub fn tensorsolve(a: &Array, b: &Array, axes: Option<&[isize]>) -> Result<Array> {
    let _ = linalg_float_dtype(&[a, b])?;
    if a.ndim() == 0 {
        return Err(Error::ShapeMismatch);
    }
    let a_moved = match axes {
        Some(ax) => {
            let resolved = normalize_axes(ax, a.ndim())?;
            let mut perm: Vec<usize> = (0..a.ndim()).filter(|i| !resolved.contains(i)).collect();
            perm.extend_from_slice(&resolved);
            a.permute(&perm)?
        }
        None => a.clone(),
    };
    let nb = b.ndim();
    let out_shape = a_moved.shape().get(nb..).unwrap_or(&[]);
    let prod: usize = out_shape.iter().product();
    if a_moved.len() != prod * prod {
        return Err(Error::linalg(
            "Input arrays must satisfy the requirement             prod(a.shape[b.ndim:]) == \
             prod(a.shape[:b.ndim])",
        ));
    }
    if b.len() != prod {
        return Err(Error::ShapeMismatch);
    }
    let a2 = reshape_c(&a_moved, &[prod, prod])?;
    let b1 = reshape_c(b, &[prod])?;
    let x1 = solve(&a2, &b1)?;
    reshape_c(&x1, out_shape)
}

/// `numpy.linalg.tensorinv`: computes the tensor inverse across the first `ind` axes (`ind > 0`).
pub fn tensorinv(a: &Array, ind: usize) -> Result<Array> {
    let _ = linalg_float_dtype(&[a])?;
    if ind == 0 {
        return Err(Error::value("Invalid ind argument."));
    }
    let ind = ind.min(a.ndim());
    let old = a.shape();
    let prod: usize = old[..ind].iter().product();
    let rest: usize = old[ind..].iter().product();
    if prod != rest {
        return Err(Error::linalg(
            "Last 2 dimensions of the array must be square",
        ));
    }
    let mut out_shape = Vec::with_capacity(old.len());
    out_shape.extend_from_slice(&old[ind..]);
    out_shape.extend_from_slice(&old[..ind]);
    let a2 = reshape_c(a, &[prod, prod])?;
    let inv2 = inv(&a2)?;
    reshape_c(&inv2, &out_shape)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::complex::conj;

    fn c128(v: &[(f64, f64)], shape: &[usize]) -> Array {
        Array::from_vec(
            v.iter().map(|&(re, im)| Complex::new(re, im)).collect(),
            shape,
        )
        .unwrap()
    }

    fn c64(v: &[(f32, f32)], shape: &[usize]) -> Array {
        Array::from_vec(
            v.iter().map(|&(re, im)| Complex::new(re, im)).collect(),
            shape,
        )
        .unwrap()
    }

    fn approx_c128(a: &[Complex<f64>], b: &[Complex<f64>], tol: f64) -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(x, y)| (x.re - y.re).abs() < tol && (x.im - y.im).abs() < tol)
    }

    #[test]
    fn products_real_and_complex_and_10d() {
        // Real & mixed matmul + 10D batch broadcast
        let a = Array::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let b = Array::from_vec(vec![5.0f32, 6.0], &[2]).unwrap();
        let mv = matmul(&a, &b).unwrap();
        assert_eq!(mv.dtype(), DType::F32);
        assert_eq!(mv.to_vec::<f32>().unwrap(), [17.0, 39.0]);

        let a10 = Array::ones(DType::F64, &[2, 1, 1, 1, 1, 1, 1, 1, 2, 3], Order::F).unwrap();
        let b10 = Array::ones(DType::F64, &[1, 2, 1, 1, 1, 1, 1, 1, 3, 2], Order::C).unwrap();
        let m10 = matmul(&a10, &b10).unwrap();
        assert_eq!(m10.shape(), &[2, 2, 1, 1, 1, 1, 1, 1, 2, 2]);
        assert!(m10.to_vec::<f64>().unwrap().iter().all(|&x| x == 3.0));

        // Complex matmul, dot, vdot (conjugates first arg!), inner, outer, vecdot, cross
        let z1 = c128(&[(1.0, 2.0), (3.0, 4.0)], &[2]);
        let z2 = c128(&[(5.0, 6.0), (7.0, 8.0)], &[2]);
        // dot does NOT conjugate: (1+2i)(5+6i) + (3+4i)(7+8i) = -7+16i + -11+52i = -18+68i
        assert_eq!(
            dot(&z1, &z2).unwrap().to_vec::<Complex<f64>>().unwrap(),
            [Complex::new(-18.0, 68.0)]
        );
        // vdot conjugates z1: (1-2i)(5+6i) + (3-4i)(7+8i) = 17-4i + 53-4i = 70-8i
        assert_eq!(
            vdot(&z1, &z2).unwrap().to_vec::<Complex<f64>>().unwrap(),
            [Complex::new(70.0, -8.0)]
        );
        let vd = vecdot(&z1, &z2, -1).unwrap();
        assert_eq!(
            vd.to_vec::<Complex<f64>>().unwrap(),
            [Complex::new(70.0, -8.0)]
        );

        let zm1 = c128(&[(1.0, 1.0), (2.0, -1.0), (0.0, 1.0), (3.0, 0.0)], &[2, 2]);
        let zm2 = c128(&[(2.0, 0.0), (1.0, 1.0), (1.0, -1.0), (0.0, 2.0)], &[2, 2]);
        let zm = matmul(&zm1, &zm2).unwrap();
        assert_eq!(zm.dtype(), DType::C128);
        assert_eq!(
            zm.to_vec::<Complex<f64>>().unwrap(),
            [
                Complex::new(3.0, -1.0),
                Complex::new(2.0, 6.0),
                Complex::new(3.0, -1.0),
                Complex::new(-1.0, 7.0),
            ]
        );

        let k = kron(
            &Array::from_vec(vec![1i64, 2], &[2]).unwrap(),
            &c128(&[(0.0, 1.0), (2.0, 0.0)], &[2]),
        )
        .unwrap();
        assert_eq!(
            k.to_vec::<Complex<f64>>().unwrap(),
            [
                Complex::new(0.0, 1.0),
                Complex::new(2.0, 0.0),
                Complex::new(0.0, 2.0),
                Complex::new(4.0, 0.0),
            ]
        );

        let ca = c64(&[(1.0, 0.0), (0.0, 1.0), (0.0, 0.0)], &[3]);
        let cb = c64(&[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)], &[3]);
        let cc = cross(&ca, &cb, -1).unwrap();
        assert_eq!(cc.dtype(), DType::C64);
        assert_eq!(
            cc.to_vec::<Complex<f32>>().unwrap(),
            [
                Complex::new(-1.0, 0.0),
                Complex::new(0.0, -1.0),
                Complex::new(1.0, 0.0)
            ]
        );

        let mv_c = matvec(&zm1, &z1).unwrap();
        assert_eq!(mv_c.shape(), &[2]);
        let vm_c = vecmat(&z1, &zm1).unwrap();
        assert_eq!(vm_c.shape(), &[2]);
        let md = multi_dot(&[&zm1, &zm2, &zm1]).unwrap();
        assert_eq!(md.shape(), &[2, 2]);
        assert_eq!(outer(&z1, &z2).unwrap().shape(), &[2, 2]);
        assert_eq!(inner(&zm1, &zm2).unwrap().shape(), &[2, 2]);
    }

    #[test]
    fn einsum_and_einsum_path_real_and_complex() {
        let f = Array::zeros(DType::F64, &[2, 3, 5], Order::F).unwrap();
        let g = Array::zeros(DType::F64, &[4, 3], Order::F).unwrap();
        let ep = einsum_path(
            "...ft,mf->...mt",
            &[f.shape(), g.shape()],
            EinsumOptimize::Greedy,
        )
        .unwrap();
        assert!(!ep.steps.is_empty());
        assert!(ep.report.contains("Complete contraction"));
        assert!(ep.report.contains("Optimized FLOP count"));

        let res_k = einsum(
            "...ft,mf->...mt",
            &[&f, &g],
            EinsumOptimize::Greedy,
            CopyOrder::K,
            None,
            Casting::Safe,
        )
        .unwrap();
        assert_eq!(res_k.shape(), &[2, 4, 5]);
        assert_eq!(res_k.strides(), &[32, 8, 64]);

        // Trace via einsum on complex matrix + casting error check
        let cm = c128(&[(1.0, 2.0), (0.0, 0.0), (0.0, 0.0), (3.0, -1.0)], &[2, 2]);
        let tr = einsum(
            "ii->",
            &[&cm],
            EinsumOptimize::Optimal,
            CopyOrder::C,
            None,
            Casting::Safe,
        )
        .unwrap();
        assert_eq!(
            tr.to_vec::<Complex<f64>>().unwrap(),
            [Complex::new(4.0, 1.0)]
        );
        assert!(matches!(
            einsum(
                "ii->",
                &[&cm],
                EinsumOptimize::None,
                CopyOrder::C,
                Some(DType::F64),
                Casting::Safe
            ),
            Err(Error::CastError { .. })
        ));
    }

    #[test]
    fn norms_rank_power_diagonal_and_trace() {
        let z = c64(&[(3.0, 4.0), (0.0, 0.0), (0.0, 0.0), (0.0, 12.0)], &[2, 2]);
        let vn = vector_norm(&z, None, false, 2.0).unwrap();
        assert_eq!(vn.dtype(), DType::F32);
        assert!((vn.to_vec::<f32>().unwrap()[0] - 13.0).abs() < 1e-5);

        let mn = matrix_norm(&z, MatrixNormOrd::P1, true).unwrap();
        assert_eq!((mn.dtype(), mn.shape()), (DType::F32, &[1, 1][..]));
        assert!((mn.to_vec::<f32>().unwrap()[0] - 12.0).abs() < 1e-5);

        let un = norm(&z, Some(NormOrd::Nuc), Some(&[0, 1]), false).unwrap();
        assert!((un.to_vec::<f32>().unwrap()[0] - 17.0).abs() < 1e-4);

        let d = diagonal(&z, 0, -2, -1).unwrap();
        assert!(!d.is_writeable());
        assert!(d.shares_storage(&z));
        let tr = trace(&z, 0, -2, -1, None).unwrap();
        assert_eq!(
            tr.to_vec::<Complex<f32>>().unwrap(),
            [Complex::new(3.0, 16.0)]
        );

        let m = Array::from_vec(vec![1.0f64, 2.0, 2.0, 4.0], &[2, 2]).unwrap();
        let rk = matrix_rank(&m, None, false).unwrap();
        assert_eq!(rk.dtype(), INTP);
        assert_eq!(rk.to_vec::<i64>().unwrap(), [1]);

        let inv_m = Array::from_vec(vec![2.0f32, 0.0, 0.0, 4.0], &[2, 2]).unwrap();
        assert!((cond(&inv_m, None).unwrap().to_vec::<f32>().unwrap()[0] - 2.0).abs() < 1e-5);
        assert_eq!(
            matrix_power(&inv_m, -2).unwrap().to_vec::<f32>().unwrap(),
            [0.25, 0.0, 0.0, 0.0625]
        );
        assert_eq!(
            matrix_power(&inv_m, 0).unwrap().to_vec::<f32>().unwrap(),
            [1.0, 0.0, 0.0, 1.0]
        );
    }

    #[test]
    fn decompositions_and_solvers_real_complex_and_batched_10d() {
        // 1. Complex Hermitian Cholesky (both upper=false and upper=true)
        let herm = c128(&[(4.0, 0.0), (1.0, -2.0), (1.0, 2.0), (5.0, 0.0)], &[2, 2]);
        let l = cholesky(&herm, false).unwrap();
        let u = cholesky(&herm, true).unwrap();
        let l_lh = matmul(&l, &conj(&l.t(), None).unwrap()).unwrap();
        let uh_u = matmul(&conj(&u.t(), None).unwrap(), &u).unwrap();
        assert!(approx_c128(
            &l_lh.to_vec::<Complex<f64>>().unwrap(),
            &herm.to_vec::<Complex<f64>>().unwrap(),
            1e-12
        ));
        assert!(approx_c128(
            &uh_u.to_vec::<Complex<f64>>().unwrap(),
            &herm.to_vec::<Complex<f64>>().unwrap(),
            1e-12
        ));

        // 2. eigvalsh(upper=true) on complex Hermitian (verifies faer Side::Upper workaround!)
        let w_lo = eigvalsh(&herm, false).unwrap().to_vec::<f64>().unwrap();
        let w_hi = eigvalsh(&herm, true).unwrap().to_vec::<f64>().unwrap();
        assert!((w_lo[0] - w_hi[0]).abs() < 1e-12 && (w_lo[1] - w_hi[1]).abs() < 1e-12);
        let (ew, ev) = eigh(&herm, true).unwrap();
        assert_eq!(ew.dtype(), DType::F64);
        assert_eq!(ev.dtype(), DType::C128);

        // 3. Complex SVD (`U @ diag(S) @ Vh == A`)
        let rect = c128(
            &[
                (1.0, 1.0),
                (2.0, -1.0),
                (0.0, 3.0),
                (-1.0, 2.0),
                (4.0, 0.0),
                (1.0, 1.0),
            ],
            &[3, 2],
        );
        let (su, ss, svh) = svd(&rect, false).unwrap();
        assert_eq!(
            (su.dtype(), ss.dtype(), svh.dtype()),
            (DType::C128, DType::F64, DType::C128)
        );
        let sv = ss.to_vec::<f64>().unwrap();
        let diag_s = c128(
            &[(sv[0], 0.0), (0.0, 0.0), (0.0, 0.0), (sv[1], 0.0)],
            &[2, 2],
        );
        let recon = matmul(&matmul(&su, &diag_s).unwrap(), &svh).unwrap();
        assert!(approx_c128(
            &recon.to_vec::<Complex<f64>>().unwrap(),
            &rect.to_vec::<Complex<f64>>().unwrap(),
            1e-11
        ));

        // 4. eig / eigvals are complex, also for real eigenvalues
        let sym = Array::from_vec(vec![2.0f32, 0.0, 0.0, 5.0], &[2, 2]).unwrap();
        let eig_real = eig(&sym).unwrap();
        assert_eq!(
            (eig_real.eigenvalues.dtype(), eig_real.eigenvectors.dtype()),
            (DType::C64, DType::C64)
        );
        assert_eq!(eigvals(&sym).unwrap().dtype(), DType::C64);

        let rot = Array::from_vec(vec![0.0f32, -1.0, 1.0, 0.0], &[2, 2]).unwrap();
        let eig_rot = eig(&rot).unwrap();
        assert_eq!(
            (eig_rot.eigenvalues.dtype(), eig_rot.eigenvectors.dtype()),
            (DType::C64, DType::C64)
        );
        assert_eq!(eigvals(&rot).unwrap().dtype(), DType::C64);

        // 5. det / slogdet singular, 0x0, and complex
        let sing = Array::zeros(DType::F64, &[2, 2], Order::C).unwrap();
        assert_eq!(det(&sing).unwrap().to_vec::<f64>().unwrap(), [0.0]);
        let (ssign, slog) = slogdet(&sing).unwrap();
        assert_eq!(ssign.to_vec::<f64>().unwrap(), [0.0]);
        assert_eq!(slog.to_vec::<f64>().unwrap(), [f64::NEG_INFINITY]);

        let e0 = Array::zeros(DType::F64, &[0, 0], Order::C).unwrap();
        assert_eq!(det(&e0).unwrap().to_vec::<f64>().unwrap(), [1.0]);
        let (es, el) = slogdet(&e0).unwrap();
        assert_eq!(
            (es.to_vec::<f64>().unwrap(), el.to_vec::<f64>().unwrap()),
            (vec![1.0], vec![0.0])
        );

        let cz = c128(&[(0.0, 1.0), (0.0, 0.0), (0.0, 0.0), (2.0, 0.0)], &[2, 2]);
        let (cs, cl) = slogdet(&cz).unwrap();
        assert_eq!(cs.dtype(), DType::C128);
        assert_eq!(cl.dtype(), DType::F64);
        assert!(approx_c128(
            &cs.to_vec::<Complex<f64>>().unwrap(),
            &[Complex::new(0.0, 1.0)],
            1e-12
        ));
        assert!((cl.to_vec::<f64>().unwrap()[0] - 2.0f64.ln()).abs() < 1e-12);

        // 6. 10D batched solve / inv / qr / pinv / det
        let mut eye10_data = Vec::new();
        for _ in 0..4 {
            eye10_data.extend_from_slice(&[2.0f64, 0.0, 0.0, 4.0]);
        }
        let a10 = Array::from_vec(eye10_data, &[2, 1, 1, 1, 1, 1, 1, 2, 2, 2]).unwrap();
        let b10 =
            Array::from_vec(vec![2.0f64, 8.0, 4.0, 16.0], &[1, 1, 1, 1, 1, 1, 1, 2, 2]).unwrap();
        let x10 = solve(&a10, &b10).unwrap();
        assert_eq!(x10.shape(), &[2, 1, 1, 1, 1, 1, 1, 2, 2, 2]);
        let b1 = Array::from_vec(vec![2.0f64, 8.0], &[2]).unwrap();
        assert_eq!(
            solve(&a10, &b1).unwrap().shape(),
            &[2, 1, 1, 1, 1, 1, 1, 2, 2]
        );
        assert_eq!(inv(&a10).unwrap().shape(), a10.shape());
        assert_eq!(det(&a10).unwrap().shape(), &[2, 1, 1, 1, 1, 1, 1, 2]);
        assert_eq!(qr(&a10, false).unwrap().0.shape(), a10.shape());
        assert_eq!(pinv(&a10, None, false).unwrap().shape(), a10.shape());

        // 7. lstsq, tensorsolve, tensorinv & error paths
        let la = c128(&[(1.0, 0.0), (0.0, 1.0), (1.0, 1.0)], &[3, 1]);
        let lb = c128(&[(2.0, 0.0), (0.0, 2.0), (2.0, 2.0)], &[3]);
        let fit = lstsq(&la, &lb, None).unwrap();
        assert_eq!(fit.rank, 1);
        assert!(approx_c128(
            &fit.x.to_vec::<Complex<f64>>().unwrap(),
            &[Complex::new(2.0, 0.0)],
            1e-12
        ));

        let eye4 = Array::from_vec(
            vec![
                1.0f64, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
            &[2, 2, 2, 2],
        )
        .unwrap();
        let ti = tensorinv(&eye4, 2).unwrap();
        assert_eq!(ti.shape(), &[2, 2, 2, 2]);
        let rhs = Array::from_vec(vec![1.0f64, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        assert_eq!(
            tensorsolve(&eye4, &rhs, None)
                .unwrap()
                .to_vec::<f64>()
                .unwrap(),
            [1.0, 2.0, 3.0, 4.0]
        );

        assert_eq!(inv(&sing).unwrap_err(), Error::Singular);
        assert_eq!(
            cholesky(
                &Array::from_vec(vec![-1.0f64, 0.0, 0.0, 1.0], &[2, 2]).unwrap(),
                false
            )
            .unwrap_err(),
            Error::NotPositiveDefinite
        );
    }
}
