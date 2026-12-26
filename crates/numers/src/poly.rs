//! Polynomials: NumPy's legacy `numpy.poly*` functions (coefficients from the highest power down)
//! and the core of `numpy.polynomial` (power, Chebyshev, Legendre, Laguerre, Hermite and HermiteE
//! series, coefficients from the lowest power up).
//!
//! The legacy functions take 1-d coefficients and give `float64`, or `complex128` when an input is
//! complex. The series functions give NumPy's dtype (`float32` for `float32` input), but compute in
//! double precision and round once. They work for every [`Basis`]:
//!
//! ```
//! use numers::Array;
//! use numers::poly::{Basis, convert, gauss, mul, series_roots};
//!
//! let t1 = Array::from_vec(vec![0.0, 1.0], &[2])?;
//! // T₁² = (T₀ + T₂) / 2 = x²
//! let square = mul(Basis::Chebyshev, &t1, &t1)?;
//! assert_eq!(square.to_vec::<f64>(), Some(vec![0.5, 0.0, 0.5]));
//! let power = convert(Basis::Chebyshev, Basis::Power, &square)?;
//! assert_eq!(power.to_vec::<f64>(), Some(vec![0.0, 0.0, 1.0]));
//! assert_eq!(series_roots(Basis::Chebyshev, &t1)?.to_vec::<f64>(), Some(vec![0.0]));
//! let (x, w) = gauss(Basis::Legendre, 5)?; // ∫ f dx over [-1, 1] ≈ Σ w f(x)
//! assert_eq!((x.len(), w.len()), (5, 5));
//! # Ok::<(), numers::Error>(())
//! ```
//!
//! ```
//! use numers::poly::{polyfit, polyval};
//! use numers::Array;
//!
//! let x = Array::from_vec(vec![0.0, 1.0, 2.0, 3.0], &[4])?;
//! let y = Array::from_vec(vec![1.0, 3.0, 7.0, 13.0], &[4])?; // x² + x + 1
//! let fit = polyfit(&x, &y, 2, None, None, numers::poly::Cov::None)?;
//! let at = polyval(&fit.coef, &Array::from_vec(vec![4.0], &[1])?)?;
//! assert!((at.to_vec::<f64>().unwrap()[0] - 21.0).abs() < 1e-9);
//! # Ok::<(), numers::Error>(())
//! ```
#![forbid(unsafe_code)]

use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

use crate::array::Array;
use crate::complex::{complex_dtype, real_dtype};
use crate::dtype::{DType, Item, common_type, promote_types};
use crate::error::{Error, Result};
use crate::kernels::complex::{Complex, cmp_complex};
use crate::layout::{Order, broadcast_shapes};
use crate::linalg::{eigvalsh, inv, lstsq, real_or_complex_eigvals};
use crate::scalar::Scalar;
use crate::shape::reshape;
use crate::ufunc::{Arg, Ufunc, call};

// Element arithmetic

/// `f64` or `Complex<f64>`: what coefficients are computed in.
trait Num:
    Item
    + PartialEq
    + Add<Output = Self>
    + Sub<Output = Self>
    + AddAssign
    + SubAssign
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    fn real(x: f64) -> Self;
    /// `z`, whose imaginary part is dropped for `f64`.
    fn of(z: Complex<f64>) -> Self;
    fn abs(self) -> f64;
    fn wrap(v: Vec<Self>) -> Work;
}

impl Num for f64 {
    fn real(x: f64) -> Self {
        x
    }
    fn of(z: Complex<f64>) -> Self {
        z.re
    }
    fn abs(self) -> f64 {
        f64::abs(self)
    }
    fn wrap(v: Vec<Self>) -> Work {
        Work::R(v)
    }
}

impl Num for Complex<f64> {
    fn real(x: f64) -> Self {
        Complex::new(x, 0.0)
    }
    fn of(z: Complex<f64>) -> Self {
        z
    }
    fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
    fn wrap(v: Vec<Self>) -> Work {
        Work::C(v)
    }
}

/// Coefficients (or values) in `float64` or `complex128`.
#[derive(Clone, Debug)]
enum Work {
    R(Vec<f64>),
    C(Vec<Complex<f64>>),
}

/// `$e` with `$v` bound to the coefficients, whichever their type.
macro_rules! on {
    ($w:expr, $v:ident => $e:expr) => {
        match $w {
            Work::R($v) => $e,
            Work::C($v) => $e,
        }
    };
}

/// `$e` with both operands in a common type.
macro_rules! on_pair {
    ($a:expr, $b:expr, ($x:ident, $y:ident) => $e:expr) => {
        match promote($a, $b) {
            (Work::R($x), Work::R($y)) => $e,
            (Work::C($x), Work::C($y)) => $e,
            _ => unreachable!("promoted to one type"),
        }
    };
}

/// `x` in the element type of `v`.
fn like<T: Num>(_: &[T], x: f64) -> T {
    T::real(x)
}

fn complex_of(v: Vec<f64>) -> Vec<Complex<f64>> {
    v.into_iter().map(Complex::real).collect()
}

fn promote(a: Work, b: Work) -> (Work, Work) {
    match (a, b) {
        (Work::R(a), Work::C(b)) => (Work::C(complex_of(a)), Work::C(b)),
        (Work::C(a), Work::R(b)) => (Work::C(a), Work::C(complex_of(b))),
        pair => pair,
    }
}

/// The elements of `a` (0-d or 1-d) in C order, as `float64` or `complex128`.
fn load(a: &Array) -> Result<Work> {
    if a.ndim() > 1 {
        return Err(Error::ShapeMismatch);
    }
    flat(a)
}

fn flat(a: &Array) -> Result<Work> {
    match a.dtype() {
        crate::dtype::not_numeric!() => {
            Err(Error::NotImplemented("polynomials of opaque elements"))
        }
        d if d.is_complex() => Ok(Work::C(a.astype(DType::C128)?.values()?)),
        _ => Ok(Work::R(a.astype(DType::F64)?.values()?)),
    }
}

fn store(w: Work) -> Result<Array> {
    on!(w, v => { let n = v.len(); Array::from_vec(v, &[n]) })
}

/// `v` without its leading zeros (if `front`) or trailing zeros, keeping at least one element.
fn trim<T: Num>(mut v: Vec<T>, front: bool) -> Vec<T> {
    let zero = T::real(0.0);
    if front {
        let first = v
            .iter()
            .position(|&c| c != zero)
            .unwrap_or(v.len().saturating_sub(1));
        v.drain(..first);
    } else {
        let keep = v
            .iter()
            .rposition(|&c| c != zero)
            .map_or(v.len().min(1), |i| i + 1);
        v.truncate(keep);
    }
    v
}

/// The sum of `a` and `b` aligned at the end (`high`) or at the start.
fn add_aligned<T: Num>(a: &[T], b: &[T], high: bool, sign: f64) -> Vec<T> {
    let n = a.len().max(b.len());
    let at = |v: &[T], i: usize| {
        let pad = n - v.len();
        let j = if high { i.checked_sub(pad) } else { Some(i) };
        j.and_then(|j| v.get(j).copied()).unwrap_or(T::real(0.0))
    };
    (0..n)
        .map(|i| at(a, i) + T::real(sign) * at(b, i))
        .collect()
}

fn convolve<T: Num>(a: &[T], b: &[T]) -> Vec<T> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![T::real(0.0); a.len() + b.len() - 1];
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            out[i + j] += x * y;
        }
    }
    out
}

/// Horner's scheme, coefficients from the highest power down.
fn horner<T: Num>(c: &[T], x: T) -> T {
    c.iter().fold(T::real(0.0), |y, &c| y * x + c)
}

/// Evaluates `f` on every element of `x`, in its shape, in the type of the coefficients `c`.
fn eval_on(
    c: Work,
    x: &Array,
    f: fn(&[f64], f64) -> f64,
    g: fn(&[Complex<f64>], Complex<f64>) -> Complex<f64>,
) -> Result<Array> {
    let complex = matches!(c, Work::C(_)) || x.dtype().is_complex();
    if complex {
        let c = match c {
            Work::R(v) => complex_of(v),
            Work::C(v) => v,
        };
        x.astype(DType::C128)?
            .map_unary::<Complex<f64>, Complex<f64>>(move |x| g(&c, x))
    } else {
        let Work::R(c) = c else { unreachable!("real") };
        crate::create::cast_checked_array(x, DType::F64)?.map_unary::<f64, f64>(move |x| f(&c, x))
    }
}

// Legacy numpy.poly* (highest power first)

/// `numpy.poly`: the monic polynomial with the given roots, or the characteristic polynomial of a
/// square matrix. Complex roots in conjugate pairs give real coefficients.
pub fn poly(seq: &Array) -> Result<Array> {
    let roots = match seq.shape() {
        [n, m] if n == m && *n != 0 => flat(&real_or_complex_eigvals(seq)?)?,
        [] | [_] => flat(seq)?,
        _ => return Err(Error::ShapeMismatch),
    };
    let coef = on!(&roots, r => {
        let mut a = vec![like(r, 1.0)];
        for &z in r {
            a = convolve(&a, &[like(r, 1.0), -z]);
        }
        Num::wrap(a)
    });
    store(match (coef, roots) {
        (Work::C(a), Work::C(r)) if conjugate_pairs(&r) => {
            Work::R(a.iter().map(|z| z.re).collect())
        }
        (coef, _) => coef,
    })
}

/// Whether the multiset of `r` equals that of its conjugates.
fn conjugate_pairs(r: &[Complex<f64>]) -> bool {
    let key = |z: &Complex<f64>| (z.re, z.im);
    let mut a: Vec<_> = r.iter().map(key).collect();
    let mut b: Vec<_> = r.iter().map(|z| (z.re, -z.im)).collect();
    a.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    b.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    a == b
}

/// `numpy.roots`: the eigenvalues of the companion matrix. Real when every root is, complex
/// otherwise; zeros at the end of `p` are roots at 0.
pub fn roots(p: &Array) -> Result<Array> {
    if p.ndim() != 1 {
        return Err(Error::ShapeMismatch);
    }
    let single = matches!(p.dtype(), DType::F32 | DType::C64);
    let found = on!(load(p)?, p => {
        let zero = Num::real(0.0);
        let Some(first) = p.iter().position(|&c| c != zero) else {
            return Array::zeros(DType::F64, &[0], Order::C);
        };
        let last = p.iter().rposition(|&c| c != zero).expect("a non-zero");
        let trailing = p.len() - 1 - last;
        let p = &p[first..=last];
        let n = p.len() - 1;
        let found = if n == 0 {
            Work::R(Vec::new())
        } else {
            let mut a = vec![zero; n * n];
            for j in 0..n {
                a[j] = -p[j + 1] / p[0];
            }
            for i in 1..n {
                a[i * n + i - 1] = Num::real(1.0);
            }
            flat(&real_or_complex_eigvals(&Array::from_vec(a, &[n, n])?)?)?
        };
        store(match found {
            Work::R(mut r) => { r.extend(std::iter::repeat_n(0.0, trailing)); Work::R(r) }
            Work::C(mut r) => { r.extend(std::iter::repeat_n(Complex::real(0.0), trailing)); Work::C(r) }
        })
    })?;
    match found.dtype() {
        DType::C128 if single => found.astype(DType::C64),
        DType::F64 if single => found.astype(DType::F32),
        _ => Ok(found),
    }
}

/// `numpy.polyval`: `p` at every element of `x`, in the shape of `x`.
pub fn polyval(p: &Array, x: &Array) -> Result<Array> {
    if crate::float128_fn::any(&[p, x]) {
        return crate::float128_fn::polyval(p, x);
    }
    eval_on(load(p)?, x, horner, horner)
}

/// `numpy.polyadd`.
pub fn polyadd(a: &Array, b: &Array) -> Result<Array> {
    if let Some(out) = add_f64(a, b, 1.0)? {
        return Ok(out);
    }
    store(on_pair!(load(a)?, load(b)?, (a, b) => Num::wrap(add_aligned(&a, &b, true, 1.0))))
}

/// `numpy.polysub`.
pub fn polysub(a: &Array, b: &Array) -> Result<Array> {
    if let Some(out) = add_f64(a, b, -1.0)? {
        return Ok(out);
    }
    store(on_pair!(load(a)?, load(b)?, (a, b) => Num::wrap(add_aligned(&a, &b, true, -1.0))))
}

/// [`add_aligned`] at the end for contiguous float64 vectors, read in place into one new vector:
/// the general way copies each operand twice. None for anything else.
fn add_f64(a: &Array, b: &Array, sign: f64) -> Result<Option<Array>> {
    if a.ndim() != 1 || b.ndim() != 1 || a.dtype() != DType::F64 || b.dtype() != DType::F64 {
        return Ok(None);
    }
    let (Some(x), Some(y)) = (a.as_slice::<f64>(), b.as_slice::<f64>()) else {
        return Ok(None);
    };
    let n = x.len().max(y.len());
    crate::memory::fits::<f64>(n)?;
    let (px, py) = (n - x.len(), n - y.len());
    // Every element `x + sign * y` with a missing one 0, as [`add_aligned`] computes it.
    let mut out = Vec::with_capacity(n);
    if px > 0 {
        out.extend(y[..px].iter().map(|&v| 0.0 + sign * v));
    } else {
        out.extend(x[..py].iter().map(|&u| u + sign * 0.0));
    }
    let start = px.max(py);
    out.extend(
        x[start - px..]
            .iter()
            .zip(&y[start - py..])
            .map(|(&u, &v)| u + sign * v),
    );
    Ok(Some(Array::from_vec(out, &[n])?))
}

/// `numpy.polymul`.
pub fn polymul(a: &Array, b: &Array) -> Result<Array> {
    store(on_pair!(load(a)?, load(b)?, (a, b) => Num::wrap(convolve(&a, &b))))
}

/// `numpy.polydiv`: quotient and remainder. Leading remainder terms within `1e-8` of zero are
/// dropped, as NumPy's `allclose` test drops them.
pub fn polydiv(u: &Array, v: &Array) -> Result<(Array, Array)> {
    let (q, r) = on_pair!(load(u)?, load(v)?, (u, v) => {
        if u.is_empty() || v.is_empty() {
            return Err(Error::Empty);
        }
        let (m, n) = (u.len() - 1, v.len() - 1);
        let scale = like(&v, 1.0) / v[0];
        let mut q = vec![like(&v, 0.0); (m + 1).saturating_sub(n).max(1)];
        let mut r = u.clone();
        for k in 0..(m + 1).saturating_sub(n) {
            let d = scale * r[k];
            q[k] = d;
            for (j, &vj) in v.iter().enumerate() {
                r[k + j] -= d * vj;
            }
        }
        while r.len() > 1 && Num::abs(r[0]) <= 1e-8 {
            r.remove(0);
        }
        (Num::wrap(q), Num::wrap(r))
    });
    Ok((store(q)?, store(r)?))
}

/// `numpy.polyder`: the `m`-th derivative.
pub fn polyder(p: &Array, m: usize) -> Result<Array> {
    store(on!(load(p)?, p => {
        let mut p = p;
        // Past the degree nothing is left, however large `m` is.
        for _ in 0..m.min(p.len()) {
            let n = p.len().saturating_sub(1);
            p = (0..n).map(|i| p[i] * like(&p, (n - i) as f64)).collect();
        }
        Num::wrap(p)
    }))
}

/// `numpy.polyint`: the `m`-th antiderivative, with integration constants `k` (one for each step,
/// one for all of them, or none for zeros).
pub fn polyint(p: &Array, m: usize, k: &[f64]) -> Result<Array> {
    // Each step adds a coefficient, and takes a constant.
    crate::memory::check(m.saturating_add(p.len()), 16)?;
    let k = match k.len() {
        0 => vec![0.0; m],
        1 => vec![k[0]; m],
        n if n >= m => k.to_vec(),
        _ => return Err(Error::InvalidValue),
    };
    store(on!(load(p)?, p => {
        let mut p = p;
        for &k in &k[..m] {
            let n = p.len();
            p = (0..n)
                .map(|i| p[i] / like(&p, (n - i) as f64))
                .chain([like(&p, k)])
                .collect();
        }
        Num::wrap(p)
    }))
}

/// How [`polyfit`] estimates the covariance of the coefficients.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cov {
    None,
    /// Scaled by the residuals over the degrees of freedom (`cov=True`).
    Scaled,
    /// Not scaled (`cov='unscaled'`).
    Unscaled,
}

/// The result of a least-squares fit: what NumPy's `full=True` and `cov` return.
#[derive(Clone, Debug)]
pub struct PolyFit {
    /// `(deg + 1,)`, or `(deg + 1, k)` for `k` columns of `y`.
    pub coef: Array,
    /// The sum of squared residuals for each column of `y`; empty if the fit is exact or rank-deficient.
    pub residuals: Array,
    pub rank: usize,
    /// The singular values of the scaled Vandermonde matrix.
    pub singular_values: Array,
    pub rcond: f64,
    /// `(deg + 1, deg + 1)`, or `(deg + 1, deg + 1, k)`, if asked for.
    pub cov: Option<Array>,
}

/// Least squares of a Vandermonde-like matrix `van` (`m × order`, row-major) against `y`, with
/// NumPy's column scaling; `eps` is that of the dtype of `x`. Returns the fit, and the scaled
/// matrix and its scales for the covariance.
fn fit_matrix(
    mut van: Work,
    order: usize,
    y: &Array,
    w: Option<&Array>,
    rcond: Option<f64>,
    eps: f64,
    unit_zero_scale: bool,
) -> Result<(PolyFit, Work, Vec<f64>)> {
    let m = on!(&van, v => v.len()) / order;
    if y.ndim() == 0 || y.ndim() > 2 || y.shape()[0] != m || m == 0 {
        return Err(Error::ShapeMismatch);
    }
    let cols = y.shape().get(1).copied().unwrap_or(1);
    let mut rhs = flat(y)?;
    if let Some(w) = w {
        let Work::R(w) = flat(w)? else {
            return Err(Error::NotImplemented("complex weights of a fit"));
        };
        if w.len() != m {
            return Err(Error::ShapeMismatch);
        }
        on!(&mut van, v => weigh(v, &w));
        if cols > 0 {
            on!(&mut rhs, v => weigh(v, &w));
        }
    }
    let rcond = rcond.unwrap_or(m as f64 * eps);
    let scale = on!(&mut van, v => scale_columns(v, order, unit_zero_scale));
    let lhs = on!(van.clone(), v => Array::from_vec(v, &[m, order]))?;
    let rhs = on!(rhs, v => Array::from_vec(v, y.shape()))?;
    let fit = lstsq(&lhs, &rhs, Some(rcond))?;
    let coef = on!(flat(&fit.x)?, c => {
        let mut c = c;
        for (row, &s) in c.chunks_mut(cols.max(1)).zip(&scale) {
            for c in row {
                *c = *c / like(&[*c], s);
            }
        }
        Array::from_vec(c, fit.x.shape())
    })?;
    Ok((
        PolyFit {
            coef,
            residuals: fit.residuals.astype(DType::F64)?,
            rank: fit.rank,
            singular_values: fit.s.astype(DType::F64)?,
            rcond,
            cov: None,
        },
        van,
        scale,
    ))
}

/// Multiplies each of the `w.len()` rows of `v` by its weight.
fn weigh<T: Num>(v: &mut [T], w: &[f64]) {
    let row = v.len() / w.len();
    for (row, &w) in v.chunks_mut(row).zip(w) {
        row.iter_mut().for_each(|v| *v = *v * T::real(w));
    }
}

/// Divides the columns of `v` by their norms, which are returned.
fn scale_columns<T: Num>(v: &mut [T], order: usize, unit_zero_scale: bool) -> Vec<f64> {
    let mut scale = vec![0.0; order];
    for row in v.chunks(order) {
        for (s, v) in scale.iter_mut().zip(row) {
            *s += v.abs().powi(2);
        }
    }
    for s in &mut scale {
        *s = s.sqrt();
        if unit_zero_scale && *s == 0.0 {
            *s = 1.0;
        }
    }
    for row in v.chunks_mut(order) {
        row.iter_mut()
            .zip(&scale)
            .for_each(|(v, &s)| *v = *v / T::real(s));
    }
    scale
}

/// The gap between 1 and the next value of a floating-point or complex dtype.
fn eps(d: DType) -> f64 {
    let info = d.finfo().ok();
    info.and_then(|i| i.eps.to_f64()).unwrap_or(f64::EPSILON)
}

/// `numpy.polyfit`: the least-squares polynomial of degree `deg` through `(x, y)`, optionally
/// weighted by `w`, with everything NumPy's `full=True` gives and the covariance if asked.
pub fn polyfit(
    x: &Array,
    y: &Array,
    deg: usize,
    rcond: Option<f64>,
    w: Option<&Array>,
    cov: Cov,
) -> Result<PolyFit> {
    if x.ndim() != 1 || x.is_empty() {
        return Err(Error::ShapeMismatch);
    }
    let order = deg + 1;
    let m = x.len();
    crate::memory::check(m, order.saturating_mul(16))?;
    let van = match flat(x)? {
        Work::R(x) => Work::R(
            x.iter()
                .flat_map(|&x| (0..order).rev().map(move |p| x.powi(p as i32)))
                .collect(),
        ),
        Work::C(x) => {
            let mut v = vander_rows(Basis::Power, &x, deg);
            v.chunks_mut(order).for_each(<[_]>::reverse);
            Work::C(v)
        }
    };
    let (mut fit, lhs, scale) =
        fit_matrix(van, order, y, w, rcond, eps(inexact(x.dtype())), false)?;
    if cov == Cov::None {
        return Ok(fit);
    }
    let fac: Vec<f64> = match cov {
        Cov::Unscaled => vec![1.0; y.shape().get(1).copied().unwrap_or(1)],
        _ => {
            let res = fit.residuals.to_vec::<f64>().expect("F64");
            if m <= order || res.is_empty() {
                return Err(Error::InvalidValue);
            }
            res.iter().map(|r| r / (m - order) as f64).collect()
        }
    };
    let mut shape = vec![order, order];
    shape.extend((y.ndim() == 2).then_some(fac.len()));
    fit.cov = Some(on!(lhs, lhs => {
        let mut gram = vec![like(&lhs, 0.0); order * order];
        for row in lhs.chunks(order) {
            for (i, g) in gram.iter_mut().enumerate() {
                *g += row[i / order] * row[i % order];
            }
        }
        let base = flat(&inv(&Array::from_vec(gram, &[order, order])?)?)?;
        on!(base, base => {
            let v = base
                .iter()
                .enumerate()
                .flat_map(|(k, &b)| {
                    let b = b / like(&base, scale[k / order] * scale[k % order]);
                    fac.iter().map(move |&f| b * like(&[b], f))
                })
                .collect();
            Array::from_vec(v, &shape)
        })
    })?);
    Ok(fit)
}

// numpy.polynomial (lowest power first)

/// The basis of a `numpy.polynomial` series.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Basis {
    Power,
    Chebyshev,
    Legendre,
    Laguerre,
    /// Physicists' Hermite polynomials.
    Hermite,
    /// Probabilists' Hermite polynomials.
    HermiteE,
}

/// The series with coefficients `c` (lowest first) at `x`, by Clenshaw's recurrence.
fn series<T: Num>(basis: Basis, c: &[T], x: T) -> T {
    let r = T::real;
    let n = c.len();
    if n == 0 {
        return r(0.0);
    }
    if basis == Basis::Power {
        return c.iter().rev().fold(r(0.0), |y, &c| y * x + c);
    }
    let (mut c0, mut c1) = if n == 1 {
        (c[0], r(0.0))
    } else {
        (c[n - 2], c[n - 1])
    };
    let mut nd = n as f64;
    for i in 3..=n {
        let ci = c[n - i];
        let tmp = c0;
        nd -= 1.0;
        (c0, c1) = match basis {
            Basis::Chebyshev => (ci - c1, tmp + c1 * x * r(2.0)),
            Basis::Legendre => (
                ci - c1 * r((nd - 1.0) / nd),
                tmp + c1 * x * r((2.0 * nd - 1.0) / nd),
            ),
            Basis::Laguerre => (
                ci - c1 * r((nd - 1.0) / nd),
                tmp + c1 * (r(2.0 * nd - 1.0) - x) / r(nd),
            ),
            Basis::Hermite => (ci - c1 * r(2.0 * (nd - 1.0)), tmp + c1 * x * r(2.0)),
            Basis::HermiteE => (ci - c1 * r(nd - 1.0), tmp + c1 * x),
            Basis::Power => unreachable!("Horner above"),
        };
    }
    let p1 = match basis {
        Basis::Laguerre => r(1.0) - x,
        Basis::Hermite => x * r(2.0),
        _ => x,
    };
    c0 + c1 * p1
}

/// The floating-point or complex dtype of series computed from elements of `d`.
fn inexact(d: DType) -> DType {
    if d.is_float() || d.is_complex() {
        d
    } else {
        DType::F64
    }
}

/// `w` as an array of `shape` in `dtype`, or in its complex counterpart if `w` is complex.
fn store_as(w: Work, shape: &[usize], dtype: DType) -> Result<Array> {
    let dtype = match w {
        Work::C(_) if !dtype.is_complex() => complex_dtype(dtype).ok_or(Error::InvalidValue)?,
        Work::R(_) => real_dtype(dtype).unwrap_or(dtype),
        _ => dtype,
    };
    let a = on!(w, v => Array::from_vec(v, shape))?;
    if a.dtype() == dtype {
        Ok(a)
    } else {
        a.astype(dtype)
    }
}

fn store_1d(w: Work, dtype: DType) -> Result<Array> {
    let n = on!(&w, v => v.len());
    store_as(w, &[n], dtype)
}

/// The coefficients of 0-d or 1-d, not empty `arrays`, without trailing zeros if `trimmed`, and the
/// common dtype of results.
fn load_series(arrays: &[&Array], trimmed: bool) -> Result<(Vec<Work>, DType)> {
    let dtypes: Vec<DType> = arrays.iter().map(|a| a.dtype()).collect();
    let dtype = common_type(&dtypes)?;
    let series = arrays
        .iter()
        .map(|a| {
            if a.is_empty() {
                return Err(Error::Empty);
            }
            Ok(match load(a)? {
                w if !trimmed => w,
                w => on!(w, v => Num::wrap(trim(v, false))),
            })
        })
        .collect::<Result<_>>()?;
    Ok((series, dtype))
}

/// The same for the two operands of a binary function.
fn load_pair(a: &Array, b: &Array) -> Result<(Work, Work, DType)> {
    let (mut s, dtype) = load_series(&[a, b], true)?;
    let b = s.pop().expect("two series");
    Ok((s.pop().expect("two series"), b, dtype))
}

fn load_one(c: &Array) -> Result<(Work, DType)> {
    let (mut s, dtype) = load_series(&[c], true)?;
    Ok((s.pop().expect("one series"), dtype))
}

/// `numpy.polynomial.polyutils.as_series`: each of the 0-d or 1-d `arrays` as a 1-d array of
/// their common inexact dtype, without trailing zeros if `trimmed`.
pub fn as_series(arrays: &[&Array], trimmed: bool) -> Result<Vec<Array>> {
    let (series, dtype) = load_series(arrays, trimmed)?;
    let complex = dtype.is_complex();
    series
        .into_iter()
        .map(|w| match w {
            Work::R(v) if complex => store_1d(Work::C(complex_of(v)), dtype),
            w => store_1d(w, dtype),
        })
        .collect()
}

/// `numpy.polynomial.polyutils.trimcoef`: `c` without trailing coefficients of at most `tol` in
/// absolute value; a single zero if none is left.
pub fn trimcoef(c: &Array, tol: f64) -> Result<Array> {
    if tol < 0.0 {
        return Err(Error::Value("tol must be non-negative".into()));
    }
    let (c, dtype) = load_one(c)?;
    let c = on!(c, c => {
        let mut c = c;
        match c.iter().rposition(|v| Num::abs(*v) > tol) {
            Some(last) => c.truncate(last + 1),
            None => c = vec![like(&c, 0.0)],
        }
        Num::wrap(c)
    });
    store_1d(c, dtype)
}

/// The recurrence `d·Pₙ = (b + s·x)·Pₙ₋₁ − a·Pₙ₋₂` of a basis for `n ≥ 1`, as `[b, s, a, d]`.
fn recurrence(basis: Basis, n: usize) -> [f64; 4] {
    let n = n as f64;
    match basis {
        Basis::Power => [0.0, 1.0, 0.0, 1.0],
        Basis::Chebyshev if n == 1.0 => [0.0, 1.0, 0.0, 1.0],
        Basis::Chebyshev => [0.0, 2.0, 1.0, 1.0],
        Basis::Legendre => [0.0, 2.0 * n - 1.0, n - 1.0, n],
        Basis::Laguerre => [2.0 * n - 1.0, -1.0, n - 1.0, n],
        Basis::Hermite => [0.0, 2.0, 2.0 * (n - 1.0), 1.0],
        Basis::HermiteE => [0.0, 1.0, n - 1.0, 1.0],
    }
}

/// `x` times the series `c`.
fn times_x<T: Num>(basis: Basis, c: &[T]) -> Vec<T> {
    let mut out = vec![T::real(0.0); c.len() + 1];
    for (j, &v) in c.iter().enumerate() {
        let [b, s, a, d] = recurrence(basis, j + 1);
        out[j + 1] += v * T::real(d) / T::real(s);
        if b != 0.0 {
            out[j] -= v * T::real(b) / T::real(s);
        }
        if a != 0.0 {
            out[j - 1] += v * T::real(a) / T::real(s);
        }
    }
    out
}

/// `Σ cᵢ Pᵢ(X)·start` by Clenshaw's recurrence, where `x` applies the operator `X` to a series.
fn clenshaw<T: Num>(basis: Basis, c: &[T], start: &[T], x: impl Fn(&[T]) -> Vec<T>) -> Vec<T> {
    let term = |i: usize| -> Vec<T> { start.iter().map(|&v| c[i] * v).collect() };
    // (c0 + ((b + s·X)·c1) / d) for the degree n.
    let step = |c0: &[T], c1: &[T], n: usize| -> Vec<T> {
        let [b, s, _, d] = recurrence(basis, n);
        let mut up = x(c1);
        up.iter_mut().for_each(|v| *v = *v * T::real(s));
        if b != 0.0 {
            up.iter_mut()
                .zip(c1)
                .for_each(|(v, &c)| *v += c * T::real(b));
        }
        up.iter_mut().for_each(|v| *v = *v / T::real(d));
        add_aligned(c0, &up, false, 1.0)
    };
    let n = c.len();
    if n == 1 {
        return term(0);
    }
    let (mut c0, mut c1) = (term(n - 2), term(n - 1));
    for k in (2..n).rev() {
        let [_, _, a, d] = recurrence(basis, k);
        let down: Vec<T> = c1.iter().map(|&v| v * T::real(a) / T::real(d)).collect();
        let next = add_aligned(&term(k - 2), &down, false, -1.0);
        c1 = step(&c0, &c1, k);
        c0 = next;
    }
    step(&c0, &c1, 1)
}

/// The product of two series that are not empty.
fn product<T: Num>(basis: Basis, a: &[T], b: &[T]) -> Vec<T> {
    match basis {
        Basis::Power => convolve(a, b),
        Basis::Chebyshev => {
            // 2·Tᵢ·Tⱼ = Tᵢ₊ⱼ + T|ᵢ₋ⱼ|
            let mut out = vec![T::real(0.0); a.len() + b.len() - 1];
            for (i, &x) in a.iter().enumerate() {
                for (j, &y) in b.iter().enumerate() {
                    let half = x * y * T::real(0.5);
                    out[i + j] += half;
                    out[i.abs_diff(j)] += half;
                }
            }
            out
        }
        _ => {
            let (c, xs) = if a.len() > b.len() { (b, a) } else { (a, b) };
            clenshaw(basis, c, xs, |v| times_x(basis, v))
        }
    }
}

/// `polyval`, `chebval`, `legval`, `lagval`, `hermval`, `hermeval`: the series at every element of `x`.
/// The axes of `c` after the first hold several series; the result has them before those of `x`.
pub fn val(basis: Basis, c: &Array, x: &Array) -> Result<Array> {
    if c.ndim() > 1 {
        let mut shape = c.shape().to_vec();
        shape.resize(c.ndim() + x.ndim(), 1);
        return val_pointwise(basis, &reshape(c, &shape, Order::C, None)?, x);
    }
    macro_rules! at {
        ($($b:ident),*) => {
            match basis {
                $(Basis::$b => eval_on(load(c)?, x, |c, x| series(Basis::$b, c, x), |c, x| series(Basis::$b, c, x)),)*
            }
        };
    }
    let y = at!(Power, Chebyshev, Legendre, Laguerre, Hermite, HermiteE)?;
    let dtype = promote_types(inexact(c.dtype()), x.dtype())?;
    if y.dtype() == dtype {
        Ok(y)
    } else {
        y.astype(dtype)
    }
}

/// [`val`] with `tensor=False`: the axes of `c` after the first are broadcast against `x`, so that
/// every point has a series of its own.
pub fn val_pointwise(basis: Basis, c: &Array, x: &Array) -> Result<Array> {
    let (c_at, x_at, n, shape) = broadcast_points(c, x)?;
    let y =
        on_pair!(c_at, x_at, (c, x) => Num::wrap(at_points(&c, &x, n, |c, x| series(basis, c, x))));
    store_as(y, &shape, promote_types(inexact(c.dtype()), x.dtype())?)
}

/// `numpy.polynomial.polynomial.polyvalfromroots`: the product of `x - rᵢ` over the first axis of `r`.
/// With `tensor` the other axes of `r` come before those of `x`, else they are broadcast against it.
pub fn polyvalfromroots(x: &Array, r: &Array, tensor: bool) -> Result<Array> {
    let mut shape = r.shape().to_vec();
    if tensor {
        shape.resize(r.ndim().max(1) + x.ndim(), 1);
    }
    let wide = reshape(r, &shape, Order::C, None)?;
    let (r_at, x_at, n, shape) = broadcast_points(&wide, x)?;
    let y = on_pair!(r_at, x_at, (r, x) => Num::wrap(at_points(&r, &x, n, |r, x| {
        r.iter().fold(like(r, 1.0), |y, &r| y * (x - r))
    })));
    store_as(y, &shape, promote_types(inexact(r.dtype()), x.dtype())?)
}

/// `c` (a row per coefficient) and `x` repeated to the shape of their points, with the number of
/// rows and that shape.
fn broadcast_points(c: &Array, x: &Array) -> Result<(Work, Work, usize, Vec<usize>)> {
    let (n, rest) = c.shape().split_first().unwrap_or((&1, &[]));
    let shape = broadcast_shapes(rest, x.shape())?.to_vec();
    let mut rows = vec![*n];
    rows.resize(1 + shape.len() - rest.len(), 1);
    rows.extend(rest);
    let c = reshape(c, &rows, Order::C, None)?;
    rows.truncate(1);
    rows.extend(&shape);
    Ok((
        flat(&c.broadcast_to(&rows)?)?,
        flat(&x.broadcast_to(&shape)?)?,
        *n,
        shape,
    ))
}

/// `f` of the column of `n` coefficients and the point, for every point.
fn at_points<T: Num>(c: &[T], x: &[T], n: usize, f: impl Fn(&[T], T) -> T) -> Vec<T> {
    let (mut column, width) = (vec![T::real(0.0); n], x.len());
    x.iter()
        .enumerate()
        .map(|(j, &x)| {
            for (i, v) in column.iter_mut().enumerate() {
                *v = c[i * width + j];
            }
            f(&column, x)
        })
        .collect()
}

/// `polyval2d`, `chebval3d`, `legvalnd`, …: the product series with coefficients `c`, an axis for each
/// of `points`, at the points `(x, y, …)`, all of one shape.
pub fn val_nd(basis: Basis, points: &[&Array], c: &Array) -> Result<Array> {
    let (first, rest) = points.split_first().ok_or(Error::Empty)?;
    if rest.iter().any(|x| x.shape() != first.shape()) {
        return Err(Error::ShapeMismatch);
    }
    let start = val(basis, c, first)?;
    rest.iter()
        .try_fold(start, |c, x| val_pointwise(basis, &c, x))
}

/// `polygrid2d`, `chebgrid3d`, …: the same on the grid that `points` span.
pub fn grid_nd(basis: Basis, points: &[&Array], c: &Array) -> Result<Array> {
    points.iter().try_fold(c.clone(), |c, x| val(basis, &c, x))
}

/// `polyadd`, `chebadd`, …: the same for every basis, trailing zeros trimmed.
pub fn add(c1: &Array, c2: &Array) -> Result<Array> {
    let (a, b, dtype) = load_pair(c1, c2)?;
    let sum = on_pair!(a, b, (a, b) => Num::wrap(trim(add_aligned(&a, &b, false, 1.0), false)));
    store_1d(sum, dtype)
}

/// `polysub`, `chebsub`, ….
pub fn sub(c1: &Array, c2: &Array) -> Result<Array> {
    let (a, b, dtype) = load_pair(c1, c2)?;
    let diff = on_pair!(a, b, (a, b) => Num::wrap(trim(add_aligned(&a, &b, false, -1.0), false)));
    store_1d(diff, dtype)
}

/// `polymul`, `chebmul`, …: the product, as a series of the same basis.
pub fn mul(basis: Basis, c1: &Array, c2: &Array) -> Result<Array> {
    let (a, b, dtype) = load_pair(c1, c2)?;
    let out = on_pair!(a, b, (a, b) => Num::wrap(trim(product(basis, &a, &b), false)));
    store_1d(out, dtype)
}

/// `polymulx`, `chebmulx`, …: the product with `x`.
pub fn mulx(basis: Basis, c: &Array) -> Result<Array> {
    let (c, dtype) = load_one(c)?;
    let out = on!(c, c => Num::wrap(trim(times_x(basis, &c), false)));
    store_1d(out, dtype)
}

/// `polydiv`, `chebdiv`, …: quotient and remainder. A divisor of zeros is [`Error::InvalidValue`].
pub fn div(basis: Basis, c1: &Array, c2: &Array) -> Result<(Array, Array)> {
    let (u, v, dtype) = load_pair(c1, c2)?;
    let (quo, rem) = on_pair!(u, v, (u, v) => {
        let zero = like(&v, 0.0);
        if v[v.len() - 1] == zero {
            return Err(Error::InvalidValue);
        }
        let mut rem = u;
        let mut quo = vec![zero; (rem.len() + 1).saturating_sub(v.len()).max(1)];
        if rem.len() >= v.len() {
            for i in (0..quo.len()).rev() {
                let mut unit = vec![zero; i];
                let p = if basis == Basis::Power {
                    unit.extend(&v);
                    unit
                } else {
                    unit.push(like(&v, 1.0));
                    product(basis, &unit, &v)
                };
                let q = rem[rem.len() - 1] / p[p.len() - 1];
                rem.pop();
                rem.iter_mut().zip(&p).for_each(|(r, &p)| *r -= q * p);
                quo[i] = q;
            }
            if rem.is_empty() {
                rem.push(zero);
            }
        }
        (Num::wrap(quo), Num::wrap(trim(rem, false)))
    });
    Ok((store_1d(quo, dtype)?, store_1d(rem, dtype)?))
}

/// `polypow`, `chebpow`, …: the `n`-th power.
pub fn pow(basis: Basis, c: &Array, n: usize) -> Result<Array> {
    let (c, dtype) = load_one(c)?;
    let out = on!(c, c => {
        let mut out = if n == 0 { vec![like(&c, 1.0)] } else { c.clone() };
        for _ in 1..n {
            out = product(basis, &out, &c);
        }
        Num::wrap(out)
    });
    store_1d(out, dtype)
}

/// `cheb2poly`, `poly2leg`, …: the polynomial of the series `c` of basis `from` as one of basis `to`.
pub fn convert(from: Basis, to: Basis, c: &Array) -> Result<Array> {
    let (c, dtype) = load_one(c)?;
    let out = on!(c, c => {
        let one = [like(&c, 1.0)];
        Num::wrap(trim(clenshaw(from, &c, &one, |v| times_x(to, v)), false))
    });
    store_1d(out, dtype)
}

/// The series `c` of basis `basis` at the polynomial `inner`, a series of basis `inner_basis`, which the
/// result is too.
pub fn compose(basis: Basis, c: &Array, inner_basis: Basis, inner: &Array) -> Result<Array> {
    let (c, inner, dtype) = load_pair(c, inner)?;
    let out = on_pair!(c, inner, (c, inner) => {
        let one = [like(&c, 1.0)];
        Num::wrap(trim(clenshaw(basis, &c, &one, |v| product(inner_basis, v, &inner)), false))
    });
    store_1d(out, dtype)
}

/// `polyfromroots`, `chebfromroots`, …: the series of `(x - r₀)(x - r₁)…`; `[1]` without roots.
pub fn from_roots(basis: Basis, roots: &Array) -> Result<Array> {
    if roots.is_empty() {
        return Array::ones(DType::F64, &[1], Order::C);
    }
    let (mut r, dtype) = load_series(&[roots], false)?;
    let mut r = r.pop().expect("one series");
    sort_values(&mut r);
    let out = on!(r, r => {
        let mut factors: Vec<_> = r
            .iter()
            .map(|&r| add_aligned(&times_x(basis, &[like(&[r], 1.0)]), &[r], false, -1.0))
            .collect();
        // Factors of similar size are multiplied first, which loses the least precision.
        while factors.len() > 1 {
            let half = factors.len() / 2;
            let last = (factors.len() % 2 == 1).then(|| factors.pop().expect("an odd factor"));
            let mut next: Vec<_> = (0..half)
                .map(|i| product(basis, &factors[i], &factors[i + half]))
                .collect();
            if let Some(last) = last {
                next[0] = product(basis, &next[0], &last);
            }
            factors = next;
        }
        Num::wrap(factors.pop().expect("a factor"))
    });
    store_1d(out, dtype)
}

/// Sorts values as NumPy does: complex ones by their real, then by their imaginary parts.
fn sort_values(w: &mut Work) {
    match w {
        Work::R(v) => v.sort_by(f64::total_cmp),
        Work::C(v) => v.sort_by(cmp_complex),
    }
}

/// The coefficients of `Pⱼ₊₁` in `x·Pⱼ` and of `Pⱼ` in `x·Pⱼ₊₁`.
fn couplings(basis: Basis, j: usize) -> (f64, f64) {
    let [_, s, _, d] = recurrence(basis, j + 1);
    let [_, s1, a1, _] = recurrence(basis, j + 2);
    (d / s, a1 / s1)
}

/// The companion matrix (row-major, `n × n`) of a series of degree `n ≥ 1`: multiplication by `x`, whose
/// eigenvalues are the roots. It is scaled to be symmetric but for the last column, except for
/// the power basis.
fn companion_matrix<T: Num>(basis: Basis, c: &[T]) -> Vec<T> {
    let n = c.len() - 1;
    let mut m = vec![T::real(0.0); n * n];
    let mut scale = vec![1.0; n]; // relative to the last one
    for j in (0..n).rev() {
        let [b, s, _, _] = recurrence(basis, j + 1);
        m[j * n + j] = T::real(-b / s);
        if j + 1 == n {
            continue;
        }
        let (up, down) = couplings(basis, j);
        let (above, below) = if basis == Basis::Power {
            (0.0, 1.0)
        } else {
            scale[j] = scale[j + 1] * (up / down).sqrt();
            let both = (up * down).sqrt().copysign(up);
            (both, both)
        };
        m[j * n + j + 1] = T::real(above);
        m[(j + 1) * n + j] = T::real(below);
    }
    let top = couplings(basis, n - 1).0;
    for i in 0..n {
        m[i * n + n - 1] -= c[i] / c[n] * T::real(scale[i] * top);
    }
    m
}

/// `polycompanion`, `chebcompanion`, …: the companion matrix of a series of degree 1 or more, symmetric
/// for a basis polynomial (but not for the power basis).
pub fn companion(basis: Basis, c: &Array) -> Result<Array> {
    let (c, dtype) = load_one(c)?;
    let n = on!(&c, c => c.len()) - 1;
    if n == 0 {
        return Err(Error::Value(
            "Series must have maximum degree of at least 1.".into(),
        ));
    }
    let m = on!(c, c => Num::wrap(companion_matrix(basis, &c)));
    store_as(m, &[n, n], dtype)
}

/// `polyroots`, `chebroots`, …: the sorted roots of a series, real when all of them are.
pub fn series_roots(basis: Basis, c: &Array) -> Result<Array> {
    let (c, dtype) = load_one(c)?;
    let n = on!(&c, c => c.len()) - 1;
    if n == 0 {
        return Array::zeros(dtype, &[0], Order::C);
    }
    let mut roots = on!(c, c => {
        let mut m = companion_matrix(basis, &c);
        if n == 1 {
            Num::wrap(m)
        } else {
            if basis != Basis::Power {
                m.reverse(); // the rotated matrix gives smaller errors
            }
            flat(&real_or_complex_eigvals(&Array::from_vec(m, &[n, n])?)?)?
        }
    });
    sort_values(&mut roots);
    store_1d(roots, dtype)
}

/// `chebgauss`, `leggauss`, …: the points and weights of the Gauss quadrature with `deg` points, exact for
/// polynomials up to the degree `2·deg - 1` under the [`weight`] of the basis. The power basis has none.
pub fn gauss(basis: Basis, deg: usize) -> Result<(Array, Array)> {
    use std::f64::consts::PI;
    if deg == 0 {
        return Err(Error::Value("deg must be a positive integer".into()));
    }
    let side = match basis {
        Basis::Chebyshev => 1,
        _ => deg.saturating_add(1),
    };
    crate::memory::check(deg, side.saturating_mul(size_of::<f64>()))?;
    let total = match basis {
        Basis::Power => return Err(Error::NotImplemented("Gauss quadrature of the power basis")),
        Basis::Chebyshev => {
            let x = (0..deg).map(|i| (PI * (2 * i + 1) as f64 / (2.0 * deg as f64)).cos());
            return Ok((
                Array::from_vec(x.collect(), &[deg])?,
                Array::from_vec(vec![PI / deg as f64; deg], &[deg])?,
            ));
        }
        Basis::Legendre => 2.0,
        Basis::Laguerre => 1.0,
        Basis::Hermite => PI.sqrt(),
        Basis::HermiteE => (2.0 * PI).sqrt(),
    };
    let mut unit = vec![0.0; deg + 1];
    unit[deg] = 1.0;
    let m = Array::from_vec(companion_matrix(basis, &unit), &[deg, deg])?;
    let mut x: Vec<f64> = eigvalsh(&m, false)?.to_vec().expect("F64");
    // The orthonormal polynomials p₀ = 1, …: the last two, and the sum of the squares before pₙ.
    // Large values are scaled down together, all by BIG and the sum by its square, `downs` times.
    const BIG: f64 = 1e100;
    let off = |j: usize| {
        let (up, down) = couplings(basis, j);
        (up * down).sqrt()
    };
    let orthonormal = |x: f64| {
        let (mut before, mut p, mut sum, mut downs) = (0.0, 1.0_f64, 0.0, 0);
        for j in 0..deg {
            if p.abs() > BIG {
                (before, p, sum) = (before / BIG, p / BIG, sum / BIG / BIG);
                downs += 1;
            }
            let [b, s, _, _] = recurrence(basis, j + 1);
            let down = if j == 0 { 0.0 } else { off(j - 1) * before };
            sum += p * p;
            (before, p) = (p, ((x + b / s) * p - down) / off(j));
        }
        (before, p, sum, downs)
    };
    let mut w = Vec::with_capacity(deg);
    for x in &mut x {
        // One step of Newton's method; the derivative is that of the Christoffel–Darboux formula.
        let (before, p, sum, _) = orthonormal(*x);
        *x -= p * before * off(deg - 1) / sum;
        let (.., sum, downs) = orthonormal(*x);
        w.push(BIG.powi(-2 * downs) / sum);
    }
    if basis != Basis::Laguerre {
        for i in 0..deg.div_ceil(2) {
            let j = deg - 1 - i;
            let (half, mean) = ((x[i] - x[j]) / 2.0, (w[i] + w[j]) / 2.0);
            (x[i], x[j]) = (half, -half);
            (w[i], w[j]) = (mean, mean);
        }
    }
    let sum: f64 = w.iter().sum();
    w.iter_mut().for_each(|w| *w *= total / sum);
    Ok((Array::from_vec(x, &[deg])?, Array::from_vec(w, &[deg])?))
}

/// `chebweight`, `legweight`, …: the weight function that the polynomials of the basis are orthogonal
/// under. The power basis has none.
pub fn weight(basis: Basis, x: &Array) -> Result<Array> {
    let one = |op, a: &Array| call(op, &[Arg::Array(a)], None).map(|d| d.array);
    let with =
        |op, k: f64, a: &Array| call(op, &[Arg::Float(k), Arg::Array(a)], None).map(|d| d.array);
    let both =
        |op, a: &Array, b: &Array| call(op, &[Arg::Array(a), Arg::Array(b)], None).map(|d| d.array);
    match basis {
        Basis::Power => Err(Error::NotImplemented("a weight of the power basis")),
        Basis::Chebyshev => {
            let up = one(Ufunc::Sqrt, &with(Ufunc::Add, 1.0, x)?)?;
            let down = one(Ufunc::Sqrt, &with(Ufunc::Subtract, 1.0, x)?)?;
            with(Ufunc::Divide, 1.0, &both(Ufunc::Multiply, &up, &down)?)
        }
        Basis::Legendre => with(Ufunc::Add, 1.0, &with(Ufunc::Multiply, 0.0, x)?),
        Basis::Laguerre => one(Ufunc::Exp, &one(Ufunc::Negative, x)?),
        Basis::Hermite => one(
            Ufunc::Exp,
            &one(Ufunc::Negative, &both(Ufunc::Multiply, x, x)?)?,
        ),
        Basis::HermiteE => one(
            Ufunc::Exp,
            &with(Ufunc::Multiply, -0.5, &both(Ufunc::Multiply, x, x)?)?,
        ),
    }
}

/// `numpy.polynomial.chebyshev.chebpts1`: the `n` roots of `Tₙ`, ascending.
pub fn chebpts1(n: usize) -> Result<Array> {
    crate::memory::fits::<f64>(n)?;
    let step = 0.5 * std::f64::consts::PI / n as f64;
    let x = (0..n).map(|i| (step * (2.0 * i as f64 + 1.0 - n as f64)).sin());
    Array::from_vec(x.collect(), &[n])
}

/// `numpy.polynomial.chebyshev.chebpts2`: the `n ≥ 2` extrema of `Tₙ₋₁`, ascending.
pub fn chebpts2(n: usize) -> Result<Array> {
    if n < 2 {
        return Err(Error::Value("npts must be >= 2".into()));
    }
    crate::memory::fits::<f64>(n)?;
    let step = std::f64::consts::PI / (n - 1) as f64;
    let x = (0..n).map(|i| (step * i as f64 - std::f64::consts::PI).cos());
    Array::from_vec(x.collect(), &[n])
}

/// One derivative of a series, its coefficients already multiplied by the scale.
fn der_once<T: Num>(basis: Basis, mut c: Vec<T>) -> Vec<T> {
    let r = T::real;
    let n = c.len() - 1;
    let mut d = vec![r(0.0); n];
    match basis {
        Basis::Power => (1..=n).for_each(|j| d[j - 1] = c[j] * r(j as f64)),
        Basis::Hermite => (1..=n).for_each(|j| d[j - 1] = c[j] * r(2.0 * j as f64)),
        Basis::HermiteE => (1..=n).for_each(|j| d[j - 1] = c[j] * r(j as f64)),
        Basis::Chebyshev => {
            for j in (3..=n).rev() {
                d[j - 1] = c[j] * r(2.0 * j as f64);
                let t = c[j] * r(j as f64 / (j as f64 - 2.0));
                c[j - 2] += t;
            }
            if n > 1 {
                d[1] = c[2] * r(4.0);
            }
            d[0] = c[1];
        }
        Basis::Legendre => {
            for j in (3..=n).rev() {
                d[j - 1] = c[j] * r(2.0 * j as f64 - 1.0);
                let t = c[j];
                c[j - 2] += t;
            }
            if n > 1 {
                d[1] = c[2] * r(3.0);
            }
            d[0] = c[1];
        }
        Basis::Laguerre => {
            for j in (2..=n).rev() {
                d[j - 1] = -c[j];
                let t = c[j];
                c[j - 1] += t;
            }
            d[0] = -c[1];
        }
    }
    d
}

/// `f` of every column of `c` along its first axis; all results have one length.
fn on_columns<T: Num>(c: &[T], n: usize, f: impl FnOnce(Vec<Vec<T>>) -> Vec<Vec<T>>) -> Vec<T> {
    let width = c.len() / n;
    let columns = f((0..width)
        .map(|j| (0..n).map(|i| c[i * width + j]).collect())
        .collect());
    (0..columns[0].len())
        .flat_map(|i| columns.iter().map(move |c| c[i]))
        .collect()
}

/// The shape of an array of `len` elements like `c`, but for the length of the first axis.
fn resized(c: &Array, len: usize) -> Vec<usize> {
    let rest = c.shape().get(1..).unwrap_or(&[]);
    let width: usize = rest.iter().product();
    [&[len / width], rest].concat()
}

/// `polyder`, `chebder`, …: the `m`-th derivative along the first axis, each step multiplied by `scl`.
pub fn der(basis: Basis, c: &Array, m: usize, scl: f64) -> Result<Array> {
    if c.is_empty() {
        return Err(Error::Empty);
    }
    let n = c.shape().first().copied().unwrap_or(1);
    let out = on!(flat(c)?, v => Num::wrap(on_columns(&v, n, |columns| {
        let column = |mut c: Vec<_>| {
            if m >= n {
                return vec![like(&c, 0.0)];
            }
            for _ in 0..m {
                let s = like(&c, scl);
                c = der_once(basis, c.into_iter().map(|v| v * s).collect());
            }
            c
        };
        columns.into_iter().map(column).collect()
    })));
    let len = on!(&out, v => v.len());
    store_as(out, &resized(c, len), inexact(c.dtype()))
}

/// One antiderivative of a series, with any constant.
fn int_once<T: Num>(basis: Basis, c: &[T]) -> Vec<T> {
    let r = T::real;
    let mut t = vec![r(0.0); c.len() + 1];
    for (j, &v) in c.iter().enumerate() {
        let k = j as f64;
        let up = match basis {
            Basis::Laguerre => {
                t[j] += v;
                t[j + 1] = -v;
                continue;
            }
            Basis::Chebyshev if j == 0 => 1.0,
            Basis::Chebyshev | Basis::Hermite => 2.0 * (k + 1.0),
            Basis::Legendre => 2.0 * k + 1.0,
            Basis::Power | Basis::HermiteE => k + 1.0,
        };
        t[j + 1] = v / r(up);
        if j >= 2 {
            match basis {
                Basis::Chebyshev => t[j - 1] -= v / r(2.0 * (k - 1.0)),
                Basis::Legendre => t[j - 1] -= v / r(up),
                _ => {}
            }
        }
    }
    t
}

/// `polyint`, `chebint`, …: the `m`-th antiderivative along the first axis. Each step multiplies by `scl`
/// and takes the next constant of `k` (0 after the last one) as its value at `lbnd`.
pub fn int(
    basis: Basis,
    c: &Array,
    m: usize,
    k: &[Scalar],
    lbnd: Scalar,
    scl: Scalar,
) -> Result<Array> {
    if c.is_empty() {
        return Err(Error::Empty);
    }
    if k.len() > m {
        return Err(Error::Value("Too many integration constants".into()));
    }
    let n = c.shape().first().copied().unwrap_or(1);
    // Each column grows by `m` coefficients.
    let columns = c.len() / n.max(1);
    let grown = c.len().saturating_add(m.saturating_mul(columns));
    crate::memory::check(grown, 16)?;
    let k = k
        .iter()
        .map(|k| k.complex("integrating polynomials"))
        .collect::<Result<Vec<_>>>()?;
    let lbnd = lbnd.complex("integrating polynomials")?;
    let scl = scl.complex("integrating polynomials")?;
    let mut params = k.iter().chain([&lbnd, &scl]);
    let data = match flat(c)? {
        Work::R(v) if params.any(|p| p.im != 0.0) => Work::C(complex_of(v)),
        data => data,
    };
    let out = on!(data, v => Num::wrap(on_columns(&v, n, |mut columns| {
        let of = Num::of;
        for step in 0..m {
            let k = k.get(step).map_or(like(&v, 0.0), |&k| of(k));
            let zero = columns.iter().all(|c| c.len() == 1 && c[0] == like(c, 0.0));
            for c in &mut columns {
                *c = c.iter().map(|&v| v * of(scl)).collect();
                if zero {
                    c[0] += k;
                } else {
                    *c = int_once(basis, c);
                    let at = series(basis, c, of(lbnd));
                    c[0] += k - at;
                }
            }
        }
        columns
    })));
    let len = on!(&out, v => v.len());
    store_as(out, &resized(c, len), inexact(c.dtype()))
}

/// The basis polynomials up to `deg` at each of `x`, a row for each.
fn vander_rows<T: Num>(basis: Basis, x: &[T], deg: usize) -> Vec<T> {
    let r = T::real;
    let n = deg + 1;
    let mut v = vec![r(0.0); x.len() * n];
    for (row, &x) in v.chunks_mut(n).zip(x) {
        row[0] = x * r(0.0) + r(1.0);
        if n > 1 {
            row[1] = match basis {
                Basis::Laguerre => r(1.0) - x,
                Basis::Hermite => r(2.0) * x,
                _ => x,
            };
        }
        for i in 2..n {
            let (a, b, k) = (row[i - 1], row[i - 2], i as f64);
            row[i] = match basis {
                Basis::Power => a * x,
                Basis::Chebyshev => r(2.0) * x * a - b,
                Basis::Legendre => (a * x * r(2.0 * k - 1.0) - b * r(k - 1.0)) / r(k),
                Basis::Laguerre => (a * (r(2.0 * k - 1.0) - x) - b * r(k - 1.0)) / r(k),
                Basis::Hermite => a * r(2.0) * x - b * r(2.0 * (k - 1.0)),
                Basis::HermiteE => a * x - b * r(k - 1.0),
            };
        }
    }
    v
}

/// `polyvander`, `chebvander`, …: the basis polynomials up to the degree `deg` at `x`, along a new last axis.
pub fn vander(basis: Basis, x: &Array, deg: usize) -> Result<Array> {
    vander_nd(basis, &[x], &[deg])
}

/// `polyvander2d`, `chebvander3d`, …: the products of basis polynomials up to `degs` at the `points` `(x, y, …)`,
/// all of one shape, along a new last axis in the C order of the coefficients of [`val_nd`].
pub fn vander_nd(basis: Basis, points: &[&Array], degs: &[usize]) -> Result<Array> {
    let first = points.first().ok_or(Error::Empty)?;
    if points.len() != degs.len() {
        return Err(Error::InvalidValue);
    }
    let mut dtype = inexact(first.dtype());
    let mut out: Option<Work> = None;
    let cols = degs
        .iter()
        .fold(1usize, |n, &d| n.saturating_mul(d.saturating_add(1)));
    crate::memory::check(first.len(), cols.saturating_mul(16))?;
    for (x, &deg) in points.iter().zip(degs) {
        if x.shape() != first.shape() {
            return Err(Error::ShapeMismatch);
        }
        dtype = promote_types(dtype, inexact(x.dtype()))?;
        let next = on!(flat(x)?, x => Num::wrap(vander_rows(basis, &x, deg)));
        out = Some(match out {
            None => next,
            Some(out) => on_pair!(out, next, (a, b) => {
                let width = a.len() / first.len().max(1);
                let rows = a.chunks(width.max(1)).zip(b.chunks(deg + 1));
                Num::wrap(
                    rows.flat_map(|(a, b)| a.iter().flat_map(move |&x| b.iter().map(move |&y| x * y)))
                        .collect(),
                )
            }),
        });
    }
    let mut shape = first.shape().to_vec();
    if shape.is_empty() {
        shape.push(1);
    }
    shape.push(degs.iter().map(|d| d + 1).product());
    store_as(out.expect("a point"), &shape, dtype)
}

/// `polyfit`, `chebfit`, … of `numpy.polynomial`: the least-squares series of degree `deg`, with
/// what `full=True` gives.
pub fn fit(
    basis: Basis,
    x: &Array,
    y: &Array,
    deg: usize,
    rcond: Option<f64>,
    w: Option<&Array>,
) -> Result<PolyFit> {
    let degs: Vec<usize> = (0..=deg).collect();
    fit_terms(basis, x, y, &degs, rcond, w)
}

/// [`fit`] with only the terms of the degrees `degs`; the other coefficients are 0.
pub fn fit_terms(
    basis: Basis,
    x: &Array,
    y: &Array,
    degs: &[usize],
    rcond: Option<f64>,
    w: Option<&Array>,
) -> Result<PolyFit> {
    if x.ndim() != 1 || x.is_empty() {
        return Err(Error::ShapeMismatch);
    }
    let mut degs = degs.to_vec();
    degs.sort_unstable();
    let top = *degs.last().ok_or(Error::Empty)?;
    let van = on!(flat(x)?, x => {
        let all = vander_rows(basis, &x, top);
        Num::wrap(all.chunks(top + 1).flat_map(|row| degs.iter().map(move |&d| row[d])).collect())
    });
    let xt = inexact(x.dtype());
    let (mut fit, ..) = fit_matrix(van, degs.len(), y, w, rcond, eps(xt), true)?;
    if degs.len() <= top {
        let mut shape = y.shape().to_vec();
        shape[0] = top + 1;
        let width = shape.get(1).copied().unwrap_or(1);
        fit.coef = on!(flat(&fit.coef)?, c => {
            let mut all = vec![like(&c, 0.0); (top + 1) * width];
            for (row, &d) in c.chunks(width.max(1)).zip(&degs) {
                all[d * width..(d + 1) * width].copy_from_slice(row);
            }
            Array::from_vec(all, &shape)
        })?;
    }
    let dtype = promote_types(xt, inexact(y.dtype()))?;
    let real = real_dtype(dtype).unwrap_or(dtype);
    fit.coef = fit.coef.astype(dtype)?;
    fit.residuals = fit.residuals.astype(real)?;
    fit.singular_values = fit.singular_values.astype(real)?;
    Ok(fit)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arr(v: &[f64]) -> Array {
        Array::from_vec(v.to_vec(), &[v.len()]).unwrap()
    }

    fn vals(a: &Array) -> Vec<f64> {
        a.to_vec::<f64>().unwrap()
    }

    #[test]
    fn legacy_algebra() {
        let p = arr(&[1.0, -3.0, 2.0]); // (x - 1)(x - 2)
        assert_eq!(vals(&polyadd(&p, &arr(&[1.0])).unwrap()), [1.0, -3.0, 3.0]);
        assert_eq!(vals(&polysub(&arr(&[1.0]), &p).unwrap()), [-1.0, 3.0, -1.0]);
        assert_eq!(
            vals(&polymul(&arr(&[1.0, -1.0]), &arr(&[1.0, -2.0])).unwrap()),
            [1.0, -3.0, 2.0]
        );
        let (q, r) = polydiv(&p, &arr(&[1.0, -1.0])).unwrap();
        assert_eq!((vals(&q), vals(&r)), (vec![1.0, -2.0], vec![0.0]));
        assert_eq!(vals(&polyder(&p, 1).unwrap()), [2.0, -3.0]);
        assert_eq!(vals(&polyder(&p, 3).unwrap()), [] as [f64; 0]);
        assert_eq!(
            vals(&polyint(&arr(&[2.0, -3.0]), 1, &[2.0]).unwrap()),
            [1.0, -3.0, 2.0]
        );
        assert_eq!(vals(&polyval(&p, &arr(&[0.0, 3.0])).unwrap()), [2.0, 2.0]);
        let mut r = vals(&roots(&p).unwrap());
        r.sort_by(f64::total_cmp);
        assert!((r[0] - 1.0).abs() < 1e-12 && (r[1] - 2.0).abs() < 1e-12);
        assert_eq!(vals(&poly(&arr(&[1.0, 2.0])).unwrap()), [1.0, -3.0, 2.0]);
    }

    #[test]
    fn complex_roots_round_trip() {
        let r = roots(&arr(&[1.0, 0.0, 1.0, 0.0])).unwrap(); // x³ + x
        assert_eq!(r.dtype(), DType::C128);
        assert_eq!(r.len(), 3);
        assert_eq!(vals(&poly(&r).unwrap()).len(), 4);
        assert_eq!(poly(&r).unwrap().dtype(), DType::F64);
    }

    const ALL: [Basis; 6] = [
        Basis::Power,
        Basis::Chebyshev,
        Basis::Legendre,
        Basis::Laguerre,
        Basis::Hermite,
        Basis::HermiteE,
    ];

    #[track_caller]
    fn close(a: &[f64], b: &[f64], tol: f64) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() <= tol * (1.0 + y.abs()), "{a:?} != {b:?}");
        }
    }

    #[test]
    fn series_arithmetic_agrees_with_values() {
        let x = arr(&[-0.8, -0.1, 0.4, 0.9]);
        let (p, q) = (arr(&[1.0, -2.0, 0.5, 3.0]), arr(&[0.5, 1.5, -1.0]));
        for b in ALL {
            let at = |c: &Array| vals(&val(b, c, &x).unwrap());
            let (px, qx) = (at(&p), at(&q));
            let pairs = |f: fn(f64, f64) -> f64| -> Vec<f64> {
                px.iter().zip(&qx).map(|(&p, &q)| f(p, q)).collect()
            };
            close(&at(&mul(b, &p, &q).unwrap()), &pairs(|p, q| p * q), 1e-12);
            let (quo, rem) = div(b, &p, &q).unwrap();
            assert!(rem.len() < q.len());
            let back = add(&mul(b, &quo, &q).unwrap(), &rem).unwrap();
            close(&vals(&back), &vals(&p), 1e-12);
            close(
                &at(&pow(b, &q, 3).unwrap()),
                &qx.iter().map(|q| q.powi(3)).collect::<Vec<_>>(),
                1e-12,
            );
            let times: Vec<f64> = px.iter().zip(vals(&x)).map(|(p, x)| p * x).collect();
            close(&at(&mulx(b, &p).unwrap()), &times, 1e-12);
            for to in ALL {
                let same = val(to, &convert(b, to, &p).unwrap(), &x).unwrap();
                close(&vals(&same), &px, 1e-11);
                let inner = val(to, &q, &x).unwrap();
                let composed = compose(b, &p, to, &q).unwrap();
                let want = vals(&val(b, &p, &inner).unwrap());
                close(&vals(&val(to, &composed, &x).unwrap()), &want, 1e-10);
            }
            let k = [Scalar::F64(2.0), Scalar::F64(-1.0)];
            let int2 = int(b, &p, 2, &k, Scalar::F64(0.3), Scalar::F64(0.5)).unwrap();
            close(&vals(&der(b, &int2, 2, 2.0).unwrap()), &vals(&p), 1e-12);
            close(&vals(&val(b, &int2, &arr(&[0.3])).unwrap()), &[-1.0], 1e-12);
            let roots = arr(&[-0.5, 0.25, 0.75]);
            let monic = from_roots(b, &roots).unwrap();
            close(
                &vals(&series_roots(b, &monic).unwrap()),
                &vals(&roots),
                1e-12,
            );
        }
    }

    #[test]
    fn gauss_rules_integrate_polynomials() {
        for b in [
            Basis::Chebyshev,
            Basis::Legendre,
            Basis::Laguerre,
            Basis::Hermite,
            Basis::HermiteE,
        ] {
            // The basis is orthogonal: the weighted sum of PᵢPⱼ is 0 for i != j.
            let (x, w) = gauss(b, 12).unwrap();
            let v = vals(&vander(b, &x, 11).unwrap());
            let w = vals(&w);
            let dot = |i: usize, j: usize| -> f64 {
                (0..12).map(|k| w[k] * v[k * 12 + i] * v[k * 12 + j]).sum()
            };
            for i in 0..12 {
                for j in 0..i {
                    let scale = (dot(i, i) * dot(j, j)).sqrt();
                    assert!(dot(i, j).abs() < 1e-12 * scale, "{b:?} {i} {j}");
                }
            }
        }
        // The polynomials overflow at the outer points of large rules; their weights underflow to 0.
        for (b, total) in [
            (Basis::Laguerre, 1.0),
            (Basis::Hermite, std::f64::consts::PI.sqrt()),
        ] {
            let (x, w) = gauss(b, 500).unwrap();
            let moment: f64 = vals(&x).iter().zip(vals(&w)).map(|(x, w)| x * x * w).sum();
            let want = if b == Basis::Laguerre {
                2.0
            } else {
                total / 2.0
            };
            assert!((moment - want).abs() < 1e-10 * want, "{b:?} {moment}");
            assert!(vals(&x).is_sorted() && vals(&w).iter().all(|w| w.is_finite()));
        }
        assert!(gauss(Basis::Power, 3).is_err() && gauss(Basis::Legendre, 0).is_err());
    }

    #[test]
    fn many_series_and_dtypes() {
        // Two series in columns, at two points: an axis for each.
        let c = Array::from_vec(vec![1.0_f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let x = Array::from_vec(vec![1.0_f32, 2.0], &[2]).unwrap();
        let y = val(Basis::Power, &c, &x).unwrap();
        assert_eq!((y.shape(), y.dtype()), (&[2, 2][..], DType::F32));
        assert_eq!(y.to_vec::<f32>().unwrap(), [4.0, 7.0, 6.0, 10.0]);
        let each = val_pointwise(Basis::Power, &c, &x).unwrap();
        assert_eq!(each.to_vec::<f32>().unwrap(), [4.0, 10.0]);
        let d = der(Basis::Power, &c, 1, 1.0).unwrap();
        assert_eq!(
            (d.shape(), d.to_vec::<f32>().unwrap()),
            (&[1, 2][..], vec![3.0, 4.0])
        );
        let z = Array::from_vec(vec![Complex::new(0.0, 1.0)], &[1]).unwrap();
        let v = vander(Basis::Power, &z, 2)
            .unwrap()
            .to_vec::<Complex<f64>>()
            .unwrap();
        assert_eq!(v[2], Complex::new(-1.0, 0.0));
        assert_eq!(pow(Basis::Power, &x, 0).unwrap().dtype(), DType::F32);
        assert!(add(&arr(&[]), &x).is_err());
        assert!(div(Basis::Power, &x, &arr(&[0.0])).is_err());
    }

    #[test]
    fn complex_fit() {
        let z = |re, im| Complex::new(re, im);
        let x = arr(&[0.0, 1.0, 2.0, 3.0]);
        let y: Vec<_> = (0..4)
            .map(|i| z(1.0, 2.0) + z(0.0, -1.0) * z(i as f64, 0.0))
            .collect();
        let y = Array::from_vec(y, &[4]).unwrap();
        for got in [
            fit(Basis::Power, &x, &y, 1, None, None).unwrap().coef,
            polyfit(&x, &y, 1, None, None, Cov::Scaled).unwrap().coef,
        ] {
            let got = got.to_vec::<Complex<f64>>().unwrap();
            assert!(
                (got[0] - z(1.0, 2.0))
                    .abs()
                    .min((got[1] - z(1.0, 2.0)).abs())
                    < 1e-12
            );
        }
        let some = fit_terms(
            Basis::Power,
            &x,
            &arr(&[1.0, 2.0, 5.0, 10.0]),
            &[2, 0],
            None,
            None,
        )
        .unwrap();
        close(&vals(&some.coef), &[1.0, 0.0, 1.0], 1e-12);
    }

    #[test]
    fn bases_agree_with_their_vander() {
        let x = arr(&[-0.7, 0.1, 0.9, 2.0]);
        let c = arr(&[0.5, -1.0, 2.0, 0.25, -0.75]);
        for basis in [
            Basis::Power,
            Basis::Chebyshev,
            Basis::Legendre,
            Basis::Laguerre,
            Basis::Hermite,
            Basis::HermiteE,
        ] {
            let v = vals(&vander(basis, &x, 4).unwrap());
            let at = vals(&val(basis, &c, &x).unwrap());
            for (i, &y) in at.iter().enumerate() {
                let want: f64 = (0..5).map(|j| v[i * 5 + j] * vals(&c)[j]).sum();
                assert!((y - want).abs() < 1e-12, "{basis:?}");
            }
            let fit = fit(basis, &x, &arr(&at), 3, None, None).unwrap();
            assert_eq!(fit.coef.shape(), &[4]);
            // The derivative of the series agrees with a finite difference.
            let d = der(basis, &c, 1, 1.0).unwrap();
            let h = 1e-6;
            let fd = (vals(&val(basis, &c, &arr(&[0.3 + h])).unwrap())[0]
                - vals(&val(basis, &c, &arr(&[0.3 - h])).unwrap())[0])
                / (2.0 * h);
            assert!(
                (vals(&val(basis, &d, &arr(&[0.3])).unwrap())[0] - fd).abs() < 1e-5,
                "{basis:?}"
            );
        }
    }
}
