//! Polynomials: NumPy's legacy `numpy.poly*` functions (coefficients from the highest power down)
//! and the core of `numpy.polynomial` (power, Chebyshev, Legendre, Laguerre, Hermite and HermiteE
//! series, coefficients from the lowest power up).
//!
//! Coefficients are 1-d arrays. Results are `float64`, or `complex128` when an input is complex;
//! fits take real data.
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
use crate::dtype::{DType, Item};
use crate::error::{Error, Result};
use crate::kernels::complex::Complex;
use crate::layout::Order;
use crate::linalg::{eigvals, inv, lstsq};

// --- Element arithmetic ---------------------------------------------------------------------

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
    fn abs(self) -> f64;
    fn wrap(v: Vec<Self>) -> Work;
}

impl Num for f64 {
    fn real(x: f64) -> Self {
        x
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
        DType::Opaque { .. } | DType::Str(_) | DType::Bytes(_) => {
            Err(Error::NotImplemented("polynomials of opaque elements"))
        }
        d if d.is_complex() => Ok(Work::C(a.astype(DType::C128)?.to_vec().expect("C128"))),
        _ => Ok(Work::R(a.astype(DType::F64)?.to_vec().expect("F64"))),
    }
}

/// Real data for a fit.
fn real(a: &Array) -> Result<Vec<f64>> {
    match flat(a)? {
        Work::R(v) => Ok(v),
        Work::C(_) => Err(Error::NotImplemented("fits to complex data")),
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
        x.astype(DType::F64)?
            .map_unary::<f64, f64>(move |x| f(&c, x))
    }
}

// --- Legacy numpy.poly* (highest power first) ------------------------------------------------

/// `numpy.poly`: the monic polynomial with the given roots, or the characteristic polynomial of a
/// square matrix. Complex roots in conjugate pairs give real coefficients.
pub fn poly(seq: &Array) -> Result<Array> {
    let roots = match seq.shape() {
        [n, m] if n == m && *n != 0 => flat(&eigvals(seq)?)?,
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
    on!(load(p)?, p => {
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
            flat(&eigvals(&Array::from_vec(a, &[n, n])?)?)?
        };
        store(match found {
            Work::R(mut r) => { r.extend(std::iter::repeat_n(0.0, trailing)); Work::R(r) }
            Work::C(mut r) => { r.extend(std::iter::repeat_n(Complex::real(0.0), trailing)); Work::C(r) }
        })
    })
}

/// `numpy.polyval`: `p` at every element of `x`, in the shape of `x`.
pub fn polyval(p: &Array, x: &Array) -> Result<Array> {
    eval_on(load(p)?, x, horner, horner)
}

/// `numpy.polyadd`.
pub fn polyadd(a: &Array, b: &Array) -> Result<Array> {
    store(on_pair!(load(a)?, load(b)?, (a, b) => Num::wrap(add_aligned(&a, &b, true, 1.0))))
}

/// `numpy.polysub`.
pub fn polysub(a: &Array, b: &Array) -> Result<Array> {
    store(on_pair!(load(a)?, load(b)?, (a, b) => Num::wrap(add_aligned(&a, &b, true, -1.0))))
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
        for _ in 0..m {
            let n = p.len().saturating_sub(1);
            p = (0..n).map(|i| p[i] * like(&p, (n - i) as f64)).collect();
        }
        Num::wrap(p)
    }))
}

/// `numpy.polyint`: the `m`-th antiderivative, with integration constants `k` (one for each step,
/// one for all of them, or none for zeros).
pub fn polyint(p: &Array, m: usize, k: &[f64]) -> Result<Array> {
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
/// NumPy's column scaling. Returns the fit and the scaled matrix for the covariance.
fn fit_matrix(
    mut van: Vec<f64>,
    order: usize,
    y: &Array,
    w: Option<&Array>,
    rcond: Option<f64>,
    unit_zero_scale: bool,
) -> Result<(PolyFit, Vec<f64>, Vec<f64>)> {
    let m = van.len() / order;
    if y.ndim() == 0 || y.ndim() > 2 || y.shape()[0] != m || m == 0 {
        return Err(Error::ShapeMismatch);
    }
    let cols = y.shape().get(1).copied().unwrap_or(1);
    let mut rhs = real(y)?;
    if let Some(w) = w {
        let w = real(w)?;
        if w.len() != m {
            return Err(Error::ShapeMismatch);
        }
        for i in 0..m {
            van[i * order..(i + 1) * order]
                .iter_mut()
                .for_each(|v| *v *= w[i]);
            rhs[i * cols..(i + 1) * cols]
                .iter_mut()
                .for_each(|v| *v *= w[i]);
        }
    }
    let rcond = rcond.unwrap_or(m as f64 * f64::EPSILON);
    let scale: Vec<f64> = (0..order)
        .map(|j| {
            (0..m)
                .map(|i| van[i * order + j].powi(2))
                .sum::<f64>()
                .sqrt()
        })
        .map(|s| if unit_zero_scale && s == 0.0 { 1.0 } else { s })
        .collect();
    for row in van.chunks_mut(order) {
        row.iter_mut().zip(&scale).for_each(|(v, s)| *v /= s);
    }
    let lhs = Array::from_vec(van.clone(), &[m, order])?;
    let fit = lstsq(&lhs, &Array::from_vec(rhs, y.shape())?, Some(rcond))?;
    let mut coef = fit.x.astype(DType::F64)?.to_vec::<f64>().expect("F64");
    for (i, row) in coef.chunks_mut(cols).enumerate() {
        row.iter_mut().for_each(|c| *c /= scale[i]);
    }
    let shape = if y.ndim() == 1 {
        vec![order]
    } else {
        vec![order, cols]
    };
    Ok((
        PolyFit {
            coef: Array::from_vec(coef, &shape)?,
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
    let x = real(x)?;
    let van: Vec<f64> = x
        .iter()
        .flat_map(|&x| (0..order).rev().map(move |p| x.powi(p as i32)))
        .collect();
    let (mut fit, lhs, scale) = fit_matrix(van, order, y, w, rcond, false)?;
    if cov == Cov::None {
        return Ok(fit);
    }
    let m = x.len();
    let mut gram = vec![0.0; order * order];
    for i in 0..order {
        for j in 0..order {
            gram[i * order + j] = (0..m)
                .map(|r| lhs[r * order + i] * lhs[r * order + j])
                .sum();
        }
    }
    let base = inv(&Array::from_vec(gram, &[order, order])?)?
        .to_vec::<f64>()
        .expect("F64");
    let base: Vec<f64> = base
        .iter()
        .enumerate()
        .map(|(k, v)| v / (scale[k / order] * scale[k % order]))
        .collect();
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
    fit.cov = Some(if y.ndim() == 1 {
        Array::from_vec(base.iter().map(|b| b * fac[0]).collect(), &[order, order])?
    } else {
        let v = base
            .iter()
            .flat_map(|b| fac.iter().map(move |f| b * f))
            .collect();
        Array::from_vec(v, &[order, order, fac.len()])?
    });
    Ok(fit)
}

// --- numpy.polynomial (lowest power first) ---------------------------------------------------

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

/// `polyval`, `chebval`, `legval`, `lagval`, `hermval`, `hermeval`: the series at every element of `x`.
pub fn val(basis: Basis, c: &Array, x: &Array) -> Result<Array> {
    macro_rules! at {
        ($($b:ident),*) => {
            match basis {
                $(Basis::$b => eval_on(load(c)?, x, |c, x| series(Basis::$b, c, x), |c, x| series(Basis::$b, c, x)),)*
            }
        };
    }
    at!(Power, Chebyshev, Legendre, Laguerre, Hermite, HermiteE)
}

/// `polyadd`, `chebadd`, …: the same for every basis, trailing zeros trimmed.
pub fn add(c1: &Array, c2: &Array) -> Result<Array> {
    store(
        on_pair!(load(c1)?, load(c2)?, (a, b) => Num::wrap(trim(add_aligned(&a, &b, false, 1.0), false))),
    )
}

/// `polysub`, `chebsub`, ….
pub fn sub(c1: &Array, c2: &Array) -> Result<Array> {
    store(
        on_pair!(load(c1)?, load(c2)?, (a, b) => Num::wrap(trim(add_aligned(&a, &b, false, -1.0), false))),
    )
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

/// `polyder`, `chebder`, …: the `m`-th derivative, each step multiplied by `scl`.
pub fn der(basis: Basis, c: &Array, m: usize, scl: f64) -> Result<Array> {
    store(on!(load(c)?, c => {
        let mut c = c;
        if c.is_empty() {
            return Err(Error::Empty);
        }
        if m >= c.len() {
            c.truncate(1);
            c[0] = Num::real(0.0);
        } else {
            for _ in 0..m {
                let s = like(&c, scl);
                c = der_once(basis, c.into_iter().map(|v| v * s).collect());
            }
        }
        Num::wrap(c)
    }))
}

/// `polyvander`, `chebvander`, …: the `(len(x), deg + 1)` matrix of basis polynomials at `x`.
pub fn vander(basis: Basis, x: &Array, deg: usize) -> Result<Array> {
    let x = real(x)?;
    let n = deg + 1;
    let mut v = vec![0.0; x.len() * n];
    for (row, &x) in v.chunks_mut(n).zip(&x) {
        row[0] = 1.0;
        if n > 1 {
            row[1] = match basis {
                Basis::Laguerre => 1.0 - x,
                Basis::Hermite => 2.0 * x,
                _ => x,
            };
        }
        for i in 2..n {
            let (a, b, k) = (row[i - 1], row[i - 2], i as f64);
            row[i] = match basis {
                Basis::Power => a * x,
                Basis::Chebyshev => 2.0 * x * a - b,
                Basis::Legendre => (a * x * (2.0 * k - 1.0) - b * (k - 1.0)) / k,
                Basis::Laguerre => (a * (2.0 * k - 1.0 - x) - b * (k - 1.0)) / k,
                Basis::Hermite => a * 2.0 * x - b * 2.0 * (k - 1.0),
                Basis::HermiteE => a * x - b * (k - 1.0),
            };
        }
    }
    Array::from_vec(v, &[x.len(), n])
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
    if x.ndim() != 1 || x.is_empty() {
        return Err(Error::ShapeMismatch);
    }
    let van = vander(basis, x, deg)?.to_vec::<f64>().expect("F64");
    Ok(fit_matrix(van, deg + 1, y, w, rcond, true)?.0)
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
