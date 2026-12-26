//! Functions of whole `float128` arrays: rounding, NaN-skipping reductions, quantiles, sequences,
//! products and calculus. The functions that they serve call them for a `float128` operand.

#![forbid(unsafe_code)]

use crate::create::{Space, Window, linspace_arrays};
use crate::dtype::DType;
use crate::err_state::{FpFlags, report};
use crate::error::{Error, Result};
use crate::float128::{cast, values};
use crate::layout::{Order, resolve_axis};
use crate::linalg::MatrixNormOrd;
use crate::math_fn::{Bins, ConvolveMode, Spacing};
use crate::quad::f128;
use crate::reduce::{NanOp, ReduceOptions, Reduction, reduce_with};
use crate::sort::{
    QuantileMethod, QuantileOptions, lanes_last, quantile_with, reduced_axes, reduced_shape,
};
use crate::ufunc::{Arg, Ufunc, call};
use crate::{Array, RawBool, Scalar};

const ZERO: f128 = f128::from_bits(0);

fn num(x: f64) -> f128 {
    f128::from_f64(x)
}

fn count(n: usize) -> f128 {
    f128::from(n as u64)
}

/// Whether one of `arrays` is `float128`, and so is what they give together: no other has numbers
/// that `float128` cannot take but the complex ones.
pub(crate) fn any(arrays: &[&Array]) -> bool {
    let dtypes = || arrays.iter().map(|a| a.dtype().native());
    dtypes().any(|d| d == DType::F128) && !dtypes().any(DType::is_complex)
}

/// Whether a reduction of numbers of `a` with these `dtype=` and `out=` runs in `float128`.
pub(crate) fn wanted(a: DType, dtype: Option<DType>, out: Option<&Array>) -> bool {
    dtype.or(out.map(Array::dtype).filter(|_| !a.is_complex())) == Some(DType::F128)
}

fn map(a: &Array, f: impl Fn(f128) -> f128 + Sync) -> Result<Array> {
    cast(a, DType::F128)?.map_unary::<f128, f128>(f)
}

fn binary(op: Ufunc, a: &Array, b: &Array) -> Result<Array> {
    Ok(call(op, &[Arg::Array(a), Arg::Array(b)], None)?.array)
}

/// `f` of each row along `axis`; all its answers have one length.
fn by_rows(a: &Array, axis: usize, mut f: impl FnMut(&[f128]) -> Vec<f128>) -> Result<Array> {
    let mut order: Vec<usize> = (0..a.ndim()).filter(|&i| i != axis).collect();
    order.push(axis);
    let moved = cast(a, DType::F128)?.permute(&order)?;
    let n = a.shape()[axis];
    let v = values(&moved)?;
    let out: Vec<f128> = match n {
        0 => Vec::new(),
        _ => v.chunks_exact(n).flat_map(&mut f).collect(),
    };
    let mut shape = moved.shape().to_vec();
    let outer: usize = shape[..a.ndim() - 1].iter().product();
    shape[a.ndim() - 1] = out.len().checked_div(outer).unwrap_or(0);
    let mut back: Vec<usize> = (0..a.ndim() - 1).collect();
    back.insert(axis, a.ndim() - 1);
    Array::from_vec(out, &shape)?
        .permute(&back)?
        .try_copy(Order::C)
}

/// `numpy.round`.
pub(crate) fn round(a: &Array, decimals: i32) -> Result<Array> {
    let factor = f128::from(10i64).powf(f128::from(i64::from(decimals).abs()));
    map(a, |x| match decimals {
        0.. => (x * factor).rint() / factor,
        _ => (x / factor).rint() * factor,
    })
}

pub(crate) fn isinf_signed(a: &Array, positive: bool) -> Result<Array> {
    a.map_unary::<f128, RawBool>(|x| {
        RawBool::from(x.is_infinite() && x.is_sign_negative() != positive)
    })
}

pub(crate) fn nan_to_num_in_place(
    a: &Array,
    nan: f64,
    posinf: Option<f64>,
    neginf: Option<f64>,
) -> Result<()> {
    let nan = num(nan);
    let high = posinf.map_or(f128::MAX, num);
    let low = neginf.map_or(-f128::MAX, num);
    a.update_each::<f128>(|x| {
        if x.is_nan() {
            *x = nan;
        } else if x.is_infinite() {
            *x = if x.is_sign_negative() { low } else { high };
        }
    })
}

pub(crate) fn isclose(
    a: &Array,
    b: &Array,
    rtol: f64,
    atol: f64,
    equal_nan: bool,
) -> Result<Array> {
    let (rtol, atol) = (num(rtol), num(atol));
    let (a, b) = (cast(a, DType::F128)?, cast(b, DType::F128)?);
    a.map_binary::<f128, f128, RawBool>(&b, |x, y| {
        let near = || y.is_finite() && (x - y).abs() <= atol + rtol * y.abs();
        RawBool::from(x == y || near() || equal_nan && x.is_nan() && y.is_nan())
    })
}

/// `numpy.sinc`.
pub(crate) fn sinc(a: &Array) -> Result<Array> {
    let pi = f128::from(180i64).to_radians();
    map(a, |x| match x.is_zero() {
        true => f128::from(1i64),
        false => (x * pi).sin() / (x * pi),
    })
}

/// `numpy.i0`: the power series of the modified Bessel function, whose terms are all positive.
pub(crate) fn i0(a: &Array) -> Result<Array> {
    map(a, |x| {
        if !x.is_finite() {
            return x.abs();
        }
        let q = x * x / f128::from(4i64);
        let (mut term, mut sum, mut k) = (f128::from(1i64), f128::from(1i64), 1i64);
        loop {
            term = term * q / f128::from(k * k);
            let next = sum + term;
            if next == sum || !next.is_finite() {
                return next;
            }
            (sum, k) = (next, k + 1);
        }
    })
}

pub(crate) fn unwrap(a: &Array, discont: Option<f64>, axis: usize, period: f64) -> Result<Array> {
    // The usual period is the float128 nearest to 2 pi, not the float64 one.
    let period = match period == std::f64::consts::TAU {
        true => f128::from(360i64).to_radians(),
        false => num(period),
    };
    let half = period / f128::from(2i64);
    let discont = discont.map_or(half, num);
    by_rows(a, axis, |row| {
        let mut out = row.to_vec();
        let mut total = ZERO;
        for i in 1..row.len() {
            let step = row[i] - row[i - 1];
            let mut back = (step + half).div_mod(period).1 - half;
            if back == -half && step > ZERO {
                back = half;
            }
            if step.abs() >= discont {
                total = total + (back - step);
            }
            out[i] = row[i] + total;
        }
        out
    })
}

/// `numpy.gradient` along one axis; `n` is at least `edge_order + 1`.
pub(crate) fn gradient(f: &Array, sp: &Spacing, axis: usize, edge_order: usize) -> Result<Array> {
    let n = f.shape()[axis];
    let steps: Vec<f128> = match sp {
        Spacing::Uniform(h) => vec![num(*h); n - 1],
        Spacing::Coords(x) if x.len() == n => x.windows(2).map(|w| num(w[1]) - num(w[0])).collect(),
        Spacing::Coords(_) => {
            return Err(Error::value(
                "when 1d, distances must match the length of the corresponding dimension",
            ));
        }
    };
    let two = f128::from(2i64);
    by_rows(f, axis, |y| {
        let slope = |i: usize| (y[i + 1] - y[i]) / steps[i];
        // The derivative of the parabola through three points: at its middle and at its ends.
        let middle = |i: usize| {
            let (a, b) = (steps[i - 1], steps[i]);
            match a == b {
                true => (y[i + 1] - y[i - 1]) / (two * a),
                false => (slope(i - 1) * b + slope(i) * a) / (a + b),
            }
        };
        let bend = |i: usize| (slope(i + 1) - slope(i)) / (steps[i] + steps[i + 1]);
        let mut out = Vec::with_capacity(n);
        out.push(match edge_order {
            1 => slope(0),
            _ => slope(0) - bend(0) * steps[0],
        });
        out.extend((1..n - 1).map(middle));
        out.push(match edge_order {
            1 => slope(n - 2),
            _ => slope(n - 2) + bend(n - 3) * steps[n - 2],
        });
        out
    })
}

/// `numpy.trapezoid`.
pub(crate) fn trapezoid(y: &Array, x: Option<&Array>, dx: f64, axis: usize) -> Result<Array> {
    let n = y.shape()[axis];
    let len = n.saturating_sub(1);
    let ends = |a: &Array, axis: usize| -> Result<[Array; 2]> {
        let len = a.shape()[axis].saturating_sub(1);
        Ok([
            a.slice(axis, 1.min(a.shape()[axis]), 1, len)?,
            a.slice(axis, 0, 1, len)?,
        ])
    };
    let [hi, lo] = ends(y, axis)?;
    let sum = binary(Ufunc::Add, &hi, &lo)?;
    let area = match x {
        None => map(&sum, |s| num(dx) * s / f128::from(2i64))?,
        Some(x) if x.ndim() == 1 => {
            if x.len() != n {
                return Err(Error::ShapeMismatch);
            }
            let [hi, lo] = ends(x, 0)?;
            let mut shape = vec![1; y.ndim()];
            shape[axis] = len;
            let d = binary(Ufunc::Subtract, &hi, &lo)?;
            let d = d.reshape(&shape).ok_or(Error::ShapeMismatch)?;
            map(&binary(Ufunc::Multiply, &d, &sum)?, |s| {
                s / f128::from(2i64)
            })?
        }
        Some(x) => {
            let [hi, lo] = ends(&x.broadcast_to(y.shape())?, axis)?;
            let d = binary(Ufunc::Subtract, &hi, &lo)?;
            map(&binary(Ufunc::Multiply, &d, &sum)?, |s| {
                s / f128::from(2i64)
            })?
        }
    };
    sum_of(&area, Some(&[axis as isize]), false)
}

fn sum_of(a: &Array, axes: Option<&[isize]>, keepdims: bool) -> Result<Array> {
    let opts = ReduceOptions {
        keepdims,
        ..Default::default()
    };
    reduce_with(&cast(a, DType::F128)?, Reduction::Sum, axes, opts)
}

/// `numpy.convolve` (`flip`) and `numpy.correlate` of sequences that are not empty.
pub(crate) fn convolve(a: &Array, v: &Array, mode: ConvolveMode, flip: bool) -> Result<Array> {
    let mut a = values(&cast(a, DType::F128)?)?;
    let mut v = values(&cast(v, DType::F128)?)?;
    if flip {
        if v.len() > a.len() {
            std::mem::swap(&mut a, &mut v);
        }
        v.reverse();
    }
    let (n, m) = (a.len(), v.len());
    let start = match mode {
        ConvolveMode::Full => 0,
        ConvolveMode::Same if n >= m => (m - 1) / 2,
        ConvolveMode::Same => n / 2,
        ConvolveMode::Valid => n.min(m) - 1,
    };
    let at = |k: usize| {
        let window = (k + 1).saturating_sub(m)..n.min(k + 1);
        window.fold(ZERO, |s, i| s + a[i] * v[m - 1 + i - k])
    };
    let len = crate::kernels::extra::correlate_len(n, m, mode);
    Array::from_vec((start..start + len).map(at).collect(), &[len])
}

/// The nan-functions of [`crate::reduce::nan_reduce`].
pub(crate) fn nan_reduce(
    a: &Array,
    what: NanOp,
    axes: Option<&[isize]>,
    keepdims: bool,
    ddof: f64,
) -> Result<Array> {
    let there = a.map_unary::<f128, RawBool>(|x| RawBool::from(!x.is_nan()))?;
    let reduction = match what {
        NanOp::Sum => Reduction::Sum,
        NanOp::Prod => Reduction::Prod,
        NanOp::Min => Reduction::Fmin,
        NanOp::Max => Reduction::Fmax,
        NanOp::Mean => Reduction::Mean,
        NanOp::Var => Reduction::Var,
        NanOp::Std => Reduction::Std,
        NanOp::Ptp => {
            let of = |r| {
                let opts = ReduceOptions {
                    keepdims,
                    ..Default::default()
                };
                reduce_with(a, r, axes, opts)
            };
            return binary(Ufunc::Subtract, &of(Reduction::Max)?, &of(Reduction::Min)?);
        }
    };
    let skip = !matches!(what, NanOp::Min | NanOp::Max);
    let opts = ReduceOptions {
        keepdims,
        ddof,
        where_: skip.then_some(&there),
        ..Default::default()
    };
    let r = reduce_with(a, reduction, axes, opts)?;
    if matches!(what, NanOp::Sum | NanOp::Prod) {
        return Ok(r);
    }
    // Too few numbers for the statistic: NaN, and NumPy's warning.
    let found = sum_of(&there, axes, keepdims)?;
    let least = match what {
        NanOp::Var | NanOp::Std => num(ddof.max(0.0)),
        _ => ZERO,
    };
    let mut empty = false;
    found.for_each_strided::<f128>(|n| empty |= n <= least)?;
    if empty {
        report(FpFlags::INVALID, what.ufunc_name())?;
    }
    r.map_binary::<f128, f128, f128>(&found, |r, n| if n <= least { f128::NAN } else { r })
}

/// `numpy.average` with weights that broadcast over `a`: it and the sum of the weights.
pub(crate) fn average(
    a: &Array,
    weights: &Array,
    axes: Option<&[isize]>,
    keepdims: bool,
) -> Result<(Array, Array)> {
    let w = cast(weights, DType::F128)?.broadcast_to(a.shape())?;
    let total = sum_of(&w, axes, keepdims)?;
    let mut zero = false;
    total.for_each_strided::<f128>(|w| zero |= w.is_zero())?;
    if zero {
        return Err(Error::InvalidValue);
    }
    let sum = sum_of(&binary(Ufunc::Multiply, a, &w)?, axes, keepdims)?;
    Ok((binary(Ufunc::TrueDivide, &sum, &total)?, total))
}

fn sorted(row: &[f128], ignore_nan: bool) -> Option<Vec<f128>> {
    let mut v: Vec<f128> = row.iter().copied().filter(|x| !x.is_nan()).collect();
    if v.is_empty() || !ignore_nan && v.len() < row.len() {
        return None;
    }
    v.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    Some(v)
}

/// `numpy.nanargmax` (`largest`) and `numpy.nanargmin`.
pub(crate) fn nan_arg(
    a: &Array,
    axis: Option<isize>,
    keepdims: bool,
    largest: bool,
) -> Result<Array> {
    let none = a.map_unary::<f128, RawBool>(|x| RawBool::from(x.is_nan()))?;
    let axis = axis.as_ref().map(std::slice::from_ref);
    let opts = || ReduceOptions {
        keepdims,
        ..Default::default()
    };
    let all_nan = reduce_with(&none, Reduction::All, axis, opts())?;
    if a.is_empty()
        || all_nan
            .to_vec::<RawBool>()
            .is_some_and(|v| v.contains(&true.into()))
    {
        return Err(Error::Empty);
    }
    let (worst, what) = match largest {
        true => (-f128::INFINITY, Reduction::Argmax),
        false => (f128::INFINITY, Reduction::Argmin),
    };
    // Where the numbers are all the worst there is, a NaN before them is not the answer.
    let filled = map(a, |x| if x.is_nan() { worst } else { x })?;
    reduce_with(&filled, what, axis, opts())
}

/// `numpy.bartlett` and the other windows, by NumPy's formulas.
pub(crate) fn window(w: Window, m: usize) -> Result<Array> {
    crate::memory::fits::<f128>(m)?;
    let one = f128::from(1i64);
    if m < 2 {
        return Array::from_vec(vec![one; m], &[m]);
    }
    let (last, pi) = (count(m - 1), (-one).acos());
    // From -1 to 1.
    let x = (0..m).map(|i| f128::from(2 * i as i64 - (m as i64 - 1)) / last);
    let cosine = |x: f128| (pi * x).cos();
    let x: Vec<f128> = match w {
        Window::Bartlett => x.map(|x| one - x.abs()).collect(),
        Window::Blackman => x
            .map(|x| num(0.42) + num(0.5) * cosine(x) + num(0.08) * cosine(x + x))
            .collect(),
        Window::Hamming => x.map(|x| num(0.54) + num(0.46) * cosine(x)).collect(),
        Window::Hanning => x.map(|x| num(0.5) + num(0.5) * cosine(x)).collect(),
        Window::Kaiser(beta) => {
            let beta = num(beta);
            let x = x.map(|x| beta * (one - x * x).sqrt()).collect();
            let whole = values(&i0(&Array::from_vec(vec![beta], &[])?)?)?[0];
            return map(&i0(&Array::from_vec(x, &[m])?)?, |v| v / whole);
        }
    };
    Array::from_vec(x, &[m])
}

/// `numpy.angle` of real numbers: 0 or pi.
pub(crate) fn angle(a: &Array, deg: bool) -> Result<Array> {
    map(a, |x| {
        let angle = ZERO.atan2(x);
        if deg { angle.to_degrees() } else { angle }
    })
}

/// `numpy.histogram_bin_edges` for `float128` samples or edges.
pub(crate) fn bin_edges(a: &Array, bins: Bins<'_>, range: Option<(f64, f64)>) -> Result<Array> {
    // The other floats' edges for the checks, and for the number of bins.
    let near = cast(a, DType::F64)?;
    if let Bins::Array(e) = bins {
        let e64 = cast(e, DType::F64)?;
        crate::math_fn::histogram_bin_edges(&near, Bins::Array(&e64), range)?;
        return e.try_copy(Order::C);
    }
    let edges = crate::math_fn::histogram_bin_edges(&near, bins, range)?;
    if matches!(bins, Bins::Edges(_)) {
        return Ok(edges);
    }
    let (low, high) = match range {
        Some((low, high)) => (num(low), num(high)),
        None if a.is_empty() => (ZERO, f128::from(1i64)),
        None => {
            let of = |r| {
                values(&cast(
                    &reduce_with(a, r, None, Default::default())?,
                    DType::F128,
                )?)
            };
            (of(Reduction::Min)?[0], of(Reduction::Max)?[0])
        }
    };
    let (low, high) = match low == high {
        true => (low - num(0.5), high + num(0.5)),
        false => (low, high),
    };
    let space = Space {
        num: edges.len(),
        endpoint: true,
        dtype: None,
        axis: 0,
    };
    let end = |x| Array::from_vec(vec![x], &[]);
    Ok(linspace_arrays(&end(low)?, &end(high)?, space)?.0)
}

/// `numpy.histogram` with `float128` among its arrays.
pub(crate) fn histogram(
    a: &Array,
    bins: Bins<'_>,
    range: Option<(f64, f64)>,
    density: bool,
    weights: Option<&Array>,
) -> Result<(Array, Array)> {
    if weights.is_some_and(|w| w.shape() != a.shape()) {
        return Err(Error::value("weights should have the same shape as a."));
    }
    let edges = bin_edges(a, bins, range)?;
    let e = values(&cast(&edges, DType::F128)?)?;
    let n = e.len() - 1;
    let w = match weights {
        Some(w) => Some(values(&cast(w, DType::F128)?)?),
        None => None,
    };
    let mut sums = vec![ZERO; n];
    for (i, x) in values(&cast(a, DType::F128)?)?.into_iter().enumerate() {
        if x >= e[0] && x <= e[n] {
            let bin = e.partition_point(|&e| e <= x) - 1;
            let weight = w.as_ref().map_or(f128::from(1i64), |w| w[i]);
            let sum = &mut sums[bin.min(n - 1)];
            *sum = *sum + weight;
        }
    }
    let hist = Array::from_vec(sums.clone(), &[n])?;
    if !density {
        let dtype = weights.map_or(crate::dtype::INTP, Array::dtype);
        return Ok((cast(&hist, dtype)?, edges));
    }
    let total = sums.iter().fold(ZERO, |s, &x| s + x);
    let shares = sums.iter().zip(e.windows(2));
    let shares = shares.map(|(&s, e)| s / (e[1] - e[0]) / total).collect();
    Ok((Array::from_vec(shares, &[n])?, edges))
}

/// Where the quantile `q` lies in a sorted row of `n`: after that element, by that part of the
/// way to the next. NumPy's "virtual index", as `quantile_at` of the other floats has it.
fn quantile_at(n: usize, q: f128, method: QuantileMethod) -> (usize, f128) {
    use QuantileMethod::*;
    let (n128, one, half) = (count(n), f128::from(1i64), num(0.5));
    let third = one / f128::from(3i64);
    let spread = |a: f128| n128 * q + (a + q * (one - a - a)) - one;
    let at = match method {
        Linear | Lower | Higher | Midpoint | Nearest => (n128 - one) * q,
        InvertedCdf | AveragedInvertedCdf => n128 * q - one,
        ClosestObservation => n128 * q - one - half,
        InterpolatedInvertedCdf => n128 * q + (ZERO + q * (one - ZERO - one)) - one,
        Hazen => spread(half),
        Weibull => spread(ZERO),
        MedianUnbiased => spread(third),
        NormalUnbiased => spread(num(0.375)),
    };
    let low = at.floor();
    let on_low = at == low;
    let element = |i: f128| {
        let i = i.to_i128().unwrap_or(0).clamp(0, n as i128 - 1);
        (i as usize, ZERO)
    };
    match method {
        Lower => element(low),
        Higher => element(at.ceil()),
        Nearest => element(at.rint()),
        InvertedCdf => element(if on_low { low } else { low + one }),
        ClosestObservation => {
            let odd = low.div_mod(f128::from(2i64)).1 == one;
            element(if on_low && odd { low } else { low + one })
        }
        _ if at < ZERO => (0, ZERO),
        _ if at >= n128 - one => (n - 1, ZERO),
        _ => {
            let part = match method {
                Midpoint if on_low => ZERO,
                Midpoint => half,
                AveragedInvertedCdf if on_low => half,
                AveragedInvertedCdf => one,
                _ => at - low,
            };
            (element(low).0, part)
        }
    }
}

/// `numpy.quantile` and the like without weights, `numpy.median` as the quantile 1/2.
pub(crate) fn quantile(
    a: &Array,
    q: &Array,
    axes: Option<&[isize]>,
    opts: QuantileOptions<'_>,
) -> Result<Array> {
    if q.dtype().is_complex() || q.ndim() > 2 {
        return Err(Error::InvalidValue);
    }
    if opts.weights.is_some() {
        // The one method with weights gives an element, so their ranks do as well.
        let v = values(&a.ravel(Order::C)?)?;
        let ranks = crate::element::ranks(&[a])?.remove(0).ravel(Order::C)?;
        let ranks = ranks.to_vec::<u64>().ok_or(Error::InvalidValue)?;
        let of: std::collections::HashMap<u64, f128> =
            ranks.iter().copied().zip(v.iter().copied()).collect();
        let near = v.iter().zip(&ranks).map(|(x, &r)| match x.is_nan() {
            true => f64::NAN,
            false => r as f64,
        });
        let near = Array::from_vec(near.collect(), a.shape())?;
        let found = quantile_with(&near, &q.astype(DType::F64)?, axes, opts)?;
        return found.map_unary::<f64, f128>(|r| match r.is_nan() {
            true => f128::NAN,
            false => of[&(r as u64)],
        });
    }
    let mut qs = values(&cast(q, DType::F128)?)?;
    let one = f128::from(1i64);
    if opts.percent {
        qs.iter_mut().for_each(|q| *q = *q / f128::from(100i64));
    }
    if !qs.iter().all(|&q| q >= ZERO && q <= one) {
        return Err(Error::InvalidValue);
    }
    let a = cast(a, DType::F128)?;
    let reduced = reduced_axes(axes, a.ndim())?;
    let rest = reduced_shape(&a, &reduced, opts.keepdims);
    let shape: Vec<usize> = q.shape().iter().copied().chain(rest).collect();
    let rows = lanes_last(&a, &reduced)?;
    let n = rows.shape()[rows.ndim() - 1];
    let total: usize = shape.iter().product();
    if total == 0 {
        return Array::zeros(DType::F128, &shape, Order::C);
    }
    let outer = total / qs.len();
    let mut out = vec![f128::NAN; total];
    let mut empty = n == 0;
    if n > 0 {
        for (i, row) in values(&rows)?.chunks_exact(n).enumerate() {
            let Some(v) = sorted(row, opts.ignore_nan) else {
                empty |= opts.ignore_nan;
                continue;
            };
            for (k, &q) in qs.iter().enumerate() {
                let (at, part) = quantile_at(v.len(), q, opts.method);
                let (x, y) = (v[at], v[(at + 1).min(v.len() - 1)]);
                out[k * outer + i] = if part.is_zero() || x == y {
                    x
                } else if part >= num(0.5) {
                    y - (y - x) * (one - part)
                } else {
                    x + (y - x) * part
                };
            }
        }
    }
    if empty {
        report(FpFlags::INVALID, "nanquantile")?;
    }
    Array::from_vec(out, &shape)
}

/// `numpy.linalg.vector_norm`.
pub(crate) fn vector_norm(
    x: &Array,
    axes: Option<&[isize]>,
    keepdims: bool,
    ord: f64,
) -> Result<Array> {
    let x = map(x, f128::abs)?;
    let of = |a: &Array, what| {
        let opts = ReduceOptions {
            keepdims,
            initial: (what == Reduction::Max).then_some(Scalar::F64(0.0)),
            ..Default::default()
        };
        reduce_with(a, what, axes, opts)
    };
    if ord == 2.0 {
        map(&of(&map(&x, |v| v * v)?, Reduction::Sum)?, f128::sqrt)
    } else if ord == 1.0 {
        of(&x, Reduction::Sum)
    } else if ord == 0.0 {
        let one = f128::from(1i64);
        of(
            &map(&x, |v| if v.is_zero() { ZERO } else { one })?,
            Reduction::Sum,
        )
    } else if ord == f64::INFINITY {
        of(&x, Reduction::Max)
    } else if ord == f64::NEG_INFINITY {
        of(&x, Reduction::Min)
    } else {
        let p = num(ord);
        let sum = of(&map(&x, |v| v.powf(p))?, Reduction::Sum)?;
        map(&sum, |s| s.powf(f128::from(1i64) / p))
    }
}

/// `numpy.linalg.matrix_norm` over the last two axes, for the norms without singular values.
pub(crate) fn matrix_norm(x: &Array, ord: MatrixNormOrd, keepdims: bool) -> Result<Array> {
    use MatrixNormOrd::*;
    let of = |a: &Array, axis: isize, ord: f64| vector_norm(a, Some(&[axis]), true, ord);
    let r = match ord {
        Fro => vector_norm(x, Some(&[-2, -1]), true, 2.0)?,
        P1 => of(&of(x, -2, 1.0)?, -1, f64::INFINITY)?,
        Neg1 => of(&of(x, -2, 1.0)?, -1, f64::NEG_INFINITY)?,
        Inf => of(&of(x, -1, 1.0)?, -2, f64::INFINITY)?,
        NegInf => of(&of(x, -1, 1.0)?, -2, f64::NEG_INFINITY)?,
        P2 | Neg2 | Nuc => {
            return Err(Error::dtype("array type float128 is unsupported in linalg"));
        }
    };
    if keepdims {
        return Ok(r);
    }
    let outer = &x.shape()[..x.ndim() - 2];
    r.reshape(outer).ok_or(Error::ShapeMismatch)
}

/// `numpy.cumprod`, `numpy.nancumsum` and the like, of an array that has `axis`.
pub(crate) fn cumulate(
    a: &Array,
    axis: usize,
    multiply: bool,
    include_initial: bool,
    skip_nan: bool,
) -> Result<Array> {
    let one = f128::from(1i64);
    let neutral = if multiply { one } else { ZERO };
    by_rows(a, axis, |row| {
        let mut total = neutral;
        let mut out = Vec::with_capacity(row.len() + 1);
        if include_initial {
            out.push(neutral);
        }
        for (i, &x) in row.iter().enumerate() {
            let x = if skip_nan && x.is_nan() { neutral } else { x };
            total = match (i, multiply) {
                (0, _) => x,
                (_, true) => total * x,
                (_, false) => total + x,
            };
            out.push(total);
        }
        out
    })
}

/// The axis of a cumulative function and the array that has it: `a`, or `a` in one row.
pub(crate) fn along(a: &Array, axis: Option<isize>) -> Result<(Array, usize)> {
    match axis {
        Some(axis) => Ok((a.clone(), resolve_axis(axis, a.ndim())?)),
        None => Ok((a.ravel(Order::C)?, 0)),
    }
}

/// The rows of variables of `numpy.cov`, and their number.
fn variables(a: &Array, rowvar: bool) -> Result<(Vec<f128>, usize)> {
    let a = cast(a, DType::F128)?;
    let a = if !rowvar && a.ndim() == 2 { a.t() } else { a };
    let rows = if a.ndim() == 2 { a.shape()[0] } else { 1 };
    Ok((values(&a)?, rows))
}

/// `numpy.cov` of `float128` data.
pub(crate) fn cov(
    m: &Array,
    y: Option<&Array>,
    rowvar: bool,
    ddof: isize,
    fweights: Option<&[f64]>,
    aweights: Option<&[f64]>,
) -> Result<Array> {
    for (x, name) in [(Some(m), "m"), (y, "y")] {
        if x.is_some_and(|x| x.ndim() > 2) {
            return Err(Error::Value(format!("{name} has more than 2 dimensions")));
        }
    }
    let (mut data, mut rows) = variables(m, rowvar)?;
    if rows == 0 {
        return Array::zeros(DType::F128, &[0, 0], Order::C);
    }
    let obs = data.len() / rows;
    if let Some(y) = y {
        let (more, more_rows) = variables(y, rowvar)?;
        if more.len() != obs * more_rows {
            return Err(Error::ShapeMismatch);
        }
        data.extend(more);
        rows += more_rows;
    }
    if [fweights, aweights]
        .iter()
        .flatten()
        .any(|w| w.len() != obs)
    {
        return Err(Error::ShapeMismatch);
    }
    let sum = |v: &mut dyn Iterator<Item = f128>| v.fold(ZERO, |s, x| s + x);
    let one = f128::from(1i64);
    let weight = |w: Option<&[f64]>, i: usize| w.map_or(one, |w| num(w[i]));
    let w: Vec<f128> = (0..obs)
        .map(|i| weight(fweights, i) * weight(aweights, i))
        .collect();
    let total = sum(&mut w.iter().copied());
    let ddof = f128::from(ddof as i64);
    let lost = match aweights {
        Some(a) => sum(&mut w.iter().zip(a).map(|(&w, &a)| w * num(a))) / total,
        None => one,
    };
    let fact = total - if ddof.is_zero() { ZERO } else { ddof * lost };
    // No degrees of freedom: infinity or NaN, as NumPy's division by 0.
    let fact = if fact > ZERO { fact } else { ZERO };
    if fact.is_zero() {
        report(FpFlags::DIVIDE, "divide")?;
    }
    for row in data.chunks_mut(obs.max(1)) {
        let mean = sum(&mut row.iter().zip(&w).map(|(&x, &w)| x * w)) / total;
        row.iter_mut().for_each(|x| *x = *x - mean);
    }
    let row = |i: usize| &data[i * obs..(i + 1) * obs];
    let mut out = Vec::with_capacity(rows * rows);
    for i in 0..rows {
        for j in 0..rows {
            let terms = row(i).iter().zip(row(j)).zip(&w);
            out.push(sum(&mut terms.map(|((&x, &y), &w)| x * y * w)) / fact);
        }
    }
    let shape: &[usize] = if rows == 1 { &[] } else { &[rows, rows] };
    Array::from_vec(out, shape)
}

/// `numpy.corrcoef` of `float128` data.
pub(crate) fn corrcoef(x: &Array, y: Option<&Array>, rowvar: bool) -> Result<Array> {
    let c = cov(x, y, rowvar, 1, None, None)?;
    let n = if c.ndim() == 0 { 1 } else { c.shape()[0] };
    let v = values(&c)?;
    let one = f128::from(1i64);
    let out = (0..n * n).map(|k| {
        let (i, j) = (k / n, k % n);
        let r = v[k] / (v[i * n + i].sqrt() * v[j * n + j].sqrt());
        match r.abs() > one {
            true => one.copysign(r),
            false => r,
        }
    });
    Array::from_vec(out.collect(), c.shape())
}

/// `numpy.polyval` with `float128` coefficients or points.
pub(crate) fn polyval(p: &Array, x: &Array) -> Result<Array> {
    if p.ndim() > 1 {
        return Err(Error::ShapeMismatch);
    }
    let p = values(&cast(p, DType::F128)?)?;
    map(x, |x| p.iter().fold(ZERO, |y, &c| y * x + c))
}

/// The elements of `x` and `y`, broadcast together, for which `test` does not hold.
pub(crate) fn failing(
    x: &Array,
    y: &Array,
    test: impl Fn(f128, f128) -> bool,
) -> Result<Vec<usize>> {
    let shape = if x.ndim() == 0 { y.shape() } else { x.shape() };
    let x = values(&cast(x, DType::F128)?.broadcast_to(shape)?)?;
    let y = values(&cast(y, DType::F128)?.broadcast_to(shape)?)?;
    let pairs = x.into_iter().zip(y).enumerate();
    Ok(pairs
        .filter(|&(_, (x, y))| !test(x, y))
        .map(|(i, _)| i)
        .collect())
}
