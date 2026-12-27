//! Pure-Rust Discrete Fourier Transforms, frequency grids, and spectrum shifts on [`Array`].
//!
//! Implements all 18 `numpy.fft` functions (`fft`, `ifft`, `fft2`, `ifft2`, `fftn`, `ifftn`,
//! `rfft`, `irfft`, `rfft2`, `irfft2`, `rfftn`, `irfftn`, `hfft`, `ihfft`, `fftfreq`, `rfftfreq`,
//! `fftshift`, `ifftshift`).

#![forbid(unsafe_code)]

use crate::array::ArrayMut;
use crate::complex::{Complex, alloc_k_order_like, cast_real_to_float, complex_dtype, real_dtype};
use crate::kernels::complex::ComplexFloat;
pub use crate::kernels::fft::Norm;
use crate::kernels::fft::{IrfftPlan, Plan1d, RfftPlan, fill_hermitian_buf};
use crate::{Array, CopyOrder, DType, Error, Item, Result, resolve_axis};

/// Options for 1-D FFT functions (`n`, `axis`, `norm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FftOptions {
    pub n: Option<usize>,
    pub axis: isize,
    pub norm: Norm,
}

impl Default for FftOptions {
    fn default() -> Self {
        Self {
            n: None,
            axis: -1,
            norm: Norm::Backward,
        }
    }
}

/// Options for 2-D and N-D FFT functions (`s`, `axes`, `norm`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FftnOptions<'a> {
    pub s: Option<&'a [usize]>,
    pub axes: Option<&'a [isize]>,
    pub norm: Norm,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FftKind {
    Fft,
    Ifft,
    Rfft,
    Irfft,
}

/// Normalizes FFT inputs: keeps `C64`, `C128`, `F32`, `F64`; promotes other numeric types to `F64`.
fn fft_input(a: &Array) -> Result<Array> {
    match a.dtype() {
        DType::C64 | DType::C128 | DType::F32 | DType::F64 => Ok(a.clone()),
        d @ crate::dtype::not_numeric!() => Err(Error::UnsupportedDType {
            op: "fft",
            dtype: d,
        }),
        _ => cast_real_to_float::<f64>(a),
    }
}

fn resolve_nd_axes_and_s(
    in_shape: &[usize],
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    is_2d: bool,
    invreal: bool,
) -> Result<(Vec<usize>, Vec<usize>)> {
    let ndim = in_shape.len();
    let axes_resolved: Vec<usize> = match axes {
        Some(ax_list) => ax_list
            .iter()
            .map(|&ax| resolve_axis(ax, ndim))
            .collect::<Result<Vec<_>>>()?,
        None => match s {
            Some(s_list) => {
                if s_list.len() > ndim {
                    return Err(Error::ShapeMismatch);
                }
                (ndim - s_list.len()..ndim).collect()
            }
            None if is_2d => vec![resolve_axis(-2, ndim)?, resolve_axis(-1, ndim)?],
            None => (0..ndim).collect(),
        },
    };
    let mut s_resolved: Vec<usize> = match s {
        Some(s_list) => {
            if s_list.len() != axes_resolved.len() {
                return Err(Error::ShapeMismatch);
            }
            s_list.to_vec()
        }
        None => axes_resolved.iter().map(|&ax| in_shape[ax]).collect(),
    };
    if invreal
        && s.is_none()
        && let Some(last) = s_resolved.last_mut()
    {
        *last = last.saturating_sub(1) * 2;
    }
    if s_resolved.contains(&0) {
        return Err(no_points());
    }
    Ok((s_resolved, axes_resolved))
}

/// Work of one FFT lane of length `n`, for the size of the pieces run in parallel.
fn lane_work(n: usize) -> usize {
    n * (n.ilog2() as usize + 1)
}

/// Out of `fft_input` comes only a float or complex dtype; anything else is a bug upstream.
fn complex_of(dt: DType) -> Result<DType> {
    complex_dtype(dt).ok_or(Error::InvalidValue)
}

fn real_of(dt: DType) -> Result<DType> {
    real_dtype(dt).ok_or(Error::InvalidValue)
}

/// Complex lanes of `x` into complex lanes of `n` in `out`.
fn c2c_lanes<T>(
    x: &Array,
    out: &Array,
    ax: usize,
    n: usize,
    inverse: bool,
    norm: Norm,
) -> Result<()>
where
    T: ComplexFloat + Item,
    Complex<T>: Item,
{
    let plan = Plan1d::<T>::get(n, inverse);
    let scale = norm.scale::<T>(n, inverse);
    x.zip_lanes_into::<Complex<T>, Complex<T>, _>(
        ArrayMut::alias(out),
        ax,
        lane_work(n),
        || vec![Complex::<T>::zero(); plan.scratch_len()],
        |scratch, src, dst| {
            let len = src.len().min(n);
            dst[..len].copy_from_slice(&src[..len]);
            dst[len..].fill(Complex::zero());
            plan.execute(dst, scratch, scale);
        },
    )
}

/// Real lanes of `x` into the `n / 2 + 1` complex lanes of `rfft` (`ihfft` when `conj_out`), or into
/// all `n` of `fft`, whose other half has their conjugates.
fn rfft_lanes<T>(
    x: &Array,
    out: &Array,
    ax: usize,
    n: usize,
    norm: Norm,
    conj_out: bool,
) -> Result<()>
where
    T: ComplexFloat + Item,
    Complex<T>: Item,
{
    let plan = RfftPlan::<T>::get(n);
    let half = n / 2 + 1;
    let scale = norm.scale::<T>(n, false);
    let buf_len = if n > 1 && n.is_multiple_of(2) {
        n / 2
    } else {
        n
    };
    x.zip_lanes_into::<T, Complex<T>, _>(
        ArrayMut::alias(out),
        ax,
        lane_work(n),
        || {
            (
                vec![T::ZERO; n],
                vec![Complex::<T>::zero(); buf_len],
                vec![Complex::<T>::zero(); plan.inner.scratch_len()],
            )
        },
        |(real, buf, scratch), src, dst| {
            let len = src.len().min(n);
            real[..len].copy_from_slice(&src[..len]);
            real[len..].fill(T::ZERO);
            plan.execute_into(real, &mut dst[..half], buf, scratch, scale, conj_out);
            let (low, high) = dst.split_at_mut(half);
            for (d, z) in high.iter_mut().rev().zip(&low[1..]) {
                *d = z.conj();
            }
        },
    )
}

/// Hermitian lanes of `x` (complex, or real through `to_complex`) into real lanes of `n`.
fn irfft_lanes<T, R>(
    x: &Array,
    out: &Array,
    ax: usize,
    n: usize,
    norm: Norm,
    conj_in: bool,
    to_complex: impl Fn(R) -> Complex<T> + Sync,
) -> Result<()>
where
    T: ComplexFloat + Item,
    Complex<T>: Item,
    R: Item,
{
    let plan = IrfftPlan::<T>::get(n);
    let scale = norm.scale::<T>(n, true);
    x.zip_lanes_into::<R, T, _>(
        ArrayMut::alias(out),
        ax,
        lane_work(n),
        || {
            (
                vec![Complex::<T>::zero(); plan.buf_len()],
                vec![Complex::<T>::zero(); plan.inner.scratch_len()],
            )
        },
        |(buf, scratch), src, dst| {
            if plan.takes_half() {
                // The half `X_0 ..= X_{n/2}`, cut or padded, both ends real.
                let half = n / 2;
                buf.fill(Complex::zero());
                for (k, slot) in buf.iter_mut().enumerate().take(src.len()) {
                    let v = to_complex(src[k]);
                    *slot = if conj_in { v.conj() } else { v };
                }
                buf[0].im = T::ZERO;
                buf[half].im = T::ZERO;
            } else {
                fill_hermitian_buf(buf, n, src.len(), conj_in, |k| to_complex(src[k]));
            }
            plan.execute(buf, dst, scratch, scale);
        },
    )
}

fn fft_1d_impl(
    a: &Array,
    n: Option<usize>,
    axis: isize,
    inverse: bool,
    norm: Norm,
) -> Result<Array> {
    a.dtype().number("fft")?;
    let ax = resolve_axis(axis, a.ndim())?;
    let n = n.unwrap_or(a.shape()[ax]);
    if n == 0 {
        return Err(no_points());
    }
    let x = fft_input(a)?;
    let mut out_shape = a.shape().to_vec();
    out_shape[ax] = n;
    let out = alloc_k_order_like(a, complex_of(x.dtype())?, &out_shape)?;
    if out.is_empty() || a.is_empty() {
        return Ok(out);
    }
    let real_norm = if inverse { norm.swap() } else { norm };
    match x.dtype() {
        DType::C64 => c2c_lanes::<f32>(&x, &out, ax, n, inverse, norm)?,
        DType::C128 => c2c_lanes::<f64>(&x, &out, ax, n, inverse, norm)?,
        // The inverse of real numbers is the conjugate of their transform.
        DType::F32 => rfft_lanes::<f32>(&x, &out, ax, n, real_norm, inverse)?,
        DType::F64 => rfft_lanes::<f64>(&x, &out, ax, n, real_norm, inverse)?,
        _ => return Err(Error::InvalidValue),
    }
    Ok(out)
}

fn rfft_1d_impl(
    a: &Array,
    n: Option<usize>,
    axis: isize,
    norm: Norm,
    hermitian: bool,
) -> Result<Array> {
    if !a.dtype().is_numeric() || a.dtype().is_complex() {
        return Err(Error::InvalidValue);
    }
    let ax = resolve_axis(axis, a.ndim())?;
    let n = n.unwrap_or(a.shape()[ax]);
    if n == 0 {
        return Err(no_points());
    }
    let norm = if hermitian { norm.swap() } else { norm };
    let x = fft_input(a)?;
    let mut out_shape = a.shape().to_vec();
    out_shape[ax] = n / 2 + 1;
    let out = alloc_k_order_like(a, complex_of(x.dtype())?, &out_shape)?;
    if out.is_empty() || a.is_empty() {
        return Ok(out);
    }
    match x.dtype() {
        DType::F32 => rfft_lanes::<f32>(&x, &out, ax, n, norm, hermitian)?,
        DType::F64 => rfft_lanes::<f64>(&x, &out, ax, n, norm, hermitian)?,
        _ => return Err(Error::InvalidValue),
    }
    Ok(out)
}

fn irfft_1d_impl(
    a: &Array,
    n: Option<usize>,
    axis: isize,
    norm: Norm,
    hermitian: bool,
) -> Result<Array> {
    a.dtype().number("irfft")?;
    let ax = resolve_axis(axis, a.ndim())?;
    if a.shape()[ax] == 0 {
        return Err(no_points());
    }
    let n = n.unwrap_or_else(|| a.shape()[ax].saturating_sub(1) * 2);
    if n == 0 {
        return Err(no_points());
    }
    let norm = if hermitian { norm.swap() } else { norm };
    let x = fft_input(a)?;
    let mut out_shape = a.shape().to_vec();
    out_shape[ax] = n;
    let out = alloc_k_order_like(a, real_of(complex_of(x.dtype())?)?, &out_shape)?;
    if out.is_empty() || a.is_empty() {
        return Ok(out);
    }
    let h = hermitian;
    match x.dtype() {
        DType::C64 => irfft_lanes::<f32, Complex<f32>>(&x, &out, ax, n, norm, h, |z| z)?,
        DType::C128 => irfft_lanes::<f64, Complex<f64>>(&x, &out, ax, n, norm, h, |z| z)?,
        DType::F32 => irfft_lanes(&x, &out, ax, n, norm, h, |r: f32| Complex::new(r, 0.0))?,
        DType::F64 => irfft_lanes(&x, &out, ax, n, norm, h, |r: f64| Complex::new(r, 0.0))?,
        _ => return Err(Error::InvalidValue),
    }
    Ok(out)
}

/// N-D transforms as 1-D passes, in the order of NumPy's `_raw_fftnd`, `rfftn` and `irfftn`.
fn fftn_impl(
    a: &Array,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    is_2d: bool,
    kind: FftKind,
    norm: Norm,
) -> Result<Array> {
    a.dtype().number("fftn")?;
    if kind == FftKind::Rfft && a.dtype().is_complex() {
        return Err(Error::InvalidValue);
    }
    let invreal = kind == FftKind::Irfft;
    let (s_res, axes_res) = resolve_nd_axes_and_s(a.shape(), s, axes, is_2d, invreal)?;
    let Some((&last_ax, axes_rest)) = axes_res.split_last() else {
        return match kind {
            FftKind::Fft | FftKind::Ifft => Ok(fft_input(a)?.try_copy_with(CopyOrder::K)?),
            FftKind::Rfft | FftKind::Irfft => Err(Error::InvalidValue),
        };
    };
    if invreal && axes_res.iter().any(|&ax| a.shape()[ax] == 0) {
        return Err(Error::InvalidValue);
    }
    let (&last_n, s_rest) = s_res.split_last().ok_or(Error::InvalidValue)?;
    let pairs = axes_rest
        .iter()
        .zip(s_rest)
        .map(|(&ax, &n)| (ax as isize, n));
    match kind {
        FftKind::Fft | FftKind::Ifft => {
            let inverse = kind == FftKind::Ifft;
            let mut cur = fft_1d_impl(a, Some(last_n), last_ax as isize, inverse, norm)?;
            for (ax, n) in pairs.rev() {
                cur = fft_1d_impl(&cur, Some(n), ax, inverse, norm)?;
            }
            Ok(cur)
        }
        FftKind::Rfft => {
            let mut cur = rfft_1d_impl(a, Some(last_n), last_ax as isize, norm, false)?;
            for (ax, n) in pairs.rev() {
                cur = fft_1d_impl(&cur, Some(n), ax, false, norm)?;
            }
            Ok(cur)
        }
        FftKind::Irfft => {
            let mut cur = a.clone();
            for (ax, n) in pairs {
                cur = fft_1d_impl(&cur, Some(n), ax, true, norm)?;
            }
            irfft_1d_impl(&cur, Some(last_n), last_ax as isize, norm, false)
        }
    }
}

/// `numpy.fft.fft`: 1-D discrete Fourier transform.
pub fn fft(a: &Array, n: Option<usize>, axis: isize, norm: Norm) -> Result<Array> {
    fft_1d_impl(a, n, axis, false, norm)
}

/// `numpy.fft.ifft`: 1-D inverse discrete Fourier transform.
pub fn ifft(a: &Array, n: Option<usize>, axis: isize, norm: Norm) -> Result<Array> {
    fft_1d_impl(a, n, axis, true, norm)
}

/// `numpy.fft.rfft`: 1-D discrete Fourier transform of a real array.
pub fn rfft(a: &Array, n: Option<usize>, axis: isize, norm: Norm) -> Result<Array> {
    rfft_1d_impl(a, n, axis, norm, false)
}

/// `numpy.fft.irfft`: 1-D inverse discrete Fourier transform of a real signal.
pub fn irfft(a: &Array, n: Option<usize>, axis: isize, norm: Norm) -> Result<Array> {
    irfft_1d_impl(a, n, axis, norm, false)
}

/// `numpy.fft.hfft`: 1-D FFT of a signal with Hermitian symmetry, returning real output.
pub fn hfft(a: &Array, n: Option<usize>, axis: isize, norm: Norm) -> Result<Array> {
    irfft_1d_impl(a, n, axis, norm, true)
}

/// `numpy.fft.ihfft`: 1-D inverse FFT of a real signal, returning Hermitian-symmetric spectrum.
pub fn ihfft(a: &Array, n: Option<usize>, axis: isize, norm: Norm) -> Result<Array> {
    rfft_1d_impl(a, n, axis, norm, true)
}

/// `numpy.fft.fft2`: 2-D discrete Fourier transform.
pub fn fft2(a: &Array, s: Option<&[usize]>, axes: Option<&[isize]>, norm: Norm) -> Result<Array> {
    fftn_impl(a, s, axes, true, FftKind::Fft, norm)
}

/// `numpy.fft.ifft2`: 2-D inverse discrete Fourier transform.
pub fn ifft2(a: &Array, s: Option<&[usize]>, axes: Option<&[isize]>, norm: Norm) -> Result<Array> {
    fftn_impl(a, s, axes, true, FftKind::Ifft, norm)
}

/// `numpy.fft.rfft2`: 2-D discrete Fourier transform of a real array.
pub fn rfft2(a: &Array, s: Option<&[usize]>, axes: Option<&[isize]>, norm: Norm) -> Result<Array> {
    fftn_impl(a, s, axes, true, FftKind::Rfft, norm)
}

/// `numpy.fft.irfft2`: 2-D inverse discrete Fourier transform of a real signal.
pub fn irfft2(a: &Array, s: Option<&[usize]>, axes: Option<&[isize]>, norm: Norm) -> Result<Array> {
    fftn_impl(a, s, axes, true, FftKind::Irfft, norm)
}

/// `numpy.fft.fftn`: N-D discrete Fourier transform.
pub fn fftn(a: &Array, s: Option<&[usize]>, axes: Option<&[isize]>, norm: Norm) -> Result<Array> {
    fftn_impl(a, s, axes, false, FftKind::Fft, norm)
}

/// `numpy.fft.ifftn`: N-D inverse discrete Fourier transform.
pub fn ifftn(a: &Array, s: Option<&[usize]>, axes: Option<&[isize]>, norm: Norm) -> Result<Array> {
    fftn_impl(a, s, axes, false, FftKind::Ifft, norm)
}

/// `numpy.fft.rfftn`: N-D discrete Fourier transform of a real array.
pub fn rfftn(a: &Array, s: Option<&[usize]>, axes: Option<&[isize]>, norm: Norm) -> Result<Array> {
    fftn_impl(a, s, axes, false, FftKind::Rfft, norm)
}

/// `numpy.fft.irfftn`: N-D inverse discrete Fourier transform of a real signal.
pub fn irfftn(a: &Array, s: Option<&[usize]>, axes: Option<&[isize]>, norm: Norm) -> Result<Array> {
    fftn_impl(a, s, axes, false, FftKind::Irfft, norm)
}

/// The error for a transform of no points.
fn no_points() -> Error {
    Error::value("Invalid number of FFT data points (0) specified.")
}

/// `numpy.fft.fftfreq(n, d)`: Discrete Fourier Transform sample frequencies.
pub fn fftfreq(n: usize, d: f64) -> Result<Array> {
    crate::memory::fits::<f64>(n)?;
    if n == 0 || !d.is_finite() || d == 0.0 {
        return Err(Error::InvalidValue);
    }
    let val = 1.0 / ((n as f64) * d);
    let mid = (n - 1) / 2 + 1;
    let freqs = (0..n).map(|i| {
        let k = if i < mid {
            i as isize
        } else {
            i as isize - n as isize
        };
        (k as f64) * val
    });
    Array::from_vec(freqs.collect(), &[n])
}

/// `numpy.fft.rfftfreq(n, d)`: Discrete Fourier Transform sample frequencies for `rfft`.
pub fn rfftfreq(n: usize, d: f64) -> Result<Array> {
    if n == 0 || !d.is_finite() || d == 0.0 {
        return Err(Error::InvalidValue);
    }
    crate::memory::fits::<f64>(n / 2 + 1)?;
    let val = 1.0 / ((n as f64) * d);
    let len = n / 2 + 1;
    Array::from_vec((0..len).map(|i| (i as f64) * val).collect(), &[len])
}

/// `numpy.fft.fftshift` is `roll` by half of each axis (`ifftshift`: back).
fn shift_impl(a: &Array, axes: Option<&[isize]>, inverse: bool) -> Result<Array> {
    a.dtype().number("fftshift")?;
    let ndim = a.ndim();
    let resolved_axes: Vec<usize> = match axes {
        Some(ax_list) => ax_list
            .iter()
            .map(|&ax| resolve_axis(ax, ndim))
            .collect::<Result<Vec<_>>>()?,
        None => (0..ndim).collect(),
    };
    if a.is_empty() {
        return Array::alloc_k_order(a.dtype(), a.shape(), &[a]);
    }
    if ndim == 0 || resolved_axes.is_empty() {
        return a.try_copy_with(CopyOrder::K);
    }
    let shifts: Vec<isize> = resolved_axes
        .iter()
        .map(|&ax| {
            let s = (a.shape()[ax] / 2) as isize;
            if inverse { -s } else { s }
        })
        .collect();
    let axes: Vec<isize> = resolved_axes.iter().map(|&ax| ax as isize).collect();
    a.roll(&shifts, Some(&axes))
}

/// `numpy.fft.fftshift`: shifts the zero-frequency component to the center of the spectrum.
pub fn fftshift(a: &Array, axes: Option<&[isize]>) -> Result<Array> {
    shift_impl(a, axes, false)
}

/// `numpy.fft.ifftshift`: inverse of [`fftshift`].
pub fn ifftshift(a: &Array, axes: Option<&[isize]>) -> Result<Array> {
    shift_impl(a, axes, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::complex::{imag, real};
    use crate::{Order, Scalar};

    fn approx_eq(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    fn approx_c(a: Complex<f64>, b: Complex<f64>, tol: f64) -> bool {
        approx_eq(a.re, b.re, tol) && approx_eq(a.im, b.im, tol)
    }

    #[test]
    fn all_1d_transforms_and_norms() {
        for len in [1, 2, 3, 5, 8, 13] {
            let input: Vec<Complex<f64>> = (0..len)
                .map(|i| Complex::new((i as f64) * 0.5 - 1.0, ((i * 3) as f64).sin()))
                .collect();
            let a = Array::from_vec(input.clone(), &[len]).unwrap();
            for norm in [Norm::Backward, Norm::Ortho, Norm::Forward] {
                let f = fft(&a, None, -1, norm).unwrap();
                let inv = ifft(&f, None, -1, norm).unwrap();
                for (&g, &w) in inv.to_vec::<Complex<f64>>().unwrap().iter().zip(&input) {
                    assert!(approx_c(g, w, 1e-11));
                }
            }
        }

        let x = Array::from_vec(vec![1.0f64, 2.0, 3.0], &[3]).unwrap();
        let pad = fft(&x, Some(5), 0, Norm::Backward).unwrap();
        assert_eq!(pad.shape(), &[5]);
        assert!(approx_c(
            pad.to_vec::<Complex<f64>>().unwrap()[0],
            Complex::new(6.0, 0.0),
            1e-12
        ));
        let crop = fft(&x, Some(2), 0, Norm::Backward).unwrap();
        assert_eq!(crop.shape(), &[2]);

        let r = rfft(&x, None, -1, Norm::Backward).unwrap();
        assert_eq!(r.shape(), &[2]);
        let back = irfft(&r, Some(3), -1, Norm::Backward).unwrap();
        for (&g, &w) in back.to_vec::<f64>().unwrap().iter().zip(&[1.0, 2.0, 3.0]) {
            assert!(approx_eq(g, w, 1e-11));
        }

        let sig = Array::from_vec(vec![1.0f64, 2.0, 3.0, 4.0, 5.0], &[5]).unwrap();
        let hs = ihfft(&sig, None, -1, Norm::Ortho).unwrap();
        let rec = hfft(&hs, Some(5), -1, Norm::Ortho).unwrap();
        for (&g, &w) in rec
            .to_vec::<f64>()
            .unwrap()
            .iter()
            .zip(&[1.0, 2.0, 3.0, 4.0, 5.0])
        {
            assert!(approx_eq(g, w, 1e-11));
        }
    }

    #[test]
    fn all_2d_and_nd_transforms_and_trailing_s() {
        let data: Vec<f64> = (0..12).map(|i| (i as f64) * 0.25 - 1.0).collect();
        let a = Array::from_vec(data.clone(), &[3, 4])
            .unwrap()
            .copy(Order::F);
        let f2 = fft2(&a, None, None, Norm::Ortho).unwrap();
        assert!(f2.is_f_contiguous());
        let i2 = ifft2(&f2, None, None, Norm::Ortho).unwrap();
        for (&g, &w) in real(&i2)
            .unwrap()
            .to_vec::<f64>()
            .unwrap()
            .iter()
            .zip(&data)
        {
            assert!(approx_eq(g, w, 1e-11));
        }

        let rf2 = rfft2(&a, None, None, Norm::Backward).unwrap();
        assert_eq!(rf2.shape(), &[3, 3]);
        let irf2 = irfft2(&rf2, Some(&[3, 4]), None, Norm::Backward).unwrap();
        for (&g, &w) in irf2.to_vec::<f64>().unwrap().iter().zip(&data) {
            assert!(approx_eq(g, w, 1e-11));
        }

        // s given with axes=None uses trailing axes!
        let f_tail = fftn(&a, Some(&[5]), None, Norm::Backward).unwrap();
        assert_eq!(f_tail.shape(), &[3, 5]);
        let r_tail = rfftn(&a, Some(&[6]), None, Norm::Backward).unwrap();
        assert_eq!(r_tail.shape(), &[3, 4]);
        let ir_tail = irfftn(&r_tail, Some(&[6]), None, Norm::Backward).unwrap();
        assert_eq!(ir_tail.shape(), &[3, 6]);

        // axes=Some(&[]) returns copy for fftn/ifftn, error for rfftn/irfftn
        let unchanged = fftn(&a, Some(&[]), Some(&[]), Norm::Backward).unwrap();
        assert_eq!(unchanged.to_vec::<f64>().unwrap(), data);
        assert!(rfftn(&a, Some(&[]), Some(&[]), Norm::Backward).is_err());

        let d10 = Array::ones(DType::C64, &[1, 2, 1, 1, 1, 1, 1, 1, 1, 3], Order::C).unwrap();
        let fn10 = fftn(&d10, None, Some(&[1, -1]), Norm::Ortho).unwrap();
        assert_eq!(fn10.dtype(), DType::C64);
        let ifn10 = ifftn(&fn10, None, Some(&[1, -1]), Norm::Ortho).unwrap();
        for z in ifn10.to_vec::<Complex<f32>>().unwrap() {
            assert!((z.re - 1.0).abs() < 1e-5 && z.im.abs() < 1e-5);
        }
    }

    #[test]
    fn dtypes_non_contiguous_empty_freq_and_shift() {
        // f32 stays f32/c64, integers promote to c128
        let f32a = Array::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], &[4]).unwrap();
        let f32_fft = fft(&f32a, None, -1, Norm::Backward).unwrap();
        assert_eq!(f32_fft.dtype(), DType::C64);
        assert_eq!(imag(&f32_fft).unwrap().dtype(), DType::F32);

        let i16a = Array::from_vec(vec![1i16, 0, 0, 0], &[4]).unwrap();
        assert_eq!(
            fft(&i16a, None, -1, Norm::Backward).unwrap().dtype(),
            DType::C128
        );

        let rev = f32a.slice(0, 3, -1, 4).unwrap();
        let rev_r = rfft(&rev, None, 0, Norm::Backward).unwrap();
        let rev_back = irfft(&rev_r, Some(4), 0, Norm::Backward).unwrap();
        assert_eq!(
            rev_back
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .map(|x| x.round())
                .collect::<Vec<_>>(),
            [4.0, 3.0, 2.0, 1.0]
        );

        let e20 = Array::zeros(DType::F64, &[2, 0], Order::C).unwrap();
        let f_pad = fft(&e20, Some(4), 1, Norm::Backward).unwrap();
        assert_eq!(f_pad.shape(), &[2, 4]);
        let e04 = Array::zeros(DType::F64, &[0, 4], Order::C).unwrap();
        assert_eq!(fft(&e04, None, 1, Norm::Backward).unwrap().shape(), &[0, 4]);

        assert_eq!(
            fftfreq(4, 0.5).unwrap().to_vec::<f64>().unwrap(),
            [0.0, 0.5, -1.0, -0.5]
        );
        assert_eq!(
            rfftfreq(5, 0.5).unwrap().to_vec::<f64>().unwrap(),
            [0.0, 0.4, 0.8]
        );
        assert_eq!(fftfreq(0, 1.0).unwrap_err(), Error::InvalidValue);
        assert_eq!(rfftfreq(4, 0.0).unwrap_err(), Error::InvalidValue);

        let grid10 = Array::from_vec((0..6i32).collect(), &[1, 1, 1, 1, 1, 1, 1, 1, 2, 3]).unwrap();
        let sh = fftshift(&grid10, None).unwrap();
        assert_eq!(sh.to_vec::<i32>().unwrap(), [5, 3, 4, 2, 0, 1]);
        let un = ifftshift(&sh, None).unwrap();
        assert_eq!(un.to_vec::<i32>().unwrap(), [0, 1, 2, 3, 4, 5]);
        let sh_ax = fftshift(&grid10, Some(&[-1])).unwrap();
        assert_eq!(sh_ax.to_vec::<i32>().unwrap(), [2, 0, 1, 5, 3, 4]);

        let s0 = Array::from_scalar(Scalar::F64(1.0)).unwrap();
        assert!(matches!(
            fft(&s0, None, -1, Norm::Backward),
            Err(Error::AxisOutOfRange { .. })
        ));
        assert_eq!(
            rfft(&f32_fft, None, 0, Norm::Backward).unwrap_err(),
            Error::InvalidValue
        );
        assert_eq!(
            fft2(&f32a, None, None, Norm::Backward).unwrap_err(),
            Error::AxisOutOfRange { axis: 2, ndim: 1 }
        );
        assert_eq!(
            fftn(&f32a, Some(&[1, 2, 3]), None, Norm::Backward).unwrap_err(),
            Error::ShapeMismatch
        );
    }
}
