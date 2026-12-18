//! Pure Rust 1-D and N-D Fast Fourier Transforms, frequency grids, and shifts.
//!
//! Uses iterative radix-2 Cooley-Tukey for power-of-two lengths and Bluestein's
//! chirp-z algorithm for arbitrary non-power-of-two lengths (`O(N log N)`).

use std::f64::consts::PI;

use crate::kernels::complex::{Complex, ComplexFloat};

/// Normalization mode matching NumPy's `norm` parameter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Norm {
    /// No scaling on forward transform, `1 / n` on inverse.
    #[default]
    Backward,
    /// `1 / sqrt(n)` on both forward and inverse transforms.
    Ortho,
    /// `1 / n` on forward transform, no scaling on inverse.
    Forward,
}

impl Norm {
    #[inline]
    pub const fn swap(self) -> Self {
        match self {
            Norm::Backward => Norm::Forward,
            Norm::Ortho => Norm::Ortho,
            Norm::Forward => Norm::Backward,
        }
    }

    #[inline]
    pub(crate) fn scale<T: ComplexFloat>(self, n: usize, inverse: bool) -> T {
        let eff = if inverse { self.swap() } else { self };
        match eff {
            Norm::Backward => T::ONE,
            Norm::Ortho => T::from_f64_val(1.0 / (n as f64).sqrt()),
            Norm::Forward => T::from_f64_val(1.0 / (n as f64)),
        }
    }
}

enum PlanKind<T> {
    One,
    Radix2 {
        twiddles: Vec<Complex<T>>,
    },
    Bluestein {
        m: usize,
        chirp: Vec<Complex<T>>,
        b_fft: Vec<Complex<T>>,
        twiddles_m: Vec<Complex<T>>,
    },
}

pub(crate) struct Plan1d<T> {
    n: usize,
    kind: PlanKind<T>,
}

fn make_twiddles<T: ComplexFloat>(len: usize, inverse: bool) -> Vec<Complex<T>> {
    let half = len / 2;
    let sign = if inverse { 1.0 } else { -1.0 };
    let step = sign * 2.0 * PI / (len as f64);
    (0..half)
        .map(|k| {
            let (c, s) = T::cos_sin_f64(step * (k as f64));
            Complex::new(c, s)
        })
        .collect()
}

#[inline]
fn radix2_fft<T: ComplexFloat>(
    buf: &mut [Complex<T>],
    twiddles: &[Complex<T>],
    conj_twiddle: bool,
) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let step = n / len;
        for start in (0..n).step_by(len) {
            for k in 0..half {
                let mut w = twiddles[k * step];
                if conj_twiddle {
                    w = w.conj();
                }
                let u = buf[start + k];
                let v = buf[start + k + half] * w;
                buf[start + k] = u + v;
                buf[start + k + half] = u - v;
            }
        }
        len <<= 1;
    }
}

impl<T: ComplexFloat> Plan1d<T> {
    pub(crate) fn new(n: usize, inverse: bool) -> Self {
        let kind = if n <= 1 {
            PlanKind::One
        } else if n.is_power_of_two() {
            PlanKind::Radix2 {
                twiddles: make_twiddles(n, inverse),
            }
        } else {
            let m = (2 * n - 1).next_power_of_two();
            let sign = if inverse { 1.0 } else { -1.0 };
            let two_n = (2 * n) as u128;
            let chirp: Vec<Complex<T>> = (0..n)
                .map(|k| {
                    let k2 = ((k as u128 * k as u128) % two_n) as usize;
                    let angle = sign * PI * (k2 as f64) / (n as f64);
                    let (c, s) = T::cos_sin_f64(angle);
                    Complex::new(c, s)
                })
                .collect();
            let twiddles_m = make_twiddles(m, false);
            let mut b_fft = vec![Complex::zero(); m];
            b_fft[0] = chirp[0].conj();
            for k in 1..n {
                let c = chirp[k].conj();
                b_fft[k] = c;
                b_fft[m - k] = c;
            }
            radix2_fft(&mut b_fft, &twiddles_m, false);
            PlanKind::Bluestein {
                m,
                chirp,
                b_fft,
                twiddles_m,
            }
        };
        Self { n, kind }
    }

    #[inline]
    pub(crate) fn scratch_len(&self) -> usize {
        match &self.kind {
            PlanKind::Bluestein { m, .. } => *m,
            _ => 0,
        }
    }

    pub(crate) fn execute(&self, buf: &mut [Complex<T>], scratch: &mut [Complex<T>], scale: T) {
        match &self.kind {
            PlanKind::One => {
                if self.n == 1 {
                    buf[0] = buf[0] * scale;
                }
            }
            PlanKind::Radix2 { twiddles } => {
                radix2_fft(buf, twiddles, false);
                if scale != T::ONE {
                    for x in buf.iter_mut() {
                        *x = *x * scale;
                    }
                }
            }
            PlanKind::Bluestein {
                m,
                chirp,
                b_fft,
                twiddles_m,
            } => {
                let a = &mut scratch[..*m];
                for j in 0..self.n {
                    a[j] = buf[j] * chirp[j];
                }
                for slot in &mut a[self.n..*m] {
                    *slot = Complex::zero();
                }
                radix2_fft(a, twiddles_m, false);
                for j in 0..*m {
                    a[j] *= b_fft[j];
                }
                radix2_fft(a, twiddles_m, true);
                let inv_m_scale = T::from_f64_val(scale.to_f64_val() / (*m as f64));
                for k in 0..self.n {
                    let v = a[k] * chirp[k];
                    buf[k] = v * inv_m_scale;
                }
            }
        }
    }
}

pub(crate) struct RfftPlan<T> {
    n: usize,
    pub(crate) inner: Plan1d<T>,
    unpack_twiddles: Vec<Complex<T>>,
}

impl<T: ComplexFloat> RfftPlan<T> {
    pub(crate) fn new(n: usize) -> Self {
        if n > 1 && n.is_multiple_of(2) {
            let m = n / 2;
            let inner = Plan1d::new(m, false);
            let step = -PI / (m as f64);
            let unpack_twiddles = (1..m)
                .map(|k| {
                    let (c, s) = T::cos_sin_f64(step * (k as f64));
                    Complex::new(c, s)
                })
                .collect();
            Self {
                n,
                inner,
                unpack_twiddles,
            }
        } else {
            Self {
                n,
                inner: Plan1d::new(n, false),
                unpack_twiddles: Vec::new(),
            }
        }
    }

    pub(crate) fn execute_into(
        &self,
        real_in: &[T],
        complex_out: &mut [Complex<T>],
        buf: &mut [Complex<T>],
        scratch: &mut [Complex<T>],
        scale: T,
        conj_out: bool,
    ) {
        if self.n == 1 {
            complex_out[0] = Complex::new(real_in[0] * scale, T::ZERO);
            return;
        }
        if self.n.is_multiple_of(2) {
            let m = self.n / 2;
            let z = &mut buf[..m];
            for k in 0..m {
                z[k] = Complex::new(real_in[2 * k], real_in[2 * k + 1]);
            }
            self.inner.execute(z, scratch, T::ONE);
            let z0 = z[0];
            complex_out[0] = Complex::new((z0.re + z0.im) * scale, T::ZERO);
            complex_out[m] = Complex::new((z0.re - z0.im) * scale, T::ZERO);
            for k in 1..m {
                let zk = z[k];
                let zmk_conj = z[m - k].conj();
                let even = Complex::new(
                    (zk.re + zmk_conj.re) * T::HALF,
                    (zk.im + zmk_conj.im) * T::HALF,
                );
                let diff = zk - zmk_conj;
                let odd_term = Complex::new(diff.im * T::HALF, -diff.re * T::HALF);
                let val = (even + self.unpack_twiddles[k - 1] * odd_term) * scale;
                complex_out[k] = if conj_out { val.conj() } else { val };
            }
        } else {
            let z = &mut buf[..self.n];
            for k in 0..self.n {
                z[k] = Complex::new(real_in[k], T::ZERO);
            }
            self.inner.execute(z, scratch, scale);
            let out_len = self.n / 2 + 1;
            if conj_out {
                for (dst, &src) in complex_out[..out_len].iter_mut().zip(&z[..out_len]) {
                    *dst = src.conj();
                }
            } else {
                complex_out[..out_len].copy_from_slice(&z[..out_len]);
            }
        }
    }
}

#[inline]
pub(crate) fn fill_hermitian_buf<T: ComplexFloat>(
    buf: &mut [Complex<T>],
    n: usize,
    in_len: usize,
    conj_in: bool,
    mut read: impl FnMut(usize) -> Complex<T>,
) {
    if n == 1 {
        buf[0] = Complex::new(read(0).re, T::ZERO);
        return;
    }
    let half = n / 2;
    let copy_len = in_len.min(half + 1);
    for slot in &mut buf[..n] {
        *slot = Complex::zero();
    }
    buf[0] = Complex::new(read(0).re, T::ZERO);
    for k in 1..copy_len {
        let mut v = read(k);
        if conj_in {
            v = v.conj();
        }
        if n.is_multiple_of(2) && k == half {
            buf[half] = Complex::new(v.re, T::ZERO);
        } else {
            buf[k] = v;
            buf[n - k] = v.conj();
        }
    }
}
