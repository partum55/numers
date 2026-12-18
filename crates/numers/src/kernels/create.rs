//! New arrays from nothing but a few numbers, and shaped constructors.

use std::f64::consts::PI;

use crate::kernels::element::Float;
use crate::{Error, Result};

/// Fills `out` (`len == n`) with `linspace(start, stop, n, endpoint)` in `f64` and returns `step`.
pub fn linspace_f64(start: f64, stop: f64, n: usize, endpoint: bool, out: &mut [f64]) -> f64 {
    let div = if endpoint { n.saturating_sub(1) } else { n } as f64;
    let delta = stop - start;
    if n == 0 {
        return f64::NAN;
    }
    if div > 0.0 {
        let step = delta / div;
        for (i, slot) in out.iter_mut().enumerate() {
            let val = if step == 0.0 {
                (i as f64 / div) * delta + start
            } else {
                i as f64 * step + start
            };
            *slot = val;
        }
        if endpoint && n > 1 {
            out[n - 1] = stop;
        }
        step
    } else {
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = (i as f64) * delta + start;
        }
        if endpoint && n > 1 {
            out[n - 1] = stop;
        }
        f64::NAN
    }
}

/// Fills `out` (`len == n`) with `logspace(start, stop, n, endpoint, base)` in `f64`.
pub fn logspace_f64(start: f64, stop: f64, n: usize, endpoint: bool, base: f64, out: &mut [f64]) {
    linspace_f64(start, stop, n, endpoint, out);
    for slot in out.iter_mut() {
        *slot = base.powf(*slot);
    }
}

/// Fills `out` (`len == n`) with `geomspace(start, stop, n, endpoint)` in `f64`.
pub fn geomspace_f64(
    start: f64,
    stop: f64,
    n: usize,
    endpoint: bool,
    out: &mut [f64],
) -> Result<()> {
    if start == 0.0 || stop == 0.0 {
        return Err(Error::InvalidValue);
    }
    if !start.is_finite() || !stop.is_finite() || start.signum() != stop.signum() {
        return Err(Error::InvalidValue);
    }
    if n == 0 {
        return Ok(());
    }
    let out_sign = start.signum();
    let s = start / out_sign;
    let e = stop / out_sign;
    logspace_f64(s.log10(), e.log10(), n, endpoint, 10.0, out);
    out[0] = s;
    if n > 1 && endpoint {
        out[n - 1] = e;
    }
    for slot in out.iter_mut() {
        *slot *= out_sign;
    }
    Ok(())
}

/// Exact number of elements in `tril_indices(n, k, m)` (`upper=false`) or `triu_indices` (`upper=true`).
pub fn tri_indices_count(n: usize, m: usize, k: isize, upper: bool) -> usize {
    let mut count = 0usize;
    for r in 0..n {
        if upper {
            let c_start = (r as i128 + k as i128).clamp(0, m as i128) as usize;
            count += m - c_start;
        } else {
            let c_end = (r as i128 + k as i128 + 1).clamp(0, m as i128) as usize;
            count += c_end;
        }
    }
    count
}

/// Fills `out` (`len == m`) with the Bartlett window.
pub fn window_bartlett(m: usize, out: &mut [f64]) {
    if m == 0 {
        return;
    }
    if m == 1 {
        out[0] = 1.0;
        return;
    }
    let denom = (m - 1) as f64;
    for (i, slot) in out.iter_mut().enumerate() {
        let n = (1 - m as i128 + 2 * i as i128) as f64;
        *slot = if n <= 0.0 {
            1.0 + n / denom
        } else {
            1.0 - n / denom
        };
    }
}

fn window_cosine(m: usize, a0: f64, a1: f64, a2: f64, out: &mut [f64]) {
    if m == 0 {
        return;
    }
    if m == 1 {
        out[0] = 1.0;
        return;
    }
    let denom = (m - 1) as f64;
    for (i, slot) in out.iter_mut().enumerate() {
        let n = (1 - m as i128 + 2 * i as i128) as f64;
        let x = PI * n / denom;
        *slot = a0 + a1 * x.cos() + if a2 == 0.0 { 0.0 } else { a2 * (2.0 * x).cos() };
    }
}

/// Fills `out` (`len == m`) with the Blackman window.
pub fn window_blackman(m: usize, out: &mut [f64]) {
    window_cosine(m, 0.42, 0.5, 0.08, out);
}

/// Fills `out` (`len == m`) with the Hamming window.
pub fn window_hamming(m: usize, out: &mut [f64]) {
    window_cosine(m, 0.54, 0.46, 0.0, out);
}

/// Fills `out` (`len == m`) with the Hanning (Hann) window.
pub fn window_hanning(m: usize, out: &mut [f64]) {
    window_cosine(m, 0.5, 0.5, 0.0, out);
}

/// Fills `out` (`len == m`) with the Kaiser window.
pub fn window_kaiser(m: usize, beta: f64, out: &mut [f64]) {
    if m == 0 {
        return;
    }
    if m == 1 {
        out[0] = 1.0;
        return;
    }
    let alpha = (m - 1) as f64 / 2.0;
    let denom = <f64 as Float>::i0(beta);
    for (i, slot) in out.iter_mut().enumerate() {
        let ratio = (i as f64 - alpha) / alpha;
        *slot = <f64 as Float>::i0(beta * (1.0 - ratio * ratio).sqrt()) / denom;
    }
}
