//! Fourier transforms: find the frequencies in a signal and transform back.
//!
//! Run with `cargo run -p numers --example fft`.

use std::f64::consts::TAU;

use numers::fft::{Norm, fft, fftfreq, fftshift, irfft, rfft, rfftfreq};
use numers::reduce::{Reduction, reduce};
use numers::testing::assert_allclose;
use numers::ufunc::{Arg, Ufunc, call};
use numers::{Array, Complex, DType, Scalar};

fn main() -> numers::Result<()> {
    // One second of a signal sampled 64 times: 5 Hz plus a weaker 12 Hz.
    let n = 64;
    let signal: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 / n as f64;
            (TAU * 5.0 * t).sin() + 0.5 * (TAU * 12.0 * t).sin()
        })
        .collect();
    let x = Array::from_vec(signal, &[n])?;

    // A real signal needs only the non-negative frequencies: `rfft` gives n / 2 + 1 of them.
    let spectrum = rfft(&x, None, -1, Norm::Backward)?;
    assert_eq!(
        (spectrum.dtype(), spectrum.shape()),
        (DType::C128, &[33][..])
    );
    let freqs = rfftfreq(n, 1.0 / n as f64)?;
    assert_eq!(freqs.get_scalar(&[5])?, Scalar::F64(5.0));

    // The magnitudes peak at 5 Hz (amplitude 1 -> n / 2) and 12 Hz (amplitude 0.5 -> n / 4).
    let mag = call(Ufunc::Absolute, &[Arg::Array(&spectrum)], None)?.array;
    let peak = reduce(&mag, Reduction::Argmax, None, false, 0)?;
    assert_eq!(peak.get_scalar(&[])?, Scalar::I64(5));
    let at = |hz: usize| mag.get_scalar(&[hz]).ok().and_then(|s| s.to_f64()).unwrap();
    assert!((at(5) - 32.0).abs() < 1e-9 && (at(12) - 16.0).abs() < 1e-9);
    println!(
        "|X(5 Hz)| = {:.3}, |X(12 Hz)| = {:.3}, |X(7 Hz)| = {:.1e}",
        at(5),
        at(12),
        at(7)
    );

    // `irfft` takes the spectrum back to the samples.
    let back = irfft(&spectrum, Some(n), -1, Norm::Backward)?;
    if let Err(diff) = assert_allclose(&back, &x, 1e-12, 1e-12, true, false) {
        panic!("{diff}");
    }

    // The full complex FFT of [1, 0, 0, 0] is flat; `norm` scales it as NumPy's `norm=` does.
    let impulse = Array::from_vec(vec![1.0_f64, 0.0, 0.0, 0.0], &[4])?;
    let flat = fft(&impulse, None, -1, Norm::Ortho)?;
    assert_eq!(
        flat.to_vec::<Complex<f64>>(),
        Some(vec![Complex::new(0.5, 0.0); 4])
    );

    // Frequencies come in FFT order; `fftshift` puts zero in the middle.
    let f = fftfreq(4, 1.0)?;
    assert_eq!(f.to_vec::<f64>(), Some(vec![0.0, 0.25, -0.5, -0.25]));
    let shifted = fftshift(&f, None)?;
    assert_eq!(shifted.to_vec::<f64>(), Some(vec![-0.5, -0.25, 0.0, 0.25]));
    Ok(())
}
