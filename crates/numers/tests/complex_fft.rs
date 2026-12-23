//! Public-surface tests for `numers::complex` and `numers::fft`: result dtypes, zero-copy
//! complex views, negative-stride / transposed inputs, 10-D shapes, and error variants.
//! Expected values come from NumPy 2.3.

use numers::complex::{angle, conj, imag, iscomplex, isreal, real, real_if_close, sort_complex};
use numers::fft::{self, Norm};
use numers::{Array, Complex, DType, Error, Scalar};

const B: Norm = Norm::Backward;

/// Every element (C order) as `(re, im)`.
fn cz(a: &Array) -> Vec<(f64, f64)> {
    (0..a.len())
        .map(|i| match a.item_flat(i).unwrap() {
            Scalar::C64(c) => (f64::from(c.re), f64::from(c.im)),
            Scalar::C128(c) => (c.re, c.im),
            Scalar::F32(x) => (f64::from(x), 0.0),
            Scalar::F64(x) => (x, 0.0),
            s => panic!("unexpected {s:?}"),
        })
        .collect()
}

fn close(got: &[(f64, f64)], want: &[(f64, f64)], tol: f64) {
    assert_eq!(got.len(), want.len(), "{got:?} vs {want:?}");
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g.0 - w.0).abs() <= tol && (g.1 - w.1).abs() <= tol,
            "{got:?} vs {want:?}"
        );
    }
}

fn re(v: &[f64]) -> Vec<(f64, f64)> {
    v.iter().map(|&x| (x, 0.0)).collect()
}

fn c128(v: &[(f64, f64)], shape: &[usize]) -> Array {
    Array::from_vec(
        v.iter()
            .map(|&(re, im)| Complex { re, im })
            .collect::<Vec<_>>(),
        shape,
    )
    .unwrap()
}

fn f64a(v: &[f64], shape: &[usize]) -> Array {
    Array::from_vec(v.to_vec(), shape).unwrap()
}

#[test]
fn real_imag_are_views_with_real_dtype() {
    let a = Array::from_vec(
        vec![
            Complex {
                re: 1.0_f32,
                im: 2.0,
            },
            Complex { re: 3.0, im: -4.0 },
            Complex { re: -5.0, im: 0.5 },
        ],
        &[3],
    )
    .unwrap();
    let rev = a.slice(0, 2, -1, 3).unwrap();
    let (r, i) = (real(&rev).unwrap(), imag(&rev).unwrap());
    assert_eq!((r.dtype(), i.dtype()), (DType::F32, DType::F32));
    assert!(r.shares_storage(&a) && i.shares_storage(&a));
    assert_eq!(r.to_vec::<f32>().unwrap(), [-5.0, 3.0, 1.0]);
    assert_eq!(i.to_vec::<f32>().unwrap(), [0.5, -4.0, 2.0]);

    let ints = Array::from_vec(vec![1_i32, 2], &[2]).unwrap();
    let z = imag(&ints).unwrap();
    assert_eq!(z.dtype(), DType::I32);
    assert_eq!(z.to_vec::<i32>().unwrap(), [0, 0]);
    assert!(!z.is_writeable());
}

#[test]
fn angle_dtypes() {
    let a = Array::from_vec(
        vec![
            Complex {
                re: 1.0_f32,
                im: 2.0,
            },
            Complex { re: 3.0, im: -4.0 },
            Complex { re: -5.0, im: 0.5 },
        ],
        &[3],
    )
    .unwrap();
    let g = angle(&a, false).unwrap();
    assert_eq!(g.dtype(), DType::F32);
    close(
        &cz(&g),
        &re(&[1.1071487665176392, -0.9272952079772949, 3.041923999786377]),
        1e-6,
    );

    let ints = Array::from_vec(vec![1_i32, -2, 0], &[3]).unwrap();
    let g = angle(&ints, true).unwrap();
    assert_eq!(g.dtype(), DType::F64);
    assert_eq!(g.to_vec::<f64>().unwrap(), [0.0, 180.0, 0.0]);
}

#[test]
fn conj_iscomplex_isreal() {
    let f = Array::from_vec(vec![1.5_f32, -2.0], &[2]).unwrap();
    let c = conj(&f, None).unwrap();
    assert_eq!(c.dtype(), DType::F32);
    assert_eq!(c.to_vec::<f32>().unwrap(), [1.5, -2.0]);

    let a = c128(&[(1.0, 2.0), (3.0, 0.0), (0.0, -1.0)], &[3]);
    let t = a.slice(0, 2, -1, 3).unwrap();
    close(
        &cz(&conj(&t, None).unwrap()),
        &[(0.0, 1.0), (3.0, 0.0), (1.0, -2.0)],
        0.0,
    );
    let ic = iscomplex(&a).unwrap();
    assert_eq!(ic.dtype(), DType::Bool);
    assert_eq!(ic.item_flat(0).unwrap(), Scalar::Bool(true));
    assert_eq!(ic.item_flat(1).unwrap(), Scalar::Bool(false));
    assert_eq!(
        isreal(&a).unwrap().item_flat(1).unwrap(),
        Scalar::Bool(true)
    );
}

#[test]
fn sort_complex_promotion() {
    let i8s = Array::from_vec(vec![3_i8, -1, 2], &[3]).unwrap();
    let s = sort_complex(&i8s).unwrap();
    assert_eq!(s.dtype(), DType::C64);
    close(&cz(&s), &re(&[-1.0, 2.0, 3.0]), 0.0);
    let i32s = Array::from_vec(vec![3_i32, -1, 2], &[3]).unwrap();
    assert_eq!(sort_complex(&i32s).unwrap().dtype(), DType::C128);
    let a = c128(&[(1.0, 2.0), (1.0, -1.0), (0.0, 5.0), (1.0, 0.0)], &[4]);
    close(
        &cz(&sort_complex(&a).unwrap()),
        &[(0.0, 5.0), (1.0, -1.0), (1.0, 0.0), (1.0, 2.0)],
        0.0,
    );
}

/// NumPy widens float32 to complex128 here (only 8/16-bit ints go to complex64).
#[test]
fn sort_complex_f32_promotes_to_c128() {
    let f = Array::from_vec(vec![3.0_f32, -1.0], &[2]).unwrap();
    assert_eq!(sort_complex(&f).unwrap().dtype(), DType::C128);
}

#[test]
fn real_if_close_tolerance() {
    let a = c128(&[(1.0, 1e-15), (2.0, -1e-15)], &[2]);
    let r = real_if_close(&a, 100.0).unwrap().expect("imag within tol");
    assert_eq!(r.dtype(), DType::F64);
    assert_eq!(r.to_vec::<f64>().unwrap(), [1.0, 2.0]);
    assert!(
        real_if_close(&c128(&[(1.0, 1e-6)], &[1]), 100.0)
            .unwrap()
            .is_none()
    );
}

#[test]
fn fft_result_dtypes() {
    let ints = Array::from_vec(vec![1_i32, 2, 3, 4], &[4]).unwrap();
    let y = fft::fft(&ints, None, -1, B).unwrap();
    assert_eq!(y.dtype(), DType::C128);
    close(
        &cz(&y),
        &[(10.0, 0.0), (-2.0, 2.0), (-2.0, 0.0), (-2.0, -2.0)],
        1e-12,
    );

    let f = Array::from_vec(vec![1.0_f32, 2.0, 3.0], &[3]).unwrap();
    let y = fft::fft(&f, None, -1, B).unwrap();
    assert_eq!(y.dtype(), DType::C64);
    close(
        &cz(&y),
        &[(6.0, 0.0), (-1.5, 0.8660254), (-1.5, -0.8660254)],
        1e-5,
    );

    let f = Array::from_vec(vec![1.0_f32, 2.0, 3.0, 4.0, 5.0], &[5]).unwrap();
    let y = fft::rfft(&f, None, -1, B).unwrap();
    assert_eq!((y.dtype(), y.shape()), (DType::C64, &[3][..]));
    close(
        &cz(&y),
        &[(15.0, 0.0), (-2.5, 3.4409547), (-2.5, 0.8122993)],
        1e-5,
    );
    let back = fft::irfft(&y, Some(5), -1, B).unwrap();
    assert_eq!(back.dtype(), DType::F32);
    close(&cz(&back), &re(&[1.0, 2.0, 3.0, 4.0, 5.0]), 1e-5);
}

#[test]
fn fft_strided_inputs() {
    let x = f64a(&[1.0, 2.0, 4.0, 8.0, 16.0], &[5]);
    let rev = x.slice(0, 4, -1, 5).unwrap();
    close(
        &cz(&fft::fft(&rev, None, -1, B).unwrap()),
        &[
            (31.0, 0.0),
            (13.927050983124841, -7.83296611865102),
            (10.572949016875159, -2.2123837334570045),
            (10.572949016875159, 2.2123837334570045),
            (13.927050983124841, 7.83296611865102),
        ],
        1e-12,
    );

    let m = f64a(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[2, 3]).t();
    let y = fft::fft(&m, None, 0, B).unwrap();
    assert_eq!(y.shape(), [3, 2]);
    let h = 0.8660254037844386;
    close(
        &cz(&y),
        &[
            (3.0, 0.0),
            (12.0, 0.0),
            (-1.5, h),
            (-1.5, h),
            (-1.5, -h),
            (-1.5, -h),
        ],
        1e-12,
    );
}

#[test]
fn fft_padding_norms_and_hermitian() {
    let x = f64a(&[1.0, 2.0], &[2]);
    close(
        &cz(&fft::fft(&x, Some(4), -1, B).unwrap()),
        &[(3.0, 0.0), (1.0, -2.0), (-1.0, 0.0), (1.0, 2.0)],
        1e-12,
    );

    let x = f64a(&[1.0, 2.0, 3.0, 4.0], &[4]);
    close(
        &cz(&fft::fft(&x, None, -1, Norm::Ortho).unwrap()),
        &[(5.0, 0.0), (-1.0, 1.0), (-1.0, 0.0), (-1.0, -1.0)],
        1e-12,
    );
    close(
        &cz(&fft::ifft(&x, None, -1, Norm::Forward).unwrap()),
        &[(10.0, 0.0), (-2.0, -2.0), (-2.0, 0.0), (-2.0, 2.0)],
        1e-12,
    );
    close(
        &cz(&fft::ihfft(&x, None, -1, B).unwrap()),
        &[(2.5, 0.0), (-0.5, -0.5), (-0.5, 0.0)],
        1e-12,
    );

    let h = c128(&[(1.0, 0.0), (2.0, 1.0), (3.0, 0.0)], &[3]);
    let y = fft::hfft(&h, None, -1, B).unwrap();
    assert_eq!(y.dtype(), DType::F64);
    close(&cz(&y), &re(&[8.0, 0.0, 0.0, -4.0]), 1e-12);
}

#[test]
fn fftn_on_10d_and_2d_roundtrip() {
    let mut shape = vec![1; 8];
    shape.extend([2, 2]);
    let t = f64a(&[0.0, 1.0, 2.0, 3.0], &shape);
    let y = fft::fftn(&t, None, None, B).unwrap();
    assert_eq!(y.shape(), &shape[..]);
    close(
        &cz(&y),
        &[(6.0, 0.0), (-2.0, 0.0), (-4.0, 0.0), (0.0, 0.0)],
        1e-12,
    );

    let c = Array::from_vec(
        vec![
            Complex {
                re: 1.0_f32,
                im: 1.0,
            },
            Complex { re: 2.0, im: 0.0 },
            Complex { re: 3.0, im: 0.0 },
            Complex { re: 4.0, im: -1.0 },
        ],
        &[2, 2],
    )
    .unwrap();
    let y = fft::fft2(&c, None, None, B).unwrap();
    assert_eq!(y.dtype(), DType::C64);
    close(
        &cz(&y),
        &[(10.0, 0.0), (-2.0, 2.0), (-4.0, 2.0), (0.0, 0.0)],
        1e-5,
    );

    let m = f64a(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[2, 3]);
    let y = fft::rfftn(&m, None, None, B).unwrap();
    assert_eq!(y.shape(), [2, 2]);
    close(
        &cz(&y),
        &[
            (15.0, 0.0),
            (-3.0, 1.7320508075688772),
            (-9.0, 0.0),
            (0.0, 0.0),
        ],
        1e-12,
    );
    let back = fft::irfft2(
        &fft::rfft2(&m, None, None, B).unwrap(),
        Some(&[2, 3]),
        None,
        B,
    )
    .unwrap();
    close(&cz(&back), &re(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]), 1e-12);
}

#[test]
fn freqs_and_shifts() {
    close(
        &cz(&fft::fftfreq(5, 0.5).unwrap()),
        &re(&[0.0, 0.4, 0.8, -0.8, -0.4]),
        1e-15,
    );
    close(
        &cz(&fft::rfftfreq(6, 0.1).unwrap()),
        &re(&[0.0, 1.6666666666666665, 3.333333333333333, 5.0]),
        1e-12,
    );

    let a = Array::from_vec((0..5).collect::<Vec<i32>>(), &[5]).unwrap();
    let s = fft::fftshift(&a, None).unwrap();
    assert_eq!(s.dtype(), DType::I32);
    assert_eq!(s.to_vec::<i32>().unwrap(), [3, 4, 0, 1, 2]);
    assert_eq!(
        fft::ifftshift(&a, None).unwrap().to_vec::<i32>().unwrap(),
        [2, 3, 4, 0, 1]
    );
    let m = Array::from_vec((0..6).collect::<Vec<i64>>(), &[2, 3]).unwrap();
    assert_eq!(
        fft::fftshift(&m, Some(&[1]))
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [2, 0, 1, 5, 3, 4]
    );
}

#[test]
fn empty_and_error_inputs() {
    let e = Array::zeros(DType::F64, &[0, 4], numers::Order::C).unwrap();
    let y = fft::fft(&e, None, -1, B).unwrap();
    assert_eq!((y.dtype(), y.shape()), (DType::C128, &[0, 4][..]));

    let x = f64a(&[1.0, 1.0, 1.0], &[3]);
    assert!(fft::fft(&x, Some(0), -1, B).is_err());
    assert!(fft::irfft(&x, Some(0), -1, B).is_err());
    assert!(matches!(
        fft::fft(&x, None, 1, B),
        Err(Error::AxisOutOfRange { .. })
    ));
    let zero_d = Array::from_scalar(Scalar::F64(1.0)).unwrap();
    assert!(fft::fft(&zero_d, None, -1, B).is_err());
    let z = Array::zeros(DType::F64, &[3, 0], numers::Order::C).unwrap();
    assert!(fft::fft(&z, None, -1, B).is_err());
    assert_eq!(fft::fftfreq(0, 1.0).unwrap_err(), Error::InvalidValue);
    // As NumPy: an array that is not complex is its own real part.
    let v = Array::zeros(DType::Opaque { size: 4, align: 4 }, &[1], numers::Order::C).unwrap();
    assert_eq!(real(&v).unwrap().dtype(), v.dtype());
}
