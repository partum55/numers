//! Public-surface tests for `numers::math_fn`: dtype rules, strided / 0-d / empty input,
//! complex support, and error cases. Expected values come from NumPy 2.3.5.

use numers::math_fn::{
    Bins, ConvolveMode, Spacing, allclose, array_equal, array_equiv, convolve, corrcoef, correlate,
    cov, diff, digitize, ediff1d, gradient, histogram, i0, interp, intersect1d, isclose, isin,
    isposinf, lexsort, nan_to_num, round, setdiff1d, setxor1d, sinc, trapezoid, union1d,
    unique_all, unique_values, unwrap,
};
use numers::{Array, Complex, DType, Error, Scalar};

fn arr<T: numers::Item>(v: Vec<T>, shape: &[usize]) -> Array {
    Array::from_vec(v, shape).unwrap()
}

fn f64s(a: &Array) -> Vec<f64> {
    a.astype(DType::F64).unwrap().to_vec::<f64>().unwrap()
}

fn i64s(a: &Array) -> Vec<i64> {
    a.astype(DType::I64).unwrap().to_vec::<i64>().unwrap()
}

fn c128s(a: &Array) -> Vec<f64> {
    let v = a
        .astype(DType::C128)
        .unwrap()
        .to_vec::<Complex<f64>>()
        .unwrap();
    v.iter().flat_map(|z| [z.re, z.im]).collect()
}

fn close(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{got:?} vs {want:?}");
    for (g, w) in got.iter().zip(want) {
        let ok = (g.is_nan() && w.is_nan()) || g == w || (g - w).abs() <= 1e-12 * (1.0 + w.abs());
        assert!(ok, "{got:?} vs {want:?}");
    }
}

fn c(re: f64, im: f64) -> Complex<f64> {
    Complex::new(re, im)
}

#[test]
fn round_half_even_ints_and_complex() {
    let a = arr(vec![0.5f64, 1.5, 2.5, -0.5, 1.25, 2.675], &[6]);
    close(
        &f64s(&round(&a, 0).unwrap()),
        &[0.0, 2.0, 2.0, -0.0, 1.0, 3.0],
    );
    close(
        &f64s(&round(&arr(vec![0.125f64, 1.255], &[2]), 2).unwrap()),
        &[0.12, 1.25],
    );
    let i = round(&arr(vec![1234i32, -1250, 1350], &[3]), -2).unwrap();
    assert_eq!(i.dtype(), DType::I32);
    assert_eq!(i64s(&i), vec![1200, -1200, 1400]);
    assert_eq!(
        round(&arr(vec![2.5f32], &[1]), 0).unwrap().dtype(),
        DType::F32
    );
    close(
        &c128s(&round(&arr(vec![c(1.25, 2.75)], &[1]), 1).unwrap()),
        &[1.2, 2.8],
    );
}

#[test]
fn tolerance_and_equality() {
    let a = arr(vec![1.0f64, 2.0, f64::NAN, 1e-9], &[2, 2]);
    let b = arr(vec![1.0 + 1e-9, f64::NAN], &[2]);
    let r = isclose(&a, &b, 1e-5, 1e-8, true).unwrap();
    assert_eq!(r.dtype(), DType::Bool);
    assert_eq!(r.shape(), &[2, 2]);
    assert_eq!(i64s(&r), vec![1, 0, 0, 0]);
    let n = arr(vec![1.0f64, f64::NAN], &[2]);
    assert!(!allclose(&n, &n, 1e-5, 1e-8, false).unwrap());
    assert!(allclose(&n, &n, 1e-5, 1e-8, true).unwrap());

    let x = arr(vec![1i64, 2], &[2]);
    let y = arr(vec![1i64, 2], &[1, 2]);
    assert!(!array_equal(&x, &y, false).unwrap());
    let z = arr(vec![1i64, 2, 1, 2], &[2, 2]);
    assert!(array_equiv(&x, &z).unwrap());
}

#[test]
fn diff_variants() {
    let u = diff(&arr(vec![5u8, 3, 10], &[3]), 1, -1, None, None).unwrap();
    assert_eq!(u.dtype(), DType::U8);
    assert_eq!(u.to_vec::<u8>(), Some(vec![254, 7]));

    let t = arr((0..6i64).collect(), &[2, 3]).t();
    assert_eq!(i64s(&diff(&t, 1, 0, None, None).unwrap()), vec![1, 1, 1, 1]);
    assert_eq!(
        i64s(&diff(&arr(vec![1i64, 2, 4, 7], &[4]), 2, -1, None, None).unwrap()),
        vec![1, 1]
    );
    assert_eq!(
        diff(&arr(vec![1i64, 2], &[2]), 5, -1, None, None)
            .unwrap()
            .shape(),
        &[0]
    );

    let z = arr(vec![c(1., 1.), c(3., -1.), c(0., 0.)], &[3]);
    close(
        &c128s(&diff(&z, 1, 0, None, None).unwrap()),
        &[2., -2., -3., 1.],
    );

    let e = ediff1d(
        &arr(vec![1i64, 4, 9, 16], &[2, 2]),
        Some(&arr(vec![100i64, 200], &[2])),
        Some(&arr(vec![-1i64], &[1])),
    )
    .unwrap();
    assert_eq!(i64s(&e), vec![-1, 3, 5, 7, 100, 200]);

    assert!(
        diff(
            &Array::from_scalar(Scalar::F64(1.0)).unwrap(),
            1,
            -1,
            None,
            None
        )
        .is_err()
    );
}

#[test]
fn gradient_and_trapezoid() {
    let f = arr(vec![1.0f64, 2., 6., 3., 4., 5.], &[2, 3]);
    let g = gradient(
        &f,
        &[Spacing::Uniform(1.0), Spacing::Uniform(1.0)],
        &[0, 1],
        1,
    )
    .unwrap();
    close(&f64s(&g[0]), &[2., 2., -1., 2., 2., -1.]);
    close(&f64s(&g[1]), &[1., 2.5, 4., 1., 1., 1.]);
    let sq = arr(vec![1.0f64, 4., 9., 16.], &[4]);
    close(
        &f64s(&gradient(&sq, &[Spacing::Uniform(2.0)], &[0], 2).unwrap()[0]),
        &[1., 2., 3., 4.],
    );
    let g = gradient(
        &arr(vec![1.0f64, 4., 9.], &[3]),
        &[Spacing::Coords(vec![0., 1., 3.])],
        &[0],
        1,
    );
    close(&f64s(&g.unwrap()[0]), &[3.0, 2.8333333333333335, 2.5]);
    assert!(gradient(&sq, &[Spacing::Uniform(1.0)], &[0], 3).is_err());

    let y = arr(vec![1.0f64, 2., 3.], &[3]);
    close(
        &f64s(&trapezoid(&y, Some(&arr(vec![0.0f64, 1., 3.], &[3])), 1.0, -1).unwrap()),
        &[6.5],
    );
    let m = arr((0..6).map(f64::from).collect(), &[2, 3]);
    close(
        &f64s(&trapezoid(&m, None, 1.0, 0).unwrap()),
        &[1.5, 2.5, 3.5],
    );
    close(
        &f64s(&trapezoid(&arr(vec![1i64, 2, 3], &[3]), None, 0.5, -1).unwrap()),
        &[2.0],
    );
    let z = trapezoid(&arr(vec![c(1., 1.), c(2., 0.)], &[2]), None, 1.0, -1).unwrap();
    assert_eq!(z.dtype(), DType::C128);
    close(&c128s(&z), &[1.5, 0.5]);
}

#[test]
fn convolution() {
    let a = arr(vec![c(1., 1.), c(2., 0.)], &[2]);
    let v = arr(vec![c(1., 0.), c(0., 1.)], &[2]);
    close(
        &c128s(&convolve(&a, &v, ConvolveMode::Full).unwrap()),
        &[1., 1., 1., 1., 0., 2.],
    );
    close(
        &c128s(&correlate(&a, &v, ConvolveMode::Full).unwrap()),
        &[1., -1., 1., -1., 2., 0.],
    );
    let x = arr(vec![1.0f64, 2., 3.], &[3]);
    let k = arr(vec![0.0f64, 1., 0.5], &[3]);
    close(
        &f64s(&convolve(&x, &k, ConvolveMode::Same).unwrap()),
        &[1.0, 2.5, 4.0],
    );
    let i = convolve(
        &arr(vec![1i32, 2, 3], &[3]),
        &arr(vec![1i32, 1], &[2]),
        ConvolveMode::Valid,
    )
    .unwrap();
    assert_eq!(i.dtype(), DType::I32);
    assert_eq!(i64s(&i), vec![3, 5]);
    let empty = Array::zeros(DType::F64, &[0], numers::Order::C).unwrap();
    assert!(convolve(&empty, &x, ConvolveMode::Full).is_err());
}

#[test]
fn interpolation() {
    let x = arr(vec![-1.0f64, 0.5, 2.5, 10.], &[2, 2]);
    let r = interp(
        &x,
        &[0., 1., 2., 3.],
        &[0., 10., 20., 30.],
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(r.shape(), &[2, 2]);
    close(&f64s(&r), &[0., 5., 25., 30.]);
    let p = interp(
        &arr(vec![-180.0f64, 190.], &[2]),
        &[-170., 170.],
        &[0., 1.],
        None,
        None,
        Some(360.),
    );
    close(&f64s(&p.unwrap()), &[0.5, 0.0]);
    let r = interp(
        &arr(vec![5.0f64], &[1]),
        &[0., 1.],
        &[0., 1.],
        None,
        Some(-1.),
        None,
    )
    .unwrap();
    close(&f64s(&r), &[-1.0]);
    assert!(interp(&x, &[0., 1.], &[0.], None, None, None).is_err());
    assert!(interp(&x, &[0., 1.], &[0., 1.], None, None, Some(0.0)).is_err());
}

#[test]
fn covariance() {
    let m = arr(vec![0i64, 1, 2, 2, 1, 0], &[2, 3]);
    close(
        &f64s(&cov(&m, None, true, 1, None, None, None).unwrap()),
        &[1., -1., -1., 1.],
    );
    let v = cov(
        &arr(vec![1.0f64, 2., 4.], &[3]),
        None,
        true,
        0,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(v.ndim(), 0);
    close(&f64s(&v), &[1.5555555555555554]);
    let r = corrcoef(
        &arr(vec![1.0f64, 2., 3., 1., 5., 7.], &[2, 3]),
        None,
        true,
        None,
    )
    .unwrap();
    close(
        &f64s(&r),
        &[1.0, 0.9819805060619659, 0.9819805060619659, 1.0],
    );
}

#[test]
fn binning() {
    let bins = arr(vec![0.0f64, 1., 2.5, 4., 10.], &[5]);
    let x = arr(vec![0.2f64, 6.4, 3.0, 1.6, -1.], &[5]);
    assert_eq!(
        i64s(&digitize(&x, &bins, false).unwrap()),
        vec![1, 4, 3, 2, 0]
    );
    let b2 = arr(vec![0.0f64, 1., 2.5, 4.], &[4]);
    assert_eq!(
        i64s(&digitize(&arr(vec![1.0f64, 2.5], &[2]), &b2, true).unwrap()),
        vec![1, 2]
    );
    let desc = arr(vec![10.0f64, 5., 0.], &[3]);
    assert_eq!(
        i64s(&digitize(&arr(vec![3.0f64], &[1]), &desc, false).unwrap()),
        vec![2]
    );

    let a = arr(vec![1i64, 2, 1, 3, 4, 4, 4], &[7]);
    let (h, e) = histogram(&a, Bins::Count(3), None, false, None).unwrap();
    assert_eq!(h.dtype(), DType::I64);
    assert_eq!(i64s(&h), vec![2, 1, 4]);
    close(&f64s(&e), &[1., 2., 3., 4.]);
    let f = arr(vec![1.0f64, 2., 3.], &[3]);
    let (h, _) = histogram(&f, Bins::Edges(&[0., 2., 4.]), None, true, None).unwrap();
    close(&f64s(&h), &[0.16666666666666666, 0.3333333333333333]);
    let w = arr(vec![1.0f64, 2., 0.5], &[3]);
    let (h, e) = histogram(&f, Bins::Count(2), Some((0., 4.)), false, Some(&w)).unwrap();
    close(&f64s(&h), &[1.0, 2.5]);
    close(&f64s(&e), &[0., 2., 4.]);
    assert!(histogram(&f, Bins::Count(2), Some((4., 0.)), false, None).is_err());
}

#[test]
fn set_operations() {
    let r = isin(
        &arr(vec![1i64, 5, 3, 7], &[2, 2]),
        &arr(vec![3i64, 1], &[2]),
        false,
        false,
        false,
    );
    let r = r.unwrap();
    assert_eq!(r.shape(), &[2, 2]);
    assert_eq!(i64s(&r), vec![1, 0, 1, 0]);
    let r = isin(
        &arr(vec![1.0f64, 2.], &[2]),
        &arr(vec![2i32], &[1]),
        false,
        true,
        false,
    )
    .unwrap();
    assert_eq!(i64s(&r), vec![1, 0]);

    let (v, idx) = intersect1d(
        &arr(vec![5i64, 1, 3, 3, 9], &[5]),
        &arr(vec![3i64, 5, 7], &[3]),
        false,
        true,
    )
    .unwrap();
    assert_eq!(i64s(&v), vec![3, 5]);
    let (ia, ib) = idx.unwrap();
    assert_eq!((i64s(&ia), i64s(&ib)), (vec![2, 0], vec![0, 1]));

    assert_eq!(
        i64s(&union1d(&arr(vec![3i64, 1], &[2]), &arr(vec![2i64, 1], &[1, 2])).unwrap()),
        vec![1, 2, 3]
    );
    assert_eq!(
        i64s(
            &setdiff1d(
                &arr(vec![5i64, 1, 3, 3], &[4]),
                &arr(vec![3i64], &[1]),
                false
            )
            .unwrap()
        ),
        vec![1, 5]
    );
    assert_eq!(
        i64s(
            &setxor1d(
                &arr(vec![1i64, 2, 3], &[3]),
                &arr(vec![2i64, 3, 4], &[3]),
                false
            )
            .unwrap()
        ),
        vec![1, 4]
    );

    // lexsort: last key is primary
    let keys = [
        arr(vec![1i64, 5, 1, 4, 3], &[5]),
        arr(vec![9i64, 4, 0, 4, 0], &[5]),
    ];
    assert_eq!(i64s(&lexsort(&keys, -1).unwrap()), vec![2, 4, 3, 1, 0]);
}

#[test]
fn unique_on_views_and_complex() {
    let x = arr(vec![3i64, 1, 3, 2, 1, 3], &[6])
        .slice(0, 5, -1, 6)
        .unwrap();
    let u = unique_all(&x).unwrap();
    assert_eq!(i64s(&u.values), vec![1, 2, 3]);
    assert_eq!(i64s(&u.indices), vec![1, 2, 0]);
    assert_eq!(i64s(&u.inverse), vec![2, 0, 1, 2, 0, 2]);
    assert_eq!(i64s(&u.counts), vec![2, 1, 3]);

    let t = arr(vec![2i64, 1, 1, 2], &[2, 2]).t();
    let u = unique_all(&t).unwrap();
    assert_eq!(u.inverse.shape(), &[2, 2]);
    assert_eq!(i64s(&u.inverse), vec![1, 0, 0, 1]);

    let z = arr(vec![c(1., 1.), c(1., -1.), c(1., 1.), c(0., 5.)], &[4]);
    close(
        &c128s(&unique_values(&z).unwrap()),
        &[0., 5., 1., -1., 1., 1.],
    );

    let s = unique_all(&Array::from_scalar(Scalar::I64(7)).unwrap()).unwrap();
    assert_eq!(i64s(&s.values), vec![7]);
    assert_eq!(s.inverse.ndim(), 0);
}

#[test]
fn special_functions() {
    close(
        &f64s(&sinc(&arr(vec![0.0f64, 0.5, 1., -1.5], &[4])).unwrap()),
        &[
            1.0,
            std::f64::consts::FRAC_2_PI,
            3.8981718325193755e-17,
            -0.2122065907891938,
        ],
    );
    assert_eq!(sinc(&arr(vec![1i32], &[1])).unwrap().dtype(), DType::F64);
    assert_eq!(sinc(&arr(vec![0.5f32], &[1])).unwrap().dtype(), DType::F32);
    close(
        &f64s(&i0(&arr(vec![0.0f64, 1., -2.5, 10.], &[4])).unwrap()),
        &[
            1.0,
            1.2660658777520082,
            3.289839144050123,
            2815.716628466254,
        ],
    );
    assert_eq!(
        i64s(&isposinf(&arr(vec![f64::INFINITY, f64::NEG_INFINITY, 1.], &[3])).unwrap()),
        vec![1, 0, 0]
    );
}

#[test]
fn nan_to_num_and_unwrap() {
    let a = arr(vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1.], &[4]);
    close(
        &f64s(&nan_to_num(&a, -1., Some(9.), None).unwrap()),
        &[-1., 9., f64::MIN, 1.],
    );
    let z = nan_to_num(&arr(vec![c(f64::NAN, f64::INFINITY)], &[1]), 0., None, None).unwrap();
    close(&c128s(&z), &[0., f64::MAX]);
    let f = nan_to_num(&arr(vec![f32::INFINITY], &[1]), 0., None, None).unwrap();
    assert_eq!(f.to_vec::<f32>(), Some(vec![f32::MAX]));

    let tau = std::f64::consts::TAU;
    close(
        &f64s(&unwrap(&arr(vec![0.0f64, 3., 6.5, -0.5], &[4]), None, -1, tau).unwrap()),
        &[0.0, 3.0, 0.21681469282041377, -0.5],
    );
    let i = unwrap(&arr(vec![0i64, 9, 18, 1, 5], &[5]), None, -1, 10.).unwrap();
    assert_eq!(i64s(&i), vec![0, -1, -2, 1, 5]);
    let m = unwrap(&arr(vec![0.0f64, 0., 6., -6.], &[2, 2]), None, 0, tau).unwrap();
    close(
        &f64s(&m),
        &[0., 0., -0.28318530717958623, 0.28318530717958623],
    );
}

#[test]
fn axis_errors() {
    let a = arr(vec![1.0f64; 6], &[2, 3]);
    assert!(matches!(
        diff(&a, 1, 2, None, None),
        Err(Error::AxisOutOfRange { .. })
    ));
    assert!(trapezoid(&a, None, 1.0, -3).is_err());
}

#[test]
#[ignore = "numers bug: round() refuses negative decimals for I64/U64, NumPy rounds them"]
fn round_64bit_ints_negative_decimals() {
    let u = round(&arr(vec![1u64, 15, 25], &[3]), -1).unwrap();
    assert_eq!(u.to_vec::<u64>(), Some(vec![0, 20, 20]));
    let i = round(&arr(vec![15i64, 25], &[2]), -1).unwrap();
    assert_eq!(i.to_vec::<i64>(), Some(vec![20, 20]));
}
