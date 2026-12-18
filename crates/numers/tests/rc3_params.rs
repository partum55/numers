//! Parameters added in 1.0.0-rc.3, through the Rust API.

use numers::create::{Space, geomspace_arrays, linspace_arrays, logspace_arrays};
use numers::io_text::{Converter, GenFromTxt, LoadTxt, genfromtxt_with, loadtxt_with};
use numers::linalg::{self, MatrixNormOrd, cross_axes, qr_raw};
use numers::manip::{PadOptions, pad_with};
use numers::sort::{UniqueOptions, median_with, unique_with};
use numers::{Array, DType, Error, Order, PadMode, Scalar};

fn ints(v: &[i64], shape: &[usize]) -> Array {
    Array::from_vec(v.to_vec(), shape).unwrap()
}

fn floats(v: &[f64], shape: &[usize]) -> Array {
    Array::from_vec(v.to_vec(), shape).unwrap()
}

fn values(a: &Array) -> Vec<f64> {
    a.astype(DType::F64)
        .unwrap()
        .copy(Order::C)
        .to_vec::<f64>()
        .unwrap()
}

fn close(a: &Array, want: &[f64]) {
    let got = values(a);
    assert_eq!(got.len(), want.len());
    assert!(
        got.iter().zip(want).all(|(x, y)| (x - y).abs() < 1e-9),
        "{got:?} {want:?}"
    );
}

#[test]
fn unique_rows() {
    let a = ints(&[1, 2, 0, 5, 1, 2], &[3, 2]);
    let opts = UniqueOptions {
        index: true,
        inverse: true,
        counts: true,
        equal_nan: true,
        axis: Some(0),
    };
    let r = unique_with(&a, opts).unwrap();
    assert_eq!(
        (r.values.shape(), values(&r.values)),
        (&[2, 2][..], vec![0.0, 5.0, 1.0, 2.0])
    );
    assert_eq!(values(&r.indices.unwrap()), [1.0, 0.0]);
    assert_eq!(values(&r.inverse.unwrap()), [1.0, 0.0, 1.0]);
    assert_eq!(values(&r.counts.unwrap()), [1.0, 2.0]);
}

#[test]
fn median_over_two_axes() {
    let a = floats(&[1.0, 9.0, 3.0, f64::NAN, 5.0, 7.0], &[3, 1, 2]);
    assert!(values(&median_with(&a, Some(&[0, 2]), false, false).unwrap())[0].is_nan());
    let m = median_with(&a, Some(&[0, 2]), true, true).unwrap();
    assert_eq!((m.shape(), values(&m)), (&[1, 1, 1][..], vec![5.0]));
    assert!(median_with(&a, Some(&[0, 0]), false, false).is_err());
}

#[test]
fn pad_modes() {
    let a = ints(&[1, 2, 6], &[3]);
    let pad = |mode, opts| values(&pad_with(&a, &[(1, 2)], mode, opts).unwrap());
    let none = PadOptions::default();
    assert_eq!(pad(PadMode::Mean, none), [3.0, 1.0, 2.0, 6.0, 3.0, 3.0]);
    assert_eq!(pad(PadMode::Median, none), [2.0, 1.0, 2.0, 6.0, 2.0, 2.0]);
    let last = PadOptions {
        stat_length: &[(Some(2), Some(1))],
        ..none
    };
    assert_eq!(pad(PadMode::Maximum, last), [2.0, 1.0, 2.0, 6.0, 6.0, 6.0]);
    let ends = [(Scalar::I64(5), Scalar::I64(0))];
    let ends = PadOptions {
        values: &ends,
        ..none
    };
    assert_eq!(
        pad(PadMode::LinearRamp, ends),
        [5.0, 1.0, 2.0, 6.0, 3.0, 0.0]
    );
    assert_eq!(pad(PadMode::Constant, ends), [5.0, 1.0, 2.0, 6.0, 0.0, 0.0]);
    assert_eq!(
        pad(PadMode::Symmetric, PadOptions { odd: true, ..none }),
        [1.0, 1.0, 2.0, 6.0, 6.0, 10.0]
    );

    let zero = PadOptions {
        stat_length: &[(Some(0), Some(1))],
        ..none
    };
    assert!(matches!(
        pad_with(&a, &[(0, 0)], PadMode::Minimum, zero),
        Err(Error::Value(_))
    ));
    let nan = [(Scalar::F64(f64::NAN), Scalar::F64(0.0))];
    assert!(
        pad_with(
            &a,
            &[(1, 1)],
            PadMode::Constant,
            PadOptions {
                values: &nan,
                ..none
            }
        )
        .is_err()
    );
}

#[test]
fn spaces_between_arrays() {
    let space = Space {
        num: 3,
        endpoint: true,
        dtype: None,
        axis: 0,
    };
    let (a, b) = (floats(&[0.0, 1.0], &[2]), floats(&[2.0, 5.0], &[2]));
    let (y, step) = linspace_arrays(&a, &b, space).unwrap();
    close(&y, &[0.0, 1.0, 1.0, 3.0, 2.0, 5.0]);
    close(&step.unwrap(), &[1.0, 2.0]);
    let powers = logspace_arrays(
        &a,
        &b,
        &floats(&[2.0, 3.0], &[2]),
        Space { axis: -1, ..space },
    )
    .unwrap();
    close(&powers, &[1.0, 2.0, 4.0, 3.0, 27.0, 243.0]);
    let (a, b) = (floats(&[-1.0, 2.0], &[2]), floats(&[-100.0, 8.0], &[2]));
    close(
        &geomspace_arrays(&a, &b, space).unwrap(),
        &[-1.0, 2.0, -10.0, 4.0, -100.0, 8.0],
    );
    let complex = geomspace_arrays(&a.astype(DType::C128).unwrap(), &b, space).unwrap();
    assert_eq!(complex.dtype(), DType::C128);
    assert!(geomspace_arrays(&floats(&[0.0], &[1]), &floats(&[1.0], &[1]), space).is_err());
}

#[test]
fn quotes_and_converters() {
    let o = LoadTxt {
        delimiter: Some(",".into()),
        quotechar: Some('"'),
        ..Default::default()
    };
    let len: Converter = Box::new(|s| Ok(Scalar::F64(s.len() as f64)));
    let text = "\"1\",\"a,#\"\"\n\"\n2,\"\" # c\n\n3,x\"y";
    let a = loadtxt_with(text.as_bytes(), &o, &mut [(Some(1), len)]).unwrap();
    assert_eq!(
        (a.shape(), values(&a)),
        (&[3, 2][..], vec![1.0, 5.0, 2.0, 1.0, 3.0, 3.0])
    );

    let clash = LoadTxt {
        quotechar: Some(','),
        ..o
    };
    assert!(matches!(
        loadtxt_with("1,2".as_bytes(), &clash, &mut []),
        Err(Error::Type(_))
    ));

    let o = GenFromTxt {
        delimiter: Some(",".into()),
        ..Default::default()
    };
    let parse: Converter = Box::new(|s| {
        s.parse()
            .map(|x: f64| Scalar::F64(-x))
            .map_err(|_| Error::InvalidValue)
    });
    let a = genfromtxt_with("1,2\n3,x".as_bytes(), &o, &mut [(Some(-1), parse)]).unwrap();
    assert_eq!(values(&a)[..3], [1.0, -2.0, 3.0]);
    assert!(values(&a)[3].is_nan());
    let unused: Converter = Box::new(|_| Err(Error::InvalidValue));
    assert!(genfromtxt_with("1,2".as_bytes(), &o, &mut [(Some(2), unused)]).is_err());
}

#[test]
fn numbers_with_float16_arrays() {
    use numers::ufunc::Input;
    let a = floats(&[1.0, 5.0, 9.0], &[3]).astype(DType::F16).unwrap();
    let r = a
        .clip(Some(Input::Int(2)), Some(Input::Float(6.5)), None)
        .unwrap();
    assert_eq!((r.dtype(), values(&r)), (DType::F16, vec![2.0, 5.0, 6.5]));
    let r = a.where_select(Input::Array(&a), Input::Int(0)).unwrap();
    assert_eq!((r.dtype(), values(&r)), (DType::F16, vec![1.0, 5.0, 9.0]));
    let square = floats(&[1.0, 2.0, 3.0, 4.0], &[2, 2])
        .astype(DType::F16)
        .unwrap();
    let t = linalg::trace(&square, 0, 0, 1, None).unwrap();
    assert_eq!((t.dtype(), values(&t)), (DType::F16, vec![5.0]));
}

#[test]
fn linear_algebra() {
    let (u, s, vh) = linalg::svd(&floats(&[], &[2, 0]), true).unwrap();
    assert_eq!(
        (values(&u), s.len(), vh.shape()),
        (vec![1.0, 0.0, 0.0, 1.0], 0, &[0, 0][..])
    );

    let half = floats(&[3.0, 4.0], &[2]).astype(DType::F16).unwrap();
    let n = linalg::vector_norm(&half, None, false, 2.0).unwrap();
    assert_eq!((n.dtype(), values(&n)), (DType::F16, vec![5.0]));
    let m = half.reshape(&[1, 2]).unwrap();
    assert_eq!(
        values(&linalg::matrix_norm(&m, MatrixNormOrd::Inf, false).unwrap()),
        [7.0]
    );
    assert!(linalg::matrix_norm(&m, MatrixNormOrd::P2, false).is_err());

    // Columns (1, 0, 0) and (0, 1, 0) give rows (0, 0, 1).
    let (a, b) = (
        floats(&[1.0, 0.0, 0.0], &[3, 1]),
        floats(&[0.0, 1.0, 0.0], &[1, 3]),
    );
    assert_eq!(
        values(&cross_axes(&a, &b, 0, 1, -1).unwrap()),
        [0.0, 0.0, 1.0]
    );

    // LAPACK's reflectors: R on and above the diagonal (of the transpose), one factor for each column.
    let (h, tau) = qr_raw(&floats(&[3.0, 4.0], &[2, 1])).unwrap();
    close(&h, &[-5.0, 0.5]);
    close(&tau, &[1.6]);
}
