//! Public-surface tests for `numers::reduce`: result dtypes, 0-d / empty / 10-D shapes,
//! strided views, complex input, NaN-aware variants and errors. Expected values from NumPy 2.3.5.

use numers::reduce::{
    NanOp, ReduceOptions, Reduction, average, cumprod, cumsum, cumulative, nan_arg, nan_median,
    nan_percentile, nan_quantile, nan_reduce, reduce, reduce_with, result_dtype,
};
use numers::{Array, Complex, DType, Error, INTP, Order, Scalar};

fn arr<T: numers::Item>(v: Vec<T>, shape: &[usize]) -> Array {
    Array::from_vec(v, shape).unwrap()
}

fn f64s(a: &Array) -> Vec<f64> {
    a.astype(DType::F64).unwrap().to_vec::<f64>().unwrap()
}

fn i64s(a: &Array) -> Vec<i64> {
    a.astype(DType::I64).unwrap().to_vec::<i64>().unwrap()
}

fn close(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{got:?} vs {want:?}");
    for (g, w) in got.iter().zip(want) {
        let ok = (g.is_nan() && w.is_nan()) || (g - w).abs() <= 1e-12 * (1.0 + w.abs());
        assert!(ok, "{got:?} vs {want:?}");
    }
}

fn all(a: &Array, what: Reduction) -> Array {
    reduce(a, what, None, false, 0).unwrap()
}

#[test]
fn result_dtypes_match_numpy() {
    use DType::*;
    use Reduction::*;
    // (input, sum, prod, mean, var, max)
    let rows = [
        (Bool, I64, I64, F64, F64, Bool),
        (I8, I64, I64, F64, F64, I8),
        (U8, U64, U64, F64, F64, U8),
        (I32, I64, I64, F64, F64, I32),
        (U32, U64, U64, F64, F64, U32),
        (F32, F32, F32, F32, F32, F32),
        (C64, C64, C64, C64, F32, C64),
    ];
    for (d, s, p, m, v, x) in rows {
        assert_eq!(result_dtype(Sum, d), Some(s), "{d:?}");
        assert_eq!(result_dtype(Prod, d), Some(p), "{d:?}");
        assert_eq!(result_dtype(Mean, d), Some(m), "{d:?}");
        assert_eq!(result_dtype(Var, d), Some(v), "{d:?}");
        assert_eq!(result_dtype(Max, d), Some(x), "{d:?}");
        let a = Array::ones(d, &[3], Order::C).unwrap();
        assert_eq!(all(&a, Sum).dtype(), s, "{d:?}");
        assert_eq!(all(&a, Var).dtype(), v, "{d:?}");
    }
    assert_eq!(result_dtype(Argmax, F64), Some(INTP));
    assert_eq!(result_dtype(BitwiseAnd, F64), None);

    let u = arr(vec![200u8, 100], &[2]);
    assert_eq!(all(&u, Sum).get_scalar(&[]).unwrap(), Scalar::U64(300));
}

#[test]
fn zero_d_input() {
    let s = Array::from_scalar(Scalar::I32(5)).unwrap();
    let r = all(&s, Reduction::Sum);
    assert_eq!(r.ndim(), 0);
    assert_eq!(r.get_scalar(&[]).unwrap(), Scalar::I64(5));
}

#[test]
fn transposed_and_reversed() {
    let a = arr((0..6i64).collect(), &[2, 3]);
    let t = a.t();
    assert_eq!(
        i64s(&reduce(&t, Reduction::Sum, Some(&[0]), false, 0).unwrap()),
        vec![3, 12]
    );
    assert_eq!(
        i64s(&reduce(&t, Reduction::Sum, Some(&[1]), false, 0).unwrap()),
        vec![3, 5, 7]
    );

    let x = arr(vec![3.0f64, 1., 4., 1., 5., 9., 2., 6.], &[8]);
    let rev = x.slice(0, 7, -1, 8).unwrap();
    assert_eq!(i64s(&all(&rev, Reduction::Argmax)), vec![2]);
    assert_eq!(i64s(&all(&rev, Reduction::Argmin)), vec![4]);
    close(
        &f64s(&cumsum(&rev, None, None, None).unwrap()),
        &[6., 8., 17., 22., 23., 27., 28., 31.],
    );
}

#[test]
fn ten_dim_multi_axis_keepdims() {
    let z = arr((0..1024).map(f64::from).collect(), &[2; 10]);
    let r = reduce(&z, Reduction::Sum, Some(&[1, 3, 5]), true, 0).unwrap();
    assert_eq!(r.shape(), &[2, 1, 2, 1, 2, 1, 2, 2, 2, 2]);
    let v = f64s(&r);
    assert_eq!(v[0], 1344.0);
    assert_eq!(v[v.len() - 1], 6840.0);
    assert_eq!(f64s(&all(&z, Reduction::Sum)), vec![523776.0]);
}

#[test]
fn empty_inputs() {
    let e = Array::zeros(DType::F64, &[0], Order::C).unwrap();
    assert_eq!(f64s(&all(&e, Reduction::Sum)), vec![0.0]);
    assert_eq!(f64s(&all(&e, Reduction::Prod)), vec![1.0]);
    assert!(f64s(&all(&e, Reduction::Mean))[0].is_nan());
    assert_eq!(i64s(&all(&e, Reduction::Any)), vec![0]);
    assert_eq!(i64s(&all(&e, Reduction::All)), vec![1]);
    assert!(reduce(&e, Reduction::Max, None, false, 0).is_err());
    assert!(reduce(&e, Reduction::Argmax, None, false, 0).is_err());

    let e2 = Array::zeros(DType::F64, &[0, 3], Order::C).unwrap();
    assert_eq!(
        f64s(&reduce(&e2, Reduction::Sum, Some(&[0]), false, 0).unwrap()),
        vec![0.0; 3]
    );
    let e3 = Array::zeros(DType::F64, &[3, 0], Order::C).unwrap();
    assert_eq!(
        reduce(&e3, Reduction::Max, Some(&[0]), false, 0)
            .unwrap()
            .shape(),
        &[0]
    );
}

#[test]
fn complex_reductions() {
    let c = arr(
        vec![
            Complex::new(1.0f64, 2.0),
            Complex::new(3.0, -1.0),
            Complex::new(-2.0, 0.5),
        ],
        &[3],
    );
    let parts = |a: &Array| {
        let z = a.to_vec::<Complex<f64>>().unwrap()[0];
        vec![z.re, z.im]
    };
    close(&parts(&all(&c, Reduction::Sum)), &[2.0, 1.5]);
    close(
        &parts(&all(&c, Reduction::Mean)),
        &[0.6666666666666666, 0.5],
    );
    close(&parts(&all(&c, Reduction::Prod)), &[-12.5, -7.5]);
    let v = all(&c, Reduction::Var);
    assert_eq!(v.dtype(), DType::F64);
    close(&f64s(&v), &[5.722222222222222]);
    close(&f64s(&all(&c, Reduction::Std)), &[2.3921166824012206]);

    let m = arr(
        vec![
            Complex::new(1.0f64, 1.0),
            Complex::new(1.0, 2.0),
            Complex::new(0.0, 5.0),
        ],
        &[3],
    );
    assert_eq!(i64s(&all(&m, Reduction::Argmax)), vec![1]);
    let n = arr(
        vec![Complex::new(1.0f64, 1.0), Complex::new(1.0, -1.0)],
        &[1, 2],
    );
    close(&f64s(&all(&n, Reduction::Norm)), &[2.0]);
}

#[test]
fn ddof_where_initial_and_bitwise() {
    let a = arr(vec![1.0f64, 2., 3., 4.], &[4]);
    close(
        &f64s(&reduce(&a, Reduction::Var, None, false, 1).unwrap()),
        &[1.6666666666666667],
    );
    let b = arr(vec![1.0f64, 2., 3., 5.], &[2, 2]);
    close(
        &f64s(&reduce(&b, Reduction::Std, Some(&[0]), false, 0).unwrap()),
        &[1.0, 1.5],
    );

    let mask = arr(vec![1u8, 0, 1, 0], &[4]).astype(DType::Bool).unwrap();
    let i = arr(vec![1i64, 2, 3, 4], &[4]);
    let opts = ReduceOptions {
        initial: Some(Scalar::I64(10)),
        where_: Some(&mask),
        ..Default::default()
    };
    assert_eq!(
        i64s(&reduce_with(&i, Reduction::Sum, None, opts).unwrap()),
        vec![14]
    );

    let u = arr(vec![7u8, 5, 13], &[3]);
    let r = all(&u, Reduction::BitwiseAnd);
    assert_eq!(r.dtype(), DType::U8);
    assert_eq!(i64s(&r), vec![5]);
    assert_eq!(
        i64s(&all(&arr(vec![7i64, 5, 13], &[3]), Reduction::BitwiseXor)),
        vec![15]
    );
    let t = arr(vec![1u8; 3], &[3]).astype(DType::Bool).unwrap();
    assert_eq!(i64s(&all(&t, Reduction::LogicalXor)), vec![1]);

    let n = arr(vec![f64::NAN, 1., 3.], &[3]);
    close(&f64s(&all(&n, Reduction::Fmax)), &[3.0]);
    assert!(f64s(&all(&n, Reduction::Max))[0].is_nan());
}

#[test]
fn cumulative_variants() {
    let s = arr(vec![100i8, 100], &[2]);
    let r = cumsum(&s, None, None, None).unwrap();
    assert_eq!(r.dtype(), DType::I64);
    assert_eq!(i64s(&r), vec![100, 200]);

    let m = arr(vec![1i64, 2, 3, 4], &[2, 2]);
    let r = cumulative(&m, 1, false, true, None, None).unwrap();
    assert_eq!(r.shape(), &[2, 3]);
    assert_eq!(i64s(&r), vec![0, 1, 3, 0, 3, 7]);
    // axis=None flattens in C order of the (transposed) view
    assert_eq!(
        i64s(&cumprod(&m.t(), None, None, None).unwrap()),
        vec![1, 3, 6, 24]
    );
}

#[test]
fn nan_aware() {
    let n = arr(
        vec![1.0f64, f64::NAN, 3.0, f64::NAN, f64::NAN, f64::NAN],
        &[2, 3],
    );
    let ax = Some(&[1isize][..]);
    close(
        &f64s(&nan_reduce(&n, NanOp::Sum, ax, false, 0).unwrap()),
        &[4.0, 0.0],
    );
    close(
        &f64s(&nan_reduce(&n, NanOp::Mean, ax, false, 0).unwrap()),
        &[2.0, f64::NAN],
    );
    close(
        &f64s(&nan_reduce(&n, NanOp::Max, ax, false, 0).unwrap()),
        &[3.0, f64::NAN],
    );
    close(
        &f64s(&nan_reduce(&n, NanOp::Prod, None, false, 0).unwrap()),
        &[3.0],
    );
    let v = arr(vec![1.0f64, f64::NAN, 3.0, 4.0], &[4]);
    close(
        &f64s(&nan_reduce(&v, NanOp::Var, None, false, 1).unwrap()),
        &[2.333333333333333],
    );
    let p = arr(vec![1i64, 5, 7, 2], &[2, 2]);
    assert_eq!(
        i64s(&nan_reduce(&p, NanOp::Ptp, Some(&[0]), false, 0).unwrap()),
        vec![6, 3]
    );

    let md = arr(
        vec![1.0f64, f64::NAN, 3., 2., 4., 5., f64::NAN, f64::NAN],
        &[2, 4],
    );
    close(
        &f64s(&nan_median(&md, Some(1), false).unwrap()),
        &[2.0, 4.5],
    );
    let pc = arr(vec![1.0f64, f64::NAN, 2., 3., 4.], &[5]);
    close(
        &f64s(&nan_percentile(&pc, &[25.0, 50.0], true, None, false).unwrap()),
        &[1.75, 2.5],
    );
    let q = arr(vec![f64::NAN, 10., 20.], &[3]);
    close(
        &f64s(&nan_quantile(&q, &[0.3], false, None, false).unwrap()),
        &[13.0],
    );

    let am = arr(vec![f64::NAN, 2., 1., 3., f64::NAN, 0.5], &[2, 3]);
    assert_eq!(
        i64s(&nan_arg(&am, Some(1), false, false).unwrap()),
        vec![2, 2]
    );
    // NumPy: nanargmax of an all-NaN slice raises ValueError
    assert!(nan_arg(&arr(vec![f64::NAN; 2], &[2]), None, false, true).is_err());
}

#[test]
fn weighted_average() {
    let a = arr(vec![1.0f64, 2., 3., 4.], &[2, 2]);
    let w = arr(vec![3.0f64, 1.], &[2]);
    let (avg, sw) = average(&a, Some(&w), Some(&[1]), false).unwrap();
    close(&f64s(&avg), &[1.25, 3.25]);
    close(&f64s(&sw), &[4.0, 4.0]);
    let (avg, _) = average(&arr(vec![1i32, 2, 3], &[3]), None, None, false).unwrap();
    assert_eq!(avg.dtype(), DType::F64);
    close(&f64s(&avg), &[2.0]);
}

#[test]
fn errors() {
    let a = arr(vec![1.0f64; 6], &[2, 3]);
    assert!(matches!(
        reduce(&a, Reduction::Sum, Some(&[2]), false, 0),
        Err(Error::AxisOutOfRange { .. })
    ));
    assert!(reduce(&a, Reduction::BitwiseOr, None, false, 0).is_err());
    assert!(nan_percentile(&a, &[101.0], false, None, false).is_err());
    assert!(nan_quantile(&a, &[-0.1], false, None, false).is_err());
    assert!(cumsum(&a, Some(5), None, None).is_err());
}
