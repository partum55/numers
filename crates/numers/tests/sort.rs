//! Public-surface checks for the sort module: non-contiguous and 10-D inputs, stability,
//! complex ordering with NaNs, result dtypes of median/percentile/searchsorted/unique, and error
//! variants. Expected values come from NumPy 2.3.5.

use numers::sort::{
    QuantileMethod, QuantileOptions, SearchSide, SortKind, argpartition, argsort,
    argsort_descending, median, partition, percentile, quantile_with, searchsorted,
    searchsorted_with_sorter, sort, sort_descending_in_place, unique,
};
use numers::{Array, Complex, DType, Error, INTP, Item, Order, Scalar};

fn v<T: Item>(a: &Array) -> Vec<T> {
    a.to_vec().expect("dtype matches")
}

fn i64s(data: &[i64], shape: &[usize]) -> Array {
    Array::from_vec(data.to_vec(), shape).unwrap()
}

fn rev(a: &Array) -> Array {
    a.slice(0, a.shape()[0] - 1, -1, a.shape()[0]).unwrap()
}

fn close(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= 1e-12 * w.abs().max(1.0),
            "{got:?} vs {want:?}"
        );
    }
}

#[test]
fn sort_transposed_with_nan() {
    let x = Array::from_vec(vec![3.0, 1.0, 2.0, f64::NAN, -1.0, 0.0], &[2, 3]).unwrap();
    let s = sort(&x.t(), Some(0), SortKind::Quicksort).unwrap();
    assert_eq!(s.shape(), &[3, 2]);
    let got = v::<f64>(&s);
    assert_eq!(&got[..5], &[1.0, -1.0, 2.0, 0.0, 3.0]);
    assert!(got[5].is_nan());
    // the input view is untouched
    assert!(x.get_scalar(&[1, 0]).unwrap().is_nan());
}

#[test]
fn argsort_stable_on_reversed_view() {
    let y = Array::from_vec(vec![2i16, 1, 2, 1, 2, 0], &[6]).unwrap();
    let r = argsort(&rev(&y), None, SortKind::Stable).unwrap();
    assert_eq!(r.dtype(), INTP);
    assert_eq!(v::<i64>(&r), vec![0, 2, 4, 1, 3, 5]);
    let m = argsort(&rev(&y), Some(-1), SortKind::Mergesort).unwrap();
    assert_eq!(v::<i64>(&m), vec![0, 2, 4, 1, 3, 5]);
}

#[test]
fn complex_lexicographic_with_nans() {
    let z = Array::from_vec(
        vec![
            Complex::new(1.0, 2.0),
            Complex::new(f64::NAN, 0.0),
            Complex::new(1.0, 1.0),
            Complex::new(0.0, 5.0),
            Complex::new(1.0, f64::NAN),
        ],
        &[5],
    )
    .unwrap();
    let s = v::<Complex<f64>>(&sort(&z, None, SortKind::Quicksort).unwrap());
    assert_eq!(
        &s[..3],
        &[
            Complex::new(0.0, 5.0),
            Complex::new(1.0, 1.0),
            Complex::new(1.0, 2.0)
        ]
    );
    assert!(s[3..].iter().all(|c| c.re.is_nan() || c.im.is_nan()));

    let u = Array::from_vec(
        vec![
            Complex::new(1.0f32, 1.0),
            Complex::new(1.0, 0.0),
            Complex::new(1.0, 1.0),
            Complex::new(0.0, 2.0),
        ],
        &[4],
    )
    .unwrap();
    let r = unique(&u, false, false, false).unwrap();
    assert_eq!(
        v::<Complex<f32>>(&r.values),
        vec![
            Complex::new(0.0, 2.0),
            Complex::new(1.0, 0.0),
            Complex::new(1.0, 1.0)
        ]
    );
}

#[test]
fn ten_dim_sort_and_zero_d() {
    let data: Vec<i64> = (0..1024).rev().collect();
    let a = i64s(&data, &[2; 10]);
    let s = v::<i64>(&sort(&a, Some(3), SortKind::Heapsort).unwrap());
    assert_eq!(&s[..16], &(944..960).rev().collect::<Vec<_>>()[..]);
    assert_eq!(&s[1020..], &[67, 66, 65, 64]);

    let z = Array::from_scalar(Scalar::F64(5.0)).unwrap();
    assert_eq!(sort(&z, None, SortKind::Quicksort).unwrap().shape(), &[1]);
    assert!(matches!(
        sort(&z, Some(-1), SortKind::Quicksort),
        Err(Error::AxisOutOfRange { .. })
    ));
}

#[test]
fn sort_empty() {
    let e = Array::zeros(DType::F32, &[0, 4], Order::C).unwrap();
    assert_eq!(
        sort(&e, Some(0), SortKind::Stable).unwrap().shape(),
        &[0, 4]
    );
    assert_eq!(
        sort(&e, Some(1), SortKind::Stable).unwrap().shape(),
        &[0, 4]
    );
    assert_eq!(argsort(&e, None, SortKind::Stable).unwrap().shape(), &[0]);
}

#[test]
fn complex_nan_order() {
    let z = Array::from_vec(
        vec![
            Complex::new(f64::NAN, 0.0),
            Complex::new(1.0, f64::NAN),
            Complex::new(1.0, 1.0),
        ],
        &[3],
    )
    .unwrap();
    let s = v::<Complex<f64>>(&sort(&z, None, SortKind::Quicksort).unwrap());
    assert_eq!(s[0], Complex::new(1.0, 1.0));
    assert!(s[1].re == 1.0 && s[1].im.is_nan());
    assert!(s[2].re.is_nan() && s[2].im == 0.0);
}

#[test]
fn partition_invariants() {
    let a = Array::from_vec(vec![9i32, 1, 8, 2, 7, 3], &[6]).unwrap();
    let p = v::<i32>(&partition(&a, &[-2], None).unwrap());
    assert_eq!(p[4], 8);
    assert!(p[..4].iter().all(|&x| x <= 8) && p[5] >= 8);

    let ap = argpartition(&a, &[1], None).unwrap();
    assert_eq!(ap.dtype(), INTP);
    let idx = v::<i64>(&ap);
    let vals: Vec<i32> = idx
        .iter()
        .map(|&i| [9, 1, 8, 2, 7, 3][i as usize])
        .collect();
    assert_eq!(vals[1], 2);
    assert!(vals[0] <= 2 && vals[2..].iter().all(|&x| x >= 2));
    assert!(partition(&a, &[6], None).is_err());
}

#[test]
fn median_and_percentile_dtypes() {
    let a = Array::from_vec(vec![1i32, 2, 3, 4], &[4]).unwrap();
    let m = median(&a, None, false).unwrap();
    assert_eq!((m.dtype(), m.ndim()), (DType::F64, 0));
    assert_eq!(m.get_scalar(&[]).unwrap(), Scalar::F64(2.5));
    let f = Array::from_vec(vec![1.0f32, 2.0, 4.0], &[3]).unwrap();
    assert_eq!(median(&f, None, false).unwrap().dtype(), DType::F32);

    let g = i64s(&(0..12).collect::<Vec<_>>(), &[3, 4]);
    let mk = median(&g.t(), Some(1), true).unwrap();
    assert_eq!(mk.shape(), &[4, 1]);
    assert_eq!(v::<f64>(&mk), vec![4.0, 5.0, 6.0, 7.0]);

    let x = i64s(&[1, 3, 7, 15], &[4]);
    let q = Array::from_vec(vec![10.0, 50.0, 95.0], &[3]).unwrap();
    let pct = |m| percentile(&x, &q, None, m, false).unwrap();
    close(
        &v::<f64>(&pct(QuantileMethod::Linear)),
        &[1.6, 5.0, 13.799999999999997],
    );
    close(&v::<f64>(&pct(QuantileMethod::Midpoint)), &[2.0, 5.0, 11.0]);
}

#[test]
fn percentile_discrete_methods_keep_int_dtype() {
    let x = i64s(&[1, 3, 7, 15], &[4]);
    let q = Array::from_vec(vec![10.0, 50.0, 95.0], &[3]).unwrap();
    for (m, want) in [
        (QuantileMethod::Lower, [1, 3, 7]),
        (QuantileMethod::Higher, [3, 7, 15]),
        (QuantileMethod::Nearest, [1, 7, 15]),
    ] {
        assert_eq!(v::<i64>(&percentile(&x, &q, None, m, false).unwrap()), want);
    }
}

#[test]
fn searchsorted_promotes_and_sorter() {
    let a = Array::from_vec(vec![1i32, 3, 5], &[3]).unwrap();
    let q = Array::from_vec(vec![2.5, 3.0, 6.0], &[3]).unwrap();
    let l = searchsorted(&a, &q, SearchSide::Left).unwrap();
    assert_eq!(l.dtype(), INTP);
    assert_eq!(v::<i64>(&l), vec![1, 1, 3]);
    assert_eq!(
        v::<i64>(&searchsorted(&a, &q, SearchSide::Right).unwrap()),
        vec![1, 2, 3]
    );

    let b = i64s(&[30, 10, 20], &[3]);
    let s = searchsorted_with_sorter(
        &b,
        &i64s(&[15, 30], &[2]),
        SearchSide::Left,
        Some(&i64s(&[1, 2, 0], &[3])),
    )
    .unwrap();
    assert_eq!(v::<i64>(&s), vec![1, 2]);
}

#[test]
fn unique_all_outputs_on_2d() {
    let u = Array::from_vec(vec![3i8, 1, 3, 2, 1, 1], &[2, 3]).unwrap();
    let r = unique(&u, true, true, true).unwrap();
    assert_eq!(r.values.dtype(), DType::I8);
    assert_eq!(v::<i8>(&r.values), vec![1, 2, 3]);
    assert_eq!(v::<i64>(&r.indices.unwrap()), vec![1, 3, 0]);
    let inv = r.inverse.unwrap();
    assert_eq!(inv.shape(), &[2, 3]);
    assert_eq!(v::<i64>(&inv), vec![2, 0, 2, 1, 0, 0]);
    assert_eq!(v::<i64>(&r.counts.unwrap()), vec![3, 1, 2]);
}

#[test]
fn error_variants() {
    let two_d = i64s(&[1, 2, 3, 4], &[2, 2]);
    let q = i64s(&[1], &[1]);
    assert_eq!(
        searchsorted(&two_d, &q, SearchSide::Left).err(),
        Some(Error::Value("object too deep for desired array".into()))
    );
    let c = Array::from_vec(vec![Complex::new(1.0, 0.0)], &[1]).unwrap();
    let m = median(&c, None, false).unwrap();
    assert_eq!(v::<Complex<f64>>(&m), [Complex::new(1.0, 0.0)]);
    assert!(matches!(
        sort(&two_d, Some(2), SortKind::Quicksort),
        Err(Error::AxisOutOfRange { .. })
    ));
    assert!(matches!(
        argsort(&two_d, Some(-3), SortKind::Quicksort),
        Err(Error::AxisOutOfRange { .. })
    ));
    let bad = Array::from_vec(vec![1.5], &[1]).unwrap();
    assert!(percentile(&q, &bad, None, QuantileMethod::Linear, false).is_ok());
    let over = Array::from_vec(vec![101.0], &[1]).unwrap();
    assert!(percentile(&q, &over, None, QuantileMethod::Linear, false).is_err());
    let sorter = i64s(&[0], &[1]);
    assert_eq!(
        searchsorted_with_sorter(&i64s(&[1, 2], &[2]), &q, SearchSide::Left, Some(&sorter)).err(),
        Some(Error::Value("sorter.size must equal a.size".into()))
    );
}

#[test]
fn descending_keeps_ties_and_nans_in_order() {
    let nan = f64::NAN;
    let a = Array::from_vec(vec![3.0, nan, 1.0, 3.0, nan, 1.0], &[6]).unwrap();
    for kind in [SortKind::Stable, SortKind::Quicksort] {
        let i = argsort_descending(&a, None, kind).unwrap();
        assert_eq!(v::<i64>(&i), [0, 3, 2, 5, 1, 4]);
    }
    let z = |re, im| Complex::new(re, im);
    let c = vec![
        z(1.0, nan),
        z(2.0, nan),
        z(nan, 1.0),
        z(nan, 2.0),
        z(1.0, 1.0),
        z(nan, nan),
    ];
    let c = Array::from_vec(c, &[6]).unwrap();
    let i = argsort_descending(&c, None, SortKind::Stable).unwrap();
    assert_eq!(v::<i64>(&i), [4, 1, 0, 3, 2, 5]);
    let m = i64s(&[1, 5, 3, 2, 4, 6], &[2, 3]);
    let t = m.t();
    // SAFETY: a single thread, and no element is borrowed during the write.
    sort_descending_in_place(unsafe { t.writer_shared() }, -1, SortKind::Heapsort).unwrap();
    assert_eq!(v::<i64>(&m), [2, 5, 6, 1, 4, 3]);
}

#[test]
fn quantile_methods_match_numpy() {
    // numpy.quantile([15, 20, 35, 40, 50], 0.4, method=...), the example of NumPy's own tests.
    let a = i64s(&[50, 15, 40, 20, 35], &[5]);
    let q = Array::from_vec(vec![0.4f64], &[]).unwrap();
    let want = [
        20.0, 27.5, 20.0, 20.0, 27.5, 26.0, 29.0, 27.0, 27.125, 20.0, 35.0, 27.5, 35.0,
    ];
    for ((name, method), want) in QuantileMethod::ALL.into_iter().zip(want) {
        assert_eq!(QuantileMethod::parse(name), Some(method));
        let opts = QuantileOptions {
            method,
            ..Default::default()
        };
        let r = quantile_with(&a, &q, None, opts).unwrap();
        let dtype = if method.is_discrete() {
            DType::I64
        } else {
            DType::F64
        };
        assert_eq!(r.dtype(), dtype, "{name}");
        close(&v::<f64>(&r.astype(DType::F64).unwrap()), &[want]);
    }
}

#[test]
fn weighted_quantiles_over_axes() {
    let a = i64s(&(0..12).collect::<Vec<_>>(), &[2, 3, 2]);
    let q = Array::from_vec(vec![0.0f64, 0.5], &[2]).unwrap();
    let w = Array::from_vec(vec![0.0f64, 1.0, 1.0, 2.0], &[2, 2]).unwrap();
    let opts = QuantileOptions {
        method: QuantileMethod::InvertedCdf,
        weights: Some(&w),
        keepdims: true,
        ..Default::default()
    };
    let r = quantile_with(&a, &q, Some(&[0, 2]), opts).unwrap();
    assert_eq!(r.shape(), &[2, 1, 3, 1]);
    assert_eq!(v::<i64>(&r), [1, 3, 5, 6, 8, 10]);
    assert_eq!(
        quantile_with(&a, &q, None, opts).unwrap_err(),
        Error::ShapeMismatch
    );
    let zero = Array::zeros(DType::F64, &[2, 2], Order::C).unwrap();
    let opts = QuantileOptions {
        weights: Some(&zero),
        ..opts
    };
    assert!(quantile_with(&a, &q, Some(&[0, 2]), opts).is_err());
    let flags = Array::ones(DType::Bool, &[3], Order::C).unwrap();
    assert!(matches!(
        quantile_with(&flags, &q, None, QuantileOptions::default()),
        Err(Error::UnsupportedDType { .. })
    ));
}
