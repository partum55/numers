//! Public-surface checks for the create and manip modules: dtype inference, complex ranges,
//! stacked/non-contiguous inputs, boundary modes, and error variants. Expected values come from
//! NumPy 2.3.5.

use numers::create::{
    Indexing, Window, arange, diag, diagflat, eye, geomspace, linspace, linspace_with, logspace,
    meshgrid, tril, tril_indices, triu, triu_indices, vander, window,
};
use numers::manip::{
    append, argwhere, astype_with, choose, compress, copyto, delete, extract, fill_diagonal_scalar,
    insert, packbits, pad, put, ravel_multi_index, resize, select, take_along_axis, trim_zeros,
    unpackbits, unravel_index,
};
use numers::sort::{SortKind, argsort};
use numers::{
    Array, BitOrder, Casting, Complex, CopyOrder, DType, Error, INTP, IndexMode, Item, Order,
    PadMode, RawBool, Scalar,
};

fn v<T: Item>(a: &Array) -> Vec<T> {
    a.to_vec().expect("dtype matches")
}

fn i64s(data: &[i64], shape: &[usize]) -> Array {
    Array::from_vec(data.to_vec(), shape).unwrap()
}

fn bools(data: &[bool], shape: &[usize]) -> Array {
    Array::from_vec(data.iter().map(|&b| RawBool::from(b)).collect(), shape).unwrap()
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
fn arange_dtype_inference() {
    let a = arange(Scalar::I64(0), Scalar::I64(5), Scalar::I64(1), None).unwrap();
    assert_eq!(a.dtype(), DType::I64);
    let f = arange(Scalar::I64(0), Scalar::I64(1), Scalar::F64(0.25), None).unwrap();
    assert_eq!(v::<f64>(&f), vec![0.0, 0.25, 0.5, 0.75]);
    let d = arange(Scalar::I64(5), Scalar::I64(0), Scalar::I64(-2), None).unwrap();
    assert_eq!(v::<i64>(&d), vec![5, 3, 1]);
    assert_eq!(
        arange(Scalar::I64(10), Scalar::I64(0), Scalar::I64(1), None)
            .unwrap()
            .shape(),
        &[0]
    );
    assert_eq!(
        arange(Scalar::I64(0), Scalar::I64(5), Scalar::I64(0), None).err(),
        Some(Error::ZeroStep)
    );
    let c = arange(
        Scalar::I64(0),
        Scalar::I64(3),
        Scalar::I64(1),
        Some(DType::C128),
    )
    .unwrap();
    assert_eq!(
        v::<Complex<f64>>(&c),
        [0.0, 1.0, 2.0].map(|re| Complex::new(re, 0.0))
    );
}

#[test]
fn spaces_complex_int_and_negative() {
    let c = linspace(
        Scalar::I64(0),
        Scalar::C128(Complex::new(2.0, 4.0)),
        3,
        true,
        None,
    )
    .unwrap();
    assert_eq!(
        v::<Complex<f64>>(&c),
        vec![
            Complex::new(0.0, 0.0),
            Complex::new(1.0, 2.0),
            Complex::new(2.0, 4.0)
        ]
    );
    let i = linspace(Scalar::I64(0), Scalar::I64(10), 4, true, Some(DType::I64)).unwrap();
    assert_eq!(v::<i64>(&i), vec![0, 3, 6, 10]);
    let (l, step) = linspace_with(Scalar::F64(1.0), Scalar::F64(2.0), 4, false, None).unwrap();
    close(&v::<f64>(&l), &[1.0, 1.25, 1.5, 1.75]);
    assert_eq!(step, Scalar::F64(0.25));
    assert_eq!(
        linspace(Scalar::F64(0.0), Scalar::F64(1.0), 0, true, None)
            .unwrap()
            .shape(),
        &[0]
    );

    let g = geomspace(Scalar::F64(-1.0), Scalar::F64(-1000.0), 4, true, None).unwrap();
    close(&v::<f64>(&g), &[-1.0, -10.0, -100.0, -1000.0]);
    let lg = logspace(
        Scalar::F64(0.0),
        Scalar::F64(3.0),
        4,
        true,
        Scalar::F64(2.0),
        None,
    )
    .unwrap();
    close(&v::<f64>(&lg), &[1.0, 2.0, 4.0, 8.0]);
    assert!(geomspace(Scalar::F64(0.0), Scalar::F64(1.0), 3, true, None).is_err());
    assert_eq!(
        linspace(Scalar::F64(f64::NAN), Scalar::F64(1.0), 3, true, None).err(),
        Some(Error::InvalidValue)
    );
}

#[test]
fn matrices_on_stacked_and_transposed_inputs() {
    let e = eye(3, Some(5), 2, DType::I32, Order::C).unwrap();
    assert_eq!(
        v::<i32>(&e),
        vec![0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1]
    );
    let ef = eye(3, Some(5), -1, DType::F64, Order::F).unwrap();
    assert!(ef.is_f_contiguous());
    assert_eq!(
        v::<f64>(&ef),
        vec![0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 1., 0., 0., 0.]
    );

    let t3 = i64s(&(1..19).collect::<Vec<_>>(), &[2, 3, 3]);
    assert_eq!(
        v::<i64>(&tril(&t3, -1).unwrap()),
        vec![0, 0, 0, 4, 0, 0, 7, 8, 0, 0, 0, 0, 13, 0, 0, 16, 17, 0]
    );
    assert_eq!(
        v::<i64>(&triu(&t3, 1).unwrap()),
        vec![0, 2, 3, 0, 0, 6, 0, 0, 0, 0, 11, 12, 0, 0, 15, 0, 0, 0]
    );

    let m = i64s(&(0..12).collect::<Vec<_>>(), &[3, 4]);
    assert_eq!(v::<i64>(&diag(&m.t(), 1).unwrap()), vec![4, 9]);
    assert_eq!(diag(&m, 5).unwrap().shape(), &[0]);
    let df = diagflat(&i64s(&[1, 2, 3, 4], &[2, 2]), -1).unwrap();
    assert_eq!(df.shape(), &[5, 5]);
    assert_eq!(v::<i64>(&df).iter().filter(|&&x| x != 0).count(), 4);
    assert_eq!(df.get_scalar(&[4, 3]).unwrap(), Scalar::I64(4));

    let vd = vander(
        &Array::from_vec(vec![1i32, 2, 3], &[3]).unwrap(),
        Some(4),
        false,
    )
    .unwrap();
    assert_eq!(vd.dtype(), INTP);
    assert_eq!(v::<i64>(&vd), vec![1, 1, 1, 1, 8, 4, 2, 1, 27, 9, 3, 1]);
    let msg = "x must be a one-dimensional array or sequence.";
    assert_eq!(
        vander(&m, None, false).err(),
        Some(Error::Value(msg.into()))
    );
}

#[test]
fn grids_indices_and_windows() {
    let (a, b, c) = (
        i64s(&[0, 1], &[2]),
        i64s(&[0, 1, 2], &[3]),
        i64s(&[0, 1, 2, 3], &[4]),
    );
    let g = meshgrid(&[&a, &b, &c], Indexing::Ij, true).unwrap();
    let shapes: Vec<_> = g.iter().map(|x| x.shape().to_vec()).collect();
    assert_eq!(shapes, vec![vec![2, 1, 1], vec![1, 3, 1], vec![1, 1, 4]]);
    let xy = meshgrid(&[&a, &b], Indexing::Xy, false).unwrap();
    assert_eq!(v::<i64>(&xy[0]), vec![0, 1, 0, 1, 0, 1]);
    assert_eq!(v::<i64>(&xy[1]), vec![0, 0, 1, 1, 2, 2]);

    let (r, c2) = tril_indices(3, 0, Some(4)).unwrap();
    assert_eq!(
        (v::<i64>(&r), v::<i64>(&c2)),
        (vec![0, 1, 1, 2, 2, 2], vec![0, 0, 1, 0, 1, 2])
    );
    let (r, c2) = triu_indices(3, 1, None).unwrap();
    assert_eq!(
        (v::<i64>(&r), v::<i64>(&c2)),
        (vec![0, 0, 1], vec![1, 2, 2])
    );

    let k = v::<f64>(&window(Window::Kaiser(14.0), 5).unwrap());
    let want = [
        7.726866835270368e-06,
        0.16493218754795194,
        1.0,
        0.16493218754795194,
        7.726866835270368e-06,
    ];
    for (g, w) in k.iter().zip(want) {
        assert!((g - w).abs() < 1e-12, "{k:?}");
    }
    assert_eq!(v::<f64>(&window(Window::Hanning, 1).unwrap()), vec![1.0]);
    let bl = v::<f64>(&window(Window::Blackman, 4).unwrap());
    for (g, w) in bl.iter().zip([0.0, 0.63, 0.63, 0.0]) {
        assert!((g - w).abs() < 1e-12, "{bl:?}");
    }
    assert_eq!(window(Window::Bartlett, 0).unwrap().shape(), &[0]);
}

#[test]
fn pad_modes_on_views() {
    let m = i64s(&[0, 1, 2, 3, 4, 5], &[2, 3]);
    let r = pad(&m, &[(1, 1), (2, 1)], PadMode::Reflect, Scalar::I64(0)).unwrap();
    assert_eq!(r.shape(), &[4, 6]);
    assert_eq!(
        v::<i64>(&r),
        vec![
            5, 4, 3, 4, 5, 4, 2, 1, 0, 1, 2, 1, 5, 4, 3, 4, 5, 4, 2, 1, 0, 1, 2, 1
        ]
    );
    let s = pad(&m, &[(1, 0), (1, 2)], PadMode::Symmetric, Scalar::I64(0)).unwrap();
    assert_eq!(
        v::<i64>(&s),
        vec![0, 0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 3, 3, 4, 5, 5, 4]
    );
    let w = pad(&m.t(), &[(1, 1), (0, 1)], PadMode::Wrap, Scalar::I64(0)).unwrap();
    assert_eq!(
        v::<i64>(&w),
        vec![2, 5, 2, 0, 3, 0, 1, 4, 1, 2, 5, 2, 0, 3, 0]
    );
    let e = Array::zeros(DType::F64, &[0, 2], Order::C).unwrap();
    let pe = pad(&e, &[(1, 1), (0, 0)], PadMode::Constant, Scalar::F64(7.0)).unwrap();
    assert_eq!(v::<f64>(&pe), vec![7.0; 4]);
}

#[test]
fn edit_ops_promote_and_reshape() {
    let ap = append(
        &Array::from_vec(vec![1i32, 2], &[2]).unwrap(),
        &Array::from_vec(vec![0.5], &[1]).unwrap(),
        None,
    )
    .unwrap();
    assert_eq!(v::<f64>(&ap), vec![1.0, 2.0, 0.5]);
    let m = i64s(&[0, 1, 2, 3, 4, 5], &[2, 3]);
    let ins = insert(&m, &[1], true, &i64s(&[9], &[1]), Some(1)).unwrap();
    assert_eq!(ins.shape(), &[2, 4]);
    assert_eq!(v::<i64>(&ins), vec![0, 9, 1, 2, 3, 9, 4, 5]);
    assert_eq!(v::<i64>(&delete(&m, &[0, 2], Some(1)).unwrap()), vec![1, 4]);
    assert!(matches!(
        delete(&m, &[3], Some(1)),
        Err(Error::IndexOutOfRange { .. })
    ));
    assert_eq!(
        v::<i64>(&resize(&i64s(&[1, 2, 3], &[3]), &[2, 4]).unwrap()),
        vec![1, 2, 3, 1, 2, 3, 1, 2]
    );
    let tz = trim_zeros(&i64s(&[0, 0, 1, 0, 2, 0, 0], &[7]), &[0], true, true).unwrap();
    assert_eq!(v::<i64>(&tz), vec![1, 0, 2]);

    let mut f = Array::zeros(DType::I64, &[7, 3], Order::C).unwrap();
    fill_diagonal_scalar(f.writer().unwrap(), Scalar::I64(5), true).unwrap();
    let want: Vec<i64> = (0..21).map(|i| if i % 4 == 0 { 5 } else { 0 }).collect();
    assert_eq!(v::<i64>(&f), want);
}

#[test]
fn selection_on_transposed_inputs() {
    let m = i64s(&[0, 1, 2, 3, 4, 5], &[2, 3]);
    let odd = bools(&[false, true, true, false, false, true], &[3, 2]); // m.T % 2 == 1
    let aw = argwhere(&odd).unwrap();
    assert_eq!(aw.shape(), &[3, 2]);
    assert_eq!(v::<i64>(&aw), vec![0, 1, 1, 0, 2, 1]);
    let gt2 = bools(&[false, true, false, true, false, true], &[3, 2]); // m.T > 2
    assert_eq!(v::<i64>(&extract(&gt2, &m.t()).unwrap()), vec![3, 4, 5]);
    let cp = compress(&bools(&[false, true], &[2]), &m, Some(0)).unwrap();
    assert_eq!((cp.shape(), v::<i64>(&cp)), (&[1, 3][..], vec![3, 4, 5]));

    let ch = choose(
        &i64s(&[0, 3, -1, 1], &[4]),
        &[i64s(&[1, 2, 3, 4], &[4]), i64s(&[10, 20, 30, 40], &[4])],
        IndexMode::Clip,
    )
    .unwrap();
    assert_eq!(v::<i64>(&ch), vec![1, 20, 3, 40]);
    let sel = select(
        &[
            bools(&[true, false, false], &[3]),
            bools(&[true, true, false], &[3]),
        ],
        &[i64s(&[1, 2, 3], &[3]), i64s(&[10, 20, 30], &[3])],
        Scalar::I64(-1),
    )
    .unwrap();
    assert_eq!(v::<i64>(&sel), vec![1, 20, -1]);

    let mut p = i64s(&[0, 1, 2, 3, 4], &[5]);
    put(
        p.writer().unwrap(),
        &i64s(&[-1, 7], &[2]),
        &i64s(&[90, 70], &[2]),
        IndexMode::Wrap,
    )
    .unwrap();
    assert_eq!(v::<i64>(&p), vec![0, 1, 70, 3, 90]);
    assert!(
        put(
            p.writer().unwrap(),
            &i64s(&[5], &[1]),
            &i64s(&[1], &[1]),
            IndexMode::Raise
        )
        .is_err()
    );

    let q = i64s(&[3, 1, 2, 9, 7, 8], &[2, 3]);
    let order = argsort(&q, Some(1), SortKind::Stable).unwrap();
    assert_eq!(
        v::<i64>(&take_along_axis(&q, &order, Some(1)).unwrap()),
        vec![1, 2, 3, 7, 8, 9]
    );
}

#[test]
fn index_conversion_and_bits() {
    let flat = ravel_multi_index(
        &[i64s(&[1, 2], &[2]), i64s(&[0, 3], &[2])],
        &[3, 4],
        IndexMode::Raise,
        true,
    )
    .unwrap();
    assert_eq!(v::<i64>(&flat), vec![1, 11]);
    let un = unravel_index(&i64s(&[5, 11], &[2]), &[3, 4], true).unwrap();
    assert_eq!(
        (v::<i64>(&un[0]), v::<i64>(&un[1])),
        (vec![2, 2], vec![1, 3])
    );
    assert!(
        ravel_multi_index(
            &[i64s(&[3], &[1]), i64s(&[0], &[1])],
            &[3, 4],
            IndexMode::Raise,
            false
        )
        .is_err()
    );
    assert!(unravel_index(&i64s(&[12], &[1]), &[3, 4], false).is_err());

    let bits = Array::from_vec(vec![1u8, 0, 1, 1, 0, 0, 0, 0, 1], &[9]).unwrap();
    assert_eq!(
        v::<u8>(&packbits(&bits, None, BitOrder::Little).unwrap()),
        vec![13, 1]
    );
    let five = Array::from_vec(vec![5u8], &[1]).unwrap();
    assert_eq!(
        v::<u8>(&unpackbits(&five, None, Some(-3), BitOrder::Little).unwrap()),
        vec![1, 0, 1, 0, 0]
    );
    let msg = "Expected an input array of unsigned byte data type";
    assert_eq!(
        unpackbits(&i64s(&[1], &[1]), None, None, BitOrder::Big).err(),
        Some(Error::Type(msg.into()))
    );
}

#[test]
fn casting_errors() {
    let mut dst = Array::zeros(DType::I32, &[2], Order::C).unwrap();
    let src = Array::from_vec(vec![1.5, 2.5], &[2]).unwrap();
    assert_eq!(
        copyto(dst.writer().unwrap(), &src, Casting::SameKind, None).err(),
        Some(Error::CastError {
            from: DType::F64,
            to: DType::I32
        })
    );
    copyto(dst.writer().unwrap(), &src, Casting::Unsafe, None).unwrap();
    assert_eq!(v::<i32>(&dst), vec![1, 2]);
    let bad_mask = i64s(&[1, 0], &[2]);
    let same = dst.copy(Order::C);
    assert!(matches!(
        copyto(dst.writer().unwrap(), &same, Casting::Safe, Some(&bad_mask)),
        Err(Error::IncompatibleDType { .. })
    ));
    assert!(astype_with(&src, DType::F32, CopyOrder::K, Casting::Safe, true).is_err());
    assert!(astype_with(&src, DType::C64, CopyOrder::K, Casting::Safe, true).is_err());
    let c = astype_with(&src.t(), DType::C128, CopyOrder::K, Casting::Safe, true).unwrap();
    assert_eq!(
        v::<Complex<f64>>(&c),
        vec![Complex::new(1.5, 0.0), Complex::new(2.5, 0.0)]
    );
}
