//! Public-surface tests for `numers::linalg`: result dtype promotion, transposed and
//! negative-stride operands, 10-D batching, complex inputs, empty matrices, and error variants.
//! Expected values come from NumPy 2.3.

use numers::linalg::{self, EinsumOptimize, MatrixNormOrd, NormOrd};
use numers::{Array, Casting, Complex, CopyOrder, DType, Error, Order, RawBool, Scalar};

/// Every element (C order) as `(re, im)`; ints and bools widen to f64.
fn cz(a: &Array) -> Vec<(f64, f64)> {
    (0..a.len())
        .map(|i| {
            let c = a.item_flat(i).unwrap().to_c128().unwrap();
            (c.re, c.im)
        })
        .collect()
}

fn reals(a: &Array) -> Vec<f64> {
    cz(a).into_iter().map(|(re, _)| re).collect()
}

fn close(got: &[f64], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len(), "{got:?} vs {want:?}");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= tol, "{got:?} vs {want:?}");
    }
}

fn cclose(got: &[(f64, f64)], want: &[(f64, f64)], tol: f64) {
    assert_eq!(got.len(), want.len(), "{got:?} vs {want:?}");
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g.0 - w.0).abs() <= tol && (g.1 - w.1).abs() <= tol,
            "{got:?} vs {want:?}"
        );
    }
}

fn f64a(v: &[f64], shape: &[usize]) -> Array {
    Array::from_vec(v.to_vec(), shape).unwrap()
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

fn ones(dtype: DType, shape: &[usize]) -> Array {
    Array::ones(dtype, shape, Order::C).unwrap()
}

#[test]
fn matmul_dtype_promotion() {
    let i = Array::from_vec(vec![1_i32, 2, 3, 4], &[2, 2]).unwrap();
    let p = linalg::matmul(&i, &i).unwrap();
    assert_eq!(p.dtype(), DType::I32);
    assert_eq!(p.to_vec::<i32>().unwrap(), [7, 10, 15, 22]);

    let b = Array::from_vec(
        [true, false, true, true].map(RawBool::from).to_vec(),
        &[2, 2],
    )
    .unwrap();
    let p = linalg::matmul(&b, &b).unwrap();
    assert_eq!(p.dtype(), DType::Bool);
    assert_eq!(reals(&p), [1.0, 0.0, 1.0, 1.0]);

    let pairs = [
        (DType::I64, DType::F32, DType::F64),
        (DType::F32, DType::C64, DType::C64),
        (DType::U8, DType::I8, DType::I16),
    ];
    for (a, b, want) in pairs {
        let p = linalg::matmul(&ones(a, &[2, 2]), &ones(b, &[2, 2])).unwrap();
        assert_eq!(p.dtype(), want, "{a:?} @ {b:?}");
        assert_eq!(reals(&p), [2.0; 4]);
    }
}

#[test]
fn matmul_strided_and_10d_batch() {
    let a = f64a(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[2, 3]);
    let at = a.t();
    let at_rev = at.slice(0, 2, -1, 3).unwrap();
    let p = linalg::matmul(&at_rev, &a).unwrap();
    assert_eq!(p.shape(), [3, 3]);
    assert_eq!(
        reals(&p),
        [15.0, 22.0, 29.0, 12.0, 17.0, 22.0, 9.0, 12.0, 15.0]
    );

    let mut shape = vec![2];
    shape.extend([1; 7]);
    shape.extend([2, 2]);
    let big = f64a(&(0..8).map(f64::from).collect::<Vec<_>>(), &shape);
    let m = f64a(&[0.0, 1.0, 2.0, 3.0], &[2, 2]);
    let p = linalg::matmul(&big, &m).unwrap();
    assert_eq!(p.shape(), &shape[..]);
    assert_eq!(reals(&p), [2.0, 3.0, 6.0, 11.0, 10.0, 19.0, 14.0, 27.0]);
}

/// Wide matrices, whose rows are added up by blocks of columns: the last block is a partial one.
#[test]
fn vector_times_wide_matrix() {
    for (m, k) in [(3, 5000), (7, 9000)] {
        let x = f64a(
            &(0..m * k)
                .map(|i| (i % 97) as f64 - 48.0)
                .collect::<Vec<_>>(),
            &[m, k],
        );
        let w = f64a(&(0..m).map(|i| i as f64 + 1.0).collect::<Vec<_>>(), &[m]);
        let got = reals(&linalg::matmul(&w, &x).unwrap());
        let xs = reals(&x);
        for (j, g) in got.iter().enumerate() {
            let want: f64 = (0..m).map(|i| (i as f64 + 1.0) * xs[i * k + j]).sum();
            assert_eq!(*g, want, "column {j}");
        }
    }
}

/// `x @ v` by plain loops, to check the matrix-vector kernels against.
fn naive_matvec(x: &Array, v: &Array) -> numers::Result<Array> {
    let (xs, vs) = (reals(x), reals(v));
    let k = vs.len();
    let out: Vec<f64> = xs
        .chunks(k)
        .map(|r| r.iter().zip(&vs).map(|(a, b)| a * b).sum())
        .collect();
    Ok(f64a(&out, &[out.len()]))
}

/// `x.T @ y` and `y @ x.T` big enough for faer, where `x.T` goes in as a view: the same as with copies.
#[test]
fn matmul_of_big_transposes_matches_copies() {
    let (n, k) = (300, 40);
    let x = f64a(
        &(0..n * k)
            .map(|i| ((i * 7919) % 1000) as f64 / 7.0)
            .collect::<Vec<_>>(),
        &[n, k],
    );
    let v = f64a(
        &(0..n).map(|i| (i % 13) as f64 - 6.0).collect::<Vec<_>>(),
        &[n],
    );
    let k_vec = f64a(
        &(0..k).map(|i| i as f64 * 0.5 - 3.0).collect::<Vec<_>>(),
        &[k],
    );
    let xt = x.t();
    let copy = xt.copy(Order::C);
    for (got, want) in [
        (linalg::matmul(&xt, &v), linalg::matmul(&copy, &v)),
        (linalg::matmul(&x, &k_vec), naive_matvec(&x, &k_vec)),
        (
            linalg::matmul(&v, &x),
            linalg::matmul(&v, &x.copy(Order::F)),
        ),
        (linalg::matmul(&k_vec, &xt), naive_matvec(&x, &k_vec)),
        (linalg::matmul(&xt, &x), linalg::matmul(&copy, &x)),
        (linalg::matmul(&x, &xt), linalg::matmul(&x, &copy)),
        (
            linalg::matmul(
                &xt.astype(DType::F32).unwrap(),
                &x.astype(DType::F32).unwrap(),
            ),
            linalg::matmul(
                &copy.astype(DType::F32).unwrap(),
                &x.astype(DType::F32).unwrap(),
            ),
        ),
    ] {
        let (got, want) = (got.unwrap(), want.unwrap());
        assert_eq!(got.shape(), want.shape());
        let (g, w) = (reals(&got), reals(&want));
        for (g, w) in g.iter().zip(&w) {
            assert!((g - w).abs() <= 1e-9 * w.abs().max(1.0), "{g} != {w}");
        }
    }
}

#[test]
fn products_empty_and_complex() {
    let p = linalg::dot(&ones(DType::F64, &[2, 0]), &ones(DType::F64, &[0, 3])).unwrap();
    assert_eq!(p.shape(), [2, 3]);
    assert_eq!(reals(&p), [0.0; 6]);

    let a = c128(&[(1.0, 2.0), (3.0, -1.0)], &[2]);
    let b = c128(&[(2.0, -1.0), (0.0, 1.0)], &[2]);
    cclose(&cz(&linalg::vdot(&a, &b).unwrap()), &[(-1.0, -2.0)], 1e-12);
    let a = c128(&[(1.0, 1.0), (2.0, 0.0)], &[2]);
    let b = c128(&[(0.0, 1.0), (1.0, 0.0)], &[2]);
    cclose(
        &cz(&linalg::vecdot(&a, &b, -1).unwrap()),
        &[(3.0, 1.0)],
        1e-12,
    );

    let k = linalg::kron(
        &Array::from_vec(vec![1_i32, 2], &[2]).unwrap(),
        &f64a(&[1.0, 10.0], &[2]),
    )
    .unwrap();
    assert_eq!(k.dtype(), DType::F64);
    assert_eq!(reals(&k), [1.0, 10.0, 2.0, 20.0]);

    let o = linalg::outer(
        &Array::from_vec(vec![1_i64, 2], &[2]).unwrap(),
        &Array::from_vec([true, false].map(RawBool::from).to_vec(), &[2]).unwrap(),
    )
    .unwrap();
    assert_eq!(o.dtype(), DType::I64);

    let x = Array::from_vec(vec![1_i64, 0, 0], &[3]).unwrap();
    let y = Array::from_vec(vec![0_i64, 1, 0], &[3]).unwrap();
    let c = linalg::cross(&x, &y, -1).unwrap();
    assert_eq!(c.dtype(), DType::I64);
    assert_eq!(c.to_vec::<i64>().unwrap(), [0, 0, 1]);
    let c = linalg::cross(
        &f64a(&[1.0, 2.0, 3.0], &[3]),
        &f64a(&[4.0, 5.0, 6.0], &[3]),
        -1,
    )
    .unwrap();
    assert_eq!(reals(&c), [-3.0, 6.0, -3.0]);
}

#[test]
fn einsum_basic_specs() {
    let a = f64a(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[2, 3]);
    let b = f64a(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[3, 2]);
    let es = |s: &str, ops: &[&Array]| {
        linalg::einsum(
            s,
            ops,
            EinsumOptimize::None,
            CopyOrder::K,
            None,
            Casting::Safe,
        )
        .unwrap()
    };
    assert_eq!(reals(&es("ij,jk->ik", &[&a, &b])), [10.0, 13.0, 28.0, 40.0]);
    let sq = f64a(&(0..9).map(f64::from).collect::<Vec<_>>(), &[3, 3]);
    let t = es("ii->", &[&sq]);
    assert_eq!(t.ndim(), 0);
    assert_eq!(reals(&t), [12.0]);
    let tr = es("ij->ji", &[&a]);
    assert_eq!(tr.shape(), [3, 2]);
    assert_eq!(reals(&tr), [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
}

#[test]
fn det_inv_solve() {
    let i = Array::from_vec(vec![2_i64, 1, 1, 3], &[2, 2]).unwrap();
    let d = linalg::det(&i).unwrap();
    assert_eq!((d.dtype(), d.ndim()), (DType::F64, 0));
    close(&reals(&d), &[5.0], 1e-12);
    let f = Array::from_vec(vec![2.0_f32, 1.0, 1.0, 3.0], &[2, 2]).unwrap();
    assert_eq!(linalg::det(&f).unwrap().dtype(), DType::F32);
    close(
        &reals(&linalg::det(&ones(DType::F64, &[0, 0])).unwrap()),
        &[1.0],
        0.0,
    );

    let mut shape = vec![2];
    shape.extend([1; 7]);
    shape.extend([2, 2]);
    let batch = f64a(&[1.0, 1.0, 2.0, 4.0, 5.0, 5.0, 6.0, 8.0], &shape);
    let d = linalg::det(&batch).unwrap();
    assert_eq!(d.shape(), &shape[..8]);
    close(&reals(&d), &[2.0, 10.0], 1e-12);

    let c = c128(&[(1.0, 1.0), (2.0, 0.0), (3.0, 0.0), (4.0, -1.0)], &[2, 2]);
    cclose(&cz(&linalg::det(&c).unwrap()), &[(-1.0, 3.0)], 1e-12);
    let inv = linalg::inv(&c).unwrap();
    assert_eq!(inv.dtype(), DType::C128);
    cclose(
        &cz(&inv),
        &[(-0.7, -1.1), (0.2, 0.6), (0.3, 0.9), (0.2, -0.4)],
        1e-12,
    );

    let a = f64a(&[3.0, 1.0, 1.0, 2.0], &[2, 2]).t();
    close(
        &reals(&linalg::solve(&a, &f64a(&[9.0, 8.0], &[2])).unwrap()),
        &[2.0, 3.0],
        1e-12,
    );

    let p =
        linalg::matrix_power(&Array::from_vec(vec![1_i64, 1, 1, 0], &[2, 2]).unwrap(), 10).unwrap();
    assert_eq!(p.dtype(), DType::I64);
    assert_eq!(p.to_vec::<i64>().unwrap(), [89, 55, 55, 34]);
    let p = linalg::matrix_power(&f64a(&[2.0, 0.0, 0.0, 4.0], &[2, 2]), -1).unwrap();
    close(&reals(&p), &[0.5, 0.0, 0.0, 0.25], 1e-15);
}

#[test]
fn decompositions() {
    let h = c128(&[(2.0, 0.0), (1.0, -1.0), (1.0, 1.0), (3.0, 0.0)], &[2, 2]);
    let (w, v) = linalg::eigh(&h, false).unwrap();
    assert_eq!((w.dtype(), v.dtype()), (DType::F64, DType::C128));
    close(&reals(&w), &[1.0, 4.0], 1e-12);
    close(
        &reals(&linalg::eigvalsh(&h, false).unwrap()),
        &[1.0, 4.0],
        1e-12,
    );

    let rot = f64a(&[0.0, -1.0, 1.0, 0.0], &[2, 2]);
    let e = linalg::eig(&rot).unwrap();
    assert_eq!(e.eigenvalues.dtype(), DType::C128);
    cclose(&cz(&e.eigenvalues), &[(0.0, 1.0), (0.0, -1.0)], 1e-12);

    let l = linalg::cholesky(&f64a(&[4.0, 2.0, 2.0, 3.0], &[2, 2]), false).unwrap();
    close(
        &reals(&l),
        &[2.0, 0.0, 1.0, std::f64::consts::SQRT_2],
        1e-12,
    );

    close(
        &reals(&linalg::svdvals(&f64a(&[3.0, 0.0, 4.0, 5.0], &[2, 2])).unwrap()),
        &[6.70820393249937, 2.2360679774997894],
        1e-12,
    );
    let c = Array::from_vec(
        vec![
            Complex {
                re: 1.0_f32,
                im: 1.0,
            },
            Complex::default(),
            Complex::default(),
            Complex { re: 2.0, im: 0.0 },
        ],
        &[2, 2],
    )
    .unwrap();
    assert_eq!(linalg::svdvals(&c).unwrap().dtype(), DType::F32);

    let sing = f64a(&[1.0, 2.0, 2.0, 4.0], &[2, 2]);
    close(
        &reals(&linalg::matrix_rank(&sing, None, false).unwrap()),
        &[1.0],
        0.0,
    );
    close(
        &reals(&linalg::pinv(&sing, None, false).unwrap()),
        &[0.04, 0.08, 0.08, 0.16],
        1e-12,
    );
    close(
        &reals(&linalg::cond(&f64a(&[1.0, 0.0, 0.0, 4.0], &[2, 2]), None).unwrap()),
        &[4.0],
        1e-12,
    );

    let ls = linalg::lstsq(
        &f64a(&[1.0, 0.0, 1.0, 1.0, 1.0, 2.0], &[3, 2]),
        &f64a(&[1.0, 2.0, 2.0], &[3]),
        None,
    )
    .unwrap();
    close(&reals(&ls.x), &[1.1666666666666659, 0.5], 1e-12);
    close(&reals(&ls.residuals), &[0.16666666666666677], 1e-12);
    assert_eq!(ls.rank, 2);
    close(
        &reals(&ls.s),
        &[2.6762431989952598, 0.9152717300515844],
        1e-12,
    );
}

#[test]
fn norms_and_trace_dtypes() {
    let f = Array::from_vec(vec![3.0_f32, 4.0], &[2]).unwrap();
    let n = linalg::norm(&f, None, None, false).unwrap();
    assert_eq!(n.dtype(), DType::F32);
    close(&reals(&n), &[5.0], 1e-6);
    let c = c128(&[(3.0, 4.0), (0.0, 0.0)], &[2]);
    let n = linalg::norm(&c, None, None, false).unwrap();
    assert_eq!(n.dtype(), DType::F64);
    close(&reals(&n), &[5.0], 1e-12);

    let m = Array::from_vec(vec![1_i64, 2, 3, 4], &[2, 2]).unwrap();
    close(
        &reals(&linalg::norm(&m, Some(NormOrd::Fro), None, false).unwrap()),
        &[5.477225575051661],
        1e-12,
    );
    close(
        &reals(&linalg::norm(&m, Some(1.0.into()), None, false).unwrap()),
        &[6.0],
        1e-12,
    );
    close(
        &reals(&linalg::matrix_norm(&m, MatrixNormOrd::NegInf, false).unwrap()),
        &[3.0],
        1e-12,
    );

    let i8m = Array::from_vec(vec![1_i8, 2, 3, 4], &[2, 2]).unwrap();
    assert_eq!(
        linalg::trace(&i8m, 0, 0, 1, None).unwrap().dtype(),
        DType::I64
    );
    let u8m = Array::from_vec(vec![1_u8, 2, 3, 4], &[2, 2]).unwrap();
    assert_eq!(
        linalg::trace(&u8m, 0, 0, 1, None).unwrap().dtype(),
        DType::U64
    );
    let sq = Array::from_vec((0..9).collect::<Vec<i64>>(), &[3, 3]).unwrap();
    assert_eq!(reals(&linalg::trace(&sq, 1, 0, 1, None).unwrap()), [6.0]);
}

#[test]
fn small_pivots_are_not_singular() {
    for d in [1e-17, 1e-200] {
        let a = f64a(&[1.0, 0.0, 0.0, d], &[2, 2]);
        let x = linalg::solve(&a, &f64a(&[1.0, d], &[2])).unwrap();
        close(&reals(&x), &[1.0, 1.0], 1e-15);
        let i = linalg::inv(&a).unwrap();
        assert!((reals(&i)[3] * d - 1.0).abs() < 1e-15, "{i:?}");
        linalg::cholesky(&a, false).unwrap();
    }
    for v in [
        vec![0.0; 9],
        vec![1.0; 9],
        vec![0.0, 1.0, 2.0, 0.0, 3.0, 4.0, 0.0, 5.0, 7.0],
        // Exactly 0 only when the sums are taken in LAPACK's order.
        (1..=9).map(f64::from).collect(),
    ] {
        let a = f64a(&v, &[3, 3]);
        assert_eq!(linalg::inv(&a).unwrap_err(), Error::Singular, "{v:?}");
    }
}

#[test]
fn error_variants() {
    let sing = f64a(&[1.0, 2.0, 2.0, 4.0], &[2, 2]);
    assert_eq!(linalg::inv(&sing).unwrap_err(), Error::Singular);
    let isng = Array::from_vec(vec![1_i64, 2, 2, 4], &[2, 2]).unwrap();
    assert_eq!(
        linalg::matrix_power(&isng, -1).unwrap_err(),
        Error::Singular
    );
    assert_eq!(
        linalg::cholesky(&f64a(&[1.0, 2.0, 2.0, 1.0], &[2, 2]), false).unwrap_err(),
        Error::NotPositiveDefinite
    );
    assert!(linalg::matmul(&ones(DType::F64, &[2, 3]), &ones(DType::F64, &[2, 3])).is_err());
    let zero_d = Array::from_scalar(Scalar::F64(1.0)).unwrap();
    assert!(linalg::matmul(&zero_d, &ones(DType::F64, &[2])).is_err());
    assert!(linalg::solve(&ones(DType::F64, &[2, 3]), &ones(DType::F64, &[2])).is_err());
    assert!(linalg::det(&ones(DType::F64, &[3])).is_err());
    assert!(linalg::cross(&ones(DType::F64, &[4]), &ones(DType::F64, &[4]), -1).is_err());
}
