//! Linear algebra: products, solving systems, decompositions and least squares.
//!
//! Run with `cargo run -p numers --example linalg`.

use numers::linalg::{det, eigh, inv, lstsq, matmul, norm, solve, svd};
use numers::testing::assert_allclose;
use numers::ufunc::{Arg, Ufunc, call};
use numers::{Array, array_str, get_printoptions};

fn close(a: &Array, b: &Array) {
    // rtol and atol as in `numpy.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)`.
    if let Err(diff) = assert_allclose(a, b, 1e-12, 1e-12, true, true) {
        panic!("{diff}");
    }
}

/// The value of a 0-d result, such as a determinant or a norm.
fn value(a: &Array) -> f64 {
    a.get_scalar(&[])
        .ok()
        .and_then(|s| s.to_f64())
        .expect("a 0-d float")
}

fn main() -> numers::Result<()> {
    let a = Array::from_vec(vec![3.0_f64, 1.0, 1.0, 2.0], &[2, 2])?;
    let b = Array::from_vec(vec![9.0_f64, 8.0], &[2])?;

    // `a @ b` and the solution of `a x = b`.
    let ab = matmul(&a, &b)?;
    assert_eq!(ab.to_vec::<f64>(), Some(vec![35.0, 25.0]));
    let x = solve(&a, &b)?;
    close(&x, &Array::from_vec(vec![2.0, 3.0], &[2])?);
    println!("solve(a, b) = {}", array_str(&x, &get_printoptions()));

    // Determinant and inverse: inv(a) @ a is the identity.
    assert!((value(&det(&a)?) - 5.0).abs() < 1e-12);
    let eye = matmul(&inv(&a)?, &a)?;
    close(&eye, &Array::from_vec(vec![1.0, 0.0, 0.0, 1.0], &[2, 2])?);

    // A singular matrix is an error, not a matrix of infinities.
    let singular = Array::from_vec(vec![1.0_f64, 2.0, 2.0, 4.0], &[2, 2])?;
    assert_eq!(inv(&singular).unwrap_err(), numers::Error::Singular);

    // Symmetric eigendecomposition: eigenvalues ascending, eigenvectors in the columns.
    let (w, v) = eigh(&a, false)?;
    println!("eigenvalues = {}", array_str(&w, &get_printoptions()));
    assert_eq!(v.shape(), &[2, 2]);

    // SVD: u @ diag(s) @ vh rebuilds the matrix.
    // `u * s` scales column j of u by s[j], which is `u @ diag(s)`.
    let (u, s, vh) = svd(&a, false)?;
    let us = call(Ufunc::Multiply, &[Arg::Array(&u), Arg::Array(&s)], None)?.array;
    close(&matmul(&us, &vh)?, &a);

    // Least squares: the line y = c0 + c1 * t through four points.
    let design = Array::from_vec(vec![1.0_f64, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0], &[4, 2])?;
    let y = Array::from_vec(vec![1.0_f64, 3.0, 5.0, 7.0], &[4])?;
    let fit = lstsq(&design, &y, None)?;
    close(&fit.x, &Array::from_vec(vec![1.0, 2.0], &[2])?);
    assert_eq!(fit.rank, 2);

    // Norms: Frobenius by default, like `np.linalg.norm(a)`.
    let n = value(&norm(&a, None, None, false)?);
    assert!((n - 15.0_f64.sqrt()).abs() < 1e-12);
    Ok(())
}
