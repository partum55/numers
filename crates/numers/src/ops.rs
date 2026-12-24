//! `+`, `-`, `*`, `/` and unary `-` on `&Array`.

use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::Array;
use crate::ufunc::{Arg, Ufunc, call};

#[track_caller]
fn apply(op: Ufunc, args: &[Arg]) -> Array {
    match call(op, args, None) {
        Ok(done) => done.array,
        Err(e) => panic!("{e}"),
    }
}

macro_rules! binary {
    ($($(#[$doc:meta])* $trait:ident $method:ident $ufunc:ident;)*) => {$(
        $(#[$doc])*
        impl $trait for &Array {
            type Output = Array;

            #[track_caller]
            fn $method(self, rhs: &Array) -> Array {
                apply(Ufunc::$ufunc, &[Arg::Array(self), Arg::Array(rhs)])
            }
        }
    )*};
}

binary! {
    /// `&a + &b` is `np.add(a, b)`, with NumPy's broadcasting and dtype promotion. So are `-`,
    /// `*`, `/` (true division, as in NumPy: integers give `float64`) and unary `-`.
    ///
    /// # Panics
    /// An operator cannot return a `Result`, so, as in `ndarray`, these panic if the shapes
    /// cannot be broadcast together, and on every other error of the ufunc: a dtype without the
    /// operation (`-` on booleans), no memory for the result, or a floating-point error under an
    /// `ErrState` that raises. Call [`call`] to get the error instead.
    ///
    /// ```
    /// use numers::Array;
    ///
    /// let a = Array::from_vec(vec![1.0_f64, 2.0, 3.0], &[3])?;
    /// let b = Array::from_vec(vec![2.0_f64, 4.0, 8.0], &[3])?;
    /// assert_eq!((&a + &b).to_vec::<f64>(), Some(vec![3.0, 6.0, 11.0]));
    /// assert_eq!((&b - &a).to_vec::<f64>(), Some(vec![1.0, 2.0, 5.0]));
    /// assert_eq!((&a * &b).to_vec::<f64>(), Some(vec![2.0, 8.0, 24.0]));
    /// assert_eq!((&b / &a).to_vec::<f64>(), Some(vec![2.0, 2.0, 8.0 / 3.0]));
    /// assert_eq!((-&a).to_vec::<f64>(), Some(vec![-1.0, -2.0, -3.0]));
    /// # Ok::<(), numers::Error>(())
    /// ```
    ///
    /// ```should_panic
    /// use numers::{Array, DType, Order};
    ///
    /// let a = Array::zeros(DType::F64, &[3], Order::C).unwrap();
    /// let b = Array::zeros(DType::F64, &[4], Order::C).unwrap();
    /// let _ = &a + &b;
    /// ```
    Add add Add;
    /// `np.subtract(a, b)`; panics as `&a + &b` does.
    Sub sub Subtract;
    /// `np.multiply(a, b)`, elementwise; panics as `&a + &b` does.
    Mul mul Multiply;
    /// `np.divide(a, b)`; panics as `&a + &b` does.
    Div div Divide;
}

/// `np.negative(a)`; panics as `&a + &b` does.
impl Neg for &Array {
    type Output = Array;

    #[track_caller]
    fn neg(self) -> Array {
        apply(Ufunc::Negative, &[Arg::Array(self)])
    }
}
