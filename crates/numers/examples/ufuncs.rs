//! Elementwise math (ufuncs), reductions, and the floating-point error state.
//!
//! Run with `cargo run -p numers --example ufuncs`.

use numers::reduce::{ReduceOptions, Reduction, cumsum, reduce, reduce_with};
use numers::ufunc::{Arg, Ufunc, call};
use numers::{
    Array, DType, ErrAction, ErrState, Error, FpFlags, Order, Scalar, capture_events, with_errstate,
};

fn main() -> numers::Result<()> {
    let a = Array::from_vec(vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
    let b = Array::from_vec(vec![10.0_f64, 20.0, 30.0], &[3])?;

    // `a * 2 + b`: one `call` per ufunc. Shapes broadcast as in NumPy.
    let twice = call(Ufunc::Multiply, &[Arg::Array(&a), Arg::Int(2)], None)?.array;
    let c = call(Ufunc::Add, &[Arg::Array(&twice), Arg::Array(&b)], None)?.array;
    assert_eq!(
        c.to_vec::<f64>(),
        Some(vec![12.0, 24.0, 36.0, 18.0, 30.0, 42.0])
    );

    // NEP 50: a plain number keeps the array's dtype. int8 + 1 stays int8 ...
    let small = Array::from_vec(vec![1_i8, 2, 3], &[3])?;
    let plus = call(Ufunc::Add, &[Arg::Array(&small), Arg::Int(1)], None)?.array;
    assert_eq!(plus.dtype(), DType::I8);
    // ... and a float next to integers gives float64.
    let half = call(Ufunc::Add, &[Arg::Array(&small), Arg::Float(0.5)], None)?.array;
    assert_eq!(half.dtype(), DType::F64);

    // `out=`: write the result into an array you already have.
    let mut out = Array::zeros(DType::F64, &[2, 3], Order::C)?;
    call(Ufunc::Sqrt, &[Arg::Array(&a)], Some(out.writer().unwrap()))?;
    assert_eq!(out.get_scalar(&[1, 0])?, Scalar::F64(2.0));

    // Reductions. `axes: None` reduces everything, `Some(&[0])` collapses the rows.
    let total = reduce(&a, Reduction::Sum, None, false, 0)?;
    assert_eq!(total.get_scalar(&[])?, Scalar::F64(21.0));
    let cols = reduce(&a, Reduction::Sum, Some(&[0]), false, 0)?;
    assert_eq!(cols.to_vec::<f64>(), Some(vec![5.0, 7.0, 9.0]));
    let std = reduce(&a, Reduction::Std, Some(&[-1]), true, 1)?; // ddof = 1, keepdims
    assert_eq!(
        (std.shape(), std.get_scalar(&[0, 0])?),
        (&[2, 1][..], Scalar::F64(1.0))
    );
    // `np.argmax(a)` flattens `a` first; here you do it, then reduce the one axis left.
    let arg = reduce(&a.ravel(Order::C)?, Reduction::Argmax, None, false, 0)?;
    assert_eq!(arg.get_scalar(&[])?, Scalar::I64(5));

    // The rarer parameters live in `ReduceOptions`, as keyword arguments do in NumPy.
    let opts = ReduceOptions {
        dtype: Some(DType::I64),
        initial: Some(Scalar::I64(100)),
        ..Default::default()
    };
    let s = reduce_with(&small, Reduction::Sum, None, opts)?;
    assert_eq!(s.get_scalar(&[])?, Scalar::I64(106));
    let running = cumsum(&b, None, None, None)?;
    assert_eq!(running.to_vec::<f64>(), Some(vec![10.0, 30.0, 60.0]));

    // Floating-point errors. By default 1/0 warns on stderr and gives inf, as NumPy does.
    // `capture_events` collects the warnings instead of printing them.
    let zero = Array::from_vec(vec![0.0_f64], &[1])?;
    let (r, events) =
        capture_events(|| call(Ufunc::Divide, &[Arg::Float(1.0), Arg::Array(&zero)], None));
    assert_eq!(r?.array.get_scalar(&[0])?, Scalar::F64(f64::INFINITY));
    assert_eq!(events[0].message, "divide by zero encountered in divide");
    println!("captured: RuntimeWarning: {}", events[0].message);

    // `with_errstate` is `np.errstate`: here division by zero becomes an `Err`.
    let strict = ErrState {
        divide: ErrAction::Raise,
        ..ErrState::default()
    };
    let err = with_errstate(strict, || {
        call(Ufunc::Divide, &[Arg::Float(1.0), Arg::Array(&zero)], None)
    });
    assert!(matches!(err, Err(Error::FloatingPointError(f)) if f == FpFlags::DIVIDE));
    println!("with divide='raise': {}", err.unwrap_err());

    // Outside the closure the old state is back.
    assert_eq!(numers::get_err(), ErrState::default());
    Ok(())
}
