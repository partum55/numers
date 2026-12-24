//! Creating arrays, reading their elements, and choosing dtypes.
//!
//! Run with `cargo run -p numers --example arrays`.

use numers::create::{arange, eye, linspace};
use numers::{Array, DType, Operand, Order, Scalar, array_str, get_printoptions, promote_types};
use numers::{result_type, set_printoptions};

fn main() -> numers::Result<()> {
    // From a Vec you own: no copy, row-major (C order). The dtype comes from the element type.
    let mut a = Array::from_vec(vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
    assert_eq!(
        (a.dtype(), a.shape(), a.len()),
        (DType::F64, &[2, 3][..], 6)
    );
    println!("a =\n{}", array_str(&a, &get_printoptions()));

    // Filled arrays take the dtype as a value, like `np.zeros(shape, dtype)`.
    let z = Array::zeros(DType::I32, &[2, 2], Order::C)?;
    let f = Array::full(DType::F32, &[3], Scalar::F32(0.5), Order::C)?;
    assert_eq!(z.to_vec::<i32>(), Some(vec![0, 0, 0, 0]));
    assert_eq!(f.to_vec::<f32>(), Some(vec![0.5, 0.5, 0.5]));

    // Ranges. Start, stop and step are scalars; their dtypes decide the result's dtype.
    let r = arange(Scalar::I64(0), Scalar::I64(10), Scalar::I64(3), None)?;
    assert_eq!(r.to_vec::<i64>(), Some(vec![0, 3, 6, 9]));
    let x = linspace(Scalar::F64(0.0), Scalar::F64(1.0), 5, true, None)?;
    assert_eq!(x.to_vec::<f64>(), Some(vec![0.0, 0.25, 0.5, 0.75, 1.0]));
    let i = eye(3, None, 0, DType::F64, Order::C)?;
    println!("eye(3) =\n{}", array_str(&i, &get_printoptions()));

    // One element at a time: a `Scalar` is a typed value, tagged with its dtype.
    assert_eq!(a.get_scalar(&[1, 2])?, Scalar::F64(6.0));
    a.set_scalar(&[0, 0], Scalar::F64(10.0))?;
    assert_eq!(a.item_flat(0)?, Scalar::F64(10.0));

    // Contiguous data can be borrowed as a typed slice; the type must match the dtype.
    assert_eq!(
        a.as_slice::<f64>(),
        Some(&[10.0, 2.0, 3.0, 4.0, 5.0, 6.0][..])
    );
    assert_eq!(a.as_slice::<f32>(), None);

    // Casting makes a new array. NumPy's promotion rules pick the common dtype of two inputs.
    let ints = a.astype(DType::I64)?;
    assert_eq!(ints.to_vec::<i64>(), Some(vec![10, 2, 3, 4, 5, 6]));
    assert_eq!(promote_types(DType::I32, DType::F32)?, DType::F64);
    assert_eq!(promote_types(DType::U8, DType::I8)?, DType::I16);
    // NEP 50: a Python-style number next to an array does not widen the array's dtype.
    assert_eq!(
        result_type(&[Operand::Array(DType::F32), Operand::Float(1.0)])?,
        DType::F32
    );

    // Printing follows NumPy's print options, which are thread-local.
    let mut opts = get_printoptions();
    opts.precision = 3;
    set_printoptions(opts);
    let third = linspace(Scalar::F64(0.0), Scalar::F64(1.0), 4, true, None)?;
    assert_eq!(
        array_str(&third, &get_printoptions()),
        "[0.    0.333 0.667 1.   ]"
    );
    println!(
        "linspace(0, 1, 4) = {}",
        array_str(&third, &get_printoptions())
    );
    Ok(())
}
