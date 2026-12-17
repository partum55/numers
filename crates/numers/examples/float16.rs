//! Half-precision floats (`float16`): stored in 2 bytes, computed through `f32` as NumPy does.
//!
//! Run with `cargo run -p numers --example float16`.

use numers::reduce::{Reduction, reduce};
use numers::ufunc::{Arg, Ufunc, call};
use numers::{
    Array, DType, Scalar, array_str, capture_events, f16, get_printoptions, promote_types,
};

fn main() -> numers::Result<()> {
    // `f16` is the element type. It holds about 3 decimal digits and tops out at 65504.
    let x = f16::from_f64(0.1);
    assert_eq!(x.to_f64(), 0.0999755859375); // the nearest float16 to 0.1
    assert_eq!(x.to_string(), "0.1"); // shortest digits that read back as the same value
    assert_eq!(f16::from_f64(2049.0).to_f64(), 2048.0); // integers above 2048 lose their last bit
    assert_eq!(f16::MAX.to_f64(), 65504.0);

    let a = Array::from_vec(
        vec![
            f16::from_f64(0.1),
            f16::from_f64(1000.0),
            f16::from_f64(60000.0),
        ],
        &[3],
    )?;
    assert_eq!((a.dtype(), a.itemsize()), (DType::F16, 2));
    println!("a = {}", array_str(&a, &get_printoptions()));

    // Arithmetic keeps float16. 60000 * 2 does not fit, so it overflows to inf with a warning.
    let (twice, events) =
        capture_events(|| call(Ufunc::Multiply, &[Arg::Array(&a), Arg::Int(2)], None));
    let twice = twice?.array;
    assert_eq!(twice.dtype(), DType::F16);
    assert_eq!(twice.get_scalar(&[2])?, Scalar::F16(f16::INFINITY));
    assert_eq!(events[0].message, "overflow encountered in multiply");
    println!("a * 2 = {}", array_str(&twice, &get_printoptions()));

    // The sum is float16 too: 61000 rounds to the nearest float16, 60992.
    let s = reduce(&a, Reduction::Sum, None, false, 0)?;
    assert_eq!(s.get_scalar(&[])?, Scalar::F16(f16::from_f64(60992.0)));

    // Next to a wider type, float16 widens: with float32 it becomes float32.
    assert_eq!(promote_types(DType::F16, DType::F32)?, DType::F32);
    assert_eq!(promote_types(DType::F16, DType::I8)?, DType::F16);
    assert_eq!(promote_types(DType::F16, DType::I16)?, DType::F32);

    // Cast to float32 to get the stored values back exactly.
    let wide = a.astype(DType::F32)?;
    assert_eq!(
        wide.to_vec::<f32>(),
        Some(vec![0.099975586, 1000.0, 60000.0])
    );
    Ok(())
}
