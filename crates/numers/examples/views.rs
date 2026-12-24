//! Views, slicing, indexing and broadcasting.
//!
//! A view shares the memory of the array it came from: no element is copied, and a write
//! through one shows in the other, as in NumPy.
//!
//! Run with `cargo run -p numers --example views`.

use numers::create::arange;
use numers::index::{IndexItem, IndexOutput, IndexValue};
use numers::shape::{concatenate, stack};
use numers::ufunc::{Arg, Ufunc, call};
use numers::{Array, DType, Order, Scalar, array_str, broadcast_shapes, get_printoptions};

fn show(name: &str, a: &Array) {
    println!("{name} =\n{}", array_str(a, &get_printoptions()));
}

/// `start:stop:step` along one axis; `None` leaves that end open, as in `a[::2]`.
fn slice(start: Option<isize>, stop: Option<isize>, step: Option<isize>) -> IndexItem {
    IndexItem::Slice { start, stop, step }
}

fn main() -> numers::Result<()> {
    // 0..12 as a 3x4 matrix. `reshape` gives a view when no copy is needed.
    let flat = arange(Scalar::I64(0), Scalar::I64(12), Scalar::I64(1), None)?;
    let mut m = flat.reshape(&[3, 4]).expect("contiguous");
    assert!(m.shares_storage(&flat));
    show("m", &m);

    // Strides are in bytes: one row of 4 int64 is 32 bytes, one element 8.
    assert_eq!(m.strides(), &[32, 8]);

    // Transposing swaps the strides, nothing moves.
    let t = m.t();
    assert_eq!((t.shape(), t.strides()), (&[4, 3][..], &[8, 32][..]));
    assert!(!t.is_c_contiguous() && t.is_f_contiguous());

    // `m[1:, ::2]` with NumPy's indexing rules: a view on the same memory.
    let IndexOutput::Array(mut sub) =
        m.get(&[slice(Some(1), None, None), slice(None, None, Some(2))])?
    else {
        unreachable!("a slice gives an array")
    };
    assert_eq!(sub.shape(), &[2, 2]);
    assert_eq!(sub.copy(Order::C).to_vec::<i64>(), Some(vec![4, 6, 8, 10]));

    // Writing through the view changes `m` too.
    sub.set_scalar(&[0, 0], Scalar::I64(-4))?;
    assert_eq!(m.get_scalar(&[1, 0])?, Scalar::I64(-4));

    // An integer index drops the axis; indexing every axis gives a scalar.
    let IndexOutput::Scalar(v) = m.get(&[IndexItem::Int(2), IndexItem::Int(-1)])? else {
        unreachable!("all axes indexed")
    };
    assert_eq!(v, Scalar::I64(11));

    // Fancy and boolean indexing copy, like in NumPy. `m[m > 8] = 0`:
    let mask = call(Ufunc::Greater, &[Arg::Array(&m), Arg::Int(8)], None)?.array;
    m.set(
        &[IndexItem::BoolMask(mask)],
        IndexValue::Scalar(Scalar::I64(0)),
    )?;
    show("m after m[m > 8] = 0", &m);
    assert_eq!(
        m.as_slice::<i64>(),
        Some(&[0, 1, 2, 3, -4, 5, 6, 7, 8, 0, 0, 0][..])
    );

    // Broadcasting: a row of 4 stretches to 3x4 with stride 0 along the new axis.
    assert_eq!(&*broadcast_shapes(&[3, 4], &[4])?, &[3, 4]);
    let row = Array::from_vec(vec![10_i64, 20, 30, 40], &[4])?;
    let rows = row.broadcast_to(&[3, 4])?;
    assert_eq!(rows.strides(), &[0, 8]);
    assert_eq!(rows.get_scalar(&[2, 3])?, Scalar::I64(40));

    // Joining always makes a new array.
    let a = Array::from_vec(vec![1.0_f64, 2.0], &[2])?;
    let b = Array::from_vec(vec![3.0_f64, 4.0], &[2])?;
    let ab = concatenate(&[&a, &b], Some(0))?;
    let st = stack(&[&a, &b], 0)?;
    assert_eq!(ab.to_vec::<f64>(), Some(vec![1.0, 2.0, 3.0, 4.0]));
    assert_eq!((st.shape(), st.dtype()), (&[2, 2][..], DType::F64));
    show("stack([a, b])", &st);
    Ok(())
}
