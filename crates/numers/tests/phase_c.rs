//! Core additions made for the Python layer (Phase C).

use numers::ufunc::{Input, Ufunc, call_dtype, compare_dtype};
use numers::{Array, Casting, DType, Scalar};

#[test]
fn ufunc_dtype_runs_the_loop_in_dtype() {
    let a = Array::from_vec(vec![1i32, 2, 3], &[3]).unwrap();
    let b = Array::from_vec(vec![0.5f64, 0.5, 0.5], &[3]).unwrap();
    let args = [Input::Array(&a), Input::Array(&b)];
    let done = call_dtype(Ufunc::Add, &args, DType::F32, None, None, Casting::SameKind).unwrap();
    assert_eq!(done.array.dtype(), DType::F32);
    assert_eq!(done.array.to_vec::<f32>(), Some(vec![1.5, 2.5, 3.5]));
    // float64 -> int64 is not same_kind.
    assert!(call_dtype(Ufunc::Add, &args, DType::I64, None, None, Casting::SameKind).is_err());
    let s = [Input::Scalar(Scalar::I16(7)), Input::Int(2)];
    let done = call_dtype(Ufunc::Multiply, &s, DType::I64, None, None, Casting::Safe).unwrap();
    assert_eq!(done.array.dtype(), DType::I64);
}

#[test]
fn out_of_range_python_ints_compare_exactly() {
    let a = Array::from_vec(vec![1i8, -2], &[2]).unwrap();
    let run = compare_dtype(DType::I8, 300);
    let args = [Input::Array(&a), Input::Int(300)];
    let done = call_dtype(Ufunc::Less, &args, run, None, None, Casting::SameKind).unwrap();
    assert_eq!(done.array.dtype(), DType::Bool);
    assert_eq!(bools(&done.array), vec![true, true]);
    let u = Array::from_vec(vec![0u64, u64::MAX], &[2]).unwrap();
    let run = compare_dtype(DType::U64, -1);
    let done = call_dtype(
        Ufunc::Greater,
        &[Input::Array(&u), Input::Int(-1)],
        run,
        None,
        None,
        Casting::SameKind,
    )
    .unwrap();
    assert_eq!(bools(&done.array), vec![true, true]);
}

fn bools(a: &Array) -> Vec<bool> {
    let mut v = Vec::new();
    a.for_each_scalar(|_, s| v.push(s.to_bool())).unwrap();
    v
}
