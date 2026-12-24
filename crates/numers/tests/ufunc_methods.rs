//! Reductions of every binary ufunc, the integer loops, and the mixed and generalized ufuncs.

use numers::reduce::{NanOp, ReduceOptions, nan_reduce_with};
use numers::ufunc::{Arg, Gufunc, GufuncOptions, MixedUfunc, Ufunc, call};
use numers::{Array, Casting, Complex, DType, Order, RawBool, Scalar};

fn ints(v: &[i64], shape: &[usize]) -> Array {
    Array::from_vec(v.to_vec(), shape).unwrap()
}

fn floats(v: &[f64]) -> Array {
    Array::from_vec(v.to_vec(), &[v.len()]).unwrap()
}

#[test]
fn reductions_follow_the_order_and_the_identity() {
    let a = ints(&[10, 1, 2, 20, 3, 4], &[2, 3]);
    let plain = ReduceOptions::default;
    let r = Ufunc::Subtract.reduce(&a, Some(&[1]), plain()).unwrap();
    assert_eq!(r.to_vec::<i64>(), Some(vec![7, 13]));
    assert!(Ufunc::Subtract.reduce(&a, Some(&[0, 1]), plain()).is_err());
    let r = Ufunc::Hypot
        .reduce(&floats(&[-3.0]), None, plain())
        .unwrap();
    assert_eq!(r.get_scalar(&[]).unwrap(), Scalar::F64(3.0));
    let empty = Array::zeros(DType::F64, &[0], Order::C).unwrap();
    assert!(Ufunc::Arctan2.reduce(&empty, None, plain()).is_err());

    let mask = Array::from_vec([true, false, true].map(RawBool::from).to_vec(), &[3]).unwrap();
    let opts = ReduceOptions {
        where_: Some(&mask),
        initial: Some(Scalar::I64(100)),
        ..plain()
    };
    let r = Ufunc::Subtract.reduce(&a, Some(&[1]), opts).unwrap();
    assert_eq!(r.to_vec::<i64>(), Some(vec![88, 76]));
}

#[test]
fn first_element_passes_through_out() {
    let mut out = Array::zeros(DType::I64, &[], Order::C).unwrap();
    let opts = ReduceOptions {
        out: Some(out.writer().unwrap()),
        ..Default::default()
    };
    Ufunc::Divide
        .reduce(&floats(&[7.5, 0.5]), None, opts)
        .unwrap();
    assert_eq!(out.get_scalar(&[]).unwrap(), Scalar::I64(14));
}

#[test]
fn reduceat_and_negative_powers() {
    let a = ints(&[1, 2, 3, 4, 5], &[5]);
    let r = Ufunc::Multiply.reduceat(&a, &ints(&[0, 3, 1], &[3]), 0, None, None);
    assert_eq!(r.unwrap().to_vec::<i64>(), Some(vec![6, 4, 120]));
    assert!(
        Ufunc::Add
            .reduceat(&a, &ints(&[5], &[1]), 0, None, None)
            .is_err()
    );
    let p = ints(&[2, -1], &[2]);
    assert!(Ufunc::Power.reduce(&p, None, Default::default()).is_err());
    assert!(
        Ufunc::Power
            .outer(&Arg::Array(&p), &Arg::Int(-1), None)
            .is_err()
    );
}

#[test]
fn integer_loops() {
    let a = ints(&[2, -1, 0, 1], &[4]);
    let one = |op| call(op, &[Arg::Array(&a)], None).unwrap().array;
    assert_eq!(one(Ufunc::Floor).to_vec::<i64>(), a.to_vec::<i64>());
    assert_eq!(
        one(Ufunc::Reciprocal).to_vec::<i64>(),
        Some(vec![0, -1, i64::MIN, 1])
    );
    assert_eq!(one(Ufunc::Rint).dtype(), DType::F64);
    let finite = one(Ufunc::Isfinite).to_vec::<RawBool>().unwrap();
    assert!(finite.iter().all(|&b| b.into()));
    let big = Array::from_vec(vec![2u64, u64::MAX, 0, 1], &[4]).unwrap();
    let less = call(Ufunc::Less, &[Arg::Array(&a), Arg::Array(&big)], None).unwrap();
    let less: Vec<bool> = less
        .array
        .to_vec::<RawBool>()
        .unwrap()
        .into_iter()
        .map(bool::from)
        .collect();
    assert_eq!(less, [false, true, false, false]);
}

#[test]
fn complex_zero_powers_and_conjugated_vecmat() {
    let z = Array::from_vec(
        vec![Complex::new(0.0, 0.0), Complex::new(0.0, f64::INFINITY)],
        &[2],
    );
    let z = z.unwrap();
    let r = call(Ufunc::Power, &[Arg::Array(&z), Arg::Int(1)], None)
        .unwrap()
        .array;
    assert_eq!(r.to_vec::<Complex<f64>>(), z.to_vec::<Complex<f64>>());

    let v = Array::from_vec(vec![Complex::new(0.0, 1.0)], &[1]).unwrap();
    let m = Array::from_vec(vec![Complex::new(1.0, 0.0)], &[1, 1]).unwrap();
    let r = Gufunc::Vecmat
        .call(&v, &m, GufuncOptions::default())
        .unwrap();
    assert_eq!(
        r.to_vec::<Complex<f64>>(),
        Some(vec![Complex::new(0.0, -1.0)])
    );
}

#[test]
fn divmod_keeps_masked_outputs() {
    let a = ints(&[7, 8], &[2]);
    let b = ints(&[3, 0], &[2]);
    let (mut q, mut r) = (ints(&[9, 9], &[2]), ints(&[9, 9], &[2]));
    let mask = Array::from_vec([true, false].map(RawBool::from).to_vec(), &[2]).unwrap();
    let args = [Arg::Array(&a), Arg::Array(&b)];
    let outs = vec![Some(q.writer().unwrap()), Some(r.writer().unwrap())];
    MixedUfunc::Divmod
        .call(&args, None, outs, Some(&mask), Casting::SameKind)
        .unwrap();
    assert_eq!(
        (q.to_vec::<i64>(), r.to_vec::<i64>()),
        (Some(vec![2, 9]), Some(vec![1, 9]))
    );
}

#[test]
fn nan_reductions_take_every_option() {
    let a = floats(&[1.0, f64::NAN, 3.0]);
    let opts = ReduceOptions {
        initial: Some(Scalar::I64(10)),
        dtype: Some(DType::F32),
        ..Default::default()
    };
    let r = nan_reduce_with(&a, NanOp::Sum, None, opts).unwrap();
    assert_eq!(r.get_scalar(&[]).unwrap(), Scalar::F32(14.0));
    let half = a.astype(DType::F16).unwrap();
    let r = nan_reduce_with(&half, NanOp::Var, None, Default::default()).unwrap();
    assert_eq!(
        (r.dtype(), r.get_scalar(&[]).unwrap().to_f64()),
        (DType::F16, Some(1.0))
    );
}
