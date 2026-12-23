//! Arrays of float128: the family of `DType::F128`.

use numers::create::{arange, eye};
use numers::reduce::{ReduceOptions, Reduction, reduce_with};
use numers::sort::{SortKind, argsort, sort, unique};
use numers::ufunc::{Arg, Ufunc, call};
use numers::{
    Array, Casting, DType, ErrAction, ErrState, Error, Order, Scalar, can_cast, f128,
    promote_types, result_type, with_errstate, write_npy,
};

fn q(v: &[&str]) -> Array {
    Array::from_strs(v, &[v.len()])
        .unwrap()
        .astype(DType::F128)
        .unwrap()
}

fn words(a: &Array) -> Vec<String> {
    a.astype(DType::Str(48)).unwrap().to_strings().unwrap()
}

fn apply(op: Ufunc, args: &[&Array]) -> Array {
    let args: Vec<Arg> = args.iter().map(|&a| Arg::Array(a)).collect();
    call(op, &args, None).unwrap().array
}

#[test]
fn the_dtype() {
    let d = DType::parse("float128").unwrap();
    assert_eq!(d, DType::F128);
    assert_eq!((d.size(), d.kind_char(), d.num()), (16, 'f', 13));
    assert_eq!(d.to_string(), "float128");
    assert_eq!(DType::parse(&d.typestr()).unwrap(), d);
    assert_eq!(DType::parse(&d.char_code().to_string()).unwrap(), d);
    // longdouble is still a double, as on Windows.
    assert_eq!(DType::parse("longdouble").unwrap(), DType::F64);
    assert_eq!(DType::parse("g").unwrap(), DType::F64);
}

#[test]
fn promotion_and_casting_rules() {
    use DType::{C64, C128, F64, F128, I64, U8};
    for d in [DType::Bool, U8, I64, DType::F16, F64, F128] {
        assert_eq!(promote_types(F128, d).unwrap(), F128, "{d}");
        assert_eq!(promote_types(d, F128).unwrap(), F128, "{d}");
    }
    assert_eq!(promote_types(C64, F128).unwrap(), C128);
    assert_eq!(promote_types(F128, DType::Str(3)).unwrap(), DType::Str(48));
    assert!(promote_types(F128, DType::parse("M8[s]").unwrap()).is_err());
    assert!(can_cast(F64, F128, Casting::Safe));
    assert!(!can_cast(F128, F64, Casting::Safe));
    assert!(can_cast(F128, F64, Casting::SameKind));
    assert!(!can_cast(F128, I64, Casting::SameKind));
    // A Python number keeps the precision.
    use numers::Operand;
    let with = |o| result_type(&[Operand::Array(F128), o]).unwrap();
    assert_eq!(with(Operand::Float(1.5)), F128);
    assert_eq!(with(Operand::Int(2)), F128);
    assert_eq!(with(Operand::Complex), C128);
}

#[test]
fn casts() {
    let a = q(&["1.5", "-2.5", "nan", "1e40"]);
    assert_eq!(words(&a), ["1.5", "-2.5", "nan", "1e+40"]);
    let f = a.astype(DType::F64).unwrap().to_vec::<f64>().unwrap();
    assert!(f[0] == 1.5 && f[2].is_nan() && f[3] == 1e40);
    // Integers keep every digit, both ways.
    let big = Array::from_vec(vec![i64::MAX, i64::MIN, -1], &[3]).unwrap();
    let back = big.astype(DType::F128).unwrap();
    assert_eq!(
        back.astype(DType::I64).unwrap().to_vec::<i64>(),
        big.to_vec::<i64>()
    );
    let wide = Array::from_vec(vec![u64::MAX], &[1]).unwrap();
    assert_eq!(
        words(&wide.astype(DType::F128).unwrap()),
        ["1.8446744073709551615e+19"]
    );
    // NaN has no integer.
    let strict = ErrState::all(ErrAction::Raise);
    with_errstate(strict, || assert!(q(&["nan"]).astype(DType::I32).is_err()));
    assert!(
        Array::from_strs(&["one"], &[1])
            .unwrap()
            .astype(DType::F128)
            .is_err()
    );
}

#[test]
fn arithmetic_and_comparison() {
    let (a, b) = (q(&["1", "0.1", "-4"]), q(&["3", "0.2", "0.5"]));
    assert_eq!(
        words(&apply(Ufunc::Add, &[&a, &b])),
        ["4.0", "0.30000000000000000000000000000000004", "-3.5"]
    );
    assert_eq!(
        words(&apply(Ufunc::Divide, &[&a, &b]))[0],
        "0.3333333333333333333333333333333333"
    );
    assert_eq!(words(&apply(Ufunc::Multiply, &[&a, &b]))[2], "-2.0");
    assert_eq!(
        words(&apply(Ufunc::Negative, &[&a])),
        ["-1.0", "-0.1", "4.0"]
    );
    let less = apply(Ufunc::Less, &[&a, &b]);
    assert_eq!(less.dtype(), DType::Bool);
    // float64 and integer arrays join in float128.
    let f = Array::from_vec(vec![0.5f64, 0.25, 1.0], &[3]).unwrap();
    let sum = apply(Ufunc::Add, &[&a, &f]);
    assert_eq!(sum.dtype(), DType::F128);
    assert_eq!(words(&sum)[2], "-3.0");
    // Broadcasting, and what float64 cannot hold.
    let one = q(&["1"]);
    let tiny = q(&["1e-30"]);
    let more = apply(Ufunc::Add, &[&one, &tiny]);
    let above = apply(Ufunc::Greater, &[&more, &one]);
    assert!(bool::from(above.to_vec::<numers::RawBool>().unwrap()[0]));
    let strict = ErrState::all(ErrAction::Raise);
    with_errstate(strict, || {
        let zero = q(&["0"]);
        assert!(call(Ufunc::Divide, &[Arg::Array(&one), Arg::Array(&zero)], None).is_err());
        assert!(call(Ufunc::Sqrt, &[Arg::Array(&q(&["-1"]))], None).is_err());
    });
    // Not yet: a clear error, not a float64 answer.
    assert!(matches!(
        call(Ufunc::Sin, &[Arg::Array(&one)], None),
        Err(Error::NotYet { .. })
    ));
}

#[test]
fn reductions() {
    let a = Array::from_strs(&["1", "2", "3", "4", "5", "6"], &[2, 3])
        .unwrap()
        .astype(DType::F128)
        .unwrap();
    let run = |what, axes: Option<&[isize]>| {
        words(
            &reduce_with(&a, what, axes, ReduceOptions::default())
                .unwrap()
                .ravel(Order::C)
                .unwrap(),
        )
    };
    assert_eq!(run(Reduction::Sum, None), ["21.0"]);
    assert_eq!(run(Reduction::Sum, Some(&[0])), ["5.0", "7.0", "9.0"]);
    assert_eq!(run(Reduction::Prod, Some(&[1])), ["6.0", "120.0"]);
    assert_eq!(run(Reduction::Max, Some(&[-1])), ["3.0", "6.0"]);
    assert_eq!(run(Reduction::Mean, None), ["3.5"]);
    assert_eq!(
        run(Reduction::Var, Some(&[1]))[0],
        "0.6666666666666666666666666666666666"
    );
    let at = reduce_with(&a, Reduction::Argmax, Some(&[1]), ReduceOptions::default()).unwrap();
    assert_eq!(at.to_vec::<i64>().unwrap(), [2, 2]);
    let kept = reduce_with(
        &a,
        Reduction::Min,
        Some(&[0]),
        ReduceOptions {
            keepdims: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(kept.shape(), [1, 3]);
    // The point of the type: 1 + 1e-30 - 1 is not 0.
    let b = q(&["1", "1e-30", "-1"]);
    let s = reduce_with(&b, Reduction::Sum, None, ReduceOptions::default()).unwrap();
    // 1 + 1e-30 keeps 4 of its digits: the step of float128 above 1 is 2e-34.
    let left = s.astype(DType::F64).unwrap().to_vec::<f64>().unwrap()[0];
    assert!((left / 1e-30 - 1.0).abs() < 1e-3, "{left:e}");
    let total = numers::reduce::cumsum(&a, None, None, None).unwrap();
    assert_eq!(words(&total)[5], "21.0");
    let empty = Array::zeros(DType::F128, &[0], Order::C).unwrap();
    assert!(reduce_with(&empty, Reduction::Max, None, ReduceOptions::default()).is_err());
}

#[test]
fn ordering() {
    // Neighbours in float128 that float64 cannot tell apart.
    let a = q(&[
        "1.000000000000000000000000000001",
        "nan",
        "-inf",
        "1",
        "-0",
        "0",
    ]);
    let s = sort(&a, Some(-1), SortKind::Quicksort).unwrap();
    assert_eq!(
        words(&s),
        [
            "-inf",
            "-0.0",
            "0.0",
            "1.0",
            "1.000000000000000000000000000001",
            "nan"
        ]
    );
    let order = argsort(&a, Some(-1), SortKind::Stable).unwrap();
    assert_eq!(order.to_vec::<i64>().unwrap(), [2, 4, 5, 3, 0, 1]);
    let u = unique(&q(&["2", "1", "2", "1"]), false, false, false).unwrap();
    assert_eq!(words(&u.values), ["1.0", "2.0"]);
}

#[test]
fn creation() {
    let shape = [2];
    assert_eq!(
        words(&Array::zeros(DType::F128, &shape, Order::C).unwrap()),
        ["0.0", "0.0"]
    );
    assert_eq!(
        words(&Array::ones(DType::F128, &shape, Order::C).unwrap()),
        ["1.0", "1.0"]
    );
    let full = Array::full(DType::F128, &shape, Scalar::F64(2.5), Order::C).unwrap();
    assert_eq!(words(&full), ["2.5", "2.5"]);
    let r = arange(
        Scalar::I64(0),
        Scalar::I64(3),
        Scalar::I64(1),
        Some(DType::F128),
    )
    .unwrap();
    assert_eq!(words(&r), ["0.0", "1.0", "2.0"]);
    let i = eye(2, None, 0, DType::F128, Order::C).unwrap();
    assert_eq!(
        words(&i.ravel(Order::C).unwrap()),
        ["1.0", "0.0", "0.0", "1.0"]
    );
    assert_eq!(
        numers::array_repr(&full, &Default::default()),
        "array([2.5, 2.5], dtype=float128)"
    );
}

#[test]
fn npy_refuses_it() {
    let mut out = Vec::new();
    let err = write_npy(&mut out, &q(&["1"])).unwrap_err();
    assert!(err.to_string().contains("float128"), "{err}");
    assert!(out.is_empty());
    // A file NumPy wrote from a long double.
    let mut head = b"\x93NUMPY\x01\x00".to_vec();
    let dict = "{'descr': '<f16', 'fortran_order': False, 'shape': (0,), }\n";
    head.extend((dict.len() as u16).to_le_bytes());
    head.extend(dict.as_bytes());
    assert!(numers::read_npy(&mut head.as_slice()).is_err());
    let _ = f128::from(0u64);
}
