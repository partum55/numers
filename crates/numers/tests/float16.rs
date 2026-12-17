//! float16 against NumPy 2.3.5. Every expected value below is a NumPy output, mostly as
//! `.view(np.uint16)` bit patterns.

use numers::reduce::{Reduction, reduce};
use numers::sort::{SortKind, argsort, sort, unique};
use numers::ufunc::{Arg, Ufunc, call};
use numers::{
    Array, DType, ErrAction, ErrState, Error, Order, PrintOptions, Scalar, array_repr, array_str,
    f16, read_npy, with_errstate, write_npy,
};

fn h(v: &[f64]) -> Array {
    let v: Vec<f16> = v.iter().map(|&x| f16::from_f64(x)).collect();
    let n = v.len();
    Array::from_vec(v, &[n]).unwrap()
}

fn full(n: usize, x: f64) -> Array {
    h(&vec![x; n])
}

fn bits(a: &Array) -> Vec<u16> {
    assert_eq!(a.dtype(), DType::F16);
    a.copy(Order::C)
        .to_vec::<f16>()
        .unwrap()
        .iter()
        .map(|x| x.to_bits())
        .collect()
}

#[test]
fn ufuncs_compute_in_f32_and_round() {
    let a = h(&[0.1, 0.2, 60000.0, -2.5]);
    let add = call(Ufunc::Add, &[Arg::Array(&a), Arg::Array(&a)], None).unwrap();
    assert_eq!(bits(&add.array), [12902, 13926, 31744, 50432]);
    // The weak 0.1 rounds to float16 first.
    let addw = call(Ufunc::Add, &[Arg::Array(&a), Arg::Float(0.1)], None).unwrap();
    assert_eq!(bits(&addw.array), [12902, 13516, 31571, 49357]);
    let i8a = Array::from_vec(vec![2i8, 9], &[2]).unwrap();
    let sqrt = call(Ufunc::Sqrt, &[Arg::Array(&i8a)], None).unwrap();
    assert_eq!(bits(&sqrt.array), [15784, 16896]);
    let less = call(Ufunc::Less, &[Arg::Array(&a), Arg::Float(0.15)], None).unwrap();
    assert_eq!(less.array.dtype(), DType::Bool);
    // np.int16 + np.float16 -> float32, np.uint8 + np.float16 -> float16.
    let i16a = Array::from_vec(vec![1i16], &[1]).unwrap();
    let u8a = Array::from_vec(vec![1u8], &[1]).unwrap();
    let one = h(&[1.0]);
    let t = |x: &Array| call(Ufunc::Add, &[Arg::Array(x), Arg::Array(&one)], None).unwrap();
    assert_eq!(t(&i16a).array.dtype(), DType::F32);
    assert_eq!(t(&u8a).array.dtype(), DType::F16);
}

#[test]
fn float16_overflow_and_underflow_raise() {
    let raise = ErrState {
        over: ErrAction::Raise,
        under: ErrAction::Raise,
        ..ErrState::default()
    };
    // np.errstate(all='raise'): "overflow encountered in add", "underflow ... in multiply".
    let big = h(&[60000.0]);
    let small = h(&[1e-5]);
    let tiny = h(&[1e-3]);
    with_errstate(raise, || {
        assert!(matches!(
            call(Ufunc::Add, &[Arg::Array(&big), Arg::Array(&big)], None),
            Err(Error::FloatingPointError(_))
        ));
        assert!(matches!(
            call(
                Ufunc::Multiply,
                &[Arg::Array(&small), Arg::Array(&tiny)],
                None
            ),
            Err(Error::FloatingPointError(_))
        ));
    });
}

#[test]
fn casts_round_once() {
    let a = Array::from_vec(vec![0.1, 1e5, -1e-8, std::f64::consts::PI, 65519.99], &[5]).unwrap();
    assert_eq!(
        bits(&a.astype(DType::F16).unwrap()),
        [11878, 31744, 32768, 16968, 31743]
    );
    let b = h(&[1.7, -2.5, 300.9]).astype(DType::I32).unwrap();
    assert_eq!(b.to_vec::<i32>().unwrap(), [1, -2, 301]);
    assert_eq!(
        Scalar::F16(f16::from_f64(0.5))
            .cast_unsafe(DType::C64)
            .unwrap(),
        Scalar::F64(0.5)
    );
}

#[test]
fn reductions() {
    let r = |a: &Array, what| reduce(a, what, None, false, 0).unwrap();
    let s = full(20000, 0.1);
    assert_eq!(bits(&r(&s, Reduction::Sum)), [26576]); // 2000.0
    assert_eq!(bits(&r(&full(5000, 1.0), Reduction::Sum)), [27874]); // 5000.0
    assert_eq!(bits(&r(&s, Reduction::Mean)), [11878]);
    let v = h(&[1.0, 2.0, 3.0, 4.0, 7.3]);
    assert_eq!(bits(&r(&v, Reduction::Var)), [17584]);
    assert_eq!(bits(&r(&v, Reduction::Std)), [16469]);
    assert_eq!(
        bits(&reduce(&v, Reduction::Var, None, false, 1).unwrap()),
        [17884]
    );
    assert_eq!(bits(&r(&full(3000, 0.1), Reduction::Var)), [0]);
    assert_eq!(bits(&r(&h(&[1.0, 5.0, 2.0]), Reduction::Max)), [17664]);
    let m = Array::from_vec([1.0, 5.0, 7.0, 2.0].map(f16::from_f64).to_vec(), &[2, 2]).unwrap();
    let am = reduce(&m, Reduction::Argmax, Some(&[1]), false, 0).unwrap();
    assert_eq!(am.to_vec::<i64>().unwrap(), [1, 0]);
    // np.cumsum rounds every step: 3000 * 0.1 stalls at 256.
    let c = numers::reduce::cumsum(&full(3000, 0.1), None, None, None).unwrap();
    assert_eq!(bits(&c)[2999], 23552);
    // A float16 sum overflowing is inf, like NumPy's "overflow encountered in reduce".
    let ar: Vec<f64> = (0..2049).map(f64::from).collect();
    assert_eq!(bits(&r(&h(&ar), Reduction::Sum)), [31744]);
}

#[test]
fn sorting() {
    let x = h(&[3.0, f64::NAN, -1.0, 2.0, -0.0, 0.0]);
    let s = bits(&sort(&x, None, SortKind::Stable).unwrap());
    assert_eq!(s[..5], [48128, 32768, 0, 16384, 16896]);
    assert!(f16::from_bits(s[5]).is_nan());
    let i = argsort(&x, None, SortKind::Stable).unwrap();
    assert_eq!(i.to_vec::<i64>().unwrap(), [2, 4, 5, 3, 0, 1]);
    let u = unique(
        &h(&[2.0, 1.0, 2.0, f64::NAN, f64::NAN]),
        false,
        false,
        false,
    )
    .unwrap();
    let u = bits(&u.values);
    assert_eq!(u[..2], [15360, 16384]);
    assert_eq!(u.len(), 3);
}

#[test]
fn products_accumulate_in_f32() {
    let d = numers::linalg::dot(&full(3000, 0.1), &full(3000, 1.0)).unwrap();
    assert_eq!(bits(&d), [23728]); // 300.0
    // TypeError: array type float16 is unsupported in linalg
    assert!(matches!(
        numers::linalg::inv(&Array::from_vec(vec![f16::from_f64(1.0)], &[1, 1]).unwrap()),
        Err(Error::UnsupportedDType {
            op: "linalg",
            dtype: DType::F16
        })
    ));
}

#[test]
fn round_steps_in_f16() {
    let r = numers::math_fn::round(&h(&[0.1, 1.2345, 2.5, -3.75, 1000.3]), 2).unwrap();
    assert_eq!(bits(&r), [11878, 15596, 16640, 50048, 31744]);
}

#[test]
fn printing() {
    let o = PrintOptions::default();
    let thirds: Vec<f64> = (0..5)
        .map(|i| f64::from(f16::from_f64(f64::from(i)) / f16::from_f64(3.0)))
        .collect();
    assert_eq!(
        array_repr(&h(&thirds), &o),
        "array([0.    , 0.3333, 0.6665, 1.    , 1.333 ], dtype=float16)"
    );
    assert_eq!(
        array_repr(
            &h(&[0.1, 1.0 / 3.0, 65504.0, 6e-8, f64::INFINITY, f64::NAN]),
            &o
        ),
        "array([9.998e-02, 3.333e-01, 6.550e+04, 5.960e-08,       inf,       nan],\n      dtype=float16)"
    );
    assert_eq!(
        array_repr(&h(&[1.0, 2.5, 1001.0]), &o),
        "array([1.000e+00, 2.500e+00, 1.001e+03], dtype=float16)"
    );
    let s = |x: f64| {
        array_str(
            &Array::from_scalar(Scalar::F16(f16::from_f64(x))).unwrap(),
            &o,
        )
    };
    assert_eq!(
        [s(0.1), s(1000.0), s(1.0 / 3.0)],
        ["0.1", "1e+03", "0.3333"]
    );
}

#[test]
fn npy_round_trip() {
    let a = h(&[1.5, -2.0]);
    let mut buf = Vec::new();
    write_npy(&mut buf, &a).unwrap();
    // np.save(b, np.array([1.5, -2], np.float16))
    assert!(buf.starts_with(
        b"\x93NUMPY\x01\x00v\x00{'descr': '<f2', 'fortran_order': False, 'shape': (2,), }"
    ));
    let back = read_npy(&mut buf.as_slice()).unwrap();
    assert_eq!(bits(&back), bits(&a));
}
