//! Public-surface tests for `numers::ufunc`: dtype promotion, unusual shapes and strides,
//! complex operands, and error variants. Expected values come from NumPy 2.3.5.

use numers::ufunc::{Arg, Input, Ufunc, call, call_with, divmod, frexp, ldexp, modf};
use numers::{Array, Casting, Complex, DType, Error, Scalar};

fn arr<T: numers::Item>(v: Vec<T>, shape: &[usize]) -> Array {
    Array::from_vec(v, shape).unwrap()
}

fn f64s(a: &Array) -> Vec<f64> {
    a.astype(DType::F64).unwrap().to_vec::<f64>().unwrap()
}

fn i64s(a: &Array) -> Vec<i64> {
    a.astype(DType::I64).unwrap().to_vec::<i64>().unwrap()
}

fn close(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{got:?} vs {want:?}");
    for (g, w) in got.iter().zip(want) {
        let ok = (g.is_nan() && w.is_nan()) || (g - w).abs() <= 1e-12 * (1.0 + w.abs());
        assert!(ok, "{got:?} vs {want:?}");
    }
}

fn bin(op: Ufunc, a: &Array, b: &Array) -> Array {
    call(op, &[Arg::Array(a), Arg::Array(b)], None)
        .unwrap()
        .array
}

#[test]
fn promotion_between_mixed_arrays() {
    let u = arr(vec![200u8], &[1]);
    let i = arr(vec![-100i8], &[1]);
    let r = bin(Ufunc::Add, &u, &i);
    assert_eq!(r.dtype(), DType::I16);
    assert_eq!(r.to_vec::<i16>(), Some(vec![100]));

    let a = arr(vec![1i64], &[1]);
    let b = arr(vec![2u64], &[1]);
    assert_eq!(bin(Ufunc::Add, &a, &b).dtype(), DType::F64);

    let f = arr(vec![1.5f32], &[1]);
    let r = call(Ufunc::Add, &[Arg::Array(&f), Arg::Int(3)], None)
        .unwrap()
        .array;
    assert_eq!(r.dtype(), DType::F32);

    let c = arr(vec![Complex::new(1.0f32, 2.0)], &[1]);
    let d = arr(vec![2.0f64], &[1]);
    assert_eq!(bin(Ufunc::Multiply, &c, &d).dtype(), DType::C128);
    assert_eq!(
        call(Ufunc::Absolute, &[Arg::Array(&c)], None)
            .unwrap()
            .array
            .dtype(),
        DType::F32
    );
}

#[test]
fn bool_add_is_logical_or_and_int_divide_is_float() {
    let a = arr(
        vec![true, false]
            .into_iter()
            .map(Into::into)
            .collect::<Vec<numers::RawBool>>(),
        &[2],
    );
    let r = bin(Ufunc::Add, &a, &a);
    assert_eq!(r.dtype(), DType::Bool);
    assert_eq!(i64s(&r), vec![1, 0]);

    let x = arr(vec![7i32, -7], &[2]);
    let y = arr(vec![2i32, 2], &[2]);
    let r = bin(Ufunc::Divide, &x, &y);
    assert_eq!(r.dtype(), DType::F64);
    close(&f64s(&r), &[3.5, -3.5]);
}

#[test]
fn integer_division_signs_and_by_zero() {
    let x = arr(vec![7i64, -7, 7, -7], &[4]);
    let y = arr(vec![2i64, 2, -2, -2], &[4]);
    assert_eq!(i64s(&bin(Ufunc::FloorDivide, &x, &y)), vec![3, -4, -4, 3]);
    assert_eq!(i64s(&bin(Ufunc::Remainder, &x, &y)), vec![1, 1, -1, -1]);
    assert_eq!(i64s(&bin(Ufunc::Fmod, &x, &y)), vec![1, -1, 1, -1]);

    let n = arr(vec![7i32, -7, 0], &[3]);
    let z = arr(vec![0i32; 3], &[3]);
    let done = call(Ufunc::FloorDivide, &[Arg::Array(&n), Arg::Array(&z)], None).unwrap();
    assert!(done.failed);
    assert_eq!(i64s(&done.array), vec![0, 0, 0]);
}

#[test]
fn integer_overflow_wraps() {
    let a = arr(vec![127i8], &[1]);
    assert_eq!(
        bin(Ufunc::Add, &a, &a.clone()).to_vec::<i8>(),
        Some(vec![-2])
    );
    let b = arr(vec![1i8], &[1]);
    assert_eq!(bin(Ufunc::Add, &a, &b).to_vec::<i8>(), Some(vec![-128]));
}

#[test]
fn zero_d_and_empty_broadcast() {
    let s = Array::from_scalar(Scalar::I32(5)).unwrap();
    let v = arr(vec![1i32, 2, 3], &[3]);
    let r = bin(Ufunc::Add, &s, &v);
    assert_eq!(r.dtype(), DType::I32);
    assert_eq!(r.shape(), &[3]);
    assert_eq!(r.to_vec::<i32>(), Some(vec![6, 7, 8]));

    let ss = bin(Ufunc::Multiply, &s, &s);
    assert_eq!(ss.ndim(), 0);
    assert_eq!(ss.get_scalar(&[]).unwrap(), Scalar::I32(25));

    let e = Array::zeros(DType::F64, &[0, 3], numers::Order::C).unwrap();
    let o = Array::ones(DType::F64, &[3], numers::Order::C).unwrap();
    assert_eq!(bin(Ufunc::Add, &e, &o).shape(), &[0, 3]);
}

#[test]
fn ten_dim_broadcast() {
    let a = arr((0..1024).map(f64::from).collect(), &[2; 10]);
    let b = arr(vec![0.5f64, 1.5], &[2]);
    let r = bin(Ufunc::Add, &a, &b);
    assert_eq!(r.shape(), &[2; 10]);
    assert_eq!(r.get_scalar(&[1; 10]).unwrap(), Scalar::F64(1024.5));
    let mut idx = [0usize; 10];
    idx[9] = 1;
    assert_eq!(r.get_scalar(&idx).unwrap(), Scalar::F64(2.5));
}

#[test]
fn transposed_and_reversed_operands() {
    let a = arr((0..6i64).collect(), &[2, 3]);
    let b = arr(vec![10i64, 20, 30, 40, 50, 60], &[3, 2]);
    let r = bin(Ufunc::Subtract, &a.t(), &b);
    assert_eq!(r.shape(), &[3, 2]);
    assert_eq!(i64s(&r), vec![-10, -17, -29, -36, -48, -55]);

    let x = arr((0..5).map(f64::from).collect(), &[5]);
    let rev = x.slice(0, 4, -1, 5).unwrap();
    close(
        &f64s(&bin(Ufunc::Multiply, &rev, &x)),
        &[0.0, 3.0, 4.0, 3.0, 0.0],
    );
}

#[test]
fn complex_math() {
    let z = arr(
        vec![Complex::new(-4.0f64, 0.0), Complex::new(3.0, 4.0)],
        &[2],
    );
    let r = call(Ufunc::Sqrt, &[Arg::Array(&z)], None).unwrap().array;
    assert_eq!(r.dtype(), DType::C128);
    let v = r.to_vec::<Complex<f64>>().unwrap();
    close(&[v[0].re, v[0].im, v[1].re, v[1].im], &[0.0, 2.0, 2.0, 1.0]);

    let w = arr(
        vec![Complex::new(0.0f64, std::f64::consts::FRAC_PI_2)],
        &[1],
    );
    let e = call(Ufunc::Exp, &[Arg::Array(&w)], None).unwrap().array;
    let e = e.to_vec::<Complex<f64>>().unwrap()[0];
    assert!(e.re.abs() < 1e-15 && (e.im - 1.0).abs() < 1e-15);
}

#[test]
fn float_specials() {
    let y = arr(vec![1.0f64, -1.0, 0.0], &[3]);
    let x = arr(vec![-1.0f64, -1.0, -0.0], &[3]);
    close(
        &f64s(&bin(Ufunc::Arctan2, &y, &x)),
        &[2.356194490192345, -2.356194490192345, std::f64::consts::PI],
    );
    let big = arr(vec![1000.0f64], &[1]);
    close(
        &f64s(&bin(Ufunc::Logaddexp, &big, &big)),
        &[1000.6931471805599],
    );
}

#[test]
fn integer_only_ufuncs() {
    let a = arr(vec![12i64, -18, 0], &[3]);
    let b = arr(vec![18i64, 12, 5], &[3]);
    assert_eq!(i64s(&bin(Ufunc::Gcd, &a, &b)), vec![6, 6, 5]);
    let a = arr(vec![4i64, -6], &[2]);
    let b = arr(vec![6i64, 4], &[2]);
    assert_eq!(i64s(&bin(Ufunc::Lcm, &a, &b)), vec![12, 12]);

    let one = arr(vec![1u8], &[1]);
    let nine = arr(vec![9u8], &[1]);
    assert_eq!(
        bin(Ufunc::LeftShift, &one, &nine).to_vec::<u8>(),
        Some(vec![0])
    );
    let m8 = arr(vec![-8i8], &[1]);
    let r = call(Ufunc::RightShift, &[Arg::Array(&m8), Arg::Int(1)], None)
        .unwrap()
        .array;
    assert_eq!(r.to_vec::<i8>(), Some(vec![-4]));

    let c = arr(vec![-1i16, 7], &[2]);
    let r = call(Ufunc::BitwiseCount, &[Arg::Array(&c)], None)
        .unwrap()
        .array;
    assert_eq!(r.dtype(), DType::U8);
    assert_eq!(r.to_vec::<u8>(), Some(vec![1, 3]));
}

#[test]
fn accumulate_outer_at() {
    let a = arr((0..6i64).collect(), &[2, 3]);
    let r = Ufunc::Add.accumulate(&a.t(), 0, None, None).unwrap();
    assert_eq!(r.shape(), &[3, 2]);
    assert_eq!(i64s(&r), vec![0, 3, 1, 7, 3, 12]);

    let s = arr(vec![1i8, 2, 3], &[3]);
    assert_eq!(
        Ufunc::Add.accumulate(&s, 0, None, None).unwrap().dtype(),
        DType::I64
    );

    let p = arr(vec![1i64, 2], &[2]);
    let q = arr(vec![1i64, 2, 3], &[1, 3]);
    let o = Ufunc::Multiply
        .outer(&Arg::Array(&p), &Arg::Array(&q), None)
        .unwrap();
    assert_eq!(o.shape(), &[2, 1, 3]);
    assert_eq!(i64s(&o), vec![1, 2, 3, 2, 4, 6]);

    let mut t = Array::zeros(DType::I64, &[4], numers::Order::C).unwrap();
    let idx = arr(vec![0i64, 0, 2, 0], &[4]);
    Ufunc::Add
        .at(t.writer().unwrap(), &idx, Some(&Arg::Int(5)))
        .unwrap();
    assert_eq!(i64s(&t), vec![15, 0, 5, 0]);
}

#[test]
fn two_output_helpers() {
    let a = arr(vec![7.5f64, -7.5], &[2]);
    let two = Array::from_scalar(Scalar::F64(2.0)).unwrap();
    let (q, r, _) = divmod(&[Arg::Array(&a), Arg::Array(&two)], None).unwrap();
    close(&f64s(&q), &[3.0, -4.0]);
    close(&f64s(&r), &[1.5, 0.5]);

    let (m, e) = frexp(&arr(vec![8.0f64, -0.75, 0.0], &[3]), None).unwrap();
    close(&f64s(&m), &[0.5, -0.75, 0.0]);
    assert_eq!(e.dtype(), DType::I32);
    assert_eq!(i64s(&e), vec![4, 0, 0]);

    let (frac, int) = modf(&arr(vec![-2.5f64, 3.25], &[2]), None).unwrap();
    close(&f64s(&frac), &[-0.5, 0.25]);
    close(&f64s(&int), &[-2.0, 3.0]);

    let x = arr(vec![1.5f64, -1.0], &[2]);
    let n = arr(vec![3i32, -2], &[2]);
    close(
        &f64s(&ldexp(&[Arg::Array(&x), Arg::Array(&n)], None).unwrap()),
        &[12.0, -0.25],
    );
}

#[test]
fn clip_and_where() {
    let a = arr(vec![-5i32, 0, 5, 10], &[4]);
    let r = a
        .clip(Some(Input::Int(0)), Some(Input::Int(6)), None)
        .unwrap();
    assert_eq!(r.dtype(), DType::I32);
    assert_eq!(i64s(&r), vec![0, 0, 5, 6]);
    let f = arr(vec![1.0f64, f64::NAN, 9.0], &[3]);
    close(
        &f64s(
            &f.clip(Some(Input::Int(2)), Some(Input::Int(3)), None)
                .unwrap(),
        ),
        &[2.0, f64::NAN, 3.0],
    );

    let m = arr(vec![1u8, 0, 1], &[3]).astype(DType::Bool).unwrap();
    let x = arr(vec![1i32, 2, 3], &[3]);
    let r = m.where_select(&x, 2.5).unwrap();
    assert_eq!(r.dtype(), DType::F64);
    close(&f64s(&r), &[1.0, 2.5, 3.0]);
}

#[test]
fn errors() {
    let a = arr(vec![1.0f64; 3], &[3]);
    let b = arr(vec![1.0f64; 4], &[4]);
    let e = call(Ufunc::Add, &[Arg::Array(&a), Arg::Array(&b)], None).unwrap_err();
    assert_eq!(e, Error::ShapeMismatch);
    assert_eq!(
        call(Ufunc::Add, &[Arg::Array(&a)], None).unwrap_err(),
        Error::InvalidValue
    );
    assert!(call(Ufunc::BitwiseAnd, &[Arg::Array(&a), Arg::Array(&a)], None).is_err());

    // float result into an int32 `out` is not same_kind
    let mut out = Array::zeros(DType::I32, &[3], numers::Order::C).unwrap();
    assert!(
        call_with(
            Ufunc::Add,
            &[Arg::Array(&a), Arg::Array(&a)],
            Some(out.writer().unwrap()),
            None,
            Casting::SameKind
        )
        .is_err()
    );

    let mut ro = Array::zeros(DType::F64, &[3], numers::Order::C).unwrap();
    ro.set_read_only();
    assert_eq!(
        call(
            Ufunc::Add,
            &[Arg::Array(&a), Arg::Array(&a)],
            Some(ro.writer().unwrap())
        )
        .unwrap_err(),
        Error::ReadOnly
    );
}

#[test]
fn int_to_negative_power_fails() {
    let a = arr(vec![2i64], &[1]);
    let r = call(Ufunc::Power, &[Arg::Array(&a), Arg::Int(-1)], None);
    // NumPy: ValueError("Integers to negative integer powers are not allowed.")
    assert!(r.is_err() || r.unwrap().failed);
}

#[test]
fn weak_int_out_of_range_errors() {
    // NumPy 2 (NEP 50): np.array([1], np.int8) + 1000 raises OverflowError.
    let a = arr(vec![1i8], &[1]);
    assert!(call(Ufunc::Add, &[Arg::Array(&a), Arg::Int(1000)], None).is_err());
}
