//! Fixed-width strings against NumPy 2.3.5; every expected value is a NumPy output.

use numers::sort::{SortKind, argsort, sort, unique};
use numers::ufunc::{Arg, Ufunc, call};
use numers::{
    Array, Casting, DType, Error, PrintOptions, RawBool, array_repr, array_str, can_cast,
    promote_types, read_npy, write_npy,
};

fn s(v: &[&str]) -> Array {
    Array::from_strs(v, &[v.len()]).unwrap()
}

fn i64s(a: &Array) -> Vec<i64> {
    a.to_vec::<i64>().unwrap()
}

#[test]
fn dtype_rules() {
    assert_eq!(DType::parse("<U5").unwrap(), DType::Str(5));
    assert_eq!(DType::parse("S3").unwrap(), DType::Bytes(3));
    assert_eq!(DType::Str(5).typestr(), "<U5");
    assert_eq!(DType::Str(5).size(), 20);
    assert_eq!(DType::Bytes(3).typestr(), "|S3");
    // np.promote_types
    assert_eq!(
        promote_types(DType::Str(3), DType::I64).unwrap(),
        DType::Str(21)
    );
    assert_eq!(
        promote_types(DType::Bytes(3), DType::F16).unwrap(),
        DType::Bytes(32)
    );
    assert_eq!(
        promote_types(DType::Bytes(3), DType::Str(2)).unwrap(),
        DType::Str(3)
    );
    assert_eq!(
        promote_types(DType::Bool, DType::Str(1)).unwrap(),
        DType::Str(5)
    );
    // np.can_cast
    assert!(can_cast(DType::U8, DType::Str(3), Casting::Safe));
    assert!(!can_cast(DType::I8, DType::Str(3), Casting::Safe));
    assert!(can_cast(DType::I8, DType::Str(3), Casting::SameKind));
    assert!(!can_cast(
        DType::Str(2),
        DType::Bytes(64),
        Casting::SameKind
    ));
    assert!(can_cast(DType::Bytes(2), DType::Str(2), Casting::Safe));
    assert!(can_cast(DType::Str(3), DType::Str(2), Casting::SameKind));
    assert!(!can_cast(DType::Str(3), DType::I64, Casting::SameKind));
    assert!(can_cast(DType::Str(3), DType::I64, Casting::Unsafe));
}

#[test]
fn create_and_read() {
    let a = s(&["apple", "fig", "", "b\0c"]);
    assert_eq!(a.dtype(), DType::Str(5));
    assert_eq!(a.to_strings().unwrap(), ["apple", "fig", "", "b\0c"]);
    let b = Array::from_byte_strs(&[&b"ab"[..], b"\xff\0x"], &[2]).unwrap();
    assert_eq!(b.dtype(), DType::Bytes(3));
    assert_eq!(
        b.to_byte_strings().unwrap(),
        [b"ab".to_vec(), b"\xff\0x".to_vec()]
    );
    assert_eq!(s(&[""]).dtype(), DType::Str(1));
    assert!(a.get_scalar(&[0]).is_err());
}

#[test]
fn printing() {
    let o = PrintOptions::default();
    assert_eq!(
        array_repr(&s(&["apple", "fig", "", "b\0c"]), &o),
        "array(['apple', 'fig', '', 'b\\x00c'], dtype='<U5')"
    );
    let b = Array::from_byte_strs(&[&b"ab"[..], b"\xff\0x"], &[2]).unwrap();
    assert_eq!(
        array_repr(&b, &o),
        "array([b'ab', b'\\xff\\x00x'], dtype='|S3')"
    );
    let m = Array::from_strs(&["a", "bbb", "cc", "d"], &[2, 2]).unwrap();
    assert_eq!(
        array_repr(&m, &o),
        "array([['a', 'bbb'],\n       ['cc', 'd']], dtype='<U3')"
    );
    assert_eq!(array_str(&s(&["a", "it's"]), &o), "['a' \"it's\"]");
    let zero_d = |a: Array| array_str(&a.reshape(&[]).unwrap(), &o);
    assert_eq!(zero_d(s(&["xy"])), "xy");
    assert_eq!(
        zero_d(Array::from_byte_strs(&["xy"], &[1]).unwrap()),
        "np.bytes_(b'xy')"
    );
    let odd = s(&["\t\u{1}\u{7f}\u{a0}\u{200b}\u{1F600}\\"]);
    assert_eq!(
        array_repr(&odd, &o),
        "array(['\\t\\x01\\x7f\\xa0\\u200b\u{1F600}\\\\'], dtype='<U7')"
    );
}

#[test]
fn sorting() {
    let a = s(&["pear", "apple", "fig", "apple", "b"]);
    let sorted = sort(&a, None, SortKind::Quicksort).unwrap();
    assert_eq!(
        sorted.to_strings().unwrap(),
        ["apple", "apple", "b", "fig", "pear"]
    );
    assert_eq!(
        i64s(&argsort(&a, None, SortKind::Stable).unwrap()),
        [1, 3, 4, 2, 0]
    );
    let m = Array::from_strs(&["b", "a", "d", "c"], &[2, 2]).unwrap();
    let by = |ax| {
        sort(&m, Some(ax), SortKind::Quicksort)
            .unwrap()
            .to_strings()
            .unwrap()
    };
    assert_eq!(by(0), ["b", "a", "d", "c"]);
    assert_eq!(by(1), ["a", "b", "c", "d"]);
    let x = Array::from_strs(&["b", "a", "b", "c"], &[2, 2]).unwrap();
    let u = unique(&x, true, true, true).unwrap();
    assert_eq!(u.values.to_strings().unwrap(), ["a", "b", "c"]);
    assert_eq!(i64s(&u.indices.unwrap()), [1, 0, 3]);
    let inv = u.inverse.unwrap();
    assert_eq!(inv.shape(), [2, 2]);
    assert_eq!(i64s(&inv), [1, 0, 1, 2]);
    assert_eq!(i64s(&u.counts.unwrap()), [1, 2, 1]);
}

#[test]
fn casts() {
    let text = |a: Array, to| a.astype(to).unwrap().to_strings().unwrap();
    let ints = Array::from_vec(vec![1i64, -20], &[2]).unwrap();
    assert_eq!(ints.astype(DType::Str(0)).unwrap().dtype(), DType::Str(21));
    assert_eq!(text(ints, DType::Str(0)), ["1", "-20"]);
    let floats = Array::from_vec(vec![1.5, 0.1, 1e20, f64::NAN], &[4]).unwrap();
    assert_eq!(text(floats, DType::Str(0)), ["1.5", "0.1", "1e+20", "nan"]);
    let bools = Array::from_vec(vec![RawBool(1), RawBool(0)], &[2]).unwrap();
    let bools = bools.astype(DType::Bytes(0)).unwrap();
    assert_eq!(
        bools.to_byte_strings().unwrap(),
        [b"True".to_vec(), b"False".to_vec()]
    );
    let f32s = Array::from_vec(vec![1.25f32], &[1]).unwrap();
    assert_eq!(text(f32s, DType::Str(0)), ["1.25"]);
    let c = Array::from_vec(vec![numers::Complex::new(1.0, 2.0)], &[1]).unwrap();
    assert_eq!(text(c, DType::Str(0)), ["(1+2j)"]);
    let cut = Array::from_vec(vec![123456i64], &[1]).unwrap();
    assert_eq!(text(cut, DType::Str(3)), ["123"]);

    let n = s(&["1_0", " 7 ", "-3"]).astype(DType::I16).unwrap();
    assert_eq!(n.to_vec::<i16>().unwrap(), [10, 7, -3]);
    let f = Array::from_byte_strs(&["2.5", "inf"], &[2]).unwrap();
    let f = f.astype(DType::F32).unwrap();
    assert_eq!(f.to_vec::<f32>().unwrap(), [2.5, f32::INFINITY]);
    let z = s(&["1+2j"]).astype(DType::C128).unwrap();
    let one_two = numers::Complex::new(1.0, 2.0);
    assert_eq!(z.to_vec::<numers::Complex<f64>>().unwrap(), [one_two]);
    let b = s(&["", "x", "False"]).astype(DType::Bool).unwrap();
    let b: Vec<u8> = b.to_vec::<RawBool>().unwrap().iter().map(|x| x.0).collect();
    assert_eq!(b, [0, 1, 1]);
    // ValueError: could not convert string to float: 'x'; invalid literal for int(): '1.0'.
    assert!(s(&["x"]).astype(DType::F64).is_err());
    assert!(s(&["1.0"]).astype(DType::I64).is_err());
    // UnicodeEncodeError / UnicodeDecodeError.
    assert!(s(&["\u{e9}"]).astype(DType::Bytes(0)).is_err());
    let ff = Array::from_byte_strs(&[[0xffu8]], &[1]).unwrap();
    assert!(ff.astype(DType::Str(0)).is_err());
    let ab = s(&["ab", "c"]).astype(DType::Bytes(1)).unwrap();
    assert_eq!(
        ab.to_byte_strings().unwrap(),
        [b"a".to_vec(), b"c".to_vec()]
    );
    // np.concatenate([np.array(['a']), np.array([12])])
    let twelve = Array::from_vec(vec![12i64], &[1]).unwrap();
    let mixed = numers::shape::concatenate(&[&s(&["a"]), &twelve], Some(0)).unwrap();
    assert_eq!(mixed.dtype(), DType::Str(21));
    assert_eq!(mixed.to_strings().unwrap(), ["a", "12"]);
}

#[test]
fn ufuncs() {
    let a = s(&["ab", "a"]);
    let b = s(&["abc", "a\0"]);
    let bools = |op, x: &Array, y: &Array| {
        let r = call(op, &[Arg::Array(x), Arg::Array(y)], None)
            .unwrap()
            .array;
        r.to_vec::<RawBool>()
            .unwrap()
            .iter()
            .map(|b| b.0)
            .collect::<Vec<u8>>()
    };
    assert_eq!(bools(Ufunc::Less, &a, &b), [1, 0]);
    assert_eq!(bools(Ufunc::Equal, &a, &s(&["a"])), [0, 1]);
    let add = call(
        Ufunc::Add,
        &[Arg::Array(&a), Arg::Array(&s(&["c", "dd"]))],
        None,
    )
    .unwrap();
    assert_eq!(add.array.dtype(), DType::Str(4));
    assert_eq!(add.array.to_strings().unwrap(), ["abc", "add"]);
    // UFuncTypeError: ufunc 'subtract' did not contain a loop with signature matching types
    let err = |op, x: &Array, y: Arg| call(op, &[Arg::Array(x), y], None).unwrap_err();
    assert_eq!(
        err(Ufunc::Subtract, &a, Arg::Array(&a)),
        Error::UnsupportedDType {
            op: "subtract",
            dtype: DType::Str(2)
        }
    );
    let no_loop = |e| matches!(e, Error::UnsupportedDType { .. });
    assert!(no_loop(err(Ufunc::Maximum, &a, Arg::Array(&a))));
    assert!(no_loop(err(Ufunc::Less, &a, Arg::Int(1))));
    let bytes = Array::from_byte_strs(&["a"], &[1]).unwrap();
    assert!(no_loop(err(Ufunc::Equal, &a, Arg::Array(&bytes))));
}

#[test]
fn npy_round_trip() {
    let head = |d: &str| {
        let mut h = b"\x93NUMPY\x01\x00v\x00".to_vec();
        h.extend(format!("{{'descr': '{d}', 'fortran_order': False, 'shape': (2,), }}").bytes());
        h
    };
    for (a, d) in [
        (s(&["ab", "c"]), "<U2"),
        (Array::from_byte_strs(&["ab", "c"], &[2]).unwrap(), "|S2"),
    ] {
        let mut buf = Vec::new();
        write_npy(&mut buf, &a).unwrap();
        assert!(buf.starts_with(&head(d)), "{d}");
        let back = read_npy(&mut buf.as_slice()).unwrap();
        assert_eq!(back.dtype(), a.dtype());
        assert_eq!(back.element_bytes(), a.element_bytes());
    }
}
