//! Computing with fixed-width strings; every expected value is a NumPy output.

use numers::sort::{SearchSide, SortKind, UniqueOptions, argsort, searchsorted, sort, unique_with};
use numers::ufunc::{Arg, Ufunc, call};
use numers::{Array, Complex, DType, RawBool};

fn s(v: &[&str]) -> Array {
    Array::from_strs(v, &[v.len()]).unwrap()
}

fn texts(a: &Array) -> Vec<String> {
    a.to_strings().unwrap()
}

fn i64s(a: &Array) -> Vec<i64> {
    a.to_vec::<i64>().unwrap()
}

#[test]
fn sorting() {
    let a = s(&["pear", "apple", "fig", "apple", "b"]);
    let sorted = sort(&a, None, SortKind::Quicksort).unwrap();
    assert_eq!(texts(&sorted), ["apple", "apple", "b", "fig", "pear"]);
    let order = argsort(&a, None, SortKind::Stable).unwrap();
    assert_eq!(i64s(&order), [1, 3, 4, 2, 0]);
    let at = searchsorted(&sorted, &s(&["b", "banana", "z"]), SearchSide::Left).unwrap();
    assert_eq!(i64s(&at), [2, 3, 5]);
    let x = Array::from_strs(&["b", "a", "b", "c"], &[2, 2]).unwrap();
    let all = UniqueOptions {
        index: true,
        inverse: true,
        counts: true,
        ..Default::default()
    };
    let u = unique_with(&x, all).unwrap();
    assert_eq!(texts(&u.values), ["a", "b", "c"]);
    assert_eq!(i64s(&u.indices.unwrap()), [1, 0, 3]);
    assert_eq!(i64s(&u.inverse.unwrap()), [1, 0, 1, 2]);
    assert_eq!(i64s(&u.counts.unwrap()), [1, 2, 1]);
}

#[test]
fn casts() {
    let text = |a: Array, to| texts(&a.astype(to).unwrap());
    let ints = Array::from_vec(vec![1i64, -20], &[2]).unwrap();
    assert_eq!(ints.astype(DType::Str(0)).unwrap().dtype(), DType::Str(21));
    assert_eq!(text(ints, DType::Str(0)), ["1", "-20"]);
    let floats = Array::from_vec(vec![1.5, 0.1, 1e20, f64::NAN], &[4]).unwrap();
    assert_eq!(text(floats, DType::Str(0)), ["1.5", "0.1", "1e+20", "nan"]);
    let c = Array::from_vec(vec![Complex::new(1.0, 2.0)], &[1]).unwrap();
    assert_eq!(text(c, DType::Str(0)), ["(1+2j)"]);
    let cut = Array::from_vec(vec![123456i64], &[1]).unwrap();
    assert_eq!(text(cut, DType::Str(3)), ["123"]);

    let n = s(&["1_0", " 7 ", "-3"]).astype(DType::I16).unwrap();
    assert_eq!(n.to_vec::<i16>().unwrap(), [10, 7, -3]);
    let b = s(&["2.5", "inf"]).astype(DType::Bytes(0)).unwrap();
    let f = b.astype(DType::F32).unwrap();
    assert_eq!(f.to_vec::<f32>().unwrap(), [2.5, f32::INFINITY]);
    let z = s(&["1+2j"]).astype(DType::C128).unwrap();
    assert_eq!(
        z.to_vec::<Complex<f64>>().unwrap(),
        [Complex::new(1.0, 2.0)]
    );
    for (bad, to) in [("x", DType::F64), ("1.0", DType::I64), ("1__0", DType::I64)] {
        assert!(s(&[bad]).astype(to).is_err(), "{bad}");
    }
    assert!(s(&["é"]).astype(DType::Bytes(0)).is_err());
}

#[test]
fn ufuncs() {
    let bools = |op, x: &Array, y: &Array| -> Vec<u8> {
        let r = call(op, &[Arg::Array(x), Arg::Array(y)], None).unwrap();
        let r = r.array.to_vec::<RawBool>().unwrap();
        r.iter().map(|b| b.0).collect()
    };
    let a = s(&["ab", "a"]);
    assert_eq!(bools(Ufunc::Less, &a, &s(&["abc", "a"])), [1, 0]);
    assert_eq!(bools(Ufunc::Equal, &a, &s(&["a"])), [0, 1]);
    let add = |x: &Array, y: &Array| call(Ufunc::Add, &[Arg::Array(x), Arg::Array(y)], None);
    let joined = add(&a, &s(&["c", "dd"])).unwrap().array;
    assert_eq!(joined.dtype(), DType::Str(4));
    assert_eq!(texts(&joined), ["abc", "add"]);
    assert!(call(Ufunc::Subtract, &[Arg::Array(&a), Arg::Array(&a)], None).is_err());
    assert!(add(&a, &a.astype(DType::Bytes(0)).unwrap()).is_err());
}

#[test]
fn set_routines_and_partition() {
    use numers::math_fn::{intersect1d, lexsort, setdiff1d, setxor1d, union1d};
    let (a, b) = (s(&["b", "a", "b"]), s(&["bb", "b", "a"]));
    assert_eq!(texts(&union1d(&a, &b).unwrap()), ["a", "b", "bb"]);
    assert_eq!(texts(&setxor1d(&a, &b, false).unwrap()), ["bb"]);
    assert_eq!(texts(&setdiff1d(&b, &a, false).unwrap()), ["bb"]);
    let (v, at) = intersect1d(&a, &b, false, true).unwrap();
    let (i, j) = at.unwrap();
    assert_eq!(
        (texts(&v), i64s(&i), i64s(&j)),
        (vec!["a".into(), "b".into()], vec![1, 0], vec![2, 1])
    );
    assert_eq!(
        i64s(&lexsort(&[s(&["b", "a", "c"])], -1).unwrap()),
        [1, 0, 2]
    );
    let p = numers::sort::partition(&s(&["c", "a", "b"]), &[1], Some(0)).unwrap();
    assert_eq!(texts(&p), ["a", "b", "c"]);
}
