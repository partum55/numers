//! Public-surface checks for the shape and index modules: dtype promotion in joins, 10-D and
//! negative-stride views, indexing through views, and error variants. Expected values come from
//! NumPy 2.3.5.

use numers::index::{IndexItem, IndexOutput, IndexValue, bincount, nonzero};
use numers::shape::{array_split, concatenate};
use numers::{Array, Complex, DType, Error, INTP, Item, Order, RawBool, Scalar};

fn v<T: Item>(a: &Array) -> Vec<T> {
    a.to_vec().expect("dtype matches")
}

fn i64s(data: &[i64], shape: &[usize]) -> Array {
    Array::from_vec(data.to_vec(), shape).unwrap()
}

fn arange(n: i64, shape: &[usize]) -> Array {
    i64s(&(0..n).collect::<Vec<_>>(), shape)
}

fn sl(start: Option<isize>, stop: Option<isize>, step: Option<isize>) -> IndexItem {
    IndexItem::Slice { start, stop, step }
}

fn arr(out: IndexOutput) -> Array {
    match out {
        IndexOutput::Array(a) => a,
        IndexOutput::Scalar(s) => panic!("expected array, got {s:?}"),
        IndexOutput::Element(_) => panic!("a number is a scalar"),
    }
}

#[test]
fn concatenate_promotes_dtypes() {
    let cases = [
        (
            Array::from_vec(vec![1i32, 2], &[2]).unwrap(),
            Array::from_vec(vec![0.5f32], &[1]).unwrap(),
            DType::F64,
        ),
        (
            Array::from_vec(vec![1u8], &[1]).unwrap(),
            Array::from_vec(vec![-1i8], &[1]).unwrap(),
            DType::I16,
        ),
        (
            Array::from_vec(vec![RawBool(1)], &[1]).unwrap(),
            Array::from_vec(vec![3i8], &[1]).unwrap(),
            DType::I8,
        ),
        (
            Array::from_vec(vec![Complex::new(1.0f32, 2.0)], &[1]).unwrap(),
            Array::from_vec(vec![0.5f64], &[1]).unwrap(),
            DType::C128,
        ),
    ];
    for (a, b, want) in &cases {
        assert_eq!(concatenate(&[a, b], Some(0)).unwrap().dtype(), *want);
    }
    let c = concatenate(&[&cases[3].0, &cases[3].1], Some(0)).unwrap();
    assert_eq!(
        v::<Complex<f64>>(&c),
        vec![Complex::new(1.0, 2.0), Complex::new(0.5, 0.0)]
    );
}

#[test]
fn ten_dim_transpose_and_moveaxis() {
    let shape = [1, 2, 1, 2, 1, 2, 1, 2, 1, 2];
    let a = arange(32, &shape);
    let t = a.transpose(None).unwrap();
    assert_eq!(t.shape(), &[2, 1, 2, 1, 2, 1, 2, 1, 2, 1]);
    assert!(!t.is_c_contiguous() && t.shares_storage(&a));
    assert_eq!(
        v::<i64>(&t.flatten(Order::C)),
        vec![
            0, 16, 8, 24, 4, 20, 12, 28, 2, 18, 10, 26, 6, 22, 14, 30, 1, 17, 9, 25, 5, 21, 13, 29,
            3, 19, 11, 27, 7, 23, 15, 31
        ]
    );
    let m = a.moveaxis(&[1], &[-1]).unwrap();
    let want: Vec<i64> = (0..16).flat_map(|i| [i, i + 16]).collect();
    assert_eq!(v::<i64>(&m), want);

    // a[..., None, 0]
    let e = arr(a
        .get(&[IndexItem::Ellipsis, IndexItem::NewAxis, IndexItem::Int(0)])
        .unwrap());
    assert_eq!(e.shape(), &[1, 2, 1, 2, 1, 2, 1, 2, 1, 1]);
}

#[test]
fn negative_stride_views_through_get_and_set() {
    let b = arange(15, &[3, 5]);
    // b[::-1, ::-2]
    let r = arr(b
        .get(&[sl(None, None, Some(-1)), sl(None, None, Some(-2))])
        .unwrap());
    assert_eq!(r.shape(), &[3, 3]);
    assert!(r.shares_storage(&b));
    assert_eq!(v::<i64>(&r), vec![14, 12, 10, 9, 7, 5, 4, 2, 0]);

    // rot90 and roll of reversed views.
    let rev_cols = arr(b
        .get(&[IndexItem::Ellipsis, sl(None, None, Some(-1))])
        .unwrap());
    assert_eq!(
        v::<i64>(&rev_cols.rot90(1, (0, 1)).unwrap()),
        vec![0, 5, 10, 1, 6, 11, 2, 7, 12, 3, 8, 13, 4, 9, 14]
    );
    let rev_rows = arr(b.get(&[sl(None, None, Some(-1))]).unwrap());
    assert_eq!(
        v::<i64>(&rev_rows.roll(&[1, -2], Some(&[0, 1])).unwrap()),
        vec![2, 3, 4, 0, 1, 12, 13, 14, 10, 11, 7, 8, 9, 5, 6]
    );

    // c[:, ::-1][1, 1:3] = -1 writes through to the base.
    let c = Array::from_vec((0..12).map(f64::from).collect::<Vec<_>>(), &[3, 4]).unwrap();
    let view = arr(c
        .get(&[sl(None, None, None), sl(None, None, Some(-1))])
        .unwrap());
    // SAFETY: a single thread, and no element is borrowed during the write.
    unsafe { view.writer_shared() }
        .set(
            &[IndexItem::Int(1), sl(Some(1), Some(3), None)],
            IndexValue::Scalar(Scalar::F64(-1.0)),
        )
        .unwrap();
    assert_eq!(
        v::<f64>(&c),
        vec![
            0.0, 1.0, 2.0, 3.0, 4.0, -1.0, -1.0, 7.0, 8.0, 9.0, 10.0, 11.0
        ]
    );
}

#[test]
fn advanced_indexing_on_transposed_views() {
    let b = arange(15, &[3, 5]);
    let bt = b.t();
    let idx = i64s(&[4, 0, -1], &[3]);
    let f = arr(bt.get(&[IndexItem::IntArray(idx)]).unwrap());
    assert_eq!(v::<i64>(&f), vec![4, 9, 14, 0, 5, 10, 4, 9, 14]);

    let mask: Vec<RawBool> = v::<i64>(&bt)
        .iter()
        .map(|x| RawBool::from(x % 4 == 0))
        .collect();
    let mask = Array::from_vec(mask, &[5, 3]).unwrap();
    let m = arr(bt.get(&[IndexItem::BoolMask(mask)]).unwrap());
    assert_eq!(v::<i64>(&m), vec![0, 12, 8, 4]);

    let t = bt.take(&i64s(&[-1, 0], &[2]), Some(1)).unwrap();
    assert_eq!(v::<i64>(&t), vec![10, 0, 11, 1, 12, 2, 13, 3, 14, 4]);

    let mask: Vec<RawBool> = v::<i64>(&bt)
        .iter()
        .map(|x| RawBool::from(x % 5 == 0))
        .collect();
    let nz = nonzero(&Array::from_vec(mask, &[5, 3]).unwrap()).unwrap();
    assert_eq!(nz[0].dtype(), INTP);
    assert_eq!(v::<i64>(&nz[0]), vec![0, 0, 0]);
    assert_eq!(v::<i64>(&nz[1]), vec![0, 1, 2]);
}

#[test]
fn zero_d_and_empty_shapes() {
    let z = Array::from_scalar(Scalar::F32(2.5)).unwrap();
    assert!(
        matches!(z.get(&[IndexItem::Ellipsis]).unwrap(), IndexOutput::Array(a) if a.ndim() == 0)
    );
    assert_eq!(arr(z.get(&[IndexItem::NewAxis]).unwrap()).shape(), &[1]);

    let e = Array::zeros(DType::F64, &[0, 3], Order::C).unwrap();
    let parts = array_split(&e, 2, 0).unwrap();
    assert_eq!(
        parts.iter().map(|p| p.shape().to_vec()).collect::<Vec<_>>(),
        vec![vec![0, 3]; 2]
    );
    assert_eq!(e.flatnonzero().unwrap().shape(), &[0]);

    let w = Array::from_vec(vec![0.5f32, 1.0, 1.0, 2.0], &[4]).unwrap();
    let bc = bincount(&i64s(&[0, 1, 1, 3], &[4]), Some(&w), 0).unwrap();
    assert_eq!(v::<f64>(&bc), vec![0.5, 2.0, 0.0, 2.0]);
}

#[test]
fn zero_d_empty_key_returns_scalar() {
    let z = Array::from_scalar(Scalar::F32(2.5)).unwrap();
    assert!(matches!(z.get(&[]).unwrap(), IndexOutput::Scalar(Scalar::F32(x)) if x == 2.5));
}

#[test]
fn error_variants() {
    let b = arange(6, &[2, 3]);
    assert!(matches!(
        b.get(&[IndexItem::Int(2)]),
        Err(Error::IndexOutOfRange { .. })
    ));
    assert!(matches!(
        b.get(&[IndexItem::Int(-3)]),
        Err(Error::IndexOutOfRange { .. })
    ));
    assert_eq!(
        b.get(&[sl(None, None, Some(0))]).err(),
        Some(Error::ZeroStep)
    );
    assert!(b.get(&[IndexItem::Ellipsis, IndexItem::Ellipsis]).is_err());
    assert!(
        b.get(&[IndexItem::Int(0), IndexItem::Int(0), IndexItem::Int(0)])
            .is_err()
    );
    assert_eq!(
        b.transpose(Some(&[0, 0])).err(),
        Some(Error::NotAPermutation)
    );
    assert!(matches!(
        b.swapaxes(0, 2),
        Err(Error::AxisOutOfRange { .. })
    ));
    assert!(b.squeeze(Some(&[0])).is_err());
    assert!(b.reshape_copy(&[4, -1], Order::C).is_err());
    assert!(b.reshape_copy(&[-1, -1], Order::C).is_err());
    let c = arange(4, &[2, 2]);
    assert_eq!(
        concatenate(&[&b, &c], Some(0)).err(),
        Some(Error::ShapeMismatch)
    );
    assert!(concatenate(&[], Some(0)).is_err());
    let deep = Array::zeros(DType::U8, &[1; 64], Order::C).unwrap();
    assert!(matches!(deep.expand_dims(&[0]), Err(Error::TooManyDims(_))));
    let mask = Array::from_vec(vec![RawBool(1)], &[1]).unwrap();
    assert!(b.get(&[IndexItem::BoolMask(mask)]).is_err());
}

#[test]
fn block_checks_depths_and_keeps_fortran_order() {
    use numers::shape::{Block, block};
    let a = arange(4, &[2, 2]);
    let leaf = || Block::Array(&a);
    let row = || Block::List(vec![leaf(), leaf()]);
    let out = block(&Block::List(vec![row(), row()])).unwrap();
    assert_eq!(out.shape(), &[4, 4]);
    assert_eq!(v::<i64>(&out)[..4], [0, 1, 0, 1]);
    let uneven = Block::List(vec![row(), leaf()]);
    assert_eq!(block(&uneven).unwrap_err(), Error::ShapeMismatch);
    let empty = Block::List(vec![]);
    assert_eq!(block(&empty).unwrap_err(), Error::Empty);

    let f = a.t();
    let one = block(&Block::List(vec![Block::Array(&f)])).unwrap();
    assert!(one.is_f_contiguous() && !one.shares_storage(&f));
    assert_eq!(v::<i64>(&one), [0, 2, 1, 3]);
}

#[test]
fn flat_reads_and_writes_in_c_order() {
    use numers::index::{flat_get, flat_set};
    let base = arange(12, &[3, 4]);
    let t = base.t();
    let get = |k: IndexItem| flat_get(&t, &k);
    assert_eq!(
        v::<i64>(&arr(get(sl(Some(1), Some(4), None)).unwrap())),
        [4, 8, 1]
    );
    let idx = IndexItem::IntArray(i64s(&[-1, 1], &[1, 2]));
    let picked = arr(get(idx.clone()).unwrap());
    assert_eq!(
        (picked.shape(), v::<i64>(&picked)),
        (&[1, 2][..], vec![11, 4])
    );
    assert_eq!(
        get(IndexItem::Int(12)).unwrap_err(),
        Error::Index("index 12 is out of bounds for size 12".into())
    );
    // A contiguous array gives a copy too.
    assert!(!arr(flat_get(&base, &IndexItem::Ellipsis).unwrap()).shares_storage(&base));

    flat_set(&t, &idx, &i64s(&[50], &[1])).unwrap();
    assert_eq!((v::<i64>(&base)[4], v::<i64>(&base)[11]), (50, 50));
    let two = i64s(&[1, 2], &[2]);
    assert_eq!(
        flat_set(&t, &IndexItem::Int(0), &two),
        Err(Error::InvalidValue)
    );
    flat_set(&t, &IndexItem::Ellipsis, &t.clone()).unwrap();
    assert_eq!(v::<i64>(&base)[..4], [0, 1, 2, 3]);
}

#[test]
fn resize_in_place_keeps_memory_order() {
    use numers::manip::resize_in_place;
    let mut f = arange(4, &[2, 2]).copy(Order::F);
    resize_in_place(&mut f, &[3, 3], true).unwrap();
    assert!(f.is_f_contiguous());
    assert_eq!(v::<i64>(&f), [0, 3, 0, 2, 0, 0, 1, 0, 0]);

    let mut a = arange(6, &[6]);
    let view = a.slice(0, 0, 2, 3).unwrap();
    let mut gaps = view.clone();
    assert_eq!(
        resize_in_place(&mut gaps, &[2], false),
        Err(Error::InvalidValue)
    );
    assert_eq!(resize_in_place(&mut a, &[2], true), Err(Error::Shared));
    resize_in_place(&mut a, &[2, 3], true).unwrap(); // the same number of elements: only the shape
    resize_in_place(&mut a, &[2], false).unwrap();
    assert_eq!((v::<i64>(&a), v::<i64>(&view)), (vec![0, 1], vec![0, 2, 4]));
}

#[test]
fn join_into_out_casts_each_input_once() {
    use numers::Casting;
    use numers::shape::{JoinMode, join_with};
    let a = arange(6, &[6]);
    let (head, tail) = (a.slice(0, 0, 1, 3).unwrap(), a.slice(0, 3, 1, 3).unwrap());
    let mode = JoinMode::Concatenate(Some(0));
    join_with(
        &[&tail, &head],
        mode,
        None,
        // SAFETY: a single thread, and no element is borrowed during the write.
        Some(unsafe { a.writer_shared() }),
        Casting::No,
    )
    .unwrap();
    assert_eq!(v::<i64>(&a), [3, 4, 5, 0, 1, 2]);
    let stacked = join_with(
        &[&head, &tail],
        JoinMode::Stack(1),
        Some(DType::F32),
        None,
        Casting::SameKind,
    );
    assert_eq!(v::<f32>(&stacked.unwrap()), [3.0, 0.0, 4.0, 1.0, 5.0, 2.0]);
    let mut small = arange(5, &[5]);
    assert!(
        join_with(
            &[&head, &tail],
            mode,
            None,
            Some(small.writer().unwrap()),
            Casting::No
        )
        .is_err()
    );
    assert_eq!(
        join_with(&[&head], mode, Some(DType::I8), None, Casting::Safe).unwrap_err(),
        Error::CastError {
            from: DType::I64,
            to: DType::I8
        }
    );
}

#[test]
fn byteswap_and_shared_memory() {
    use numers::manip::{byteswap, byteswap_in_place};
    let z = Array::from_vec(vec![Complex::new(1.0f32, 2.0)], &[1]).unwrap();
    let s = v::<Complex<f32>>(&byteswap(&z).unwrap())[0];
    assert_eq!(s.re.to_bits(), 1.0f32.to_bits().swap_bytes());
    assert_eq!(s.im.to_bits(), 2.0f32.to_bits().swap_bytes());

    let a = arange(12, &[3, 4]);
    let (evens, odds) = (a.slice(1, 0, 2, 2).unwrap(), a.slice(1, 1, 2, 2).unwrap());
    // SAFETY: a single thread, and no element is borrowed during the write.
    byteswap_in_place(unsafe { odds.writer_shared() }).unwrap();
    assert_eq!(v::<i64>(&a)[..2], [0, 1i64.swap_bytes()]);
    assert!(evens.may_share_memory(&odds) && !evens.shares_memory(&odds));
    assert!(evens.t().shares_memory(&a.slice(0, 1, 1, 1).unwrap()));
    assert!(!a.shares_memory(&a.copy(Order::C)));
}
