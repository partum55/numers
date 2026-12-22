//! Property tests for the bounds-checked views of the trusted core: `Array::new`/`view` never
//! accept an element outside the storage, view operations match NumPy's index formula on a
//! flat-`Vec` reference, and copies keep values and order.

#[path = "props_common.rs"]
mod common;

use std::sync::Arc;

use common::{Model, ViewSpec, buffer, config, coords, model_values, view_spec};
use numers::{Array, DType, Order, Scalar, Storage};
use proptest::prelude::*;

const DTYPES: [DType; 6] = [
    DType::Bool,
    DType::I16,
    DType::I32,
    DType::F64,
    DType::U64,
    DType::C128,
];

/// Byte positions of the corner elements of a non-empty `shape`/`strides` array at `offset`.
fn corners(offset: usize, shape: &[usize], strides: &[isize]) -> Vec<(Vec<usize>, i128)> {
    let n = shape.len();
    (0..1usize << n)
        .map(|mask| {
            let idx: Vec<usize> = (0..n)
                .map(|k| if mask >> k & 1 == 1 { shape[k] - 1 } else { 0 })
                .collect();
            let at = offset as i128
                + idx
                    .iter()
                    .zip(strides)
                    .map(|(&i, &s)| i as i128 * s as i128)
                    .sum::<i128>();
            (idx, at)
        })
        .collect()
}

/// If `a` exists, each corner lies inside its storage and reads without error.
fn assert_in_bounds(a: &Array) {
    if a.is_empty() {
        return;
    }
    let (len, size) = (a.storage().len() as i128, a.itemsize() as i128);
    for (idx, at) in corners(a.offset(), a.shape(), a.strides()) {
        assert!(
            0 <= at && at + size <= len,
            "element {idx:?} at byte {at} of a {len}-byte storage"
        );
        a.get_scalar(&idx).unwrap();
    }
}

fn raw_layout(max_dim: usize) -> impl Strategy<Value = (Vec<usize>, Vec<isize>)> {
    (0..=4usize).prop_flat_map(move |n| {
        (
            prop::collection::vec(0..=max_dim, n),
            prop::collection::vec(-40isize..=40, n),
        )
    })
}

fn huge_dim() -> impl Strategy<Value = usize> {
    prop_oneof![
        0..=4usize,
        Just(usize::MAX),
        Just(isize::MAX as usize),
        Just(isize::MAX as usize + 1),
        Just(1usize << 62),
    ]
}

proptest! {
    #![proptest_config(config(512))]

    /// Property 1: `Array::new` either fails or every corner is inside the storage.
    #[test]
    fn new_stays_in_bounds(
        len in 0..=64usize,
        offset in 0..=80usize,
        dt in prop::sample::select(&DTYPES[..]),
        (shape, strides) in raw_layout(5),
    ) {
        let storage = Arc::new(Storage::zeroed(len));
        if let Ok(a) = Array::new(storage, offset, dt, &shape, &strides, true) {
            assert_in_bounds(&a);
        }
    }

    /// Property 1 for `Array::view`: any byte shift, shape and strides on an existing view.
    #[test]
    fn view_stays_in_bounds(
        spec in view_spec(3, 4),
        delta in -96isize..=96,
        (shape, strides) in raw_layout(5),
    ) {
        let base = buffer(spec.block() + 2, |i| i as i64);
        let a = spec.model(1).view(&base);
        if let Ok(v) = a.view(delta, &shape, &strides) {
            assert_in_bounds(&v);
        }
    }

    /// Property 1 with dimensions past `isize::MAX`, where `n as isize - 1` wraps.
    #[test]
    fn new_with_huge_dims_stays_in_bounds(
        len in 0..=12usize,
        offset in 0..=8usize,
        shape in prop::collection::vec(huge_dim(), 1..=3),
        strides in prop::collection::vec(-4isize..=4, 3),
    ) {
        // Whole `i64` elements, so that only the bounds check can refuse the layout.
        let strides: Vec<isize> = strides[..shape.len()].iter().map(|s| s * 8).collect();
        let storage = Arc::new(Storage::zeroed(len * 8));
        if let Ok(a) = Array::new(storage, offset * 8, DType::I64, &shape, &strides, true) {
            assert_in_bounds(&a);
        }
    }
}

/// View operations, each applied to the array and to its reference model.
#[derive(Clone, Debug)]
enum Op {
    Slice {
        axis: usize,
        start: usize,
        step: isize,
        len: usize,
    },
    Permute(Vec<u8>),
    BadPermute,
    T,
    Reshape(u8),
    Broadcast {
        lead: Vec<usize>,
        grow: Vec<usize>,
        bad: bool,
    },
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        3 => (0..5usize, 0..6usize, -3isize..=3, 0..5usize)
            .prop_map(|(axis, start, step, len)| Op::Slice { axis, start, step, len }),
        2 => prop::collection::vec(any::<u8>(), 8).prop_map(Op::Permute),
        1 => Just(Op::BadPermute),
        1 => Just(Op::T),
        2 => (0..4u8).prop_map(Op::Reshape),
        2 => (
            prop::collection::vec(1..=3usize, 0..=2),
            prop::collection::vec(1..=3usize, 8),
            prop::bool::weighted(0.2),
        )
            .prop_map(|(lead, grow, bad)| Op::Broadcast { lead, grow, bad }),
    ]
}

fn c_strides(shape: &[usize]) -> Vec<isize> {
    let mut s = vec![1isize; shape.len()];
    for k in (0..shape.len().saturating_sub(1)).rev() {
        s[k] = s[k + 1] * shape[k + 1] as isize;
    }
    s
}

/// Elements in C order sit at consecutive positions (NumPy's C-contiguity).
fn is_c_contiguous(m: &Model) -> bool {
    coords(&m.shape)
        .iter()
        .enumerate()
        .all(|(k, c)| m.pos(c) == m.off as usize + k)
}

/// Applies `op` to `a` and `m`; returns `None` when the model says the op must fail.
fn apply(a: &Array, m: &Model, op: &Op) -> Option<(Array, Model)> {
    let n = m.shape.len();
    match op {
        Op::Slice {
            axis,
            start,
            step,
            len,
        } => {
            let got = a.slice(*axis, *start, *step, *len);
            let ok = *axis < n
                && (*len == 0 || {
                    let last = *start as isize + (*len as isize - 1) * step;
                    *start < m.shape[*axis] && (0..m.shape[*axis] as isize).contains(&last)
                });
            if !ok {
                assert!(got.is_err(), "{op:?} on {m:?} should fail");
                return None;
            }
            let mut r = m.clone();
            if *len > 0 {
                r.off += *start as isize * m.strides[*axis];
            }
            r.shape[*axis] = *len;
            r.strides[*axis] *= step;
            Some((got.unwrap(), r))
        }
        Op::Permute(keys) => {
            let mut perm: Vec<usize> = (0..n).collect();
            perm.sort_by_key(|&k| keys[k]);
            let r = Model {
                off: m.off,
                shape: perm.iter().map(|&p| m.shape[p]).collect(),
                strides: perm.iter().map(|&p| m.strides[p]).collect(),
            };
            Some((a.permute(&perm).unwrap(), r))
        }
        Op::BadPermute => {
            let mut perm: Vec<usize> = (0..n).collect();
            match n {
                0 => perm.push(0),
                1 => perm[0] = 1,
                _ => perm[1] = 0,
            }
            assert!(a.permute(&perm).is_err(), "{perm:?} is not a permutation");
            None
        }
        Op::T => Some((a.t(), m.reversed())),
        Op::Reshape(kind) => {
            let len = m.count();
            let shape = match kind {
                0 => vec![len],
                1 => vec![1, len],
                2 => vec![len + 1],
                _ if len > 0 && len.is_multiple_of(2) => vec![2, len / 2],
                _ => vec![],
            };
            let got = a.reshape(&shape);
            let fits = shape.iter().product::<usize>() == len;
            if !fits || !is_c_contiguous(m) {
                assert!(got.is_none(), "reshape {m:?} to {shape:?} needs a copy");
                return None;
            }
            let r = Model {
                off: m.off,
                strides: c_strides(&shape),
                shape,
            };
            Some((got.expect("contiguous reshape is a view"), r))
        }
        Op::Broadcast { lead, grow, bad } => {
            if n >= 6 {
                return None;
            }
            let mut shape = lead.clone();
            let mut strides = vec![0; lead.len()];
            for ((&was, &st), &g) in m.shape.iter().zip(&m.strides).zip(grow) {
                let d = if was == 1 { g } else { was };
                shape.push(d);
                strides.push(if d == was { st } else { 0 });
            }
            let wrong = m.shape.iter().position(|&d| d != 1);
            if let (true, Some(k)) = (*bad, wrong) {
                shape[lead.len() + k] += 1;
                assert!(a.broadcast_to(&shape).is_err(), "{m:?} to {shape:?}");
                return None;
            }
            let r = Model {
                off: m.off,
                shape,
                strides,
            };
            Some((a.broadcast_to(&r.shape).unwrap(), r))
        }
    }
}

fn value(i: usize) -> i64 {
    ((i as i64) << 32) - i as i64 - 1
}

fn check(a: &Array, m: &Model, data: &[i64], base: &Array) {
    assert_eq!(a.shape(), &m.shape[..]);
    assert!(a.shares_storage(base));
    for c in coords(&m.shape) {
        assert_eq!(
            a.get_scalar(&c).unwrap(),
            Scalar::I64(data[m.pos(&c)]),
            "at {c:?}"
        );
    }
}

/// `view_as` to a type of the same size, and to `i32`, which splits the last axis in two.
fn check_view_as(a: &Array, m: &Model, data: &[i64]) {
    let u = a.view_as(DType::U64).unwrap();
    for c in coords(&m.shape) {
        assert_eq!(
            u.get_scalar(&c).unwrap(),
            Scalar::U64(data[m.pos(&c)] as u64)
        );
    }
    let got = a.view_as(DType::I32);
    let n = m.shape.len();
    // As NumPy, an empty array takes the view whatever its strides.
    let empty = m.shape.contains(&0);
    if n == 0 || (!empty && m.shape[n - 1] > 1 && m.strides[n - 1] != 1) {
        assert!(got.is_err(), "i32 view of {m:?}");
        return;
    }
    let v = got.unwrap();
    let mut shape = m.shape.clone();
    shape[n - 1] *= 2;
    assert_eq!(v.shape(), &shape[..]);
    for c in coords(&shape) {
        let mut src = c.clone();
        src[n - 1] /= 2;
        let x = data[m.pos(&src)];
        let half = if c[n - 1] % 2 == 0 { x } else { x >> 32 };
        assert_eq!(
            v.get_scalar(&c).unwrap(),
            Scalar::I32(half as i32),
            "at {c:?}"
        );
    }
}

/// Property 3: copies and `to_vec` keep values and C (or F) element order.
fn check_copies(a: &Array, m: &Model, data: &[i64]) {
    let c_order = model_values(m, data);
    let f_order = model_values(&m.reversed(), data);
    assert_eq!(a.to_vec::<i64>().unwrap(), c_order);
    let c = a.copy(Order::C);
    assert!(c.is_c_contiguous() && !c.shares_storage(a));
    assert_eq!(c.as_slice::<i64>().unwrap(), &c_order[..]);
    let f = a.copy(Order::F);
    assert!(f.is_f_contiguous() && !f.shares_storage(a));
    assert_eq!(f.t().as_slice::<i64>().unwrap(), &f_order[..]);
}

fn base_for(spec: &ViewSpec, pad: usize) -> (Vec<i64>, Array, Model) {
    let data: Vec<i64> = (0..spec.block() + 2 * pad).map(value).collect();
    let base = buffer(data.len(), |i| data[i]);
    (data, base, spec.model(pad))
}

proptest! {
    #![proptest_config(config(256))]

    /// Property 2 (and 3 at the end): chains of view ops match the NumPy formula.
    #[test]
    fn view_ops_match_reference(
        spec in view_spec(4, 4),
        pad in 0..3usize,
        ops in prop::collection::vec(op(), 0..6),
    ) {
        let (data, base, mut m) = base_for(&spec, pad);
        let mut a = m.view(&base);
        check(&a, &m, &data, &base);
        for op in &ops {
            if let Some((na, nm)) = apply(&a, &m, op) {
                check(&na, &nm, &data, &base);
                (a, m) = (na, nm);
            }
        }
        check_view_as(&a, &m, &data);
        check_copies(&a, &m, &data);
    }

    /// Property 3 on any injective strided view, including the empty and 0-d ones.
    #[test]
    fn copies_keep_values_and_order(spec in view_spec(4, 4), pad in 0..3usize) {
        let (data, base, m) = base_for(&spec, pad);
        check_copies(&m.view(&base), &m, &data);
    }
}
