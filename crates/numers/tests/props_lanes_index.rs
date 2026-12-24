//! Property tests for lane iteration (`zip_lanes_into`, `for_each_row(_mut)`) and basic
//! indexing (`get`/`set` with int, slice, newaxis and ellipsis keys).

#[path = "props_common.rs"]
mod common;

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use common::{Model, ViewSpec, buffer, config, coords, spec_for, view_spec};
use numers::index::{IndexItem, IndexOutput, IndexValue};
use numers::{Array, DType, Order, Scalar};
use proptest::prelude::*;

fn value(i: usize) -> i64 {
    (i as i64) * 1_000_003 % 65_521 - 30_000
}

/// Order-sensitive digest of a lane.
fn digest(lane: &[i64]) -> i64 {
    lane.iter().enumerate().fold(7i64, |h, (k, &v)| {
        h.wrapping_mul(31).wrapping_add(v * (k as i64 + 1))
    })
}

/// Index of `shape` at outer index `outer` (all axes but `axis`) and `j` along `axis`.
fn at(outer: &[usize], axis: usize, j: usize) -> Vec<usize> {
    let mut c = outer.to_vec();
    c.insert(axis, j);
    c
}

fn without(shape: &[usize], axis: usize) -> Vec<usize> {
    let mut s = shape.to_vec();
    s.remove(axis);
    s
}

#[derive(Clone, Debug)]
struct LaneCase {
    outer: Vec<usize>,
    axis: usize,
    lens: (usize, usize),
    input: (ViewSpec, usize),
    out: (ViewSpec, usize),
    fresh_out: bool,
    lane_work: usize,
}

fn lane_case() -> impl Strategy<Value = LaneCase> {
    (
        prop::collection::vec(0..=4usize, 0..=2),
        0..=4usize,
        0..=4usize,
    )
        .prop_flat_map(|(outer, in_len, out_len)| {
            let n = outer.len() + 1;
            (0..n).prop_flat_map(move |axis| {
                let in_shape = at(&outer, axis, in_len);
                let out_shape = at(&outer, axis, out_len);
                (
                    (spec_for(in_shape), any::<usize>()),
                    (spec_for(out_shape), any::<usize>()),
                    any::<bool>(),
                    prop::sample::select(&[1usize, 1 << 10, 1 << 15, 1 << 20][..]),
                    Just((outer.clone(), axis, in_len, out_len)),
                )
                    .prop_map(
                        |(input, out, fresh_out, lane_work, (outer, axis, i, o))| LaneCase {
                            outer,
                            axis,
                            lens: (i, o),
                            input,
                            out,
                            fresh_out,
                            lane_work,
                        },
                    )
            })
        })
}

fn place(spec: &ViewSpec, at: usize, len: usize) -> Model {
    spec.model(at % (len - spec.block() + 1))
}

/// Property 6: `zip_lanes_into` calls `f` once per lane, pairing lanes at the same outer index.
fn check_zip_lanes(case: &LaneCase) {
    let (in_len, out_len) = case.lens;
    let len = case.input.0.block().max(case.out.0.block()) + 4;
    let data: Vec<i64> = (0..len).map(value).collect();
    let base = buffer(len, |i| data[i]);
    let mi = place(&case.input.0, case.input.1, len);
    let input = mi.view(&base);
    let (out, mo) = if case.fresh_out {
        let shape = at(&case.outer, case.axis, out_len);
        (Array::zeros(DType::I64, &shape, Order::C).unwrap(), None)
    } else {
        let m = place(&case.out.0, case.out.1, len);
        (m.view(&base), Some(m))
    };
    let old = |c: &[usize]| mo.as_ref().map_or(0, |m| data[m.pos(c)]);
    let calls = AtomicUsize::new(0);
    input
        .zip_lanes_into(
            // SAFETY: a single thread, and no element is borrowed during the write.
            unsafe { out.writer_shared() },
            case.axis,
            case.lane_work,
            || (),
            |_, lane: &[i64], dst: &mut [i64]| {
                calls.fetch_add(1, Ordering::Relaxed);
                assert_eq!((lane.len(), dst.len()), (in_len, out_len));
                let d = digest(lane);
                for (j, x) in dst.iter_mut().enumerate() {
                    *x = x.wrapping_add(d.wrapping_add(j as i64));
                }
            },
        )
        .unwrap();
    let outer = coords(&case.outer);
    let lanes = if out.is_empty() { 0 } else { outer.len() };
    assert_eq!(calls.into_inner(), lanes);
    if lanes == 0 {
        return;
    }
    for o in &outer {
        let lane: Vec<i64> = (0..in_len)
            .map(|j| data[mi.pos(&at(o, case.axis, j))])
            .collect();
        let d = digest(&lane);
        for j in 0..out_len {
            let c = at(o, case.axis, j);
            let want = old(&c).wrapping_add(d.wrapping_add(j as i64));
            assert_eq!(out.get_scalar(&c).unwrap(), Scalar::I64(want), "at {c:?}");
        }
    }
}

/// Property 6: `for_each_row` and `for_each_row_mut` visit each lane once, with its values.
fn check_rows(spec: &ViewSpec, axis: usize, negative: bool) {
    let m = spec.model(1);
    let n = m.shape.len();
    let data: Vec<i64> = (0..spec.block() + 2).map(value).collect();
    let base = buffer(data.len(), |i| data[i]);
    let a = m.view(&base);
    let arg = if negative {
        axis as isize - n as isize
    } else {
        axis as isize
    };
    let outer_shape = without(&m.shape, axis);
    let lanes = if a.is_empty() {
        vec![]
    } else {
        coords(&outer_shape)
    };
    let lane_of = |o: &[usize]| -> Vec<i64> {
        (0..m.shape[axis])
            .map(|j| data[m.pos(&at(o, axis, j))])
            .collect()
    };

    let mut seen = HashMap::new();
    a.for_each_row(arg, |o: &[usize], lane: &[i64]| {
        assert_eq!(lane, &lane_of(o)[..], "lane {o:?}");
        *seen.entry(o.to_vec()).or_insert(0) += 1;
    })
    .unwrap();
    assert_eq!(seen.len(), lanes.len());
    assert!(seen.values().all(|&k| k == 1));

    let mut seen = HashMap::new();
    // SAFETY: a single thread, and no element is borrowed during the write.
    unsafe { a.writer_shared() }
        .for_each_row_mut(arg, |o: &[usize], lane: &mut [i64]| {
            *seen.entry(o.to_vec()).or_insert(0) += 1;
            let d = digest(lane);
            for (j, x) in lane.iter_mut().enumerate() {
                *x = x.wrapping_add(d.wrapping_add(j as i64));
            }
        })
        .unwrap();
    assert_eq!(seen.len(), lanes.len());
    assert!(seen.values().all(|&k| k == 1));
    let mut want = data.clone();
    for o in &lanes {
        let d = digest(&lane_of(o));
        for j in 0..m.shape[axis] {
            let p = m.pos(&at(o, axis, j));
            want[p] = data[p].wrapping_add(d.wrapping_add(j as i64));
        }
    }
    assert_eq!(base.to_vec::<i64>().unwrap(), want);
}

/// A key item, kept close to NumPy's syntax.
#[derive(Clone, Debug)]
enum Key {
    Int(isize),
    Slice(Option<isize>, Option<isize>, Option<isize>),
    NewAxis,
    Ellipsis,
}

fn key_item() -> impl Strategy<Value = Key> {
    let bound = || prop::option::weighted(0.7, -7isize..=7);
    prop_oneof![
        3 => (-6isize..=6).prop_map(Key::Int),
        4 => (bound(), bound(), prop::option::weighted(0.6, -3isize..=3))
            .prop_map(|(a, b, s)| Key::Slice(a, b, s)),
        1 => Just(Key::NewAxis),
        1 => Just(Key::Ellipsis),
    ]
}

fn to_item(k: &Key) -> IndexItem {
    match *k {
        Key::Int(i) => IndexItem::Int(i),
        Key::Slice(start, stop, step) => IndexItem::Slice { start, stop, step },
        Key::NewAxis => IndexItem::NewAxis,
        Key::Ellipsis => IndexItem::Ellipsis,
    }
}

/// `start:stop:step` on an axis of length `n` as `(start, len)`, by `PySlice_AdjustIndices`.
fn adjust(n: usize, start: Option<isize>, stop: Option<isize>, step: isize) -> (usize, usize) {
    let n = n as isize;
    let clamp = |v: Option<isize>, default: isize| match v {
        None => default,
        Some(v) if v < 0 => (v + n).max(if step < 0 { -1 } else { 0 }),
        Some(v) => v.min(if step < 0 { n - 1 } else { n }),
    };
    let (lo, hi) = if step > 0 {
        (clamp(start, 0), clamp(stop, n))
    } else {
        (clamp(start, n - 1), clamp(stop, -1))
    };
    let len = if step > 0 && hi > lo {
        (hi - lo + step - 1) / step
    } else if step < 0 && lo > hi {
        (lo - hi - step - 1) / -step
    } else {
        0
    };
    (lo.max(0) as usize, len as usize)
}

/// `a[key]` built from `slice` and `view`, with its model; `None` if NumPy raises.
fn compose(a: &Array, m: &Model, key: &[Key]) -> Option<(Array, Model, bool)> {
    let n = m.shape.len();
    let used = key
        .iter()
        .filter(|k| matches!(k, Key::Int(_) | Key::Slice(..)))
        .count();
    let dots = key.iter().filter(|k| matches!(k, Key::Ellipsis)).count();
    if used > n || dots > 1 {
        return None;
    }
    let mut items = key.to_vec();
    let fill = vec![Key::Slice(None, None, None); n - used];
    match items.iter().position(|k| matches!(k, Key::Ellipsis)) {
        Some(p) => {
            items.splice(p..=p, fill);
        }
        None => items.extend(fill),
    }
    let (mut v, mut r, mut ax) = (a.clone(), m.clone(), 0);
    let mut used_int = false;
    for item in &items {
        match *item {
            Key::Int(i) => {
                let len = r.shape[ax] as isize;
                let i = if i < 0 { i + len } else { i };
                if !(0..len).contains(&i) {
                    return None;
                }
                let one = v.slice(ax, i as usize, 1, 1).unwrap();
                r.off += i * r.strides[ax];
                r.shape.remove(ax);
                r.strides.remove(ax);
                let es = v.itemsize() as isize;
                let strides: Vec<isize> = r.strides.iter().map(|s| s * es).collect();
                v = one.view(0, &r.shape, &strides).unwrap();
                used_int = true;
            }
            Key::Slice(start, stop, step) => {
                let step = step.unwrap_or(1);
                if step == 0 {
                    return None;
                }
                let (start, len) = adjust(r.shape[ax], start, stop, step);
                v = v.slice(ax, start, step, len).unwrap();
                if len > 0 {
                    r.off += start as isize * r.strides[ax];
                }
                r.shape[ax] = len;
                r.strides[ax] *= step;
                ax += 1;
            }
            Key::NewAxis => {
                r.shape.insert(ax, 1);
                r.strides.insert(ax, 0);
                let mut strides = v.strides().to_vec();
                strides.insert(ax, 0);
                v = v.view(0, &r.shape, &strides).unwrap();
                ax += 1;
            }
            Key::Ellipsis => unreachable!(),
        }
    }
    // With an ellipsis, one element is an array without axes, as in NumPy.
    let scalar = r.shape.is_empty() && (used_int || key.is_empty()) && dots == 0;
    Some((v, r, scalar))
}

/// Property 7: `get` agrees with `slice`/`view`, and `get` after `set` reads the value back.
fn check_index(spec: &ViewSpec, key: &[Key], fill: i64, with_array: bool) {
    let m = spec.model(1);
    let data: Vec<i64> = (0..spec.block() + 2).map(value).collect();
    let base = buffer(data.len(), |i| data[i]);
    let a = m.view(&base);
    let items: Vec<IndexItem> = key.iter().map(to_item).collect();
    let got = a.get(&items);
    let Some((v, r, scalar)) = compose(&a, &m, key) else {
        assert!(got.is_err(), "{key:?} on {:?} should fail", m.shape);
        assert!(
            // SAFETY: a single thread, and no element is borrowed during the write.
            unsafe { a.writer_shared() }
                .set(&items, IndexValue::Scalar(Scalar::I64(fill)))
                .is_err()
        );
        return;
    };
    let vals: Vec<i64> = coords(&r.shape).iter().map(|c| data[r.pos(c)]).collect();
    match got.unwrap() {
        IndexOutput::Scalar(s) => {
            assert!(scalar, "{key:?} gave a scalar");
            assert_eq!(s, Scalar::I64(vals[0]));
        }
        IndexOutput::Array(g) => {
            assert!(!scalar, "{key:?} gave an array");
            assert_eq!(g.shape(), v.shape());
            assert!(g.shares_storage(&base));
            assert_eq!(g.to_vec::<i64>().unwrap(), vals);
            assert_eq!(v.to_vec::<i64>().unwrap(), vals);
        }
        IndexOutput::Element(_) => panic!("a number is a scalar"),
    }

    let new: Vec<i64> = if with_array {
        let src: Vec<i64> = (0..r.count())
            .map(|k| fill.wrapping_add(k as i64))
            .collect();
        let src = Array::from_vec(src.clone(), &r.shape).unwrap();
        // SAFETY: a single thread, and no element is borrowed during the write.
        unsafe { a.writer_shared() }
            .set(&items, IndexValue::Array(&src))
            .unwrap();
        src.to_vec().unwrap()
    } else {
        // SAFETY: a single thread, and no element is borrowed during the write.
        unsafe { a.writer_shared() }
            .set(&items, IndexValue::Scalar(Scalar::I64(fill)))
            .unwrap();
        vec![fill; r.count()]
    };
    let back = match a.get(&items).unwrap() {
        IndexOutput::Scalar(s) => vec![s],
        IndexOutput::Element(_) => panic!("a number is a scalar"),
        IndexOutput::Array(g) => coords(g.shape())
            .iter()
            .map(|c| g.get_scalar(c).unwrap())
            .collect(),
    };
    let want: Vec<Scalar> = new.iter().map(|&x| Scalar::I64(x)).collect();
    assert_eq!(back, want);
    let mut all = data.clone();
    for (c, &x) in coords(&r.shape).iter().zip(&new) {
        all[r.pos(c)] = x;
    }
    assert_eq!(base.to_vec::<i64>().unwrap(), all);
}

proptest! {
    #![proptest_config(config(256))]

    #[test]
    fn zip_lanes_into_visits_each_lane_once(case in lane_case()) {
        check_zip_lanes(&case);
    }

    #[test]
    fn rows_visit_each_lane_once(
        (spec, axis) in view_spec(4, 4)
            .prop_filter("needs an axis", |s| !s.dims.is_empty())
            .prop_flat_map(|s| {
                let n = s.dims.len();
                (Just(s), 0..n)
            }),
        negative in any::<bool>(),
    ) {
        check_rows(&spec, axis, negative);
    }

    #[test]
    fn get_and_set_agree_with_slice_and_view(
        spec in view_spec(4, 4),
        key in prop::collection::vec(key_item(), 0..=6),
        fill in any::<i64>(),
        with_array in any::<bool>(),
    ) {
        check_index(&spec, &key, fill, with_array);
    }
}
