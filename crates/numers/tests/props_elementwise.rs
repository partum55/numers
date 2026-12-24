//! Property tests for the elementwise kernels of the trusted core: `map_*` and `map_*_into` on
//! random broadcastable views (results as if inputs were copied before `out` is written), and
//! `ufunc::call` against a scalar loop with `result_type` promotion.

#[path = "props_common.rs"]
mod common;

use std::collections::HashSet;

use common::{Model, ViewSpec, bcast_coord, buffer, config, coords, shape, spec_for};
use numers::ufunc::{Arg, Ufunc, call};
use numers::{Array, DType, Operand, Order, Scalar, f16, result_type};
use proptest::prelude::*;

/// An input view: its recipe, where its block starts in the shared buffer, and whether to pass
/// it already broadcast to the output shape (zero strides).
#[derive(Clone, Debug)]
struct Input {
    spec: ViewSpec,
    at: usize,
    pre: bool,
}

/// An input whose shape broadcasts to `out`: leading axes dropped, some axes set to 1.
fn input(out: Vec<usize>) -> impl Strategy<Value = Input> {
    let n = out.len();
    (
        0..=n,
        prop::collection::vec(prop::bool::weighted(0.3), n),
        any::<bool>(),
        any::<usize>(),
    )
        .prop_flat_map(move |(drop, ones, pre, at)| {
            let shape = out[drop..]
                .iter()
                .zip(&ones[drop..])
                .map(|(&d, &one)| if one { 1 } else { d })
                .collect();
            (spec_for(shape), Just(pre), Just(at))
        })
        .prop_map(|(spec, pre, at)| Input { spec, at, pre })
}

#[derive(Clone, Debug)]
struct Case {
    shape: Vec<usize>,
    arity: usize,
    inputs: Vec<Input>,
    out: (ViewSpec, usize),
    /// 0: `out` is a view of the inputs' buffer; 1: a fresh array; 2: the first input itself.
    out_mode: u8,
}

fn case(out_shape: impl Strategy<Value = Vec<usize>>) -> impl Strategy<Value = Case> {
    out_shape.prop_flat_map(|s| {
        (
            1..=3usize,
            prop::collection::vec(input(s.clone()), 3),
            (spec_for(s.clone()), any::<usize>()),
            0..3u8,
            Just(s),
        )
            .prop_map(|(arity, inputs, out, out_mode, shape)| Case {
                shape,
                arity,
                inputs,
                out,
                out_mode,
            })
    })
}

fn eval(x: &[f64]) -> f64 {
    match *x {
        [a] => a * 2.0 + 1.0,
        [a, b] => a * 3.0 - b,
        [a, b, c] => a * 4.0 - b * 2.0 + c,
        _ => unreachable!(),
    }
}

/// NumPy's broadcast shape of shapes that are known to broadcast.
fn broadcast(shapes: &[&[usize]]) -> Vec<usize> {
    let n = shapes.iter().map(|s| s.len()).max().unwrap_or(0);
    (0..n)
        .map(|k| {
            shapes
                .iter()
                .filter_map(|s| (k + s.len()).checked_sub(n).map(|i| s[i]))
                .find(|&d| d != 1)
                .unwrap_or(1)
        })
        .collect()
}

fn place(spec: &ViewSpec, at: usize, len: usize) -> Model {
    spec.model(at % (len - spec.block() + 1))
}

/// Property 4: `map_*` and `map_*_into` equal a scalar loop over the original values.
fn check_elementwise(case: &Case) {
    let s = &case.shape[..];
    let ins = &case.inputs[..case.arity];
    let len = ins
        .iter()
        .map(|i| i.spec.block())
        .chain([case.out.0.block()])
        .max()
        .unwrap()
        + 4;
    let data: Vec<f64> = (0..len).map(|i| i as f64).collect();
    let base = buffer(len, |i| data[i]);
    let models: Vec<Model> = ins.iter().map(|i| place(&i.spec, i.at, len)).collect();
    let arrays: Vec<Array> = ins
        .iter()
        .zip(&models)
        .map(|(i, m)| {
            let a = m.view(&base);
            if i.pre { a.broadcast_to(s).unwrap() } else { a }
        })
        .collect();
    let want = |shape: &[usize]| -> Vec<f64> {
        coords(shape)
            .iter()
            .map(|c| {
                let x: Vec<f64> = models
                    .iter()
                    .map(|m| data[m.pos(&bcast_coord(c, &m.shape))])
                    .collect();
                eval(&x)
            })
            .collect()
    };

    // Without `out`, the result has the inputs' broadcast shape, which may be smaller than `s`.
    let shapes: Vec<&[usize]> = arrays.iter().map(|a| a.shape()).collect();
    let joint = if case.arity == 1 {
        s.to_vec()
    } else {
        broadcast(&shapes)
    };
    let fresh = match &arrays[..] {
        [a] => a.broadcast_to(s).unwrap().map_unary(|x: f64| eval(&[x])),
        [a, b] => a.map_binary(b, |x: f64, y: f64| eval(&[x, y])),
        [a, b, c] => a.map_ternary(b, c, |x: f64, y: f64, z: f64| eval(&[x, y, z])),
        _ => unreachable!(),
    }
    .unwrap();
    assert_eq!(fresh.shape(), &joint[..]);
    assert!(!fresh.shares_storage(&base));
    assert_eq!(fresh.to_vec::<f64>().unwrap(), want(&joint));

    let alias = case.out_mode == 2 && !ins[0].pre && models[0].shape == s;
    let (out, written) = if case.out_mode == 1 {
        (Array::zeros(DType::F64, s, Order::C).unwrap(), None)
    } else {
        let m = if alias {
            models[0].clone()
        } else {
            place(&case.out.0, case.out.1, len)
        };
        (m.view(&base), Some(m))
    };
    // SAFETY: nothing borrows the elements while `out`, a view, is written.
    match &arrays[..] {
        [a] => a.map_unary_into(unsafe { out.writer_shared() }, |x: f64| eval(&[x])),
        [a, b] => a.map_binary_into(b, unsafe { out.writer_shared() }, |x: f64, y: f64| {
            eval(&[x, y])
        }),
        [a, b, c] => a.map_ternary_into(
            b,
            c,
            unsafe { out.writer_shared() },
            |x: f64, y: f64, z: f64| eval(&[x, y, z]),
        ),
        _ => unreachable!(),
    }
    .unwrap();
    assert_eq!(out.to_vec::<f64>().unwrap(), want(s));
    let hit: HashSet<usize> = written
        .map(|m| coords(s).iter().map(|c| m.pos(c)).collect())
        .unwrap_or_default();
    let after = base.to_vec::<f64>().unwrap();
    for (i, (&now, &was)) in after.iter().zip(&data).enumerate() {
        assert!(
            hit.contains(&i) || now == was,
            "element {i} outside `out` changed"
        );
    }
}

const DTYPES: [DType; 12] = [
    DType::Bool,
    DType::I8,
    DType::U8,
    DType::I16,
    DType::U16,
    DType::I32,
    DType::U32,
    DType::I64,
    DType::U64,
    DType::F16,
    DType::F32,
    DType::F64,
];

/// A deterministic value of `dt` for buffer slot `i`: small integers, halves, now and then NaN.
fn value(dt: DType, seed: u64, i: usize) -> Scalar {
    let h = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seed;
    let v = (h % 601) as i64 - 300;
    let x = if h.is_multiple_of(37) {
        f64::NAN
    } else {
        v as f64 / 2.0
    };
    match dt {
        DType::Bool => Scalar::Bool(v % 3 == 0),
        DType::I8 => Scalar::I8(v as i8),
        DType::U8 => Scalar::U8(v as u8),
        DType::I16 => Scalar::I16(v as i16 * 97),
        DType::U16 => Scalar::U16(v as u16),
        DType::I32 => Scalar::I32(v as i32 * 7919),
        DType::U32 => Scalar::U32(v as u32),
        DType::I64 => Scalar::I64(v << 40),
        DType::U64 => Scalar::U64((v as u64) << 3),
        DType::F16 => Scalar::F16(f16::from_f64(x)),
        DType::F32 => Scalar::F32(x as f32),
        DType::F64 => Scalar::F64(x),
        _ => unreachable!(),
    }
}

fn int(s: Scalar) -> i128 {
    match s {
        Scalar::Bool(v) => v as i128,
        Scalar::I8(v) => v as i128,
        Scalar::U8(v) => v as i128,
        Scalar::I16(v) => v as i128,
        Scalar::U16(v) => v as i128,
        Scalar::I32(v) => v as i128,
        Scalar::U32(v) => v as i128,
        Scalar::I64(v) => v as i128,
        Scalar::U64(v) => v as i128,
        _ => unreachable!(),
    }
}

/// `v` wrapped to the width of integer type `dt`, as NumPy's integer loops do.
fn wrap(dt: DType, v: i128) -> Scalar {
    match dt {
        DType::I8 => Scalar::I8(v as i8),
        DType::U8 => Scalar::U8(v as u8),
        DType::I16 => Scalar::I16(v as i16),
        DType::U16 => Scalar::U16(v as u16),
        DType::I32 => Scalar::I32(v as i32),
        DType::U32 => Scalar::U32(v as u32),
        DType::I64 => Scalar::I64(v as i64),
        DType::U64 => Scalar::U64(v as u64),
        _ => unreachable!(),
    }
}

/// `x` rounded once to float type `dt`. Sums and products of two such values are exact in
/// `f64`, so this matches computing in `dt` itself.
fn round(dt: DType, x: f64) -> Scalar {
    match dt {
        DType::F16 => Scalar::F16(f16::from_f64(x)),
        DType::F32 => Scalar::F32(x as f32),
        DType::F64 => Scalar::F64(x),
        _ => unreachable!(),
    }
}

/// `op(a, b)` with both operands already cast to the common type `dt`.
fn reference(op: Ufunc, dt: DType, a: Scalar, b: Scalar) -> Scalar {
    if dt == DType::Bool {
        let (a, b) = (a.to_bool(), b.to_bool());
        return Scalar::Bool(match op {
            Ufunc::Add | Ufunc::Maximum => a || b,
            Ufunc::Multiply => a && b,
            _ => !a && b,
        });
    }
    if dt.is_float() {
        let (a, b) = (a.to_f64().unwrap(), b.to_f64().unwrap());
        return match op {
            Ufunc::Add => round(dt, a + b),
            Ufunc::Multiply => round(dt, a * b),
            Ufunc::Maximum if a.is_nan() || b.is_nan() => round(dt, f64::NAN),
            Ufunc::Maximum => round(dt, a.max(b)),
            _ => Scalar::Bool(a < b),
        };
    }
    let (a, b) = (int(a), int(b));
    match op {
        Ufunc::Add => wrap(dt, a.wrapping_add(b)),
        Ufunc::Multiply => wrap(dt, a.wrapping_mul(b)),
        Ufunc::Maximum => wrap(dt, a.max(b)),
        _ => Scalar::Bool(a < b),
    }
}

/// Property 5: `ufunc::call` equals a scalar loop with `result_type` promotion.
fn check_ufunc(op: Ufunc, dts: [DType; 2], seed: u64, case: &Case) {
    let full = &case.shape[..];
    let mut models = Vec::new();
    let mut tables = Vec::new();
    let mut arrays = Vec::new();
    for (k, (inp, &dt)) in case.inputs.iter().zip(&dts).enumerate() {
        let len = inp.spec.block() + 2;
        let table: Vec<Scalar> = (0..len)
            .map(|i| value(dt, seed.wrapping_add(k as u64), i))
            .collect();
        let mut base = Array::zeros(dt, &[len], Order::C).unwrap();
        for (i, &v) in table.iter().enumerate() {
            base.set_scalar(&[i], v).unwrap();
        }
        let m = place(&inp.spec, inp.at, len);
        let a = m.view(&base);
        arrays.push(if inp.pre {
            a.broadcast_to(full).unwrap()
        } else {
            a
        });
        models.push(m);
        tables.push(table);
    }
    let s = &broadcast(&[arrays[0].shape(), arrays[1].shape()])[..];
    let dt = result_type(&[Operand::Array(dts[0]), Operand::Array(dts[1])]).unwrap();
    let got = call(op, &[Arg::Array(&arrays[0]), Arg::Array(&arrays[1])], None);
    // int64 and uint64 are compared exactly, not in their common float64.
    let exact = op == Ufunc::Less && dt.is_float() && !dts[0].is_float() && !dts[1].is_float();
    let got = got.unwrap().array;
    let out_dt = if op == Ufunc::Less { DType::Bool } else { dt };
    assert_eq!((got.dtype(), got.shape()), (out_dt, s));
    for c in coords(s) {
        let x: Vec<Scalar> = (0..2)
            .map(|k| {
                let v = tables[k][models[k].pos(&bcast_coord(&c, &models[k].shape))];
                if exact {
                    return v;
                }
                v.cast_checked(dt).unwrap()
            })
            .collect();
        let want = match exact {
            true => Scalar::Bool(int(x[0]) < int(x[1])),
            false => reference(op, dt, x[0], x[1]),
        };
        let have = got.get_scalar(&c).unwrap();
        assert!(
            have == want || (have.is_nan() && want.is_nan()),
            "{op:?}({:?}, {:?}) at {c:?}: got {have:?}, want {want:?}",
            x[0],
            x[1]
        );
    }
}

proptest! {
    #![proptest_config(config(256))]

    #[test]
    fn map_matches_scalar_loop(case in case(shape(4, 4))) {
        check_elementwise(&case);
    }

    #[test]
    fn ufunc_call_matches_promoted_loop(
        op in prop::sample::select(&OPS[..]),
        a in prop::sample::select(&DTYPES[..]),
        b in prop::sample::select(&DTYPES[..]),
        seed in any::<u64>(),
        case in case(shape(3, 4)),
    ) {
        check_ufunc(op, [a, b], seed, &case);
    }

    #[test]
    fn ufunc_call_promotes_f16(
        op in prop::sample::select(&OPS[..]),
        b in prop::sample::select(&DTYPES[..]),
        flip in any::<bool>(),
        seed in any::<u64>(),
        case in case(shape(3, 4)),
    ) {
        let dts = if flip { [b, DType::F16] } else { [DType::F16, b] };
        prop_assume!(f16_promoted(dts));
        check_ufunc(op, dts, seed, &case);
    }
}

const OPS: [Ufunc; 4] = [Ufunc::Add, Ufunc::Multiply, Ufunc::Maximum, Ufunc::Less];

/// One input is `float16` and the loop runs in a wider type.
fn f16_promoted(dts: [DType; 2]) -> bool {
    dts.contains(&DType::F16)
        && result_type(&[Operand::Array(dts[0]), Operand::Array(dts[1])]).unwrap() != DType::F16
}

proptest! {
    #![proptest_config(config(6))]

    /// Property 4 on arrays big enough for the kernels to split the work across threads.
    #[test]
    #[cfg_attr(miri, ignore = "too large for miri")]
    fn map_matches_scalar_loop_in_parallel(
        case in case((330..=400usize, 400..=420usize).prop_map(|(r, c)| vec![r, c])),
    ) {
        check_elementwise(&case);
    }
}
