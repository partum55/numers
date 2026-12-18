//! Shared helpers for the `props_*` property tests: a flat-`Vec` reference model of a strided
//! view, and a strategy for injective strided views (sliced, reversed, permuted) of one buffer.
//! Included with `#[path]` by the other files; on its own it is an empty test target.
#![allow(dead_code)]

use numers::{Array, Item};
use proptest::prelude::*;
use proptest::test_runner::Config;

/// `cases` cases per property, unless `PROPTEST_CASES` says otherwise; nothing written to disk.
pub fn config(cases: u32) -> Config {
    let cases = std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(if cfg!(miri) { 8 } else { cases });
    Config {
        cases,
        failure_persistence: None,
        ..Config::default()
    }
}

/// A view described in element units: element `c` lives at `data[off + sum(c[k] * strides[k])]`.
#[derive(Clone, Debug)]
pub struct Model {
    pub off: isize,
    pub shape: Vec<usize>,
    pub strides: Vec<isize>,
}

impl Model {
    pub fn count(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn pos(&self, c: &[usize]) -> usize {
        let p = self.off
            + c.iter()
                .zip(&self.strides)
                .map(|(&i, &s)| i as isize * s)
                .sum::<isize>();
        usize::try_from(p).expect("model position is non-negative")
    }

    /// The array this model describes, as a view of `base` (1-D, C-contiguous, offset 0).
    pub fn view(&self, base: &Array) -> Array {
        let es = base.itemsize() as isize;
        let strides: Vec<isize> = self.strides.iter().map(|s| s * es).collect();
        base.view(self.off * es, &self.shape, &strides)
            .expect("model view is in bounds")
    }

    /// `[[0, 1], [2, 3]]`-style transpose: the same elements with axes in reverse order.
    pub fn reversed(&self) -> Model {
        Model {
            off: self.off,
            shape: self.shape.iter().rev().copied().collect(),
            strides: self.strides.iter().rev().copied().collect(),
        }
    }
}

/// Every index of `shape` in C order (none if the shape is empty).
pub fn coords(shape: &[usize]) -> Vec<Vec<usize>> {
    let n: usize = shape.iter().product();
    let mut out = Vec::with_capacity(n);
    let mut c = vec![0; shape.len()];
    for _ in 0..n {
        out.push(c.clone());
        for k in (0..shape.len()).rev() {
            c[k] += 1;
            if c[k] < shape[k] {
                break;
            }
            c[k] = 0;
        }
    }
    out
}

/// Index into an input of `shape` that NumPy broadcasting reads for output index `c`.
pub fn bcast_coord(c: &[usize], shape: &[usize]) -> Vec<usize> {
    let lead = c.len() - shape.len();
    shape
        .iter()
        .enumerate()
        .map(|(k, &n)| if n == 1 { 0 } else { c[lead + k] })
        .collect()
}

/// Recipe for an injective view: axis `k` takes `dims[k]` elements every `steps[k]` (negative:
/// from the end) of a C-contiguous parent block, then axes are reordered by `perm`.
#[derive(Clone, Debug)]
pub struct ViewSpec {
    pub dims: Vec<usize>,
    pub steps: Vec<isize>,
    pub perm: Vec<usize>,
}

impl ViewSpec {
    /// Parent block extent of each axis. An empty axis still spans one step, so that the other
    /// axes of an empty view stay inside the buffer, as they do for a slice of a real array.
    fn parent(&self) -> Vec<usize> {
        self.dims
            .iter()
            .zip(&self.steps)
            .map(|(&d, &s)| d.max(1) * s.unsigned_abs())
            .collect()
    }

    /// Elements of the parent block this view lives in.
    pub fn block(&self) -> usize {
        self.parent().iter().product()
    }

    /// The model of this view when its parent block starts at element `at`.
    pub fn model(&self, at: usize) -> Model {
        let n = self.dims.len();
        let parent = self.parent();
        let mut c = vec![1isize; n];
        for k in (0..n.saturating_sub(1)).rev() {
            c[k] = c[k + 1] * parent[k + 1] as isize;
        }
        let mut off = at as isize;
        for ((&d, &s), &ck) in self.dims.iter().zip(&self.steps).zip(&c) {
            if s < 0 && d > 0 {
                off += (d as isize - 1) * -s * ck;
            }
        }
        Model {
            off,
            shape: self.perm.iter().map(|&p| self.dims[p]).collect(),
            strides: self.perm.iter().map(|&p| self.steps[p] * c[p]).collect(),
        }
    }
}

pub fn view_spec(max_ndim: usize, max_dim: usize) -> impl Strategy<Value = ViewSpec> {
    (0..=max_ndim).prop_flat_map(move |n| {
        (
            prop::collection::vec(0..=max_dim, n),
            prop::collection::vec(prop_oneof![-3isize..=-1, 1isize..=3], n),
            Just((0..n).collect::<Vec<_>>()).prop_shuffle(),
        )
            .prop_map(|(dims, steps, perm)| ViewSpec { dims, steps, perm })
    })
}

/// An injective view recipe whose final shape is `shape`.
pub fn spec_for(shape: Vec<usize>) -> impl Strategy<Value = ViewSpec> {
    let n = shape.len();
    (
        prop::collection::vec(prop_oneof![-3isize..=-1, 1isize..=3], n),
        Just((0..n).collect::<Vec<_>>()).prop_shuffle(),
    )
        .prop_map(move |(steps, perm)| {
            let mut dims = vec![0; n];
            for (i, &p) in perm.iter().enumerate() {
                dims[p] = shape[i];
            }
            ViewSpec { dims, steps, perm }
        })
}

/// A shape of up to `max_ndim` axes of up to `max_dim`, now and then with an empty axis.
pub fn shape(max_ndim: usize, max_dim: usize) -> impl Strategy<Value = Vec<usize>> {
    prop::collection::vec(prop_oneof![1 => Just(0), 8 => 1..=max_dim], 0..=max_ndim)
}

/// A 1-D buffer of `n` elements with distinct values `f(0), f(1), ...`.
pub fn buffer<T: Item>(n: usize, f: impl Fn(usize) -> T) -> Array {
    Array::from_vec((0..n).map(f).collect::<Vec<T>>(), &[n]).expect("1-D buffer")
}

/// The values of `model` over `data`, in C order.
pub fn model_values<T: Copy>(model: &Model, data: &[T]) -> Vec<T> {
    coords(&model.shape)
        .iter()
        .map(|c| data[model.pos(c)])
        .collect()
}
