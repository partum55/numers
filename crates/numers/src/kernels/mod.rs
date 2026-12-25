//! Private low-level numeric kernels.

pub(crate) mod avx512;
pub(crate) mod bits;
pub(crate) mod blocked;
pub(crate) mod columns;
pub(crate) mod complex;
mod cores;
pub(crate) mod create;
pub(crate) mod decomp;
pub(crate) mod element;
pub(crate) mod extra;
pub(crate) mod extreme;
pub(crate) mod fft;
pub(crate) mod gather;
pub(crate) mod linalg_extra;
pub(crate) mod manip;
pub(crate) mod mask;
pub(crate) mod math;
pub(crate) mod par;
pub(crate) mod quick;
pub(crate) mod radix;
pub(crate) mod reduce;
pub(crate) mod shape;
pub(crate) mod ufunc_loops;
pub(crate) mod walk;
