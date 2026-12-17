//! Private low-level numeric kernels.

pub(crate) mod complex;
pub(crate) mod create;
pub(crate) mod element;
pub(crate) mod extra;
pub(crate) mod fft;
pub(crate) mod linalg_extra;
pub(crate) mod manip;
pub(crate) mod math;
pub(crate) mod par;
pub(crate) mod reduce;
pub(crate) mod shape;
// walk.rs is owned by the a45-ufunc track: broadcast_shape/broadcast_strides (typed-era
// duplicates of crate::layout) and walk_broadcast/walk_many are unused; drop this allow
// once that track deletes or uses them.
#[allow(dead_code)]
pub(crate) mod walk;
