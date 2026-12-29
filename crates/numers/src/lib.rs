//! NumPy for Rust: n-dimensional arrays, ufuncs, linear algebra, FFT and random numbers.
//!
//! ```
//! use numers::{Array, Scalar};
//!
//! let a = Array::from_vec(vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
//! assert_eq!(a.shape(), &[2, 3]);
//! assert_eq!(a.get_scalar(&[1, 2])?, Scalar::F64(6.0));
//! # Ok::<(), numers::Error>(())
//! ```
//!
//! Three cargo features, all on by default, can be turned off to build faster: `io` (`.npy`, `.npz`
//! and memory maps), `ma` (masked arrays) and `random`.

pub mod array;
pub mod byteorder;
pub mod create;
pub mod datetime;
pub mod dtype;
pub mod element;
pub mod err_state;
pub mod error;
#[doc(hidden)]
pub mod exchange;
pub mod index;
#[cfg(feature = "io")]
pub mod io;
pub mod io_binary;
mod io_genfromtxt;
#[cfg(feature = "io")]
pub mod io_npz;
pub mod io_text;
pub mod layout;
pub mod limits;
#[cfg(feature = "ma")]
pub mod ma;
pub mod manip;
pub mod math_fn;
#[cfg(feature = "io")]
pub mod memmap;
pub mod memory;
pub mod misc;
pub mod nditer;
pub mod poly;
pub mod print;
pub mod reduce;
pub mod scalar;
pub mod scimath;
pub mod shape;
pub mod signals;
pub mod sort;
pub mod storage;
pub mod stride_tricks;
pub mod strings;
pub mod structured;
pub mod testing;
pub mod vstring;

#[cfg(feature = "faer")]
mod faer_views;
mod kernels;
mod ops;
mod overlap;
mod scalar_ops;

pub mod busday;
pub mod complex;
pub mod fft;
pub mod float128;
mod float128_fn;
pub mod half;
pub mod linalg;
pub mod quad;
mod quad_math;
#[cfg(feature = "random")]
pub mod random;
#[cfg(feature = "random")]
mod random_bitgen;
#[cfg(feature = "random")]
mod random_legacy;
#[cfg(feature = "random")]
mod random_mt19937;
pub mod string_ops;
pub mod ufunc;

/// The pool of threads that numers runs long loops on.
pub mod threads {
    pub use crate::kernels::par::install;
}

pub use array::{Array, ArrayMut};
pub use dtype::{
    Casting, DType, Field, INTP, Item, Operand, StructLayout, TimeBase, TimeUnit, UINTP, can_cast,
    common_type, min_scalar_type, promote_types, result_type,
};
pub use element::Element;
pub use err_state::{
    ErrAction, ErrState, FpEvent, FpFlags, capture_events, get_err, report as report_fp, set_err,
    with_errstate,
};
pub use error::{Error, Result};
#[cfg(feature = "faer")]
pub use faer_views::FaerItem;
pub use half::f16;
#[cfg(feature = "io")]
pub use io::{NpyError, read_npy, write_npy};
pub use kernels::complex::Complex;
pub use kernels::element::RawBool;
pub use kernels::manip::{BitOrder, IndexMode, PadMode};
pub use layout::{
    CopyOrder, Dims, INLINE_NDIM, Layout, MAX_NDIM, Order, Strides, axis_order, broadcast_many,
    broadcast_shapes, broadcast_strides, checked_count, contiguous_strides, is_contiguous,
    normalize_axes, resolve_axis,
};
pub use limits::{FloatInfo, IntInfo};
#[cfg(feature = "io")]
pub use memmap::MapMode;
pub use nditer::NdIter;
pub use print::{
    FloatMode, Formatter, PrintOptions, Sign, array_repr, array_repr_named, array_str,
    array2string, get_printoptions, set_printoptions, with_printoptions,
};
pub use quad::f128;
#[cfg(feature = "random")]
pub use random::{Generator, MvNormMethod, Pcg64, RandomState, SeedSequence};
pub use scalar::Scalar;
pub use signals::{
    GENERIC_INTEGERS, GENERIC_TIMEDELTA, cast_flags, cast_scalar_flags, check_same_value,
    discards_imaginary, reporting_casts, scalar_overflows, takes_integer_as_time,
};
pub use storage::{ALIGN, Export, MapAccess, Storage};
pub use vstring::{Na, NaKind, VString};
