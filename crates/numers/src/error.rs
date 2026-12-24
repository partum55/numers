//! Unified error and result types for `numers`.

use std::fmt;

use crate::dtype::DType;
use crate::err_state::FpFlags;
use crate::layout::shape_text;

/// What fallible functions of this crate return.
pub type Result<T> = std::result::Result<T, Error>;

/// Why a call failed. The Python package turns each into the exception NumPy raises.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// More than [`crate::MAX_NDIM`] dimensions.
    TooManyDims(usize),
    /// The shapes cannot be broadcast together or do not match.
    ShapeMismatch,
    /// The array has no such axis.
    AxisOutOfRange { axis: usize, ndim: usize },
    /// The axis has no such position.
    IndexOutOfRange {
        index: isize,
        axis: usize,
        len: usize,
    },
    /// Not every axis is named exactly once.
    NotAPermutation,
    /// The step of a range is 0.
    ZeroStep,
    /// Extremes of an empty array, or a list without arrays.
    Empty,
    /// The data does not have as many elements as the shape needs.
    LengthMismatch { data: usize, shape: usize },
    /// The matrix has no inverse.
    Singular,
    /// The matrix is not symmetric and positive definite.
    NotPositiveDefinite,
    /// The iterations of an eigenvalue or singular value decomposition did not converge.
    NoConvergence,
    /// Attempted to write to a read-only array.
    ReadOnly,
    /// The memory is used by another array or exported, so it cannot be replaced.
    Shared,
    /// Expected another dtype.
    IncompatibleDType { expected: DType, got: DType },
    /// Disallowed dtype cast under the requested casting rule or bounds check.
    CastError { from: DType, to: DType },
    /// Integer or size overflow.
    Overflow,
    /// Floating-point error raised because the active `ErrState` is set to `Raise`.
    FloatingPointError(FpFlags),
    /// Operation not supported for the given inputs or dtype yet.
    NotImplemented(&'static str),
    /// NumPy has no such operation for this dtype either (its `TypeError`).
    UnsupportedDType { op: &'static str, dtype: DType },
    /// NumPy has this operation for the dtype, numers does not yet.
    NotYet { op: &'static str, dtype: DType },
    /// Two dtypes have no common dtype (NumPy's `DTypePromotionError`), with a message saying which.
    Promotion(String),
    /// Input/output or file format error.
    Io(String),
    /// An argument value is outside the valid domain.
    InvalidValue,
    /// The same, with NumPy's message saying which and why.
    Value(String),
    /// An index that does not fit the array, with NumPy's message (its `IndexError`).
    Index(String),
    /// An argument of a wrong type or dtype, with NumPy's message (its `TypeError`).
    Type(String),
    /// A matrix that the linear algebra cannot work with, with NumPy's message (its `LinAlgError`).
    LinAlg(String),
    /// A failure that NumPy reports as its `RuntimeError`, with NumPy's message.
    Runtime(String),
    /// An integer that does not fit a dtype, with NumPy's message (its `OverflowError`).
    Bounds(String),
    /// There is no memory for an array (Python's `MemoryError`).
    Memory(String),
    /// Data nested too deeply (Python's `RecursionError`).
    Recursion(String),
    /// Text that a codec cannot encode or decode (Python's `UnicodeEncodeError` or
    /// `UnicodeDecodeError`): `input` holds the code points or bytes, `start..end` the bad ones.
    Codec {
        encode: bool,
        encoding: &'static str,
        input: Vec<u32>,
        start: usize,
        end: usize,
        reason: String,
    },
}

impl Error {
    pub(crate) fn value(msg: impl Into<String>) -> Self {
        Error::Value(msg.into())
    }

    pub(crate) fn index(msg: impl Into<String>) -> Self {
        Error::Index(msg.into())
    }

    pub(crate) fn dtype(msg: impl Into<String>) -> Self {
        Error::Type(msg.into())
    }

    pub(crate) fn linalg(msg: impl Into<String>) -> Self {
        Error::LinAlg(msg.into())
    }

    /// `could not broadcast input array from shape (2,) into shape (3,)`.
    pub(crate) fn no_broadcast(from: &[usize], to: &[usize]) -> Self {
        Error::Value(format!(
            "could not broadcast input array from shape {} into shape {}",
            shape_text(from),
            shape_text(to)
        ))
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::TooManyDims(n) => {
                write!(
                    f,
                    "{n} dimensions, at most {} are supported",
                    crate::MAX_NDIM
                )
            }
            Error::ShapeMismatch => write!(f, "shapes cannot be broadcast together"),
            Error::AxisOutOfRange { axis, ndim } => {
                write!(f, "axis {axis} of an array with {ndim} dimensions")
            }
            Error::IndexOutOfRange { index, axis, len } => write!(
                f,
                "index {index} is out of bounds for axis {axis} with size {len}"
            ),
            Error::NotAPermutation => write!(f, "every axis must be named exactly once"),
            Error::ZeroStep => write!(f, "the step must not be 0"),
            Error::Empty => write!(f, "nothing is given"),
            Error::LengthMismatch { data, shape } => {
                write!(f, "{data} elements given, the shape needs {shape}")
            }
            Error::Singular => write!(f, "singular matrix"),
            Error::NotPositiveDefinite => write!(f, "the matrix is not positive definite"),
            Error::NoConvergence => write!(f, "the decomposition did not converge"),
            Error::ReadOnly => write!(f, "assignment destination is read-only"),
            Error::Shared => write!(f, "the memory is shared with another array or exported"),
            Error::IncompatibleDType { expected, got } => {
                write!(f, "expected dtype {expected}, got {got}")
            }
            Error::CastError { from, to } => {
                write!(f, "cannot cast {from} to {to}")
            }
            Error::Overflow => write!(f, "Overflow: an integer or size is too large"),
            Error::FloatingPointError(flags) => {
                write!(f, "floating-point error encountered: {flags}")
            }
            Error::NotImplemented(op) => write!(f, "not implemented: {op}"),
            Error::UnsupportedDType { op, dtype } => {
                write!(f, "{op} does not support dtype {dtype}")
            }
            Error::NotYet { op, dtype } => {
                write!(f, "numers does not support {op} for dtype {dtype} yet")
            }
            Error::Io(msg) => write!(f, "I/O error: {msg}"),
            Error::InvalidValue => write!(f, "invalid value"),
            Error::Value(msg)
            | Error::Index(msg)
            | Error::Type(msg)
            | Error::Promotion(msg)
            | Error::LinAlg(msg)
            | Error::Runtime(msg)
            | Error::Bounds(msg)
            | Error::Memory(msg)
            | Error::Recursion(msg) => f.write_str(msg),
            Error::Codec {
                encode,
                encoding,
                input,
                start,
                end,
                reason,
            } => {
                let (verb, what) = if *encode {
                    ("encode", "character")
                } else {
                    ("decode", "byte")
                };
                write!(f, "'{encoding}' codec can't {verb} ")?;
                match input.get(*start) {
                    Some(&c) if end - start == 1 && *encode => match c {
                        0..0x100 => write!(f, "{what} '\\x{c:02x}'")?,
                        0x100..0x10000 => write!(f, "{what} '\\u{c:04x}'")?,
                        _ => write!(f, "{what} '\\U{c:08x}'")?,
                    },
                    Some(&c) if end - start == 1 => write!(f, "{what} 0x{c:02x}")?,
                    _ => write!(f, "{what}s")?,
                }
                match end - start {
                    1 => write!(f, " in position {start}: {reason}"),
                    _ => write!(f, " in position {start}-{}: {reason}", end - 1),
                }
            }
        }
    }
}

impl std::error::Error for Error {}
