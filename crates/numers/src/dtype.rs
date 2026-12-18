//! Element types, buffer-protocol metadata, and NumPy-compatible casting/promotion rules.

use std::ffi::{CStr, c_long};
use std::mem::size_of;

use crate::error::{Error, Result};
use crate::kernels::complex::Complex;
use crate::kernels::element::RawBool;

/// Element dtype of an [`crate::Array`].
///
/// Non-exhaustive: Wave C6 adds `F16`, string, datetime and structured dtypes, all staying
/// `Copy` (structured layouts are interned and referred to by id).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DType {
    Bool,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    /// IEEE half precision, [`crate::f16`].
    F16,
    F32,
    F64,
    C64,
    C128,
    /// Opaque fixed-size elements (e.g. external structured/string/datetime buffers).
    Opaque {
        size: usize,
        align: usize,
    },
}

const LONG_64: bool = size_of::<c_long>() == 8;
/// Native pointer-sized signed integer (`intp`).
pub const INTP: DType = if size_of::<usize>() == 8 {
    DType::I64
} else {
    DType::I32
};
/// Native pointer-sized unsigned integer (`uintp`).
pub const UINTP: DType = if size_of::<usize>() == 8 {
    DType::U64
} else {
    DType::U32
};
const LONG: DType = if LONG_64 { DType::I64 } else { DType::I32 };
const ULONG: DType = if LONG_64 { DType::U64 } else { DType::U32 };

impl DType {
    /// Bytes per element.
    pub const fn size(self) -> usize {
        match self {
            DType::Bool | DType::I8 | DType::U8 => 1,
            DType::I16 | DType::U16 | DType::F16 => 2,
            DType::I32 | DType::U32 | DType::F32 => 4,
            DType::I64 | DType::U64 | DType::F64 | DType::C64 => 8,
            DType::C128 => 16,
            DType::Opaque { size, .. } => size,
        }
    }

    /// Required byte alignment.
    pub const fn align(self) -> usize {
        match self {
            DType::C64 => 4,
            DType::C128 => 8,
            DType::Opaque { align, .. } => align,
            other => other.size(),
        }
    }

    /// Canonical NumPy dtype name.
    pub const fn name(self) -> &'static str {
        match self {
            DType::Bool => "bool",
            DType::I8 => "int8",
            DType::U8 => "uint8",
            DType::I16 => "int16",
            DType::U16 => "uint16",
            DType::I32 => "int32",
            DType::U32 => "uint32",
            DType::I64 => "int64",
            DType::U64 => "uint64",
            DType::F16 => "float16",
            DType::F32 => "float32",
            DType::F64 => "float64",
            DType::C64 => "complex64",
            DType::C128 => "complex128",
            DType::Opaque { .. } => "void",
        }
    }

    /// One-character NumPy kind code (`b`, `i`, `u`, `f`, `c`, `V`).
    pub const fn kind_char(self) -> char {
        match self {
            DType::Bool => 'b',
            DType::I8 | DType::I16 | DType::I32 | DType::I64 => 'i',
            DType::U8 | DType::U16 | DType::U32 | DType::U64 => 'u',
            DType::F16 | DType::F32 | DType::F64 => 'f',
            DType::C64 | DType::C128 => 'c',
            DType::Opaque { .. } => 'V',
        }
    }

    /// One-character NumPy type code (`?`, `b`, `B`, `h`, `H`, `i`, `I`, `l`/`q`, `f`, `d`, `F`, `D`, `V`).
    pub const fn char_code(self) -> char {
        match self {
            DType::Bool => '?',
            DType::I8 => 'b',
            DType::U8 => 'B',
            DType::I16 => 'h',
            DType::U16 => 'H',
            DType::I32 => 'i',
            DType::U32 => 'I',
            DType::I64 => {
                if LONG_64 {
                    'l'
                } else {
                    'q'
                }
            }
            DType::U64 => {
                if LONG_64 {
                    'L'
                } else {
                    'Q'
                }
            }
            DType::F16 => 'e',
            DType::F32 => 'f',
            DType::F64 => 'd',
            DType::C64 => 'F',
            DType::C128 => 'D',
            DType::Opaque { .. } => 'V',
        }
    }

    /// NumPy array-interface `typestr` (`"<f8"`, `"|b1"`, `"|V12"`).
    pub fn typestr(self) -> String {
        let le = cfg!(target_endian = "little");
        match self {
            DType::Bool => "|b1".to_string(),
            DType::I8 => "|i1".to_string(),
            DType::U8 => "|u1".to_string(),
            DType::Opaque { size, .. } => format!("|V{size}"),
            _ => {
                let endian = if le { '<' } else { '>' };
                format!("{endian}{}{}", self.kind_char(), self.size())
            }
        }
    }

    /// NumPy's type number (`numpy.dtype.num`): 12 for `float64`.
    pub fn num(self) -> usize {
        "?bBhHiIlLqQfdgFDGOSUVMme"
            .find(self.char_code())
            .expect("every code is listed")
    }

    /// This dtype in another byte order (`numpy.dtype.newbyteorder`), read from the first letter of
    /// `order`: `S`wap, `<` or `L`ittle, `>` or `B`ig, `=` or `N`ative, `|` or `I`gnore. Arrays hold
    /// native elements only, so an order that differs from the host's is an error for elements of
    /// several bytes.
    ///
    /// ```
    /// use numers::DType;
    ///
    /// assert_eq!(DType::F64.newbyteorder("="), Ok(DType::F64));
    /// assert_eq!(DType::I8.newbyteorder("S"), Ok(DType::I8));
    /// assert!(DType::F64.newbyteorder("S").is_err());
    /// ```
    pub fn newbyteorder(self, order: &str) -> Result<Self> {
        let little = cfg!(target_endian = "little");
        let native = match order.bytes().next().map(|b| b.to_ascii_uppercase()) {
            Some(b'=' | b'N' | b'|' | b'I') => true,
            Some(b'<' | b'L') => little,
            Some(b'>' | b'B') => !little,
            Some(b'S') => false,
            _ => {
                return Err(Error::Value(format!(
                    "byteorder not recognized (got '{order}')"
                )));
            }
        };
        if native || self.size() == 1 {
            Ok(self)
        } else {
            Err(Error::NotImplemented("dtypes in non-native byte order"))
        }
    }

    /// PEP-3118 buffer-protocol format string (`None` for opaque elements).
    pub const fn buffer_format(self) -> Option<&'static CStr> {
        Some(match self {
            DType::Bool => c"?",
            DType::I8 => c"b",
            DType::U8 => c"B",
            DType::I16 => c"h",
            DType::U16 => c"H",
            DType::I32 => c"i",
            DType::U32 => c"I",
            DType::I64 => {
                if LONG_64 {
                    c"l"
                } else {
                    c"q"
                }
            }
            DType::U64 => {
                if LONG_64 {
                    c"L"
                } else {
                    c"Q"
                }
            }
            DType::F16 => c"e",
            DType::F32 => c"f",
            DType::F64 => c"d",
            DType::C64 => c"Zf",
            DType::C128 => c"Zd",
            DType::Opaque { .. } => return None,
        })
    }

    pub const fn is_bool(self) -> bool {
        matches!(self, DType::Bool)
    }

    pub const fn is_signed(self) -> bool {
        matches!(self, DType::I8 | DType::I16 | DType::I32 | DType::I64)
    }

    pub const fn is_unsigned(self) -> bool {
        matches!(self, DType::U8 | DType::U16 | DType::U32 | DType::U64)
    }

    pub const fn is_integer(self) -> bool {
        self.is_signed() || self.is_unsigned()
    }

    pub const fn is_float(self) -> bool {
        matches!(self, DType::F16 | DType::F32 | DType::F64)
    }

    pub const fn is_complex(self) -> bool {
        matches!(self, DType::C64 | DType::C128)
    }

    pub const fn is_numeric(self) -> bool {
        !self.is_opaque()
    }

    pub const fn is_opaque(self) -> bool {
        matches!(self, DType::Opaque { .. })
    }

    /// Opaque elements of `size` bytes, aligned to `align` (a power of two, at most [`crate::ALIGN`]).
    pub fn opaque(size: usize, align: usize) -> Result<Self> {
        if !align.is_power_of_two() || align > crate::ALIGN || !size.is_multiple_of(align) {
            return Err(Error::InvalidValue);
        }
        Ok(DType::Opaque { size, align })
    }

    /// Whether the integer `v` is a value of `self`: NumPy's bounds check for a Python integer
    /// given to an array of this dtype. Never for `Bool`, always for floats and complex.
    pub fn holds_int(self, v: i128) -> bool {
        fits(v, self)
    }

    /// Parses a dtype string name (`"float64"`, `"int"`) or type code (`"f8"`, `"<i4"`, `"?"`, `"l"`).
    pub fn parse(s: &str) -> Result<DType> {
        named(s).or_else(|| coded(s)).ok_or(Error::InvalidValue)
    }
}

/// Rust primitive type corresponding to a primitive [`DType`].
pub trait Item: Copy + Send + Sync + 'static {
    const DTYPE: DType;
}

macro_rules! items {
    ($($t:ty => $d:ident),*) => { $(impl Item for $t { const DTYPE: DType = DType::$d; })* };
}
items!(
    RawBool => Bool,
    i8 => I8,
    u8 => U8,
    i16 => I16,
    u16 => U16,
    i32 => I32,
    u32 => U32,
    i64 => I64,
    u64 => U64,
    crate::half::f16 => F16,
    f32 => F32,
    f64 => F64,
    Complex<f32> => C64,
    Complex<f64> => C128
);

fn named(s: &str) -> Option<DType> {
    Some(match s {
        "bool" | "bool_" => DType::Bool,
        "int8" | "byte" => DType::I8,
        "uint8" | "ubyte" => DType::U8,
        "int16" | "short" => DType::I16,
        "uint16" | "ushort" => DType::U16,
        "int32" | "intc" => DType::I32,
        "uint32" | "uintc" => DType::U32,
        "int64" | "longlong" => DType::I64,
        "uint64" | "ulonglong" => DType::U64,
        "int" | "int_" | "intp" => INTP,
        "uint" | "uintp" => UINTP,
        "long" => LONG,
        "ulong" => ULONG,
        "float16" | "half" => DType::F16,
        "float32" | "single" => DType::F32,
        "float64" | "double" | "float" => DType::F64,
        "complex64" | "csingle" => DType::C64,
        "complex128" | "cdouble" | "complex" => DType::C128,
        _ => return None,
    })
}

fn coded(s: &str) -> Option<DType> {
    let (order, body) = match s.as_bytes().first() {
        Some(&c @ (b'<' | b'>' | b'=' | b'|')) => (c, &s[1..]),
        _ => (b'=', s),
    };
    let mut chars = body.chars();
    let code = chars.next()?;
    let rest = chars.as_str();
    let dtype = if rest.is_empty() {
        match code {
            '?' => DType::Bool,
            'b' => DType::I8,
            'B' => DType::U8,
            'h' => DType::I16,
            'H' => DType::U16,
            'i' => DType::I32,
            'I' => DType::U32,
            'l' => LONG,
            'L' => ULONG,
            'q' => DType::I64,
            'Q' => DType::U64,
            'n' | 'p' => INTP,
            'N' | 'P' => UINTP,
            'e' => DType::F16,
            'f' => DType::F32,
            'd' => DType::F64,
            'F' => DType::C64,
            'D' => DType::C128,
            _ => return None,
        }
    } else {
        let size: usize = rest
            .trim_start_matches(|c: char| c.is_ascii_whitespace() || c == '\x0b')
            .parse()
            .ok()?;
        match (code, size) {
            ('b', 1) => DType::Bool,
            ('i', 1) => DType::I8,
            ('u', 1) => DType::U8,
            ('i', 2) => DType::I16,
            ('u', 2) => DType::U16,
            ('i', 4) => DType::I32,
            ('u', 4) => DType::U32,
            ('i', 8) => DType::I64,
            ('u', 8) => DType::U64,
            ('f', 2) => DType::F16,
            ('f', 4) => DType::F32,
            ('f', 8) => DType::F64,
            ('c', 8) => DType::C64,
            ('c', 16) => DType::C128,
            _ => return None,
        }
    };
    let swapped = if cfg!(target_endian = "little") {
        b'>'
    } else {
        b'<'
    };
    (order != swapped || dtype.size() == 1).then_some(dtype)
}

/// How much [`can_cast`] lets a cast change values, matching NumPy's `casting` argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Casting {
    No,
    Equiv,
    Safe,
    SameKind,
    Unsafe,
}

impl Casting {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "no" => Casting::No,
            "equiv" => Casting::Equiv,
            "safe" => Casting::Safe,
            "same_kind" => Casting::SameKind,
            "unsafe" => Casting::Unsafe,
            _ => return Err(Error::InvalidValue),
        })
    }
}

/// An operand for [`result_type`], following NEP 50 weak scalar rules.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Operand {
    Array(DType),
    Int(i128),
    Float(f64),
    Complex,
    Bool,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Kind {
    Bool,
    Unsigned,
    Signed,
    Float,
    Complex,
}

fn kind(d: DType) -> Result<Kind> {
    Ok(match d {
        DType::Bool => Kind::Bool,
        DType::U8 | DType::U16 | DType::U32 | DType::U64 => Kind::Unsigned,
        DType::I8 | DType::I16 | DType::I32 | DType::I64 => Kind::Signed,
        DType::F16 | DType::F32 | DType::F64 => Kind::Float,
        DType::C64 | DType::C128 => Kind::Complex,
        DType::Opaque { .. } => return Err(Error::InvalidValue),
    })
}

fn wider(a: DType, b: DType) -> DType {
    if a.size() >= b.size() { a } else { b }
}

/// Smallest type to which both `a` and `b` cast safely (`numpy.promote_types`).
pub fn promote_types(a: DType, b: DType) -> Result<DType> {
    if a == b {
        return Ok(a);
    }
    let (ka, kb) = (kind(a)?, kind(b)?);
    let (lo, hi, klo, khi) = if ka <= kb {
        (a, b, ka, kb)
    } else {
        (b, a, kb, ka)
    };
    Ok(match (klo, khi) {
        (Kind::Bool, _) => hi,
        (_, Kind::Complex) => {
            let real = |d| match d {
                DType::C64 => DType::F32,
                DType::C128 => DType::F64,
                d => d,
            };
            match promote_types(real(lo), real(hi))? {
                DType::F16 | DType::F32 => DType::C64,
                _ => DType::C128,
            }
        }
        (Kind::Float, _) => wider(lo, hi),
        // An integer needs a float twice its size: int8 -> float16, int16 -> float32.
        (_, Kind::Float) if lo.size() > 2 => DType::F64,
        (_, Kind::Float) if lo.size() == 2 => wider(hi, DType::F32),
        (_, Kind::Float) => hi,
        _ if klo == khi => wider(lo, hi),
        _ if hi.size() > lo.size() => hi,
        _ => match lo.size() {
            1 => DType::I16,
            2 => DType::I32,
            4 => DType::I64,
            _ => DType::F64,
        },
    })
}

/// Whether `from` can cast to `to` under `casting`.
pub fn can_cast(from: DType, to: DType, casting: Casting) -> bool {
    if from == to {
        return true;
    }
    let (Ok(kf), Ok(kt)) = (kind(from), kind(to)) else {
        return false;
    };
    match casting {
        Casting::No | Casting::Equiv => false,
        Casting::Safe => promote_types(from, to) == Ok(to),
        Casting::SameKind => kf <= kt || promote_types(from, to) == Ok(to),
        Casting::Unsafe => true,
    }
}

fn fits(v: i128, d: DType) -> bool {
    match d {
        DType::I8 => i8::try_from(v).is_ok(),
        DType::U8 => u8::try_from(v).is_ok(),
        DType::I16 => i16::try_from(v).is_ok(),
        DType::U16 => u16::try_from(v).is_ok(),
        DType::I32 => i32::try_from(v).is_ok(),
        DType::U32 => u32::try_from(v).is_ok(),
        DType::I64 => i64::try_from(v).is_ok(),
        DType::U64 => u64::try_from(v).is_ok(),
        DType::F16 | DType::F32 | DType::F64 | DType::C64 | DType::C128 => true,
        DType::Bool | DType::Opaque { .. } => false,
    }
}

/// Result dtype under NEP 50 promotion rules.
pub fn result_type(args: &[Operand]) -> Result<DType> {
    let mut strong: Option<DType> = None;
    let mut weak: Option<Kind> = None;
    for &arg in args {
        let d = match arg {
            Operand::Array(d) => d,
            Operand::Bool => DType::Bool,
            Operand::Int(_) => {
                weak = weak.max(Some(Kind::Signed));
                continue;
            }
            Operand::Float(_) => {
                weak = weak.max(Some(Kind::Float));
                continue;
            }
            Operand::Complex => {
                weak = Some(Kind::Complex);
                continue;
            }
        };
        strong = Some(match strong {
            Some(s) => promote_types(s, d)?,
            None => d,
        });
    }
    if let [Operand::Int(v)] = *args {
        return [INTP, DType::I64, DType::U64]
            .into_iter()
            .find(|&d| fits(v, d))
            .ok_or(Error::InvalidValue);
    }
    let out = match (strong, weak) {
        (None, None) => return Err(Error::Empty),
        (Some(s), None) => s,
        (None, Some(Kind::Complex)) => DType::C128,
        (None, Some(Kind::Float)) => DType::F64,
        (None, Some(_)) => INTP,
        (Some(s), Some(w)) => match (kind(s)?, w) {
            (Kind::Bool, Kind::Signed) => INTP,
            (Kind::Bool | Kind::Unsigned | Kind::Signed, Kind::Float) => DType::F64,
            (Kind::Float, Kind::Complex) if s.size() <= 4 => DType::C64,
            (Kind::Complex, _) | (_, Kind::Signed) => s,
            (Kind::Float, Kind::Float) => s,
            (_, _) => DType::C128,
        },
    };
    for &arg in args {
        if let Operand::Int(v) = arg
            && !fits(v, out)
        {
            return Err(Error::InvalidValue);
        }
    }
    Ok(out)
}

/// Smallest type holding a scalar value (`numpy.min_scalar_type`).
pub fn min_scalar_type(value: Operand) -> Option<DType> {
    match value {
        Operand::Array(d) => Some(d),
        Operand::Bool => Some(DType::Bool),
        Operand::Int(v) => {
            let types = if v < 0 {
                [DType::I8, DType::I16, DType::I32, DType::I64]
            } else {
                [DType::U8, DType::U16, DType::U32, DType::U64]
            };
            types.into_iter().find(|&d| fits(v, d))
        }
        Operand::Float(v) if !v.is_finite() || v.abs() < 65000.0 => Some(DType::F16),
        Operand::Float(v) if v.abs() < 3.4e38 => Some(DType::F32),
        Operand::Float(_) => Some(DType::F64),
        Operand::Complex => None,
    }
}

/// Smallest type holding the value of a typed scalar (`numpy.min_scalar_type(numpy.float64(3))`).
///
/// ```
/// use numers::{DType, Scalar, dtype::min_scalar_type_of};
///
/// assert_eq!(min_scalar_type_of(Scalar::I64(-260)), DType::I16);
/// assert_eq!(min_scalar_type_of(Scalar::F64(1e10)), DType::F32);
/// assert_eq!(min_scalar_type_of(Scalar::I8(3)), DType::U8);
/// ```
pub fn min_scalar_type_of(value: crate::Scalar) -> DType {
    let dtype = value.dtype();
    let operand = match value {
        crate::Scalar::U64(v) => Operand::Int(v.into()),
        _ if dtype.is_bool() => Operand::Bool,
        _ if dtype.is_complex() => {
            let z = value.to_c128();
            let fits = z.re.abs() < 3.4e38 && z.im.abs() < 3.4e38;
            return if fits { DType::C64 } else { DType::C128 };
        }
        _ => match (dtype.is_integer(), value.to_i64(), value.to_f64()) {
            (true, Some(v), _) => Operand::Int(v.into()),
            (false, _, Some(v)) => Operand::Float(v),
            _ => return dtype,
        },
    };
    min_scalar_type(operand).unwrap_or(dtype)
}

/// Float or complex type holding values of `dtypes` (`numpy.common_type`; float16 for none).
pub fn common_type(dtypes: &[DType]) -> Result<DType> {
    let mut out: Option<DType> = None;
    for &d in dtypes {
        let d = match kind(d)? {
            Kind::Bool => return Err(Error::InvalidValue),
            Kind::Unsigned | Kind::Signed => DType::F64,
            _ => d,
        };
        out = Some(match out {
            Some(o) => promote_types(o, d)?,
            None => d,
        });
    }
    Ok(out.unwrap_or(DType::F16))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_metadata() {
        assert_eq!(DType::parse("float64").unwrap(), DType::F64);
        assert_eq!(DType::parse("<i4").unwrap(), DType::I32);
        assert_eq!(DType::parse("?").unwrap(), DType::Bool);
        assert_eq!(DType::F64.kind_char(), 'f');
        assert_eq!(DType::F64.buffer_format(), Some(c"d"));
        assert!(
            DType::Opaque { size: 4, align: 4 }
                .buffer_format()
                .is_none()
        );
        assert_eq!(DType::Bool.typestr(), "|b1");
        assert!(DType::parse(">i4").is_err() || cfg!(target_endian = "big"));
    }

    #[test]
    fn byte_orders() {
        let (host, other) = if cfg!(target_endian = "little") {
            (["<", "little", "L"], [">", "big", "S"])
        } else {
            ([">", "big", "B"], ["<", "little", "S"])
        };
        for order in host.into_iter().chain(["=", "native", "|"]) {
            assert_eq!(DType::C64.newbyteorder(order), Ok(DType::C64));
        }
        for order in other {
            assert!(DType::I16.newbyteorder(order).is_err());
            assert_eq!(DType::Bool.newbyteorder(order), Ok(DType::Bool));
        }
        assert!(matches!(DType::U8.newbyteorder("x"), Err(Error::Value(_))));
        assert_eq!((DType::F16.num(), DType::C128.num()), (23, 15));
    }

    #[test]
    fn promotion_and_casting() {
        assert_eq!(promote_types(DType::I16, DType::F32).unwrap(), DType::F32);
        assert_eq!(promote_types(DType::I32, DType::F32).unwrap(), DType::F64);
        assert_eq!(promote_types(DType::U8, DType::I8).unwrap(), DType::I16);
        assert!(can_cast(DType::F64, DType::F32, Casting::SameKind));
        assert!(!can_cast(DType::F64, DType::F32, Casting::Safe));
        assert!(!can_cast(DType::F32, DType::I32, Casting::SameKind));
    }

    #[test]
    fn nep50_result_types() {
        assert_eq!(
            result_type(&[Operand::Array(DType::F32), Operand::Float(1e300)]).unwrap(),
            DType::F32
        );
        assert_eq!(
            result_type(&[Operand::Array(DType::U8), Operand::Int(200)]).unwrap(),
            DType::U8
        );
        assert!(result_type(&[Operand::Array(DType::I8), Operand::Int(200)]).is_err());
    }

    #[test]
    fn holds_int_bounds() {
        assert!(DType::U8.holds_int(255) && !DType::U8.holds_int(256) && !DType::U8.holds_int(-1));
        assert!(DType::I64.holds_int(i64::MIN.into()) && !DType::I64.holds_int(1 << 63));
        assert!(DType::U64.holds_int(u64::MAX.into()) && DType::F32.holds_int(1 << 100));
        assert!(!DType::Bool.holds_int(0));
    }
}
