//! Element types, buffer-protocol metadata, and NumPy-compatible casting/promotion rules.

use std::ffi::{CStr, c_long};
use std::mem::size_of;

use crate::error::{Error, Result};
use crate::kernels::complex::Complex;
use crate::kernels::element::RawBool;

pub use crate::datetime::{TimeBase, TimeUnit};
pub use crate::structured::{Field, StructId, StructLayout};
pub use crate::vstring::VString;

/// Element dtype of an [`crate::Array`].
///
/// `Copy` and small: the layouts of structured dtypes are interned and referred to by id.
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
    /// IEEE quadruple precision, [`crate::f128`]: its own family, without the numeric kernels
    /// (see [`crate::float128`]). `longdouble` stays `F64`.
    F128,
    /// Opaque fixed-size elements: NumPy's unstructured `void` (`V10`).
    Opaque {
        size: usize,
        align: usize,
    },
    /// Strings of up to this many Unicode code points, stored as UTF-32 and padded with NULs
    /// (`U5`, `str_`). `Str(0)` is NumPy's `U`, whose width comes from the data.
    Str(u32),
    /// Byte strings of up to this many bytes, padded with NULs (`S5`, `bytes_`).
    Bytes(u32),
    /// Moments counted in this unit from 1970 (`M8[s]`), in an `i64`; `i64::MIN` is "not a time".
    Datetime(TimeUnit),
    /// Durations counted in this unit (`m8[s]`).
    Timedelta(TimeUnit),
    /// Records with named fields.
    Struct(StructId),
    /// A number, string or time whose bytes are in the other byte order (`>f8` on a
    /// little-endian machine). Made by [`DType::swapped`]. No kernel reads such elements:
    /// [`Array::to_native`](crate::Array::to_native) converts them first.
    Swapped(&'static DType),
    /// Variable-width strings (`StringDType`): each element names a string that the array keeps
    /// (see [`crate::vstring`]).
    VString(VString),
}

// Every array holds a dtype and kernels pass it around by value.
const _: () = assert!(size_of::<DType>() <= 24);

/// The dtypes without numeric kernels, as a pattern: matches on numbers stay exhaustive.
macro_rules! not_numeric {
    () => {
        $crate::DType::F128
            | $crate::DType::Opaque { .. }
            | $crate::DType::Str(_)
            | $crate::DType::Bytes(_)
            | $crate::DType::Datetime(_)
            | $crate::DType::Timedelta(_)
            | $crate::DType::Struct(_)
            | $crate::DType::Swapped(_)
            | $crate::DType::VString(_)
    };
}
pub(crate) use not_numeric;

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
            DType::C128 | DType::F128 | DType::VString(_) => 16,
            DType::Opaque { size, .. } => size,
            DType::Str(n) => 4 * n as usize,
            DType::Bytes(n) => n as usize,
            DType::Datetime(_) | DType::Timedelta(_) => 8,
            DType::Struct(s) => s.size(),
            DType::Swapped(d) => d.size(),
        }
    }

    /// Required byte alignment.
    pub const fn align(self) -> usize {
        match self {
            DType::C64 => 4,
            DType::C128 => 8,
            DType::Opaque { align, .. } => align,
            DType::Str(_) => 4,
            DType::Bytes(_) => 1,
            DType::Struct(s) => s.align(),
            DType::VString(_) => 8,
            DType::Swapped(d) => d.align(),
            other => other.size(),
        }
    }

    /// Canonical NumPy dtype name, without the width or unit; [`DType::full_name`] has them.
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
            DType::F128 => "float128",
            DType::Opaque { .. } | DType::Struct(_) => "void",
            DType::Str(_) => "str",
            DType::Bytes(_) => "bytes",
            DType::Datetime(_) => "datetime64",
            DType::Timedelta(_) => "timedelta64",
            DType::Swapped(d) => d.name(),
            DType::VString(_) => "StringDType",
        }
    }

    /// One-character NumPy kind code (`b`, `i`, `u`, `f`, `c`, `V`, `U`, `S`, `M`, `m`).
    pub const fn kind_char(self) -> char {
        match self {
            DType::Bool => 'b',
            DType::I8 | DType::I16 | DType::I32 | DType::I64 => 'i',
            DType::U8 | DType::U16 | DType::U32 | DType::U64 => 'u',
            DType::F16 | DType::F32 | DType::F64 | DType::F128 => 'f',
            DType::C64 | DType::C128 => 'c',
            DType::Opaque { .. } | DType::Struct(_) => 'V',
            DType::Str(_) => 'U',
            DType::Bytes(_) => 'S',
            DType::Datetime(_) => 'M',
            DType::Timedelta(_) => 'm',
            DType::Swapped(d) => d.kind_char(),
            DType::VString(_) => 'T',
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
            // NumPy has no code for binary128, and its `g` is `float64` here.
            DType::F128 => 'r',
            DType::Swapped(d) => d.char_code(),
            _ => self.kind_char(),
        }
    }

    /// NumPy array-interface `typestr` (`"<f8"`, `"|b1"`, `"|V12"`, `"<U5"`,
    /// `"<M8[ns]"`). A structured dtype is only its size here.
    pub fn typestr(self) -> String {
        let le = cfg!(target_endian = "little");
        match self {
            DType::Bool => "|b1".to_string(),
            DType::I8 => "|i1".to_string(),
            DType::U8 => "|u1".to_string(),
            DType::Opaque { .. } | DType::Struct(_) => format!("|V{}", self.size()),
            DType::Bytes(n) => format!("|S{n}"),
            DType::VString(spec) => spec.repr_text(),
            DType::Str(n) => format!("{}U{n}", if le { '<' } else { '>' }),
            DType::Swapped(d) => {
                format!("{}{}", if le { '>' } else { '<' }, &d.typestr()[1..])
            }
            DType::Datetime(u) | DType::Timedelta(u) => {
                format!("{}{}8{u}", if le { '<' } else { '>' }, self.kind_char())
            }
            _ => {
                let endian = if le { '<' } else { '>' };
                format!("{endian}{}{}", self.kind_char(), self.size())
            }
        }
    }

    /// NumPy's `dtype.name`: `float64`, `str160`, `bytes40`, `void96`, `datetime64[25s]`.
    pub fn full_name(self) -> String {
        match self {
            DType::Datetime(u) | DType::Timedelta(u) => format!("{}{u}", self.name()),
            DType::Swapped(d) => d.full_name(),
            d if d.is_numeric() || d == DType::F128 || d.size() == 0 => d.name().to_string(),
            d => format!("{}{}", d.name(), 8 * d.size()),
        }
    }

    /// Whether the elements, or a field of them, are float128. NumPy has no such type and reads
    /// `<f16` as its 80-bit long double, so these bytes are not exchanged with anything.
    pub fn holds_float128(self) -> bool {
        self.native() == DType::F128
            || self
                .fields()
                .is_some_and(|l| l.fields().iter().any(|f| f.dtype.holds_float128()))
    }

    /// What NumPy's `repr` writes between `dtype(` and `)`: `'float64'`, `'<U5'`, `'S5'`,
    /// `'<M8[ns]'`, `[('a', '<i4')]`.
    pub fn repr_text(self) -> String {
        match self {
            DType::Struct(s) => s.layout().repr_text(),
            DType::VString(spec) => spec.repr_text(),
            d if d.is_numeric() || d == DType::F128 => format!("'{}'", d.name()),
            _ => self.field_text(),
        }
    }

    /// The dtype as the `repr` of a structured dtype writes it for a field: `'<f8'`, `'?'`,
    /// `'S5'`, `'<U'`.
    pub fn field_text(self) -> String {
        match self {
            DType::Bool => "'?'".into(),
            DType::Struct(s) => s.layout().text(false),
            DType::Swapped(&DType::Str(0)) => format!("'{}'", self.typestr().trim_end_matches('0')),
            DType::Str(0) | DType::Bytes(0) | DType::Opaque { size: 0, .. } => {
                format!(
                    "'{}'",
                    self.typestr().trim_start_matches('|').trim_end_matches('0')
                )
            }
            _ => format!("'{}'", self.typestr().trim_start_matches('|')),
        }
    }

    /// NumPy's type number (`numpy.dtype.num`): 12 for `float64`.
    pub fn num(self) -> usize {
        if self.native() == DType::F128 {
            return 13; // NumPy's number for `longdouble`
        }
        // NumPy's number for a dtype that is not one of its legacy ones.
        if self.is_vstring() {
            return 2056;
        }
        "?bBhHiIlLqQfdgFDGOSUVMme"
            .find(self.char_code())
            .expect("every code is listed")
    }

    /// This dtype in another byte order (`numpy.dtype.newbyteorder`), read from the first letter of
    /// `order`: `S`wap, `<` or `L`ittle, `>` or `B`ig, `=` or `N`ative, `|` or `I`gnore (no change).
    /// Elements of single bytes have no order.
    ///
    /// ```
    /// use numers::DType;
    ///
    /// assert_eq!(DType::F64.newbyteorder("="), Ok(DType::F64));
    /// assert_eq!(DType::I8.newbyteorder("S"), Ok(DType::I8));
    /// assert!(!DType::F64.newbyteorder("S")?.is_native());
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn newbyteorder(self, order: &str) -> Result<Self> {
        let little = cfg!(target_endian = "little");
        let native = match order.bytes().next().map(|b| b.to_ascii_uppercase()) {
            Some(b'=' | b'N') => true,
            Some(b'<' | b'L') => little,
            Some(b'>' | b'B') => !little,
            Some(b'|' | b'I') => return Ok(self),
            Some(b'S') => return Ok(self.swapped()),
            _ => {
                return Err(Error::Value(format!(
                    "byteorder not recognized (got '{order}')"
                )));
            }
        };
        Ok(if native {
            self.native()
        } else {
            self.native().swapped()
        })
    }

    /// PEP-3118 buffer-protocol format string of a number (`None` for other dtypes, whose
    /// formats [`DType::pep3118`] makes).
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
            not_numeric!() => return None,
        })
    }

    /// The PEP-3118 format of any dtype: `d`, `5w`, `5s`, `T{=i:a:=d:b:}`. NumPy has none for
    /// datetimes and for fields that overlap or are out of order, and neither has numers.
    pub fn pep3118(self) -> Result<String> {
        if let Some(f) = self.buffer_format() {
            return Ok(f.to_string_lossy().into_owned());
        }
        match self {
            DType::Str(n) => Ok(format!("{n}w")),
            DType::Bytes(n) => Ok(format!("{n}s")),
            DType::Opaque { size, .. } => Ok(format!("{size}x")),
            DType::Struct(s) => s.layout().pep3118(),
            DType::Swapped(d) => {
                let order = if cfg!(target_endian = "little") {
                    '>'
                } else {
                    '<'
                };
                // With a byte order the `struct` sizes are the standard ones: `l` is 4 bytes.
                let code = match d {
                    DType::I64 => "q".to_string(),
                    DType::U64 => "Q".to_string(),
                    d => d.pep3118()?,
                };
                Ok(format!("{order}{code}"))
            }
            _ => Err(Error::Value(format!(
                "cannot include dtype '{}' in a buffer",
                self.kind_char()
            ))),
        }
    }

    /// Whether this is `bool`.
    pub const fn is_bool(self) -> bool {
        matches!(self, DType::Bool)
    }

    /// Whether this is a signed integer.
    pub const fn is_signed(self) -> bool {
        matches!(self, DType::I8 | DType::I16 | DType::I32 | DType::I64)
    }

    /// Whether this is an unsigned integer.
    pub const fn is_unsigned(self) -> bool {
        matches!(self, DType::U8 | DType::U16 | DType::U32 | DType::U64)
    }

    /// Whether this is an integer, signed or not; `bool` is none.
    pub const fn is_integer(self) -> bool {
        self.is_signed() || self.is_unsigned()
    }

    /// Whether this is a real floating-point type.
    pub const fn is_float(self) -> bool {
        matches!(self, DType::F16 | DType::F32 | DType::F64)
    }

    /// Whether this is a complex type.
    pub const fn is_complex(self) -> bool {
        matches!(self, DType::C64 | DType::C128)
    }

    /// Booleans, integers, floats and complex numbers: the dtypes with numeric kernels.
    pub const fn is_numeric(self) -> bool {
        !matches!(self, not_numeric!())
    }

    /// Whether every pattern of bytes is an element: not of text, whose code points have a range,
    /// nor of dtypes that hold others or point to their data.
    pub(crate) const fn takes_any_bytes(self) -> bool {
        match self {
            DType::Swapped(d) => d.takes_any_bytes(),
            DType::F128 | DType::Opaque { .. } | DType::Bytes(_) => true,
            d => d.is_numeric() || d.is_time(),
        }
    }

    /// `Datetime` or `Timedelta`.
    pub const fn is_time(self) -> bool {
        matches!(self, DType::Datetime(_) | DType::Timedelta(_))
    }

    /// `StringDType`, the variable-width strings.
    pub const fn is_vstring(self) -> bool {
        matches!(self, DType::VString(_))
    }

    /// `Str` or `Bytes`.
    pub const fn is_text(self) -> bool {
        matches!(self, DType::Str(_) | DType::Bytes(_))
    }

    /// The layout of a structured dtype.
    pub fn fields(self) -> Option<&'static StructLayout> {
        match self {
            DType::Struct(s) => Some(s.layout()),
            _ => None,
        }
    }

    /// The error of `op`, which NumPy has for this dtype and numers does not yet, unless the
    /// dtype is numeric.
    pub(crate) fn numeric(self, op: &'static str) -> Result<()> {
        if self.is_numeric() {
            return Ok(());
        }
        Err(Error::NotYet { op, dtype: self })
    }

    /// The error of `op`, which NumPy does not have for this dtype either, unless the dtype is
    /// numeric.
    pub(crate) fn number(self, op: &'static str) -> Result<()> {
        if self.is_numeric() {
            return Ok(());
        }
        Err(Error::UnsupportedDType { op, dtype: self })
    }

    /// What byte strides of an array must be multiples of. Numeric kernels count in elements; the
    /// other dtypes are only ever moved as bytes, so the stride of a field in a record will do.
    pub const fn stride_unit(self) -> usize {
        let unit = if self.is_numeric() {
            self.size()
        } else {
            self.align()
        };
        if unit == 0 { 1 } else { unit }
    }

    /// Whether this is raw bytes of a fixed size (`void`).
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
    /// given to an array of this dtype. Never for `Bool`, always for floats and complex. A
    /// timedelta holds the `i64`s, the least of them as NaT.
    pub fn holds_int(self, v: i128) -> bool {
        fits(v, self)
    }

    /// Parses a dtype string name (`"float64"`, `"int"`), a type code (`"f8"`, `"<i4"`, `"?"`, `"l"`,
    /// `"U5"`, `"M8[ns]"`) or a list of fields (`"i4,f8"`).
    ///
    /// ```
    /// use numers::DType;
    ///
    /// assert_eq!(DType::parse("U5")?, DType::Str(5));
    /// assert_eq!(DType::parse("M8[1000ms]")?.typestr(), "<M8[1000ms]");
    /// let record = DType::parse("i4, (2,)f8")?;
    /// assert_eq!(record.to_string(), "[('f0', '<i4'), ('f1', '<f8', (2,))]");
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn parse(s: &str) -> Result<DType> {
        if let Some(d) = named(s) {
            return Ok(d);
        }
        if crate::structured::is_field_list(s) {
            return crate::structured::parse_fields(s);
        }
        if matches!(
            s,
            "int0" | "uint0" | "bool8" | "bytes0" | "str0" | "object0" | "void0"
        ) {
            return Err(Error::Type(format!(
                "Alias '{s}' was removed in NumPy 2.0. Use a name without a digit at the end."
            )));
        }
        match crate::datetime::parse_dtype(s)? {
            Some(d) => Ok(d),
            None => coded(s).ok_or_else(|| Error::Type(format!("data type '{s}' not understood"))),
        }
    }

    /// The dtype that an array gets for `self`: `U` and `S` without a width hold one character.
    pub(crate) fn allocated(self) -> Self {
        match self {
            DType::Swapped(&DType::Str(0)) => DType::Str(1).swapped(),
            DType::Str(0) => DType::Str(1),
            DType::Bytes(0) => DType::Bytes(1),
            d => d,
        }
    }
}

/// NumPy's `str(dtype)`: `float64`, `<U5`, `|S5`, `datetime64[ns]`, `[('a', '<i4')]`.
impl std::fmt::Display for DType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DType::Struct(s) => f.write_str(&s.layout().text(true)),
            DType::Str(_)
            | DType::Bytes(_)
            | DType::Opaque { .. }
            | DType::Swapped(_)
            | DType::VString(_) => f.write_str(&self.typestr()),
            _ => f.write_str(&self.full_name()),
        }
    }
}

/// Rust primitive type corresponding to a primitive [`DType`].
///
/// Sealed: arrays hand out their memory as `&[T]`, so a type of another size, or one for which some
/// bytes are not a value, would let safe code read out of bounds.
///
/// ```compile_fail,E0277
/// #[derive(Clone, Copy)]
/// struct Wide([u64; 4]);
/// impl numers::dtype::Item for Wide {
///     const DTYPE: numers::DType = numers::DType::U8;
/// }
/// ```
pub trait Item: sealed::Sealed + Copy + Send + Sync + 'static {
    /// The dtype of arrays with elements of this type.
    const DTYPE: DType;
}

mod sealed {
    pub trait Sealed {}
}

macro_rules! items {
    ($($t:ty => $d:ident),*) => { $(
        impl sealed::Sealed for $t {}
        impl Item for $t { const DTYPE: DType = DType::$d; }
    )* };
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
    crate::quad::f128 => F128,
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
        // numers has no extended precision: its long doubles are doubles. `float128` is a type of
        // its own.
        "float64" | "double" | "float" | "longdouble" => DType::F64,
        "float128" => DType::F128,
        "complex64" | "csingle" => DType::C64,
        "complex128" | "cdouble" | "complex" | "clongdouble" | "complex256" => DType::C128,
        "str" | "str_" | "unicode" => DType::Str(0),
        "bytes" | "bytes_" => DType::Bytes(0),
        "void" => DType::Opaque { size: 0, align: 1 },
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
            'd' | 'g' => DType::F64,
            'r' => DType::F128,
            'F' => DType::C64,
            'D' | 'G' => DType::C128,
            'U' => DType::Str(0),
            'S' => DType::Bytes(0),
            'c' => DType::Bytes(1),
            'T' => DType::VString(VString {
                na: None,
                coerce: true,
            }),
            'V' => DType::Opaque { size: 0, align: 1 },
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
            ('f', 16) => DType::F128,
            ('c', 8) => DType::C64,
            ('c', 16) => DType::C128,
            ('U', n) if n <= i32::MAX as usize / 4 => DType::Str(n as u32),
            ('S', n) if n <= i32::MAX as usize => DType::Bytes(n as u32),
            ('V', n) if n <= i32::MAX as usize => DType::Opaque { size: n, align: 1 },
            _ => return None,
        }
    };
    let swapped = if cfg!(target_endian = "little") {
        b'>'
    } else {
        b'<'
    };
    Some(if order == swapped {
        dtype.swapped()
    } else {
        dtype
    })
}

/// How much [`can_cast`] lets a cast change values, matching NumPy's `casting` argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Casting {
    No,
    Equiv,
    Safe,
    SameKind,
    Unsafe,
}

impl Casting {
    /// The dtype NumPy gives `s`: a name (`"float64"`), a code (`"<f8"`, `"i4"`) or a unit (`"M8[ns]"`).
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

    /// The name NumPy gives the rule: `"same_kind"`.
    pub fn name(self) -> &'static str {
        match self {
            Casting::No => "no",
            Casting::Equiv => "equiv",
            Casting::Safe => "safe",
            Casting::SameKind => "same_kind",
            Casting::Unsafe => "unsafe",
        }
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
        not_numeric!() => return Err(Error::Type(format!("dtype {d} is not numeric"))),
    })
}

fn wider(a: DType, b: DType) -> DType {
    if a.size() >= b.size() { a } else { b }
}

/// Smallest type to which both `a` and `b` cast safely (`numpy.promote_types`).
pub fn promote_types(a: DType, b: DType) -> Result<DType> {
    // Results are in native byte order.
    let (a, b) = (a.native(), b.native());
    if a == b && a.fields().is_none() {
        return Ok(a);
    }
    if !(a.is_numeric() && b.is_numeric()) {
        return crate::element::promote(a, b);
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
    if !from.is_native() || !to.is_native() {
        // Another byte order only is `equiv`, not `no`.
        let (a, b) = (from.native(), to.native());
        return casting != Casting::No && (a == b || can_cast(a, b, casting));
    }
    let (Ok(kf), Ok(kt)) = (kind(from), kind(to)) else {
        // One step in two units (`ns` and `1000ps`) needs no cast.
        match (from, to) {
            (DType::Datetime(a), DType::Datetime(b))
            | (DType::Timedelta(a), DType::Timedelta(b))
                if a.canonical() == b.canonical() =>
            {
                return true;
            }
            _ => {}
        }
        return crate::element::cast_safety(from, to).is_some_and(|needs| needs <= casting);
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
        // A timedelta is an i64 too; i64::MIN becomes NaT, as in NumPy.
        DType::I64 | DType::Timedelta(_) => i64::try_from(v).is_ok(),
        DType::U64 => u64::try_from(v).is_ok(),
        DType::F16 | DType::F32 | DType::F64 | DType::F128 | DType::C64 | DType::C128 => true,
        DType::Bool
        | DType::Opaque { .. }
        | DType::Str(_)
        | DType::Bytes(_)
        | DType::Datetime(_)
        | DType::Struct(_)
        | DType::VString(_) => false,
        DType::Swapped(d) => fits(v, *d),
    }
}

/// Result dtype under NEP 50 promotion rules.
pub fn result_type(args: &[Operand]) -> Result<DType> {
    let mut strong: Option<DType> = None;
    let mut weak: Option<Kind> = None;
    // As NumPy, the higher kinds promote first, so that the order of the arguments does not
    // matter: (uint16, int8, float16) is float32 and not float64. What is no number stays first.
    // There are few kinds, so one pass for each takes the place of a sort.
    let rank = |a: &Operand| match a {
        Operand::Array(d) if d.native().is_numeric() => (false, kind(d.native()).ok()),
        Operand::Array(_) => (true, None),
        _ => (false, None),
    };
    let mut next = args.iter().map(rank).max();
    while let Some(level) = next {
        next = None;
        for arg in args {
            let r = rank(arg);
            if r < level {
                next = next.max(Some(r));
            }
            if r != level {
                continue;
            }
            let d = match *arg {
                Operand::Array(d) => d.native(),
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
        // A Python number does not change the precision.
        (Some(DType::F128), Some(Kind::Complex)) => DType::C128,
        (Some(s @ DType::F128), Some(_)) => s,
        // A Python int is a number of the timedelta's units.
        (Some(s @ DType::Timedelta(_)), Some(Kind::Signed)) => s,
        (Some(s), Some(w)) if !s.is_numeric() => {
            return Err(Error::Promotion(format!(
                "The DType {s} and a Python {} do not have a common DType.",
                match w {
                    Kind::Complex => "complex",
                    Kind::Float => "float",
                    _ => "int",
                }
            )));
        }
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
            if out.is_time() {
                return Err(Error::Overflow);
            }
            return Err(Error::InvalidValue);
        }
    }
    // A record comes out in NumPy's canonical layout, without the gaps.
    match out {
        DType::Struct(_) => promote_types(out, out),
        out => Ok(out),
    }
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
            let single = |z: Complex<f64>| z.re.abs() < 3.4e38 && z.im.abs() < 3.4e38;
            return match value.to_c128() {
                Some(z) if single(z) => DType::C64,
                _ => DType::C128,
            };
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
        let d = d.native();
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
        assert!(!DType::parse(">i4").unwrap().is_native() || cfg!(target_endian = "big"));
    }

    #[test]
    fn names_and_errors_of_the_other_dtypes() {
        let names = |s: &str| {
            let d = DType::parse(s).unwrap();
            (d.full_name(), d.to_string(), d.repr_text(), d.num())
        };
        let want = |a: &str, b: &str, c: &str, n| (a.into(), b.into(), c.into(), n);
        assert_eq!(names("U5"), want("str160", "<U5", "'<U5'", 19));
        assert_eq!(names("S"), want("bytes", "|S0", "'S'", 18));
        assert_eq!(names("V10"), want("void80", "|V10", "'V10'", 20));
        assert_eq!(
            names("M8[25s]"),
            want("datetime64[25s]", "datetime64[25s]", "'<M8[25s]'", 21)
        );
        assert_eq!(names("m8"), want("timedelta64", "timedelta64", "'<m8'", 22));
        let fields = "[('f0', '<i4'), ('f1', '?')]";
        assert_eq!(names("i4,?"), want("void40", fields, fields, 20));

        // Who refuses, NumPy or only numers, shows in the kind of error.
        let s = DType::Str(3);
        assert!(matches!(
            promote_types(s, DType::Opaque { size: 3, align: 1 }),
            Err(Error::Promotion(_))
        ));
        assert!(matches!(
            result_type(&[Operand::Array(s), Operand::Int(1)]),
            Err(Error::Promotion(_))
        ));
        assert_eq!(
            s.numeric("diff"),
            Err(Error::NotYet {
                op: "diff",
                dtype: s
            })
        );
        assert_eq!(
            s.number("sin"),
            Err(Error::UnsupportedDType {
                op: "sin",
                dtype: s
            })
        );
        assert!(matches!(DType::parse("a5"), Err(Error::Type(_))));
        if cfg!(target_endian = "little") {
            for swapped in [">U5", ">i4", ">M8[s]"] {
                let d = DType::parse(swapped).unwrap();
                assert!(!d.is_native() && !d.is_numeric());
                assert_eq!(d.typestr(), swapped);
            }
        }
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
            assert_eq!(DType::I16.newbyteorder(order), Ok(DType::I16.swapped()));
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
        let m8 = DType::parse("m8[s]").unwrap();
        let min = i128::from(i64::MIN);
        for (v, fits) in [
            (i64::MAX.into(), true),
            (1 << 63, false),
            (min, true),
            (min - 1, false),
            (1 << 100, false),
        ] {
            assert_eq!(m8.holds_int(v), fits, "{v}");
            let both = result_type(&[Operand::Array(m8), Operand::Int(v)]);
            assert_eq!(both, if fits { Ok(m8) } else { Err(Error::Overflow) });
        }
        assert!(!DType::parse("M8[s]").unwrap().holds_int(0));
    }
}
