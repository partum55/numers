//! One element of any dtype as a value of its own ([`Element`]), and the one place where dtypes
//! without numeric kernels leave the numeric code: each entry point of the library that cannot go
//! on with them calls a function here, which hands over to the family of the dtype.
//!
//! The families are [`crate::strings`] (`Str`, `Bytes`), [`crate::vstring`] (`VString`),
//! [`crate::datetime`] (`Datetime`, `Timedelta`) and [`crate::structured`] (`Struct`, `Opaque`).
//! Each has functions of the same names: `cast`, `promote`, `cast_safety`, `ufunc`, `reduce`,
//! `cumulate`, `ranks`, `words`. Of two dtypes the last in this order decides: float128, datetimes,
//! fixed-width strings, records, variable-width strings.

#![forbid(unsafe_code)]

use crate::array::ArrayMut;
use crate::dtype::{Casting, DType, Operand, can_cast, result_type};
use crate::error::{Error, Result};
use crate::kernels::shape::copy_into;
use crate::layout::{Order, broadcast_many, resolve_axis};
use crate::print::PrintOptions;
use crate::reduce::{ReduceOptions, Reduction};
use crate::sort::{SearchSide, SortKind, UniqueOptions, UniqueResult};
use crate::ufunc::{Done, Input, Ufunc};
use crate::vstring::VString;
use crate::{Array, INTP, Scalar, datetime, f128, float128, strings, structured, vstring};

/// One element of any dtype, owned. Numbers, datetimes and timedeltas are [`Scalar`]s, which stay
/// small enough to pass around; strings and records are not.
///
/// ```
/// use numers::{Array, DType, Element, Scalar};
///
/// let mut a = Array::from_strs(&["one", "two"], &[2])?;
/// assert_eq!(a.element(&[1])?, Element::Str("two".into()));
/// a.set_element(&[1], &Element::Scalar(Scalar::I64(2)))?;
/// assert_eq!(a.to_strings()?, ["one", "2"]);
/// # Ok::<(), numers::Error>(())
/// ```
#[derive(Clone, Debug)]
pub enum Element {
    Scalar(Scalar),
    Str(String),
    Float128(f128),
    /// A byte string without its padding.
    Bytes(Vec<u8>),
    /// A 0-d array of a structured or opaque dtype.
    Record(Array),
    /// The missing value of a `StringDType` with an `na_object`.
    Missing(VString),
}

impl PartialEq for Element {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Element::Scalar(a), Element::Scalar(b)) => a == b,
            (Element::Missing(a), Element::Missing(b)) => a == b,
            (Element::Str(a), Element::Str(b)) => a == b,
            (Element::Float128(a), Element::Float128(b)) => a == b,
            (Element::Bytes(a), Element::Bytes(b)) => a == b,
            (Element::Record(a), Element::Record(b)) => {
                a.dtype() == b.dtype()
                    && match (structured::field_values(a), structured::field_values(b)) {
                        // Field by field: the padding of records says nothing.
                        (Ok(x), Ok(y)) => x.iter().zip(&y).all(|(x, y)| same_elements(x, y)),
                        _ => a.try_element_bytes().ok() == b.try_element_bytes().ok(),
                    }
            }
            _ => false,
        }
    }
}

fn same_elements(a: &Array, b: &Array) -> bool {
    let all = |x: &Array| -> Option<Vec<Element>> {
        let flat = x.ravel(Order::C).ok()?;
        (0..flat.len()).map(|i| flat.element(&[i]).ok()).collect()
    };
    matches!((all(a), all(b)), (Some(x), Some(y)) if x == y)
}

impl From<Scalar> for Element {
    fn from(s: Scalar) -> Self {
        Element::Scalar(s)
    }
}

impl Element {
    /// The dtype that holds it exactly; an empty string has the width 1, as in NumPy's arrays.
    pub fn dtype(&self) -> DType {
        let width = |n: usize| u32::try_from(n.max(1)).unwrap_or(u32::MAX);
        match self {
            Element::Scalar(s) => s.dtype(),
            Element::Float128(_) => DType::F128,
            Element::Str(s) => DType::Str(width(s.chars().count())),
            Element::Bytes(b) => DType::Bytes(width(b.len())),
            Element::Record(r) => r.dtype(),
            Element::Missing(spec) => DType::VString(*spec),
        }
    }

    /// Appends the bytes of an element of dtype `to` with this value, by NumPy's rules for
    /// `a[i] = value`: strings are cut to the width, ISO dates read, numbers written as text.
    pub fn write(&self, to: DType, out: &mut Vec<u8>) -> Result<()> {
        match to {
            DType::Swapped(_) => {
                let at = out.len();
                self.write(to.native(), out)?;
                crate::byteorder::swap_bytes(to, &mut out[at..]);
                Ok(())
            }
            DType::Struct(_) | DType::Opaque { .. } => structured::write(self, to, out),
            DType::F128 => float128::write(self, out),
            DType::Str(_) | DType::Bytes(_) => strings::write(self, to, out),
            // The bytes of its elements mean nothing without the array that has the strings.
            DType::VString(_) => Err(Error::NotYet {
                op: "the bytes of an element",
                dtype: to,
            }),
            DType::Datetime(_) | DType::Timedelta(_) => {
                out.extend(datetime::from_element(self, to)?.to_ne_bytes());
                Ok(())
            }
            _ => match self {
                Element::Scalar(s) => {
                    let one = Array::from_scalar(s.cast_unsafe(to)?)?;
                    out.extend_from_slice(one.element_bytes()[0]);
                    Ok(())
                }
                Element::Str(s) => Element::Scalar(strings::number(s, to)?).write(to, out),
                Element::Bytes(b) => {
                    Element::Scalar(strings::number(&strings::ascii(b)?, to)?).write(to, out)
                }
                Element::Float128(x) => {
                    let one = Array::from_vec(vec![*x], &[])?.astype(to)?;
                    out.extend_from_slice(one.element_bytes()[0]);
                    Ok(())
                }
                Element::Record(r) => Err(Error::NotYet {
                    op: "numbers made of records",
                    dtype: r.dtype(),
                }),
                Element::Missing(spec) => {
                    Element::Scalar(strings::number(&spec.na_text(), to)?).write(to, out)
                }
            },
        }
    }

    /// `self` as a new 0-d array of dtype `to`.
    pub fn to_array(&self, to: DType) -> Result<Array> {
        let to = to.allocated();
        if let DType::VString(spec) = to {
            return vstring::scalar_array(self, spec);
        }
        if let Element::Missing(spec) = self {
            return Element::Str(spec.na_text().to_string()).to_array(to);
        }
        let mut bytes = Vec::with_capacity(to.size());
        self.write(to, &mut bytes)?;
        Array::from_bytes(to, &[], &bytes)
    }

    /// NumPy's `str()` of the scalar: `2.5`, `2020-01-01`, `b'ab'`, `(1, 2.5, 'ab')`.
    pub fn text(&self) -> Result<String> {
        match self {
            Element::Scalar(s) => Ok(strings::scalar_text(*s)),
            Element::Str(s) => Ok(s.clone()),
            Element::Float128(x) => Ok(float128::text(*x)),
            Element::Bytes(b) => Ok(strings::quote_bytes(b)),
            Element::Record(r) => structured::text(r),
            Element::Missing(spec) => Ok(spec.na_text().to_string()),
        }
    }
}

impl Array {
    /// The element at `index`, of any dtype.
    pub fn element(&self, index: &[usize]) -> Result<Element> {
        let view = self.view(self.layout().offset_of(index)?, &[], &[])?;
        Ok(match self.dtype() {
            DType::Swapped(_) => view.to_native()?.element(&[])?,
            DType::Str(_) => Element::Str(strings::decode(view.element_bytes()[0])?),
            DType::VString(spec) => match vstring::values(&view)?.pop().flatten() {
                Some(s) => Element::Str(s.to_string()),
                None => Element::Missing(spec),
            },
            DType::Bytes(_) => Element::Bytes(strings::trimmed(view.element_bytes()[0]).to_vec()),
            DType::Struct(_) | DType::Opaque { .. } => Element::Record(view.try_copy(Order::C)?),
            DType::F128 => Element::Float128(float128::values(&view)?[0]),
            _ => Element::Scalar(view.get_scalar(&[])?),
        })
    }

    /// Writes `value` at `index`, converted as [`Element::write`] does.
    pub fn set_element(&mut self, index: &[usize], value: &Element) -> Result<()> {
        self.writer()?.set_element(index, value)
    }

    pub(crate) fn write_element(&self, index: &[usize], value: &Element) -> Result<()> {
        let view = self.view(self.layout().offset_of(index)?, &[], &[])?;
        copy_into(&value.to_array(self.dtype())?, &view)
    }

    /// An array of any dtype with `value` everywhere, converted as [`Element::write`] does.
    pub fn filled(dtype: DType, shape: &[usize], value: &Element, order: Order) -> Result<Array> {
        let one = value.to_array(dtype)?;
        let out = Array::zeros(dtype, shape, order)?;
        copy_into(&one.broadcast_to(shape)?, &out)?;
        Ok(out)
    }
}

/// The family that decides for `dtypes`, as the one dtype of them to dispatch on.
fn leader(dtypes: impl IntoIterator<Item = DType>) -> DType {
    let rank = |d: &DType| match d {
        DType::VString(_) => 5,
        DType::Struct(_) | DType::Opaque { .. } => 4,
        DType::Str(_) | DType::Bytes(_) => 3,
        DType::Datetime(_) | DType::Timedelta(_) => 2,
        DType::F128 => 1,
        _ => 0,
    };
    dtypes.into_iter().max_by_key(rank).unwrap_or(DType::F64)
}

/// Calls the function of the family that decides for these dtypes.
macro_rules! family {
    ($dtypes:expr, $f:ident($($arg:expr),*)) => {
        match leader($dtypes) {
            DType::Struct(_) | DType::Opaque { .. } => structured::$f($($arg),*),
            DType::Str(_) | DType::Bytes(_) => strings::$f($($arg),*),
            DType::F128 => float128::$f($($arg),*),
            DType::VString(_) => vstring::$f($($arg),*),
            _ => datetime::$f($($arg),*),
        }
    };
}

/// `src` cast to `to` (as `casting="unsafe"`), where one of the two dtypes is not numeric.
pub(crate) fn cast(src: &Array, to: DType) -> Result<Array> {
    if src.dtype() == to {
        return Ok(src.clone());
    }
    if !(src.dtype().is_native() && to.is_native()) {
        let out = src.to_native()?.astype(to.native())?;
        return out.in_order_of(to);
    }
    if quad([src.dtype(), to]) {
        return float128::cast(src, to);
    }
    family!([src.dtype(), to], cast(src, to))
}

/// `promote_types` where one of the two dtypes is not numeric.
pub(crate) fn promote(a: DType, b: DType) -> Result<DType> {
    let found = match quad([a, b]) {
        true => float128::promote(a, b),
        false => family!([a, b], promote(a, b)),
    };
    found?.ok_or_else(|| {
        Error::Promotion(format!(
            "The DTypes {a} and {b} do not have a common DType."
        ))
    })
}

/// The least strict rule under which `from` casts to `to`; `None` if not even `unsafe` does.
pub(crate) fn cast_safety(from: DType, to: DType) -> Option<Casting> {
    if from.is_numeric() && to.is_numeric() {
        let rules = [
            Casting::No,
            Casting::Safe,
            Casting::SameKind,
            Casting::Unsafe,
        ];
        return rules.into_iter().find(|&r| can_cast(from, to, r));
    }
    if quad([from, to]) {
        return Some(float128::cast_safety(from, to));
    }
    match leader([from, to]) {
        DType::Struct(_) | DType::Opaque { .. } => structured::cast_safety(from, to),
        DType::Str(_) | DType::Bytes(_) => Some(strings::cast_safety(from, to)),
        DType::VString(_) => Some(vstring::cast_safety(from, to)),
        _ => Some(datetime::cast_safety(from, to)),
    }
}

/// Whether one of two dtypes is `float128` and the other has no fields or variable-width strings,
/// which decide their own.
fn quad(dtypes: [DType; 2]) -> bool {
    dtypes.contains(&DType::F128)
        && !matches!(
            leader(dtypes),
            DType::Struct(_) | DType::Opaque { .. } | DType::VString(_)
        )
}

fn input_dtype(a: &Input) -> Option<DType> {
    match a {
        Input::Array(a) => Some(a.dtype()),
        Input::Scalar(s) => Some(s.dtype()),
        _ => None,
    }
}

/// The error of `op` if one of `dtypes` (those of `dtype=`, `out=` and further operands) is not
/// numeric: entry points with numeric loops check them once.
pub(crate) fn numbers_only(
    op: &'static str,
    dtypes: impl IntoIterator<Item = Option<DType>>,
) -> Result<()> {
    dtypes.into_iter().flatten().try_for_each(|d| d.numeric(op))
}

/// The dtype of an operand that has one.
pub(crate) fn dtype_of(a: Option<Input>) -> Option<DType> {
    a.as_ref().and_then(input_dtype)
}

/// Whether a ufunc on `args` in `dtype` belongs to a family and not to the numeric loops.
pub fn is_foreign(args: &[Input], dtype: Option<DType>) -> bool {
    args.iter()
        .filter_map(input_dtype)
        .chain(dtype)
        .any(|d| !d.is_numeric())
}

/// `op` on operands for which [`is_foreign`] holds, with the keywords of a ufunc call.
pub(crate) fn ufunc(
    op: Ufunc,
    args: &[Input],
    dtype: Option<DType>,
    out: Option<&Array>,
    mask: Option<&Array>,
    casting: Casting,
) -> Result<Done> {
    let dtypes = args.iter().filter_map(input_dtype).chain(dtype);
    let r = match (op, out, args) {
        (Ufunc::Multiply, Some(o), [Input::Array(a), n]) if a.dtype().is_text() => {
            strings::multiply_into_out(a, n, o)?
        }
        (Ufunc::Multiply, Some(o), [n, Input::Array(a)]) if a.dtype().is_text() => {
            strings::multiply_into_out(a, n, o)?
        }
        _ => family!(dtypes, ufunc(op, args, dtype))?,
    };
    let array = match (out, mask) {
        (None, None) => r,
        (out, mask) => {
            let shape = match (out, mask) {
                (Some(o), _) => o.shape().to_vec(),
                (None, Some(m)) => broadcast_many(&[r.shape(), m.shape()])?.to_vec(),
                (None, None) => r.shape().to_vec(),
            };
            let o = match out {
                Some(o) => o.clone(),
                None => Array::zeros(r.dtype(), &shape, Order::C)?,
            };
            crate::manip::copyto(ArrayMut::alias(&o), &r, casting, mask)?;
            o
        }
    };
    Ok(Done {
        array,
        failed: false,
    })
}

/// NumPy's `TypeError` for a ufunc that has no loop for the dtypes of its operands.
pub(crate) fn no_loop(name: &str) -> Error {
    Error::Type(format!(
        "ufunc '{name}' not supported for the input types, and the inputs could not be safely \
         coerced to any supported types according to the casting rule ''safe''"
    ))
}

/// The error of an `op` that a family does not have.
pub(crate) fn no_ufunc(op: Ufunc, args: &[Input]) -> Result<Array> {
    let name = op.name().to_str().unwrap_or("this ufunc");
    let dtype = leader(args.iter().filter_map(input_dtype));
    Err(match dtype {
        // NumPy has no loops for records and void either.
        DType::Struct(_) | DType::Opaque { .. } => no_loop(name),
        _ => Error::NotYet { op: name, dtype },
    })
}

/// `what` over `axes` of an array that is not numeric.
pub(crate) fn reduce(
    a: &Array,
    what: Reduction,
    axes: Option<&[isize]>,
    opts: ReduceOptions<'_>,
) -> Result<Array> {
    family!([a.dtype()], reduce(a, what, axes, opts))
}

/// The error of a reduction that a family does not have yet.
pub(crate) fn no_reduction(a: &Array, what: Reduction) -> Result<Array> {
    let op = match what {
        Reduction::Sum => "sum",
        Reduction::Prod => "prod",
        Reduction::Max | Reduction::Fmax => "max",
        Reduction::Min | Reduction::Fmin => "min",
        Reduction::Mean => "mean",
        Reduction::Var => "var",
        Reduction::Std => "std",
        Reduction::Any => "any",
        Reduction::All => "all",
        Reduction::Argmax => "argmax",
        Reduction::Argmin => "argmin",
        _ => "this reduction",
    };
    Err(Error::NotYet {
        op,
        dtype: a.dtype(),
    })
}

/// The running sum of an array that is not numeric. `opts` has its `dtype` and `out`.
pub(crate) fn cumulate(a: &Array, axis: Option<isize>, opts: ReduceOptions<'_>) -> Result<Array> {
    family!([a.dtype()], cumulate(a, axis, opts))
}

/// For each of `arrays`, cast to their common dtype, an array of numbers that compare as the
/// elements do.
pub(crate) fn ranks(arrays: &[&Array]) -> Result<Vec<Array>> {
    let mut common = arrays[0].dtype();
    for a in &arrays[1..] {
        common = crate::promote_types(common, a.dtype())?;
    }
    let cast = arrays
        .iter()
        .map(|a| a.astype(common))
        .collect::<Result<Vec<_>>>()?;
    let cast: Vec<&Array> = cast.iter().collect();
    family!([common], ranks(&cast))
}

/// The positions that sort `a`, which is not numeric, along `axis`.
pub(crate) fn argsort(
    a: &Array,
    axis: Option<isize>,
    kind: SortKind,
    descending: bool,
) -> Result<Array> {
    if descending && a.dtype() == DType::F128 {
        // The least of the negated numbers first, and NaN last all the same.
        let turned = float128::ufunc(Ufunc::Negative, &[Input::Array(a)], None)?;
        return argsort(&turned, axis, kind, false);
    }
    let rank = ranks(&[a])?.remove(0);
    if descending && a.dtype().is_time() {
        // NaT, the greatest rank, stays last when the others turn around.
        let flat = rank.ravel(Order::C)?.to_vec::<u64>();
        let turned = flat
            .ok_or(Error::InvalidValue)?
            .into_iter()
            .map(|r| match r {
                u64::MAX => r,
                r => u64::MAX - 1 - r,
            });
        let turned = Array::from_vec(turned.collect::<Vec<_>>(), a.shape())?;
        crate::sort::argsort(&turned, axis, kind)
    } else if descending {
        crate::sort::argsort_descending(&rank, axis, kind)
    } else {
        crate::sort::argsort(&rank, axis, kind)
    }
}

/// Sorts `a`, which is not numeric, in place.
pub(crate) fn sort_in_place(
    a: &Array,
    axis: isize,
    kind: SortKind,
    descending: bool,
) -> Result<()> {
    if !a.is_writeable() {
        return Err(Error::ReadOnly);
    }
    let axis = resolve_axis(axis, a.ndim())? as isize;
    if a.itemsize() == 0 {
        return Ok(()); // strings of no width, all equal
    }
    let order = argsort(a, Some(axis), kind, descending)?;
    copy_into(&crate::manip::take_along_axis(a, &order, Some(axis))?, a)
}

/// `searchsorted` in the 1-d `a`, already in order, where one of the arrays is not numeric.
pub(crate) fn searchsorted(a: &Array, v: &Array, side: SearchSide) -> Result<Array> {
    let r = ranks(&[a, v])?;
    crate::sort::searchsorted(&r[0], &r[1], side)
}

/// `unique` of an array that is not numeric.
pub(crate) fn unique(a: &Array, opts: UniqueOptions) -> Result<UniqueResult> {
    let rank = ranks(&[a])?.remove(0);
    let found = crate::sort::unique_with(
        &rank,
        UniqueOptions {
            index: true,
            ..opts
        },
    )?;
    let first = found.indices.ok_or(Error::InvalidValue)?;
    let axis = opts.axis.filter(|_| a.ndim() > 1);
    let found = UniqueResult {
        values: a.take(&first, axis)?,
        indices: opts.index.then_some(first),
        ..found
    };
    if !opts.equal_nan && axis.is_none() {
        match a.dtype() {
            DType::Timedelta(_) => return crate::datetime::nat_apart(a, found),
            DType::VString(_) => return nan_apart(a, found, &crate::vstring::missing(a)?),
            _ => {}
        }
    }
    Ok(found)
}

/// `found` with each of the missing elements of `a`, which are at `at`, in an entry of its own and
/// not all in the last one.
pub(crate) fn nan_apart(a: &Array, found: UniqueResult, at: &[i64]) -> Result<UniqueResult> {
    if at.len() < 2 {
        return Ok(found);
    }
    let ints = |x: &Array| -> Result<Vec<i64>> {
        x.astype(DType::I64)?.to_vec().ok_or(Error::InvalidValue)
    };
    let last = found.values.len() - 1;
    let of = |v: Vec<i64>, like: &Array| {
        let shape = [v.len()];
        Array::from_vec(v, &shape)?.astype(like.dtype())
    };
    // `x` without its last entry, then `more`.
    let swap = |x: Array, more: &[i64]| {
        let mut v = ints(&x)?;
        v.truncate(last);
        v.extend_from_slice(more);
        of(v, &x)
    };
    let indices = Array::from_vec(at.to_vec(), &[at.len()])?;
    let missing = a.ravel(Order::C)?.take(&indices, None)?;
    let others = found.values.slice(0, 0, 1, last)?;
    let inverse = |x: Array| {
        let mut v = ints(&x)?;
        for (j, &i) in at.iter().enumerate() {
            v[i as usize] = (last + j) as i64;
        }
        Array::from_vec(v, x.shape())?.astype(x.dtype())
    };
    Ok(UniqueResult {
        values: crate::shape::join(
            &[&others, &missing],
            crate::shape::JoinMode::Concatenate(Some(0)),
        )?,
        indices: found.indices.map(|x| swap(x, at)).transpose()?,
        counts: found
            .counts
            .map(|x| swap(x, &vec![1; at.len()]))
            .transpose()?,
        inverse: found.inverse.map(inverse).transpose()?,
    })
}

/// `numpy.where(cond, x, y)` where `x` or `y` is not numeric.
pub(crate) fn where_select(cond: &Array, x: Input, y: Input) -> Result<Array> {
    let weak = |i: &Input| match *i {
        Input::Array(a) => Operand::Array(a.dtype()),
        Input::Scalar(s) => Operand::Array(s.dtype()),
        Input::Int(v) => Operand::Int(v.into()),
        Input::Float(v) => Operand::Float(v),
        Input::Complex(_) => Operand::Complex,
    };
    let dtype = result_type(&[weak(&x), weak(&y)])?;
    let array = |i: Input| match i {
        Input::Array(a) => a.astype(dtype),
        Input::Scalar(s) => Element::Scalar(s).to_array(dtype),
        Input::Int(v) => Element::Scalar(Scalar::I64(v)).to_array(dtype),
        _ => Err(Error::InvalidValue), // refused by `result_type`
    };
    let (x, y) = (array(x)?.with_width()?, array(y)?.with_width()?);
    let shape = broadcast_many(&[cond.shape(), x.shape(), y.shape()])?;
    let cond = cond.astype(DType::Bool)?.broadcast_to(&shape)?;
    let out = y.broadcast_to(&shape)?.try_copy(Order::C)?;
    crate::manip::copyto(ArrayMut::alias(&out), &x, Casting::No, Some(&cond))?;
    Ok(out)
}

/// The elements of `a`, of any dtype, as `numpy.array2string` writes them, in row-major order.
pub(crate) fn words(a: &Array, o: &PrintOptions) -> Result<Vec<String>> {
    if a.is_empty() {
        return Ok(Vec::new());
    }
    let flat = a.ravel(Order::C)?;
    if a.dtype().is_numeric() {
        return Ok(crate::print::flat_words(&flat, o));
    }
    family!([a.dtype()], words(&flat, o))
}

/// Whether [`crate::array_repr`] and the like can print `a`: an error for strings that are no
/// Unicode, and for datetimes without a unit, which NumPy cannot print either.
pub fn printable(a: &Array) -> Result<()> {
    crate::print::check_size(a, &crate::print::get_printoptions())?;
    // Numbers and times with a unit always print, so no copy of a huge array is made for them.
    let d = a.dtype().native();
    if d.is_numeric() || d.is_time() && !matches!(d, DType::Datetime(u) if u.is_generic()) {
        return Ok(());
    }
    let a = &a.to_native()?;
    if a.dtype().is_time() {
        return datetime::printable(a);
    }
    words(a, &PrintOptions::default()).map(drop)
}

/// Writes elements of `values` into `a`, of any dtype: the one at the flat C-order position
/// `from[k]` goes to the position `to[k]`, in order. Both have one dtype and share no memory.
pub(crate) fn put_at(a: &Array, to: &[usize], values: &Array, from: Vec<usize>) -> Result<()> {
    if to.is_empty() {
        return Ok(());
    }
    let n = from.len();
    let from = Array::from_vec(from.into_iter().map(|i| i as i64).collect(), &[n])?;
    let picked = values.take(&from.astype(INTP)?, None)?;
    let key = crate::manip::unravel_positions(to, a.shape())
        .into_iter()
        .map(|c| {
            let c: Vec<i64> = c.into_iter().map(|i| i as i64).collect();
            Ok(crate::index::IndexItem::IntArray(Array::from_vec(c, &[n])?))
        })
        .collect::<Result<Vec<_>>>()?;
    if key.is_empty() {
        // 0-d: the last value stays.
        return copy_into(
            &picked
                .slice(0, n - 1, 1, 1)?
                .reshape(&[])
                .ok_or(Error::InvalidValue)?,
            a,
        );
    }
    a.assign_key(&key, crate::index::IndexValue::Array(&picked))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elements_of_every_family() {
        let mut s = Array::from_strs(&["ab", "c"], &[2]).unwrap();
        s.set_element(&[0], &Element::Str("xyz".into())).unwrap();
        assert_eq!(s.to_strings().unwrap(), ["xy", "c"]);
        assert_eq!(s.element(&[1]).unwrap().dtype(), DType::Str(1));

        let d = DType::parse("M8[D]").unwrap();
        let mut t = Array::zeros(d, &[2], Order::C).unwrap();
        t.set_element(&[1], &Element::Str("1970-01-03".into()))
            .unwrap();
        assert_eq!(t.element(&[1]).unwrap().text().unwrap(), "1970-01-03");
        assert!(
            t.set_element(&[1], &Element::Scalar(Scalar::F64(1.5)))
                .is_err()
        );

        let r = DType::parse("i4,(2,)f4,S2").unwrap();
        let mut r = Array::filled(r, &[2], &Element::Scalar(Scalar::I64(3)), Order::C).unwrap();
        assert_eq!(
            r.element(&[0]).unwrap().text().unwrap(),
            "(3, [3.0, 3.0], b'3')"
        );
        assert_eq!(r.element(&[0]).unwrap(), r.element(&[1]).unwrap());
        r.set_element(&[1], &Element::Scalar(Scalar::I64(4)))
            .unwrap();
        assert_ne!(r.element(&[0]).unwrap(), r.element(&[1]).unwrap());
        assert!(
            r.set_element(&[2], &Element::Scalar(Scalar::I64(4)))
                .is_err()
        );
    }

    #[test]
    fn numbers_go_through_the_same_door() {
        let mut a = Array::from_vec(vec![1i32, 2], &[2]).unwrap();
        a.set_element(&[0], &Element::Scalar(Scalar::F64(7.9)))
            .unwrap();
        assert_eq!(a.to_vec::<i32>(), Some(vec![7, 2]));
        a.set_element(&[0], &Element::Str(" 1_0 ".into())).unwrap();
        assert_eq!(a.to_vec::<i32>(), Some(vec![10, 2]));
        assert!(a.set_element(&[0], &Element::Str("x".into())).is_err());
    }
}
