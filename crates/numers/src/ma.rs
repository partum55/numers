//! Masked arrays (`numpy.ma`): an [`Array`] of data with a boolean mask, where `true` marks a
//! missing element. Ufuncs propagate the masks and mask results out of their domain (`log` of a
//! negative number, division by zero), reductions skip masked elements, and a result where every
//! element is masked is masked itself.
//!
//! ```
//! use numers::ma::{MaskedArray, Operand};
//! use numers::reduce::{ReduceOptions, Reduction};
//! use numers::ufunc::Ufunc;
//! use numers::{Array, DType};
//!
//! let x = MaskedArray::new(
//!     Array::from_vec(vec![1.0, -1.0, 4.0], &[3])?,
//!     Some(Array::from_vec(vec![0u8, 0, 1], &[3])?),
//! )?;
//! let r = MaskedArray::unary(Ufunc::Sqrt, x.operand())?;
//! assert_eq!(r.mask_array()?.astype(DType::U8)?.to_vec::<u8>(), Some(vec![0, 1, 1]));
//! let s = x.reduce(Reduction::Sum, None, ReduceOptions::default())?;
//! assert_eq!(s.data.to_vec::<f64>(), Some(vec![0.0]));
//! # Ok::<(), numers::Error>(())
//! ```

#![forbid(unsafe_code)]

use crate::array::ArrayMut;
use crate::dtype::{Casting, DType, can_cast};
use crate::element::Element;
use crate::err_state::{ErrAction, ErrState, with_errstate};
use crate::error::{Error, Result};
use crate::index::{IndexItem, IndexOutput, IndexValue, take_with};
use crate::layout::{Order, broadcast_shapes};
use crate::manip::{self, copyto, take_along_axis};
use crate::math_fn::{self, ConvolveMode, Spacing};
use crate::reduce::{NanOp, ReduceOptions, Reduction, reduce_with};
use crate::shape::{JoinMode, join};
use crate::sort::SortKind;
use crate::structured::{self, StructLayout};
use crate::ufunc::{Input, Ufunc, call_inputs};
use crate::{Array, CopyOrder, IndexMode, Scalar};

/// Data with a mask. `mask` is `None` for NumPy's `nomask`: no element is masked.
#[derive(Clone, Debug)]
pub struct MaskedArray {
    pub data: Array,
    /// A `bool` array of the shape of `data`, or `None`.
    pub mask: Option<Array>,
    /// The value [`MaskedArray::filled`] puts in place of masked elements; `None` for the
    /// default of the dtype ([`default_fill_value`]).
    pub fill_value: Option<Element>,
    /// A hard mask stays as it is when values are assigned to masked elements.
    pub hard_mask: bool,
}

/// An operand of a masked ufunc: its data (an array or a number) and its mask.
#[derive(Clone, Copy, Debug)]
pub struct Operand<'a> {
    pub data: Input<'a>,
    pub mask: Option<&'a Array>,
}

impl<'a> From<Input<'a>> for Operand<'a> {
    fn from(data: Input<'a>) -> Self {
        Operand { data, mask: None }
    }
}

/// Runs `f` with all floating-point errors ignored: masked ufuncs mask what would raise them.
fn quiet<R>(f: impl FnOnce() -> R) -> R {
    let ignore = ErrAction::Ignore;
    with_errstate(
        ErrState {
            divide: ignore,
            over: ignore,
            under: ignore,
            invalid: ignore,
        },
        f,
    )
}

/// The error of a ufunc that has no loop for its operands, as NumPy's `TypeError`.
fn no_loop(op: Ufunc, args: &[Input<'_>], e: Error) -> Error {
    if !matches!(e, Error::InvalidValue) || op.types_inputs(args).is_some() {
        return e;
    }
    Error::Type(format!(
        "ufunc '{}' not supported for the input types, and the inputs could not be safely \
         coerced to any supported types according to the casting rule ''safe''",
        op.name().to_str().unwrap_or("?")
    ))
}

fn uf(op: Ufunc, args: &[Input<'_>]) -> Result<Array> {
    if !args.iter().any(|a| matches!(a, Input::Array(_))) {
        // Numbers alone: the first as a 0-d array, so the result is one too.
        let first = input_array(args[0])?;
        let mut all = vec![Input::Array(&first)];
        all.extend_from_slice(&args[1..]);
        return uf(op, &all);
    }
    let done = quiet(|| call_inputs(op, args, None, None, Casting::SameKind))
        .map_err(|e| no_loop(op, args, e))?;
    if done.failed && op == Ufunc::Power {
        return Err(Error::Value(
            "Integers to negative integer powers are not allowed.".into(),
        ));
    }
    Ok(done.array)
}

/// The dtype of the mask of an array of `dtype` (`numpy.ma.make_mask_descr`): `bool`, and for
/// records a `bool` in place of every element of every field.
///
/// ```
/// use numers::{DType, ma::mask_dtype};
///
/// let d = mask_dtype(DType::parse("i4,(2,)f8")?)?;
/// assert_eq!(d.to_string(), "[('f0', '?'), ('f1', '?', (2,))]");
/// # Ok::<(), numers::Error>(())
/// ```
pub fn mask_dtype(dtype: DType) -> Result<DType> {
    let Some(layout) = dtype.fields() else {
        return Ok(DType::Bool);
    };
    let mut fields = layout.fields().to_vec();
    for f in &mut fields {
        f.dtype = mask_dtype(f.dtype)?;
    }
    StructLayout::packed(fields, false)
}

/// A mask as plain `bool`s: that of records gets a last axis with one for every element.
fn bits(mask: &Array) -> Result<Array> {
    if mask.dtype().fields().is_none() {
        return Ok(mask.clone());
    }
    if let Some(b) = structured::unstructured_view(mask)? {
        return Ok(b);
    }
    let mut shape = mask.shape().to_vec();
    shape.push(mask.itemsize());
    Array::zeros(DType::Bool, &shape, Order::C)
}

/// The mask of `dtype` with these [`bits`].
fn from_bits(b: Array, dtype: DType) -> Result<Array> {
    if dtype.fields().is_none() {
        return Ok(b);
    }
    let shape = &b.shape()[..b.ndim() - 1];
    if b.is_empty() {
        return Array::zeros(dtype, shape, Order::C);
    }
    crate::shape::reshape(
        &b.try_copy(Order::C)?.view_as(dtype)?,
        shape,
        Order::C,
        None,
    )
}

fn or(a: &Array, b: &Array) -> Result<Array> {
    let records = [a, b].into_iter().find(|m| m.dtype().fields().is_some());
    if let Some(d) = records.map(Array::dtype) {
        let (a, b) = (bits(&a.astype(d)?)?, bits(&b.astype(d)?)?);
        return from_bits(uf(Ufunc::LogicalOr, &[(&a).into(), (&b).into()])?, d);
    }
    uf(Ufunc::LogicalOr, &[a.into(), b.into()])
}

fn not(a: &Array) -> Result<Array> {
    from_bits(
        uf(Ufunc::LogicalNot, &[(&bits(a)?).into()])?.astype(DType::Bool)?,
        a.dtype(),
    )
}

fn any(a: &Array) -> Result<bool> {
    Ok(
        crate::reduce::reduce(&bits(a)?, Reduction::Any, None, false, 0)?
            .get_scalar(&[])?
            .to_bool(),
    )
}

/// Which elements are masked as a whole: records where every field is (`MaskedArray.recordmask`).
pub fn record_mask(mask: &Array) -> Result<Array> {
    if mask.dtype().fields().is_none() {
        return Ok(mask.clone());
    }
    crate::reduce::reduce(&bits(mask)?, Reduction::All, Some(&[-1]), false, 0)
}

/// `x` as an array: a number as a 0-d array of its default dtype.
fn input_array(x: Input<'_>) -> Result<Array> {
    match x {
        Input::Array(a) => Ok(a.clone()),
        Input::Scalar(s) => Array::from_scalar(s),
        Input::Int(v) => Array::from_scalar(Scalar::I64(v)),
        Input::Float(v) => Array::from_scalar(Scalar::F64(v)),
        Input::Complex(v) => Array::from_scalar(Scalar::C128(v)),
    }
}

fn input_shape<'a>(x: &Input<'a>) -> &'a [usize] {
    match x {
        Input::Array(a) => a.shape(),
        _ => &[],
    }
}

fn false_mask(shape: &[usize]) -> Result<Array> {
    Array::zeros(DType::Bool, shape, Order::C)
}

/// The mask of an array of `dtype` and `shape`: `mask` cast to [`mask_dtype`], reshaped if it has
/// as many elements, or broadcast if it has one.
fn fit_mask(mask: &Array, dtype: DType, shape: &[usize]) -> Result<Array> {
    let to = mask_dtype(dtype)?;
    if mask.dtype().fields().is_some() && to == DType::Bool {
        return Err(Error::Type(format!("cannot cast {} to bool", mask.dtype())));
    }
    let m = mask.astype(to)?;
    if m.shape() == shape {
        return Ok(m);
    }
    let n: usize = shape.iter().product();
    if m.len() == n {
        return crate::shape::reshape(&m, shape, Order::C, None);
    }
    if m.len() == 1 {
        return m
            .reshape(&[])
            .unwrap_or(m)
            .broadcast_to(shape)?
            .try_copy(Order::C);
    }
    Err(Error::Value(format!(
        "Mask and data not compatible: data size is {n}, mask size is {}.",
        m.len()
    )))
}

/// `m1 | m2` of two masks, `None` when both are `None` (`numpy.ma.mask_or`).
pub fn mask_or(m1: Option<&Array>, m2: Option<&Array>) -> Result<Option<Array>> {
    Ok(match (m1, m2) {
        (None, None) => None,
        (Some(m), None) | (None, Some(m)) => {
            Some(m.astype(mask_dtype(m.dtype())?)?.try_copy(Order::C)?)
        }
        (Some(a), Some(b)) => Some(or(a, b)?),
    })
}

/// `m` as a mask (`numpy.ma.make_mask`): cast to `bool`, and `None` if `shrink` and nothing is
/// masked. The mask of records keeps its fields, and is never `None`, as in NumPy.
pub fn make_mask(m: &Array, shrink: bool) -> Result<Option<Array>> {
    let m = m.astype(mask_dtype(m.dtype())?)?;
    if shrink && m.dtype() == DType::Bool && !any(&m)? {
        return Ok(None);
    }
    Ok(Some(m))
}

/// The value masked elements of `dtype` are filled with by default
/// (`numpy.ma.default_fill_value`): `True`, `999999`, `1e20`, `'N/A'`, `NaT`, and a record of these.
pub fn default_fill_value(dtype: DType) -> Result<Element> {
    Ok(match dtype {
        DType::Swapped(&d) => default_fill_value(d)?,
        DType::Bool => Element::Scalar(Scalar::Bool(true)),
        DType::Str(_) | DType::VString(_) => Element::Str("N/A".into()),
        DType::Bytes(_) => Element::Bytes(b"N/A".to_vec()),
        DType::Datetime(u) => Element::Scalar(Scalar::Datetime(i64::MIN, u)),
        DType::Timedelta(u) => Element::Scalar(Scalar::Timedelta(i64::MIN, u)),
        d if d.is_integer() => Element::Scalar(Scalar::I64(999_999)),
        d if d.is_float() || d == DType::F128 => Element::Scalar(Scalar::F64(1e20)),
        d if d.is_complex() => Element::Scalar(Scalar::C128(crate::Complex::new(1e20, 0.0))),
        d if d.fields().is_some() => Element::Record(record_of(d, &|f| {
            let e = default_fill_value(f)?;
            e.to_array(e.dtype())
        })?),
        d => Element::Record(Element::Bytes(b"???".to_vec()).to_array(d)?),
    })
}

/// A record of `dtype` with the value `f` gives for the dtype of every field; `f(dtype)` if it
/// has none.
fn record_of(dtype: DType, f: &dyn Fn(DType) -> Result<Array>) -> Result<Array> {
    let Some(layout) = dtype.fields() else {
        return f(dtype);
    };
    let out = Array::zeros(dtype, &[], Order::C)?;
    for field in layout.fields() {
        structured::set_field(
            ArrayMut::alias(&out),
            &field.name,
            &record_of(field.dtype, f)?,
        )?;
    }
    Ok(out)
}

/// The value `min` (`largest`) or `max` fills masked elements of `dtype` with, a 0-d array: that
/// of [`minimum_fill_value`] or [`maximum_fill_value`], or a record of them. Strings, which have
/// no extremes, give the default fill value.
pub fn extreme_fill_value(dtype: DType, largest: bool) -> Result<Array> {
    record_of(dtype, &|d| match d {
        DType::Str(_) | DType::Bytes(_) | DType::VString(_) => {
            let e = default_fill_value(d)?;
            e.to_array(e.dtype())
        }
        d if d.native() == DType::F128 => {
            Array::from_scalar(extreme_fill(DType::F64, largest)?)?.astype(DType::F128)
        }
        d => Array::from_scalar(extreme_fill(d, largest)?),
    })
}

/// The fill value given for records: one value for every field, or one for each of them (used in
/// turn if there are fewer).
#[derive(Clone, Debug)]
pub enum RecordFill {
    One(Element),
    Each(Vec<RecordFill>),
}

/// `fill` as a record of `dtype` (`numpy.ma.core._check_fill_value` for a structured dtype).
pub fn record_fill_value(fill: &RecordFill, dtype: DType) -> Result<Array> {
    match (dtype.fields(), fill) {
        (None, RecordFill::One(e)) => e.to_array(dtype),
        // The first of the values for the elements of a field with a shape, as in NumPy.
        (None, RecordFill::Each(v)) => match v.first() {
            Some(one) => record_fill_value(one, dtype),
            None => Err(Error::value("setting an array element with a sequence.")),
        },
        (Some(_), RecordFill::Each(v)) if v.is_empty() => Array::zeros(dtype, &[], Order::C),
        (Some(layout), _) => {
            let out = Array::zeros(dtype, &[], Order::C)?;
            for (i, f) in layout.fields().iter().enumerate() {
                let one = match fill {
                    RecordFill::Each(v) => &v[i % v.len()],
                    one => one,
                };
                structured::set_field(
                    ArrayMut::alias(&out),
                    &f.name,
                    &record_fill_value(one, f.dtype)?,
                )?;
            }
            Ok(out)
        }
    }
}

/// The smallest value of `dtype`, which `max` fills masked elements with
/// (`numpy.ma.maximum_fill_value`).
pub fn maximum_fill_value(dtype: DType) -> Result<Scalar> {
    extreme_fill(dtype, false)
}

/// The largest value of `dtype`, which `min` fills masked elements with
/// (`numpy.ma.minimum_fill_value`).
pub fn minimum_fill_value(dtype: DType) -> Result<Scalar> {
    extreme_fill(dtype, true)
}

fn extreme_fill(dtype: DType, largest: bool) -> Result<Scalar> {
    let inf = if largest {
        f64::INFINITY
    } else {
        f64::NEG_INFINITY
    };
    match dtype {
        DType::Swapped(&d) => extreme_fill(d, largest),
        DType::Bool => Ok(Scalar::Bool(largest)),
        d if d.is_integer() => {
            let i = d.iinfo()?;
            let v = if largest { i.max } else { i.min };
            if d.is_unsigned() {
                Scalar::U64(v as u64).cast_unsafe(d)
            } else {
                Scalar::I64(v as i64).cast_unsafe(d)
            }
        }
        d if d.is_float() => Scalar::F64(inf).cast_unsafe(d),
        d if d.is_complex() => Scalar::C128(crate::Complex::new(inf, inf)).cast_unsafe(d),
        // The counts next to NaT, which NumPy gives as integers too.
        DType::Datetime(_) | DType::Timedelta(_) => {
            Ok(Scalar::I64(if largest { i64::MAX } else { i64::MIN + 1 }))
        }
        d => Err(Error::Type(format!(
            "Unsuitable type {d} for calculating {}.",
            if largest { "minimum" } else { "maximum" }
        ))),
    }
}

/// Where the unary ufunc `op` is out of its domain for `x`, as NumPy's masked ufuncs see it.
fn unary_domain(op: Ufunc, x: Input<'_>) -> Result<Option<Array>> {
    use Ufunc::*;
    let cmp = |op: Ufunc, v: f64| uf(op, &[x, Input::Float(v)]);
    Ok(Some(match op {
        Sqrt => cmp(Less, 0.0)?,
        Log | Log2 | Log10 => cmp(LessEqual, 0.0)?,
        Arccosh => cmp(Less, 1.0)?,
        Arcsin | Arccos => or(&cmp(Less, -1.0)?, &cmp(Greater, 1.0)?)?,
        Arctanh => or(&cmp(Less, -1.0 + 1e-15)?, &cmp(Greater, 1.0 - 1e-15)?)?,
        Tan => {
            let c = uf(Absolute, &[uf(Cos, &[x])?.as_input()])?;
            uf(Less, &[(&c).into(), Input::Float(1e-35)])?
        }
        _ => return Ok(None),
    }))
}

/// Whether the binary ufunc `op` masks where it divides by about zero.
fn divides(op: Ufunc) -> bool {
    matches!(
        op,
        Ufunc::Divide | Ufunc::TrueDivide | Ufunc::FloorDivide | Ufunc::Remainder | Ufunc::Fmod
    )
}

/// NumPy's `_DomainSafeDivide`: `|a| * tiny >= |b|`.
fn safe_divide_domain(a: Input<'_>, b: Input<'_>) -> Result<Array> {
    let (aa, ab) = (uf(Ufunc::Absolute, &[a])?, uf(Ufunc::Absolute, &[b])?);
    let scaled = uf(
        Ufunc::Multiply,
        &[(&aa).into(), Input::Float(f64::MIN_POSITIVE)],
    )?;
    uf(Ufunc::GreaterEqual, &[(&scaled).into(), (&ab).into()])
}

/// Where the operands `args` of `op` are out of its domain, and what NumPy puts there when a plain
/// ufunc is called with a masked array; `None` for ufuncs that take any number.
pub fn domain(op: Ufunc, args: &[Input<'_>]) -> Result<Option<(Array, f64)>> {
    let outside = match *args {
        [x] => unary_domain(op, x)?,
        [a, b] if divides(op) => Some(safe_divide_domain(a, b)?),
        _ => None,
    };
    let fill = match op {
        Ufunc::Log | Ufunc::Log2 | Ufunc::Log10 | Ufunc::Arccosh => 1.0,
        op if divides(op) => 1.0,
        _ => 0.0,
    };
    Ok(outside.map(|d| (d, fill)))
}

trait AsInput {
    fn as_input(&self) -> Input<'_>;
}

impl AsInput for Array {
    fn as_input(&self) -> Input<'_> {
        Input::Array(self)
    }
}

/// Copies `src` into `dst` where `mask`, if it can: NumPy gives up quietly when it cannot.
fn put_back(dst: &Array, src: Input<'_>, mask: &Array) {
    if let Ok(src) = input_array(src) {
        let _ = copyto(ArrayMut::alias(dst), &src, Casting::Unsafe, Some(mask));
    }
}

/// Copies `fill` into `a` where `mask`, field by field for records.
fn fill_masked(a: &Array, mask: &Array, fill: &Array) -> Result<()> {
    let Some(layout) = a.dtype().fields() else {
        return copyto(ArrayMut::alias(a), fill, Casting::Unsafe, Some(mask));
    };
    let fill = fill.astype(a.dtype())?;
    for f in layout.fields() {
        let part = structured::field(a, &f.name)?;
        let (m, v) = (
            structured::field(mask, &f.name)?,
            structured::field(&fill, &f.name)?,
        );
        fill_masked(&part, &m, &v)?;
        if !part.shares_storage(a) {
            structured::set_field(ArrayMut::alias(a), &f.name, &part)?;
        }
    }
    Ok(())
}

impl MaskedArray {
    /// `data` with `mask`, which is cast to `bool` and fitted to the shape of `data`: reshaped if
    /// it has as many elements, broadcast if it has one.
    pub fn new(data: Array, mask: Option<Array>) -> Result<Self> {
        let mask = match mask {
            Some(m) => Some(fit_mask(&m, data.dtype(), data.shape())?),
            None => None,
        };
        Ok(MaskedArray {
            data,
            mask,
            fill_value: None,
            hard_mask: false,
        })
    }

    /// `data` with nothing masked.
    pub fn from_data(data: Array) -> Self {
        MaskedArray {
            data,
            mask: None,
            fill_value: None,
            hard_mask: false,
        }
    }

    fn with_mask(&self, data: Array, mask: Option<Array>) -> Self {
        MaskedArray {
            data,
            mask,
            fill_value: self.fill_value.clone(),
            hard_mask: self.hard_mask,
        }
    }

    /// This array as the operand of a masked ufunc.
    pub fn operand(&self) -> Operand<'_> {
        Operand {
            data: Input::Array(&self.data),
            mask: self.mask.as_ref(),
        }
    }

    pub fn shape(&self) -> &[usize] {
        self.data.shape()
    }

    /// The mask as a full `bool` array, `False` everywhere for `nomask`
    /// (`numpy.ma.getmaskarray`).
    pub fn mask_array(&self) -> Result<Array> {
        match &self.mask {
            Some(m) => Ok(m.clone()),
            None => Array::zeros(mask_dtype(self.data.dtype())?, self.shape(), Order::C),
        }
    }

    /// Whether any element is masked.
    pub fn is_masked(&self) -> Result<bool> {
        match &self.mask {
            Some(m) => any(m),
            None => Ok(false),
        }
    }

    /// The mask, `None` if nothing is masked (`MaskedArray.shrink_mask`); records keep theirs.
    pub fn shrink_mask(&mut self) -> Result<()> {
        if self.data.dtype().fields().is_none() && !self.is_masked()? {
            self.mask = None;
        }
        Ok(())
    }

    /// The fill value: the one set, or the default of the dtype.
    pub fn fill_value(&self) -> Result<Element> {
        match &self.fill_value {
            Some(v) => Ok(v.clone()),
            None => default_fill_value(self.data.dtype()),
        }
    }

    /// The data with masked elements replaced by `value`, or by the fill value
    /// (`MaskedArray.filled`). The data itself when nothing is masked.
    pub fn filled(&self, value: Option<&Element>) -> Result<Array> {
        if !self.is_masked()? {
            return Ok(self.data.clone());
        }
        let fill = match value {
            Some(v) => v.clone(),
            None => self.fill_value()?,
        };
        self.filled_with(&fill.to_array(self.data.dtype())?)
    }

    /// [`filled`](Self::filled) with the elements of `fill`, broadcast over the array.
    pub fn filled_with(&self, fill: &Array) -> Result<Array> {
        let Some(mask) = &self.mask else {
            return Ok(self.data.clone());
        };
        if self.data.is_empty() || !any(mask)? {
            return Ok(self.data.clone());
        }
        let out = self.data.try_copy_with(CopyOrder::K)?;
        fill_masked(&out, mask, fill)?;
        Ok(out)
    }

    fn filled_scalar(&self, value: Scalar) -> Result<Array> {
        self.filled(Some(&Element::Scalar(value)))
    }

    /// The unmasked elements as a 1-d array (`MaskedArray.compressed`).
    pub fn compressed(&self) -> Result<Array> {
        let flat = self.data.ravel(Order::C)?;
        let Some(mask) = &self.mask else {
            return flat.try_copy(Order::C);
        };
        let keep = not(&mask.ravel(Order::C)?)?;
        match flat.get(&[IndexItem::BoolMask(keep)])? {
            IndexOutput::Array(a) => Ok(a),
            _ => Err(Error::InvalidValue),
        }
    }

    /// How many elements are not masked along `axes`, all when `None` (`MaskedArray.count`).
    pub fn count(&self, axes: Option<&[isize]>, keepdims: bool) -> Result<Array> {
        let kept = not(&self.mask_array()?)?;
        let opts = ReduceOptions {
            keepdims,
            ..Default::default()
        };
        reduce_with(&kept, Reduction::Sum, axes, opts.dup())
    }

    /// The masked ufunc `op` of one operand: masked where the operand is, and where `op` is out
    /// of its domain or gives no finite number (`numpy.ma.sqrt`, `numpy.ma.log`...). Masked
    /// elements keep the data of the operand.
    pub fn unary(op: Ufunc, a: Operand<'_>) -> Result<MaskedArray> {
        let result = uf(op, &[a.data])?;
        let mask = match unary_domain(op, a.data)? {
            Some(domain) => {
                let mut m = or(&not(&uf(Ufunc::Isfinite, &[(&result).into()])?)?, &domain)?;
                if let Some(am) = a.mask {
                    m = or(&m, am)?;
                }
                Some(m)
            }
            None => a.mask.map(|m| m.try_copy(Order::C)).transpose()?,
        };
        if let Some(m) = &mask
            && result.ndim() > 0
        {
            put_back(&result, a.data, m);
        }
        MaskedArray::new(result, mask)
    }

    /// The masked ufunc `op` of two operands: masked where either is. Division and remainders
    /// also mask where the divisor is about zero and where the result is not finite
    /// (`numpy.ma.add`, `numpy.ma.divide`...). Masked elements keep the data of `a`.
    pub fn binary(op: Ufunc, a: Operand<'_>, b: Operand<'_>) -> Result<MaskedArray> {
        if op == Ufunc::Power || op == Ufunc::FloatPower {
            return Self::power(op, a, b);
        }
        let result = uf(op, &[a.data, b.data])?;
        let either = || -> Result<Option<Array>> {
            Ok(match (a.mask, b.mask) {
                (None, None) => None,
                (ma, mb) => {
                    let ma = ma
                        .cloned()
                        .map_or_else(|| false_mask(input_shape(&a.data)), Ok)?;
                    let mb = mb
                        .cloned()
                        .map_or_else(|| false_mask(input_shape(&b.data)), Ok)?;
                    Some(or(&ma, &mb)?)
                }
            })
        };
        if divides(op) {
            let mut m = or(
                &not(&uf(Ufunc::Isfinite, &[(&result).into()])?)?,
                &safe_divide_domain(a.data, b.data)?,
            )?;
            if let Some(e) = either()? {
                m = or(&m, &e)?;
            }
            if result.ndim() > 0 {
                let zero = Array::from_scalar(Scalar::Bool(false))?;
                copyto(ArrayMut::alias(&result), &zero, Casting::Unsafe, Some(&m))?;
                let da = input_array(a.data)?;
                if can_cast(da.dtype(), result.dtype(), Casting::Safe) {
                    put_back(&result, a.data, &m);
                }
            }
            return MaskedArray::new(result, Some(m));
        }
        let mask = either()?;
        if let Some(m) = &mask
            && result.ndim() > 0
            && any(m)?
        {
            put_back(&result, a.data, m);
        }
        MaskedArray::new(result, mask)
    }

    /// `numpy.ma.power`: masked where either operand is, and where the result is not finite,
    /// which then holds the fill value of its dtype.
    fn power(op: Ufunc, a: Operand<'_>, b: Operand<'_>) -> Result<MaskedArray> {
        let raw = uf(op, &[a.data, b.data])?;
        let mask = mask_or(a.mask, b.mask)?;
        let result = match &mask {
            Some(m) => {
                let fa = input_array(a.data)?;
                let shape = broadcast_shapes(m.shape(), raw.shape())?;
                let picked = m.broadcast_to(&shape)?.where_select(&fa, &raw)?;
                picked.astype(raw.dtype())?
            }
            None => raw,
        };
        let invalid = not(&uf(Ufunc::Isfinite, &[(&result).into()])?)?;
        let mask = match mask {
            Some(m) => Some(or(&m, &invalid)?),
            None if any(&invalid)? => Some(invalid.clone()),
            None => None,
        };
        if result.ndim() > 0 && any(&invalid)? {
            let fill = default_fill_value(result.dtype())?.to_array(result.dtype())?;
            copyto(
                ArrayMut::alias(&result),
                &fill,
                Casting::Unsafe,
                Some(&invalid),
            )?;
        }
        MaskedArray::new(result, mask)
    }

    /// `self op= b` (`MaskedArray.__iadd__`...): `self` takes the mask of `b`, and division also
    /// masks where the divisor is about zero. The data changes only where nothing is masked,
    /// cast `same_kind`; `power` then masks results that are not finite and puts the fill
    /// value there.
    pub fn apply_inplace(&mut self, op: Ufunc, b: Operand<'_>) -> Result<()> {
        self.check_owned()?;
        self.apply_inplace_unchecked(op, b)
    }

    pub(crate) fn apply_inplace_unchecked(&mut self, op: Ufunc, b: Operand<'_>) -> Result<()> {
        let mut m = mask_or(self.mask.as_ref(), b.mask)?;
        if divides(op) {
            let dom = safe_divide_domain(Input::Array(&self.data), b.data)?;
            m = Some(match m {
                Some(m) => or(&m, &dom)?,
                None => dom,
            });
        }
        let mut m = match m {
            Some(m) => Some(m.broadcast_to(self.shape())?.try_copy(Order::C)?),
            None => None,
        };
        let free = m.as_ref().map(not).transpose()?;
        let args = [Input::Array(&self.data), b.data];
        if let Some((_, res)) = op.types_inputs(&args)
            && !can_cast(res, self.data.dtype(), Casting::SameKind)
        {
            return Err(Error::Type(format!(
                "Cannot cast ufunc '{}' output from dtype({}) to dtype({}) with casting rule \
                 'same_kind'",
                op.name().to_str().unwrap_or("?"),
                res.repr_text(),
                self.data.dtype().repr_text()
            )));
        }
        let done = quiet(|| {
            call_inputs(
                op,
                &args,
                Some(ArrayMut::alias(&self.data)),
                free.as_ref(),
                Casting::SameKind,
            )
        })
        .map_err(|e| no_loop(op, &args, e))?;
        if done.failed && op == Ufunc::Power {
            return Err(Error::Value(
                "Integers to negative integer powers are not allowed.".into(),
            ));
        }
        if op == Ufunc::Power {
            let invalid = not(&uf(Ufunc::Isfinite, &[(&self.data).into()])?)?;
            if any(&invalid)? {
                let fill = self.fill_value()?.to_array(self.data.dtype())?;
                copyto(
                    ArrayMut::alias(&self.data),
                    &fill,
                    Casting::Unsafe,
                    Some(&invalid),
                )?;
                m = Some(match m {
                    Some(m) => or(&m, &invalid)?,
                    None => invalid,
                });
            }
        }
        match (&self.mask, m) {
            (Some(old), Some(m)) => copyto(ArrayMut::alias(old), &m, Casting::Unsafe, None),
            (None, m) => {
                self.mask = m;
                Ok(())
            }
            (Some(_), None) => Ok(()),
        }
    }

    /// `a == b` or `a != b` of masked arrays: masked where either is, and there equal when both
    /// are masked, unequal when one is (`MaskedArray.__eq__`). Records are equal where the fields
    /// masked in neither are, and masked where all are.
    pub fn compare(op: Ufunc, a: Operand<'_>, b: Operand<'_>) -> Result<MaskedArray> {
        if let (Input::Array(x), Input::Array(y)) = (a.data, b.data)
            && x.dtype().fields().is_some()
            && y.dtype().fields().is_some()
        {
            return Self::compare_records(op, (x, a.mask), (y, b.mask));
        }
        Self::compared(op, uf(op, &[a.data, b.data])?, a.mask, b.mask)
    }

    /// [`compare`](Self::compare) once `check`, the comparison of the data, is known.
    pub fn compared(
        op: Ufunc,
        check: Array,
        a: Option<&Array>,
        b: Option<&Array>,
    ) -> Result<MaskedArray> {
        let Some(mask) = mask_or(a, b)? else {
            return MaskedArray::new(check, None);
        };
        let shape = check.shape().to_vec();
        let mask = mask.broadcast_to(&shape)?.try_copy(Order::C)?;
        let check = if matches!(op, Ufunc::Equal | Ufunc::NotEqual) {
            let ma = a.cloned().map_or_else(|| false_mask(&[]), Ok)?;
            let mb = b.cloned().map_or_else(|| false_mask(&[]), Ok)?;
            let both = uf(op, &[(&ma).into(), (&mb).into()])?;
            mask.where_select(&both, &check)?
        } else {
            check
        };
        MaskedArray::new(check, Some(mask))
    }

    fn compare_records(
        op: Ufunc,
        (x, mx): (&Array, Option<&Array>),
        (y, my): (&Array, Option<&Array>),
    ) -> Result<MaskedArray> {
        let differ = op == Ufunc::NotEqual;
        let full = |a: &Array, m: Option<&Array>| match m {
            Some(m) => Ok(m.clone()),
            None => Array::zeros(mask_dtype(a.dtype())?, a.shape(), Order::C),
        };
        let (mx, my) = (full(x, mx)?, full(y, my)?);
        // Dtypes that cannot be compared are an error before anything else.
        let check = structured::compare(x, y, differ)?;
        let mask = or(&mx, &my)?;
        let same = x.broadcast_to(check.shape())?.try_copy(Order::C)?;
        fill_masked(&same, &mask.broadcast_to(check.shape())?, y)?;
        let check = structured::compare(&same, y, differ)?;
        let gone = record_mask(&mask)?
            .broadcast_to(check.shape())?
            .try_copy(Order::C)?;
        let both = structured::compare(&mx, &my, differ)?;
        MaskedArray::new(gone.where_select(&both, &check)?, Some(gone))
    }

    /// `what` over `axes` of the unmasked elements; masked where all of them are. `sum` and
    /// `prod` of nothing are 0 and 1, `min` and `max` fill masked elements with the extremes of
    /// the dtype, `mean`, `var` and `std` divide by the count of unmasked elements. `argmin` and
    /// `argmax` give plain indices.
    pub fn reduce(
        &self,
        what: Reduction,
        axes: Option<&[isize]>,
        opts: ReduceOptions<'_>,
    ) -> Result<MaskedArray> {
        use Reduction::*;
        let opts = ReduceOptions {
            out: None,
            where_: None,
            ..opts.dup()
        };
        let Some(mask) = &self.mask else {
            if matches!(what, Argmax | Argmin) {
                return Ok(MaskedArray::from_data(arg_reduce(
                    &self.data, what, axes, opts,
                )?));
            }
            let r = quiet(|| reduce_with(&self.data, what, axes, opts.dup()))?;
            return Ok(self.with_mask(r, None));
        };
        let dtype = self.data.dtype();
        let data = match what {
            Mean | Var | Std => {
                let keep = not(mask)?;
                // Too few elements for `ddof` mask the variance, as a division by 0 does.
                let few = self.count(axes, opts.keepdims)?;
                let ddof = if what == Mean { 0.0 } else { opts.ddof };
                let gone = uf(Ufunc::LessEqual, &[(&few).into(), Input::Float(ddof)])?;
                let r = quiet(|| {
                    reduce_with(
                        &self.data,
                        what,
                        axes,
                        ReduceOptions {
                            where_: Some(&keep),
                            ..opts.dup()
                        },
                    )
                })?;
                let any_gone = any(&gone)?;
                if any_gone {
                    let zero = Array::from_scalar(Scalar::Bool(false))?;
                    copyto(ArrayMut::alias(&r), &zero, Casting::Unsafe, Some(&gone))?;
                }
                // NumPy's `var` drops a mask with nothing masked; `std`, its square root, does not.
                let gone = (what != Var || any_gone).then_some(gone);
                return Ok(self.with_mask(r, gone));
            }
            Sum | BitwiseOr | BitwiseXor | Any | LogicalXor | Norm => {
                self.filled_scalar(Scalar::Bool(false))?
            }
            Prod | All => self.filled_scalar(Scalar::Bool(true))?,
            BitwiseAnd => self.filled_scalar(Scalar::I64(-1))?,
            Max | Fmax | Argmax => self.filled_with(&extreme_fill_value(dtype, false)?)?,
            Min | Fmin | Argmin => self.filled_with(&extreme_fill_value(dtype, true)?)?,
        };
        if matches!(what, Argmax | Argmin) {
            return Ok(MaskedArray::from_data(arg_reduce(
                &data,
                what,
                axes,
                opts.dup(),
            )?));
        }
        let r = quiet(|| reduce_with(&data, what, axes, opts.dup()))?;
        let gone = self.all_masked(axes, opts.keepdims)?;
        if matches!(what, Max | Min) && any(&gone)? {
            let fill = default_fill_value(r.dtype())?.to_array(r.dtype())?;
            copyto(ArrayMut::alias(&r), &fill, Casting::Unsafe, Some(&gone))?;
        }
        Ok(self.with_mask(r, Some(gone)))
    }

    /// Where all elements along `axes` are masked.
    fn all_masked(&self, axes: Option<&[isize]>, keepdims: bool) -> Result<Array> {
        let opts = ReduceOptions {
            keepdims,
            ..Default::default()
        };
        reduce_with(&self.mask_array()?, Reduction::All, axes, opts.dup())
    }

    /// `cumsum` (`multiply` false) or `cumprod` along `axis`, the flat array when `None`, over
    /// the data with masked elements as 0 or 1; the mask stays as it is.
    pub fn cumulate(&self, axis: Option<isize>, multiply: bool) -> Result<MaskedArray> {
        let filled = self.filled_scalar(Scalar::Bool(multiply))?;
        let data = if multiply {
            crate::reduce::cumprod(&filled, axis, None, None)?
        } else {
            crate::reduce::cumsum(&filled, axis, None, None)?
        };
        let mask = match (&self.mask, axis) {
            (Some(m), None) => Some(m.ravel(Order::C)?),
            (m, _) => m.clone(),
        };
        MaskedArray::new(data, mask).map(|r| self.with_mask(r.data, r.mask))
    }

    /// `self[key]`, and whether it is one element rather than an array.
    pub fn get(&self, key: &[IndexItem]) -> Result<(MaskedArray, bool)> {
        let take = |a: &Array| -> Result<(Array, bool)> {
            Ok(match a.get(key)? {
                IndexOutput::Array(r) => (r, false),
                IndexOutput::Scalar(s) => (Array::from_scalar(s)?, true),
                IndexOutput::Element(e) => (e, true),
            })
        };
        let (data, item) = take(&self.data)?;
        let mask = match &self.mask {
            Some(m) => Some(take(m)?.0),
            None => None,
        };
        Ok((self.with_mask(data, mask), item))
    }

    /// `self[key] = value`, or masks `self[key]` when `value` is `None` (`numpy.ma.masked`).
    /// The elements take the mask of `value`; a hard mask keeps masked elements as they are.
    pub fn set(&mut self, key: &[IndexItem], value: Option<&MaskedArray>) -> Result<()> {
        self.check_owned()?;
        self.set_unchecked(key, value)
    }

    pub(crate) fn set_unchecked(
        &mut self,
        key: &[IndexItem],
        value: Option<&MaskedArray>,
    ) -> Result<()> {
        let Some(value) = value else {
            let mask = self.own_mask()?;
            return mask.assign_key(key, IndexValue::Scalar(Scalar::Bool(true)));
        };
        if self.mask.is_none() && !value.is_masked()? {
            return self.data.assign_key(key, IndexValue::Array(&value.data));
        }
        let mask = self.own_mask()?;
        let vmask = value.mask_array()?;
        if !self.hard_mask {
            self.data.assign_key(key, IndexValue::Array(&value.data))?;
            return mask.assign_key(key, IndexValue::Array(&vmask));
        }
        let (now, _) = self.get(key)?;
        let held = now.mask_array()?;
        let shape = held.shape().to_vec();
        let target = now.data.try_copy(Order::C)?;
        let free = not(&held)?;
        copyto(
            ArrayMut::alias(&target),
            &value
                .data
                .broadcast_to(&shape)
                .or_else(|_| crate::shape::reshape(&value.data, &shape, Order::C, None))?,
            Casting::Unsafe,
            Some(&free),
        )?;
        self.data.assign_key(key, IndexValue::Array(&target))?;
        let merged = or(&held, &vmask.broadcast_to(&shape)?)?;
        mask.assign_key(key, IndexValue::Array(&merged))
    }

    /// `self[key] = value` where `key` was a masked array and `value` a plain one: with a soft
    /// mask NumPy sets only the data, so masked elements stay masked.
    pub fn set_by_masked_key(&mut self, key: &[IndexItem], value: &MaskedArray) -> Result<()> {
        self.check_owned()?;
        self.set_by_masked_key_unchecked(key, value)
    }

    pub(crate) fn set_by_masked_key_unchecked(
        &mut self,
        key: &[IndexItem],
        value: &MaskedArray,
    ) -> Result<()> {
        if self.mask.is_some() && !self.hard_mask {
            return self.data.assign_key(key, IndexValue::Array(&value.data));
        }
        self.set_unchecked(key, Some(value))
    }

    /// [`Error::Shared`] unless the data and the mask are this array's alone.
    fn check_owned(&mut self) -> Result<()> {
        self.data.writer()?;
        if let Some(mask) = &mut self.mask {
            mask.writer()?;
        }
        Ok(())
    }

    /// The mask, made a writable array of its own first if it is `None`.
    fn own_mask(&mut self) -> Result<Array> {
        if self.mask.is_none() {
            self.mask = Some(false_mask(self.shape())?);
        }
        Ok(self.mask.clone().expect("set above"))
    }

    /// `f` applied to the data and the mask: a reshape, a transpose, a view.
    pub fn map(&self, f: impl Fn(&Array) -> Result<Array>) -> Result<MaskedArray> {
        let data = f(&self.data)?;
        let mask = match &self.mask {
            Some(m) => Some(f(m)?),
            None => None,
        };
        Ok(self.with_mask(data, mask))
    }

    /// The indices that sort the array along `axis` (flat when `None`), masked elements last, or
    /// first when not `endwith`; `fill` sorts them as that value instead. Records compare by the
    /// fields of `order` first.
    pub fn argsort(
        &self,
        axis: Option<isize>,
        kind: SortKind,
        endwith: bool,
        fill: Option<&Array>,
        order: &[&str],
    ) -> Result<Array> {
        let filled = match (&self.mask, fill) {
            (None, _) => self.data.clone(),
            (_, Some(f)) => self.filled_with(f)?,
            // NaN sorts after +inf, so masked elements go after unmasked NaN as in NumPy.
            _ if endwith && self.data.dtype().is_float() => {
                self.filled_scalar(Scalar::F64(f64::NAN))?
            }
            _ => self.filled_with(&extreme_fill_value(self.data.dtype(), endwith)?)?,
        };
        let filled = match order {
            [] => filled,
            names => structured::order_fields(&filled, names)?,
        };
        crate::sort::argsort(&filled, axis, kind)
    }

    /// A sorted copy along `axis` (flat when `None`), as [`argsort`](Self::argsort) orders it.
    pub fn sort(
        &self,
        axis: Option<isize>,
        kind: SortKind,
        endwith: bool,
        fill: Option<&Array>,
        order: &[&str],
    ) -> Result<MaskedArray> {
        let idx = self.argsort(axis, kind, endwith, fill, order)?;
        let flat;
        let src = match axis {
            None => {
                flat = self.map(|a| a.ravel(Order::C))?;
                &flat
            }
            Some(_) => self,
        };
        let ax = axis.or(Some(0));
        src.map(|a| take_along_axis(a, &idx, ax))
    }

    /// The masked arrays joined as `mode` says (`numpy.ma.concatenate`, `numpy.ma.stack`...);
    /// `nomask` if none of them has a mask.
    pub fn join(arrays: &[&MaskedArray], mode: JoinMode) -> Result<MaskedArray> {
        let data: Vec<&Array> = arrays.iter().map(|a| &a.data).collect();
        let data = join(&data, mode)?;
        let mask = if arrays.iter().all(|a| a.mask.is_none()) {
            None
        } else {
            let masks = arrays
                .iter()
                .map(|a| a.mask_array())
                .collect::<Result<Vec<_>>>()?;
            let refs: Vec<&Array> = masks.iter().collect();
            Some(join(&refs, mode)?)
        };
        let mut r = MaskedArray::new(data, mask)?;
        if let Some(first) = arrays.first() {
            r.fill_value = first.fill_value.clone();
        }
        Ok(r)
    }

    /// `numpy.ma.dot`: the product of the filled arrays, masked where no pair of unmasked
    /// elements went into it, or with `strict` where any masked one did.
    pub fn dot(a: &MaskedArray, b: &MaskedArray, strict: bool) -> Result<MaskedArray> {
        let zero = Scalar::Bool(false);
        let d = crate::linalg::dot(&a.filled_scalar(zero)?, &b.filled_scalar(zero)?)?;
        if a.mask.is_none() && b.mask.is_none() {
            return MaskedArray::new(d, None);
        }
        let (mut am, mut bm) = (a.mask_array()?, b.mask_array()?);
        if strict && am.ndim() > 0 && bm.ndim() > 0 {
            // A masked element masks its whole row of `a`, or column of `b`.
            let spread = |m: &Array, axis: usize| -> Result<Array> {
                let keep = ReduceOptions {
                    keepdims: true,
                    ..Default::default()
                };
                let hit = reduce_with(m, Reduction::Any, Some(&[axis as isize]), keep.dup())?;
                hit.broadcast_to(m.shape())?.try_copy(Order::C)
            };
            am = spread(&am, am.ndim() - 1)?;
            bm = spread(&bm, bm.ndim().saturating_sub(2))?;
        }
        let (ka, kb) = (not(&am)?.astype(DType::I64)?, not(&bm)?.astype(DType::I64)?);
        let hit = crate::linalg::dot(&ka, &kb)?;
        let m = uf(Ufunc::Equal, &[(&hit).into(), Input::Int(0)])?;
        MaskedArray::new(d, Some(m))
    }

    /// The data with masked elements and those that are not finite replaced by `fill` (the fill
    /// value when `None`), now all masked (`numpy.ma.fix_invalid`).
    pub fn fix_invalid(&self, fill: Option<&Element>) -> Result<MaskedArray> {
        let invalid = not(&uf(Ufunc::Isfinite, &[(&self.data).into()])?)?;
        let mut out = self.with_mask(self.data.try_copy(Order::C)?, self.mask.clone());
        if !any(&invalid)? {
            return Ok(out);
        }
        out.mask = mask_or(self.mask.as_ref(), Some(&invalid))?;
        let fill = match fill {
            Some(f) => f.clone(),
            None => self.fill_value()?,
        };
        copyto(
            ArrayMut::alias(&out.data),
            &fill.to_array(self.data.dtype())?,
            Casting::Unsafe,
            Some(&invalid),
        )?;
        Ok(out)
    }

    /// The weighted average over `axes` of the unmasked elements (`numpy.ma.average`), and the sum
    /// of their weights. `weights` has the shape of the data, or that of `axes`; elements masked in
    /// it do not count either.
    pub fn average(
        &self,
        axes: Option<&[isize]>,
        weights: Option<&MaskedArray>,
        keepdims: bool,
    ) -> Result<(MaskedArray, MaskedArray)> {
        let opts = ReduceOptions {
            keepdims,
            ..Default::default()
        };
        let Some(w) = weights else {
            let avg = self.reduce(Reduction::Mean, axes, opts.dup())?;
            let n = self.count(axes, keepdims)?.astype(avg.data.dtype())?;
            return Ok((
                MaskedArray::new(avg.data, avg.mask)?,
                MaskedArray::from_data(n),
            ));
        };
        let (dx, dw) = (self.data.dtype(), w.data.dtype());
        let mut dtype = crate::dtype::promote_types(dx, dw)?;
        if dx.is_integer() || dx.is_bool() {
            dtype = crate::dtype::promote_types(dtype, DType::F64)?;
        }
        let shape = self.shape();
        let w = if w.shape() == shape {
            w.clone()
        } else {
            let axes = axes.ok_or_else(|| {
                Error::Type("Axis must be specified when shapes of a and weights differ.".into())
            })?;
            let axes = crate::layout::normalize_axes(axes, shape.len())?.to_vec();
            if w.shape() != axes.iter().map(|&ax| shape[ax]).collect::<Vec<_>>() {
                return Err(Error::Value(
                    "Shape of weights must be consistent with shape of a along specified axis."
                        .into(),
                ));
            }
            let mut order: Vec<usize> = (0..axes.len()).collect();
            order.sort_by_key(|&i| axes[i]);
            let along: Vec<usize> = (0..shape.len())
                .map(|ax| if axes.contains(&ax) { shape[ax] } else { 1 })
                .collect();
            w.map(|a| {
                crate::shape::reshape(&a.permute(&order)?, &along, Order::C, None)?
                    .broadcast_to(shape)
            })?
        };
        let mask = mask_or(self.mask.as_ref(), w.mask.as_ref())?;
        let zero = Scalar::Bool(false);
        let part = |a: &Array| MaskedArray::new(a.clone(), mask.clone())?.filled_scalar(zero);
        let (x, wm) = (part(&self.data)?, part(&w.data)?);
        let opts = ReduceOptions {
            dtype: Some(dtype),
            ..opts.dup()
        };
        let xw = uf(
            Ufunc::Multiply,
            &[(&x.astype(dtype)?).into(), (&wm.astype(dtype)?).into()],
        )?;
        let num = reduce_with(&xw, Reduction::Sum, axes, opts.dup())?;
        let den = reduce_with(&wm, Reduction::Sum, axes, opts.dup())?;
        let avg = MaskedArray::binary(
            Ufunc::Divide,
            Input::Array(&num).into(),
            Input::Array(&den).into(),
        )?;
        let gone = match mask {
            Some(_) => Some(MaskedArray::new(x, mask)?.all_masked(axes, keepdims)?),
            None => None,
        };
        let mask = mask_or(avg.mask.as_ref(), gone.as_ref())?;
        Ok((
            MaskedArray::new(avg.data, mask)?,
            MaskedArray::new(den, gone)?,
        ))
    }

    /// The median over `axes` (all when `None`) of the unmasked elements (`numpy.ma.median`):
    /// masked where all are, NaN where an unmasked one is.
    pub fn median(&self, axes: Option<&[isize]>, keepdims: bool) -> Result<MaskedArray> {
        let nd = self.data.ndim();
        let axes: Vec<usize> = match axes {
            Some(a) => crate::layout::normalize_axes(a, nd)?.to_vec(),
            None => (0..nd).collect(),
        };
        let kept: Vec<usize> = (0..nd).filter(|ax| !axes.contains(ax)).collect();
        let perm: Vec<usize> = kept.iter().chain(&axes).copied().collect();
        let shape: Vec<usize> = if keepdims {
            (0..nd)
                .map(|ax| {
                    if axes.contains(&ax) {
                        1
                    } else {
                        self.shape()[ax]
                    }
                })
                .collect()
        } else {
            kept.iter().map(|&ax| self.shape()[ax]).collect()
        };
        let lanes: usize = shape.iter().product();
        let len: usize = axes.iter().map(|&ax| self.shape()[ax]).product();
        let mask = match &self.mask {
            Some(m) => Some(
                m.permute(&perm)?
                    .astype(DType::U8)?
                    .try_copy(Order::C)?
                    .values::<u8>()?,
            ),
            None => None,
        };
        let free = |lane: usize, i: usize| mask.as_ref().is_none_or(|m| m[lane * len + i] == 0);
        let dtype = self.data.dtype();
        let lanes_of = |to: DType| -> Result<Array> {
            self.data.permute(&perm)?.astype(to)?.try_copy(Order::C)
        };
        let (data, gone): (Array, Vec<u8>) = if dtype.is_complex() {
            use crate::Complex;
            let v = lanes_of(DType::C128)?.values::<Complex<f64>>()?;
            let mid = medians(&v, lanes, len, free, |z| z.re.is_nan() || z.im.is_nan(), {
                |a, b| a.re.total_cmp(&b.re).then(a.im.total_cmp(&b.im))
            });
            let two = |(a, b): (Complex<f64>, Complex<f64>)| {
                Complex::new((a.re + b.re) / 2.0, (a.im + b.im) / 2.0)
            };
            let out: Vec<_> = mid
                .iter()
                .map(|m| m.map_or(Complex::new(0.0, 0.0), two))
                .collect();
            let gone = mid.iter().map(|m| u8::from(m.is_none())).collect();
            (Array::from_vec(out, &shape)?.astype(dtype)?, gone)
        } else {
            let to = if dtype.is_float() { dtype } else { DType::F64 };
            let v = lanes_of(DType::F64)?.values::<f64>()?;
            let mid = medians(&v, lanes, len, free, |x| x.is_nan(), f64::total_cmp);
            let two = |(a, b): (f64, f64)| if a == b { a } else { (a + b) / 2.0 };
            let out: Vec<_> = mid.iter().map(|m| m.map_or(0.0, two)).collect();
            let gone = mid.iter().map(|m| u8::from(m.is_none())).collect();
            (Array::from_vec(out, &shape)?.astype(to)?, gone)
        };
        let gone = Array::from_vec(gone, &shape)?.astype(DType::Bool)?;
        MaskedArray::new(data, self.mask.is_some().then_some(gone))
    }

    /// Removes the indices along each of `axes` (all when `None`) where any element is masked
    /// (`numpy.ma.compress_nd`); the data that is left.
    pub fn compress_nd(&self, axes: Option<&[isize]>) -> Result<Array> {
        let Some(mask) = &self.mask else {
            return Ok(self.data.clone());
        };
        let nd = self.data.ndim();
        let axes: Vec<usize> = match axes {
            Some(a) => crate::layout::normalize_axes(a, nd)?.to_vec(),
            None => (0..nd).collect(),
        };
        let mut data = self.data.clone();
        for &ax in &axes {
            let others: Vec<isize> = (0..nd).filter(|&i| i != ax).map(|i| i as isize).collect();
            let hit = reduce_with(mask, Reduction::Any, Some(&others), Default::default())?;
            let keep = not(&hit)?;
            data = crate::manip::compress(&keep, &data, Some(ax as isize))?;
        }
        Ok(data)
    }

    /// Masks whole rows (`axis` 0), columns (1) or both (`None`) of a 2-d array where any
    /// element is masked (`numpy.ma.mask_rowcols`).
    pub fn mask_rowcols(&self, axis: Option<isize>) -> Result<MaskedArray> {
        if self.data.ndim() != 2 {
            return Err(Error::NotImplemented(
                "mask_rowcols works for 2D arrays only",
            ));
        }
        let Some(mask) = &self.mask else {
            return Ok(self.clone());
        };
        if !any(mask)? {
            return Ok(self.clone());
        }
        let keep = ReduceOptions {
            keepdims: true,
            ..Default::default()
        };
        let mut m = mask.clone();
        if matches!(axis, None | Some(0) | Some(-2)) {
            m = or(
                &m,
                &reduce_with(mask, Reduction::Any, Some(&[1]), keep.dup())?,
            )?;
        }
        if matches!(axis, None | Some(1) | Some(-1)) {
            m = or(
                &m,
                &reduce_with(mask, Reduction::Any, Some(&[0]), keep.dup())?,
            )?;
        }
        Ok(self.with_mask(self.data.clone(), Some(m)))
    }
}

/// The two middle elements of the unmasked ones (`free`) in each of `lanes` lanes of `len`: twice
/// the NaN if there is one, twice the same for an odd number, `None` if there are none.
fn medians<T: Copy>(
    v: &[T],
    lanes: usize,
    len: usize,
    free: impl Fn(usize, usize) -> bool,
    nan: impl Fn(&T) -> bool,
    cmp: impl Fn(&T, &T) -> std::cmp::Ordering,
) -> Vec<Option<(T, T)>> {
    let mut lane = Vec::with_capacity(len);
    let mut one = |k: usize| {
        lane.clear();
        let all = &v[k * len..(k + 1) * len];
        lane.extend((0..len).filter(|&i| free(k, i)).map(|i| all[i]));
        if let Some(&x) = lane.iter().find(|x| nan(x)) {
            return Some((x, x));
        }
        let n = lane.len();
        if n == 0 {
            return None;
        }
        let (below, &mut hi, _) = lane.select_nth_unstable_by(n / 2, &cmp);
        let lo = if n % 2 == 1 {
            hi
        } else {
            *below
                .iter()
                .max_by(|a, b| cmp(a, b))
                .expect("n is 2 or more")
        };
        Some((lo, hi))
    };
    (0..lanes).map(&mut one).collect()
}

/// `numpy.ma.cov`: the covariance of the rows (`rowvar`) or columns of `x`, and of `y`, over the
/// pairs of unmasked observations; masked where fewer than `ddof + 1` pairs are left. When `y`
/// has the shape of `x`, an element masked in one is masked in both.
pub fn cov(
    x: &MaskedArray,
    y: Option<&MaskedArray>,
    rowvar: bool,
    ddof: i64,
) -> Result<MaskedArray> {
    let two_d = |a: &MaskedArray| -> Result<MaskedArray> {
        let r = a.map(crate::shape::atleast_2d)?;
        Ok(r.with_mask(r.data.astype(DType::F64)?, r.mask.clone()))
    };
    let mut x = two_d(x)?;
    let rowvar = rowvar || x.shape()[0] == 1;
    let axis: isize = if rowvar { 1 } else { 0 };
    if let Some(y) = y {
        let mut y = two_d(y)?;
        if y.shape() == x.shape() && (x.mask.is_some() || y.mask.is_some()) {
            let common = mask_or(x.mask.as_ref(), y.mask.as_ref())?;
            x.mask = common.clone();
            y.mask = common;
        }
        x = MaskedArray::join(&[&x, &y], JoinMode::Concatenate(Some(1 - axis)))?;
    }
    let keep = not(&x.mask_array()?)?.astype(DType::F64)?;
    let opts = ReduceOptions {
        keepdims: true,
        ..Default::default()
    };
    let mean = x.reduce(Reduction::Mean, Some(&[axis]), opts.dup())?.data;
    let diff = uf(Ufunc::Subtract, &[(&x.data).into(), (&mean).into()])?;
    let centered = x
        .with_mask(diff, x.mask.clone())
        .filled_scalar(Scalar::F64(0.0))?;
    let (c, k) = if rowvar {
        (centered, keep)
    } else {
        (centered.transpose(None)?, keep.transpose(None)?)
    };
    let fact = uf(
        Ufunc::Subtract,
        &[
            (&crate::linalg::dot(&k, &k.transpose(None)?)?).into(),
            Input::Int(ddof),
        ],
    )?;
    let mask = uf(Ufunc::LessEqual, &[(&fact).into(), Input::Int(0)])?;
    let prod = crate::linalg::dot(&c, &c.transpose(None)?)?;
    let data = uf(Ufunc::Divide, &[(&prod).into(), (&fact).into()])?;
    MaskedArray::new(data, Some(mask))?.map(|a| a.squeeze(None))
}

/// `numpy.ma.corrcoef`: [`cov`] divided by the outer product of the standard deviations.
/// `None` when the covariance is one number, which NumPy gives as `masked`.
pub fn corrcoef(
    x: &MaskedArray,
    y: Option<&MaskedArray>,
    rowvar: bool,
) -> Result<Option<MaskedArray>> {
    let c = cov(x, y, rowvar, 1)?;
    if c.data.ndim() == 0 {
        return Ok(None);
    }
    let diag = c.map(|a| crate::linalg::diagonal(a, 0, 0, 1))?;
    let std = MaskedArray::unary(Ufunc::Sqrt, diag.operand())?;
    let n = std.data.len();
    let col = std.map(|a| crate::shape::reshape(a, &[n, 1], Order::C, None))?;
    let outer = MaskedArray::binary(Ufunc::Multiply, col.operand(), std.operand())?;
    MaskedArray::binary(Ufunc::Divide, c.operand(), outer.operand()).map(Some)
}

/// `argmin` or `argmax` along one axis, or of the flat array when `axes` is `None`.
fn arg_reduce(
    data: &Array,
    what: Reduction,
    axes: Option<&[isize]>,
    opts: ReduceOptions<'_>,
) -> Result<Array> {
    if axes.is_some() || data.ndim() <= 1 {
        return quiet(|| reduce_with(data, what, axes, opts.dup()));
    }
    let flat = data.ravel(Order::C)?;
    let r = quiet(|| {
        reduce_with(
            &flat,
            what,
            None,
            ReduceOptions {
                keepdims: false,
                ..opts.dup()
            },
        )
    })?;
    if opts.keepdims {
        return crate::shape::reshape(&r, &vec![1; data.ndim()], Order::C, None);
    }
    Ok(r)
}

/// `a` masked where `cond` is true, on top of its own mask (`numpy.ma.masked_where`). `cond`
/// must have the shape of the data, or be one value. `nomask` when nothing ends up masked.
pub fn masked_where(cond: &Array, a: &MaskedArray) -> Result<MaskedArray> {
    if cond.ndim() > 0 && cond.shape() != a.shape() {
        return Err(Error::Index(format!(
            "Inconsistent shape between the condition and the input (got {} and {})",
            structured::tuple_text(cond.shape()),
            structured::tuple_text(a.shape())
        )));
    }
    let cond = fit_mask(cond, DType::Bool, a.shape())?;
    let mask = mask_or(Some(&cond), a.mask.as_ref())?;
    let mut r = a.with_mask(a.data.clone(), mask);
    r.shrink_mask()?;
    Ok(r)
}

/// `a` masked where its data is NaN or infinite (`numpy.ma.masked_invalid`).
pub fn masked_invalid(a: &MaskedArray) -> Result<MaskedArray> {
    let bad = not(&uf(Ufunc::Isfinite, &[(&a.data).into()])?)?;
    masked_where(&bad, a)
}

/// `a` masked where its data is about `value` (equal for integers), with `value` as its fill
/// value (`numpy.ma.masked_values`).
pub fn masked_values(a: &MaskedArray, value: Scalar, rtol: f64, atol: f64) -> Result<MaskedArray> {
    let held = a.data.dtype().native();
    let cond = if held.is_float() || held.is_complex() {
        let v = Array::from_scalar(value)?;
        crate::math_fn::isclose(&a.data, &v, rtol, atol, false)?
    } else {
        uf(Ufunc::Equal, &[(&a.data).into(), Input::Scalar(value)])?
    };
    let mut r = masked_where(&cond, a)?;
    r.fill_value = Some(Element::Scalar(value));
    Ok(r)
}

/// The runs of `value` in the flat `mask` as `(start, stop)` pairs, for `clump_masked`
/// (`value` true) and `clump_unmasked`, `flatnotmasked_contiguous` (false).
pub fn runs(mask: &Array, value: bool) -> Result<Vec<(usize, usize)>> {
    let flat = mask
        .astype(DType::Bool)?
        .astype(DType::U8)?
        .ravel(Order::C)?;
    let v = flat.try_copy(Order::C)?.values::<u8>()?;
    let mut out = Vec::new();
    let mut start = None;
    for (i, &m) in v.iter().enumerate() {
        match ((m != 0) == value, start) {
            (true, None) => start = Some(i),
            (false, Some(s)) => {
                out.push((s, i));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        out.push((s, v.len()));
    }
    Ok(out)
}

/// The [`runs`] of unmasked elements in every lane of a 2-d mask along `axis`
/// (`numpy.ma.notmasked_contiguous`).
pub fn lane_runs(mask: &Array, axis: isize) -> Result<Vec<Vec<(usize, usize)>>> {
    let ax = crate::layout::resolve_axis(axis, mask.ndim())?;
    if mask.ndim() != 2 {
        return Err(Error::NotImplemented(
            "Currently limited to at most 2D array.",
        ));
    }
    let lanes = if ax == 1 { mask.clone() } else { mask.t() };
    (0..lanes.shape()[0])
        .map(|i| runs(&lanes.slice(0, i, 1, 1)?, false))
        .collect()
}

/// The indices of the first and of the last unmasked element of every lane of `mask` along `axis`
/// that has one, an array for each dimension (`numpy.ma.notmasked_edges`).
pub fn edges(mask: &Array, axis: isize) -> Result<[Vec<Array>; 2]> {
    let nd = mask.ndim();
    let ax = crate::layout::resolve_axis(axis, nd)?;
    let shape: Vec<usize> = (0..nd)
        .filter(|&i| i != ax)
        .map(|i| mask.shape()[i])
        .collect();
    let perm: Vec<usize> = (0..nd).filter(|&i| i != ax).chain([ax]).collect();
    let len = mask.shape()[ax];
    let m = mask.permute(&perm)?.astype(DType::U8)?.try_copy(Order::C)?;
    let m = m.values::<u8>()?;
    let mut found = [vec![Vec::new(); nd], vec![Vec::new(); nd]];
    for lane in 0..shape.iter().product() {
        let at = &m[lane * len..(lane + 1) * len];
        let ends = [
            at.iter().position(|&b| b == 0),
            at.iter().rposition(|&b| b == 0),
        ];
        for (out, end) in found.iter_mut().zip(ends) {
            let Some(end) = end else { continue };
            let mut rest = lane;
            for (&d, &n) in perm[..nd - 1].iter().zip(&shape).rev() {
                out[d].push((rest % n) as i64);
                rest /= n;
            }
            out[ax].push(end as i64);
        }
    }
    let arrays = |v: Vec<Vec<i64>>| {
        v.into_iter()
            .map(|v| {
                let n = v.len();
                Array::from_vec(v, &[n])
            })
            .collect::<Result<Vec<_>>>()
    };
    let [first, last] = found;
    Ok([arrays(first)?, arrays(last)?])
}

/// The points of a least-squares fit that are masked neither in `x` nor in `y` (in any column) nor
/// in the weights `w` (`numpy.ma.polyfit`).
pub fn fit_points(
    x: &MaskedArray,
    y: &MaskedArray,
    w: Option<&MaskedArray>,
) -> Result<(Array, Array, Option<Array>)> {
    let mut mask = x.mask.clone();
    let rows = match (y.data.ndim(), &y.mask) {
        (1, m) => m.clone(),
        (2, Some(m)) => Some(reduce_with(
            m,
            Reduction::Any,
            Some(&[1]),
            Default::default(),
        )?),
        (2, None) => None,
        _ => return Err(Error::Type("Expected a 1D or 2D array for y!".into())),
    };
    mask = mask_or(mask.as_ref(), rows.as_ref())?;
    if let Some(w) = w {
        if w.data.ndim() != 1 {
            return Err(Error::Type("expected a 1-d array for weights".into()));
        }
        if w.shape()[0] != y.shape()[0] {
            return Err(Error::Type(
                "expected w and y to have the same length".into(),
            ));
        }
        mask = mask_or(mask.as_ref(), w.mask.as_ref())?;
    }
    let keep = mask.as_ref().map(not).transpose()?;
    let pick = |a: &MaskedArray| match &keep {
        Some(k) => crate::manip::compress(k, &a.data, Some(0)),
        None => Ok(a.data.clone()),
    };
    Ok((pick(x)?, pick(y)?, w.map(pick).transpose()?))
}

// Set operations: masked elements count as one value, the last.

fn flat(a: &MaskedArray) -> Result<MaskedArray> {
    a.map(|d| d.ravel(Order::C))
}

fn chain(a: &MaskedArray, b: &MaskedArray) -> Result<MaskedArray> {
    MaskedArray::join(&[&flat(a)?, &flat(b)?], JoinMode::Concatenate(Some(0)))
}

fn pick(a: &MaskedArray, at: &Array) -> Result<MaskedArray> {
    a.map(|d| match at.dtype() {
        DType::Bool => crate::manip::compress(at, d, Some(0)),
        _ => d.take(at, Some(0)),
    })
}

/// Whether each element of the flat `a` but the first differs from the one before it (`op`
/// `NotEqual`) or equals it (`Equal`).
fn against_previous(a: &MaskedArray, op: Ufunc) -> Result<MaskedArray> {
    let n = a.data.len().saturating_sub(1);
    let next = a.map(|d| d.slice(0, d.len() - n, 1, n))?;
    let prev = a.map(|d| d.slice(0, 0, 1, n))?;
    MaskedArray::compare(op, next.operand(), prev.operand())
}

/// `flags` with `true` before them.
fn after_true(flags: &Array) -> Result<Array> {
    let one = Array::full(DType::Bool, &[1], Scalar::Bool(true), Order::C)?;
    join(&[&one, flags], JoinMode::Concatenate(Some(0)))
}

/// The sorted elements of `a`, each once, all masked elements as one at the end
/// (`numpy.ma.unique`); where each was first, and where each element of `a` went.
///
/// ```
/// use numers::ma::{MaskedArray, unique};
/// use numers::Array;
///
/// let mask = Array::from_vec(vec![0u8, 1, 0, 1], &[4])?;
/// let x = MaskedArray::new(Array::from_vec(vec![3i64, 1, 3, 2], &[4])?, Some(mask))?;
/// let (values, first, inverse) = unique(&x)?;
/// assert_eq!(values.compressed()?.to_vec::<i64>(), Some(vec![3]));
/// assert_eq!(first.to_vec::<i64>(), Some(vec![0, 1]));
/// assert_eq!(inverse.to_vec::<i64>(), Some(vec![0, 1, 0, 1]));
/// # Ok::<(), numers::Error>(())
/// ```
pub fn unique(a: &MaskedArray) -> Result<(MaskedArray, Array, Array)> {
    let shape = a.shape().to_vec();
    let a = flat(a)?;
    let order = a.argsort(Some(0), SortKind::Stable, true, None, &[])?;
    let sorted = pick(&a, &order)?;
    if a.data.is_empty() {
        return Ok((sorted, order.clone(), order));
    }
    let new = after_true(&against_previous(&sorted, Ufunc::NotEqual)?.data)?;
    let rank = crate::reduce::cumsum(&new, Some(0), None, None)?;
    let rank = uf(Ufunc::Subtract, &[(&rank).into(), Input::Int(1)])?;
    let inverse = Array::zeros(DType::I64, a.shape(), Order::C)?;
    inverse.assign_key(
        &[IndexItem::IntArray(order.clone())],
        IndexValue::Array(&rank),
    )?;
    let first = crate::manip::compress(&new, &order, Some(0))?;
    let inverse = crate::shape::reshape(&inverse, &shape, Order::C, None)?;
    Ok((pick(&sorted, &new)?, first, inverse))
}

/// The sorted elements in both `a` and `b`, which hold each element once if `assume_unique`
/// (`numpy.ma.intersect1d`).
pub fn intersect1d(a: &MaskedArray, b: &MaskedArray, assume_unique: bool) -> Result<MaskedArray> {
    let all = match assume_unique {
        true => chain(a, b)?,
        false => chain(&unique(a)?.0, &unique(b)?.0)?,
    };
    let all = all.sort(Some(0), SortKind::Quicksort, true, None, &[])?;
    let n = all.data.len().saturating_sub(1);
    let twice = against_previous(&all, Ufunc::Equal)?.data;
    pick(&all.map(|d| d.slice(0, 0, 1, n))?, &twice)
}

/// The sorted elements in exactly one of `a` and `b` (`numpy.ma.setxor1d`).
pub fn setxor1d(a: &MaskedArray, b: &MaskedArray, assume_unique: bool) -> Result<MaskedArray> {
    let all = match assume_unique {
        true => chain(a, b)?,
        false => chain(&unique(a)?.0, &unique(b)?.0)?,
    };
    if all.data.is_empty() {
        return Ok(all);
    }
    let all = all.sort(Some(0), SortKind::Quicksort, true, None, &[])?;
    let filled = MaskedArray::from_data(all.filled(None)?);
    let new = after_true(&against_previous(&filled, Ufunc::NotEqual)?.data)?;
    let n = all.data.len();
    // An element is alone if it differs from the one before it and from the one after it.
    let next = join(
        &[
            &new.slice(0, 1, 1, n - 1)?,
            &Array::full(DType::Bool, &[1], Scalar::Bool(true), Order::C)?,
        ],
        JoinMode::Concatenate(Some(0)),
    )?;
    let alone = uf(Ufunc::LogicalAnd, &[(&new).into(), (&next).into()])?;
    pick(&all, &alone)
}

/// Whether each element of the flat `a` is in `b`, or is not with `invert` (`numpy.ma.in1d`).
pub fn in1d(
    a: &MaskedArray,
    b: &MaskedArray,
    assume_unique: bool,
    invert: bool,
) -> Result<MaskedArray> {
    let (a, b, back) = match assume_unique {
        true => (flat(a)?, flat(b)?, None),
        false => {
            let (values, _, inverse) = unique(a)?;
            (values, unique(b)?.0, Some(inverse))
        }
    };
    let n = a.data.len();
    let all = chain(&a, &b)?;
    let order = all.argsort(Some(0), SortKind::Stable, true, None, &[])?;
    let op = if invert {
        Ufunc::NotEqual
    } else {
        Ufunc::Equal
    };
    let next = against_previous(&pick(&all, &order)?, op)?;
    let last = Array::full(DType::Bool, &[1], Scalar::Bool(invert), Order::C)?;
    let flags = MaskedArray::join(
        &[&next, &MaskedArray::from_data(last)],
        JoinMode::Concatenate(Some(0)),
    )?;
    let rank = crate::sort::argsort(&order, Some(0), SortKind::Stable)?;
    let flags = pick(&flags, &rank.slice(0, 0, 1, n)?)?;
    match back {
        Some(back) => pick(&flags, &back.ravel(Order::C)?),
        None => Ok(flags),
    }
}

/// The sorted elements of `a` that are not in `b`, each once (`numpy.ma.setdiff1d`).
pub fn setdiff1d(a: &MaskedArray, b: &MaskedArray, assume_unique: bool) -> Result<MaskedArray> {
    let (a, b) = match assume_unique {
        true => (flat(a)?, flat(b)?),
        false => (unique(a)?.0, unique(b)?.0),
    };
    pick(&a, &in1d(&a, &b, true, true)?.data)
}

/// The sorted elements in either (`numpy.ma.union1d`).
pub fn union1d(a: &MaskedArray, b: &MaskedArray) -> Result<MaskedArray> {
    Ok(unique(&chain(a, b)?)?.0)
}

/// The differences of consecutive elements of the flat `a`, after `begin` and before `end`
/// (`numpy.ma.ediff1d`).
pub fn ediff1d(
    a: &MaskedArray,
    end: Option<&MaskedArray>,
    begin: Option<&MaskedArray>,
) -> Result<MaskedArray> {
    let a = flat(a)?;
    let n = a.data.len().saturating_sub(1);
    let next = a.map(|d| d.slice(0, d.len() - n, 1, n))?;
    let prev = a.map(|d| d.slice(0, 0, 1, n))?;
    let d = MaskedArray::binary(Ufunc::Subtract, next.operand(), prev.operand())?;
    let parts = [begin.map(flat), Some(Ok(d)), end.map(flat)];
    let parts = parts.into_iter().flatten().collect::<Result<Vec<_>>>()?;
    let refs: Vec<&MaskedArray> = parts.iter().collect();
    MaskedArray::join(&refs, JoinMode::Concatenate(Some(0)))
}

/// `a` as `numpy.array2string` prints a masked array: the elements as `word` gives them, `shown`
/// (`--`) for masked ones, for each field of a record too. More than `width` elements along an
/// axis are cut to the `width / 2` at each end first.
pub fn to_string(
    a: &MaskedArray,
    o: &crate::print::PrintOptions,
    separator: &str,
    prefix: &str,
    shown: &str,
    word: &dyn Fn(Element) -> String,
) -> Result<String> {
    let mask = a.mask_array()?;
    let one = |index: &[usize]| -> Result<String> {
        masked_word(
            &a.data.view(a.data.layout().offset_of(index)?, &[], &[])?,
            &mask.view(mask.layout().offset_of(index)?, &[], &[])?,
            shown,
            word,
        )
    };
    crate::print::layout_words(a.shape(), o, separator, prefix, one)
}

/// One element, or a field of a record with its shape, of a masked array.
fn masked_word(
    a: &Array,
    mask: &Array,
    shown: &str,
    word: &dyn Fn(Element) -> String,
) -> Result<String> {
    if a.ndim() > 0 {
        let parts = (0..a.shape()[0])
            .map(|i| {
                let at = |x: &Array| {
                    x.view(
                        i as isize * x.strides()[0],
                        &x.shape()[1..],
                        &x.strides()[1..],
                    )
                };
                masked_word(&at(a)?, &at(mask)?, shown, word)
            })
            .collect::<Result<Vec<_>>>()?;
        return Ok(format!("[{}]", parts.join(", ")));
    }
    let Some(layout) = a.dtype().fields() else {
        return if any(mask)? {
            Ok(shown.into())
        } else {
            Ok(word(a.element(&[])?))
        };
    };
    let parts = layout
        .fields()
        .iter()
        .map(|f| {
            masked_word(
                &structured::field(a, &f.name)?,
                &structured::field(mask, &f.name)?,
                shown,
                word,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let comma = if parts.len() == 1 { "," } else { "" };
    Ok(format!("({}{comma})", parts.join(", ")))
}

// The functions of `numpy.ma` and of NumPy itself that take masked arrays ----------------------

fn full_bool(shape: &[usize], value: bool) -> Result<Array> {
    Array::full(DType::Bool, shape, Scalar::Bool(value), Order::C)
}

/// `numpy.ma.where(cond, x, y)`; `None` for `x` or `y` is `numpy.ma.masked`. Masked where the
/// chosen element is, or where `cond` is; `nomask` if nowhere.
///
/// ```
/// use numers::{Array, ma::{MaskedArray, select}};
///
/// let cond = MaskedArray::from_data(Array::from_vec(vec![1i64, 0], &[2])?);
/// let x = MaskedArray::from_data(Array::from_vec(vec![5i64, 6], &[2])?);
/// let r = select(&cond, Some(&x), None)?;
/// assert_eq!(r.compressed()?.to_vec::<i64>(), Some(vec![5]));
/// # Ok::<(), numers::Error>(())
/// ```
pub fn select(
    cond: &MaskedArray,
    x: Option<&MaskedArray>,
    y: Option<&MaskedArray>,
) -> Result<MaskedArray> {
    let picked = cond
        .filled_scalar(Scalar::Bool(false))?
        .astype(DType::Bool)?;
    // The data and mask of a side; `masked` takes the dtype of the other one.
    let side = |a: Option<&MaskedArray>, other: Option<&MaskedArray>| -> Result<(Array, Array)> {
        if let Some(a) = a {
            return Ok((a.data.clone(), a.mask_array()?));
        }
        let dtype = other.map_or(DType::F64, |o| o.data.dtype());
        let all = not(&Array::zeros(mask_dtype(dtype)?, &[], Order::C)?)?;
        Ok((Array::zeros(dtype, &[], Order::C)?, all))
    };
    let ((xd, xm), (yd, ym)) = (side(x, y)?, side(y, x)?);
    let mut mask = picked.where_select(&xm, &ym)?;
    if let Some(cm) = &cond.mask {
        mask = or(&mask, cm)?;
    }
    let data = picked.where_select(&xd, &yd)?;
    MaskedArray::new(data, make_mask(&mask, true)?)
}

/// `numpy.ma.choose`: masked where the chosen element or the index is. `None` in `choices` is
/// `numpy.ma.masked`; the data of the others is what goes into the result, filled or not.
pub fn choose(
    indices: &MaskedArray,
    choices: &[Option<MaskedArray>],
    mode: IndexMode,
) -> Result<MaskedArray> {
    let at = indices.filled_scalar(Scalar::I64(0))?;
    let (mut data, mut masks) = (Vec::new(), Vec::new());
    for c in choices {
        match c {
            Some(c) => {
                data.push(c.data.clone());
                masks.push(c.mask_array()?);
            }
            None => {
                data.push(full_bool(&[], true)?);
                masks.push(full_bool(&[], true)?);
            }
        }
    }
    let chosen = manip::choose(&at, &masks, mode)?;
    let mask = mask_or(Some(&chosen), indices.mask.as_ref())?;
    let mask = match mask {
        Some(m) => make_mask(&m, true)?,
        None => None,
    };
    MaskedArray::new(manip::choose(&at, &data, mode)?, mask)
}

/// `numpy.ma.convolve`, or `numpy.ma.correlate` with `correlate`: masked where a masked element
/// went into the result, or without `propagate` where only masked ones did.
pub fn convolve(
    a: &MaskedArray,
    v: &MaskedArray,
    mode: ConvolveMode,
    correlate: bool,
    propagate: bool,
) -> Result<MaskedArray> {
    let f = if correlate {
        math_fn::correlate
    } else {
        math_fn::convolve
    };
    let count = |m: &MaskedArray| m.mask_array()?.astype(DType::I64);
    let (am, vm) = (count(a)?, count(v)?);
    let ones = |x: &Array| Array::full(DType::I64, x.shape(), Scalar::I64(1), Order::C);
    let (data, mask) = if propagate {
        let left = f(&am, &ones(&vm)?, mode)?;
        let right = f(&ones(&am)?, &vm, mode)?;
        let hit = uf(Ufunc::Add, &[(&left).into(), (&right).into()])?;
        let mask = uf(Ufunc::Greater, &[(&hit).into(), Input::Int(0)])?;
        (f(&a.data, &v.data, mode)?, mask)
    } else {
        let kept = |m: &Array| uf(Ufunc::Subtract, &[Input::Int(1), m.into()]);
        let hit = f(&kept(&am)?, &kept(&vm)?, mode)?;
        let mask = uf(Ufunc::Equal, &[(&hit).into(), Input::Int(0)])?;
        let zero = Scalar::Bool(false);
        let d = f(&a.filled_scalar(zero)?, &v.filled_scalar(zero)?, mode)?;
        (d, mask)
    };
    MaskedArray::new(data, Some(mask))
}

/// `numpy.ma.diff`: the `n`-th differences along `axis`, masked where an element that went in
/// is; `prepend` and `append` keep their masks. Booleans are compared with `not_equal`.
pub fn diff(
    a: &MaskedArray,
    n: usize,
    axis: isize,
    prepend: Option<&MaskedArray>,
    append: Option<&MaskedArray>,
) -> Result<MaskedArray> {
    let nd = a.data.ndim();
    if nd == 0 {
        return Err(Error::Value(
            "diff requires input that is at least one dimensional".into(),
        ));
    }
    let ax = crate::layout::resolve_axis(axis, nd)?;
    let mut edge = a.shape().to_vec();
    edge[ax] = 1;
    let end = |e: &MaskedArray| match e.data.ndim() {
        0 => e.map(|x| x.broadcast_to(&edge)?.try_copy(Order::C)),
        _ => Ok(e.clone()),
    };
    let (first, last) = (prepend.map(end).transpose()?, append.map(end).transpose()?);
    let mut cur = match (&first, &last) {
        (None, None) => a.clone(),
        _ => {
            let parts: Vec<&MaskedArray> = first
                .iter()
                .chain(std::iter::once(a))
                .chain(last.iter())
                .collect();
            MaskedArray::join(&parts, JoinMode::Concatenate(Some(ax as isize)))?
        }
    };
    let step = if cur.data.dtype() == DType::Bool {
        Ufunc::NotEqual
    } else {
        Ufunc::Subtract
    };
    for _ in 0..n {
        let len = cur.shape()[ax].saturating_sub(1);
        let hi = cur.map(|x| x.slice(ax, len.min(1), 1, len))?;
        let lo = cur.map(|x| x.slice(ax, 0, 1, len))?;
        cur = MaskedArray::binary(step, hi.operand(), lo.operand())?;
    }
    Ok(cur)
}

/// `numpy.ma.allclose`: whether the unmasked elements of `a` and `b` are equal within the
/// tolerances; masked ones count as `masked_equal`. Infinities are close to equal ones only. The
/// tolerances keep their types, so times compare with an integer or `timedelta64` `atol`.
pub fn allclose(
    a: &MaskedArray,
    b: &MaskedArray,
    masked_equal: bool,
    rtol: Input<'_>,
    atol: Input<'_>,
) -> Result<bool> {
    // As `y * 1.0`: integers and booleans become floats.
    let mut y = b.data.clone();
    if y.dtype().is_integer() || y.dtype().is_bool() {
        y = y.astype(DType::F64)?;
    }
    let x = &a.data;
    let mask = mask_or(a.mask.as_ref(), b.mask.as_ref())?;
    let not_masked = |m: Option<&Array>, v: Array| -> Result<Array> {
        match m {
            Some(m) => uf(Ufunc::LogicalAnd, &[(&v).into(), (&not(m)?).into()]),
            None => Ok(v),
        }
    };
    let xinf = not_masked(mask.as_ref(), uf(Ufunc::Isinf, &[x.into()])?)?;
    let yinf = not_masked(b.mask.as_ref(), uf(Ufunc::Isinf, &[(&y).into()])?)?;
    let same = uf(Ufunc::Equal, &[(&xinf).into(), (&yinf).into()])?;
    let all = |v: &Array| -> Result<bool> {
        Ok(crate::reduce::reduce(v, Reduction::All, None, false, 0)?
            .get_scalar(&[])?
            .to_bool())
    };
    if !all(&same)? {
        return Ok(false);
    }
    let abs = |v: &Array| uf(Ufunc::Absolute, &[v.into()]);
    let diff = abs(&uf(Ufunc::Subtract, &[x.into(), (&y).into()])?)?;
    let scaled = uf(Ufunc::Multiply, &[rtol, (&abs(&y)?).into()])?;
    let limit = uf(Ufunc::Add, &[atol, (&scaled).into()])?;
    let near = uf(Ufunc::LessEqual, &[(&diff).into(), (&limit).into()])?;
    let equal = uf(Ufunc::Equal, &[x.into(), (&y).into()])?;
    let mut close = xinf.where_select(&equal, &near)?;
    if let Some(m) = &mask {
        let held = full_bool(&[], masked_equal)?;
        close = m.where_select(&held, &close)?;
    }
    all(&close)
}

/// What NumPy does with the masks of a `numers` ufunc called on masked arrays, once the result
/// of the data is known: the mask is that of any operand, and for a ufunc of one result with a
/// domain also where the operands are out of it, where `result` then gets the value NumPy puts
/// there. `None` if nothing is masked.
pub fn wrap_ufunc(
    op: Option<Ufunc>,
    result: Option<ArrayMut<'_>>,
    ops: &[Input<'_>],
    masks: &[Array],
) -> Result<Option<Array>> {
    let result = result.map(ArrayMut::get);
    let mut mask: Option<Array> = None;
    for m in masks {
        mask = mask_or(mask.as_ref(), Some(m))?;
    }
    if let (Some(op), Some(result)) = (op, result)
        && let Some((outside, value)) = domain(op, ops)?
        && any(&outside)?
    {
        let value = Array::from_scalar(Scalar::F64(value))?;
        copyto(
            ArrayMut::alias(result),
            &value,
            Casting::Unsafe,
            Some(&outside),
        )?;
        mask = mask_or(mask.as_ref(), Some(&outside))?;
    }
    match mask {
        Some(m) => make_mask(&m, true),
        None => Ok(None),
    }
}

/// A column of [`from_text`] per name of the first line.
pub struct TextColumns {
    pub names: Vec<String>,
    pub columns: Vec<MaskedArray>,
    /// The dtypes given did not match the number of columns, so they were guessed.
    pub ignored_dtypes: bool,
}

/// `numpy.ma.mrecords.fromtextfile` of the contents of the file: the first line with two words or
/// more names the fields, lines that start with `comment` are skipped and fields equal to
/// `missing` are masked. Without `dtypes`, a column is an integer, float or complex one if its
/// first element reads as one, and text otherwise.
///
/// ```
/// let t = numers::ma::from_text("a b\n1 x\nN y\n2 z\n", None, "#", "N", None)?;
/// assert_eq!(t.names, ["a", "b"]);
/// assert_eq!(t.columns[0].compressed()?.to_vec::<i64>(), Some(vec![1, 2]));
/// # Ok::<(), numers::Error>(())
/// ```
pub fn from_text(
    text: &str,
    delimiter: Option<&str>,
    comment: &str,
    missing: &str,
    dtypes: Option<&[DType]>,
) -> Result<TextColumns> {
    if delimiter == Some("") {
        return Err(Error::Value("empty separator".into()));
    }
    let split = |s: &str| -> Vec<String> {
        match delimiter {
            Some(d) => s.trim().split(d).map(String::from).collect(),
            None => s.split_whitespace().map(String::from).collect(),
        }
    };
    let mut lines = text.split_inclusive('\n');
    let mut names = Vec::new();
    while names.len() < 2 {
        let Some(line) = lines.next() else {
            return Err(Error::Value(
                "no line with the names of the fields in the file".into(),
            ));
        };
        // NumPy cuts at the comment, or, with `find` giving -1, the last character.
        let end = line
            .find(comment)
            .unwrap_or_else(|| line.char_indices().next_back().map_or(0, |(i, _)| i));
        names = split(&line[..end]);
    }
    let rows: Vec<Vec<String>> = lines
        .filter(|l| {
            l.chars().count() > 1 && l.chars().next().map(String::from).as_deref() != Some(comment)
        })
        .map(split)
        .collect();
    let width = rows.first().map_or(0, Vec::len);
    if width == 0 || rows.iter().any(|r| r.len() != width) {
        return Err(Error::Value(
            "the lines of the file must have the same number of fields".into(),
        ));
    }
    let ignored_dtypes = dtypes.is_some_and(|t| t.len() != width);
    let types = match dtypes {
        Some(t) if !ignored_dtypes => t.to_vec(),
        _ => {
            let longest = rows.iter().flatten().map(|s| s.chars().count()).max();
            let text = DType::Str(
                longest
                    .unwrap_or(0)
                    .max(1)
                    .try_into()
                    .map_err(|_| Error::Overflow)?,
            );
            rows[0]
                .iter()
                .map(|cell| {
                    let one = Array::from_strs(&[cell], &[])?;
                    let numbers = [DType::I64, DType::F64, DType::C128];
                    Ok(numbers
                        .into_iter()
                        .find(|&t| one.astype(t).is_ok())
                        .unwrap_or(text))
                })
                .collect::<Result<Vec<_>>>()?
        }
    };
    let n = rows.len();
    let columns = types
        .iter()
        .enumerate()
        .map(|(j, &t)| {
            let gone: Vec<bool> = rows.iter().map(|r| r[j] == missing).collect();
            let string = matches!(t, DType::Str(_) | DType::Bytes(_));
            let cells: Vec<&str> = rows
                .iter()
                .zip(&gone)
                .map(|(r, &g)| if g && !string { "0" } else { r[j].as_str() })
                .collect();
            let data = Array::from_strs(&cells, &[n])?.astype(t)?;
            let gone: Vec<u8> = gone.into_iter().map(u8::from).collect();
            let mask = Array::from_vec(gone, &[n])?.astype(DType::Bool)?;
            MaskedArray::new(data, Some(mask))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(TextColumns {
        names,
        columns,
        ignored_dtypes,
    })
}

impl MaskedArray {
    /// `self[cond] = values` as `numpy.ma.putmask`: `values` repeats, its mask goes along, and
    /// a hard mask keeps masked elements as they are.
    pub fn putmask(&mut self, cond: &MaskedArray, values: &MaskedArray) -> Result<()> {
        self.check_owned()?;
        self.putmask_unchecked(cond, values)
    }

    pub(crate) fn putmask_unchecked(
        &mut self,
        cond: &MaskedArray,
        values: &MaskedArray,
    ) -> Result<()> {
        let mut cond = cond
            .filled_scalar(Scalar::Bool(false))?
            .astype(DType::Bool)?;
        if let Some(m) = &self.mask
            && self.hard_mask
        {
            cond = uf(Ufunc::LogicalAnd, &[(&cond).into(), (&not(m)?).into()])?;
        }
        manip::putmask(ArrayMut::alias(&self.data), &cond, &values.data)?;
        if self.mask.is_none() && values.mask.is_none() {
            return Ok(());
        }
        let mask = self.own_mask()?;
        manip::putmask(ArrayMut::alias(&mask), &cond, &values.mask_array()?)
    }

    /// `numpy.ma.take`: the elements at `indices`, masked where they or the indices are.
    pub fn take(
        &self,
        indices: &MaskedArray,
        axis: Option<isize>,
        mode: IndexMode,
    ) -> Result<MaskedArray> {
        let at = indices.filled_scalar(Scalar::I64(0))?;
        let data = take_with(&self.data, &at, axis, mode)?;
        let mut mask = match &self.mask {
            Some(m) => Some(take_with(m, &at, axis, mode)?),
            None => None,
        };
        if let Some(mi) = &indices.mask {
            mask = mask_or(mask.as_ref(), Some(mi))?;
        }
        MaskedArray::new(data, mask)
    }

    /// The indices of the unmasked elements that are not zero, one row per element
    /// (`numpy.argwhere` of a masked array).
    pub fn argwhere(&self) -> Result<Array> {
        let mut truth = self.data.astype(DType::Bool)?;
        if let Some(m) = &self.mask {
            truth = uf(Ufunc::LogicalAnd, &[(&truth).into(), (&not(m)?).into()])?;
        }
        manip::argwhere(&truth)
    }

    /// Where the data is NaN and not masked, `None` if nowhere.
    fn loose_nans(&self) -> Result<Option<Array>> {
        let dtype = self.data.dtype();
        if !dtype.is_float() && !dtype.is_complex() {
            return Ok(None);
        }
        let mut nan = uf(Ufunc::Isnan, &[(&self.data).into()])?;
        if let Some(m) = &self.mask {
            nan = uf(Ufunc::LogicalAnd, &[(&nan).into(), (&not(m)?).into()])?;
        }
        Ok(any(&nan)?.then_some(nan))
    }

    /// The array with `value` where `nan` is true, in the dtype it has.
    fn replaced(&self, nan: &Array, value: f64) -> Result<MaskedArray> {
        let data = nan.where_select(Input::Float(value), &self.data)?;
        Ok(self.with_mask(data.astype(self.data.dtype())?, self.mask.clone()))
    }

    /// Where the elements along `axes` hold a NaN and nothing but NaNs and masked elements.
    fn only_nans(&self, nan: &Array, axes: Option<&[isize]>, keepdims: bool) -> Result<Array> {
        let opts = ReduceOptions {
            keepdims,
            ..Default::default()
        };
        let hidden = or(&self.mask_array()?, nan)?;
        let some = reduce_with(nan, Reduction::Any, axes, opts.dup())?;
        let all = reduce_with(&hidden, Reduction::All, axes, opts.dup())?;
        uf(Ufunc::LogicalAnd, &[(&some).into(), (&all).into()])
    }

    /// `numpy.nansum`, `nanmax`, `nanmean` and the like of a masked array: NaNs and masked
    /// elements are both left out. A slice of NaNs and masked elements only sums to 0, and its
    /// `max`, `min`, `mean`, `var` and `std` are NaN; the flag says there was such a slice.
    /// `NanOp::Ptp` is no NaN function and is an error.
    pub fn nan_reduce(
        &self,
        what: NanOp,
        axes: Option<&[isize]>,
        opts: ReduceOptions<'_>,
    ) -> Result<(MaskedArray, bool)> {
        let kind = match what {
            NanOp::Sum => Reduction::Sum,
            NanOp::Prod => Reduction::Prod,
            NanOp::Min => Reduction::Min,
            NanOp::Max => Reduction::Max,
            NanOp::Mean => Reduction::Mean,
            NanOp::Var => Reduction::Var,
            NanOp::Std => Reduction::Std,
            NanOp::Ptp => return Err(Error::InvalidValue),
        };
        let Some(nan) = self.loose_nans()? else {
            return Ok((self.reduce(kind, axes, opts.dup())?, false));
        };
        if matches!(what, NanOp::Sum | NanOp::Prod) {
            let neutral = f64::from(u8::from(what == NanOp::Prod));
            let r = self
                .replaced(&nan, neutral)?
                .reduce(kind, axes, opts.dup())?;
            return Ok((r, false));
        }
        let hidden = or(&self.mask_array()?, &nan)?;
        let mut r =
            self.with_mask(self.data.clone(), Some(hidden))
                .reduce(kind, axes, opts.dup())?;
        let only = self.only_nans(&nan, axes, opts.keepdims)?;
        if !any(&only)? {
            return Ok((r, false));
        }
        let v = Array::from_scalar(Scalar::F64(f64::NAN))?;
        copyto(ArrayMut::alias(&r.data), &v, Casting::Unsafe, Some(&only))?;
        if let Some(m) = &r.mask {
            let m = uf(Ufunc::LogicalAnd, &[m.into(), (&not(&only)?).into()])?;
            r.mask = Some(m);
        }
        Ok((r, true))
    }

    /// `numpy.nanargmax` (`largest`) or `nanargmin` of a masked array; a slice of NaNs and
    /// masked elements only, with a NaN, is an error.
    pub fn nan_arg(&self, largest: bool, axis: Option<isize>, keepdims: bool) -> Result<Array> {
        let axes = axis.map(|a| [a]);
        let axes = axes.as_ref().map(<[isize; 1]>::as_slice);
        let kind = if largest {
            Reduction::Argmax
        } else {
            Reduction::Argmin
        };
        let opts = ReduceOptions {
            keepdims,
            ..Default::default()
        };
        let Some(nan) = self.loose_nans()? else {
            return Ok(self.reduce(kind, axes, opts.dup())?.data);
        };
        if any(&self.only_nans(&nan, axes, keepdims)?)? {
            return Err(Error::Value("All-NaN slice encountered".into()));
        }
        let worst = if largest {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
        Ok(self
            .replaced(&nan, worst)?
            .reduce(kind, axes, opts.dup())?
            .data)
    }

    /// `numpy.nancumsum` or `nancumprod` of a masked array: NaNs as 0 or 1, the mask kept.
    pub fn nan_cumulate(&self, axis: Option<isize>, multiply: bool) -> Result<MaskedArray> {
        match self.loose_nans()? {
            Some(nan) => self
                .replaced(&nan, f64::from(u8::from(multiply)))?
                .cumulate(axis, multiply),
            None => self.cumulate(axis, multiply),
        }
    }

    /// `numpy.average` of a masked array, and the sum of the weights. Unlike
    /// [`average`](Self::average), which is `numpy.ma.average`, the weights of masked elements
    /// count in the sum, and without weights that sum is the size over the number of results.
    pub fn plain_average(
        &self,
        weights: Option<&MaskedArray>,
        axes: Option<&[isize]>,
        keepdims: bool,
    ) -> Result<(MaskedArray, Array)> {
        let Some(w) = weights else {
            let opts = ReduceOptions {
                keepdims,
                ..Default::default()
            };
            let avg = self.reduce(Reduction::Mean, axes, opts.dup())?;
            let each = self.data.len() as f64 / avg.data.len().max(1) as f64;
            let sum = Array::full(
                avg.data.dtype(),
                avg.data.shape(),
                Scalar::F64(each),
                Order::C,
            )?;
            return Ok((avg, sum));
        };
        let zero = Scalar::Bool(false);
        let w_data = w.filled_scalar(zero)?;
        let aligned = match axes {
            Some(axes) if w_data.shape() != self.shape() => {
                math_fn::weights_along(&w_data, &self.data, axes)?
            }
            _ => None,
        };
        let aligned = aligned.map(|a| a.broadcast_to(self.shape())).transpose()?;
        let mask = mask_or(self.mask.as_ref(), w.mask.as_ref())?;
        let x = self.with_mask(self.data.clone(), mask.clone());
        let (avg, sum) = crate::reduce::average(
            &x.filled_scalar(zero)?,
            Some(aligned.as_ref().unwrap_or(&w_data)),
            axes,
            keepdims,
        )?;
        let gone = match mask {
            Some(_) => Some(x.all_masked(axes, keepdims)?),
            None => None,
        };
        Ok((MaskedArray::new(avg, gone)?, sum))
    }

    /// `numpy.kron` of masked arrays: masked where either factor of the product is.
    pub fn kron(a: &MaskedArray, b: &MaskedArray) -> Result<MaskedArray> {
        let data = crate::linalg::kron(&a.data, &b.data)?;
        if a.mask.is_none() && b.mask.is_none() {
            return MaskedArray::new(data, None);
        }
        let left = crate::linalg::kron(&a.mask_array()?, &full_bool(b.shape(), true)?)?;
        let right = crate::linalg::kron(&full_bool(a.shape(), true)?, &b.mask_array()?)?;
        MaskedArray::new(data, Some(or(&left, &right)?))
    }

    /// `numpy.gradient` of a masked array: masked where a masked element is part of the
    /// difference.
    pub fn gradient(
        &self,
        spacing: &[Spacing],
        axes: &[isize],
        edge_order: usize,
    ) -> Result<Vec<MaskedArray>> {
        let data = math_fn::gradient(&self.data, spacing, axes, edge_order)?;
        // NaN where the masked elements are and 0 elsewhere: NaN where a difference takes one.
        let marks = match &self.mask {
            Some(m) => {
                let zero = Array::zeros(DType::F64, &[], Order::C)?;
                let poisoned = m.where_select(Input::Float(f64::NAN), &zero)?;
                Some(math_fn::gradient(&poisoned, spacing, axes, edge_order)?)
            }
            None => None,
        };
        data.into_iter()
            .enumerate()
            .map(|(i, d)| {
                let mask = match &marks {
                    Some(p) => Some(uf(Ufunc::Isnan, &[(&p[i]).into()])?),
                    None => None,
                };
                MaskedArray::new(d, mask)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bools(v: Vec<bool>, shape: &[usize]) -> Array {
        let v = v.into_iter().map(u8::from).collect();
        Array::from_vec::<u8>(v, shape)
            .unwrap()
            .astype(DType::Bool)
            .unwrap()
    }

    fn ma(data: Vec<f64>, mask: Vec<bool>) -> MaskedArray {
        let n = data.len();
        MaskedArray::new(
            Array::from_vec(data, &[n]).unwrap(),
            Some(bools(mask, &[n])),
        )
        .unwrap()
    }

    fn mask(a: &MaskedArray) -> Vec<bool> {
        let m = a.mask_array().unwrap().astype(DType::U8).unwrap();
        m.to_vec::<u8>()
            .unwrap()
            .into_iter()
            .map(|b| b != 0)
            .collect()
    }

    #[test]
    fn construction_fits_the_mask() {
        let d = Array::from_vec(vec![1i64, 2, 3, 4], &[2, 2]).unwrap();
        let m = Array::from_vec(vec![1i64, 0, 0, 1], &[4]).unwrap();
        let x = MaskedArray::new(d.clone(), Some(m)).unwrap();
        assert_eq!(x.mask.as_ref().unwrap().shape(), &[2, 2]);
        assert_eq!(mask(&x), [true, false, false, true]);
        let one = MaskedArray::new(d.clone(), Some(bools(vec![true], &[1])));
        assert_eq!(mask(&one.unwrap()), [true; 4]);
        let bad = bools(vec![true, false, true], &[3]);
        assert!(MaskedArray::new(d, Some(bad)).is_err());
    }

    #[test]
    fn filled_and_compressed() {
        let x = ma(vec![1.0, 2.0, 3.0], vec![false, true, false]);
        assert_eq!(
            x.filled(None).unwrap().to_vec::<f64>().unwrap(),
            [1.0, 1e20, 3.0]
        );
        let zero = Element::Scalar(Scalar::F64(0.0));
        assert_eq!(
            x.filled(Some(&zero)).unwrap().to_vec::<f64>().unwrap(),
            [1.0, 0.0, 3.0]
        );
        assert_eq!(x.compressed().unwrap().to_vec::<f64>().unwrap(), [1.0, 3.0]);
        assert_eq!(
            x.count(None, false).unwrap().get_scalar(&[]).unwrap(),
            Scalar::I64(2)
        );
    }

    #[test]
    fn domains_mask() {
        let x = ma(vec![4.0, -1.0, 0.0, 9.0], vec![false, false, false, true]);
        let r = MaskedArray::unary(Ufunc::Sqrt, x.operand()).unwrap();
        assert_eq!(mask(&r), [false, true, false, true]);
        assert_eq!(r.data.to_vec::<f64>().unwrap(), [2.0, -1.0, 0.0, 9.0]);
        let l = MaskedArray::unary(Ufunc::Log, x.operand()).unwrap();
        assert_eq!(mask(&l), [false, true, true, true]);
        let y = ma(vec![2.0, 0.0, 1.0, 1.0], vec![false; 4]);
        let d = MaskedArray::binary(Ufunc::Divide, x.operand(), y.operand()).unwrap();
        assert_eq!(mask(&d), [false, true, false, true]);
        assert_eq!(d.data.to_vec::<f64>().unwrap()[..2], [2.0, -1.0]);
    }

    #[test]
    fn binary_keeps_a_where_masked() {
        let x = ma(vec![1.0, 2.0], vec![false, true]);
        let r = MaskedArray::binary(Ufunc::Add, x.operand(), Input::Float(10.0).into()).unwrap();
        assert_eq!(r.data.to_vec::<f64>().unwrap(), [11.0, 2.0]);
        assert_eq!(mask(&r), [false, true]);
        let p = MaskedArray::binary(
            Ufunc::Power,
            Input::Float(-1.0).into(),
            Input::Float(0.5).into(),
        );
        assert_eq!(mask(&p.unwrap()), [true]);
    }

    #[test]
    fn reductions_skip_masked() {
        let x = ma(vec![1.0, 5.0, 3.0, 7.0], vec![false, true, false, true]);
        let r = |what| {
            x.reduce(what, None, ReduceOptions::default())
                .unwrap()
                .data
                .get_scalar(&[])
                .unwrap()
                .to_f64()
                .unwrap()
        };
        assert_eq!(r(Reduction::Sum), 4.0);
        assert_eq!(r(Reduction::Prod), 3.0);
        assert_eq!(r(Reduction::Max), 3.0);
        assert_eq!(r(Reduction::Min), 1.0);
        assert_eq!(r(Reduction::Mean), 2.0);
        assert_eq!(r(Reduction::Var), 1.0);
        assert_eq!(r(Reduction::Argmax), 2.0);
        let all = ma(vec![1.0, 2.0], vec![true, true]);
        let s = all
            .reduce(Reduction::Sum, None, ReduceOptions::default())
            .unwrap();
        assert_eq!(mask(&s), [true]);
    }

    #[test]
    fn reductions_along_an_axis() {
        let x = MaskedArray::new(
            Array::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap(),
            Some(bools(vec![true, true, false, true], &[2, 2])),
        )
        .unwrap();
        let s = x
            .reduce(Reduction::Sum, Some(&[1]), ReduceOptions::default())
            .unwrap();
        assert_eq!(s.data.to_vec::<f64>().unwrap(), [0.0, 3.0]);
        assert_eq!(mask(&s), [true, false]);
        assert_eq!(
            x.count(Some(&[0]), false).unwrap().to_vec::<i64>().unwrap(),
            [1, 0]
        );
    }

    #[test]
    fn indexing_and_assignment() {
        let mut x = ma(vec![1.0, 2.0, 3.0], vec![false, true, false]);
        let (one, item) = x.get(&[IndexItem::Int(1)]).unwrap();
        assert!(item);
        assert_eq!(mask(&one), [true]);
        x.set(&[IndexItem::Int(0)], None).unwrap();
        assert_eq!(mask(&x), [true, true, false]);
        let v = MaskedArray::from_data(Array::from_scalar(Scalar::F64(9.0)).unwrap());
        x.set(&[IndexItem::Int(1)], Some(&v)).unwrap();
        assert_eq!(mask(&x), [true, false, false]);
        assert_eq!(x.data.to_vec::<f64>().unwrap()[1], 9.0);
        x.hard_mask = true;
        x.set(&[IndexItem::Int(0)], Some(&v)).unwrap();
        assert_eq!(mask(&x), [true, false, false]);
        assert_eq!(x.data.to_vec::<f64>().unwrap()[0], 1.0);
    }

    #[test]
    fn shape_ops_and_sort() {
        let x = ma(vec![3.0, 1.0, 2.0, 0.0], vec![false, false, false, true]);
        let r = x
            .map(|a| crate::shape::reshape(a, &[2, 2], Order::C, None))
            .unwrap()
            .map(|a| a.transpose(None))
            .unwrap();
        assert_eq!(r.shape(), &[2, 2]);
        assert_eq!(
            mask(&r.map(|a| a.ravel(Order::C)).unwrap()),
            [false, false, false, true]
        );
        let s = x
            .sort(Some(0), SortKind::Quicksort, true, None, &[])
            .unwrap();
        assert_eq!(s.data.to_vec::<f64>().unwrap(), [1.0, 2.0, 3.0, 0.0]);
        assert_eq!(mask(&s), [false, false, false, true]);
        let j = MaskedArray::join(
            &[
                &x,
                &MaskedArray::from_data(Array::from_vec(vec![5.0], &[1]).unwrap()),
            ],
            JoinMode::Concatenate(Some(0)),
        )
        .unwrap();
        assert_eq!(mask(&j), [false, false, false, true, false]);
    }

    #[test]
    fn review_regressions() {
        // An integer to a negative integer power is an error, as in NumPy.
        let ints = MaskedArray::from_data(Array::from_vec(vec![2i64, 3], &[2]).unwrap());
        let p = MaskedArray::binary(Ufunc::Power, ints.operand(), Input::Int(-1).into());
        assert!(matches!(p, Err(Error::Value(_))));
        // Masked elements sort after an unmasked NaN.
        let x = ma(
            vec![3.0, f64::NAN, 1.0, 2.0],
            vec![false, false, false, true],
        );
        let s = x
            .sort(Some(0), SortKind::Quicksort, true, None, &[])
            .unwrap();
        let d = s.data.to_vec::<f64>().unwrap();
        assert_eq!(d[..2], [1.0, 3.0]);
        assert!(d[2].is_nan());
        assert_eq!(mask(&s), [false, false, false, true]);
        // A masked key with a plain value keeps masked elements masked.
        let mut y = ma(vec![1.0, 2.0, 3.0], vec![false, false, true]);
        let key = [IndexItem::BoolMask(bools(vec![false, true, true], &[3]))];
        let v = MaskedArray::from_data(Array::from_scalar(Scalar::F64(0.0)).unwrap());
        y.set_by_masked_key(&key, &v).unwrap();
        assert_eq!(y.data.to_vec::<f64>().unwrap(), [1.0, 0.0, 0.0]);
        assert_eq!(mask(&y), [false, false, true]);
        // In place: masked data stays, the result casts same_kind.
        let mut z = ma(vec![4.0, 6.0], vec![false, true]);
        z.apply_inplace(Ufunc::TrueDivide, Input::Float(2.0).into())
            .unwrap();
        assert_eq!(z.data.to_vec::<f64>().unwrap(), [2.0, 6.0]);
        let mut i = MaskedArray::from_data(Array::from_vec(vec![1i64, 2], &[2]).unwrap());
        assert!(matches!(
            i.apply_inplace(Ufunc::TrueDivide, Input::Int(2).into()),
            Err(Error::Type(_))
        ));
    }

    #[test]
    fn fill_values_by_dtype() {
        assert_eq!(
            default_fill_value(DType::I8).unwrap(),
            Element::Scalar(Scalar::I64(999_999))
        );
        assert_eq!(maximum_fill_value(DType::U8).unwrap(), Scalar::U8(0));
        assert_eq!(
            minimum_fill_value(DType::I16).unwrap(),
            Scalar::I16(i16::MAX)
        );
        assert_eq!(
            minimum_fill_value(DType::F32).unwrap(),
            Scalar::F32(f32::INFINITY)
        );
        assert_eq!(
            default_fill_value(DType::Str(3)).unwrap(),
            Element::Str("N/A".into())
        );
    }

    #[test]
    fn numbers_and_flat_arguments() {
        let x = MaskedArray::new(
            Array::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap(),
            Some(bools(vec![false, false, false, true], &[2, 2])),
        )
        .unwrap();
        let d = MaskedArray::binary(Ufunc::Divide, x.operand(), Input::Float(0.0).into()).unwrap();
        assert_eq!(mask(&d), [true; 4]);
        let s = MaskedArray::unary(Ufunc::Sqrt, Input::Float(-1.0).into()).unwrap();
        assert_eq!(mask(&s), [true]);
        let a = x
            .reduce(Reduction::Argmax, None, ReduceOptions::default())
            .unwrap();
        assert_eq!(a.data.get_scalar(&[]).unwrap().to_f64(), Some(2.0));
        let v = x
            .reduce(Reduction::Var, Some(&[0]), ReduceOptions::default())
            .unwrap();
        assert!(v.mask.is_none());
    }

    #[test]
    fn covariance() {
        let x = MaskedArray::new(
            Array::from_vec(vec![1.0, 2.0, 4.0, 2.0, 1.0, 0.0], &[2, 3]).unwrap(),
            Some(bools(
                vec![false, false, true, false, false, false],
                &[2, 3],
            )),
        )
        .unwrap();
        let c = cov(&x, None, true, 1).unwrap();
        // The first row has two observations left: 1 and 2; the pair with the second row too.
        assert_eq!(c.data.to_vec::<f64>().unwrap()[..2], [0.5, -0.5]);
        let r = corrcoef(&x, None, true).unwrap().unwrap();
        assert!((r.data.to_vec::<f64>().unwrap()[1] + 0.5f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn helpers() {
        let m = bools(vec![false, true, true, false, true], &[5]);
        assert_eq!(runs(&m, true).unwrap(), [(1, 3), (4, 5)]);
        assert_eq!(runs(&m, false).unwrap(), [(0, 1), (3, 4)]);
        let x = ma(vec![1.0, f64::NAN, 3.0], vec![false; 3]);
        assert_eq!(mask(&masked_invalid(&x).unwrap()), [false, true, false]);
        let f = x.fix_invalid(None).unwrap();
        assert_eq!(f.data.to_vec::<f64>().unwrap()[1], 1e20);
        let (avg, _) = ma(vec![1.0, 2.0, 9.0], vec![false, false, true])
            .average(None, None, false)
            .unwrap();
        assert_eq!(avg.data.get_scalar(&[]).unwrap(), Scalar::F64(1.5));
    }

    fn records() -> MaskedArray {
        // Fields a: i8 and b: f8, of two records; b of the first and a of the second are masked.
        let d = DType::parse("i8,f8").unwrap();
        let mut data = Array::zeros(d, &[2], Order::C).unwrap();
        structured::set_field(
            data.writer().unwrap(),
            "f0",
            &Array::from_vec(vec![1i64, 2], &[2]).unwrap(),
        )
        .unwrap();
        structured::set_field(
            data.writer().unwrap(),
            "f1",
            &Array::from_vec(vec![0.5, 1.5], &[2]).unwrap(),
        )
        .unwrap();
        let mut mask = Array::zeros(mask_dtype(d).unwrap(), &[2], Order::C).unwrap();
        structured::set_field(
            mask.writer().unwrap(),
            "f0",
            &bools(vec![false, true], &[2]),
        )
        .unwrap();
        structured::set_field(
            mask.writer().unwrap(),
            "f1",
            &bools(vec![true, false], &[2]),
        )
        .unwrap();
        MaskedArray::new(data, Some(mask)).unwrap()
    }

    #[test]
    fn masks_of_records() {
        let r = records();
        let m = r.mask.clone().unwrap();
        assert!(any(&m).unwrap());
        assert!(!any(&record_mask(&m).unwrap()).unwrap());
        let all = or(&m, &not(&m).unwrap()).unwrap();
        assert_eq!(all.dtype(), m.dtype());
        let whole = record_mask(&all).unwrap().astype(DType::U8).unwrap();
        assert_eq!(whole.to_vec::<u8>().unwrap(), [1, 1]);
        // A plain mask masks every field.
        let one = MaskedArray::new(r.data.clone(), Some(bools(vec![true, false], &[2]))).unwrap();
        let whole = record_mask(one.mask.as_ref().unwrap()).unwrap();
        assert_eq!(
            whole.astype(DType::U8).unwrap().to_vec::<u8>().unwrap(),
            [1, 0]
        );
    }

    #[test]
    fn filling_and_comparing_records() {
        let r = records();
        let f = r.filled(None).unwrap();
        assert_eq!(f.element(&[0]).unwrap().text().unwrap(), "(1, 1e+20)");
        assert_eq!(f.element(&[1]).unwrap().text().unwrap(), "(999999, 1.5)");
        // The data itself is not touched.
        assert_eq!(r.data.element(&[0]).unwrap().text().unwrap(), "(1, 0.5)");
        let other = MaskedArray::from_data(f);
        let same = MaskedArray::compare(Ufunc::Equal, r.operand(), other.operand()).unwrap();
        let held = same.data.astype(DType::U8).unwrap();
        assert_eq!(held.to_vec::<u8>().unwrap(), [1, 1]);
        assert_eq!(mask(&same), [false, false]);
    }

    #[test]
    fn fill_values_of_records() {
        let d = DType::parse("i1,(2,)f4,U3").unwrap();
        let text = |a: &Array| a.element(&[]).unwrap().text().unwrap();
        let Element::Record(r) = default_fill_value(d).unwrap() else {
            panic!("a record")
        };
        assert_eq!(text(&r), "(63, [1e+20, 1e+20], 'N/A')");
        let e = |v: i64| RecordFill::One(Element::Scalar(Scalar::I64(v)));
        let r = record_fill_value(&RecordFill::Each(vec![e(1), e(2)]), d).unwrap();
        assert_eq!(text(&r), "(1, [2.0, 2.0], '1')");
        assert_eq!(
            text(&record_fill_value(&e(7), d).unwrap()),
            "(7, [7.0, 7.0], '7')"
        );
        let low = extreme_fill_value(DType::parse("i1,f4").unwrap(), false).unwrap();
        assert_eq!(text(&low), "(-128, -inf)");
    }

    #[test]
    fn medians_of_lanes() {
        let x = ma(
            vec![3.0, 1.0, 2.0, 9.0, f64::NAN, 1.0],
            vec![false, false, false, true, false, false],
        )
        .map(|a| crate::shape::reshape(a, &[2, 3], Order::C, None))
        .unwrap();
        let m = x.median(Some(&[1]), false).unwrap();
        let v = m.data.to_vec::<f64>().unwrap();
        assert_eq!(v[0], 2.0);
        assert!(v[1].is_nan());
        let all = ma(vec![1.0, 2.0], vec![true, true]);
        assert_eq!(mask(&all.median(None, false).unwrap()), [true]);
        let ints = MaskedArray::from_data(Array::from_vec(vec![1i64, 4], &[2]).unwrap());
        let m = ints.median(None, true).unwrap();
        assert_eq!(m.data.to_vec::<f64>().unwrap(), [2.5]);
        assert_eq!(m.shape(), &[1]);
    }

    #[test]
    fn averages_with_masked_weights() {
        let x = ma(vec![1.0, 2.0, 5.0], vec![false; 3]);
        let w = ma(vec![1.0, 100.0, 3.0], vec![false, true, false]);
        let (avg, sum) = x.average(None, Some(&w), false).unwrap();
        assert_eq!(avg.data.get_scalar(&[]).unwrap(), Scalar::F64(4.0));
        assert_eq!(sum.data.get_scalar(&[]).unwrap(), Scalar::F64(4.0));
        let short = ma(vec![1.0], vec![false]);
        assert!(x.average(None, Some(&short), false).is_err());
        assert!(x.average(Some(&[0]), Some(&short), false).is_err());
    }

    #[test]
    fn too_few_for_ddof() {
        let x = ma(vec![1.0, 2.0, 4.0], vec![false, false, true]);
        let var = |ddof| {
            let opts = ReduceOptions {
                ddof,
                ..Default::default()
            };
            x.reduce(Reduction::Var, None, opts.dup()).unwrap()
        };
        assert_eq!(var(1.0).data.get_scalar(&[]).unwrap(), Scalar::F64(0.5));
        assert_eq!(mask(&var(2.0)), [true]);
    }

    #[test]
    fn unmasked_edges_and_lanes() {
        let m = bools(vec![false, true, true, true, true, true], &[2, 3]);
        let [first, last] = edges(&m, 1).unwrap();
        let v = |a: &[Array]| {
            a.iter()
                .map(|a| a.to_vec::<i64>().unwrap())
                .collect::<Vec<_>>()
        };
        assert_eq!(v(&first), [vec![0], vec![0]]);
        assert_eq!(v(&last), [vec![0], vec![0]]);
        assert_eq!(lane_runs(&m, 1).unwrap(), [vec![(0, 1)], vec![]]);
        assert_eq!(lane_runs(&m, 0).unwrap()[0], [(0, 1)]);
    }

    #[test]
    fn set_operations() {
        let a = ma(
            vec![3.0, 1.0, 3.0, 7.0, 8.0],
            vec![false, false, false, true, true],
        );
        let b = ma(vec![1.0, 9.0, 5.0], vec![false, false, true]);
        let kept = |x: MaskedArray| {
            let n = mask(&x).iter().filter(|&&m| m).count();
            (x.compressed().unwrap().to_vec::<f64>().unwrap(), n)
        };
        assert_eq!(kept(unique(&a).unwrap().0), (vec![1.0, 3.0], 1));
        assert_eq!(kept(intersect1d(&a, &b, false).unwrap()), (vec![1.0], 1));
        assert_eq!(kept(setdiff1d(&a, &b, false).unwrap()), (vec![3.0], 0));
        assert_eq!(kept(union1d(&a, &b).unwrap()), (vec![1.0, 3.0, 9.0], 1));
        let inside = in1d(&a, &b, false, false).unwrap().data;
        assert_eq!(
            inside.astype(DType::U8).unwrap().to_vec::<u8>().unwrap(),
            [0, 1, 0, 1, 1]
        );
        let d = ediff1d(&a, None, Some(&b)).unwrap();
        assert_eq!(mask(&d), [false, false, true, false, false, true, true]);
        let none = MaskedArray::from_data(Array::from_vec(Vec::<f64>::new(), &[0]).unwrap());
        assert_eq!(unique(&none).unwrap().0.shape(), &[0]);
        assert_eq!(ediff1d(&none, None, None).unwrap().shape(), &[0]);
        assert_eq!(setxor1d(&none, &none, false).unwrap().shape(), &[0]);
    }

    #[test]
    fn fits_without_masked_points() {
        let x = ma(vec![0.0, 1.0, 2.0], vec![false, true, false]);
        let y = ma(vec![5.0, 6.0, 7.0], vec![false, false, true]);
        let (px, py, w) = fit_points(&x, &y, None).unwrap();
        assert_eq!(px.to_vec::<f64>().unwrap(), [0.0]);
        assert_eq!(py.to_vec::<f64>().unwrap(), [5.0]);
        assert!(w.is_none());
        assert!(fit_points(&x, &y, Some(&ma(vec![1.0], vec![false]))).is_err());
    }

    #[test]
    fn printing() {
        let o = crate::print::PrintOptions::default();
        let word = |e: Element| e.text().unwrap();
        let show = |x: &MaskedArray| to_string(x, &o, " ", "", "--", &word).unwrap();
        assert_eq!(show(&ma(vec![1.0, 2.0], vec![false, true])), "[1.0 --]");
        assert_eq!(show(&records()), "[(1, --) (--, 1.5)]");
        let many = ma(vec![0.0; 2000], vec![true; 2000]);
        assert_eq!(show(&many), "[-- -- -- ... -- -- --]");
    }

    #[test]
    fn domains_for_plain_ufuncs() {
        let x = Array::from_vec(vec![-1.0, 4.0], &[2]).unwrap();
        let (d, fill) = domain(Ufunc::Log, &[(&x).into()]).unwrap().unwrap();
        assert_eq!(d.astype(DType::U8).unwrap().to_vec::<u8>().unwrap(), [1, 0]);
        assert_eq!(fill, 1.0);
        assert!(
            domain(Ufunc::Add, &[(&x).into(), (&x).into()])
                .unwrap()
                .is_none()
        );
        let z = MaskedArray::from_data(
            Array::from_vec(vec![crate::Complex::new(1.0, 0.0)], &[1]).unwrap(),
        );
        let e = MaskedArray::binary(Ufunc::FloorDivide, z.operand(), z.operand());
        assert!(matches!(e, Err(Error::Type(_))));
    }

    #[test]
    fn numpy_functions_keep_the_mask() {
        let x = ma(vec![1.0, 4.0, 9.0, 16.0], vec![false, false, true, false]);
        let d = diff(&x, 1, -1, None, None).unwrap();
        assert_eq!(mask(&d), [false, true, true]);
        let g = x.gradient(&[Spacing::Uniform(1.0)], &[0], 1).unwrap();
        assert_eq!(mask(&g[0]), [false, true, false, true]);
        let (avg, sum) = x.plain_average(None, None, false).unwrap();
        assert_eq!(avg.data.get_scalar(&[]).unwrap().to_f64(), Some(7.0));
        assert_eq!(sum.get_scalar(&[]).unwrap().to_f64(), Some(4.0));
        assert_eq!(x.argwhere().unwrap().shape(), &[3, 1]);
        let y = ma(vec![f64::NAN, 2.0, 9.0], vec![false, false, true]);
        let (top, warn) = y
            .nan_reduce(NanOp::Max, None, ReduceOptions::default())
            .unwrap();
        assert_eq!(top.data.get_scalar(&[]).unwrap().to_f64(), Some(2.0));
        assert!(!warn);
        let one = y.map(|a| a.slice(0, 0, 1, 1)).unwrap();
        assert!(!allclose(&x, &one, true, Input::Float(0.0), Input::Float(0.0)).unwrap());
    }
}
