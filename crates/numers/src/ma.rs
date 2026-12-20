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

use crate::dtype::{Casting, DType, can_cast};
use crate::element::Element;
use crate::err_state::{ErrAction, ErrState, with_errstate};
use crate::error::{Error, Result};
use crate::index::{IndexItem, IndexOutput, IndexValue};
use crate::layout::{Order, broadcast_shapes};
use crate::manip::{copyto, take_along_axis};
use crate::reduce::{ReduceOptions, Reduction, reduce_with};
use crate::shape::{JoinMode, join};
use crate::sort::SortKind;
use crate::ufunc::{Input, Ufunc, call_inputs};
use crate::{Array, Scalar};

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

fn uf(op: Ufunc, args: &[Input<'_>]) -> Result<Array> {
    if !args.iter().any(|a| matches!(a, Input::Array(_))) {
        // Numbers alone: the first as a 0-d array, so the result is one too.
        let first = input_array(args[0])?;
        let mut all = vec![Input::Array(&first)];
        all.extend_from_slice(&args[1..]);
        return uf(op, &all);
    }
    let done = quiet(|| call_inputs(op, args, None, None, Casting::SameKind))?;
    if done.failed && op == Ufunc::Power {
        return Err(Error::Value(
            "Integers to negative integer powers are not allowed.".into(),
        ));
    }
    Ok(done.array)
}

fn or(a: &Array, b: &Array) -> Result<Array> {
    uf(Ufunc::LogicalOr, &[a.into(), b.into()])
}

fn not(a: &Array) -> Result<Array> {
    uf(Ufunc::LogicalNot, &[a.into()])
}

fn any(a: &Array) -> Result<bool> {
    Ok(crate::reduce::reduce(a, Reduction::Any, None, false, 0)?
        .get_scalar(&[])?
        .to_bool())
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

/// The mask of `data` as a `bool` array of its shape: `mask` cast, reshaped if it has as many
/// elements, or broadcast if it has one.
fn fit_mask(mask: &Array, shape: &[usize]) -> Result<Array> {
    let m = mask.astype(DType::Bool)?;
    if m.shape() == shape {
        return Ok(m);
    }
    let n: usize = shape.iter().product();
    if m.len() == n {
        return crate::shape::reshape(&m, shape, Order::C, None);
    }
    if m.len() == 1 {
        return Ok(m
            .reshape(&[])
            .unwrap_or(m)
            .broadcast_to(shape)?
            .copy(Order::C));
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
        (Some(m), None) | (None, Some(m)) => Some(m.astype(DType::Bool)?.copy(Order::C)),
        (Some(a), Some(b)) => Some(or(a, b)?),
    })
}

/// `m` as a mask (`numpy.ma.make_mask`): cast to `bool`, and `None` if `shrink` and nothing is
/// masked.
pub fn make_mask(m: &Array, shrink: bool) -> Result<Option<Array>> {
    let m = m.astype(DType::Bool)?;
    if shrink && !any(&m)? {
        return Ok(None);
    }
    Ok(Some(m))
}

/// The value masked elements of `dtype` are filled with by default
/// (`numpy.ma.default_fill_value`): `True`, `999999`, `1e20`, `'N/A'`, `NaT`.
pub fn default_fill_value(dtype: DType) -> Result<Element> {
    Ok(match dtype {
        DType::Bool => Element::Scalar(Scalar::Bool(true)),
        DType::Str(_) => Element::Str("N/A".into()),
        DType::Bytes(_) => Element::Bytes(b"N/A".to_vec()),
        DType::Datetime(u) => Element::Scalar(Scalar::Datetime(i64::MIN, u)),
        DType::Timedelta(u) => Element::Scalar(Scalar::Timedelta(i64::MIN, u)),
        d if d.is_integer() => Element::Scalar(Scalar::I64(999_999)),
        d if d.is_float() => Element::Scalar(Scalar::F64(1e20)),
        d if d.is_complex() => Element::Scalar(Scalar::C128(crate::Complex::new(1e20, 0.0))),
        d => {
            return Err(Error::NotYet {
                op: "default fill values",
                dtype: d,
            });
        }
    })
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
        d => Err(Error::Type(format!(
            "Unsuitable type {d} for calculating extremes."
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
        let _ = copyto(dst, &src, Casting::Unsafe, Some(mask));
    }
}

impl MaskedArray {
    /// `data` with `mask`, which is cast to `bool` and fitted to the shape of `data`: reshaped if
    /// it has as many elements, broadcast if it has one.
    pub fn new(data: Array, mask: Option<Array>) -> Result<Self> {
        let mask = match mask {
            Some(m) => Some(fit_mask(&m, data.shape())?),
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
            None => false_mask(self.shape()),
        }
    }

    /// Whether any element is masked.
    pub fn is_masked(&self) -> Result<bool> {
        match &self.mask {
            Some(m) => any(m),
            None => Ok(false),
        }
    }

    /// The mask, `None` if nothing is masked (`MaskedArray.shrink_mask`).
    pub fn shrink_mask(&mut self) -> Result<()> {
        if !self.is_masked()? {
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
        let Some(mask) = &self.mask else {
            return Ok(self.data.clone());
        };
        let out = self.data.copy(Order::C);
        if self.data.is_empty() || !any(mask)? {
            return Ok(out);
        }
        let fill = match value {
            Some(v) => v.clone(),
            None => self.fill_value()?,
        };
        let fill = fill.to_array(self.data.dtype())?;
        copyto(&out, &fill, Casting::Unsafe, Some(mask))?;
        Ok(out)
    }

    fn filled_scalar(&self, value: Scalar) -> Result<Array> {
        self.filled(Some(&Element::Scalar(value)))
    }

    /// The unmasked elements as a 1-d array (`MaskedArray.compressed`).
    pub fn compressed(&self) -> Result<Array> {
        let flat = self.data.ravel(Order::C)?;
        let Some(mask) = &self.mask else {
            return Ok(flat.copy(Order::C));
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
        reduce_with(&kept, Reduction::Sum, axes, opts)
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
            None => a.mask.map(|m| m.copy(Order::C)),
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
                copyto(&result, &zero, Casting::Unsafe, Some(&m))?;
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
            copyto(&result, &fill, Casting::Unsafe, Some(&invalid))?;
        }
        MaskedArray::new(result, mask)
    }

    /// `self op= b` (`MaskedArray.__iadd__`...): `self` takes the mask of `b`, and division also
    /// masks where the divisor is about zero. The data changes only where nothing is masked,
    /// cast `same_kind`; `power` then masks results that are not finite and puts the fill
    /// value there.
    pub fn apply_inplace(&mut self, op: Ufunc, b: Operand<'_>) -> Result<()> {
        let mut m = mask_or(self.mask.as_ref(), b.mask)?;
        if divides(op) {
            let dom = safe_divide_domain(Input::Array(&self.data), b.data)?;
            m = Some(match m {
                Some(m) => or(&m, &dom)?,
                None => dom,
            });
        }
        let mut m = match m {
            Some(m) => Some(m.broadcast_to(self.shape())?.copy(Order::C)),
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
                Some(&self.data),
                free.as_ref(),
                Casting::SameKind,
            )
        })?;
        if done.failed && op == Ufunc::Power {
            return Err(Error::Value(
                "Integers to negative integer powers are not allowed.".into(),
            ));
        }
        if op == Ufunc::Power {
            let invalid = not(&uf(Ufunc::Isfinite, &[(&self.data).into()])?)?;
            if any(&invalid)? {
                let fill = self.fill_value()?.to_array(self.data.dtype())?;
                copyto(&self.data, &fill, Casting::Unsafe, Some(&invalid))?;
                m = Some(match m {
                    Some(m) => or(&m, &invalid)?,
                    None => invalid,
                });
            }
        }
        match (&self.mask, m) {
            (Some(old), Some(m)) => copyto(old, &m, Casting::Unsafe, None),
            (None, m) => {
                self.mask = m;
                Ok(())
            }
            (Some(_), None) => Ok(()),
        }
    }

    /// `a == b` or `a != b` of masked arrays: masked where either is, and there equal when both
    /// are masked, unequal when one is (`MaskedArray.__eq__`).
    pub fn compare(op: Ufunc, a: Operand<'_>, b: Operand<'_>) -> Result<MaskedArray> {
        let check = uf(op, &[a.data, b.data])?;
        let Some(mask) = mask_or(a.mask, b.mask)? else {
            return MaskedArray::new(check, None);
        };
        let shape = check.shape().to_vec();
        let mask = mask.broadcast_to(&shape)?.copy(Order::C);
        let check = if matches!(op, Ufunc::Equal | Ufunc::NotEqual) {
            let ma = a.mask.cloned().map_or_else(|| false_mask(&[]), Ok)?;
            let mb = b.mask.cloned().map_or_else(|| false_mask(&[]), Ok)?;
            let both = uf(op, &[(&ma).into(), (&mb).into()])?;
            mask.where_select(&both, &check)?
        } else {
            check
        };
        MaskedArray::new(check, Some(mask))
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
            ..opts
        };
        let Some(mask) = &self.mask else {
            if matches!(what, Argmax | Argmin) {
                return Ok(MaskedArray::from_data(arg_reduce(
                    &self.data, what, axes, opts,
                )?));
            }
            let r = quiet(|| reduce_with(&self.data, what, axes, opts))?;
            return Ok(self.with_mask(r, None));
        };
        let dtype = self.data.dtype();
        let data = match what {
            Mean | Var | Std => {
                let keep = not(mask)?;
                let gone = self.all_masked(axes, opts.keepdims)?;
                // NumPy's `var` drops a mask with nothing masked; `std`, its square root, does not.
                let gone = if what == Var && !any(&gone)? {
                    None
                } else {
                    Some(gone)
                };
                return Ok(self.with_mask(
                    quiet(|| {
                        reduce_with(
                            &self.data,
                            what,
                            axes,
                            ReduceOptions {
                                where_: Some(&keep),
                                ..opts
                            },
                        )
                    })?,
                    gone,
                ));
            }
            Sum | BitwiseOr | BitwiseXor | Any | LogicalXor | Norm => {
                self.filled_scalar(Scalar::Bool(false))?
            }
            Prod | All => self.filled_scalar(Scalar::Bool(true))?,
            BitwiseAnd => self.filled_scalar(Scalar::I64(-1))?,
            Max | Fmax | Argmax => self.filled_scalar(maximum_fill_value(dtype)?)?,
            Min | Fmin | Argmin => self.filled_scalar(minimum_fill_value(dtype)?)?,
        };
        if matches!(what, Argmax | Argmin) {
            return Ok(MaskedArray::from_data(arg_reduce(&data, what, axes, opts)?));
        }
        let r = quiet(|| reduce_with(&data, what, axes, opts))?;
        Ok(self.with_mask(r, Some(self.all_masked(axes, opts.keepdims)?)))
    }

    /// Where all elements along `axes` are masked.
    fn all_masked(&self, axes: Option<&[isize]>, keepdims: bool) -> Result<Array> {
        let opts = ReduceOptions {
            keepdims,
            ..Default::default()
        };
        reduce_with(&self.mask_array()?, Reduction::All, axes, opts)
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
        let Some(value) = value else {
            let mask = self.own_mask()?;
            return mask.set(key, IndexValue::Scalar(Scalar::Bool(true)));
        };
        if self.mask.is_none() && !value.is_masked()? {
            return self.data.set(key, IndexValue::Array(&value.data));
        }
        let mask = self.own_mask()?;
        let vmask = value.mask_array()?;
        if !self.hard_mask {
            self.data.set(key, IndexValue::Array(&value.data))?;
            return mask.set(key, IndexValue::Array(&vmask));
        }
        let (now, _) = self.get(key)?;
        let held = now.mask_array()?;
        let shape = held.shape().to_vec();
        let target = now.data.copy(Order::C);
        let free = not(&held)?;
        copyto(
            &target,
            &value
                .data
                .broadcast_to(&shape)
                .or_else(|_| crate::shape::reshape(&value.data, &shape, Order::C, None))?,
            Casting::Unsafe,
            Some(&free),
        )?;
        self.data.set(key, IndexValue::Array(&target))?;
        let merged = or(&held, &vmask.broadcast_to(&shape)?)?;
        mask.set(key, IndexValue::Array(&merged))
    }

    /// `self[key] = value` where `key` was a masked array and `value` a plain one: with a soft
    /// mask NumPy sets only the data, so masked elements stay masked.
    pub fn set_by_masked_key(&mut self, key: &[IndexItem], value: &MaskedArray) -> Result<()> {
        if self.mask.is_some() && !self.hard_mask {
            return self.data.set(key, IndexValue::Array(&value.data));
        }
        self.set(key, Some(value))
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
    /// first when not `endwith`; `fill` sorts them as that value instead.
    pub fn argsort(
        &self,
        axis: Option<isize>,
        kind: SortKind,
        endwith: bool,
        fill: Option<&Element>,
    ) -> Result<Array> {
        let filled = match fill {
            Some(f) => self.filled(Some(f))?,
            // NaN sorts after +inf, so masked elements go after unmasked NaN as in NumPy.
            None if endwith && self.data.dtype().is_float() => {
                self.filled_scalar(Scalar::F64(f64::NAN))?
            }
            None if endwith => self.filled_scalar(minimum_fill_value(self.data.dtype())?)?,
            None => self.filled_scalar(maximum_fill_value(self.data.dtype())?)?,
        };
        crate::sort::argsort(&filled, axis, kind)
    }

    /// A sorted copy along `axis` (flat when `None`), masked elements last, or first when not
    /// `endwith`.
    pub fn sort(
        &self,
        axis: Option<isize>,
        kind: SortKind,
        endwith: bool,
        fill: Option<&Element>,
    ) -> Result<MaskedArray> {
        let idx = self.argsort(axis, kind, endwith, fill)?;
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
                let hit = reduce_with(m, Reduction::Any, Some(&[axis as isize]), keep)?;
                Ok(hit.broadcast_to(m.shape())?.copy(Order::C))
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
        let mut out = self.with_mask(self.data.copy(Order::C), self.mask.clone());
        if !any(&invalid)? {
            return Ok(out);
        }
        out.mask = mask_or(self.mask.as_ref(), Some(&invalid))?;
        let fill = match fill {
            Some(f) => f.clone(),
            None => self.fill_value()?,
        };
        copyto(
            &out.data,
            &fill.to_array(self.data.dtype())?,
            Casting::Unsafe,
            Some(&invalid),
        )?;
        Ok(out)
    }

    /// The weighted average along `axis` of the unmasked elements (`numpy.ma.average`), and
    /// the sum of their weights. `weights` has the shape of the data, or is 1-d along `axis`.
    pub fn average(
        &self,
        axis: Option<isize>,
        weights: Option<&Array>,
        keepdims: bool,
    ) -> Result<(MaskedArray, Array)> {
        let shape = self.shape().to_vec();
        let w = match weights {
            None => Array::ones(DType::F64, &shape, Order::C)?,
            Some(w) if w.shape() == shape.as_slice() => w.clone(),
            Some(w) => {
                let ax = axis.ok_or_else(|| {
                    Error::Type(
                        "Axis must be specified when shapes of a and weights differ.".into(),
                    )
                })?;
                let ax = crate::layout::resolve_axis(ax, shape.len())?;
                if w.ndim() != 1 || w.len() != shape[ax] {
                    return Err(Error::Value(
                        "Length of weights not compatible with specified axis.".into(),
                    ));
                }
                let mut along = vec![1; shape.len()];
                along[ax] = w.len();
                crate::shape::reshape(w, &along, Order::C, None)?
                    .broadcast_to(&shape)?
                    .copy(Order::C)
            }
        };
        let axes = axis.map(|a| [a]);
        let axes = axes.as_ref().map(|a| a.as_slice());
        let keep = not(&self.mask_array()?)?;
        let wm = uf(Ufunc::Multiply, &[(&w).into(), (&keep).into()])?;
        let x = self.filled_scalar(Scalar::Bool(false))?;
        let opts = ReduceOptions {
            keepdims,
            ..Default::default()
        };
        let num = reduce_with(
            &uf(Ufunc::Multiply, &[(&x).into(), (&wm).into()])?,
            Reduction::Sum,
            axes,
            opts,
        )?;
        let den = reduce_with(&wm, Reduction::Sum, axes, opts)?;
        let avg = uf(Ufunc::Divide, &[(&num).into(), (&den).into()])?;
        let avg = if avg.dtype().is_float() || avg.dtype().is_complex() {
            avg
        } else {
            avg.astype(DType::F64)?
        };
        let mask = match &self.mask {
            Some(_) => Some(self.all_masked(axes, keepdims)?),
            None => None,
        };
        let den = if den.dtype() == avg.dtype() || avg.dtype().is_complex() {
            den
        } else {
            den.astype(avg.dtype())?
        };
        Ok((MaskedArray::new(avg, mask)?, den))
    }

    /// The median along `axis` (all elements when `None`) of the unmasked elements
    /// (`numpy.ma.median`); masked where all are.
    pub fn median(&self, axis: Option<isize>, keepdims: bool) -> Result<MaskedArray> {
        let dtype = if self.data.dtype().is_float() {
            self.data.dtype()
        } else {
            DType::F64
        };
        // ponytail: masked elements become NaN for nanmedian, so an unmasked NaN is skipped too;
        // NumPy keeps it. Sort the unmasked elements of each lane if that matters.
        let mut x = MaskedArray::new(self.data.astype(dtype)?, self.mask.clone())?;
        x.fill_value = None;
        let filled = x.filled_scalar(Scalar::F64(f64::NAN))?;
        let med = quiet(|| crate::reduce::nan_median(&filled, axis, keepdims))?;
        let axes = axis.map(|a| [a]);
        let mask = match &self.mask {
            Some(_) => Some(self.all_masked(axes.as_ref().map(|a| a.as_slice()), keepdims)?),
            None => None,
        };
        MaskedArray::new(med, mask)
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
            m = or(&m, &reduce_with(mask, Reduction::Any, Some(&[1]), keep)?)?;
        }
        if matches!(axis, None | Some(1) | Some(-1)) {
            m = or(&m, &reduce_with(mask, Reduction::Any, Some(&[0]), keep)?)?;
        }
        Ok(self.with_mask(self.data.clone(), Some(m)))
    }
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
    let mean = x.reduce(Reduction::Mean, Some(&[axis]), opts)?.data;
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
        return quiet(|| reduce_with(data, what, axes, opts));
    }
    let flat = data.ravel(Order::C)?;
    let r = quiet(|| {
        reduce_with(
            &flat,
            what,
            None,
            ReduceOptions {
                keepdims: false,
                ..opts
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
        return Err(Error::Index(
            "Inconsistent shape between the condition and the input".into(),
        ));
    }
    let cond = fit_mask(cond, a.shape())?;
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
    let cond = if a.data.dtype().is_float() || a.data.dtype().is_complex() {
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
    let v = flat
        .copy(Order::C)
        .to_vec::<u8>()
        .ok_or(Error::InvalidValue)?;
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
        let s = x.sort(Some(0), SortKind::Quicksort, true, None).unwrap();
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
        let s = x.sort(Some(0), SortKind::Quicksort, true, None).unwrap();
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
}
