//! NumPy's variable-width strings, `StringDType` ([`DType::VString`], kind `T`).
//!
//! An element is 16 bytes, as NumPy's, but holds two numbers and never a pointer: which table of
//! strings, and which place in it. The tables are kept by the [`crate::Storage`] of the arrays, so
//! views share them, and element bytes stay plain to copy. Place 0 is the empty string, whatever
//! the table, so zeroed memory is an array of empty strings.
//!
//! Elements moved to another storage keep working because the kernel that moves them calls
//! `adopt` (or, for `a[...] = b`, `rehome`). Bytes that got somewhere in any other way name a
//! table that the storage does not have, and reading them is an error: never another string.
//!
//! ```
//! use numers::{Array, DType, VString};
//!
//! let a = Array::from_strs(&["apple", "fig"], &[2])?.astype(DType::VString(VString::default()))?;
//! assert_eq!(a.to_vstrings()?, [Some("apple".into()), Some("fig".into())]);
//! # Ok::<(), numers::Error>(())
//! ```

#![forbid(unsafe_code)]

use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering as Atomic};
use std::sync::{Arc, OnceLock, PoisonError, RwLock};

use crate::array::ArrayMut;
use crate::dtype::{Casting, DType};
use crate::element::Element;
use crate::error::{Error, Result};
use crate::kernels::element::RawBool;
use crate::layout::{Order, broadcast_many, checked_count, contiguous_strides, resolve_axis};
use crate::print::PrintOptions;
use crate::reduce::{ReduceOptions, Reduction};
use crate::storage::Storage;
use crate::ufunc::{Input, Ufunc};
use crate::{Array, Scalar};

/// What a `StringDType` says besides being one: its `na_object` and `coerce`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VString {
    /// The value that stands for a missing string.
    pub na: Option<Na>,
    /// Whether values that are no strings become text (NumPy's `coerce=`).
    pub coerce: bool,
}

impl Default for VString {
    fn default() -> Self {
        VString {
            na: None,
            coerce: true,
        }
    }
}

/// How operations treat a missing value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NaKind {
    /// Like NaN: it propagates, sorts last and compares unequal.
    Nan,
    /// A string: elements hold that string, and nothing else is special about it.
    Text,
    /// Anything else (`None`): most operations refuse it.
    Other,
}

/// An `na_object`, by number: the object itself stays with whoever made it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Na {
    id: u32,
    kind: NaKind,
}

struct NaInfo {
    repr: Arc<str>,
    text: Arc<str>,
}

// Kept for the life of the process, as struct layouts are: there are few distinct ones.
static NAS: RwLock<Vec<NaInfo>> = RwLock::new(Vec::new());

impl Na {
    /// A new missing value that Python writes as `repr`, and as `text` where a string is needed
    /// (`str()` of the object). Callers give one object the same `Na` every time.
    pub fn new(kind: NaKind, repr: &str, text: &str) -> Na {
        let mut all = NAS.write().unwrap_or_else(PoisonError::into_inner);
        let id = u32::try_from(all.len()).expect("fewer na_objects than a u32 counts");
        all.push(NaInfo {
            repr: repr.into(),
            text: text.into(),
        });
        Na { id, kind }
    }

    /// The number it was made with: the first is 0.
    pub fn id(self) -> usize {
        self.id as usize
    }

    pub fn kind(self) -> NaKind {
        self.kind
    }

    fn info(self) -> (Arc<str>, Arc<str>) {
        let all = NAS.read().unwrap_or_else(PoisonError::into_inner);
        let info = &all[self.id as usize];
        (info.repr.clone(), info.text.clone())
    }

    /// Python's `repr()` of the object.
    pub fn repr(self) -> Arc<str> {
        self.info().0
    }

    /// Python's `str()` of the object.
    pub fn text(self) -> Arc<str> {
        self.info().1
    }
}

impl VString {
    /// NumPy's `repr` of the dtype: `StringDType(na_object=None)`.
    pub fn repr_text(self) -> String {
        let mut args = Vec::new();
        if let Some(na) = self.na {
            args.push(format!("na_object={}", na.repr()));
        }
        if !self.coerce {
            args.push("coerce=False".into());
        }
        format!("StringDType({})", args.join(", "))
    }

    /// The dtype of a result made of `self` and `other`, NumPy's common instance.
    pub(crate) fn merge(self, other: VString) -> Result<VString> {
        let na = match (self.na, other.na) {
            (Some(a), Some(b)) if a != b => {
                return Err(Error::Type(format!(
                    "Cannot find common instance for incompatible dtypes '{}' and '{}'",
                    self.repr_text(),
                    other.repr_text()
                )));
            }
            (a, b) => a.or(b),
        };
        Ok(VString {
            na,
            coerce: self.coerce && other.coerce,
        })
    }

    /// Whether a missing element behaves like NaN.
    pub(crate) fn nan_like(self) -> bool {
        self.na.is_some_and(|na| na.kind == NaKind::Nan)
    }

    /// The string that a missing element becomes where a string is needed.
    pub(crate) fn na_text(self) -> Arc<str> {
        self.na.map_or_else(Default::default, Na::text)
    }
}

/// One element's string; `None` is a missing value.
pub type Value = Option<Arc<str>>;

const SIZE: usize = 16;
const MISSING: u64 = u64::MAX;

// ponytail: a table only grows, so overwritten strings stay until the last array that knows the
// table is freed; a free list with reference counts if that ever matters.
struct Table {
    id: u64,
    strings: RwLock<Vec<Arc<str>>>,
}

/// The tables that the elements of one storage may name.
#[derive(Default)]
pub(crate) struct Heap {
    /// Where strings written into this storage go.
    own: OnceLock<Arc<Table>>,
    /// The tables of elements copied from other storages.
    others: RwLock<HashMap<u64, Arc<Table>>>,
}

impl Heap {
    fn own(&self) -> &Arc<Table> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        self.own.get_or_init(|| {
            Arc::new(Table {
                id: NEXT.fetch_add(1, Atomic::Relaxed),
                strings: RwLock::default(),
            })
        })
    }

    fn table(&self, id: u64) -> Option<Arc<Table>> {
        match self.own.get() {
            Some(own) if own.id == id => Some(own.clone()),
            _ => {
                let others = self.others.read().unwrap_or_else(PoisonError::into_inner);
                others.get(&id).cloned()
            }
        }
    }

    /// The element that holds `value`, which goes into the own table.
    fn element(&self, value: &Value) -> [u64; 2] {
        match value {
            None => [0, MISSING],
            Some(s) if s.is_empty() => [0, 0],
            Some(s) => {
                let own = self.own();
                let mut strings = own.strings.write().unwrap_or_else(PoisonError::into_inner);
                strings.push(s.clone());
                [own.id, strings.len() as u64]
            }
        }
    }

    fn read(heap: Option<&Heap>, element: &[u8]) -> Result<Value> {
        let (words, _) = element.as_chunks::<8>();
        let [id, at] = [words[0], words[1]].map(u64::from_ne_bytes);
        if at == 0 {
            return Ok(Some(Arc::default()));
        }
        if at == MISSING {
            return Ok(None);
        }
        let stray = || Error::value("a StringDType element does not belong to this array");
        let table = heap.and_then(|h| h.table(id)).ok_or_else(stray)?;
        let strings = table.strings.read().unwrap_or_else(PoisonError::into_inner);
        let place = usize::try_from(at - 1).map_err(|_| stray())?;
        strings.get(place).cloned().map(Some).ok_or_else(stray)
    }

    /// Lets this heap read every element that `from` can.
    fn adopt(&self, from: &Heap) {
        // The list is taken first: two threads may adopt from each other.
        let mut tables: Vec<Arc<Table>> = {
            let others = from.others.read().unwrap_or_else(PoisonError::into_inner);
            others.values().cloned().collect()
        };
        tables.extend(from.own.get().cloned());
        if tables.is_empty() {
            return;
        }
        let own = self.own.get().map(|t| t.id);
        let mut others = self.others.write().unwrap_or_else(PoisonError::into_inner);
        for t in tables {
            if Some(t.id) != own {
                others.insert(t.id, t);
            }
        }
    }
}

/// Makes the strings of elements copied from `src` readable in `dst`. Every kernel that moves
/// element bytes into another array calls it; nothing to do for other dtypes.
pub(crate) fn adopt(dst: &Array, src: &Array) {
    if !matches!(dst.dtype(), DType::VString(_)) || dst.shares_storage(src) {
        return;
    }
    if let Some(from) = src.storage().heap_if_any() {
        dst.storage().heap().adopt(from);
    }
}

/// The elements of `src` rewritten into the table of `dst`, ready to copy there byte by byte, so
/// that `a[...] = b` does not make `a` keep every table it was ever assigned from.
pub(crate) fn rehome(src: &Array, dst: &Array) -> Result<Array> {
    let heap = dst.storage().heap();
    let values = values(src)?;
    let mut elements: Vec<[u64; 2]> = Vec::with_capacity(values.len());
    for (i, v) in values.iter().enumerate() {
        // A broadcast value repeats: it goes into the table once.
        let again = i > 0 && matches!((&values[i - 1], v), (Some(a), Some(b)) if Arc::ptr_eq(a, b));
        let element = if again {
            elements[i - 1]
        } else {
            heap.element(v)
        };
        elements.push(element);
    }
    wrap(elements, Storage::from_vec, src.dtype(), src.shape())
}

fn wrap(
    elements: Vec<[u64; 2]>,
    storage: impl FnOnce(Vec<[u64; 2]>) -> Storage,
    dtype: DType,
    shape: &[usize],
) -> Result<Array> {
    let strides = contiguous_strides(shape, SIZE, Order::C)?;
    Array::new(Arc::new(storage(elements)), 0, dtype, shape, &strides, true)
}

/// The elements of a `StringDType` array in row-major order.
pub(crate) fn values(a: &Array) -> Result<Vec<Value>> {
    let heap = a.storage().heap_if_any();
    crate::memory::fits::<Value>(a.len())?;
    a.try_element_bytes()?
        .iter()
        .map(|e| Heap::read(heap, e))
        .collect()
}

/// A row-major `StringDType` array of `values`.
pub(crate) fn from_values(spec: VString, shape: &[usize], values: &[Value]) -> Result<Array> {
    let need = checked_count(shape).unwrap_or(usize::MAX);
    if need != values.len() {
        return Err(Error::LengthMismatch {
            data: values.len(),
            shape: need,
        });
    }
    crate::memory::check(values.len(), SIZE)?;
    let heap = Heap::default();
    let elements: Vec<[u64; 2]> = values.iter().map(|v| heap.element(v)).collect();
    wrap(
        elements,
        |v| Storage::from_vec(v).with_heap(heap),
        DType::VString(spec),
        shape,
    )
}

impl Array {
    /// A row-major `StringDType` array of `values`, `None` being a missing one. A dtype without
    /// `na_object` has no missing values: they become empty strings.
    pub fn from_vstrings<S: AsRef<str>>(
        spec: VString,
        values: &[Option<S>],
        shape: &[usize],
    ) -> Result<Array> {
        let values: Vec<Value> = values
            .iter()
            .map(|v| match (v, spec.na) {
                (Some(s), _) => Some(Arc::from(s.as_ref())),
                (None, Some(na)) if na.kind == NaKind::Text => Some(na.text()),
                (None, Some(_)) => None,
                (None, None) => Some(Arc::default()),
            })
            .collect();
        from_values(spec, shape, &values)
    }

    /// The elements of a [`DType::VString`] array in row-major order.
    pub fn to_vstrings(&self) -> Result<Vec<Option<String>>> {
        spec_of(self)?;
        Ok(values(self)?
            .into_iter()
            .map(|v| v.map(|s| s.to_string()))
            .collect())
    }
}

fn spec_of(a: &Array) -> Result<VString> {
    match a.dtype() {
        DType::VString(spec) => Ok(spec),
        got => Err(Error::IncompatibleDType {
            expected: DType::VString(VString::default()),
            got,
        }),
    }
}

/// The 0-d array of `e` as a `StringDType` element: NumPy's `a[i] = value`.
pub(crate) fn scalar_array(e: &Element, spec: VString) -> Result<Array> {
    let value: Value = match e {
        Element::Str(s) => Some(s.as_str().into()),
        Element::Bytes(b) => Some(crate::strings::ascii(b)?.into()),
        Element::Scalar(s) => Some(crate::strings::scalar_text(*s).into()),
        Element::Float128(x) => Some(crate::float128::text(*x).into()),
        Element::Missing(from) => match spec.na {
            Some(na) if na.kind != NaKind::Text => None,
            Some(na) => Some(na.text()),
            None => Some(from.na_text()),
        },
        Element::Record(r) => {
            return Err(Error::NotYet {
                op: "strings made of records",
                dtype: r.dtype(),
            });
        }
    };
    from_values(spec, &[], &[value])
}

// What the rest of the library asks of this family; see `crate::element`.

/// The texts of `src`, a `StringDType` array, as a fixed-width `U` array wide enough for all.
fn fixed(src: &Array, spec: VString) -> Result<Array> {
    let values = values(src)?;
    let na = spec.na_text();
    let texts: Vec<&str> = values.iter().map(|v| v.as_deref().unwrap_or(&na)).collect();
    Array::from_strs(&texts, src.shape())
}

/// Every cast to or from `StringDType`, by way of the fixed-width strings, which read and write
/// numbers and times.
pub(crate) fn cast(src: &Array, to: DType) -> Result<Array> {
    match (src.dtype(), to) {
        (DType::VString(from), DType::VString(spec)) => {
            let mut values = values(src)?;
            if spec.na.is_some_and(|na| na.kind != NaKind::Text) {
                // A string `na_object` is a missing value to a dtype that has another kind.
                if let Some(na) = from.na.filter(|na| na.kind == NaKind::Text) {
                    let text = na.text();
                    values
                        .iter_mut()
                        .filter(|v| v.as_ref() == Some(&text))
                        .for_each(|v| *v = None);
                }
            } else {
                let text = spec.na.map_or_else(|| from.na_text(), Na::text);
                values.iter_mut().filter(|v| v.is_none()).for_each(|v| {
                    *v = Some(text.clone());
                });
            }
            from_values(spec, src.shape(), &values)
        }
        (DType::VString(from), DType::Bool) => {
            // A missing value is as true as the object: NaN is, None is not.
            let truth: Vec<RawBool> = values(src)?
                .iter()
                .map(|v| match v {
                    // The string that stands for a missing value is as false as one.
                    Some(s) if from.na.is_some_and(|na| na.kind == NaKind::Text) => {
                        !s.is_empty() && *s != from.na_text()
                    }
                    Some(s) => !s.is_empty(),
                    None => from.nan_like(),
                })
                .map(Into::into)
                .collect();
            Array::from_vec(truth, src.shape())
        }
        // As wide as the longest one.
        (DType::VString(from), DType::Str(0)) => fixed(src, from),
        (DType::VString(from), DType::Bytes(0)) => {
            let text = fixed(src, from)?;
            let DType::Str(n) = text.dtype() else {
                return Ok(text);
            };
            text.astype(DType::Bytes(n))
        }
        (DType::VString(from), DType::Opaque { size: 0, .. }) => Err(Error::Type(format!(
            "cannot cast dtype {} to <class 'numpy.dtypes.VoidDType'>.",
            from.repr_text(),
        ))),
        (DType::VString(_), DType::Struct(_)) => Err(Error::Type(format!(
            "Only casts from StringDType to unstructured void dtypes are supported, but {to} is a \
             structured or subarray dtype."
        ))),
        (DType::Struct(_), DType::VString(_)) => Err(Error::Type(format!(
            "Only casts from unstructured void dtypes to StringDType are supported, but {} is a \
             structured or subarray dtype.",
            src.dtype()
        ))),
        // Raw bytes hold the UTF-8 text, cut or padded to their size.
        (DType::VString(from), DType::Opaque { size, .. }) => {
            crate::memory::check(src.len(), size)?;
            let na = from.na_text();
            let mut bytes = Vec::with_capacity(src.len() * size);
            for v in values(src)? {
                let text = v.as_deref().unwrap_or(&na);
                crate::strings::pad(text.as_bytes(), size, &mut bytes);
            }
            Array::from_bytes(to, src.shape(), &bytes)
        }
        // A missing value is `NaT` to times.
        (DType::VString(_), _) if to.is_time() => {
            let values = values(src)?;
            let texts: Vec<&str> = values
                .iter()
                .map(|v| v.as_deref().unwrap_or("NaT"))
                .collect();
            Array::from_strs(&texts, src.shape())?.astype(to)
        }
        (DType::VString(from), _) => {
            // The fixed-width strings drop trailing NULs, which no number has.
            if to.is_numeric() && values(src)?.iter().flatten().any(|s| s.ends_with('\0')) {
                return Err(Error::value("a string that ends in NUL is not a number"));
            }
            fixed(src, from)?.astype(to)
        }
        // Bytes are UTF-8 here, not ASCII as for `U`.
        (DType::Bytes(_) | DType::Opaque { .. }, DType::VString(spec)) => {
            let texts = src
                .try_element_bytes()?
                .iter()
                .map(|b| {
                    let end = b.iter().rposition(|&c| c != 0).map_or(0, |i| i + 1);
                    let s = std::str::from_utf8(&b[..end]).map_err(|e| {
                        let start = e.valid_up_to();
                        // Python counts one byte where the text ends too early.
                        let (len, reason) = match e.error_len() {
                            None => (end - start, "unexpected end of data"),
                            Some(n) if n == 1 && !(0xc2..=0xf4).contains(&b[start]) => {
                                (1, "invalid start byte")
                            }
                            Some(n) => (n, "invalid continuation byte"),
                        };
                        Error::Codec {
                            encode: false,
                            encoding: "utf-8",
                            input: b[..end].iter().map(|&b| u32::from(b)).collect(),
                            start,
                            end: start + len,
                            reason: reason.into(),
                        }
                    })?;
                    Ok(Some(s.into()))
                })
                .collect::<Result<Vec<Value>>>()?;
            from_values(spec, src.shape(), &texts)
        }
        (DType::Timedelta(_), DType::VString(spec)) => {
            // The count of units alone, unlike the cast to `U`.
            let mut texts: Vec<Value> = Vec::with_capacity(src.len());
            src.for_each_scalar(|_, s| {
                texts.push(Some(match s {
                    Scalar::Timedelta(v, _) if v != crate::datetime::NAT => v.to_string().into(),
                    _ => "NaT".into(),
                }));
            })?;
            missing_values(src, spec, &mut texts);
            from_values(spec, src.shape(), &texts)
        }
        (_, DType::VString(spec)) => {
            let text = src.astype(DType::Str(0))?;
            let mut texts: Vec<Value> = text
                .to_strings()?
                .into_iter()
                .map(|s| Some(s.into()))
                .collect();
            missing_values(src, spec, &mut texts);
            from_values(spec, src.shape(), &texts)
        }
        (from, to) => Err(Error::CastError { from, to }),
    }
}

/// The dtype that `a` and `b`, one of them `StringDType`, promote to.
pub(crate) fn promote(a: DType, b: DType) -> Result<Option<DType>> {
    Ok(match (a, b) {
        (DType::VString(x), DType::VString(y)) => Some(DType::VString(x.merge(y)?)),
        (DType::VString(x), DType::Str(_)) | (DType::Str(_), DType::VString(x)) => {
            Some(DType::VString(x))
        }
        _ => None,
    })
}

/// The least strict rule that allows the cast.
pub(crate) fn cast_safety(from: DType, to: DType) -> Casting {
    match (from, to) {
        // Losing the missing value is unsafe; another `na_object` takes it over.
        (DType::VString(x), DType::VString(y)) => match (x.na, y.na) {
            (Some(_), None) => Casting::Unsafe,
            (a, b) if a == b => Casting::No,
            _ => Casting::Safe,
        },
        (DType::VString(_), DType::Str(_) | DType::Bytes(_) | DType::Bool) => Casting::SameKind,
        (DType::VString(_), DType::Opaque { .. }) | (DType::Opaque { .. }, DType::VString(_)) => {
            Casting::SameKind
        }
        (DType::VString(_), _) => Casting::Unsafe,
        _ => Casting::Safe,
    }
}

/// `NaT` is the missing value of a `StringDType` that has one, and a NaN number that of one whose
/// `na_object` is like NaN.
fn missing_values(src: &Array, spec: VString, texts: &mut [Value]) {
    let (nan, missing) = match (src.dtype(), spec.na) {
        (d, Some(na)) if d.is_time() => {
            let text = (na.kind == NaKind::Text).then(|| na.text());
            ("NaT", text)
        }
        (d, _) if d.is_float() && spec.nan_like() => ("nan", None),
        _ => return,
    };
    texts
        .iter_mut()
        .filter(|t| t.as_deref() == Some(nan))
        .for_each(|t| t.clone_from(&missing));
}

/// Where the elements of `a`, broadcast to `shape`, are missing values that are like NaN.
pub(crate) fn nan_places(a: &Array, shape: &[usize]) -> Result<Vec<bool>> {
    Ok(match a.dtype() {
        DType::VString(spec) if spec.nan_like() => values(&a.broadcast_to(shape)?)?
            .iter()
            .map(Option::is_none)
            .collect(),
        _ => vec![false; checked_count(shape).ok_or(Error::Overflow)?],
    })
}

/// The strings of an operand of a string ufunc, broadcast to `shape`, and its dtype if it is a
/// `StringDType`.
fn operand(a: &Array, shape: &[usize]) -> Result<(Option<VString>, Vec<Value>)> {
    let a = a.broadcast_to(shape)?;
    Ok(match a.dtype() {
        DType::VString(spec) => (Some(spec), values(&a)?),
        _ => {
            let texts = a.to_native()?.to_strings()?;
            (None, texts.into_iter().map(|s| Some(s.into())).collect())
        }
    })
}

fn refused(op: Ufunc, args: &[Input]) -> Error {
    let types: Vec<String> = args
        .iter()
        .map(|a| match a {
            Input::Array(a) => a.dtype().to_string(),
            Input::Scalar(s) => s.dtype().to_string(),
            Input::Int(_) => "int".into(),
            Input::Float(_) => "float".into(),
            Input::Complex(_) => "complex".into(),
        })
        .collect();
    Error::Type(format!(
        "ufunc '{}' did not contain a loop with signature matching types ({}) -> None",
        op.name().to_str().unwrap_or("this ufunc"),
        types.join(", ")
    ))
}

/// What `add` and the extremes make of two strings.
type Join = dyn Fn(&Arc<str>, &Arc<str>) -> Result<Arc<str>>;

/// `op` on operands of which one is a `StringDType`: comparisons, `add`, `multiply`, `maximum`,
/// `minimum` and `isnan`.
pub(crate) fn ufunc(op: Ufunc, args: &[Input], dtype: Option<DType>) -> Result<Array> {
    let refuse = || refused(op, args);
    if dtype.is_some_and(|d| !d.is_vstring() && d != DType::Bool) {
        return Err(refuse());
    }
    if let (Ufunc::Isnan, [Input::Array(a)]) = (op, args) {
        let nan = matches!(a.dtype(), DType::VString(s) if s.nan_like());
        let found: Vec<RawBool> = values(a)?
            .iter()
            .map(|v| (nan && v.is_none()).into())
            .collect();
        return Array::from_vec(found, a.shape());
    }
    if op == Ufunc::Multiply {
        return match args {
            [Input::Array(a), n] if a.dtype().is_vstring() => repeat(a, n, &refuse),
            [n, Input::Array(a)] if a.dtype().is_vstring() => repeat(a, n, &refuse),
            _ => Err(refuse()),
        };
    }
    let [Input::Array(a), Input::Array(b)] = args else {
        return Err(refuse());
    };
    let text = |d: DType| d.is_vstring() || matches!(d.native(), DType::Str(_));
    if !text(a.dtype()) || !text(b.dtype()) {
        return Err(refuse());
    }
    let shape = broadcast_many(&[a.shape(), b.shape()])?;
    let ((x, p), (y, q)) = (operand(a, &shape)?, operand(b, &shape)?);
    let spec = match (x, y) {
        (Some(x), Some(y)) => x.merge(y)?,
        (Some(s), None) | (None, Some(s)) => s,
        (None, None) => return Err(refuse()),
    };
    let nan = spec.nan_like();
    let pairs = p.iter().zip(&q);
    let compare = |keep: fn(Ordering) -> bool, symbol: &str| -> Result<Array> {
        let found = pairs
            .clone()
            .map(|(p, q)| match (p, q) {
                (Some(p), Some(q)) => Ok(keep(p.cmp(q))),
                _ if nan => Ok(false),
                _ => Err(Error::Value(format!(
                    "'{symbol}' not supported for null values that are not nan-like or strings."
                ))),
            })
            .map(|r| r.map(RawBool::from))
            .collect::<Result<Vec<_>>>()?;
        Array::from_vec(found, &shape)
    };
    let join = |f: &Join, verb: &str| {
        let found = pairs
            .clone()
            .map(|(p, q)| match (p, q) {
                (Some(p), Some(q)) => f(p, q).map(Some),
                _ if nan => Ok(None),
                _ => Err(Error::Value(format!(
                    "Cannot {verb} null that is not a nan-like value"
                ))),
            })
            .collect::<Result<Vec<Value>>>()?;
        from_values(spec, &shape, &found)
    };
    match op {
        // A missing NaN is unequal to everything; other missing values equal each other.
        Ufunc::Equal | Ufunc::NotEqual => {
            let want = op == Ufunc::Equal;
            let found: Vec<RawBool> = pairs
                .clone()
                .map(|(p, q)| match (p, q) {
                    (None, _) | (_, None) if nan => !want,
                    _ => (p == q) == want,
                })
                .map(Into::into)
                .collect();
            Array::from_vec(found, &shape)
        }
        Ufunc::Less => compare(Ordering::is_lt, "less"),
        Ufunc::LessEqual => compare(Ordering::is_le, "less_equal"),
        Ufunc::Greater => compare(Ordering::is_gt, "greater"),
        Ufunc::GreaterEqual => compare(Ordering::is_ge, "greater_equal"),
        Ufunc::Add => join(
            &|p, q| {
                crate::memory::check(p.len() + q.len(), 1)?;
                Ok([&**p, &**q].concat().into())
            },
            "add",
        ),
        Ufunc::Maximum | Ufunc::Fmax => {
            join(&|p, q| Ok(if p >= q { p } else { q }.clone()), "compare")
        }
        // A missing NaN sorts last, so the other string is the smaller one.
        Ufunc::Minimum | Ufunc::Fmin if nan => {
            let found: Vec<Value> = pairs
                .clone()
                .map(|(p, q)| match (p, q) {
                    (Some(p), Some(q)) => Some(p.min(q).clone()),
                    (p, q) => p.as_ref().or(q.as_ref()).cloned(),
                })
                .collect();
            from_values(spec, &shape, &found)
        }
        Ufunc::Minimum | Ufunc::Fmin => {
            join(&|p, q| Ok(if p <= q { p } else { q }.clone()), "compare")
        }
        _ => Err(refuse()),
    }
}

/// `multiply(a, n)`: each string `n` times, none for a negative `n`.
fn repeat(a: &Array, n: &Input, refuse: &dyn Fn() -> Error) -> Result<Array> {
    let DType::VString(spec) = a.dtype() else {
        return Err(refuse());
    };
    let n = match *n {
        Input::Array(n) => n.clone(),
        Input::Int(v) => Array::from_vec(vec![v], &[])?,
        Input::Scalar(s) => Array::from_scalar(s)?,
        _ => return Err(refuse()),
    };
    if !(n.dtype().is_integer() || n.dtype().is_bool()) {
        return Err(refuse());
    }
    let shape = broadcast_many(&[a.shape(), n.shape()])?;
    let unsigned = n.dtype().is_unsigned();
    let mut n = n
        .broadcast_to(&shape)?
        .astype(DType::I64)?
        .values::<i64>()?;
    if unsigned {
        // A `uint64` too large for `i64` wrapped: it is too large for any string.
        n.iter_mut().filter(|n| **n < 0).for_each(|n| *n = i64::MAX);
    }
    let mut total = 0usize;
    let found = values(&a.broadcast_to(&shape)?)?
        .iter()
        .zip(n)
        .map(|(s, n)| match s {
            Some(s) => {
                let n = usize::try_from(n).unwrap_or(0);
                let len = s.len().checked_mul(n);
                total = len
                    .and_then(|l| total.checked_add(l))
                    .filter(|&t| t < isize::MAX as usize)
                    .ok_or(Error::Overflow)?;
                crate::memory::check(total, 1)?;
                Ok(Some(if s.is_empty() {
                    s.clone()
                } else {
                    s.repeat(n).into()
                }))
            }
            None if spec.nan_like() => Ok(None),
            None => Err(Error::Type(
                "Cannot multiply null that is not a nan-like value".into(),
            )),
        })
        .collect::<Result<Vec<Value>>>()?;
    from_values(spec, &shape, &found)
}

/// The places of the missing strings of `a`, flat, which `equal_nan=False` keeps apart.
pub(crate) fn missing(a: &Array) -> Result<Vec<i64>> {
    let found = values(a)?;
    let nan = spec_of(a)?.nan_like();
    let at = (0..found.len()).filter(|&i| nan && found[i].is_none());
    Ok(at.map(|i| i as i64).collect())
}

/// The different strings of `a` in no promised order, for which a missing one needs no place among
/// the others: `numpy.unique(a, sorted=False)`.
pub(crate) fn unique_unsorted(a: &Array) -> Result<Array> {
    let mut found = values(a)?;
    found.sort_unstable_by(|x, y| (x.is_none(), x).cmp(&(y.is_none(), y)));
    found.dedup();
    from_values(spec_of(a)?, &[found.len()], &found)
}

fn uncomparable() -> Error {
    Error::value("Cannot compare null that is not a nan-like value")
}

/// For each of `arrays`, which have one dtype, an array of numbers that compare as the strings
/// do; a missing NaN is the greatest.
pub(crate) fn ranks(arrays: &[&Array]) -> Result<Vec<Array>> {
    ranked(arrays).map(|(ranks, _)| ranks)
}

/// [`ranks`], and the value of each rank.
fn ranked(arrays: &[&Array]) -> Result<(Vec<Array>, Vec<Value>)> {
    let nan = spec_of(arrays[0])?.nan_like();
    let mut all = Vec::new();
    for a in arrays {
        all.extend(values(a)?);
    }
    if !nan && all.iter().any(Option::is_none) {
        return Err(uncomparable());
    }
    // `None` is the missing NaN here, which sorts after every string.
    let key = |i: usize| (all[i].is_none(), &all[i]);
    let mut order: Vec<usize> = (0..all.len()).collect();
    order.sort_unstable_by(|&i, &j| key(i).cmp(&key(j)));
    let mut ranks = vec![0i64; all.len()];
    let mut by_rank: Vec<Value> = Vec::new();
    for &i in &order {
        if by_rank.last() != Some(&all[i]) {
            by_rank.push(all[i].clone());
        }
        ranks[i] = by_rank.len() as i64 - 1;
    }
    let mut at = 0;
    let ranks = arrays
        .iter()
        .map(|a| {
            let part = ranks[at..at + a.len()].to_vec();
            at += a.len();
            Array::from_vec(part, a.shape())
        })
        .collect::<Result<_>>()?;
    Ok((ranks, by_rank))
}

/// The position of each element of `shape`, taken in row-major order, in the shape that is left
/// without the `reduced` axes.
fn groups<'a>(shape: &'a [usize], reduced: &'a [bool]) -> impl Iterator<Item = usize> + 'a {
    (0..shape.iter().product()).map(move |flat: usize| {
        let (mut rest, mut at, mut step) = (flat, 0, 1);
        for (&n, &gone) in shape.iter().zip(reduced).rev() {
            if !gone {
                at += rest % n * step;
                step *= n;
            }
            rest /= n;
        }
        at
    })
}

/// Appends the string `v` to `to`; a missing NaN stays.
fn append(to: &mut Option<String>, v: &Value, spec: VString) -> Result<()> {
    match (to.as_mut(), v) {
        (Some(to), Some(v)) => {
            crate::memory::check(to.len() + v.len(), 1)?;
            to.push_str(v);
        }
        _ if spec.nan_like() => *to = None,
        _ => {
            return Err(Error::value("Cannot add null that is not a nan-like value"));
        }
    }
    Ok(())
}

/// `what` over `axes` of a `StringDType` array: `max`, `min`, their positions, `sum` (the strings
/// joined), `any` and `all`.
pub(crate) fn reduce(
    a: &Array,
    what: Reduction,
    axes: Option<&[isize]>,
    opts: ReduceOptions<'_>,
) -> Result<Array> {
    let spec = spec_of(a)?;
    let out = opts.out();
    let found = match what {
        Reduction::Any | Reduction::All => {
            return crate::reduce::reduce_with(&a.astype(DType::Bool)?, what, axes, opts);
        }
        Reduction::Argmax | Reduction::Argmin => {
            let rank = ranks(&[a])?.remove(0);
            return crate::reduce::reduce_with(&rank, what, axes, opts);
        }
        Reduction::Max | Reduction::Min | Reduction::Fmax | Reduction::Fmin => {
            if opts.initial.is_some() {
                return Err(Error::NotImplemented("initial= for strings"));
            }
            let (rank, by_rank) = ranked(&[a])?;
            let opts = ReduceOptions {
                out: None,
                dtype: None,
                ..opts.dup()
            };
            let best = crate::reduce::reduce_with(&rank[0], what, axes, opts)?;
            let found: Vec<Value> = best
                .values::<i64>()?
                .into_iter()
                .map(|r| by_rank.get(r as usize).cloned().ok_or(Error::InvalidValue))
                .collect::<Result<_>>()?;
            from_values(spec, best.shape(), &found)?
        }
        Reduction::Sum => {
            if opts.initial.is_some() {
                return Err(Error::NotImplemented("initial= for strings"));
            }
            let mut reduced = vec![axes.is_none(); a.ndim()];
            for &axis in axes.unwrap_or_default() {
                reduced[resolve_axis(axis, a.ndim())?] = true;
            }
            let kept = a.shape().iter().zip(&reduced);
            let shape: Vec<usize> = kept
                .filter_map(|(&n, &gone)| match gone {
                    false => Some(n),
                    true => opts.keepdims.then_some(1),
                })
                .collect();
            let chosen = opts
                .where_
                .map(|w| w.broadcast_to(a.shape())?.values::<RawBool>())
                .transpose()?;
            let n = checked_count(&shape).ok_or(Error::Overflow)?;
            crate::memory::fits::<String>(n)?;
            let mut sums = vec![Some(String::new()); n];
            for (i, (v, g)) in values(a)?
                .iter()
                .zip(groups(a.shape(), &reduced))
                .enumerate()
            {
                if chosen.as_ref().is_none_or(|c| c[i].0 != 0) {
                    append(&mut sums[g], v, spec)?;
                }
            }
            let sums: Vec<Value> = sums.into_iter().map(|s| s.map(Into::into)).collect();
            from_values(spec, &shape, &sums)?
        }
        _ => return crate::element::no_reduction(a, what),
    };
    match out {
        Some(out) => {
            crate::manip::copyto(ArrayMut::alias(out), &found, Casting::SameKind, None)?;
            Ok(out.clone())
        }
        None => Ok(found),
    }
}

/// `cumsum`: the strings joined so far, along `axis` or all of them.
pub(crate) fn cumulate(a: &Array, axis: Option<isize>, opts: ReduceOptions<'_>) -> Result<Array> {
    let spec = spec_of(a)?;
    let flat;
    let (a, axis) = match axis {
        Some(axis) => (a, resolve_axis(axis, a.ndim())?),
        None => {
            flat = a.ravel(Order::C)?;
            (&flat, 0)
        }
    };
    let mut reduced = vec![false; a.ndim()];
    reduced[axis] = true;
    let lines = a.len() / a.shape()[axis].max(1);
    let mut sums = vec![Some(String::new()); lines];
    let found = values(a)?
        .iter()
        .zip(groups(a.shape(), &reduced))
        .map(|(v, g)| {
            append(&mut sums[g], v, spec)?;
            crate::memory::check(sums[g].as_ref().map_or(0, String::len), 1)?;
            Ok(sums[g].as_deref().map(Into::into))
        })
        .collect::<Result<Vec<Value>>>()?;
    let found = from_values(spec, a.shape(), &found)?;
    match opts.out() {
        Some(out) => {
            crate::manip::copyto(ArrayMut::alias(out), &found, Casting::SameKind, None)?;
            Ok(out.clone())
        }
        None => Ok(found),
    }
}

/// The elements of the 1-d `a` as `numpy.array2string` writes them.
pub(crate) fn words(a: &Array, _o: &PrintOptions) -> Result<Vec<String>> {
    let spec = spec_of(a)?;
    Ok(values(a)?
        .iter()
        .map(|v| match v {
            Some(s) => crate::strings::quote(s),
            None => spec.na.map_or_else(String::new, |na| na.repr().to_string()),
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Order;

    /// An element is a number read against its own array's table, so moving elements between
    /// arrays has to carry the strings.
    #[test]
    fn strings_follow_their_elements() {
        let spec = VString::default();
        let make = |v: &[&str]| {
            let v: Vec<_> = v.iter().map(Some).collect();
            Array::from_vstrings(spec, &v, &[v.len()]).unwrap()
        };
        let a = make(&["x", "a string far longer than one element"]);
        let b = Array::zeros(DType::VString(spec), &[2], Order::C).unwrap();
        assert_eq!(b.to_vstrings().unwrap(), vec![Some(String::new()); 2]);
        crate::kernels::shape::copy_into(&a, &b).unwrap();
        assert_eq!(a.to_vstrings().unwrap(), b.to_vstrings().unwrap());

        let joined = crate::shape::concatenate(&[&a, &make(&["y"])], Some(0)).unwrap();
        let read: Vec<_> = joined
            .to_vstrings()
            .unwrap()
            .into_iter()
            .flatten()
            .collect();
        assert_eq!(&*read[2], "y");
        assert_eq!(&*read[0], "x");
    }
}
