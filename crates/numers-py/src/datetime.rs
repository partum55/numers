//! `numpy.isnat`, `datetime_as_string`, `datetime_data` and the business day functions.
#![forbid(unsafe_code)]

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use numers::busday::{self, BusdayCalendar, Roll, Weekmask};
use numers::{Array, Casting, DType, datetime};

use crate::array::{PyArray, result};
use crate::convert::to_array;
use crate::dtype::to_dtype;
use crate::error::guard;
use crate::ffi::shared_mut;

type Obj<'py> = Bound<'py, PyAny>;

fn arr(o: &Obj<'_>) -> PyResult<Array> {
    Ok(to_array(o, None)?.0)
}

#[pyfunction]
pub fn _isnat(py: Python<'_>, x: &Obj<'_>) -> PyResult<Py<PyAny>> {
    let a = arr(x)?;
    result(py, guard(py, "isnat", || datetime::isnat(&a))?, None)
}

#[pyfunction]
#[pyo3(signature = (arr_, unit=None, timezone="naive", casting="same_kind"))]
pub fn _datetime_as_string(
    py: Python<'_>,
    arr_: &Obj<'_>,
    unit: Option<String>,
    timezone: &str,
    casting: &str,
) -> PyResult<Py<PyAny>> {
    let utc = match timezone {
        "naive" => false,
        "UTC" => true,
        "local" => {
            return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                "numers does not support datetime_as_string with timezone='local'",
            ));
        }
        _ => {
            return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                "numers does not support time zones other than 'naive' and 'UTC'",
            ));
        }
    };
    let casting = match casting {
        "no" => Casting::No,
        "equiv" => Casting::Equiv,
        "safe" => Casting::Safe,
        "same_kind" => Casting::SameKind,
        "unsafe" => Casting::Unsafe,
        _ => {
            return Err(PyValueError::new_err(
                "casting must be one of 'no', 'equiv', 'safe', 'same_kind', or 'unsafe'",
            ));
        }
    };
    let a = arr(arr_)?;
    let r = guard(py, "datetime_as_string", || {
        datetime::datetime_as_string(&a, unit.as_deref(), utc, casting)
    })?;
    result(py, r, None)
}

/// `(unit, count)` of a datetime or timedelta dtype.
#[pyfunction]
pub fn datetime_data(dtype: &Obj<'_>) -> PyResult<(String, u32)> {
    match to_dtype(dtype)? {
        DType::Datetime(u) | DType::Timedelta(u) => Ok((u.base().symbol().into(), u.count())),
        _ => Err(pyo3::exceptions::PyTypeError::new_err(
            "cannot get datetime metadata from non-datetime type",
        )),
    }
}

/// `obj` as an array: arrays as they are, other objects made in `dtype`, as NumPy's business
/// day functions read their arguments.
fn arr_in(o: &Obj<'_>, dtype: &str) -> PyResult<Array> {
    let dtype = DType::parse(dtype).expect("a valid dtype");
    Ok(to_array(o, Some(dtype))?.0)
}

/// `numpy.busdaycalendar`.
#[pyclass(name = "busdaycalendar", module = "numers", frozen)]
pub struct PyBusdayCalendar {
    inner: BusdayCalendar,
}

/// The weekmask argument as text or an array, and the holidays as dates.
fn calendar_args(
    weekmask: Option<&Obj<'_>>,
    holidays: Option<&Obj<'_>>,
) -> PyResult<(Option<String>, Option<Array>, Option<Array>)> {
    let weekmask = weekmask.filter(|w| !w.is_none());
    let text = weekmask.and_then(|w| w.extract::<String>().ok());
    let mask = match (weekmask, &text) {
        (Some(w), None) => Some(arr(w)?),
        _ => None,
    };
    let days = holidays
        .filter(|h| !h.is_none())
        .map(|h| arr_in(h, "M8[D]"))
        .transpose()?;
    Ok((text, mask, days))
}

fn weekmask_of<'a>(text: &'a Option<String>, mask: &'a Option<Array>) -> Option<Weekmask<'a>> {
    match (text, mask) {
        (Some(t), _) => Some(Weekmask::Text(t)),
        (None, Some(a)) => Some(Weekmask::Array(a)),
        _ => None,
    }
}

#[pymethods]
impl PyBusdayCalendar {
    #[new]
    #[pyo3(signature = (weekmask=None, holidays=None))]
    fn new(
        py: Python<'_>,
        weekmask: Option<&Obj<'_>>,
        holidays: Option<&Obj<'_>>,
    ) -> PyResult<Self> {
        let (text, mask, days) = calendar_args(weekmask, holidays)?;
        let inner = guard(py, "busdaycalendar", || {
            BusdayCalendar::from_args(weekmask_of(&text, &mask), days.as_ref())
        })?;
        Ok(PyBusdayCalendar { inner })
    }

    #[getter]
    fn weekmask(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let mask = self.inner.weekmask().map(numers::RawBool::from);
        let a = guard(py, "busdaycalendar", || {
            Array::from_vec(mask.to_vec(), &[7])
        })?;
        Ok(Py::new(py, crate::array::PyArray::new(a))?.into_any())
    }

    #[getter]
    fn holidays(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let h = self.inner.holidays();
        let a = guard(py, "busdaycalendar", || {
            Array::from_vec(h.to_vec(), &[h.len()])?.view_as(DType::parse("M8[D]")?)
        })?;
        Ok(Py::new(py, crate::array::PyArray::new(a))?.into_any())
    }
}

/// The calendar of a business day function, and its `out=`.
fn calendar(
    py: Python<'_>,
    func: &str,
    weekmask: Option<&Obj<'_>>,
    holidays: Option<&Obj<'_>>,
    busdaycal: Option<&Bound<'_, PyBusdayCalendar>>,
) -> PyResult<BusdayCalendar> {
    let (text, mask, days) = calendar_args(weekmask, holidays)?;
    let cal = busdaycal.map(|c| &c.get().inner);
    guard(py, func, || {
        BusdayCalendar::choose(weekmask_of(&text, &mask), days.as_ref(), cal, func)
    })
}

fn out_array(out: Option<&Bound<'_, PyArray>>) -> Option<Array> {
    out.map(|o| o.borrow().inner.clone())
}

/// The dates moved by a number of business days, after rolling them to a business day.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.busday_offset.html
#[pyfunction]
#[pyo3(signature = (dates, offsets, roll="raise", weekmask=None, holidays=None, busdaycal=None, out=None))]
#[allow(clippy::too_many_arguments)]
pub fn busday_offset(
    py: Python<'_>,
    dates: &Obj<'_>,
    offsets: &Obj<'_>,
    roll: &str,
    weekmask: Option<&Obj<'_>>,
    holidays: Option<&Obj<'_>>,
    busdaycal: Option<&Bound<'_, PyBusdayCalendar>>,
    out: Option<Bound<'_, PyArray>>,
) -> PyResult<Py<PyAny>> {
    let roll = Roll::parse(roll).map_err(|e| crate::error::to_py(py, e, "busday_offset"))?;
    let cal = calendar(py, "busday_offset", weekmask, holidays, busdaycal)?;
    let (d, o) = (arr_in(dates, "M8")?, arr_in(offsets, "i8")?);
    let o_arr = out_array(out.as_ref());
    let r = guard(py, "busday_offset", || {
        busday::busday_offset(&d, &o, roll, &cal, o_arr.as_ref().map(shared_mut))
    })?;
    result(py, r, out)
}

/// The number of business days from each begin date up to, not including, each end date.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.busday_count.html
#[pyfunction]
#[pyo3(signature = (begindates, enddates, weekmask=None, holidays=None, busdaycal=None, out=None))]
pub fn busday_count(
    py: Python<'_>,
    begindates: &Obj<'_>,
    enddates: &Obj<'_>,
    weekmask: Option<&Obj<'_>>,
    holidays: Option<&Obj<'_>>,
    busdaycal: Option<&Bound<'_, PyBusdayCalendar>>,
    out: Option<Bound<'_, PyArray>>,
) -> PyResult<Py<PyAny>> {
    let cal = calendar(py, "busday_count", weekmask, holidays, busdaycal)?;
    let (b, e) = (arr_in(begindates, "M8")?, arr_in(enddates, "M8")?);
    let o_arr = out_array(out.as_ref());
    let r = guard(py, "busday_count", || {
        busday::busday_count(&b, &e, &cal, o_arr.as_ref().map(shared_mut))
    })?;
    result(py, r, out)
}

/// Whether each date is a business day.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.is_busday.html
#[pyfunction]
#[pyo3(signature = (dates, weekmask=None, holidays=None, busdaycal=None, out=None))]
pub fn is_busday(
    py: Python<'_>,
    dates: &Obj<'_>,
    weekmask: Option<&Obj<'_>>,
    holidays: Option<&Obj<'_>>,
    busdaycal: Option<&Bound<'_, PyBusdayCalendar>>,
    out: Option<Bound<'_, PyArray>>,
) -> PyResult<Py<PyAny>> {
    let cal = calendar(py, "is_busday", weekmask, holidays, busdaycal)?;
    let d = arr_in(dates, "M8")?;
    let o_arr = out_array(out.as_ref());
    let r = guard(py, "is_busday", || {
        busday::is_busday(&d, &cal, o_arr.as_ref().map(shared_mut))
    })?;
    result(py, r, out)
}
