//! `numpy.isnat`, `datetime_as_string`, `datetime_data` and the business day functions.
#![forbid(unsafe_code)]

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use numers::busday::{self, BusdayCalendar, Roll};
use numers::{Array, Casting, DType, datetime};

use crate::array::result;
use crate::convert::to_array;
use crate::dtype::to_dtype;
use crate::error::guard;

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

fn calendar(
    py: Python<'_>,
    weekmask: &Obj<'_>,
    holidays: Option<&Obj<'_>>,
) -> PyResult<BusdayCalendar> {
    let err = |e| crate::error::to_py(py, e, "busdaycalendar");
    let mask = if let Ok(text) = weekmask.extract::<String>() {
        BusdayCalendar::parse_weekmask(&text).map_err(err)?
    } else {
        let m = arr(weekmask)?;
        let v: Vec<i64> = m
            .astype(DType::I64)
            .map_err(err)?
            .to_vec()
            .unwrap_or_default();
        let mut mask = [false; 7];
        if m.ndim() != 1 || v.len() != 7 || v.iter().any(|&x| x != 0 && x != 1) {
            return Err(PyValueError::new_err(
                "A business day weekmask array must have length 7",
            ));
        }
        for (m, x) in mask.iter_mut().zip(v) {
            *m = x == 1;
        }
        mask
    };
    let days: Vec<i64> = match holidays.filter(|h| !h.is_none()) {
        None => Vec::new(),
        Some(h) => {
            let a = arr(h)?;
            let d = busday::days(&a).map_err(err)?;
            d.view_as(DType::I64)
                .map_err(err)?
                .to_vec()
                .unwrap_or_default()
        }
    };
    BusdayCalendar::new(mask, &days).map_err(err)
}

/// The calendar: `(weekmask, holidays)` as a bool and an `M8[D]` array.
#[pyfunction]
#[pyo3(signature = (weekmask, holidays=None))]
pub fn _busdaycalendar(
    py: Python<'_>,
    weekmask: &Obj<'_>,
    holidays: Option<&Obj<'_>>,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let cal = calendar(py, weekmask, holidays)?;
    let err = |e| crate::error::to_py(py, e, "busdaycalendar");
    let mask = Array::from_vec(
        cal.weekmask()
            .iter()
            .map(|&b| numers::RawBool::from(b))
            .collect(),
        &[7],
    )
    .map_err(err)?;
    let days = Array::from_vec(cal.holidays().to_vec(), &[cal.holidays().len()])
        .and_then(|a| a.view_as(DType::parse("M8[D]")?))
        .map_err(err)?;
    let wrap =
        |a| -> PyResult<Py<PyAny>> { Ok(Py::new(py, crate::array::PyArray::new(a))?.into_any()) };
    Ok((wrap(mask)?, wrap(days)?))
}

#[pyfunction]
#[pyo3(signature = (dates, offsets, roll="raise", weekmask=None, holidays=None))]
pub fn _busday_offset(
    py: Python<'_>,
    dates: &Obj<'_>,
    offsets: &Obj<'_>,
    roll: &str,
    weekmask: Option<&Obj<'_>>,
    holidays: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let roll = Roll::parse(roll).map_err(|e| crate::error::to_py(py, e, "busday_offset"))?;
    let cal = default_calendar(py, weekmask, holidays)?;
    let (d, o) = (arr(dates)?, arr(offsets)?);
    let r = guard(py, "busday_offset", || {
        busday::busday_offset(&d, &o, roll, &cal)
    })?;
    result(py, r, None)
}

fn default_calendar(
    py: Python<'_>,
    weekmask: Option<&Obj<'_>>,
    holidays: Option<&Obj<'_>>,
) -> PyResult<BusdayCalendar> {
    match weekmask {
        Some(w) => calendar(py, w, holidays),
        None => calendar(
            py,
            pyo3::types::PyString::new(py, "1111100").as_any(),
            holidays,
        ),
    }
}

#[pyfunction]
#[pyo3(signature = (begindates, enddates, weekmask=None, holidays=None))]
pub fn _busday_count(
    py: Python<'_>,
    begindates: &Obj<'_>,
    enddates: &Obj<'_>,
    weekmask: Option<&Obj<'_>>,
    holidays: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let cal = default_calendar(py, weekmask, holidays)?;
    let (b, e) = (arr(begindates)?, arr(enddates)?);
    let r = guard(py, "busday_count", || busday::busday_count(&b, &e, &cal))?;
    result(py, r, None)
}

#[pyfunction]
#[pyo3(signature = (dates, weekmask=None, holidays=None))]
pub fn _is_busday(
    py: Python<'_>,
    dates: &Obj<'_>,
    weekmask: Option<&Obj<'_>>,
    holidays: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let cal = default_calendar(py, weekmask, holidays)?;
    let d = arr(dates)?;
    let r = guard(py, "is_busday", || busday::is_busday(&d, &cal))?;
    result(py, r, None)
}
