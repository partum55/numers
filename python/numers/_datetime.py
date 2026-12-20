"""``isnat``, ``datetime_as_string``, ``datetime_data`` and the business day functions."""

from . import _numers
from ._numers import datetime_data

__all__ = ["busday_count", "busday_offset", "busdaycalendar", "datetime_as_string", "datetime_data", "is_busday",
           "isnat"]


def isnat(x, /):
    """Whether each element of a datetime or timedelta array is NaT."""
    return _numers._isnat(x)


def datetime_as_string(arr, unit=None, timezone="naive", casting="same_kind"):
    """The datetimes of ``arr`` as ISO 8601 text; ``timezone`` is ``'naive'`` or ``'UTC'``."""
    return _numers._datetime_as_string(arr, unit, timezone, casting)


class busdaycalendar:
    """The days of the week that are business days, and the holidays."""

    def __init__(self, weekmask="1111100", holidays=None):
        self._mask, self._holidays = _numers._busdaycalendar(weekmask, holidays)

    @property
    def weekmask(self):
        return self._mask.copy()

    @property
    def holidays(self):
        return self._holidays.copy()


def _calendar(weekmask, holidays, busdaycal):
    if busdaycal is None:
        return weekmask, holidays
    if weekmask is not None or holidays is not None:
        raise ValueError("Cannot supply both the weekmask/holidays and the busdaycal parameters")
    return busdaycal._mask, busdaycal._holidays


def _out(r, out):
    if out is None:
        return r
    from ._indexing import copyto
    copyto(out, r)
    return out


def busday_offset(dates, offsets, roll="raise", weekmask=None, holidays=None, busdaycal=None, out=None):
    """``dates`` rolled to business days by ``roll``, then moved by ``offsets`` business days."""
    r = _numers._busday_offset(dates, offsets, roll, *_calendar(weekmask, holidays, busdaycal))
    return _out(r, out)


def busday_count(begindates, enddates, weekmask=None, holidays=None, busdaycal=None, out=None):
    """Business days from each of ``begindates`` up to (not including) ``enddates``."""
    r = _numers._busday_count(begindates, enddates, *_calendar(weekmask, holidays, busdaycal))
    return _out(r, out)


def is_busday(dates, weekmask=None, holidays=None, busdaycal=None, out=None):
    """Whether each of ``dates`` is a business day."""
    return _out(_numers._is_busday(dates, *_calendar(weekmask, holidays, busdaycal)), out)
