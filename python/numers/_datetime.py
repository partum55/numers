"""``isnat``, ``datetime_as_string``, ``datetime_data`` and the business day functions."""

from . import _numers
from ._numers import busday_count, busday_offset, busdaycalendar, datetime_data, is_busday

__all__ = ["busday_count", "busday_offset", "busdaycalendar", "datetime_as_string", "datetime_data", "is_busday",
           "isnat"]


def isnat(x, /):
    """Whether each element of a datetime or timedelta array is NaT."""
    return _numers._isnat(x)


def datetime_as_string(arr, unit=None, timezone="naive", casting="same_kind"):
    """The datetimes of ``arr`` as ISO 8601 text; ``timezone`` is ``'naive'`` or ``'UTC'``."""
    return _numers._datetime_as_string(arr, unit, timezone, casting)
