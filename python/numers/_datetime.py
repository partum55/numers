"""``datetime_as_string``, ``datetime_data`` and the business day functions."""

from . import _numers
from ._numers import busday_count, busday_offset, busdaycalendar, datetime_data, is_busday

__all__ = ["busday_count", "busday_offset", "busdaycalendar", "datetime_as_string", "datetime_data", "is_busday"]


def _in_zone(arr, unit, zone, casting):
    """The strings of ``datetime_as_string`` in local time (``zone`` is ``None``) or that of a ``tzinfo``."""
    from datetime import UTC, datetime, timedelta
    from . import array, asarray, timedelta64
    a = asarray(arr)
    naive = _numers._datetime_as_string(a, unit, "naive", casting)
    if unit is None or unit == "auto":
        unit = _numers.dtype(a.dtype).str.partition("[")[2].rstrip("]").lstrip("0123456789")
    dated = unit in ("Y", "M", "W", "D")
    if dated and casting != "unsafe":
        raise TypeError("Cannot create a local timezone-based date string from a NumPy datetime without forcing "
                        "'unsafe' casting")
    minutes, texts = a.astype("M8[m]").ravel(), []
    for t, m in zip(a.ravel(), minutes.astype("i8").tolist()):
        if m == -2**63:
            texts.append("NaT")
            continue
        at = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(minutes=m)
        off = at.astimezone(zone).utcoffset() // timedelta(minutes=1)
        text = str(_numers._datetime_as_string(t + timedelta64(off, "m"), unit, "naive", "unsafe"))
        texts.append(text if dated else f"{text}{'-' if off < 0 else '+'}{abs(off) // 60:02}{abs(off) % 60:02}")
    if a.ndim == 0:
        return array(texts[0])[()]
    return array(texts, dtype=f"U{naive.dtype.itemsize // 4 + 4}").reshape(a.shape)


def datetime_as_string(arr, unit=None, timezone="naive", casting="same_kind"):
    """The datetimes of ``arr`` as ISO 8601 text; ``timezone`` is ``'naive'`` or ``'UTC'``."""
    if timezone == "local" or not isinstance(timezone, str):
        return _in_zone(arr, unit, None if timezone == "local" else timezone, casting)
    return _numers._datetime_as_string(arr, unit, timezone, casting)
