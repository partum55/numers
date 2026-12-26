"""datetime64 and timedelta64 against NumPy: casts, arithmetic, reductions, sorting and the
datetime and business day functions."""

import datetime
import warnings

import numers
import numpy
import pytest


def D(np):
    return np.array(["2020-01-02", "NaT", "1969-12-31T05", "0001-03-01T23"], "M8[h]")


def T(np):
    return np.array([1, -22, "NaT", 7, -6], "m8[s]")


def show(x):
    """What a result is, for comparing: dtype, shape, values and whether it is an array."""
    if isinstance(x, tuple):
        return tuple(show(v) for v in x)
    if hasattr(x, "dtype") and hasattr(x, "tolist"):
        return str(x.dtype), x.shape, repr(x.tolist()), isinstance(x, (numpy.ndarray, numers.Array))
    return x


def calendar_parts(c):
    return c.weekmask, c.holidays


CASES = {
    "M8 to D": lambda np: D(np).astype("M8[D]"),
    "M8 to ns": lambda np: D(np).astype("M8[ns]"),
    "M8 to M": lambda np: D(np).astype("M8[M]"),
    "M8 to 6h": lambda np: D(np).astype("M8[6h]"),
    "M8 to int": lambda np: D(np).astype("i8"),
    "M8 to float": lambda np: D(np).astype("f8"),
    "M8 to bool": lambda np: D(np).astype(bool),
    "M8 to str": lambda np: D(np).astype("U"),
    "M8 to bytes": lambda np: D(np).astype("S"),
    "m8 to str": lambda np: T(np).astype("U"),
    "m8 to float": lambda np: T(np).astype("f8"),
    "m8 to ms": lambda np: T(np).astype("m8[ms]"),
    "m8 to m": lambda np: T(np).astype("m8[m]"),
    "m8 to bool": lambda np: T(np).astype(bool),
    "float to m8": lambda np: np.array([1.5, -2.5, np.nan]).astype("m8[s]"),
    "int to M8": lambda np: np.array([1, -1]).astype("M8[D]"),
    "bool to m8": lambda np: np.array([True, False]).astype("m8[s]"),
    "str to M8": lambda np: np.array(["2020-01", "2020-01-02T03"]).astype("M8"),
    "str to M8 s": lambda np: np.array(["2020-01", "NaT"]).astype("M8[s]"),
    "str to m8": lambda np: np.array(["5", "NaT"]).astype("m8[s]"),
    "M8 - M8": lambda np: D(np) - np.datetime64("2020-01-01"),
    "M8 + m8": lambda np: D(np) + np.timedelta64(30, "m"),
    "m8 + M8": lambda np: np.timedelta64(30, "m") + D(np),
    "M8 - m8": lambda np: D(np) - np.timedelta64(1, "D"),
    "M8 + int": lambda np: D(np) + 2,
    "m8 + m8": lambda np: T(np) + np.timedelta64(1, "ms"),
    "m8 - m8": lambda np: T(np) - T(np)[::-1],
    "m8 * int": lambda np: T(np) * 3,
    "int * m8": lambda np: 3 * T(np),
    "m8 * float": lambda np: T(np) * 1.5,
    "m8 / m8": lambda np: T(np) / np.timedelta64(2, "s"),
    "m8 / int": lambda np: T(np) / 4,
    "m8 / float": lambda np: T(np) / 2.5,
    "m8 // m8": lambda np: T(np) // np.timedelta64(3, "s"),
    "m8 // int": lambda np: T(np) // 4,
    "m8 % m8": lambda np: T(np) % np.timedelta64(3, "s"),
    "m8 % m8 ms": lambda np: T(np) % np.timedelta64(700, "ms"),
    "divmod": lambda np: np.divmod(T(np), np.timedelta64(3, "s")),
    "abs": lambda np: abs(T(np)),
    "negative": lambda np: -T(np),
    "sign": lambda np: np.sign(T(np)),
    "less": lambda np: D(np) < np.datetime64("2020"),
    "equal": lambda np: D(np) == D(np),
    "not equal": lambda np: D(np) != D(np),
    "greater_equal m8": lambda np: T(np) >= np.timedelta64(0, "s"),
    "maximum": lambda np: np.maximum(T(np), np.timedelta64(0, "s")),
    "fmin": lambda np: np.fmin(D(np), np.datetime64("2000")),
    "min": lambda np: D(np).min(),
    "min no NaT": lambda np: D(np)[[0, 2, 3]].min(),
    "max": lambda np: T(np).max(),
    "argmax": lambda np: T(np).argmax(),
    "sum": lambda np: T(np).sum(),
    "sum no NaT": lambda np: T(np)[[0, 1, 3]].sum(),
    "mean": lambda np: T(np)[[0, 1, 3]].mean(),
    "cumsum": lambda np: T(np).cumsum(),
    "sort": lambda np: np.sort(D(np)),
    "argsort": lambda np: np.argsort(T(np), kind="stable"),
    "unique": lambda np: np.unique(np.concatenate([D(np), D(np)])),
    "searchsorted": lambda np: np.searchsorted(np.sort(T(np)), np.array([0, 100], "m8[s]")),
    "isnat": lambda np: np.isnat(D(np)),
    "isnat m8": lambda np: np.isnat(T(np)),
    "as string": lambda np: np.datetime_as_string(D(np)),
    "as string m": lambda np: np.datetime_as_string(D(np), unit="m"),
    "as string auto": lambda np: np.datetime_as_string(D(np), unit="auto"),
    "as string UTC": lambda np: np.datetime_as_string(D(np), timezone="UTC"),
    "as string D UTC": lambda np: np.datetime_as_string(D(np).astype("M8[D]"), timezone="UTC"),
    "datetime_data": lambda np: np.datetime_data(D(np).dtype),
    "datetime_data 25s": lambda np: np.datetime_data(np.dtype("m8[25s]")),
    "busday_count": lambda np: np.busday_count("2020-01-01", ["2020-02-01", "2019-12-01", "2020-01-01"]),
    "busday_offset": lambda np: np.busday_offset("2020-01-04", [0, 1, -3, 20], roll="forward"),
    "busday_offset backward": lambda np: np.busday_offset("2020-01-04", [0, 1, -3], roll="backward"),
    "busday_offset following": lambda np: np.busday_offset("2020-05-31", 0, roll="modifiedfollowing"),
    "busday_offset mf": lambda np: np.busday_offset("2020-02-29", 0, roll="modifiedfollowing"),
    "busday_offset mp": lambda np: np.busday_offset("2020-02-01", 0, roll="modifiedpreceding"),
    "busday_offset nat": lambda np: np.busday_offset(["2020-02-01", "NaT"], 1, roll="nat"),
    "busday_offset holidays": lambda np: np.busday_offset("2020-12-23", [1, 2, 5, -1],
                                                          holidays=["2020-12-25", "2021-01-01", "2020-12-26"]),
    "is_busday": lambda np: np.is_busday(["2020-01-01", "2020-01-04", "2020-01-06"], holidays=["2020-01-01"]),
    "is_busday weekmask": lambda np: np.is_busday(np.arange("2020-01-01", "2020-01-08", dtype="M8[D]"),
                                                  weekmask=[1, 0, 1, 0, 1, 1, 0]),
    "busdaycalendar": lambda np: calendar_parts(
        np.busdaycalendar(weekmask="Mon Tue", holidays=["2020-01-07", "2020-01-06", "NaT", "2020-01-08"])),
    "busdaycal": lambda np: np.busday_count("2020-01-01", "2020-03-01", busdaycal=np.busdaycalendar(weekmask="1010100")),
    "arange M8": lambda np: np.arange("2020-01-01", "2020-01-05", dtype="M8[D]"),
    "arange M8 count": lambda np: np.arange("2020-01-01", 3, dtype="M8[D]"),
    "arange M8 scalars": lambda np: np.arange(np.datetime64("2020-01-01"), np.datetime64("2020-01-03T00"),
                                              np.timedelta64(12, "h")),
    "arange m8": lambda np: np.arange(np.timedelta64(0, "s"), np.timedelta64(5, "s"), np.timedelta64(2, "s")),
    "today": lambda np: np.datetime64("today").dtype,
    "now": lambda np: np.datetime64("now").dtype,
    "now array": lambda np: np.array(["now"], "M8").dtype,
    "scalar M8 - M8": lambda np: np.datetime64("2020-01-03") - np.datetime64("2020-01-01"),
    "scalar m8 / m8": lambda np: np.timedelta64(3, "D") / np.timedelta64(1, "h"),
    # Regressions from review.
    "m8 * huge float": lambda np: np.array([3, 2**60], "m8[s]") * 1e10,
    "huge float to m8": lambda np: np.array([1e30, -1e30]).astype("m8[s]"),
    "m8 Y to D": lambda np: np.array([1, -1], "m8[Y]").astype("m8[D]"),
    "m8 M to s": lambda np: np.array([1], "m8[M]").astype("m8[s]"),
    "m8 D to M": lambda np: np.array([1, -1], "m8[D]").astype("m8[M]"),
    "m8 Y to D unsafe": lambda np: np.array([1], "m8[Y]").astype("m8[D]", casting="unsafe"),
    "busday_count empty": lambda np: np.busday_count([], []),
    "is_busday empty": lambda np: np.is_busday([]),
    "arange m8 stop only": lambda np: np.arange(5, dtype="m8[s]"),
    "arange M8 text stop": lambda np: np.arange(np.datetime64("2020-01-01"), "2020-01-03"),
    "unique NaT apart": lambda np: np.unique(np.array([1, "NaT", "NaT"], "m8[s]"), equal_nan=False,
                                             return_index=True, return_inverse=True, return_counts=True),
    "weekmask half": lambda np: np.busdaycalendar(weekmask=np.array([1, 1, 1, 1, 1, 0, 0.5])).weekmask,
    "weekmask twos": lambda np: np.busday_count("2020-01-01", "2020-02-01", weekmask=[2, 0, 1, 0, 1, 0, 1]),
    "holidays in hours": lambda np: np.busday_count("2020-01-01", "2020-02-01", holidays=["2020-01-01T10"]),
    "M8 == int": lambda np: (np.array(["2020"], "M8[s]") == 5, np.array(["2020"], "M8[s]") != 5),
    "M8 == m8": lambda np: np.array(["2020"], "M8[s]") == np.array([5], "m8[s]"),
    "M8 == str": lambda np: np.array(["2020"], "M8[D]") == "2020-01-01",
    "array_equal M8 int": lambda np: np.array_equal(np.array([0], "M8[D]"), np.array([0])),
    "as_string W": lambda np: np.datetime_as_string(np.array(["2020-01-01"], "M8[D]"), unit="W"),
    "add.accumulate m8": lambda np: np.add.accumulate(np.array([1, 2, "NaT"], "m8[s]")),
    "sum m8 dtype f8": lambda np: np.array([5], "m8[s]").sum(dtype="f8"),
}


def outcome(call, np):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return show(call(np)), None
        except Exception as e:
            return None, type(e)


@pytest.mark.parametrize("name", CASES)
def test_against_numpy(name):
    want, refused = outcome(CASES[name], numpy)
    got, error = outcome(CASES[name], numers)
    if refused is not None:
        assert error is not None and issubclass(error, TypeError if issubclass(refused, TypeError) else refused), name
    else:
        assert error is None, (name, error, CASES[name](numers))
        assert got == want, name


@pytest.mark.parametrize("call, error", [
    (lambda np: np.isnat(np.array([1])), TypeError),
    (lambda np: D(np) + D(np), TypeError),
    (lambda np: np.array([1], "m8[Y]") + np.array([1], "m8[D]"), TypeError),
    (lambda np: D(np) * 2, TypeError),
    (lambda np: np.datetime_as_string(np.array([1], "M8[h]"), unit="D", casting="safe"), TypeError),
    (lambda np: np.busday_offset("2020-01-04", 1), ValueError),
    (lambda np: np.busday_offset("NaT", 1), ValueError),
    (lambda np: np.busday_offset("2020-01-04", 1, roll="sideways"), ValueError),
    (lambda np: np.busday_count(np.array(["2020-01-01T05"], "M8[h]"), "2020-02-01"), TypeError),
    (lambda np: np.busdaycalendar(weekmask="0000000"), ValueError),
    (lambda np: np.busdaycalendar(weekmask="Mon Foo"), ValueError),
    (lambda np: np.busday_count("2020-01-01", "2020-01-02", weekmask="1111100", busdaycal=np.busdaycalendar()),
     ValueError),
    (lambda np: np.datetime_data(np.dtype("f8")), TypeError),
    # Regressions from review.
    (lambda np: np.array([2**62], "m8[D]") * 4, OverflowError),
    (lambda np: np.array([2**62] * 2, "m8[s]") + np.array([2**62] * 2, "m8[s]"), OverflowError),
    (lambda np: np.array([1, 2**62, 2**62], "m8[s]").sum(), OverflowError),
    (lambda np: np.array([1, 2**62, 2**62], "m8[s]").mean(), OverflowError),
    (lambda np: np.array([2**62, 2**62], "m8[s]").cumsum(), OverflowError),
    (lambda np: np.array([1], "m8[Y]").astype("m8[D]", casting="same_kind"), TypeError),
    (lambda np: np.concatenate([np.array(["2020"], "M8[D]"), np.array([1], "m8[ms]")]), TypeError),
    (lambda np: np.stack([np.array(["2020"], "M8[D]"), np.array([1], "m8[D]")]), TypeError),
    (lambda np: np.append(np.array(["2020"], "M8[D]"), np.array([1], "m8[D]")), TypeError),
    (lambda np: np.array(["2020-01-01"], "M8[D]").astype("U3"), RuntimeError),
    (lambda np: np.array(["2020-01-01"], "M8[D]").astype("S3"), RuntimeError),
    (lambda np: np.array(["NaT"], "M8[D]").astype("U2"), RuntimeError),
    (lambda np: np.arange(5, dtype="M8[s]"), ValueError),
    (lambda np: np.arange(np.datetime64("2020-01-01"), np.datetime64("2020-01-05"), 0), ValueError),
    (lambda np: np.busday_count("2020-01-01", "2020-02-01", out=np.zeros((), "i4")), TypeError),
    (lambda np: np.busday_offset("2020-01-01", np.array([1.0])), TypeError),
    (lambda np: np.array(["2020"], "M8[s]") < 5, TypeError),
])
def test_errors(call, error):
    for np in (numpy, numers):
        with pytest.raises(error):
            call(np)


def test_out_and_timezones():
    out = numers.zeros(2, "i8")
    assert numers.busday_count("2020-01-01", ["2020-01-08", "2020-01-01"], out=out) is out
    assert out.tolist() == [5, 0]
    hours = numpy.array(["2020-01-01T12", "2020-07-01T12"], "M8[h]")
    for zone in ("local", datetime.UTC, datetime.timezone(datetime.timedelta(hours=-3, minutes=-30))):
        got = numers.datetime_as_string(numers.array(hours), timezone=zone)
        want = numpy.datetime_as_string(hours, timezone=zone)
        assert got.tolist() == want.tolist() and got.dtype.str == want.dtype.str
    with pytest.raises(NotImplementedError):
        numers.array(["2020-01-01T00+01"], "M8[h]")
