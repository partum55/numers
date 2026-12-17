"""Statistics and nan* functions (expected values checked against NumPy 2.x)."""

import pytest

import numers as nr

NAN = float("nan")


def n():
    return nr.array([[1.0, NAN, 3.0], [4.0, 5.0, NAN]])


def i():
    return nr.array([[3, 1, 2], [9, 0, 4]])


def test_nan_reductions():
    assert nr.nansum(n()) == 13.0 and nr.nansum(n(), axis=0).tolist() == [5.0, 5.0, 3.0]
    assert nr.nanprod(n(), axis=1).tolist() == [3.0, 20.0] and nr.nanmin(n()) == 1.0
    assert nr.nanmax(n(), axis=1, keepdims=True).tolist() == [[3.0], [5.0]] and nr.nanmean(n()) == 3.25
    assert nr.nanvar(n(), ddof=1) == pytest.approx(2.9166666666666665)
    assert nr.nanstd(n(), axis=0).tolist() == [1.5, 0.0, 0.0]
    assert nr.ptp(i()) == 9 and nr.ptp(i(), axis=1).tolist() == [2, 9]
    assert nr.nanargmin(n()) == 0 and nr.nanargmax(n(), axis=1).tolist() == [2, 1]
    with pytest.raises(ValueError, match="All-NaN slice"):
        nr.nanargmin([NAN])
    assert nr.nancumsum(n()).tolist() == [1.0, 1.0, 4.0, 8.0, 13.0, 13.0]
    assert nr.nancumprod(n(), axis=1).tolist() == [[1.0, 1.0, 3.0], [4.0, 20.0, 20.0]]
    with pytest.raises(NotImplementedError):
        nr.nansum(n(), dtype="float32")


def test_cumulative_and_counts():
    assert nr.cumulative_sum([1, 2, 3], include_initial=True).tolist() == [0, 1, 3, 6]
    assert nr.cumulative_prod(i(), axis=1).tolist() == [[3, 3, 6], [9, 0, 0]]
    with pytest.raises(ValueError, match="axis"):
        nr.cumulative_sum(i())
    assert nr.count_nonzero(i()) == 5 and nr.count_nonzero(i(), axis=0).tolist() == [2, 1, 2]


def test_order_statistics():
    assert nr.median(i()) == 2.5 and nr.median(i(), axis=1).tolist() == [2.0, 4.0]
    assert nr.nanmedian(n()) == 3.5
    assert nr.percentile(i(), 50) == 2.5
    assert nr.percentile(i(), [25, 75], axis=1).tolist() == [[1.5, 2.0], [2.5, 6.5]]
    assert nr.quantile(i(), 0.5, method="lower") == 2
    assert nr.nanpercentile(n(), 50) == 3.5
    assert nr.nanquantile(n(), [0.1, 0.9], axis=0).ravel().tolist() == pytest.approx([1.3, 5.0, 3.0, 3.7, 5.0, 3.0])


def test_average():
    assert nr.average(i()) == 3.1666666666666665
    assert nr.average(i(), axis=1, weights=[1, 2, 3]).tolist() == pytest.approx([1.8333333333333333, 3.5])
    assert nr.average([1, 2], weights=[3, 1], returned=True) == (1.25, 4.0)
