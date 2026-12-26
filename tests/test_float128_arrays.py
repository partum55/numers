"""The functions of whole arrays take float128: what they give is NumPy's float64 answer, to more digits."""

from fractions import Fraction

import numers as nm
import numpy as np
import pytest

F = nm.float128
A = [0.5, 1.25, -2.5, 3.0, 0.75, -1.5]
M = [[1.0, 2.0, 0.5], [3.0, 5.0, -1.0], [0.25, 4.0, 2.0]]
N = [1.0, np.nan, -2.0, 4.0, np.nan, 0.5]

SAME = ["xp.round(a,1)", "xp.round(a)", "xp.fix(a)", "xp.nan_to_num(n)", "xp.nan_to_num(n,nan=3)", "xp.isclose(a,a+1e-9)", "xp.allclose(a,a)", "xp.isposinf(a/0)", "xp.isneginf(a/0)", "xp.sinc(a)", "xp.i0(a)", "xp.unwrap(a*3)", "xp.unwrap(a*3,period=2)", "xp.unwrap(m*4,axis=0)", "xp.diff(a)", "xp.diff(a,2)", "xp.diff(m,axis=0)", "xp.diff(a,prepend=1,append=2)", "xp.ediff1d(a)", "xp.ediff1d(a,to_begin=1,to_end=[2,3])", "xp.gradient(a)", "xp.gradient(a,2)", "xp.gradient(a,edge_order=2)", "xp.gradient(a,[0,1,3,4,6,9])", "xp.gradient(a,[0,1,3,4,6,9],edge_order=2)", "xp.gradient(m,axis=1)", "xp.gradient(m,axis=0,edge_order=2)", "xp.trapezoid(a)", "xp.trapezoid(a,dx=0.5)", "xp.trapezoid(a,[0,1,3,4,6,9])", "xp.trapezoid(m,axis=0)", "xp.trapezoid(m,m,axis=1)", "xp.convolve(a,a[:3])", "xp.convolve(a[:2],a,'same')", "xp.convolve(a,a[:3],'valid')", "xp.correlate(a,a[:3],'full')", "xp.correlate(a[:2],a,'full')", "xp.correlate(a,a[:3],'same')", "xp.correlate(a[:2],a,'same')", "xp.correlate(a[:3],a,'valid')", "xp.nansum(n)", "xp.nanprod(n)", "xp.nanmin(n)", "xp.nanmax(n)", "xp.nanmean(n)", "xp.nanvar(n)", "xp.nanstd(n,ddof=1)", "xp.nanargmax(n)", "xp.nanargmin(n)", "xp.nancumsum(n)", "xp.nancumprod(n)", "xp.nanmedian(n)", "xp.nanpercentile(n,30)", "xp.cumprod(a)", "xp.cumsum(m,axis=1)", "xp.cumprod(m,axis=0)", "xp.median(a)", "xp.median(m,axis=0)", "xp.median(m,axis=1,keepdims=True)", "xp.percentile(a,30)", "xp.quantile(m,[0.1,0.7],axis=1)", "xp.average(a)", "xp.average(a,weights=abs(a))", "xp.average(m,axis=0,weights=[1,2,3])", "xp.ptp(a)", "xp.var(a,mean=xp.mean(a))", "xp.dot(a,a)", "m@m", "m@a[:3]", "a[:3]@m", "xp.inner(m,m)", "xp.outer(a,a)", "xp.vdot(a,a)", "xp.tensordot(m,m)", "xp.kron(m,m)", "xp.einsum('ij,jk',m,m)", "xp.einsum('ii',m)", "xp.einsum('ij->j',m)", "xp.cross(a[:3],a[3:])", "xp.vecdot(a,a)", "xp.matvec(m,a[:3])", "xp.trace(m)", "xp.linalg.norm(a)", "xp.linalg.norm(a,1)", "xp.linalg.norm(a,3)", "xp.linalg.norm(a,xp.inf)", "xp.linalg.norm(m)", "xp.linalg.norm(m,1)", "xp.linalg.norm(m,-xp.inf)", "xp.linalg.matrix_power(m,3)", "xp.cov(m)", "xp.corrcoef(m)", "xp.linspace(a[0],a[3],7)", "xp.linspace(a,1,3)", "xp.geomspace(a[0],a[3],4)", "xp.logspace(a[0],a[3],4)", "xp.vander(a)", "xp.vander(a,3,increasing=True)", "xp.tril(m)", "xp.triu(m,1)", "xp.indices((2,3),a.dtype)", "xp.trim_zeros(xp.append(a,[0,0]))", "xp.angle(a)", "xp.angle(a,deg=True)", "xp.isreal(a)", "xp.iscomplex(a)", "xp.conj(a)", "xp.real_if_close(a)", "xp.pad(a,2)", "xp.pad(a,2,constant_values=7)", "xp.pad(m,1,'edge')", "xp.pad(a,2,'reflect')", "xp.pad(a,2,'mean')", "xp.pad(a,3,'linear_ramp',end_values=1)", "xp.pad(a,2,'symmetric',reflect_type='odd')", "xp.digitize(a,xp.sort(a))", "xp.digitize(a,[-1,1])", "xp.histogram(a)", "xp.histogram(a,4,(-1,2))", "xp.histogram(a,[-3,0,1,3])", "xp.histogram(a,3,density=True)", "xp.histogram(a,3,weights=a)", "xp.histogram_bin_edges(a,'auto')", "xp.intersect1d(a,a[:3])", "xp.union1d(a,a[:3])", "xp.setdiff1d(a,a[:3])", "xp.setxor1d(a,a[:3])", "xp.isin(a,a[:3])", "xp.partition(a,2)", "xp.argsort(a)", "xp.unique(a)", "xp.searchsorted(xp.sort(a),a)", "xp.lexsort((a,))", "xp.fromstring('1.5,2,-3e5',a.dtype,sep=',')", "xp.polyval([1,2,3],a)", "xp.polyval(a,2)", "xp.nansum(n,where=[1,1,0,1,1,1])", "xp.nanmax(m,axis=0)", "xp.nanmean(m,axis=1,keepdims=True)"]


def value(xp, expression, dtype):
    names = {"xp": xp, "a": xp.array(A, dtype), "m": xp.array(M, dtype), "n": xp.array(N, dtype)}
    with np.errstate(all="ignore"), nm.errstate(all="ignore"):
        r = eval(expression, names)
    return r if isinstance(r, (tuple, list)) else [r]


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("expression", SAME)
def test_gives_the_float64_answer(expression):
    want, got = value(np, expression, "f8"), value(nm, expression, F)
    assert len(want) == len(got)
    for w, g in zip(want, got):
        w, g = np.asarray(w), nm.asarray(g)
        assert w.shape == g.shape
        assert str(g.dtype) == ("float128" if w.dtype == "f8" else str(w.dtype))
        near = np.asarray(g.astype(str(w.dtype)))
        np.testing.assert_allclose(near, w, rtol=1e-13, atol=1e-14)


def exact(x):
    """The value of a float128 as a fraction, from its bytes."""
    bits = int.from_bytes(nm.asarray(x).tobytes(), "little")
    sign, power, part = bits >> 127, bits >> 112 & 0x7FFF, bits & (1 << 112) - 1
    whole = Fraction(part + (bool(power) << 112)) * Fraction(2) ** (max(power, 1) - 16383 - 112)
    return -whole if sign else whole


THIRD = "xp.linspace(F(0),F(1),4)[1] xp.average(F([0,0,1])) xp.gradient(F([0,1]),3)[0] xp.trapezoid(F([1,1]),dx=1)/3 " \
        "xp.percentile(F([0,1]),F(100)/3) xp.nanmean(F([0,0,1])) xp.dot(F([1,1]),F([1,0]))/3 xp.linalg.norm(F([1]),1)/3"


@pytest.mark.parametrize("expression", THIRD.split())
def test_has_all_the_digits(expression):
    got = exact(eval(expression, {"xp": nm, "F": lambda x: nm.array(x, F) if isinstance(x, list) else F(x)}))
    assert abs(got - Fraction(1, 3)) < Fraction(1, 2**112)


def test_nan_only_slices():
    a = nm.array([[1, nm.nan], [nm.nan, nm.nan]], F)
    with pytest.raises(ValueError, match="All-NaN"):
        nm.nanargmax(a, axis=1)
    with pytest.warns(RuntimeWarning):
        assert nm.isnan(nm.nanmax(a, axis=1)).tolist() == [False, True]
    with pytest.warns(RuntimeWarning):
        assert nm.isnan(nm.nanmedian(a, axis=1)).tolist() == [False, True]


@pytest.mark.parametrize("name", ["inv", "det", "svd", "eigh", "qr"])
def test_decompositions_say_no(name):
    # As in NumPy, which has them for float32 and float64 only.
    with pytest.raises(TypeError, match="float128"):
        getattr(nm.linalg, name)(nm.eye(2, dtype=F))


@pytest.mark.parametrize("value", ["0", "-0.75", "2.5", "1e40", "-123456789012345678901234567890123.5", "1e-4950"])
def test_scalar_to_int_and_round(value):
    x = F(value)
    assert int(x) == int(exact(x)) and round(x) == round(exact(x))
    rounded = round(x, 1)
    close = abs(exact(rounded) - round(exact(x), 1)) <= abs(exact(x)) / 2**111  # pytest cannot print the fractions
    assert isinstance(rounded, F) and close
    for bad, error in (("inf", OverflowError), ("nan", ValueError)):
        with pytest.raises(error):
            int(F(bad))


def test_every_digit_goes_in_and_out():
    big = 2**100 + 1
    assert int(nm.array([big], F)[0]) == int(nm.array(big, F)) == big
    assert (nm.arange(F(0), 1, F("0.25")) == nm.array([0, 0.25, 0.5, 0.75])).all()
    assert nm.format_float_positional(F("0.1")) == "0.1" and nm.format_float_positional(F(2), trim="-") == "2"
    assert nm.format_float_scientific(F(1) / 3) == "3.333333333333333333333333333333333e-01"


def test_testing_compares_in_float128():
    third = nm.array([F(1) / 3])
    nm.testing.assert_allclose(third, third * (1 + F("1e-30")), rtol=1e-29)
    nm.testing.assert_array_equal(nm.array([nm.nan, nm.inf], F), [nm.nan, nm.inf])
    with pytest.raises(AssertionError, match="Mismatched elements: 1 / 1"):
        nm.testing.assert_allclose(third, third * (1 + F("1e-30")), rtol=1e-31)
    with pytest.raises(AssertionError):
        nm.testing.assert_almost_equal(third, 1 / 3, decimal=20)
    nm.testing.assert_almost_equal(third, 1 / 3)


def test_what_numpy_computes_in_float64_only():
    # NumPy refuses the cast of a long double too.
    for call in (lambda: nm.bincount([0, 1], nm.ones(2, F)), lambda: nm.interp(nm.ones(2, F), [0, 1], [0, 1])):
        with pytest.raises(TypeError, match="Cannot cast array data"):
            call()
