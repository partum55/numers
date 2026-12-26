"""Expressions that numers and NumPy must answer alike: the value, the dtype, the class, or the kind of error."""

import warnings

import numers as nr
import numpy as np
import pytest

VALUES = """
np.float64(2) * [1, 2]
np.int8(2) * (1, 2)
[1, 2] * np.int8(2)
[1, 2] * np.bool(1)
np.uint8(2) * 'ab'
np.int64(2) * range(3)
np.void(5)
np.void(np.int8(5))
np.void(np.array(5, 'u2'))
np.void(-1)
np.void(4, dtype='i8')
np.void(4, dtype='4i')
np.bytes_(-2)
np.bytes_(5.5)
np.bytes_(3)
np.array([[1, 2], [3, 4]]).compress([True, False], axis=1, out=np.empty((2, 1), bool))
np.array([1, 2]).take([0], out=np.empty(1, bool))
np.lexsort(np.array([1, 2]))
np.lexsort((np.array(1),))
np.lexsort((np.array(1),), axis=1)
np.lexsort((np.array([1]),), axis=1)
np.isdtype('int64', np.int64)
np.isdtype(np.int64, 1)
np.isdtype(np.int64, 'int64')
np.isdtype(np.int64, ('integral', np.float32))
np.dot(np.ones((3, 2)), np.ones((2, 4)), np.empty((3, 3)))
np.dot(np.ones((3, 2)), np.ones((2, 4)), np.empty((3, 4), 'f4'))
np.dot(np.ones((3, 2)), np.ones((2, 4)), np.empty((3, 4), order='F'))
np.dot(np.ones((3, 2)), np.ones((2, 4)), np.empty((3, 4)))
np.convolve([1, 2], [1, 2], mode='f')
np.convolve([1, 2], [1, 2], mode=2)
np.convolve([1, 2], [1, 2], mode=None)
np.arange()
np.arange(start=4)
np.arange(step=3)
np.arange(start=1, stop=3)
np.arange(1, start=4)
np.arange(1, 7, 2)
np.arange(stop=3)
np.clip(np.arange(5))
np.clip(np.arange(5), 2)
np.clip(np.arange(5), a_max=2)
np.clip(np.arange(5), min=2, max=3)
np.clip(np.arange(5), max=3)
np.clip(np.arange(5), 2, 3, max=3)
np.putmask(a=np.arange(2), mask=[0, 1], values=[1, 2])
np.where([1], x=[1], y=[2])
np.choose(0, [1] * 65)
np.choose(1, [np.float32(1), 1.0])
np.concatenate([np.float32(1), 1.0], axis=None)
np.concatenate([np.int8(1), 1], axis=None)
np.concatenate([1, 2.0], axis=None)
np.concatenate([np.ones(2, 'f4'), [1.0]])
np.vectorize(str.casefold, otypes=['U2'])(np.array(['abcdef']))
np.array([1, 2], copy='no')
np.arange(6, dtype='f4').astype('f4', subok=0, copy=False)
np.copyto(np.arange(3), 3.0, casting='safe')
np.copyto(np.arange(3), 3, casting='equiv')
np.copyto(np.arange(3, dtype='u1'), 3, casting='safe')
np.copyto(np.arange(3, dtype='u1'), 3, casting='equiv')
np.copyto(np.arange(3, dtype='f4'), 3.0, casting='equiv')
np.copyto(np.arange(3), 2**80, casting='safe')
np.isclose(np.array(1, 'f4'), 1.0 - 2.3e-16, atol=0, rtol=0)
np.isclose(np.array(1, 'f4'), np.float64(1.0 - 2.3e-16), atol=0, rtol=0)
np.isclose(np.array(1, 'f4'), np.float32(0), atol=np.float64(1.0 - 2.3e-16))
np.isclose(np.array(1, 'f4'), np.float32(0), atol=1.0 - 2.3e-16)
np.isclose(np.array([1, 'NaT'], 'm8[ns]'), np.array([2, 'NaT'], 'm8[ns]'), atol=np.timedelta64(1, 'ns'), equal_nan=True)
np.roots(np.array([1, 0, -1], 'f4')).dtype
np.roots(np.array([1, 0, 1], 'f4')).dtype
np.roots([1, 0, -1]).dtype
np.histogram(np.array([1, 2], 'f2'), 2)
np.histogram(np.array([1], 'f2'), 1, range=np.array([0.5, 2.0], 'f4'))
np.histogram(np.array([1], 'f4'), 1, range=np.array([1 + 1e-12, 2.0]))
np.histogram(np.arange(5).astype('m8[D]'), bins=np.array([0, 2, 4], 'm8[D]'))
np.histogram(np.array(['2000-01-02', 'NaT'], 'M8[D]'), bins=np.array(['2000-01-01', '2000-01-03'], 'M8[D]'))
np.histogram_bin_edges(np.tile(np.arange(9), 1000), 'auto')
np.histogram_bin_edges(np.tile(np.arange(9), 1000), 'stone')
type(np.polyder(np.poly1d([1, 2, 3]))).__name__
type(np.polyint(np.poly1d([1, 2, 3]))).__name__
type(np.polydiv([1, 2, 3], np.poly1d([1, 2]))[1]).__name__
type(np.polyadd([1, 2, 3], np.poly1d([1, 2]))).__name__
np.polyval([1., 2], np.poly1d([1, 2])).coeffs
np.polydiv(np.poly1d([2, 6, 6, 1]), np.poly1d([-1j, 1 + 2j, -(2 + 1j), 1]))[1].coeffs.dtype
np.ldexp(np.float32(1), np.int_(2), signature=(None, None, 'd'))
np.ldexp(1.0, np.uint64(3), signature=(None, None, 'd'))
np.add([3], [4], sig=(None, None, None))
np.add(3, 4, signature=(None,))
np.add(3, 4, signature=(None, 'f8'))
np.add(3, 4, signature='%^->#')
np.add(3, 4, signature=b'ii-i')
np.add(3, 4, signature=b'dd->d')
np.add(3, 4, signature=123.0)
np.add(3, 4, dtype=np.dtype('>i8'))
np.add(3, 4, dtype='m8[ns]')
np.less(3, 4, signature='dd->?')
np.add.resolve_dtypes((np.dtype('i4'), np.dtype('f4'), None))
np.add.resolve_dtypes((np.dtype('i4'), np.dtype('i4'), None), signature=(None, None, 'f4'))
np.add.resolve_dtypes((np.dtype('f4'), int, None))
np.add.resolve_dtypes((np.dtype('u1'), int, None), casting='equiv')
np.add.resolve_dtypes((np.dtype('i4'),) * 3, reduction=True)
np.add.resolve_dtypes(('i4', 'i4', None))
np.frompyfunc(max, 2, 1).__name__
np.frompyfunc(max, 2, 1).types
np.frompyfunc(max, 64, 1)
int(np.frompyfunc(lambda a, b: a * b, 2, 1, identity=1).reduce([]))
np.frompyfunc(lambda a, b: a * b, 2, 1, identity=None).reduce([])
np.frompyfunc(lambda a, b: a * b, 2, 1).reduce(np.ones((2, 2)), axis=(0, 1))
np.frompyfunc(lambda *a: 0, 3, 1).at(np.arange(3), [0])
np.frompyfunc(lambda x: None, 1, 0)([1, 2])
np.int64(1).__array_wrap__(np.array(2))
np.int64(1).__array_wrap__(np.array(2), None, False)
np.timedelta64(2, 's') * np.int64(-2**63)
np.array([1, 2**62], 'm8[s]') * 2.5
np.array([1], 'm8[s]') * np.float64(np.nan)
np.datetime_data(np.datetime64('2000', (b'ms', 5)).dtype)
np.datetime_data(np.datetime64('2000', b'5ms').dtype)
np.testing.assert_allclose(np.array([1, 2], 'm8[s]'), np.array([3, 4], 'm8[s]'), atol=np.timedelta64(1, 's'))
np.testing.assert_allclose(np.array([1, 2], 'm8[s]'), np.array([1, 2], 'm8[s]'), atol=np.timedelta64(1, 'ms'))
np.einsum_path('ab,bc,cd->ad', np.ones((2, 3)), np.ones((3, 4)), np.ones((4, 5)))
np.einsum_path('ab,ab,cd->', np.ones((2, 3)), np.ones((2, 3)), np.ones((4, 5)))
np.einsum_path('ab,bc->ac', np.ones((2, 3)), np.ones((3, 4)))
np.einsum_path(np.ones((1,) * 27), range(27))
np.einsum_path('a,b,c->abc', np.ones(2), np.ones(3), np.ones(4), optimize=('greedy', 0))
np.einsum_path('acdf,jbje,gihb,hfac', *[np.ones((2, 2, 2, 2))] * 4, optimize=('optimal', 0))
np.einsum_path('ab,bc,cd->ad', *[np.ones((2, 2))] * 3, optimize=['einsum_path', (0, 2), (0, 1)])
np.einsum_path('cab,cdd->ab', *[np.ones((2, 2, 2))] * 2, optimize=['einsum_path', (1,), (0, 1)])
np.einsum('cab,cdd->ab', *[np.ones((2, 2, 2))] * 2, optimize=['einsum_path', (1,), (0, 1)])
np.einsum('ab,bc,cd,de->ae', *[np.ones((2, 2))] * 4, optimize=['einsum_path', (2, 3), (0, 1)])
np.einsum(np.ones((2, 3)), [-1, 5], np.ones((3, 4)), [5, 2], [-1, 2])
np.char.decode(b'\\x81\\xc1', encoding='cp037')
np.char.encode('aA', encoding='cp037')
np.char.encode(np.array([['aA', 'é']]), encoding='utf-16')
np.char.encode('a', encoding='no such')
np.nextafter(np.float16(65504), np.float16(np.inf))
np.nextafter(np.array([65504, 1], 'f2'), np.float16(np.inf), out=np.zeros(2, 'f2'), where=[False, True])
np.nextafter(np.array([65504, 1], 'f2'), np.float16(np.inf), out=np.zeros(2, 'f2'), where=[True, False])
np.nextafter(np.float32(3.4028235e38), np.float32(np.inf))
np.nextafter(1.7976931348623157e308, np.inf)
np.spacing(np.float16(65504))
np.spacing(np.float16(np.inf))
np.spacing(np.array([np.inf, 1]))
np.zeros(True)
np.zeros((True, 2))
np.zeros([True, 2])
np.ones(3).reshape(True, -1)
np.reshape(np.ones(3), (True, -1))
np.ones((3, 2)).sum(axis=True)
np.ones((3, 2)).sum(axis=(True,))
np.ones((3, 2)).argmax(axis=True)
np.ones((3, 2)).cumsum(axis=True)
np.sort(np.ones((3, 2)), axis=True)
np.take(np.ones((3, 2)), [0], True)
np.repeat(np.ones(3), 2, axis=False)
np.concatenate([np.ones((3, 2))], axis=True)
np.stack([np.ones((3, 2))], axis=True)
np.squeeze(np.ones((1, 1)), axis=True)
np.transpose(np.ones((3, 2)), (True, False))
np.broadcast_to(1, (True, 2))
np.array([[[5]]])[0.0:, 0.0]
np.array([[[5]]])[0.0:]
np.hstack(([], 1))
np.hstack(([1., 2.], 3, [4]))
np.hstack((1, 2))
np.hstack(([[1]], 2))
np.vectorize(5)
np.strings.multiply('abc', 2**62)
np.linspace(0, 1, 3, dtype='i4').cumsum(out=np.empty(2, int))
np.nanargmax([])
np.isin(np.array([1, 2], 'm8[s]'), np.array([1], 'm8[s]'), kind='table')
np.var(np.array([1, 2.]), dtype=complex)
np.nanmean(np.array([1, 2.]), out=np.empty((), int))
np.format_float_positional(np.float16(0.1))
np.format_float_scientific(np.float16(65504), unique=False, precision=5)
np.array([1, 2]).__array_ufunc__(np.add, '__call__', 1, 2)
np.void(b'abcd')[()]
np.complex64(1, 2)
np.compress([1, 0], np.array([(1, 2), (3, 4)], 'i4,i4'))
"""


def answer(m, text):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            r = eval(text, {"np": m})
        except Exception as e:
            return next(c.__name__ for c in type(e).__mro__ if c.__module__ in ("builtins", "numpy.exceptions",
                                                                              "numers.exceptions"))
    return plain(r), sorted({w.category.__name__ for w in caught})


def plain(r):
    if isinstance(r, tuple):
        return tuple(plain(x) for x in r)
    if type(r).__name__.lower().endswith("dtype"):
        return str(r)  # NumPy has a class for each kind of dtype
    if hasattr(r, "tolist"):
        return type(r).__name__.replace("Array", "ndarray"), str(r.dtype), r.shape, repr(r.tolist())
    return type(r).__name__.replace("numers", "numpy").lower(), str(r)


@pytest.mark.parametrize("text", VALUES.strip().splitlines())
def test_same_answer(text):
    assert answer(nr, text) == answer(np, text)


def test_scalar_compares_with_a_subclass_in_its_way():
    class Always(nr.ndarray):
        def __eq__(self, other):
            return "OK"

    x = nr.array([1, 2, 3]).view(Always)
    assert (nr.int32(10) == x, 10 == x, nr.array([10]) == x) == ("OK",) * 3


def test_iterators_of_broadcast_know_their_arrays():
    arrays = [nr.empty((6, 7)), nr.empty((5, 6, 1)), nr.empty((5, 6, 7))]
    b = nr.broadcast(*arrays)
    assert all(i.base is a for a, i in zip(arrays, b.iters))


def test_frompyfunc_at():
    a = nr.arange(3)
    nr.frompyfunc(lambda x, y: x + y, 2, 1).at(a, [0, 0, 2], [5, 6, 7])
    assert a.tolist() == [11, 1, 9]


def test_a_field_read_by_numpy_cannot_be_written():
    """NumPy cannot bring back what it writes into the aligned copy of an unaligned field."""
    a = nr.zeros(3, "i1,f8")
    b = np.asarray(a["f1"])
    assert not b.flags.writeable and b.tolist() == [0.0] * 3


def test_dlpack_of_any_strides_along_one_element():
    x = nr.lib.stride_tricks.as_strided(nr.ones(4), (1, 2), (3, 8))
    assert np.from_dlpack(x).tolist() == [[1.0, 1.0]]


@pytest.mark.parametrize("bad", [5, {}, {"data": None}, {"shape": (1,) * 65, "typestr": "<f8", "data": (0, True)}])
def test_a_wrong_array_interface(bad):
    class Holder:
        __array_interface__ = bad

        def __float__(self):
            return 0.5

    def read(m):
        try:
            return float(m.array(Holder(), "f8"))
        except (TypeError, ValueError) as e:
            return type(e)

    assert read(nr) == read(np)
