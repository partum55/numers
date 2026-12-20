"""``numers.ma`` against ``numpy.ma``: masks, data where not masked, dtypes, scalars and ``masked``."""

import inspect

import numers
import numpy
import numpy.ma as nma
import pytest
from numers import ma


def np_of(x):
    return numpy.asarray(x.__array__()) if isinstance(x, (numers.Array, numers.generic)) else numpy.asarray(x)


def same(ours, theirs):
    """Whether a result of ``numers.ma`` is the one of ``numpy.ma``."""
    if theirs is nma.masked:
        assert ours is ma.masked, f"{ours!r} is not masked"
        return
    if isinstance(theirs, (tuple, list)):
        assert len(ours) == len(theirs)
        for o, t in zip(ours, theirs):
            same(o, t)
        return
    if isinstance(theirs, nma.MaskedArray):
        assert isinstance(ours, ma.MaskedArray), f"{type(ours)} is not a masked array"
        tm, om = nma.getmaskarray(theirs), np_of(ma.getmaskarray(ours))
        assert om.shape == tm.shape and (om == tm).all(), f"mask {om} != {tm}"
        assert (ours.mask is ma.nomask) == (theirs.mask is nma.nomask), "nomask differs"
        od, td = np_of(ours.data), theirs.data
        assert od.dtype == td.dtype, f"dtype {od.dtype} != {td.dtype}"
        keep = ~tm
        numpy.testing.assert_allclose(od[keep], td[keep], rtol=1e-12, equal_nan=True)
        return
    if isinstance(theirs, numpy.ndarray):
        o = np_of(ours)
        assert o.dtype == theirs.dtype and o.shape == theirs.shape, f"{o.dtype}{o.shape} != {theirs.dtype}{theirs.shape}"
        numpy.testing.assert_allclose(o, theirs, rtol=1e-12, equal_nan=True)
        return
    assert ours is not ma.masked, "masked where NumPy is not"
    if isinstance(theirs, numpy.generic):
        assert np_of(ours).dtype == theirs.dtype, f"{np_of(ours).dtype} != {theirs.dtype}"
    numpy.testing.assert_allclose(np_of(ours), theirs, rtol=1e-12, equal_nan=True)


def both(f):
    """``f`` of ``numers.ma`` and of ``numpy.ma``, compared."""
    same(f(ma, numers), f(nma, numpy))


X = ([[1.0, -2.0, 3.0], [4.0, 0.0, -6.0]], [[0, 1, 0], [0, 0, 1]])
I = ([[1, 2, 3], [4, 5, 6]], [[1, 0, 0], [0, 1, 0]])


def mk(m, np, which=X, dtype=None):
    return m.array(which[0], mask=which[1], dtype=dtype)


# Construction and masks


def test_construction():
    both(lambda m, np: m.array([1, 2, 3]))
    both(lambda m, np: m.array([1, 2, 3], mask=[0, 1, 0]))
    both(lambda m, np: m.masked_array([1, 2], mask=False))
    both(lambda m, np: m.array([[1, 2], [3, 4]], mask=[1, 0, 0, 1]))
    both(lambda m, np: m.array([1.0, 2.0], mask=True))
    both(lambda m, np: m.array([1, m.masked, 3]))
    both(lambda m, np: m.array(m.array([1, 2], mask=[1, 0]), mask=[0, 1]))
    both(lambda m, np: m.array(m.array([1, 2], mask=[1, 0]), mask=[0, 1], keep_mask=False))
    both(lambda m, np: m.array([1, 2], dtype=np.float32))
    with pytest.raises(ma.MaskError if hasattr(ma, "MaskError") else ValueError):
        try:
            ma.array([1, 2, 3, 4, 5, 6], mask=[0, 1, 0])
        except ValueError as e:
            raise ma.MaskError(str(e)) from e
    assert ma.array([1, 2]).mask is ma.nomask
    assert ma.masked.mask and str(ma.masked) == "--"


def test_mask_functions():
    both(lambda m, np: m.getmaskarray(m.array([1, 2])))
    both(lambda m, np: m.getmaskarray(m.array([1, 2], mask=[0, 1])))
    both(lambda m, np: m.getdata(m.array([1, 2], mask=[0, 1])))
    both(lambda m, np: m.mask_or(np.array([True, False]), np.array([False, False])))
    assert ma.mask_or(ma.nomask, ma.nomask) is ma.nomask
    assert ma.make_mask(numers.array([0, 0])) is ma.nomask
    both(lambda m, np: m.make_mask(np.array([0, 1])))
    assert ma.is_masked(mk(ma, numers)) and not ma.is_masked(ma.array([1, 2]))
    assert ma.isMA(mk(ma, numers)) and not ma.isMA(numers.array([1]))
    assert ma.is_mask(numers.array([True])) and not ma.is_mask(numers.array([1]))
    both(lambda m, np: m.count_masked(mk(m, np)))
    both(lambda m, np: m.count_masked(mk(m, np), axis=0))
    x = ma.array([1, 2, 3])
    x.mask = [0, 1, 0]
    assert x.mask.tolist() == [False, True, False]
    x[1] = 7
    assert x.tolist() == [1, 7, 3]


def test_fill_values():
    for dt in ("i1", "i8", "u2", "f4", "f8", "c16", "?"):
        assert ma.default_fill_value(numers.dtype(dt)) == nma.default_fill_value(numpy.dtype(dt))
        assert ma.array([1], dtype=dt).fill_value == nma.array([1], dtype=dt).fill_value
    for dt in ("i1", "u4", "f4", "f8"):
        assert ma.maximum_fill_value(numers.dtype(dt)) == nma.maximum_fill_value(numpy.dtype(dt))
        assert ma.minimum_fill_value(numers.dtype(dt)) == nma.minimum_fill_value(numpy.dtype(dt))
    both(lambda m, np: mk(m, np).filled())
    both(lambda m, np: mk(m, np).filled(0))
    both(lambda m, np: m.array([1, 2], mask=[0, 1], fill_value=-1).filled())
    both(lambda m, np: m.filled([1, 2]))
    both(lambda m, np: m.fix_invalid([1.0, np.nan, np.inf]))


# Ufuncs


@pytest.mark.parametrize("name", ["sqrt", "log", "log2", "log10", "exp", "sin", "cos", "tan", "arcsin", "arccos",
                                  "arctan", "arccosh", "arctanh", "absolute", "negative", "floor", "ceil", "fabs"])
def test_unary(name):
    both(lambda m, np: getattr(m, name)(mk(m, np)))


@pytest.mark.parametrize("name", ["add", "subtract", "multiply", "divide", "true_divide", "floor_divide",
                                  "remainder", "fmod", "power", "hypot", "arctan2", "maximum", "minimum", "equal",
                                  "not_equal", "less", "less_equal", "greater", "greater_equal", "logical_and",
                                  "logical_or"])
def test_binary(name):
    other = ([[2.0, 0.0, 1.0], [0.0, 3.0, 1.0]], [[0, 0, 1], [0, 0, 0]])
    both(lambda m, np: getattr(m, name)(mk(m, np), mk(m, np, other)))
    both(lambda m, np: getattr(m, name)(mk(m, np), 2.0))


def test_operators():
    both(lambda m, np: mk(m, np) + 1)
    both(lambda m, np: 1 - mk(m, np))
    both(lambda m, np: mk(m, np) * mk(m, np, I))
    both(lambda m, np: mk(m, np) / 0)
    both(lambda m, np: mk(m, np, I) // 2)
    both(lambda m, np: mk(m, np) ** 2)
    both(lambda m, np: -mk(m, np))
    both(lambda m, np: abs(mk(m, np)))
    both(lambda m, np: mk(m, np) == mk(m, np, I))
    both(lambda m, np: mk(m, np) != 3.0)
    both(lambda m, np: mk(m, np) < 1)
    both(lambda m, np: np.array([1.0, 2.0, 3.0]) + m.array([1.0, 2.0, 3.0], mask=[0, 1, 0]))
    both(lambda m, np: m.sqrt(4.0))
    both(lambda m, np: m.sqrt(-1.0))
    both(lambda m, np: m.array(5.0) + 1)


def test_inplace():
    def f(m, np):
        x = mk(m, np)
        x += 1
        x *= mk(m, np, I)
        return x
    both(f)


# Reductions


@pytest.mark.parametrize("kind", ["sum", "prod", "mean", "var", "std", "min", "max", "argmin", "argmax", "any",
                                  "all", "count", "ptp"])
@pytest.mark.parametrize("axis", [None, 0, 1, -1])
def test_reductions(kind, axis):
    both(lambda m, np: getattr(mk(m, np), kind)(axis=axis))
    both(lambda m, np: getattr(mk(m, np, I), kind)(axis=axis))


def test_reductions_all_masked():
    both(lambda m, np: m.array([1.0, 2.0], mask=True).sum())
    both(lambda m, np: m.array([1.0, 2.0], mask=True).mean())
    both(lambda m, np: m.array([[1.0, 2.0], [3, 4]], mask=[[1, 1], [0, 1]]).max(axis=1))
    both(lambda m, np: m.array([1, 2, 3]).sum())
    both(lambda m, np: mk(m, np).sum(keepdims=True))
    both(lambda m, np: mk(m, np).var(ddof=1))
    both(lambda m, np: mk(m, np).max(fill_value=100))


def test_module_reductions():
    both(lambda m, np: m.sum(mk(m, np), axis=0))
    both(lambda m, np: m.max(mk(m, np)))
    both(lambda m, np: m.maximum.reduce(mk(m, np), axis=0))
    both(lambda m, np: m.add.reduce(mk(m, np), axis=1))
    both(lambda m, np: m.cumsum(mk(m, np)))
    both(lambda m, np: mk(m, np).cumsum(axis=1))
    both(lambda m, np: mk(m, np).cumprod(axis=0))
    both(lambda m, np: m.anom(mk(m, np)))
    both(lambda m, np: mk(m, np).anom(axis=0))
    o = ma.add.outer(ma.array([1, 2], mask=[0, 1]), ma.array([10, 20, 30]))  # NumPy's own raises here
    assert o.tolist() == [[11, 21, 31], [None, None, None]]


# Indexing and assignment


def test_getitem():
    both(lambda m, np: mk(m, np)[0])
    both(lambda m, np: mk(m, np)[0, 1])
    both(lambda m, np: mk(m, np)[1, 1])
    both(lambda m, np: mk(m, np)[:, 1:])
    both(lambda m, np: mk(m, np)[np.array([1, 0])])
    both(lambda m, np: mk(m, np)[mk(m, np) > 0])
    both(lambda m, np: m.array([1, 2, 3])[1])


def test_setitem():
    def f(m, np):
        x = mk(m, np)
        x[0, 0] = m.masked
        x[0, 1] = 9
        x[1] = m.array([7, 8, 9], mask=[1, 0, 0])
        return x
    both(f)

    def hard(m, np):
        x = m.array([1, 2, 3], mask=[0, 1, 0], hard_mask=True)
        x[1] = 5
        x[0] = 7
        return x
    both(hard)

    def no_mask(m, np):
        x = m.array([1.0, 2.0, 3.0])
        x[1:] = m.masked
        return x
    both(no_mask)

    def view(m, np):
        x = mk(m, np)
        v = x[0]
        v[2] = m.masked
        return x
    both(view)


def test_put_putmask():
    def f(m, np):
        x = m.array([1, 2, 3, 4], mask=[0, 1, 0, 0])
        x.put([0, 3], m.array([9, 8], mask=[1, 0]))
        return x
    both(f)

    def g(m, np):
        x = m.array([1, 2, 3, 4], mask=[0, 1, 0, 0])
        m.putmask(x, np.array([True, False, True, False]), 0)
        return x
    both(g)


# Conversions


def test_conversions():
    assert ma.array([1, 2, 3], mask=[0, 1, 0]).tolist() == [1, None, 3]
    both(lambda m, np: mk(m, np).compressed())
    both(lambda m, np: m.compressed(mk(m, np)))
    assert [x is ma.masked for x in ma.array([1, 2], mask=[0, 1])] == [False, True]
    assert str(ma.array([1, 2, 3], mask=[0, 1, 0])) == str(nma.array([1, 2, 3], mask=[0, 1, 0]))
    assert str(ma.array([[1, 2], [3, 4]], mask=[[0, 1], [0, 0]])) == str(nma.array([[1, 2], [3, 4]],
                                                                                    mask=[[0, 1], [0, 0]]))
    assert repr(ma.array([1.5, 2], mask=[0, 1])) == repr(nma.array([1.5, 2], mask=[0, 1]))
    assert repr(ma.array([[1, 2], [3, 4]], mask=[[0, 1], [0, 0]])) == repr(
        nma.array([[1, 2], [3, 4]], mask=[[0, 1], [0, 0]]))
    assert repr(ma.masked) == "masked"
    assert float(ma.array(2.0)) == 2.0


# Shapes, joining and sorting


def test_shape_ops():
    both(lambda m, np: mk(m, np).reshape(3, 2))
    both(lambda m, np: mk(m, np).T)
    both(lambda m, np: mk(m, np).ravel())
    both(lambda m, np: mk(m, np).flatten())
    both(lambda m, np: mk(m, np).swapaxes(0, 1))
    both(lambda m, np: mk(m, np).repeat(2, axis=0))
    both(lambda m, np: mk(m, np).take([0, 2], axis=1))
    both(lambda m, np: m.transpose(mk(m, np)))
    both(lambda m, np: m.reshape(mk(m, np), (6,)))
    both(lambda m, np: m.expand_dims(mk(m, np), 0))
    both(lambda m, np: m.resize(m.array([1, 2], mask=[0, 1]), (2, 3)))
    both(lambda m, np: m.diag(mk(m, np)))
    both(lambda m, np: m.squeeze(mk(m, np).reshape(1, 6)))
    both(lambda m, np: mk(m, np).astype(np.int64))
    both(lambda m, np: mk(m, np).copy())
    both(lambda m, np: mk(m, np).diagonal())
    both(lambda m, np: mk(m, np).trace())
    both(lambda m, np: mk(m, np).clip(-1, 2))
    both(lambda m, np: m.round(mk(m, np) / 3, 2))


def test_join():
    a = lambda m: m.array([1, 2], mask=[0, 1])
    b = lambda m: m.array([3, 4])
    both(lambda m, np: m.concatenate([a(m), b(m)]))
    both(lambda m, np: m.concatenate([b(m), b(m)]))
    both(lambda m, np: m.stack([a(m), b(m)]))
    both(lambda m, np: m.stack([a(m), b(m)], axis=1))
    both(lambda m, np: m.vstack([a(m), b(m)]))
    both(lambda m, np: m.hstack([a(m), b(m)]))
    both(lambda m, np: m.dstack([a(m), b(m)]))
    both(lambda m, np: m.column_stack([a(m), b(m)]))
    both(lambda m, np: m.append(a(m), b(m)))
    both(lambda m, np: m.atleast_2d(a(m)))
    both(lambda m, np: m.hsplit(mk(m, np), 3))


def test_sort():
    v = ([3.0, 1.0, 2.0, 0.0, 5.0], [0, 0, 1, 1, 0])
    both(lambda m, np: m.sort(mk(m, np, v)))
    both(lambda m, np: m.sort(mk(m, np, v), endwith=False))
    both(lambda m, np: m.argsort(mk(m, np, v)))
    both(lambda m, np: m.sort(mk(m, np), axis=0))
    both(lambda m, np: m.sort(mk(m, np), axis=1))
    both(lambda m, np: m.sort(mk(m, np), axis=None))

    def inplace(m, np):
        x = mk(m, np, v)
        x.sort()
        return x
    both(inplace)


# Masking by value


def test_masked_by_value():
    v = [1.0, 2.0, np_nan := float("nan"), 4.0, 1.0]
    both(lambda m, np: m.masked_where(np.array(v) > 1.5, np.array(v)))
    both(lambda m, np: m.masked_where(np.array([False] * 5), np.array(v)))
    both(lambda m, np: m.masked_equal(np.array([1, 2, 1]), 1))
    assert ma.masked_equal(numers.array([1, 2, 1]), 1).fill_value == 1
    both(lambda m, np: m.masked_not_equal(np.array([1, 2, 1]), 1))
    both(lambda m, np: m.masked_greater(np.array(v), 1.0))
    both(lambda m, np: m.masked_greater_equal(np.array(v), 2.0))
    both(lambda m, np: m.masked_less(np.array(v), 2.0))
    both(lambda m, np: m.masked_less_equal(np.array(v), 2.0))
    both(lambda m, np: m.masked_inside(np.array([1, 2, 3, 4]), 3, 2))
    both(lambda m, np: m.masked_outside(np.array([1, 2, 3, 4]), 2, 3))
    both(lambda m, np: m.masked_invalid(np.array([1.0, np_nan, float("inf")])))
    both(lambda m, np: m.masked_values(np.array([1.0, 1.1, 1.0000001]), 1.0))
    both(lambda m, np: m.masked_values(np.array([1, 2, 1]), 1))
    both(lambda m, np: m.masked_where(np.array([True, False, False]), m.array([1, 2, 3], mask=[0, 1, 0])))


# Module functions


def test_where_choose():
    both(lambda m, np: m.where(mk(m, np) > 0, mk(m, np), -1.0))
    both(lambda m, np: m.where(np.array([True, False]), m.masked, np.array([1.0, 2.0])))
    both(lambda m, np: m.choose(np.array([0, 1, 0]), (m.array([1, 2, 3], mask=[0, 1, 0]), np.array([4, 5, 6]))))


def test_products():
    both(lambda m, np: m.dot(mk(m, np), mk(m, np).T))
    both(lambda m, np: m.dot(mk(m, np), mk(m, np).T, strict=True))
    both(lambda m, np: m.inner(mk(m, np), mk(m, np)))
    both(lambda m, np: m.outer(m.array([1, 2], mask=[0, 1]), m.array([1, 2, 3])))
    both(lambda m, np: m.convolve(m.array([1.0, 2, 3], mask=[0, 1, 0]), np.array([1.0, 1])))
    both(lambda m, np: m.convolve(m.array([1.0, 2, 3], mask=[0, 1, 0]), np.array([1.0, 1]),
                                  propagate_mask=False))
    both(lambda m, np: m.correlate(m.array([1.0, 2, 3], mask=[0, 1, 0]), np.array([1.0, 1]), "full"))


def test_compare_helpers():
    assert ma.allequal(ma.array([1, 2], mask=[0, 1]), numers.array([1, 3]))
    assert not ma.allequal(ma.array([1, 2], mask=[0, 1]), numers.array([1, 3]), fill_value=False)
    assert ma.allclose(ma.array([1.0, 2.0], mask=[0, 1]), numers.array([1.0, 5.0]))
    assert not ma.allclose(ma.array([1.0, 2.0]), numers.array([1.0, 5.0]))
    assert ma.allclose(ma.array([1.0, numpy.inf]), numers.array([1.0, numpy.inf]))


def test_statistics():
    both(lambda m, np: m.average(mk(m, np)))
    both(lambda m, np: m.average(mk(m, np), axis=0))
    both(lambda m, np: m.average(mk(m, np), axis=1, weights=[1.0, 2.0, 3.0]))
    both(lambda m, np: m.average(mk(m, np), axis=0, returned=True))
    both(lambda m, np: m.median(mk(m, np)))
    both(lambda m, np: m.median(mk(m, np), axis=1))
    both(lambda m, np: m.median(m.array([1.0, 2.0], mask=True)))
    both(lambda m, np: m.median(m.array([[1.0, 2.0], [3, 4]], mask=[[1, 1], [0, 0]]), axis=1))


def test_cov_corrcoef():
    data = ([[1.0, 2.0, 4.0, 3.0], [2.0, 1.0, 0.0, 5.0], [1.0, 1.0, 2.0, 3.0]],
            [[0, 0, 1, 0], [0, 0, 0, 0], [1, 0, 0, 0]])
    both(lambda m, np: m.cov(mk(m, np, data)))
    both(lambda m, np: m.cov(mk(m, np, data), rowvar=False))
    both(lambda m, np: m.cov(mk(m, np, data), bias=True))
    both(lambda m, np: m.cov(mk(m, np, data)[0], mk(m, np, data)[1]))
    both(lambda m, np: m.corrcoef(mk(m, np, data)))
    both(lambda m, np: m.cov(m.array([1.0, 2.0, 4.0])))
    assert ma.corrcoef(ma.array([1.0, 2.0, 4.0])) is ma.masked


def test_polyfit_vander():
    x = ([0.0, 1, 2, 3, 4], [0, 0, 1, 0, 0])
    y = [1.0, 3.0, 100.0, 7.0, 9.0]
    both(lambda m, np: m.polyfit(mk(m, np, x), np.array(y), 1))
    both(lambda m, np: m.vander(mk(m, np, x), 3))


def test_rowcols():
    both(lambda m, np: m.mask_rowcols(mk(m, np)))
    both(lambda m, np: m.mask_rows(mk(m, np)))
    both(lambda m, np: m.mask_cols(mk(m, np)))
    both(lambda m, np: m.compress_rowcols(mk(m, np)))
    both(lambda m, np: m.compress_rows(mk(m, np)))
    both(lambda m, np: m.compress_cols(mk(m, np)))
    both(lambda m, np: m.compress_nd(mk(m, np), axis=1))


def test_runs_and_edges():
    def slices(m, np):
        x = m.array([1, 2, 3, 4, 5], mask=[0, 1, 1, 0, 0])
        return [(s.start, s.stop) for s in m.clump_masked(x) + m.clump_unmasked(x)
                + m.flatnotmasked_contiguous(x)]
    assert slices(ma, numers) == slices(nma, numpy)
    both(lambda m, np: m.flatnotmasked_edges(m.array([1, 2, 3, 4], mask=[1, 0, 0, 1])))
    both(lambda m, np: m.notmasked_edges(m.array([[1, 2], [3, 4]], mask=[[1, 0], [0, 0]]), axis=0))
    a = [[1, 2, 3], [3, 4, 5]], [[1, 0, 0], [0, 0, 1]]
    assert ma.notmasked_contiguous(mk(ma, numers, a), axis=0) == nma.notmasked_contiguous(mk(nma, numpy, a), axis=0)
    assert ma.flatnotmasked_edges(ma.array([1, 2], mask=True)) is None


def test_set_operations():
    a = ([3, 1, 3, 2, 5], [0, 0, 0, 1, 1])
    b = ([3, 1, 7, 1], [0, 0, 0, 1])
    both(lambda m, np: m.unique(mk(m, np, a)))
    both(lambda m, np: m.intersect1d(mk(m, np, a), mk(m, np, b)))
    both(lambda m, np: m.union1d(mk(m, np, a), mk(m, np, b)))
    both(lambda m, np: m.setdiff1d(mk(m, np, a), mk(m, np, b)))
    both(lambda m, np: m.setxor1d(mk(m, np, a), mk(m, np, b)))
    both(lambda m, np: m.in1d(mk(m, np, a), mk(m, np, b)))
    both(lambda m, np: m.isin(mk(m, np, a), [3, 2]))
    both(lambda m, np: m.ediff1d(mk(m, np, a), to_begin=[0]))
    both(lambda m, np: m.diff(mk(m, np, a)))
    both(lambda m, np: m.diff(mk(m, np), axis=0))


def test_apply_and_iterate():
    both(lambda m, np: m.apply_along_axis(lambda r: r.sum(), 1, mk(m, np)))
    both(lambda m, np: m.apply_along_axis(lambda r: r * 2, 0, mk(m, np)))
    both(lambda m, np: m.apply_over_axes(m.sum, mk(m, np), [0, 1]))
    ours = [(i, v if v is ma.masked else float(v)) for i, v in ma.ndenumerate(mk(ma, numers), compressed=False)]
    theirs = [(i, v if v is nma.masked else float(v)) for i, v in nma.ndenumerate(mk(nma, numpy), compressed=False)]
    assert [(i, v is ma.masked) for i, v in ours] == [(i, v is nma.masked) for i, v in theirs]
    assert len(list(ma.ndenumerate(mk(ma, numers)))) == len(list(nma.ndenumerate(mk(nma, numpy))))
    both(lambda m, np: m.mr_[m.array([1, 2], mask=[0, 1]), 3, 4:6])


def test_constructors():
    both(lambda m, np: m.zeros(3))
    both(lambda m, np: m.ones((2, 2), dtype=np.int64))
    both(lambda m, np: m.arange(4))
    both(lambda m, np: m.identity(2))
    both(lambda m, np: m.masked_all((2, 2)))
    both(lambda m, np: m.masked_all_like(np.array([1, 2])))
    both(lambda m, np: m.zeros_like(mk(m, np)))
    both(lambda m, np: m.ones_like(np.array([1, 2])))


def test_api_names():
    """Every public name of ``numpy.ma`` is here (``test`` runs NumPy's own suite there)."""
    # Submodules (mrecords) are in dir() only once some code has imported them.
    missing = sorted(n for n in dir(nma) if not n.startswith("_") and not hasattr(ma, n)
                     and not inspect.ismodule(getattr(nma, n)))
    assert missing == []


# Review regressions


def test_masked_key_keeps_masked_positions():
    def f(m, np):
        a = m.array([1, 2, 3], mask=[0, 0, 1])
        a[a > 1] = 0
        return a
    both(f)
    assert ma.getdata(f(ma, numers)).tolist() == [1, 0, 0]


def test_integer_negative_power_raises():
    with pytest.raises(ValueError, match="negative integer powers"):
        ma.power(ma.array([2, 3]), -1)


def test_extremum_reduce_flattens():
    a = ma.array([[1, 5], [7, 2]], mask=[[1, 0], [0, 0]])
    assert ma.maximum.reduce(a) == 7 and ma.minimum.reduce(a) == 2
    both(lambda m, np: m.maximum.reduce(m.array([[1, 5], [7, 2]], mask=[[1, 0], [0, 0]]), axis=0))


def test_sort_masked_after_nan():
    r = ma.sort(ma.array([3.0, numpy.nan, 1, 2], mask=[0, 0, 0, 1]))
    assert ma.getmaskarray(r).tolist() == [False, False, False, True]
    assert numpy.isnan(r.data.tolist()[2])


def test_inplace_casting_and_masked_data():
    a = ma.array([1, 2])
    with pytest.raises(TypeError, match="same_kind"):
        a /= 2
    def f(m, np):
        a = m.array([1.0, 2, 3], mask=[0, 1, 0])
        a += 10
        a *= m.array([1, 1, 2], mask=[0, 0, 1])
        b = m.array([4.0, 0, -1])
        b /= m.array([2.0, 0, 1])
        b **= 0.5
        return a, a.data, b
    both(f)


def test_fill_value_casts_as_numpy():
    a = ma.array([1, 2])
    a.fill_value = 7.9
    assert a.fill_value == 7
    with pytest.raises(TypeError, match="Cannot convert fill_value"):
        ma.array(numers.asarray([1], dtype="int8"), fill_value=1000)
    with pytest.raises(TypeError):
        a.fill_value = "x"


def test_bool_of_masked_size_one():
    assert bool(ma.array([1], mask=[1])) is True
    assert bool(ma.masked) is False


def test_mask_error():
    with pytest.raises(ma.MaskError, match="Mask and data not compatible"):
        ma.array([1, 2, 3], mask=[0, 1])
    assert not issubclass(ma.MaskError, ValueError)


def test_masked_where_no_copy_shares_data():
    d = numers.arange(3)
    ma.masked_where(d > 0, d, copy=False)[0] = 99
    assert d.tolist() == [99, 1, 2]


def test_numers_ufuncs_take_masked_arrays():
    both(lambda m, np: np.sqrt(m.array([4.0, -9, 16], mask=[0, 0, 1])))
    both(lambda m, np: np.add(m.array([1.0, 2], mask=[0, 1]), 1))
    out = ma.array([0.0, 0])
    r = numers.add(ma.array([1.0, 2], mask=[0, 1]), 1, out=out)
    assert r is out and ma.getmaskarray(out).tolist() == [False, True] and out.data.tolist()[0] == 2


def test_repr_strings_and_summary():
    assert repr(ma.array(["aé", "bб"], mask=[0, 1])) == repr(nma.array(["aé", "bб"], mask=[0, 1]))
    n = 10**6
    a = ma.array(numers.arange(n), mask=numers.arange(n) % 7 == 0)
    b = nma.array(numpy.arange(n), mask=numpy.arange(n) % 7 == 0)
    assert repr(a) == repr(b)
    a2 = ma.array(numers.arange(2000).reshape(40, 50), mask=numers.arange(2000).reshape(40, 50) % 7 == 0)
    b2 = nma.array(numpy.arange(2000).reshape(40, 50), mask=numpy.arange(2000).reshape(40, 50) % 7 == 0)
    assert str(a2) == str(b2)
