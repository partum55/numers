"""What NumPy 2.6 added or changed."""

import datetime as dt
import re
import warnings
import zipfile

import numers as nr
import numpy as np
import pytest


@pytest.mark.parametrize("dtype", ["?", "i1", "u2", "i8", "u8", "f2", "f4", "f8", "c8", "c16", "M8[s]", "U3", "S3", "T", ">f8"])
@pytest.mark.parametrize("n", [1, 7, 16, 17, 300])
def test_partition_descending(dtype, n):
    rng = np.random.default_rng(n)
    x = rng.integers(0, 90, (2, n)).astype("U3" if dtype == "T" else dtype)
    if x.dtype.kind in "fc":
        x[0, ::5] = np.nan
    a = nr.array(x.tolist(), dtype="T") if dtype == "T" else nr.array(x)
    whole = nr.sort(a, axis=1, descending=True)
    for k in {0, n // 2, n - 1}:
        p, at = nr.partition(a, k, descending=True), nr.argpartition(a, k, descending=True)
        for q in (p, nr.take_along_axis(a, at, 1)):
            # What is before `k`, `k` and what is after are those of the sort, each in some order.
            for part in (slice(k), slice(k, k + 1), slice(k + 1, None)):
                assert repr(nr.sort(q[:, part], axis=1, descending=True)) == repr(whole[:, part])


def test_partition_arguments():
    a = nr.array([3, 1, 2])
    with pytest.raises(ValueError, match="can't be provided at the same time"):
        a.partition(1, kind="introselect", descending=True)
    assert nr.partition(a, 0, descending=None).tolist()[0] == 1


@pytest.mark.parametrize("mode", ["largest", "smallest"])
@pytest.mark.parametrize("axis", [None, 0, 1, -1])
@pytest.mark.parametrize("k", [0, 1, 3])
def test_top_k(mode, axis, k):
    x = np.random.default_rng(1).permutation(20).reshape(4, 5)
    for ours, theirs in zip(nr.top_k(nr.array(x), k, axis=axis, mode=mode), np.top_k(x, k, axis=axis, mode=mode), strict=True):
        assert ours.dtype == theirs.dtype and ours.tolist() == theirs.tolist()


def test_top_k_errors():
    assert not nr.isnan(nr.top_k([nr.nan, 1, 2, nr.nan], 2)[0]).any()
    for args, kw, text in [(([1], -1), {}, "non-negative"), (([1], 1), {"mode": "x"}, "largest"), (([1], 2), {}, "out of bounds")]:
        with pytest.raises(ValueError, match=text):
            nr.top_k(*args, **kw)


@pytest.mark.parametrize("kw", [{}, {"axis": 0}, {"axis": (0, 1), "keepdims": True}, {"axis": 1, "initial": 4},
                                {"axis": 1, "initial": (9, -1), "where": [True, False, True]}])
def test_minmax(kw):
    x = np.array([[1.0, 5, 3], [7, 2, 6]])
    for ours, theirs in zip(nr.minmax(nr.array(x), **kw), np.minmax(x, **kw), strict=True):
        assert np.array_equal(np.asarray(ours), theirs)


def test_minmax_out():
    a = nr.array([[1, 5], [7, 2]])
    low, high = a[0], nr.empty(2, int)
    result = nr.minmax(a, axis=0, out=(low, high))  # `low` is memory of `a`
    assert result[0] is low and result[1] is high
    assert low.tolist() == [1, 2] and high.tolist() == [7, 5]
    for out in (low, "x", (low,)):
        with pytest.raises(TypeError):
            nr.minmax(a, axis=0, out=out)

# What gives the same result, dtype, error and warnings as NumPy 2.6.
SAME = [
    "np.nanmean(a,axis=1)",
    "np.nanmean(a)",
    "np.nansum(a,axis=1)",
    "np.nanargmin(a[0])",
    "np.nanargmax(a,axis=1)",
    "np.nancumsum(a,axis=1)",
    "np.nancumsum(d)",
    "np.nanmean(a,axis=1,where=[True,True,False])",
    "np.nanmin(a,axis=1)",
    "np.nanmax(d,axis=1)",
    "np.nanmean(a[0],keepdims=True)",
    "np.nansum(np.array([],'m8[s]'))",
    "np.nansum(a,initial=np.timedelta64(1,'s'))",
    "np.nanmean(np.array([-5,-2],'m8[s]'))",
    "np.add.at(np.zeros(2,'u1'),[0],-1)",
    "np.add.at(np.zeros(2,'u1'),[0],300)",
    "np.add.outer(1.,np.zeros(2,'f4'))",
    "np.add.outer(2**70,np.zeros(2,'i8'))",
    "np.add.outer(2**100,1)",
    "np.add.outer(300,np.zeros(2,'u1'))",
    "np.add.outer(1.,np.zeros(2,'f4'),dtype='f4')",
    "np.reciprocal(np.array([0j,-0.0+0j,complex(0,-0.0),2j]))",
    "np.reciprocal(0j)",
    "np.reciprocal(np.complex64(0j))",
    "np.i0([np.inf,-np.inf,np.nan,0])",
    "np.positive(np.array([True]))",
    "+np.True_",
    "np.positive(True)",
    "np.base_repr(0,2,3)",
    "np.base_repr(0,2,-1)",
    "np.base_repr(5,2,-1)",
    "np.spacing(np.float16([np.inf,np.nan]))",
    "np.spacing([np.inf,np.nan])",
    "np.linspace(np.inf,np.inf,3)",
    "np.linspace(np.inf,np.inf,3,retstep=True)",
    "np.linspace([np.inf,0],[np.inf,1],3)",
    "np.arange(1j)",
    "np.arange(0,1j)",
    "np.divmod.reduce([1,2])",
    "np.divmod.accumulate([1,2])",
    "np.divmod.reduceat([1,2],[0])",
    "np.common_type(np.dtype('f4'))",
    "np.common_type(np.float32)",
    "np.intersect1d(np.array([1,2],'i8'),np.array([2,3],'u8'))",
    "np.intersect1d(np.array([1,2],'u8'),np.array([2,3],'i4'),return_indices=True)",
    "np.linalg.qr(np.eye(2),mode='full')",
    "np.linalg.qr(np.eye(2),mode='e')",
    "np.linalg.qr(np.eye(2),mode='zz')",
    "np.isfortran(np.ones(2))",
    "np.require([[1]],requirements='CAW').shape",
    "np.require([1],requirements='C').shape",
    "np.dot(np.ones((2,2)),np.ones((2,2,2))).shape",
    "np.ones((2,2)).dot(np.ones((2,2,2))).shape",
    "np.isdtype(np.dtype('f4'),np.dtype('f4'))",
    "np.isdtype(np.dtype('f4'),np.float32)",
    "np.fft.fftn(np.ones(3),axes=())",
    "np.fft.irfftn(np.ones(3),axes=())",
    "np.fft.irfft2(np.ones((3,3)),axes=())",
    "np.append(np.array([1],'u1'),1)",
    "np.append(np.array([1],'u1'),300)",
    "np.append([1.0],2)",
    "np.append(1,2)",
    "np.insert([1,2,3],[0,9],1)",
    "np.insert([1,2,3],[True,False,True],7)",
    "np.insert([1,2,3],(True,False),7)",
    "np.insert([1,2,3],np.array([True,False,True]),7)",
    "np.insert([1,2,3],[-9,1],1)",
    "np.concatenate([np.array([1],'u1'),300],axis=None)",
    "np.concatenate([np.array([1],'u1'),3],axis=None)",
    "np.choose([0],[300,np.uint8(1)])",
    "np.array(5,'m8[s]')/True",
    "np.array(5,'m8[s]')//True",
    "np.array([5,'NaT'],'m8[s]')/np.array([True,False])",
    "np.logaddexp(np.nan,1)",
    "np.logaddexp2([np.nan,1],1)",
    "np.log(complex(np.nan,1))",
    "np.histogramdd(np.array([1.,2.]))[0]",
    "np.searchsorted([1,2],[1],sorter=np.array([0,1],'u8'))",
    "np.repeat([1],np.array([2],'u8'))",
    "np.put(np.zeros(2),np.array([1],'u8'),1)",
    "np.choose(np.array([1],'u8'),[1,2])",
    "np.take_along_axis([3,1],[1,0],0)",
    "np.apply_over_axes(np.sum,[[1,2]],[0])",
    "np.array([1]).any(0,np.array(False))",
    "np.linalg.svd([[np.inf,1],[1,1]])",
    "np.linalg.cond([[np.inf,1],[1,1]])",
    "np.linalg.cond([[np.nan,1],[1,1]])",
    "np.linalg.cond([[np.inf,1],[1,1]],1)",
    "np.linalg.lstsq([[np.inf,1],[1,1]],[1,2])",
    "np.digitize([2**62+1],[2**62,2**62+1,2**62+2])",
    "np.unwrap([1,2],period=0)",
    "np.unwrap([1.,2],period=0)",
    "np.unwrap(np.array([1,250],'u1'),period=256)",
    "np.unwrap(1j*np.ones(2))",
    "np.unwrap([1,2,9],period=-3)",
    "np.unwrap([1.,2,9],period=-3)",
    "np.unwrap([0.,np.nan,9,20,30])",
    "np.unwrap(np.float16([0,3,6,9,1]))",
    "np.unwrap(np.array([1,250,3],'i4'),period=256)",
    "np.unwrap([1,5,9],period=4,discont=7)",
    "np.dtype('m8[ns]')==np.dtype('m8[1000ps]')",
    "np.dtype('m8[1000ps]')==np.dtype('m8[ns]')",
    "np.dtype('m8[2ns]')==np.dtype('m8[2001ps]')",
    "hash(np.dtype('m8[ns]'))==hash(np.dtype('m8[1000ps]'))",
    "np.cross(1,[1,2,3])",
    "np.tile([1,2],-1)",
    "np.nanquantile(a,.5)",
    "np.nanmedian(a[1])",
    "np.nanpercentile(d,[30,70],axis=1)",
    "np.quantile([1,2],.5,method='x')",
    "np.ldexp([1.0],2,dtype='f4')",
    "np.float64(1.5).astype(float,copy=False)",
    "np.array([1,2,3]).resize(2,refcheck=False)",
    "np.histogram2d([1,2],[1,2],weights=[1])",
    "np.histogramdd([[1,2],[3,4]],weights=[1])",
    "np.digitize([1],[[1,2]])",
    "np.digitize([1j],[1,2])",
    "np.bincount(np.array([2**63],'u8'))",
    "np.gradient([1,4,9],2)",
    "np.partition([1],3)",
    "np.maximum(np.array([1],'m8[s]'),3)",
    "np.array(['a'],'T')!='a'",
    "np.array(['a',np.nan],np.dtypes.StringDType(na_object=np.nan))!='a'",
    "np.nonzero(np.array(['','x'],'T'))",
    "np.array(['','x'],'T').astype(bool)",
    "np.array(['ab','x'],'T').astype('U')",
    "np.array(['ab','x'],'T').astype(np.str_)",
    "np.array(['ab','x'],'T').astype('S')",
    "np.can_cast('U3',np.dtypes.StringDType(),'safe')",
    "np.can_cast('S3',np.dtypes.StringDType(),'safe')",
    "np.array([b'\\xff']).astype('T')",
    "np.array([1.5,np.nan]).astype(np.dtypes.StringDType(na_object=np.nan))",
    "np.array(['1.5',np.nan],np.dtypes.StringDType(na_object=np.nan)).astype(float)",
    "np.sum(np.array([],'T'))",
    "np.strings.partition(np.array(['a-b'],'T'),'-')",
    "np.einsum('ii->i',np.eye(2),dtype='f4')",
    "np.array(1).byteswap()",
    "np.array([b'ab']).byteswap()",
    "np.full(2,'x\\0',dtype=np.dtypes.StringDType())",
    "np.nanmean(np.ma.array([1.,2.],mask=True))",
    "np.lib.stride_tricks.sliding_window_view(np.arange(4),2)",
]


def outcome(xp, text):
    times = xp.array([[5, "NaT", 2], ["NaT", "NaT", "NaT"]], "m8[s]")
    names = {"np": xp, "a": times, "d": times.astype("M8[s]")}
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        try:
            r = eval(text, names)
            r = repr([(str(getattr(x, "dtype", type(x).__name__)), getattr(x, "tolist", lambda x=x: x)())
                      for x in (r if isinstance(r, tuple) else (r,))])
        except Exception as e:
            r = f"{'TypeError' if isinstance(e, TypeError) else type(e).__name__}: {e}"
    return [re.sub(r"\bnumers\b", "numpy", t) for t in (r, *sorted(str(w.message) for w in seen))]


@pytest.mark.parametrize("text", SAME)
def test_same_as_numpy(text):
    assert outcome(nr, text) == outcome(np, text)


@pytest.mark.parametrize("lam", [3, 10, 47.5, 1e4, 1e9, 1e15])
def test_poisson_samples(lam):
    ours, theirs = nr.random.default_rng(5), np.random.default_rng(5)
    assert ours.poisson(lam, 2000).tolist() == theirs.poisson(lam, 2000).tolist()
    ours, theirs = nr.random.RandomState(5), np.random.RandomState(5)
    assert ours.poisson(lam, 2000).tolist() == theirs.poisson(lam, 2000).tolist()


def test_masked():
    x = [[0.0, 3, 6, 9], [9, 1, 2, 30]]
    m = [[0, 1, 0, 0], [1, 1, 0, 0]]
    ours, theirs = nr.ma.array(x, mask=m), np.ma.array(x, mask=m)
    for axis in (0, 1):
        assert repr(nr.ma.unwrap(ours, axis=axis)) == repr(np.ma.unwrap(theirs, axis=axis))
    assert repr(nr.ma.unwrap(ours[0])) == repr(np.ma.unwrap(theirs[0]))
    assert [r.tolist() for r in nr.ma.minmax(ours, axis=0)] == [r.tolist() for r in np.ma.minmax(theirs, axis=0)]
    nr.ma.assert_array_equal(ours, ours)
    with pytest.raises(AssertionError, match="Mismatched mask elements: 3 / 8"):
        nr.ma.assert_array_equal(ours, x)


def test_dtype_classes():
    d = nr.dtypes
    assert isinstance(nr.dtype("u2"), d.UnsignedIntegerAbstractDType) and issubclass(d.Int8DType, d.NumberAbstractDType)
    assert not isinstance(nr.dtype("?"), d.NumberAbstractDType)
    assert nr.isdtype(nr.dtype(">i4"), nr.int32) and nr.isdtype(nr.dtype("c8"), d.InexactAbstractDType)
    with pytest.raises(TypeError, match="cannot create"):
        d.NumberAbstractDType()


def test_scalar_dlpack():
    assert nr.float32(1.5).__dlpack_device__() == (1, 0) and nr.from_dlpack(nr.float32(1.5)) == 1.5


@pytest.mark.parametrize("casting", ["no", "equiv", "safe", "same_kind"])
@pytest.mark.parametrize(("dtype", "value"), [("u1", 3), ("i8", 3), ("f4", 3), ("f4", 3.0), ("f8", 3.0), ("c8", 1j), ("T", "x")])
def test_casting_of_python_values(dtype, value, casting):
    text = f"np.add(np.ones(2, {dtype!r}), {value!r}, casting={casting!r})"
    assert outcome(nr, text) == outcome(np, text)


def test_datetime_with_time_zone():
    west = dt.timezone(dt.timedelta(hours=-8))
    with pytest.warns(UserWarning, match="no explicit representation of timezones") as seen:
        assert str(nr.datetime64(dt.datetime(2000, 1, 1, tzinfo=west), "s")) == "2000-01-01T08:00:00"
    assert len(seen) == 1


def test_unwrap_masked():
    p = nr.ma.MaskedArray([0.0, 1, 2, 2 + 2 * np.pi], mask=[0, 0, 1, 0])
    r = nr.unwrap(p)
    assert isinstance(r, nr.ma.MaskedArray)
    assert r.mask.tolist() == [False, False, True, False]


def test_append_large_and_text():
    with pytest.warns(FutureWarning, match="no common dtype"):
        assert nr.append(nr.array(["1"], "U1"), 1).tolist() == ["1", "1"]
    with pytest.raises(OverflowError):
        nr.concatenate((nr.array([1], "i1"), 300), axis=None, dtype="i1", casting="unsafe")


def test_real_transform_over_no_axes():
    with pytest.warns(DeprecationWarning, match="no axes"):
        assert nr.fft.rfftn(nr.ones((2, 3)), axes=()).dtype == "f8"


def test_unique_missing_text():
    a = nr.array(["a", nr.nan, nr.nan], nr.dtypes.StringDType(na_object=np.float32("nan")))
    assert nr.unique(a, equal_nan=False).size == 3


def test_broken_npz(tmp_path):
    path = tmp_path / "a.npz"
    path.write_bytes(b"PK\x03\x04 not a zip")
    with pytest.raises(zipfile.BadZipFile):
        nr.load(path)


def test_array_method_that_gives_text():
    class Text:
        def __array__(self, dtype=None, copy=None):
            return nr.array(["a-b"], dtype="T")

    assert nr.asarray(Text()).dtype == "T"
    assert nr.strings.partition(Text(), "-")[2].tolist() == ["b"]
