"""Parameters added in rc3, and the errors of the same functions, compared with NumPy case by case."""

import pathlib
import warnings

import pytest

import numers as nr

np = pytest.importorskip("numpy")

CASES = (pathlib.Path(__file__).parent / "rc3_params_cases.txt").read_text().splitlines()
LOOSE = {"float16": 4e-3, "float32": 1e-5, "complex64": 1e-5}


def names(xp):
    """What the cases use: the functions of ``xp``, its arrays as A (data), Z (zeros) and R (fixed numbers)."""
    def numbers(shape, dtype="f8"):
        v = (np.arange(int(np.prod(shape))) * 7919 + 13) % 101
        if dtype in ("c8", "c16"):
            v = v / 7 - 5 + 1j * ((v * 31) % 17)
        elif dtype[0] == "f":
            v = v / 7 - 5
        return xp.array(v.astype(dtype).tolist(), dtype=dtype).reshape(shape)

    def in_place(f):
        def call(a, *args, **kwargs):
            f(a, *args, **kwargs)
            return a
        return call

    def assign(a, key, value):
        a[key] = value
        return a

    space = {k: getattr(xp, k) for k in dir(xp) if not k.startswith("_")}
    for name in ("put", "putmask", "place", "put_along_axis", "fill_diagonal"):
        space[name] = in_place(getattr(xp, name))
    space.update(A=lambda x, dtype=None: xp.array(x, dtype=dtype), Z=lambda shape, dtype=float: xp.zeros(shape, dtype),
                 R=numbers, SET=assign, NAN=float("nan"), INF=float("inf"), S32=xp.float32, U64=xp.uint64, np=xp,
                 ndindex_list=lambda *a: list(xp.ndindex(*a)), sum=sum, int=int, bool=bool, complex=complex)
    return space


def run(xp, code):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return eval(code, names(xp))
        except Exception as e:
            return e


def compare(ours, theirs):
    if isinstance(theirs, Exception) or isinstance(ours, Exception):
        assert type(ours).__name__ == type(theirs).__name__ or isinstance(theirs, type(ours)), (ours, theirs)
        assert str(ours) == str(theirs)
    elif isinstance(theirs, (tuple, list)):
        assert len(ours) == len(theirs)
        for a, b in zip(ours, theirs):
            compare(a, b)
    elif hasattr(theirs, "dtype"):
        assert str(ours.dtype) == str(theirs.dtype) and ours.shape == theirs.shape
        if theirs.dtype.kind in "fc":
            tol = LOOSE.get(str(theirs.dtype), 1e-12)
            values = np.array(ours.tolist() if ours.shape else ours.item()).reshape(theirs.shape)
            np.testing.assert_allclose(values, theirs, rtol=tol, atol=tol)
        else:
            assert ours.tolist() == theirs.tolist() if ours.shape else ours.item() == theirs.item()
    else:
        assert ours == theirs or ours != ours and theirs != theirs


@pytest.mark.parametrize("code", CASES)
def test_same_as_numpy(code):
    compare(run(nr, code), run(np, code))


def test_failed_put_and_take_write_nothing():
    a = nr.arange(4)
    with pytest.raises(IndexError):
        nr.put(a, [0, 9], [7, 7])
    out = nr.zeros(2, int)
    with pytest.raises(IndexError):
        nr.take(a, [1, 9], out=out)
    assert a.tolist() == [0, 1, 2, 3] and out.tolist() == [0, 0]


def test_take_out_is_returned():
    out = nr.zeros(2)
    assert nr.take(nr.array([1.0, 2, 3]), [5, -7], out=out, mode="clip") is out and out.tolist() == [3, 1]
    assert nr.median(nr.arange(6.0).reshape(2, 3), axis=0, out=(m := nr.zeros(3))) is m and m.tolist() == [1.5, 2.5, 3.5]


def test_median_keeps_its_input():
    a = nr.array([3.0, 1, 2])
    assert nr.median(a) == 2 and a.tolist() == [3, 1, 2]


def test_median_of_nothing_warns():
    with pytest.warns(RuntimeWarning, match="Mean of empty slice"):
        assert nr.isnan(nr.median([]))
