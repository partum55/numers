"""String comparisons compare code points without making a list of them, equality of strings of one
width compares bytes, and sorting, ``unique`` and searching order strings by a number made of their
first 16 bytes after the prefix they share, since 1.1.0; the results are NumPy's."""

import numers as nr
import pytest

np = pytest.importorskip("numpy")

R = np.random.default_rng(11)
ALPHABETS = {
    "ascii": "abc",
    "digits": "0123456789",
    "latin": "aàbç",
    "wide": "a\u4e2d\U0001f600\U0010ffff",
}


def words(n, alphabet, lo=0, hi=6, prefix=""):
    out = []
    for _ in range(n):
        k = int(R.integers(lo, hi + 1))
        out.append(prefix + "".join(R.choice(list(alphabet), k)))
    return out


def cases():
    yield "short", np.array(words(500, "abc", 0, 3))
    yield "digits", np.array([f"w{v:05d}" for v in R.integers(0, 99999, 2000)])
    yield "long-prefix", np.array(words(800, "ab", 0, 12, prefix="shared/prefix/"))
    yield "past16", np.array(words(800, "ab", 15, 22))
    yield "wide", np.array(words(600, ALPHABETS["wide"], 0, 6))
    yield "latin", np.array(words(600, ALPHABETS["latin"], 0, 8))
    yield "empty", np.array([], dtype="U3")
    yield "equal", np.array(["same"] * 50)
    yield "blank", np.array(["", "a", "", "b", ""])


@pytest.mark.parametrize("name, w", list(cases()))
def test_order_unique_search(name, w):
    for x in (w, w.astype("S") if all(s.isascii() for s in w.tolist()) else None):
        if x is None:
            continue
        a = nr.asarray(x)
        assert np.asarray(nr.sort(a)).tolist() == np.sort(x).tolist()
        assert np.asarray(nr.sort(a, kind="stable")).tolist() == np.sort(x, kind="stable").tolist()
        np.testing.assert_array_equal(np.asarray(nr.argsort(a, kind="stable")), np.argsort(x, kind="stable"))
        order = np.asarray(nr.argsort(a))
        assert x[order].tolist() == np.sort(x).tolist()
        u = nr.unique(a, return_index=True, return_inverse=True, return_counts=True)
        want = np.unique(x, return_index=True, return_inverse=True, return_counts=True)
        for ours, theirs in zip(u, want):
            np.testing.assert_array_equal(np.asarray(ours), theirs)
        s = np.sort(x)
        probes = x[::7]
        for side in ("left", "right"):
            np.testing.assert_array_equal(
                np.asarray(nr.searchsorted(nr.asarray(s), nr.asarray(probes), side=side)),
                np.searchsorted(s, probes, side=side),
            )
        np.testing.assert_array_equal(np.asarray(nr.isin(a, nr.asarray(x[::3]))), np.isin(x, x[::3]))


@pytest.mark.parametrize("name, w", list(cases()))
def test_comparisons(name, w):
    other = w[::-1].copy()
    for x, y in ((w, other), (w, w.copy())):
        a, b = nr.asarray(x), nr.asarray(y)
        for op in ("__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__"):
            np.testing.assert_array_equal(np.asarray(getattr(a, op)(b)), getattr(x, op)(y), err_msg=op)


def test_different_widths_and_nulls():
    x = np.array(["a", "ab", "", "abc", "b"], dtype="U3")
    y = np.array(["a", "a", "", "abcde", "a\x00"], dtype="U5")
    for op in ("__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__"):
        np.testing.assert_array_equal(
            np.asarray(getattr(nr.asarray(x), op)(nr.asarray(y))), getattr(x, op)(y), err_msg=op
        )
    b = np.array([b"a", b"a\x00b", b"", b"ab"], dtype="S3")
    c = np.array([b"a", b"a", b"\x00", b"abcd"], dtype="S4")
    for op in ("__eq__", "__lt__", "__ge__"):
        np.testing.assert_array_equal(
            np.asarray(getattr(nr.asarray(b), op)(nr.asarray(c))), getattr(b, op)(c), err_msg=op
        )
    assert np.asarray(nr.sort(nr.asarray(b))).tolist() == np.sort(b).tolist()
    np.testing.assert_array_equal(np.asarray(nr.asarray(x) == "ab"), x == "ab")
    np.testing.assert_array_equal(np.asarray(nr.asarray(x) < "ab"), x < "ab")


def test_axes_and_views():
    w = np.array(words(60, "abcd", 0, 5)).reshape(6, 10)
    a = nr.asarray(w)
    for axis in (0, 1, -1, None):
        assert np.asarray(nr.sort(a, axis=axis)).tolist() == np.sort(w, axis=axis).tolist()
    v = w[::2, ::-3]
    assert np.asarray(nr.sort(nr.asarray(v))).tolist() == np.sort(v).tolist()
    np.testing.assert_array_equal(np.asarray(nr.asarray(v) == nr.asarray(v[::-1])), v == v[::-1])
    c = nr.asarray(w.copy())
    c.sort(axis=0)
    assert np.asarray(c).tolist() == np.sort(w, axis=0).tolist()
