"""Computing with ``str_`` and ``bytes_`` arrays: what NumPy gives, or an error where NumPy raises one."""

import numers as nr
import pytest

np = pytest.importorskip("numpy")

WORDS = np.array(["pear", "apple", "fig", "apple", "b", "", "фіга", "a" + chr(0) + "b", "😀"])
GRID = np.array([["b", "a", "cc"], ["b", "aa", "a"]])
NUMBERS = np.array(["1", " -20 ", "1_0", "+7"])
FLOATS = np.array(["1.5", "nan", "-inf", "1e-3", " .5 ", "5."])


def outcome(xp, code):
    names = {"xp": xp, "w": xp.asarray(WORDS), "g": xp.asarray(GRID), "n": xp.asarray(NUMBERS), "f": xp.asarray(FLOATS),
             "s": xp.asarray(np.array([b"xy", b"", b"xyz", b"a", b"xy"]))}
    try:
        r = eval(code, names)
    except Exception as e:
        return e
    return [np.asarray(x) for x in (r if isinstance(r, tuple) else (r,))]


@pytest.mark.parametrize("code", [
    "xp.sort(w)", "xp.argsort(w, kind='stable')", "xp.sort(g, axis=0)", "xp.sort(g, axis=1)", "xp.sort(g, axis=None)", "xp.sort(s)",
    "xp.unique(w)", "xp.unique(g, return_index=True, return_inverse=True, return_counts=True)", "xp.unique(s)",
    "xp.searchsorted(xp.sort(w), w)", "xp.searchsorted(xp.sort(w), w, side='right')",
    "w == w[::-1]", "w != 'apple'", "w < 'b'", "w >= w[::-1]", "'fig' <= w", "g == g[:1]", "s == b'xy'", "s > b'a'", "xp.equal(w, 'fig')",
    "w + w[::-1]", "w + '!'", "'<' + g", "s + s", "xp.add(g, 'x')", "w[:0] + w[:0]",
    "n.astype(int)", "n.astype('i1')", "n.astype('u8')", "n.astype(float)", "n.astype(complex)", "n.astype(bool)", "w.astype(bool)",
    "f.astype(float)", "f.astype('f4')", "f.astype(int)", "w.astype(float)", "w.astype(complex)", "xp.asarray(['1+2j', '3']).astype(complex)",
    "xp.asarray(['300']).astype('i1')", "xp.asarray(['1__0']).astype(int)", "xp.asarray(['99999999999999999999999']).astype(int)",
    "xp.asarray(['-1']).astype('u1')", "s.astype(float)", "xp.asarray([b'12', b'7']).astype(int)",
    "xp.asarray([1, -20, 300]).astype(str)", "xp.asarray([1, -20, 300]).astype('U2')", "xp.asarray([1, 2], 'i1').astype('S')",
    "xp.asarray([1.5, 0.1, 1e20, float('nan')]).astype(str)", "xp.asarray([1.25, 1e-7], 'f4').astype(str)",
    "xp.asarray([True, False]).astype(str)", "xp.asarray([1 + 2j]).astype(str)", "xp.asarray([[1, 2], [3, 4]]).T.astype(str)",
    "xp.concatenate([g[0], xp.asarray([12])])", "xp.where(w == 'fig', 'yes', w)", "w[w == 'apple']", "(w == 'apple').sum()",
    "xp.isin(w, xp.asarray(['fig', 'b']))", "xp.array_equal(w, w)", "xp.intersect1d(w, g)", "w - w", "w * 2", "xp.sin(w)",
])
def test_as_numpy(code):
    ours, theirs = outcome(nr, code), outcome(np, code)
    if isinstance(theirs, Exception):
        assert isinstance(ours, (type(theirs), TypeError, NotImplementedError)), (ours, theirs)
        return
    assert not isinstance(ours, Exception), ours
    assert len(ours) == len(theirs)
    for a, b in zip(ours, theirs):
        assert (a.dtype, a.shape) == (b.dtype, b.shape)
        np.testing.assert_array_equal(a, b)


def test_setting_numbers_from_text():
    a = nr.zeros(3)
    a[0] = "1.5"
    a[1:] = nr.array(["2", "nan"]).astype(float)
    assert a[:2].tolist() == [1.5, 2.0] and nr.isnan(a[2])
    with pytest.raises(ValueError, match="could not convert string to float: 'x'"):
        nr.array(["x"]).astype(float)
    with pytest.raises(ValueError, match="invalid literal for int"):
        nr.array(["1.0"]).astype(int)
